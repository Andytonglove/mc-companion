/**
 * RL HTTP bridge (AGENT_REPRODUCTION_SPEC.md sections 10.6 and 13.4).
 *
 * Everything (including /health) requires `X-Training-Token`, compared in
 * constant time. POSTs also require an `X-Training-Client` id of 8..128
 * [A-Za-z0-9_-]. Bodies are JSON objects of at most 8192 bytes. Owner
 * conflicts are 409, an unready controller is 503 and the protocol version is
 * `mc-rl-v2`.
 *
 * Token resolution: `MC_RL_TOKEN` > token file (`MC_RL_TOKEN_FILE`, default
 * `ROOT/rl/runs/bridge-token.txt`). The token file is generated with 32 random
 * bytes (base64url) when missing — even when `MC_RL_TOKEN` is set — and its
 * value is never logged; only the file path is.
 *
 * ROOT is four directories above this module, so the compiled entry point
 * `node dist/src/rl/server.js` resolves the repository root. Running the
 * TypeScript source through tsx would resolve one level too high; the spec
 * requires the compiled artifact (section 15.1 "build path").
 */
import { createHash, randomBytes, timingSafeEqual } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  RL_ACTION_NVEC,
  RL_MAX_BODY_BYTES,
  RL_PROTOCOL_VERSION,
  validateClientId,
  validateResetBody,
  validateStepBody,
} from './contract.js';
import type { RlHealth, RlResetResponse, RlStepResponse } from './controller.js';
import { RL_TRAINING_RCON, RL_TRAINING_SERVER, RlEpisodeController, RlRequestError } from './controller.js';
import { defaultRconPort } from './rcon.js';
import { DEFAULT_MC_VERSION } from '../skills/params.js';

/** Repository root: dist/src/rl -> dist/src -> dist -> executor -> repo. */
export const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
export const DEFAULT_TOKEN_FILE = resolve(ROOT, 'rl', 'runs', 'bridge-token.txt');
export const DEFAULT_RL_HTTP_HOST = '127.0.0.1';
export const DEFAULT_RL_HTTP_PORT = 8890;

export interface RlControllerPort {
  reset(req: {
    seed?: number;
    stage?: 'stationary' | 'pursuit';
    task?: 'duel' | 'navigate' | 'combat';
    opponent?: 'zombie' | 'skeleton' | 'creeper' | 'spider' | 'cow';
    loadout?: { weapon: 'iron_sword' | 'iron_axe' | 'fist'; shield: boolean; armor: 'iron_chestplate' | 'none' };
    clientId: string;
  }): Promise<RlResetResponse>;
  step(req: { episodeId: string; stepId: number; action: number[]; clientId: string }): Promise<RlStepResponse>;
  stop(clientId: string): Promise<{ stopped: true }>;
  health(): RlHealth;
}

export interface TokenResolution {
  token: string;
  tokenFile: string;
  generated: boolean;
}

/** Resolves/creates the bridge token file; the value is never logged here. */
export function resolveRlToken(opts: { env?: NodeJS.ProcessEnv; root?: string } = {}): TokenResolution {
  const env = opts.env ?? process.env;
  const root = opts.root ?? ROOT;
  const tokenFile = env.MC_RL_TOKEN_FILE
    ? resolve(env.MC_RL_TOKEN_FILE)
    : resolve(root, 'rl', 'runs', 'bridge-token.txt');
  let generated = false;
  if (!existsSync(tokenFile)) {
    mkdirSync(dirname(tokenFile), { recursive: true });
    writeFileSync(tokenFile, `${randomBytes(32).toString('base64url')}\n`, { mode: 0o600 });
    generated = true;
  }
  const envToken = typeof env.MC_RL_TOKEN === 'string' ? env.MC_RL_TOKEN.trim() : '';
  const fileToken = readFileSync(tokenFile, 'utf8').trim();
  const token = envToken.length > 0 ? envToken : fileToken;
  return { token, tokenFile, generated };
}

function constantTimeEquals(actual: string, expected: string): boolean {
  const a = createHash('sha256').update(actual, 'utf8').digest();
  const b = createHash('sha256').update(expected, 'utf8').digest();
  return timingSafeEqual(a, b);
}

export interface RlServerOptions {
  controller: RlControllerPort;
  token: string;
  port?: number;
  host?: string;
  log?: (message: string, extra?: Record<string, unknown>) => void;
}

export interface RlServer {
  listen(): Promise<{ host: string; port: number; url: string }>;
  close(): Promise<void>;
  url(): string;
}

function json(res: ServerResponse, status: number, payload: unknown): void {
  const body = JSON.stringify(payload);
  res.statusCode = status;
  res.setHeader('content-type', 'application/json; charset=utf-8');
  res.setHeader('cache-control', 'no-store');
  res.setHeader('content-length', Buffer.byteLength(body));
  res.end(body);
}

function headerValue(req: IncomingMessage, name: string): string | null {
  const raw = req.headers[name];
  if (Array.isArray(raw)) return raw.length > 0 ? (raw[0] ?? null) : null;
  return typeof raw === 'string' ? raw : null;
}

interface BodyReadResult {
  ok: boolean;
  status?: number;
  value?: unknown;
  message?: string;
}

function readJsonBody(req: IncomingMessage, limit = RL_MAX_BODY_BYTES): Promise<BodyReadResult> {
  return new Promise((resolvePromise) => {
    const declared = headerValue(req, 'content-length');
    if (declared && Number(declared) > limit) {
      req.resume();
      resolvePromise({ ok: false, status: 413, message: `body exceeds ${limit} bytes` });
      return;
    }
    const chunks: Buffer[] = [];
    let size = 0;
    let settled = false;
    const finish = (result: BodyReadResult): void => {
      if (settled) return;
      settled = true;
      resolvePromise(result);
    };
    req.on('data', (chunk: Buffer) => {
      if (settled) return;
      size += chunk.length;
      if (size > limit) {
        finish({ ok: false, status: 413, message: `body exceeds ${limit} bytes` });
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (settled) return;
      const text = Buffer.concat(chunks).toString('utf8').trim();
      if (text.length === 0) {
        finish({ ok: false, status: 400, message: 'body must be a JSON object' });
        return;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        finish({ ok: false, status: 400, message: 'body is not valid JSON' });
        return;
      }
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        finish({ ok: false, status: 400, message: 'body must be a JSON object' });
        return;
      }
      finish({ ok: true, value: parsed });
    });
    req.on('error', () => finish({ ok: false, status: 400, message: 'request body read failed' }));
  });
}

export function createRlServer(options: RlServerOptions): RlServer {
  if (typeof options.token !== 'string' || options.token.trim().length === 0) {
    throw new Error('createRlServer requires a non-empty training token');
  }
  const host = options.host ?? DEFAULT_RL_HTTP_HOST;
  const requestedPort = options.port ?? 0;
  const log = options.log ?? (() => undefined);
  let server: Server | null = null;
  let boundPort = requestedPort;

  const handle = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    const provided = headerValue(req, 'x-training-token');
    if (!provided || !constantTimeEquals(provided, options.token)) {
      json(res, 401, { code: 'unauthorized', error: 'missing or invalid X-Training-Token' });
      return;
    }

    const pathname = (req.url ?? '/').split('?')[0] ?? '/';
    const method = req.method ?? 'GET';

    if (method === 'GET' && pathname === '/health') {
      json(res, 200, options.controller.health());
      return;
    }
    if (method !== 'POST' || (pathname !== '/reset' && pathname !== '/step' && pathname !== '/stop')) {
      json(res, 404, { code: 'not_found', error: 'route not found' });
      return;
    }

    const client = validateClientId(headerValue(req, 'x-training-client'));
    if (!client.ok) {
      json(res, 400, { code: 'invalid', error: client.reasons[0] ?? 'invalid X-Training-Client', reasons: client.reasons });
      return;
    }

    const bodyResult = await readJsonBody(req);
    if (!bodyResult.ok) {
      json(res, bodyResult.status ?? 400, { code: bodyResult.status === 413 ? 'too_large' : 'invalid', error: bodyResult.message });
      return;
    }
    const body = bodyResult.value as Record<string, unknown>;

    try {
      if (pathname === '/reset') {
        const validation = validateResetBody(body);
        if (!validation.ok) {
          json(res, 400, { code: 'invalid', error: 'invalid reset body', reasons: validation.reasons });
          return;
        }
        const response = await options.controller.reset({ ...validation.value, clientId: client.value });
        json(res, 200, response);
        return;
      }
      if (pathname === '/step') {
        const validation = validateStepBody(body);
        if (!validation.ok) {
          json(res, 400, { code: 'invalid', error: 'invalid step body', reasons: validation.reasons });
          return;
        }
        const response = await options.controller.step({ ...validation.value, clientId: client.value });
        json(res, 200, response);
        return;
      }
      const response = await options.controller.stop(client.value);
      json(res, 200, response);
    } catch (err) {
      if (err instanceof RlRequestError) {
        json(res, err.status, { code: err.code, error: err.message, reasons: err.reasons });
        return;
      }
      const message = err instanceof Error ? err.message : String(err);
      log('rl bridge request failed', { path: pathname, method, error: message });
      json(res, 500, { code: 'internal', error: 'internal error' });
    }
  };

  const serverUrl = (): string => {
    const port = boundPort || requestedPort;
    return `http://${host}:${port}`;
  };

  return {
    async listen(): Promise<{ host: string; port: number; url: string }> {
      if (server) return { host, port: boundPort, url: serverUrl() };
      const httpServer = createServer((req, res) => {
        void handle(req, res).catch((err: unknown) => {
          log('rl bridge handler crashed', { error: err instanceof Error ? err.message : String(err) });
          if (!res.headersSent) json(res, 500, { code: 'internal', error: 'internal error' });
          else res.destroy();
        });
      });
      httpServer.headersTimeout = 15000;
      httpServer.requestTimeout = 30000;
      await new Promise<void>((resolvePromise, rejectPromise) => {
        httpServer.once('error', rejectPromise);
        httpServer.listen(requestedPort, host, () => {
          httpServer.removeListener('error', rejectPromise);
          resolvePromise();
        });
      });
      const address = httpServer.address();
      boundPort = typeof address === 'object' && address ? address.port : requestedPort;
      server = httpServer;
      return { host, port: boundPort, url: serverUrl() };
    },
    async close(): Promise<void> {
      const current = server;
      server = null;
      if (!current) return;
      await new Promise<void>((resolvePromise) => {
        current.close(() => resolvePromise());
        current.closeAllConnections?.();
      });
    },
    url(): string {
      return serverUrl();
    },
  };
}

// ---------------------------------------------------------------------------
// main() — runnable only as `node dist/src/rl/server.js`
// ---------------------------------------------------------------------------

function parseProperties(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const raw of text.replace(/\r\n?/g, '\n').split('\n')) {
    const line = raw.trim();
    if (line === '' || line.startsWith('#') || line.startsWith('!')) continue;
    const match = /^([^:=\s][^:=]*?)\s*[:=]\s*(.*)$/.exec(line);
    if (!match) continue;
    out[match[1]?.trim() ?? ''] = match[2]?.trim() ?? '';
  }
  return out;
}

export interface RlRconSettings {
  host: string;
  port: number;
  password: string;
  passwordSource: string;
}

/**
 * Password precedence for the training bridge: MC_RL_RCON_PASSWORD, then
 * MC_RCON_PASSWORD (which is why the runbook says to clear it in the training
 * shell), then `.server-rl/server.properties`, then MC_RL_RCON_PASSWORD_FILE.
 * Only the source path is ever logged.
 */
export function resolveRconSettings(env: NodeJS.ProcessEnv = process.env, root = ROOT): RlRconSettings {
  const host = env.MC_RL_RCON_HOST?.trim() || RL_TRAINING_RCON.host;
  const port = Number(env.MC_RL_RCON_PORT ?? RL_TRAINING_RCON.port);
  const envPassword = env.MC_RL_RCON_PASSWORD?.trim() || env.MC_RCON_PASSWORD?.trim() || '';
  if (envPassword) {
    return { host, port: Number.isFinite(port) ? port : RL_TRAINING_RCON.port, password: envPassword, passwordSource: 'environment' };
  }
  const propertiesPath = resolve(root, '.server-rl', 'server.properties');
  try {
    const password = parseProperties(readFileSync(propertiesPath, 'utf8'))['rcon.password'] ?? '';
    if (password) {
      return { host, port: Number.isFinite(port) ? port : RL_TRAINING_RCON.port, password, passwordSource: propertiesPath };
    }
  } catch {
    // fall through to the explicit password file
  }
  const passwordFile = env.MC_RL_RCON_PASSWORD_FILE ? resolve(env.MC_RL_RCON_PASSWORD_FILE) : '';
  if (passwordFile && existsSync(passwordFile)) {
    const password = readFileSync(passwordFile, 'utf8').trim();
    if (password) {
      return { host, port: Number.isFinite(port) ? port : RL_TRAINING_RCON.port, password, passwordSource: passwordFile };
    }
  }
  return { host, port: Number.isFinite(port) ? port : RL_TRAINING_RCON.port, password: '', passwordSource: 'missing' };
}

export interface RlMainOptions {
  env?: NodeJS.ProcessEnv;
  log?: (message: string, extra?: Record<string, unknown>) => void;
}

export async function main(options: RlMainOptions = {}): Promise<void> {
  const env = options.env ?? process.env;
  const log =
    options.log ??
    ((message: string, extra?: Record<string, unknown>) => {
      console.log(JSON.stringify({ ts: new Date().toISOString(), message, ...(extra ?? {}) }));
    });

  const tokenInfo = resolveRlToken({ env });
  if (!tokenInfo.token) throw new Error('RL bridge token is empty (set MC_RL_TOKEN or fix the token file)');
  const httpHost = env.MC_RL_HOST?.trim() || DEFAULT_RL_HTTP_HOST;
  const httpPort = Number(env.MC_RL_PORT ?? DEFAULT_RL_HTTP_PORT);
  if (!Number.isInteger(httpPort) || httpPort < 1 || httpPort > 65535) {
    throw new Error(`MC_RL_PORT must be an integer 1..65535, got ${JSON.stringify(env.MC_RL_PORT)}`);
  }
  const serverHost = env.MC_RL_SERVER_HOST?.trim() || RL_TRAINING_SERVER.host;
  const serverPort = Number(env.MC_RL_SERVER_PORT ?? RL_TRAINING_SERVER.port);
  const version = env.MC_RL_VERSION?.trim() || env.MC_VERSION?.trim() || DEFAULT_MC_VERSION;
  const username = env.MC_RL_USERNAME?.trim() || 'RLFighter';
  const rconSettings = resolveRconSettings(env);
  if (!rconSettings.password) {
    throw new Error('RL RCON password not found (set MC_RL_RCON_PASSWORD or .server-rl/server.properties)');
  }

  const mineflayer = (await import('mineflayer')) as unknown as { createBot?: (opts: any) => any; default?: { createBot?: (opts: any) => any } };
  const createBot = mineflayer.createBot ?? mineflayer.default?.createBot;
  if (typeof createBot !== 'function') throw new Error('mineflayer.createBot unavailable');
  log('rl bridge connecting training bot', { host: serverHost, port: serverPort, username, version });
  const bot: any = createBot({
    host: serverHost,
    port: serverPort,
    version,
    username,
    auth: 'offline',
    // Auto-respawn on purpose: with respawn:false a body that died in a
    // previous session logs in dead and never emits `spawn`, wedging every
    // reset (503) and eventually the keep-alive. The death latch is driven by
    // the `death`/`health` events in the controller, not by "health stayed 0",
    // so automatic respawn does not erase an episode's death.
    respawn: true,
    // The training bot is sometimes idle for several minutes between runs;
    // the default 30 s keep-alive watchdog then kills an otherwise healthy
    // bridge. Five minutes still detects a genuinely dead connection while
    // tolerating scheduler/GC stalls on this machine.
    checkTimeoutInterval: 5 * 60 * 1000,
  });

  await new Promise<void>((resolvePromise, rejectPromise) => {
    const timer = setTimeout(() => {
      clearInterval(deathPoll);
      rejectPromise(new Error('training bot spawn timed out after 20000ms'));
    }, 20000);
    timer.unref?.();
    // With respawn:false a body that died in a previous session logs in dead and
    // never emits `spawn`. The bridge must recover explicitly before it can own
    // an episode; otherwise every restart would hang for 20s and exit.
    let respawnRequested = false;
    const requestRespawn = (): void => {
      if (respawnRequested) return;
      respawnRequested = true;
      try {
        (bot as any).respawn?.();
        log('training bot was dead on login; explicit respawn requested');
      } catch (err) {
        log('explicit respawn failed', { error: err instanceof Error ? err.message : String(err) });
      }
    };
    bot.once('death', requestRespawn);
    const deathPoll = setInterval(() => {
      if (typeof bot.health === 'number' && bot.health <= 0) requestRespawn();
      // A dead-screen client can be alive server-side without emitting a second
      // `spawn`; accept the live body instead of waiting out the 20s timeout.
      if (bot.entity && typeof bot.health === 'number' && bot.health > 0) {
        clearTimeout(timer);
        clearInterval(deathPoll);
        resolvePromise();
      }
    }, 500);
    deathPoll.unref?.();
    bot.once('spawn', () => {
      clearTimeout(timer);
      clearInterval(deathPoll);
      resolvePromise();
    });
    bot.once('error', (err: Error) => {
      clearTimeout(timer);
      clearInterval(deathPoll);
      rejectPromise(err);
    });
    bot.once('end', () => {
      clearTimeout(timer);
      clearInterval(deathPoll);
      rejectPromise(new Error('training bot connection ended before spawn'));
    });
  });

  // Post-spawn the bridge must not pretend to be ready after the game dropped
  // the connection (a sleeping laptop / server restart leaves a zombie socket:
  // physics ticks stop and every reset then fails with "tick wait timed out").
  // Exit so a supervisor restarts the bridge and re-establishes the body.
  const onDisconnect = (reason: unknown): void => {
    log('training bot disconnected; exiting so the bridge can be restarted', {
      reason: reason instanceof Error ? reason.message : String(reason),
    });
    const timer = setTimeout(() => process.exit(1), 50);
    timer.unref?.();
  };
  bot.once('end', onDisconnect);
  bot.once('kicked', onDisconnect);

  const { TaskScheduler } = (await import('../core/scheduler.js')) as unknown as {
    TaskScheduler: new (deps: any) => any;
  };
  const { buildObservation } = await import('../core/observation.js');
  let scheduler: any = null;
  const observation = () =>
    buildObservation(bot, {
      hostPlayer: username,
      sessionId: () => {
        try {
          return scheduler ? String(scheduler.sessionId()) : 'rl-unknown';
        } catch {
          return 'rl-unknown';
        }
      },
      log,
    });
  const { rlCombatEpisodeSkill } = await import('./episodeSkill.js');
  scheduler = new TaskScheduler({
    bot,
    hostPlayer: username,
    observation,
    skillLookup: (id: string) => (id === rlCombatEpisodeSkill.id ? rlCombatEpisodeSkill : undefined),
    cleanupMs: 3000,
    log,
  });

  const journalPath = resolve(ROOT, 'rl', 'runs', 'bridge-episodes.jsonl');
  mkdirSync(dirname(journalPath), { recursive: true });
  const controller = new RlEpisodeController({
    bot,
    scheduler,
    rcon: defaultRconPort,
    rconTarget: { host: rconSettings.host, port: rconSettings.port, password: rconSettings.password },
    playerName: username,
    journalPath,
    server: { host: serverHost, port: serverPort },
    log,
  });
  const rlServer = createRlServer({ controller, token: tokenInfo.token, port: httpPort, host: httpHost, log });

  const shutdown = async (signal: string): Promise<void> => {
    log('rl bridge shutting down', { signal });
    try {
      await rlServer.close();
    } catch {
      // ignore
    }
    controller.close();
    try {
      bot.quit('rl-shutdown');
    } catch {
      // ignore
    }
  };
  process.once('SIGINT', () => {
    void shutdown('SIGINT').then(() => process.exit(0));
  });
  process.once('SIGTERM', () => {
    void shutdown('SIGTERM').then(() => process.exit(0));
  });

  const bound = await rlServer.listen();
  log('rl bridge listening', {
    url: bound.url,
    tokenFile: tokenInfo.tokenFile,
    tokenFileGenerated: tokenInfo.generated,
    trainingServer: { host: serverHost, port: serverPort },
    // The password and token values are deliberately never logged.
    rconPasswordSource: rconSettings.passwordSource,
  });
  log('rl bridge protocol', { protocolVersion: RL_PROTOCOL_VERSION, actionNvec: [...RL_ACTION_NVEC] });
}

const modulePath = fileURLToPath(import.meta.url);
const invokedPath = process.argv[1] ? resolve(process.argv[1]) : '';
if (invokedPath === modulePath) {
  void main().catch((err: unknown) => {
    const message = err instanceof Error ? err.message : String(err);
    console.error(JSON.stringify({ ts: new Date().toISOString(), message: 'rl bridge failed to start', error: message }));
    process.exit(1);
  });
}
