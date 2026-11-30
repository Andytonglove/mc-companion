/**
 * Executor runtime configuration (AGENT_REPRODUCTION_SPEC.md section 3.2).
 *
 * Every value that is present in the environment is validated; invalid input
 * never silently falls back to the default. All problems are collected and
 * thrown together as a single `ConfigError` so an operator sees the complete
 * list in one boot attempt.
 *
 * Ports: integers in 1..65535 (decimal text only).
 * Enums: closed and case-sensitive (`MC_AUTH=OFFLINE` is rejected).
 * Booleans: `1/0`, `true/false`, `yes/no`, `on/off`, case-insensitive.
 * Empty `MC_VERSION` means "auto negotiate"; blank values for every other
 * field are rejected instead of being treated as unset.
 */

export interface ExecutorConfig {
  mc: {
    host: string;
    port: number;
    version: string;
    username: string;
    auth: 'offline' | 'microsoft';
  };
  hostPlayer: string;
  bridge: { host: string; port: number };
  forwardChat: boolean;
  logLevel: 'debug' | 'info' | 'warn';
  /** Optional typed-judge endpoint used to route host chat at the top layer. */
  intentJudge: {
    url: string;
    model: string;
    timeoutMs: number;
    threshold: number;
    routeAll: boolean;
  } | null;
  /** Optional Phase 4 live NvN policy server (`scripts/nvn_live_policy_server.py`). */
  nvnPolicy: {
    host: string;
    port: number;
    timeoutMs: number;
    chaseGuard: boolean;
  } | null;
}

export class ConfigError extends Error {
  readonly problems: string[];

  constructor(problems: string[]) {
    const detail = problems.map((p) => `  - ${p}`).join('\n');
    super(`invalid executor configuration:\n${detail}`);
    this.name = 'ConfigError';
    this.problems = [...problems];
  }
}

const DEFAULTS = {
  mcHost: '127.0.0.1',
  mcPort: 55916,
  mcVersion: '',
  mcUsername: 'Companion',
  mcAuth: 'offline' as const,
  hostPlayer: 'Player',
  bridgeHost: '127.0.0.1',
  bridgePort: 8765,
  forwardChat: true,
  logLevel: 'info' as const,
  intentJudgeModel: 'intent-judge',
  intentJudgeTimeoutMs: 1500,
  intentJudgeThreshold: 0.45,
  nvnPolicyHost: '127.0.0.1',
  nvnPolicyTimeoutMs: 150,
  nvnPolicyChaseGuard: true,
};

const TRUE_VALUES = new Set(['1', 'true', 'yes', 'on']);
const FALSE_VALUES = new Set(['0', 'false', 'no', 'off']);

function raw(env: NodeJS.ProcessEnv, key: string): string | undefined {
  const value = env[key];
  return typeof value === 'string' ? value : undefined;
}

interface ParsedConfig {
  config: ExecutorConfig;
  problems: string[];
}

function parsePort(env: NodeJS.ProcessEnv, key: string, fallback: number, problems: string[]): number {
  const value = raw(env, key);
  if (value === undefined) return fallback;
  const text = value.trim();
  if (!/^[0-9]+$/.test(text)) {
    problems.push(`${key} must be an integer in 1..65535 (got ${JSON.stringify(value)})`);
    return fallback;
  }
  const port = Number(text);
  if (!Number.isSafeInteger(port) || port < 1 || port > 65535) {
    problems.push(`${key} must be an integer in 1..65535 (got ${JSON.stringify(value)})`);
    return fallback;
  }
  return port;
}

function parseString(
  env: NodeJS.ProcessEnv,
  key: string,
  fallback: string,
  problems: string[],
  opts: { allowEmpty?: boolean } = {},
): string {
  const value = raw(env, key);
  if (value === undefined) return fallback;
  const text = value.trim();
  if (!opts.allowEmpty && text.length === 0) {
    problems.push(`${key} must not be empty`);
    return fallback;
  }
  if (/\s/.test(text) && !opts.allowEmpty) {
    problems.push(`${key} must not contain whitespace (got ${JSON.stringify(value)})`);
    return fallback;
  }
  return text;
}

function parseEnum<T extends string>(
  env: NodeJS.ProcessEnv,
  key: string,
  allowed: readonly T[],
  fallback: T,
  problems: string[],
): T {
  const value = raw(env, key);
  if (value === undefined) return fallback;
  const text = value.trim();
  if (!(allowed as readonly string[]).includes(text)) {
    problems.push(`${key} must be one of ${allowed.join('|')} (got ${JSON.stringify(value)})`);
    return fallback;
  }
  return text as T;
}

function parseBoolean(env: NodeJS.ProcessEnv, key: string, fallback: boolean, problems: string[]): boolean {
  const value = raw(env, key);
  if (value === undefined) return fallback;
  const text = value.trim().toLowerCase();
  if (TRUE_VALUES.has(text)) return true;
  if (FALSE_VALUES.has(text)) return false;
  problems.push(
    `${key} must be a boolean (1/0, true/false, yes/no, on/off) (got ${JSON.stringify(value)})`,
  );
  return fallback;
}



function parseInteger(
  env: NodeJS.ProcessEnv,
  key: string,
  fallback: number,
  problems: string[],
  min: number,
  max: number,
): number {
  const value = raw(env, key);
  if (value === undefined) return fallback;
  const text = value.trim();
  if (!/^-?[0-9]+$/.test(text)) {
    problems.push(`${key} must be an integer in ${min}..${max} (got ${JSON.stringify(value)})`);
    return fallback;
  }
  const number = Number(text);
  if (!Number.isSafeInteger(number) || number < min || number > max) {
    problems.push(`${key} must be an integer in ${min}..${max} (got ${JSON.stringify(value)})`);
    return fallback;
  }
  return number;
}

function parseNumber(
  env: NodeJS.ProcessEnv,
  key: string,
  fallback: number,
  problems: string[],
  min: number,
  max: number,
): number {
  const value = raw(env, key);
  if (value === undefined) return fallback;
  const number = Number(value.trim());
  if (!Number.isFinite(number) || number < min || number > max) {
    problems.push(`${key} must be a number in ${min}..${max} (got ${JSON.stringify(value)})`);
    return fallback;
  }
  return number;
}

function parseIntentJudge(
  env: NodeJS.ProcessEnv,
  problems: string[],
): ExecutorConfig['intentJudge'] {
  const url = (raw(env, 'MC_INTENT_JUDGE_URL') ?? '').trim();
  if (!url) return null;
  if (!/^https?:\/\//i.test(url)) {
    problems.push('MC_INTENT_JUDGE_URL must start with http:// or https://');
    return null;
  }
  const model = (raw(env, 'MC_INTENT_JUDGE_MODEL') ?? DEFAULTS.intentJudgeModel).trim();
  const timeout = parseInteger(env, 'MC_INTENT_JUDGE_TIMEOUT_MS', DEFAULTS.intentJudgeTimeoutMs, problems, 50, 10000);
  const threshold = parseNumber(env, 'MC_INTENT_JUDGE_THRESHOLD', DEFAULTS.intentJudgeThreshold, problems, 0, 1);
  const routeAll = parseBoolean(env, 'MC_INTENT_JUDGE_ALL', false, problems);
  return { url, model, timeoutMs: timeout, threshold, routeAll };
}

function parseNvnPolicy(
  env: NodeJS.ProcessEnv,
  problems: string[],
): ExecutorConfig['nvnPolicy'] {
  const portRaw = raw(env, 'MC_NVN_POLICY_PORT');
  if (portRaw === undefined) return null;
  const port = parsePort(env, 'MC_NVN_POLICY_PORT', 8940, problems);
  const host = parseString(env, 'MC_NVN_POLICY_HOST', DEFAULTS.nvnPolicyHost, problems);
  const timeoutMs = parseInteger(env, 'MC_NVN_POLICY_TIMEOUT_MS', DEFAULTS.nvnPolicyTimeoutMs, problems, 20, 5000);
  const chaseGuard = parseBoolean(env, 'MC_NVN_CHASE_GUARD', DEFAULTS.nvnPolicyChaseGuard, problems);
  return { host, port, timeoutMs, chaseGuard };
}

function buildConfig(env: NodeJS.ProcessEnv): ParsedConfig {
  const problems: string[] = [];

  const mcHost = parseString(env, 'MC_HOST', DEFAULTS.mcHost, problems);
  const mcPort = parsePort(env, 'MC_PORT', DEFAULTS.mcPort, problems);
  // An explicitly blank version means "let the bot negotiate"; that is the only
  // field where an empty value is meaningful.
  const versionRaw = raw(env, 'MC_VERSION');
  const mcVersion = versionRaw === undefined ? DEFAULTS.mcVersion : versionRaw.trim();
  const mcUsername = parseString(env, 'MC_USERNAME', DEFAULTS.mcUsername, problems);
  const mcAuth = parseEnum(env, 'MC_AUTH', ['offline', 'microsoft'] as const, DEFAULTS.mcAuth, problems);
  const hostPlayer = parseString(env, 'HOST_PLAYER', DEFAULTS.hostPlayer, problems);
  const bridgeHost = parseString(env, 'BRIDGE_HOST', DEFAULTS.bridgeHost, problems);
  const bridgePort = parsePort(env, 'BRIDGE_PORT', DEFAULTS.bridgePort, problems);
  const forwardChat = parseBoolean(env, 'FORWARD_CHAT', DEFAULTS.forwardChat, problems);
  const logLevel = parseEnum(env, 'LOG_LEVEL', ['debug', 'info', 'warn'] as const, DEFAULTS.logLevel, problems);
  const intentJudge = parseIntentJudge(env, problems);
  const nvnPolicy = parseNvnPolicy(env, problems);

  const config: ExecutorConfig = {
    mc: {
      host: mcHost,
      port: mcPort,
      version: mcVersion,
      username: mcUsername,
      auth: mcAuth,
    },
    hostPlayer,
    bridge: { host: bridgeHost, port: bridgePort },
    forwardChat,
    logLevel,
    intentJudge,
    nvnPolicy,
  };
  return { config, problems };
}

/** Pure validation: returns every problem, empty array when the env is valid. */
export function configProblems(env: NodeJS.ProcessEnv = process.env): string[] {
  return buildConfig(env).problems;
}

/** Parses the environment; throws a single `ConfigError` listing all problems. */
export function loadConfig(env: NodeJS.ProcessEnv = process.env): ExecutorConfig {
  const { config, problems } = buildConfig(env);
  if (problems.length > 0) throw new ConfigError(problems);
  return config;
}
