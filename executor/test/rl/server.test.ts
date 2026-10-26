import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  RL_ACTION_NVEC,
  RL_FEATURE_NAMES,
  RL_OBSERVATION_SIZE,
  RL_PROTOCOL_VERSION,
  RL_TASK_INFO,
} from '../../src/rl/contract.js';
import {
  RlConflictError,
  RlUnavailableError,
  type RlHealth,
  type RlInfo,
  type RlResetResponse,
  type RlStepResponse,
} from '../../src/rl/controller.js';
import { createRlServer, resolveRconSettings, resolveRlToken, type RlControllerPort } from '../../src/rl/server.js';

const TOKEN = 'test-token-value';
const CLIENT = 'client-AAAAAAAA';

function baseInfo(overrides: Partial<RlInfo> = {}): RlInfo {
  return {
    episodeId: 'rl-1-42',
    stepId: 0,
    task: 'duel',
    stage: 'stationary',
    seed: 42,
    rewardComponents: {},
    controlTicks: 0,
    death: false,
    killConfirmed: false,
    featureNames: RL_FEATURE_NAMES,
    episodeTicks: 0,
    terminated: false,
    truncated: false,
    reason: null,
    selfHealth: 20,
    targetHealth: 20,
    opponent: null,
    outOfArena: false,
    invalidAttack: false,
    success: false,
    goalDistance: 0,
    ...overrides,
  };
}

class FakeController implements RlControllerPort {
  resetRequests: Array<{ seed?: number; stage?: 'stationary' | 'pursuit'; task?: 'duel' | 'navigate'; clientId: string }> = [];
  stepRequests: Array<{ episodeId: string; stepId: number; action: number[]; clientId: string }> = [];
  stopClients: string[] = [];
  resetError: Error | null = null;
  stepError: Error | null = null;
  closed = false;

  async reset(req: { seed?: number; stage?: 'stationary' | 'pursuit'; task?: 'duel' | 'navigate'; clientId: string }): Promise<RlResetResponse> {
    this.resetRequests.push(req);
    if (this.resetError) throw this.resetError;
    return {
      observation: new Array(RL_OBSERVATION_SIZE).fill(0),
      info: baseInfo({ seed: req.seed ?? 42, stage: req.stage ?? 'stationary', task: req.task ?? 'duel' }),
    };
  }

  async step(req: { episodeId: string; stepId: number; action: number[]; clientId: string }): Promise<RlStepResponse> {
    this.stepRequests.push(req);
    if (this.stepError) throw this.stepError;
    return {
      observation: new Array(RL_OBSERVATION_SIZE).fill(0.5),
      reward: -0.01,
      terminated: false,
      truncated: false,
      info: baseInfo({ episodeId: req.episodeId, stepId: req.stepId }),
    };
  }

  async stop(clientId: string): Promise<{ stopped: true }> {
    this.stopClients.push(clientId);
    return { stopped: true };
  }

  health(): RlHealth {
    return {
      protocolVersion: RL_PROTOCOL_VERSION,
      ready: true,
      fullReady: false,
      observationSize: RL_OBSERVATION_SIZE,
      actionNvec: [...RL_ACTION_NVEC],
      actionTicks: 4,
      actionTickMode: 'hold-minimum-variable-step',
      featureNames: RL_FEATURE_NAMES,
      tasks: RL_TASK_INFO.map((task) => ({ ...task, stages: [...task.stages], actionNvec: [...task.actionNvec], featureNames: [...task.featureNames] })),
      ownerActive: false,
      server: { host: '127.0.0.1', port: 25567 },
      isolated: true,
      reason: null,
    };
  }
}

async function startServer(controller = new FakeController()) {
  const logs: string[] = [];
  const server = createRlServer({
    controller,
    token: TOKEN,
    port: 0,
    host: '127.0.0.1',
    log: (message) => logs.push(message),
  });
  const bound = await server.listen();
  return { server, controller, logs, url: bound.url, port: bound.port };
}

function headers(extra: Record<string, string> = {}): Record<string, string> {
  return { 'X-Training-Token': TOKEN, 'content-type': 'application/json', ...extra };
}

test('every route requires the training token', async () => {
  const ctx = await startServer();
  try {
    const routes: Array<[string, string]> = [
      ['GET', '/health'],
      ['POST', '/reset'],
      ['POST', '/step'],
      ['POST', '/stop'],
    ];
    for (const [method, path] of routes) {
      const response = await fetch(`${ctx.url}${path}`, { method });
      assert.equal(response.status, 401, `${method} ${path} without a token must be 401`);
    }
    const wrong = await fetch(`${ctx.url}/health`, { headers: { 'X-Training-Token': `${TOKEN}x` } });
    assert.equal(wrong.status, 401);
  } finally {
    await ctx.server.close();
  }
});

test('health is only reachable with the token and reports the protocol', async () => {
  const ctx = await startServer();
  try {
    const response = await fetch(`${ctx.url}/health`, { headers: headers() });
    assert.equal(response.status, 200);
    const body = (await response.json()) as any;
    assert.equal(body.protocolVersion, 'mc-rl-v2');
    assert.equal(body.observationSize, RL_OBSERVATION_SIZE);
    assert.equal(body.ready, true);
    assert.equal(body.isolated, true);
    assert.ok(ctx.port > 0);
    assert.equal(ctx.url, `http://127.0.0.1:${ctx.port}`);
  } finally {
    await ctx.server.close();
  }
});

test('POST routes require a valid X-Training-Client', async () => {
  const ctx = await startServer();
  try {
    const missing = await fetch(`${ctx.url}/reset`, {
      method: 'POST',
      headers: { 'X-Training-Token': TOKEN, 'content-type': 'application/json' },
      body: JSON.stringify({ seed: 42 }),
    });
    assert.equal(missing.status, 400);
    const short = await fetch(`${ctx.url}/reset`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': 'short' }),
      body: JSON.stringify({ seed: 42 }),
    });
    assert.equal(short.status, 400);
    assert.equal(ctx.controller.resetRequests.length, 0);
  } finally {
    await ctx.server.close();
  }
});

test('reset and step forward the client id from the header', async () => {
  const ctx = await startServer();
  try {
    const reset = await fetch(`${ctx.url}/reset`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: JSON.stringify({ seed: 42, stage: 'pursuit' }),
    });
    assert.equal(reset.status, 200);
    const resetBody = (await reset.json()) as any;
    assert.equal(resetBody.observation.length, RL_OBSERVATION_SIZE);
    assert.equal(resetBody.info.stepId, 0);
    assert.deepEqual(ctx.controller.resetRequests[0], { seed: 42, stage: 'pursuit', task: 'duel', clientId: CLIENT });

    const step = await fetch(`${ctx.url}/step`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: JSON.stringify({ episodeId: 'rl-1-42', stepId: 1, action: [0, 0, 0, 0, 0, 0, 0, 0] }),
    });
    assert.equal(step.status, 200);
    const stepBody = (await step.json()) as any;
    assert.equal(stepBody.reward, -0.01);
    assert.equal(stepBody.info.stepId, 1);
    assert.deepEqual(ctx.controller.stepRequests[0], {
      episodeId: 'rl-1-42',
      stepId: 1,
      action: [0, 0, 0, 0, 0, 0, 0, 0],
      clientId: CLIENT,
    });

    const stop = await fetch(`${ctx.url}/stop`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: JSON.stringify({}),
    });
    assert.equal(stop.status, 200);
    assert.deepEqual(await stop.json(), { stopped: true });
    assert.deepEqual(ctx.controller.stopClients, [CLIENT]);
  } finally {
    await ctx.server.close();
  }
});

test('owner conflicts are 409 and unready controllers are 503', async () => {
  const conflict = await startServer();
  try {
    conflict.controller.resetError = new RlConflictError('owned by another client');
    const response = await fetch(`${conflict.url}/reset`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: JSON.stringify({ seed: 42 }),
    });
    assert.equal(response.status, 409);
    const body = (await response.json()) as any;
    assert.equal(body.code, 'conflict');
  } finally {
    await conflict.server.close();
  }

  const unready = await startServer();
  try {
    unready.controller.resetError = new RlUnavailableError('bot not ready');
    const response = await fetch(`${unready.url}/reset`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: JSON.stringify({ seed: 42 }),
    });
    assert.equal(response.status, 503);
  } finally {
    await unready.server.close();
  }
});

test('bodies are limited to 8192 bytes and must be JSON objects', async () => {
  const ctx = await startServer();
  try {
    const tooLarge = await fetch(`${ctx.url}/reset`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: JSON.stringify({ seed: 42, padding: 'x'.repeat(9000) }),
    });
    assert.equal(tooLarge.status, 413);

    const arrayBody = await fetch(`${ctx.url}/reset`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: JSON.stringify([1, 2, 3]),
    });
    assert.equal(arrayBody.status, 400);

    const invalidJson = await fetch(`${ctx.url}/reset`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: '{not json',
    });
    assert.equal(invalidJson.status, 400);
    assert.equal(ctx.controller.resetRequests.length, 0);
  } finally {
    await ctx.server.close();
  }
});

test('invalid step bodies are rejected with 400 before the controller runs', async () => {
  const ctx = await startServer();
  try {
    for (const body of [
      { episodeId: 'rl-1-42', stepId: 1, action: [9, 0, 0, 0, 0, 0] },
      { episodeId: 'rl-1-42', stepId: 0, action: [0, 0, 0, 0, 0, 0] },
      { stepId: 1, action: [0, 0, 0, 0, 0, 0] },
    ]) {
      const response = await fetch(`${ctx.url}/step`, {
        method: 'POST',
        headers: headers({ 'X-Training-Client': CLIENT }),
        body: JSON.stringify(body),
      });
      assert.equal(response.status, 400);
    }
    assert.equal(ctx.controller.stepRequests.length, 0);
  } finally {
    await ctx.server.close();
  }
});

test('unknown routes are 404 and GET on a POST route is not allowed', async () => {
  const ctx = await startServer();
  try {
    const missing = await fetch(`${ctx.url}/nope`, { headers: headers() });
    assert.equal(missing.status, 404);
    const wrongMethod = await fetch(`${ctx.url}/reset`, { headers: headers() });
    assert.equal(wrongMethod.status, 404);
    const postHealth = await fetch(`${ctx.url}/health`, { method: 'POST', headers: headers({ 'X-Training-Client': CLIENT }) });
    assert.equal(postHealth.status, 404);
  } finally {
    await ctx.server.close();
  }
});

test('token file is generated with 32 random bytes and never logged', () => {
  const dir = mkdtempSync(join(tmpdir(), 'mc-rl-token-'));
  try {
    const first = resolveRlToken({ env: {}, root: dir });
    assert.equal(first.generated, true);
    const stored = readFileSync(first.tokenFile, 'utf8').trim();
    assert.equal(stored.length, 43, '32 bytes base64url is 43 characters');
    assert.equal(first.token, stored);
    assert.equal(statSync(first.tokenFile).mode & 0o777, 0o600);

    const second = resolveRlToken({ env: {}, root: dir });
    assert.equal(second.generated, false);
    assert.equal(second.token, first.token);

    const envToken = resolveRlToken({ env: { MC_RL_TOKEN: '  env-token  ' }, root: dir });
    assert.equal(envToken.token, 'env-token');
    assert.equal(envToken.generated, false);

    const customFresh = resolveRlToken({
      env: { MC_RL_TOKEN: 'env-token', MC_RL_TOKEN_FILE: join(dir, 'custom', 'token.txt') },
      root: dir,
    });
    assert.equal(customFresh.generated, true, 'the token file is ensured even when MC_RL_TOKEN is set');
    assert.equal(readFileSync(customFresh.tokenFile, 'utf8').trim().length, 43);
    assert.equal(customFresh.token, 'env-token');

    writeFileSync(join(dir, 'file-token.txt'), 'file-token\n');
    const fileBased = resolveRlToken({ env: { MC_RL_TOKEN: '   ', MC_RL_TOKEN_FILE: join(dir, 'file-token.txt') }, root: dir });
    assert.equal(fileBased.token, 'file-token');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('createRlServer refuses an empty token', () => {
  assert.throws(() => createRlServer({ controller: new FakeController(), token: '   ', port: 0 }), /non-empty training token/);
});

test('RCON settings come from .server-rl/server.properties with the documented env precedence', () => {
  const dir = mkdtempSync(join(tmpdir(), 'mc-rl-rcon-'));
  try {
    const propertiesPath = join(dir, '.server-rl', 'server.properties');
    mkdirSync(join(dir, '.server-rl'), { recursive: true });
    writeFileSync(propertiesPath, 'rcon.port=25576\nrcon.password=file-secret\n');
    const fromFile = resolveRconSettings({}, dir);
    assert.equal(fromFile.password, 'file-secret');
    assert.equal(fromFile.passwordSource, propertiesPath);
    assert.equal(fromFile.port, 25576);

    const explicit = resolveRconSettings({ MC_RL_RCON_PASSWORD: 'rl-env-secret' }, dir);
    assert.equal(explicit.password, 'rl-env-secret');
    assert.equal(explicit.passwordSource, 'environment');

    const inherited = resolveRconSettings({ MC_RCON_PASSWORD: 'formal-env-secret' }, dir);
    assert.equal(inherited.password, 'formal-env-secret', 'MC_RCON_PASSWORD still shadows the file (runbook pitfall)');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('server logs never contain the token value', async () => {
  const ctx = await startServer();
  try {
    await fetch(`${ctx.url}/health`, { headers: headers() });
    await fetch(`${ctx.url}/reset`, {
      method: 'POST',
      headers: headers({ 'X-Training-Client': CLIENT }),
      body: JSON.stringify({ bad: 'shape'.repeat(5) }),
    });
    assert.ok(ctx.logs.every((line) => !line.includes(TOKEN)));
  } finally {
    await ctx.server.close();
  }
});
