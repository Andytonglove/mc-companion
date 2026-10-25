#!/usr/bin/env node
// Acceptance for the isolated RL bridge (protocolVersion mc-rl-v2).
//
//   node tools/verify-rl-live.mjs                      # no kill; fatal-damage checks SKIPPED
//   node tools/verify-rl-live.mjs --allow-rcon-kill    # real /kill RLFighter on .server-rl
//
// Requirements checked:
//   * no token => 401; a second client owner => 409
//   * reset returns a finite 48-dim observation
//   * step contract (48-dim obs, finite reward, boolean flags, stepId)
//   * replaying the last stepId+action returns the identical response (no new action)
//   * conflicting action for the same stepId and a stale episode => 409 while the
//     current legal episode can still step
//   * fatal damage (RCON kill) locks selfHealth to 0, terminates the episode once,
//     and an explicit reset recovers and can step (skipped without --allow-rcon-kill)
//
// Deviations (documented on purpose):
//   * The bridge token is hard-read from rl/runs/bridge-token.txt; MC_RL_TOKEN /
//     MC_RL_TOKEN_FILE are intentionally not honoured.
//   * The kill uses .server-rl/server.properties and passes the password
//     explicitly, so a stray MC_RCON_PASSWORD cannot redirect the kill to the
//     formal server. It refuses to run the kill if the RL port is not 25576.
//   * "termination logged once" is verified through the idempotent replay
//     identity; the bridge does not expose its episode log over HTTP.
//
// The bridge must be idle (no trainer/evaluator). The tool stops its own owner at
// the end and writes validation/rl-live-verification.json.

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';

import { assertNodeVersion, REPO_ROOT } from './start-server.mjs';
import { parseProperties, rconCommand } from './rcon.mjs';

const DEFAULT_BASE_URL = 'http://127.0.0.1:8890';
const DEFAULT_OUT = path.join(REPO_ROOT, 'validation', 'rl-live-verification.json');
const TOKEN_FILE = path.join(REPO_ROOT, 'rl', 'runs', 'bridge-token.txt');
const RL_PROPERTIES_FILE = path.join(REPO_ROOT, '.server-rl', 'server.properties');
const RL_RCON_HOST = '127.0.0.1';
const RL_RCON_PORT = 25576;
const RL_ACCOUNT = 'RLFighter';
const OBSERVATION_SIZE = 48;
const REQUEST_TIMEOUT_MS = 15000;

function usage() {
  return [
    'Usage: node tools/verify-rl-live.mjs [options]',
    '',
    '  --base-url <url>     RL bridge URL (default http://127.0.0.1:8890, loopback only)',
    '  --allow-rcon-kill    allow the real `kill RLFighter` on .server-rl',
    '  --out <path>         evidence report (default validation/rl-live-verification.json)',
    '  --help',
    '',
    'Never run this against the formal server. The token is read from',
    'rl/runs/bridge-token.txt (MC_RL_TOKEN is deliberately ignored).',
  ].join('\n');
}

function parseArgs(argv) {
  const options = { baseUrl: DEFAULT_BASE_URL, allowRconKill: false, out: DEFAULT_OUT, help: false };
  const take = (index) => {
    const value = argv[index + 1];
    if (value === undefined) throw new Error(`missing value for ${argv[index]}`);
    return value;
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--base-url') { options.baseUrl = take(i); i += 1; }
    else if (arg === '--allow-rcon-kill') options.allowRconKill = true;
    else if (arg === '--out') { options.out = take(i); i += 1; }
    else if (arg === '--help' || arg === '-h') options.help = true;
    else throw new Error(`unknown option ${arg} (see --help)`);
  }
  return options;
}

function isLoopbackHostname(hostname) {
  const host = String(hostname ?? '').toLowerCase().replace(/^\[/, '').replace(/\]$/, '');
  return host === 'localhost' || host === '::1' || host.startsWith('127.');
}

function normalizeBaseUrl(raw) {
  let url;
  try {
    url = new URL(String(raw));
  } catch {
    throw new Error(`invalid --base-url: ${raw}`);
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error(`--base-url must be http(s), got ${url.protocol}`);
  }
  if (url.username || url.password) throw new Error('--base-url must not contain userinfo');
  if (url.search) throw new Error('--base-url must not contain a query string');
  if (url.hash) throw new Error('--base-url must not contain a fragment');
  if (!isLoopbackHostname(url.hostname)) {
    throw new Error(`refusing non-loopback RL bridge URL ${url.hostname}; only the local training bridge is allowed`);
  }
  return url.toString().replace(/\/+$/, '');
}

function readBridgeToken() {
  let text;
  try {
    text = fs.readFileSync(TOKEN_FILE, 'utf8').trim();
  } catch (error) {
    throw new Error(
      `cannot read the RL bridge token from ${TOKEN_FILE} (${error.code ?? error.message}). `
      + 'Start the RL bridge first; MC_RL_TOKEN is intentionally not honoured by this tool.',
    );
  }
  if (text === '') throw new Error(`RL bridge token file ${TOKEN_FILE} is empty`);
  return text;
}

function stableStringify(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const keys = Object.keys(value).sort();
  return `{${keys.map((key) => `${JSON.stringify(key)}:${stableStringify(value[key])}`).join(',')}}`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isFiniteObservation(value, expectedSize) {
  return Array.isArray(value)
    && value.length === expectedSize
    && value.every((item) => typeof item === 'number' && Number.isFinite(item) && item >= -1 && item <= 1);
}

function describeObservationProblem(value) {
  if (!Array.isArray(value)) return `observation is ${typeof value}, not an array`;
  if (value.length !== OBSERVATION_SIZE) return `observation length ${value.length} !== ${OBSERVATION_SIZE}`;
  const badIndex = value.findIndex((item) => typeof item !== 'number' || !Number.isFinite(item) || item < -1 || item > 1);
  return badIndex === -1 ? null : `observation[${badIndex}]=${JSON.stringify(value[badIndex])} is not finite in [-1,1]`;
}

async function request(baseUrl, pathname, {
  method = 'GET',
  body,
  token,
  client,
  omitToken = false,
  timeoutMs = REQUEST_TIMEOUT_MS,
  fetchImpl = globalThis.fetch,
} = {}) {
  const headers = {};
  if (!omitToken) headers['X-Training-Token'] = token;
  if (client) headers['X-Training-Client'] = client;
  if (body !== undefined) headers['content-type'] = 'application/json';
  const response = await fetchImpl(`${baseUrl}${pathname}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  });
  const text = await response.text();
  let json;
  try {
    json = text === '' ? null : JSON.parse(text);
  } catch {
    json = undefined;
  }
  return { status: response.status, ok: response.ok, json, text };
}

export async function verifyRlLive({
  baseUrl: rawBaseUrl = DEFAULT_BASE_URL,
  allowRconKill = false,
  out = DEFAULT_OUT,
  fetchImpl = globalThis.fetch,
} = {}) {
  const baseUrl = normalizeBaseUrl(rawBaseUrl);
  const startedAt = new Date().toISOString();
  const checks = [];
  const notes = [];
  const deviations = [
    'bridge token hard-read from rl/runs/bridge-token.txt; MC_RL_TOKEN / MC_RL_TOKEN_FILE are not honoured',
    'RCON kill uses .server-rl/server.properties with an explicit password (MC_RCON_PASSWORD cannot override it)',
    'the bridge does not expose its episode log; "logged once" is evidenced by the idempotent replay identity',
  ];
  const add = (id, status, detail, evidence) => {
    checks.push({ id, status, detail, ...(evidence === undefined ? {} : { evidence }) });
  };
  const rconEvidence = { used: false, host: RL_RCON_HOST, port: RL_RCON_PORT };

  let token = null;
  try {
    token = readBridgeToken();
    add('bridge-token', 'passed', `token loaded from ${path.relative(REPO_ROOT, TOKEN_FILE)} (value hidden)`);
  } catch (error) {
    add('bridge-token', 'failed', error.message);
  }

  const clientA = `verify-a-${crypto.randomUUID()}`;
  const clientB = `verify-b-${crypto.randomUUID()}`;
  let episodeId = null;
  let lastStepId = 0;
  let lastStepResponse = null;
  let ownerActive = false;

  if (token) {
    try {
      const unauth = await request(baseUrl, '/health', { omitToken: true, fetchImpl });
      add(
        'health-without-token',
        unauth.status === 401 ? 'passed' : 'failed',
        unauth.status === 401 ? 'no token => 401' : `expected 401, got HTTP ${unauth.status}`,
      );
    } catch (error) {
      add('health-without-token', 'failed', `request failed: ${error.message}`);
    }

    try {
      const health = await request(baseUrl, '/health', { token, fetchImpl });
      const body = health.json;
      const problems = [];
      if (health.status !== 200) problems.push(`HTTP ${health.status}`);
      if (!body || typeof body !== 'object') problems.push('body is not a JSON object');
      else {
        if (body.protocolVersion !== 'mc-rl-v2') problems.push(`protocolVersion=${JSON.stringify(body.protocolVersion)}`);
        if (body.observationSize !== OBSERVATION_SIZE) problems.push(`observationSize=${JSON.stringify(body.observationSize)}`);
        if (typeof body.ready !== 'boolean') problems.push('ready is not boolean');
      }
      add(
        'health',
        problems.length === 0 ? 'passed' : 'failed',
        problems.length === 0 ? 'mc-rl-v2 / observationSize 48' : problems.join('; '),
        body && typeof body === 'object'
          ? {
            protocolVersion: body.protocolVersion,
            ready: body.ready,
            ownerActive: body.ownerActive,
            observationSize: body.observationSize,
            actionNvec: body.actionNvec,
            actionTicks: body.actionTicks,
          }
          : { status: health.status, text: health.text.slice(0, 300) },
      );
    } catch (error) {
      add('health', 'failed', `request failed: ${error.message}`);
    }

    // ---- reset (owner A) ---------------------------------------------------
    try {
      const reset = await request(baseUrl, '/reset', {
        method: 'POST',
        token,
        client: clientA,
        body: { seed: 42, stage: 'stationary' },
        fetchImpl,
      });
      const body = reset.json;
      const problems = [];
      if (reset.status !== 200) problems.push(`HTTP ${reset.status}`);
      if (!body || typeof body !== 'object') problems.push('body is not a JSON object');
      else {
        const obsProblem = describeObservationProblem(body.observation);
        if (obsProblem) problems.push(obsProblem);
        if (typeof body.info?.episodeId !== 'string' || body.info.episodeId.length === 0) problems.push('info.episodeId missing');
        if (body.info?.stepId !== undefined && body.info.stepId !== 0) problems.push(`info.stepId=${JSON.stringify(body.info.stepId)} (expected 0)`);
      }
      if (problems.length === 0) {
        episodeId = body.info.episodeId;
        ownerActive = true;
        add('reset', 'passed', `reset returned 48-dim observation (episode ${episodeId})`, {
          episodeId,
          observationHead: body.observation.slice(0, 4),
        });
      } else {
        add('reset', 'failed', problems.join('; '), { status: reset.status, text: reset.text.slice(0, 500) });
      }
    } catch (error) {
      add('reset', 'failed', `request failed: ${error.message}`);
    }

    // ---- second client owner => 409 ---------------------------------------
    if (episodeId) {
      try {
        const conflictReset = await request(baseUrl, '/reset', {
          method: 'POST',
          token,
          client: clientB,
          body: { seed: 42, stage: 'stationary' },
          fetchImpl,
        });
        add(
          'owner-conflict',
          conflictReset.status === 409 ? 'passed' : 'failed',
          conflictReset.status === 409
            ? 'a different X-Training-Client owner => 409'
            : `expected 409, got HTTP ${conflictReset.status}`,
        );
      } catch (error) {
        add('owner-conflict', 'failed', `request failed: ${error.message}`);
      }
    } else {
      add('owner-conflict', 'skipped', 'skipped because reset did not establish an owner');
    }

    // ---- step contract -----------------------------------------------------
    const stepBody = (stepId, action, episode = episodeId) => ({ episodeId: episode, stepId, action });
    if (episodeId && ownerActive) {
      try {
        const first = await request(baseUrl, '/step', {
          method: 'POST',
          token,
          client: clientA,
          body: stepBody(1, [0, 0, 0, 0, 0, 0, 0, 0]),
          fetchImpl,
        });
        const body = first.json;
        const problems = [];
        if (first.status !== 200) problems.push(`HTTP ${first.status}`);
        if (!body || typeof body !== 'object') problems.push('body is not a JSON object');
        else {
          const obsProblem = describeObservationProblem(body.observation);
          if (obsProblem) problems.push(obsProblem);
          if (typeof body.reward !== 'number' || !Number.isFinite(body.reward)) problems.push('reward is not a finite number');
          if (typeof body.terminated !== 'boolean' || typeof body.truncated !== 'boolean') problems.push('terminated/truncated are not booleans');
          else if (body.terminated && body.truncated) problems.push('terminated and truncated are both true');
          if (body.info?.episodeId !== episodeId) problems.push('info.episodeId does not match the reset episode');
          if (body.info?.stepId !== undefined && body.info.stepId !== 1) problems.push(`info.stepId=${JSON.stringify(body.info.stepId)} (expected 1)`);
        }
        if (problems.length === 0) {
          lastStepId = 1;
          lastStepResponse = first;
          add('step', 'passed', 'stepId 1 accepted with the mc-rl-v2 response contract', {
            reward: body.reward,
            terminated: body.terminated,
            truncated: body.truncated,
            observationHead: body.observation.slice(0, 4),
          });
        } else {
          add('step', 'failed', problems.join('; '), { status: first.status, text: first.text.slice(0, 500) });
        }
      } catch (error) {
        add('step', 'failed', `request failed: ${error.message}`);
      }
    } else {
      add('step', 'skipped', 'skipped because no owner/episode was established');
    }

    // ---- duplicate last step returns identical response --------------------
    if (lastStepResponse) {
      try {
        const duplicate = await request(baseUrl, '/step', {
          method: 'POST',
          token,
          client: clientA,
          body: stepBody(lastStepId, [0, 0, 0, 0, 0, 0, 0, 0]),
          fetchImpl,
        });
        const identical = duplicate.status === 200
          && stableStringify(duplicate.json) === stableStringify(lastStepResponse.json);
        add(
          'duplicate-step',
          identical ? 'passed' : 'failed',
          identical
            ? `replaying step ${lastStepId} returned the identical response without a new action`
            : `duplicate replay differed (HTTP ${duplicate.status})`,
          identical ? undefined : { expectedStatus: 200, actualStatus: duplicate.status },
        );
      } catch (error) {
        add('duplicate-step', 'failed', `request failed: ${error.message}`);
      }
    } else {
      add('duplicate-step', 'skipped', 'skipped because there was no successful step to replay');
    }

    // ---- conflicting step => 409, current episode still steps -------------
    if (lastStepResponse) {
      try {
        const conflict = await request(baseUrl, '/step', {
          method: 'POST',
          token,
          client: clientA,
          body: stepBody(lastStepId, [1, 0, 0, 0, 0, 0, 0, 0]),
          fetchImpl,
        });
        add(
          'conflicting-step',
          conflict.status === 409 ? 'passed' : 'failed',
          conflict.status === 409
            ? `different action for stepId ${lastStepId} => 409`
            : `expected 409, got HTTP ${conflict.status}`,
        );
      } catch (error) {
        add('conflicting-step', 'failed', `request failed: ${error.message}`);
      }

      try {
        const stale = await request(baseUrl, '/step', {
          method: 'POST',
          token,
          client: clientA,
          body: stepBody(lastStepId + 1, [0, 0, 0, 0, 0, 0, 0, 0], 'rl-stale-episode-verify'),
          fetchImpl,
        });
        add(
          'stale-episode',
          stale.status === 409 ? 'passed' : 'failed',
          stale.status === 409 ? 'a stale episodeId => 409' : `expected 409, got HTTP ${stale.status}`,
        );
      } catch (error) {
        add('stale-episode', 'failed', `request failed: ${error.message}`);
      }

      try {
        const nextStepId = lastStepId + 1;
        const next = await request(baseUrl, '/step', {
          method: 'POST',
          token,
          client: clientA,
          body: stepBody(nextStepId, [0, 0, 0, 0, 0, 0, 0, 0]),
          fetchImpl,
        });
        const ok = next.status === 200 && next.json?.info?.episodeId === episodeId;
        if (ok) {
          lastStepId = nextStepId;
          lastStepResponse = next;
        }
        add(
          'step-after-conflict',
          ok ? 'passed' : 'failed',
          ok ? `current episode still steps after the 409s (stepId ${nextStepId})` : `expected a legal step, got HTTP ${next.status}`,
        );
      } catch (error) {
        add('step-after-conflict', 'failed', `request failed: ${error.message}`);
      }
    } else {
      add('conflicting-step', 'skipped', 'skipped because there was no successful step');
      add('stale-episode', 'skipped', 'skipped because there was no successful step');
      add('step-after-conflict', 'skipped', 'skipped because there was no successful step');
    }

    // ---- fatal damage via RCON --------------------------------------------
    if (!allowRconKill) {
      add('fatal-damage', 'skipped', 'skipped: --allow-rcon-kill was not passed (no real side effect)');
      add('termination-logged-once', 'skipped', 'skipped together with fatal-damage');
    } else if (!episodeId || !lastStepResponse) {
      add('fatal-damage', 'skipped', 'skipped because no active episode could be killed');
      add('termination-logged-once', 'skipped', 'skipped together with fatal-damage');
    } else {
      let password = null;
      let portOk = false;
      try {
        if (!fs.existsSync(RL_PROPERTIES_FILE)) {
          throw new Error(`missing ${RL_PROPERTIES_FILE}`);
        }
        const properties = parseProperties(fs.readFileSync(RL_PROPERTIES_FILE, 'utf8'));
        portOk = properties['rcon.port'] === String(RL_RCON_PORT);
        password = properties['rcon.password'];
        if (!portOk) {
          throw new Error(`.server-rl rcon.port is ${JSON.stringify(properties['rcon.port'])}, expected ${RL_RCON_PORT}; refusing to kill`);
        }
        if (typeof password !== 'string' || password.length === 0) {
          throw new Error('.server-rl/server.properties has no rcon.password');
        }
      } catch (error) {
        add('fatal-damage', 'skipped', `RCON kill unavailable: ${error.message}`);
        add('termination-logged-once', 'skipped', 'skipped together with fatal-damage');
      }

      if (password && portOk) {
        try {
          rconEvidence.used = true;
          const output = await rconCommand({
            host: RL_RCON_HOST,
            port: RL_RCON_PORT,
            password,
            command: `kill ${RL_ACCOUNT}`,
          });
          rconEvidence.command = `kill ${RL_ACCOUNT}`;
          rconEvidence.output = output.slice(0, 200);
          add('rcon-kill', 'passed', `RCON kill sent to .server-rl (${RL_RCON_HOST}:${RL_RCON_PORT})`);
        } catch (error) {
          add('rcon-kill', 'failed', `RCON kill failed: ${error.message}`);
        }

        // The bridge observes the health drop on a following tick.
        await sleep(2000);
        let terminal = null;
        let attempts = 0;
        let candidateStepId = lastStepId;
        try {
          while (attempts < 3 && !terminal) {
            attempts += 1;
            candidateStepId += 1;
            const response = await request(baseUrl, '/step', {
              method: 'POST',
              token,
              client: clientA,
              body: stepBody(candidateStepId, [0, 0, 0, 0, 0, 0, 0, 0]),
              fetchImpl,
            });
            const body = response.json;
            if (response.status === 200 && body && typeof body === 'object') {
              if (body.terminated === true && Array.isArray(body.observation) && body.observation[0] === 0) {
                terminal = { response, body, stepId: candidateStepId };
                break;
              }
              break;
            }
            await sleep(300);
          }
        } catch (error) {
          add('fatal-damage', 'failed', `step after kill failed: ${error.message}`);
        }

        if (terminal) {
          lastStepId = terminal.stepId;
          lastStepResponse = terminal.response;
          const problems = [];
          if (terminal.body.observation[0] !== 0) problems.push(`selfHealth=${terminal.body.observation[0]} (expected 0)`);
          if (terminal.body.terminated !== true) problems.push('terminated is not true');
          if (terminal.body.truncated === true) problems.push('truncated is true as well');
          add(
            'fatal-damage',
            problems.length === 0 ? 'passed' : 'failed',
            problems.length === 0
              ? `fatal damage locked selfHealth to 0 and terminated the episode (stepId ${terminal.stepId}, ${attempts} attempt(s))`
              : problems.join('; '),
            {
              stepId: terminal.stepId,
              selfHealth: terminal.body.observation[0],
              terminated: terminal.body.terminated,
              reward: terminal.body.reward,
              infoKeys: terminal.body.info && typeof terminal.body.info === 'object' ? Object.keys(terminal.body.info) : null,
            },
          );

          // Same stepId+action must replay identically (no second termination record / action).
          try {
            const replay = await request(baseUrl, '/step', {
              method: 'POST',
              token,
              client: clientA,
              body: stepBody(terminal.stepId, [0, 0, 0, 0, 0, 0, 0, 0]),
              fetchImpl,
            });
            const identical = replay.status === 200 && stableStringify(replay.json) === stableStringify(terminal.body);
            add(
              'termination-logged-once',
              identical ? 'passed' : 'failed',
              identical
                ? 'terminal replay is identical (single termination record; bridge log not exposed)'
                : `terminal replay differed (HTTP ${replay.status})`,
            );
          } catch (error) {
            add('termination-logged-once', 'failed', `request failed: ${error.message}`);
          }
        } else if (!checks.some((check) => check.id === 'fatal-damage')) {
          add('fatal-damage', 'failed', 'the bridge did not return terminated/selfHealth=0 after the RCON kill');
          add('termination-logged-once', 'skipped', 'skipped because fatal-damage was not observed');
        }
      }
    }

    // ---- explicit reset recovers and can step ------------------------------
    try {
      const reset = await request(baseUrl, '/reset', {
        method: 'POST',
        token,
        client: clientA,
        body: { seed: 43, stage: 'stationary' },
        fetchImpl,
      });
      const body = reset.json;
      const problems = [];
      if (reset.status !== 200) problems.push(`reset HTTP ${reset.status}`);
      if (!body || typeof body !== 'object') problems.push('reset body is not an object');
      else {
        const obsProblem = describeObservationProblem(body.observation);
        if (obsProblem) problems.push(obsProblem);
        else if (!(body.observation[0] > 0)) problems.push(`selfHealth=${body.observation[0]} after reset (expected > 0)`);
        if (typeof body.info?.episodeId !== 'string') problems.push('reset has no new episodeId');
      }
      if (problems.length === 0) {
        episodeId = body.info.episodeId;
        ownerActive = true;
        lastStepId = 0;
        lastStepResponse = null;
        const stepAfter = await request(baseUrl, '/step', {
          method: 'POST',
          token,
          client: clientA,
          body: stepBody(1, [0, 0, 0, 0, 0, 0, 0, 0], episodeId),
          fetchImpl,
        });
        const stepOk = stepAfter.status === 200 && isFiniteObservation(stepAfter.json?.observation, OBSERVATION_SIZE);
        add(
          'reset-recovery',
          stepOk ? 'passed' : 'failed',
          stepOk
            ? `explicit reset recovered (health ${body.observation[0]}) and the new episode can step`
            : `reset succeeded but the new episode could not step (HTTP ${stepAfter.status})`,
          { selfHealthAfterReset: body.observation[0], newEpisodeId: episodeId },
        );
        if (stepOk) {
          lastStepId = 1;
          lastStepResponse = stepAfter;
        }
      } else {
        add('reset-recovery', 'failed', problems.join('; '), { status: reset.status, text: reset.text.slice(0, 500) });
      }
    } catch (error) {
      add('reset-recovery', 'failed', `request failed: ${error.message}`);
    }

    // ---- release this tool's owner ----------------------------------------
    if (ownerActive) {
      try {
        const stopped = await request(baseUrl, '/stop', {
          method: 'POST',
          token,
          client: clientA,
          body: {},
          fetchImpl,
        });
        add(
          'stop',
          stopped.status === 200 && stopped.json?.stopped === true ? 'passed' : 'failed',
          stopped.status === 200 && stopped.json?.stopped === true
            ? 'released the HTTP owner (bridge stays up)'
            : `stop returned HTTP ${stopped.status}`,
        );
      } catch (error) {
        add('stop', 'failed', `request failed: ${error.message}`);
      }
    } else {
      add('stop', 'skipped', 'skipped because no owner was established');
    }
  } else {
    for (const id of [
      'health-without-token', 'health', 'reset', 'owner-conflict', 'step', 'duplicate-step',
      'conflicting-step', 'stale-episode', 'step-after-conflict', 'fatal-damage',
      'termination-logged-once', 'reset-recovery', 'stop',
    ]) {
      add(id, 'skipped', 'skipped because the bridge token could not be read');
    }
  }

  const finishedAt = new Date().toISOString();
  const summary = {
    passed: checks.filter((check) => check.status === 'passed').length,
    failed: checks.filter((check) => check.status === 'failed').length,
    skipped: checks.filter((check) => check.status === 'skipped').length,
  };
  const report = {
    tool: 'verify-rl-live',
    protocolVersion: 'mc-rl-v2',
    startedAt,
    finishedAt,
    baseUrl,
    mode: { allowRconKill },
    rcon: rconEvidence,
    checks,
    summary: { ...summary, ok: summary.failed === 0 },
    notes,
    deviations,
  };

  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, `${JSON.stringify(report, null, 2)}\n`, { mode: 0o644 });
  console.log(JSON.stringify(report, null, 2));
  process.stderr.write(`verify-rl-live: evidence written to ${out}\n`);
  return summary.failed === 0 ? 0 : 1;
}

export async function verifyRlLiveMain(argv = process.argv.slice(2)) {
  assertNodeVersion(22);
  const options = parseArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }
  return verifyRlLive({
    baseUrl: options.baseUrl,
    allowRconKill: options.allowRconKill,
    out: path.resolve(options.out),
  });
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  verifyRlLiveMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`verify-rl-live: ${error.message}\n`);
    process.exitCode = 1;
  });
}
