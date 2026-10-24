#!/usr/bin/env node
// Read-only acceptance against a running formal executor HTTP bridge (loopback).
//
//   node tools/verify-advanced-live.mjs
//   node tools/verify-advanced-live.mjs --base-url http://127.0.0.1:8766
//   node tools/verify-advanced-live.mjs --allow-mutations
//
// Checks:
//   1. GET /health           -> ok/schemaVersion/capabilities/state/faults
//   2. GET /skills?all=1     -> 13 skills + diagnoses
//   3. GET /observation      -> current Observation object
//   4. POST /candidates      -> bindings produce candidates/diagnoses
//   5. one standalone atomic plan (POST /plans, inventory step, no commandId)
//      polled through GET /plans/:id until a terminal status
//
// The tool never touches RCON. It never sends STOP/cancel/fault-clear unless
// --allow-mutations is passed, and even then only cancels its own timed-out
// standalone plan. A JSON evidence report is written to
// validation/advanced-live-results.json (directory created if needed).

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';

import { assertNodeVersion, REPO_ROOT } from './start-server.mjs';

const DEFAULT_BASE_URL = 'http://127.0.0.1:8766';
const DEFAULT_OUT = path.join(REPO_ROOT, 'validation', 'advanced-live-results.json');
const DEFAULT_PLAN_TIMEOUT_MS = 30000;
const REQUEST_TIMEOUT_MS = 15000;
const TERMINAL_PLAN_STATUSES = new Set(['done', 'failed', 'cancelled', 'canceled', 'expired', 'rejected']);
const SUCCESS_STEP_STATUSES = new Set(['done', 'success', 'succeeded', 'completed']);

function usage() {
  return [
    'Usage: node tools/verify-advanced-live.mjs [options]',
    '',
    '  --base-url <url>        bridge URL (default http://127.0.0.1:8766, loopback only)',
    '  --allow-mutations       allow cancel of this tool\'s own timed-out plan only',
    '  --out <path>            evidence report path (default validation/advanced-live-results.json)',
    '  --plan-timeout-ms <ms>  plan polling timeout (default 30000)',
    '  --help',
    '',
    'Read-only: no RCON; no STOP/fault-clear/cancel unless --allow-mutations.',
  ].join('\n');
}

function parseArgs(argv) {
  const options = {
    baseUrl: DEFAULT_BASE_URL,
    allowMutations: false,
    out: DEFAULT_OUT,
    planTimeoutMs: DEFAULT_PLAN_TIMEOUT_MS,
    help: false,
  };
  const take = (index) => {
    const value = argv[index + 1];
    if (value === undefined) throw new Error(`missing value for ${argv[index]}`);
    return value;
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--base-url') { options.baseUrl = take(i); i += 1; }
    else if (arg === '--allow-mutations') options.allowMutations = true;
    else if (arg === '--out') { options.out = take(i); i += 1; }
    else if (arg === '--plan-timeout-ms') { options.planTimeoutMs = Number(take(i)); i += 1; }
    else if (arg === '--help' || arg === '-h') options.help = true;
    else throw new Error(`unknown option ${arg} (see --help)`);
  }
  if (!Number.isInteger(options.planTimeoutMs) || options.planTimeoutMs < 1000 || options.planTimeoutMs > 600000) {
    throw new Error('--plan-timeout-ms must be an integer in 1000..600000');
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
  if (!isLoopbackHostname(url.hostname)) {
    throw new Error(`refusing non-loopback bridge URL ${url.hostname}; this acceptance runs against a local bridge only`);
  }
  return url.toString().replace(/\/+$/, '');
}

function hasCapability(capabilities, name) {
  if (Array.isArray(capabilities)) return capabilities.includes(name);
  if (capabilities && typeof capabilities === 'object') {
    if (!Object.prototype.hasOwnProperty.call(capabilities, name)) return false;
    const value = capabilities[name];
    return value !== false && value !== null && value !== undefined;
  }
  return false;
}

function extractSkills(body) {
  if (Array.isArray(body)) return body;
  if (!body || typeof body !== 'object') return null;
  if (Array.isArray(body.skills)) return body.skills;
  if (Array.isArray(body.catalog)) return body.catalog;
  if (body.skills && typeof body.skills === 'object') return Object.values(body.skills);
  if (body.catalog && typeof body.catalog === 'object') return Object.values(body.catalog);
  return null;
}

function skillIdOf(entry) {
  return entry?.skillId ?? entry?.id ?? entry?.name ?? null;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function requestJson(url, { method = 'GET', body, timeoutMs = REQUEST_TIMEOUT_MS, fetchImpl = globalThis.fetch } = {}) {
  const startedAt = Date.now();
  const response = await fetchImpl(url, {
    method,
    headers: body === undefined ? {} : { 'content-type': 'application/json' },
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
  return { status: response.status, ok: response.ok, json, text, elapsedMs: Date.now() - startedAt };
}

function summarizePlan(record) {
  if (!record || typeof record !== 'object') return record ?? null;
  return {
    planId: record.planId ?? null,
    status: record.status ?? null,
    revision: record.revision ?? null,
    sessionId: record.sessionId ?? null,
    intentRevision: record.intentRevision ?? null,
    commandId: record.commandId ?? null,
    steps: Array.isArray(record.steps)
      ? record.steps.map((step) => ({
        taskId: step.taskId ?? null,
        skillId: step.skillId ?? null,
        status: step.status ?? null,
        resultKind: step.result?.kind ?? null,
        resultStatus: step.result?.status ?? null,
        data: step.result?.data ?? undefined,
      }))
      : [],
  };
}

async function inferSessionIntent(baseUrl, health, fetchImpl) {
  const candidates = [];
  if (health?.json) {
    candidates.push({ sessionId: health.json.sessionId, intentRevision: health.json.intentRevision });
    if (health.json.state && typeof health.json.state === 'object') {
      candidates.push({ sessionId: health.json.state.sessionId, intentRevision: health.json.state.intentRevision });
    }
  }
  let commands = null;
  let state = null;
  try {
    commands = await requestJson(`${baseUrl}/commands?after=0&waitMs=0&pending=1`, { fetchImpl });
    if (commands.json && typeof commands.json === 'object') {
      candidates.push({
        sessionId: commands.json.sessionId,
        intentRevision: commands.json.intentRevision ?? commands.json.intent?.revision,
      });
    }
  } catch {
    commands = null;
  }
  try {
    state = await requestJson(`${baseUrl}/state`, { fetchImpl });
    if (state.json && typeof state.json === 'object') {
      candidates.push({
        sessionId: state.json.sessionId,
        intentRevision: state.json.intentRevision ?? state.json.intent?.revision,
      });
    }
  } catch {
    state = null;
  }
  const resolved = { sessionId: undefined, intentRevision: undefined, commandsStatus: commands?.status ?? null, stateStatus: state?.status ?? null };
  for (const candidate of candidates) {
    if (resolved.sessionId === undefined && typeof candidate.sessionId === 'string' && candidate.sessionId.length > 0) {
      resolved.sessionId = candidate.sessionId;
    }
    if (resolved.intentRevision === undefined && Number.isSafeInteger(candidate.intentRevision)) {
      resolved.intentRevision = candidate.intentRevision;
    }
  }
  return resolved;
}

export async function verifyAdvancedLive({
  baseUrl: rawBaseUrl = DEFAULT_BASE_URL,
  allowMutations = false,
  out = DEFAULT_OUT,
  planTimeoutMs = DEFAULT_PLAN_TIMEOUT_MS,
  fetchImpl = globalThis.fetch,
} = {}) {
  const baseUrl = normalizeBaseUrl(rawBaseUrl);
  const startedAt = new Date().toISOString();
  const checks = [];
  const notes = [];
  let planEvidence = null;

  const add = (id, status, detail, evidence) => {
    checks.push({ id, status, detail, ...(evidence === undefined ? {} : { evidence }) });
  };

  let health = null;
  try {
    health = await requestJson(`${baseUrl}/health`, { fetchImpl });
    const body = health.json;
    const problems = [];
    if (health.status !== 200) problems.push(`HTTP ${health.status}`);
    if (!body || typeof body !== 'object') {
      problems.push('body is not a JSON object');
    } else {
      if (body.ok !== true) problems.push(`ok=${JSON.stringify(body.ok)}`);
      if (body.schemaVersion !== '1') problems.push(`schemaVersion=${JSON.stringify(body.schemaVersion)}`);
      if (!hasCapability(body.capabilities, 'plans')) problems.push('capability "plans" missing');
      if (!hasCapability(body.capabilities, 'command-claims')) problems.push('capability "command-claims" missing');
      if (body.state === undefined || body.state === null) problems.push('state missing');
      if (!Array.isArray(body.faults)) problems.push('faults is not an array');
      else if (body.faults.length > 0) problems.push(`faults non-empty (${JSON.stringify(body.faults)})`);
    }
    add(
      'health',
      problems.length === 0 ? 'passed' : 'failed',
      problems.length === 0 ? 'health/schema/capabilities/state/faults ok' : problems.join('; '),
      body && typeof body === 'object'
        ? {
          schemaVersion: body.schemaVersion,
          capabilities: body.capabilities,
          sessionId: body.sessionId,
          stateKeys: body.state && typeof body.state === 'object' ? Object.keys(body.state) : null,
          faults: body.faults,
        }
        : { status: health.status, text: health.text.slice(0, 500) },
    );
  } catch (error) {
    add('health', 'failed', `request failed: ${error.message}`);
  }

  let skills = null;
  try {
    const response = await requestJson(`${baseUrl}/skills?all=1`, { fetchImpl });
    skills = extractSkills(response.json);
    const problems = [];
    if (response.status !== 200) problems.push(`HTTP ${response.status}`);
    if (!Array.isArray(skills)) {
      problems.push('response has no skills array');
    } else {
      if (skills.length !== 13) problems.push(`expected 13 skills, got ${skills.length}`);
      const ids = skills.map(skillIdOf).filter(Boolean);
      if (new Set(ids).size !== ids.length) problems.push('duplicate skill ids');
      if (!ids.includes('inventory')) problems.push('inventory skill missing');
    }
    if (response.json && typeof response.json === 'object' && !Array.isArray(response.json)
      && response.json.diagnoses === undefined) {
      notes.push('skills?all=1 response did not include a diagnoses field');
    }
    add(
      'skills',
      problems.length === 0 ? 'passed' : 'failed',
      problems.length === 0 ? `13 skills (${skills.map(skillIdOf).join(', ')})` : problems.join('; '),
      {
        status: response.status,
        count: Array.isArray(skills) ? skills.length : null,
        ids: Array.isArray(skills) ? skills.map(skillIdOf) : null,
        diagnoses: response.json && typeof response.json === 'object' ? response.json.diagnoses : undefined,
      },
    );
  } catch (error) {
    add('skills', 'failed', `request failed: ${error.message}`);
  }

  try {
    const response = await requestJson(`${baseUrl}/observation`, { fetchImpl });
    const body = response.json;
    const problems = [];
    if (response.status !== 200) problems.push(`HTTP ${response.status}`);
    if (!body || typeof body !== 'object' || Array.isArray(body)) problems.push('body is not an Observation object');
    add(
      'observation',
      problems.length === 0 ? 'passed' : 'failed',
      problems.length === 0 ? 'current Observation returned' : problems.join('; '),
      body && typeof body === 'object'
        ? { status: response.status, keys: Object.keys(body), sessionId: body.sessionId ?? null }
        : { status: response.status },
    );
  } catch (error) {
    add('observation', 'failed', `request failed: ${error.message}`);
  }

  try {
    const body = { bindings: { inventory: {} } };
    const response = await requestJson(`${baseUrl}/candidates`, { method: 'POST', body, fetchImpl });
    const payload = response.json;
    const problems = [];
    if (response.status !== 200) problems.push(`HTTP ${response.status}`);
    if (!payload || typeof payload !== 'object') problems.push('body is not a JSON object');
    else if (!Array.isArray(payload.candidates)) problems.push('candidates array missing');
    add(
      'candidates',
      problems.length === 0 ? 'passed' : 'failed',
      problems.length === 0
        ? `bindings accepted; ${payload.candidates.length} candidate(s)`
        : problems.join('; '),
      payload && typeof payload === 'object'
        ? {
          status: response.status,
          count: Array.isArray(payload.candidates) ? payload.candidates.length : null,
          candidateIds: Array.isArray(payload.candidates)
            ? payload.candidates.map((candidate) => candidate.candidateId ?? candidate.skillId ?? candidate.id ?? null)
            : null,
          diagnoses: payload.diagnoses,
        }
        : { status: response.status, text: response.text.slice(0, 500) },
    );
  } catch (error) {
    add('candidates', 'failed', `request failed: ${error.message}`);
  }

  // Standalone atomic plan: one inventory step, no commandId (Plan priority 3).
  let planId = null;
  let planRequest = null;
  let lastPlanRecord = null;
  try {
    const resolved = await inferSessionIntent(baseUrl, health, fetchImpl);
    if (resolved.sessionId === undefined || resolved.intentRevision === undefined) {
      add(
        'plan',
        'failed',
        'could not determine current sessionId/intentRevision from /health, /commands or /state; planning was not attempted',
        resolved,
      );
    } else {
      const nonce = crypto.randomBytes(6).toString('hex');
      planId = `verify-advanced-${Date.now()}-${nonce}`;
      const requestId = `verify-advanced-request-${nonce}`;
      const taskId = `${planId}-s0`;
      planRequest = {
        schemaVersion: '1',
        sessionId: resolved.sessionId,
        intentRevision: resolved.intentRevision,
        requestId,
        planId,
        steps: [{ taskId, skillId: 'inventory', params: {} }],
      };
      const accepted = await requestJson(`${baseUrl}/plans`, { method: 'POST', body: planRequest, fetchImpl });
      const problems = [];
      if (accepted.status !== 202 && accepted.status !== 200) problems.push(`POST /plans returned HTTP ${accepted.status}`);
      if (!accepted.json || typeof accepted.json !== 'object') problems.push('plan response is not a JSON object');
      if (problems.length > 0) {
        add('plan', 'failed', problems.join('; '), { request: planRequest, response: accepted.json ?? accepted.text.slice(0, 500) });
      } else {
        const deadline = Date.now() + planTimeoutMs;
        let terminal = false;
        while (Date.now() < deadline) {
          const polled = await requestJson(`${baseUrl}/plans/${encodeURIComponent(planId)}`, { fetchImpl });
          lastPlanRecord = polled.json;
          const status = lastPlanRecord?.status;
          if (polled.status === 200 && TERMINAL_PLAN_STATUSES.has(status)) {
            terminal = true;
            break;
          }
          await sleep(250);
        }

        if (!terminal) {
          if (allowMutations) {
            try {
              const cancelled = await requestJson(`${baseUrl}/cancel`, {
                method: 'POST',
                body: { planId, reason: 'verify-advanced-live plan timeout' },
                fetchImpl,
              });
              notes.push(`timed-out plan ${planId} cancel response HTTP ${cancelled.status} (--allow-mutations)`);
            } catch (error) {
              notes.push(`timed-out plan ${planId} cancel failed: ${error.message}`);
            }
          }
          add(
            'plan',
            'failed',
            `plan ${planId} did not reach a terminal status within ${planTimeoutMs}ms`,
            { request: planRequest, last: summarizePlan(lastPlanRecord) },
          );
        } else {
          const status = lastPlanRecord?.status;
          const step = Array.isArray(lastPlanRecord?.steps) ? lastPlanRecord.steps[0] : null;
          const problems = [];
          if (status !== 'done') problems.push(`plan status is ${JSON.stringify(status)}`);
          if (!step) problems.push('plan has no steps');
          else if (!SUCCESS_STEP_STATUSES.has(step.status)) problems.push(`inventory step status is ${JSON.stringify(step.status)}`);
          planEvidence = { request: planRequest, final: summarizePlan(lastPlanRecord) };
          add(
            'plan',
            problems.length === 0 ? 'passed' : 'failed',
            problems.length === 0
              ? `standalone inventory plan ${planId} completed`
              : `${planId}: ${problems.join('; ')}`,
            planEvidence,
          );
        }
      }
    }
  } catch (error) {
    add('plan', 'failed', `standalone plan failed: ${error.message}`, planId ? { planId } : undefined);
  }

  const finishedAt = new Date().toISOString();
  const summary = {
    passed: checks.filter((check) => check.status === 'passed').length,
    failed: checks.filter((check) => check.status === 'failed').length,
    skipped: checks.filter((check) => check.status === 'skipped').length,
  };
  const report = {
    tool: 'verify-advanced-live',
    schemaVersion: 1,
    startedAt,
    finishedAt,
    baseUrl,
    mode: { allowMutations },
    checks,
    plan: planEvidence,
    summary: { ...summary, ok: summary.failed === 0 },
    notes,
  };

  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, `${JSON.stringify(report, null, 2)}\n`, { mode: 0o644 });
  console.log(JSON.stringify(report, null, 2));
  process.stderr.write(`verify-advanced-live: evidence written to ${out}\n`);
  return summary.failed === 0 ? 0 : 1;
}

export async function verifyAdvancedLiveMain(argv = process.argv.slice(2)) {
  assertNodeVersion(22);
  const options = parseArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }
  return verifyAdvancedLive({
    baseUrl: options.baseUrl,
    allowMutations: options.allowMutations,
    out: path.resolve(options.out),
    planTimeoutMs: options.planTimeoutMs,
  });
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  verifyAdvancedLiveMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`verify-advanced-live: ${error.message}\n`);
    process.exitCode = 1;
  });
}
