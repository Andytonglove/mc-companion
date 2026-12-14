#!/usr/bin/env node
/**
 * Runs the cross-language HTTP chain: the real TypeScript bridge/scheduler
 * fixture on an ephemeral port, then the real Python coordinator tests against
 * it (planner/tests/test_http_chain.py via MC_INTEGRATION_READY).
 *
 * This is the suite that proves the two languages agree on the wire contract;
 * it used to require a manual two-terminal dance, so `scripts/verify-all.mjs`
 * could only report it as skipped. Exit code is the pytest exit code (1 when the
 * fixture cannot start).
 */
import { spawn } from 'node:child_process';
import { existsSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { terminateChild, venvPythonPath } from '../tools/platform.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const READY = join(tmpdir(), `mc-http-ready-${process.pid}.json`);
const FIXTURE = join(ROOT, 'executor', 'dist', 'test', 'fixtures', 'coordinatorServer.js');
const PYTHON = venvPythonPath(join(ROOT, 'planner', '.venv'));

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function quote(lines) {
  process.stderr.write(`${lines.filter(Boolean).join('\n')}\n`);
}

async function main() {
  if (!existsSync(FIXTURE)) {
    quote([`cross-language: fixture missing (${FIXTURE}); run "npm run build:test" in executor first`]);
    return 1;
  }
  if (!existsSync(PYTHON)) {
    quote([`cross-language: python missing (${PYTHON})`]);
    return 1;
  }
  rmSync(READY, { force: true });

  const fixture = spawn(process.execPath, [FIXTURE, READY], {
    cwd: ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let fixtureLog = '';
  fixture.stdout.on('data', (chunk) => {
    fixtureLog += chunk.toString();
  });
  fixture.stderr.on('data', (chunk) => {
    fixtureLog += chunk.toString();
  });

  const waitDeadline = Date.now() + 20_000;
  while (!existsSync(READY) && Date.now() < waitDeadline) {
    if (fixture.exitCode != null) break;
    await sleep(100);
  }
  if (!existsSync(READY)) {
    terminateChild(fixture, 'SIGTERM');
    quote(['cross-language: fixture did not become ready', fixtureLog.trim().split('\n').slice(-8).join('\n')]);
    return 1;
  }
  let baseUrl = '';
  try {
    baseUrl = JSON.parse(readFileSync(READY, 'utf8')).baseUrl ?? '';
  } catch {
    baseUrl = '';
  }
  if (!baseUrl) {
    terminateChild(fixture, 'SIGTERM');
    quote(['cross-language: ready file has no baseUrl']);
    return 1;
  }

  const exitCode = await new Promise((resolvePromise) => {
    const pytest = spawn(
      PYTHON,
      ['-B', '-m', 'pytest', 'tests/test_http_chain.py', '-q', '-p', 'no:cacheprovider'],
      {
        cwd: join(ROOT, 'planner'),
        stdio: 'inherit',
        env: { ...process.env, MC_INTEGRATION_READY: READY },
      },
    );
    pytest.on('close', (code) => resolvePromise(code ?? 1));
    pytest.on('error', (error) => {
      quote([`cross-language: pytest failed to start: ${error.message}`]);
      resolvePromise(1);
    });
  });

  terminateChild(fixture, 'SIGTERM');
  await sleep(200);
  if (fixture.exitCode == null) terminateChild(fixture, 'SIGKILL');
  rmSync(READY, { force: true });
  return exitCode;
}

const code = await main();
process.exitCode = code;
