#!/usr/bin/env node
/**
 * Cross-platform launcher for the Python Proactive Companion Planner (`mc_planner.daemon`).
 * Works identically on Windows (PowerShell / CMD), macOS, and Linux without needing POSIX
 * inline environment variable syntax.
 *
 * Usage:
 *   node tools/start-planner.mjs
 *   node tools/start-planner.mjs --base-url http://127.0.0.1:8766 --checkpoint planner/runs/companion.json
 */
import { spawn } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { exitWithChildStatus, resolveVenvPython, terminateChild, venvPythonPath } from './platform.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const VENV_DIR = join(ROOT, 'planner', '.venv');
const PYTHON = resolveVenvPython(VENV_DIR, { fallback: false });

if (!PYTHON) {
  const expected = venvPythonPath(VENV_DIR);
  console.error(
    `[planner] Missing planner venv python at ${expected}\n` +
      `Create it with:\n` +
      `  uv venv planner/.venv --python 3.11\n` +
      `  uv pip install --python "${expected}" -e "planner[test]"`,
  );
  process.exit(1);
}

const userArgs = process.argv.slice(2);
const hasBaseUrl = userArgs.includes('--base-url');
const hasEnvFile = userArgs.includes('--env-file');
const hasCheckpoint = userArgs.includes('--checkpoint');

const defaultArgs = [
  ...(hasBaseUrl ? [] : ['--base-url', process.env.MC_BRIDGE_URL ?? 'http://127.0.0.1:8766']),
  ...(hasEnvFile ? [] : ['--env-file', join(ROOT, 'planner', '.env')]),
  ...(hasCheckpoint ? [] : ['--checkpoint', process.env.MC_CHECKPOINT ?? join(ROOT, 'planner', 'runs', 'coordinator.json')]),
];

const env = {
  ...process.env,
  PYTHONUTF8: '1',
  PYTHONPATH: join(ROOT, 'planner', 'src'),
  MC_LANG: process.env.MC_LANG ?? 'auto',
  MC_AUTONOMY: process.env.MC_AUTONOMY ?? 'lively',
  MC_PROACTIVE: process.env.MC_PROACTIVE ?? '1',
};

const child = spawn(
  PYTHON,
  ['-u', '-B', '-m', 'mc_planner.daemon', ...defaultArgs, ...userArgs],
  {
    cwd: ROOT,
    stdio: 'inherit',
    env,
  },
);

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => terminateChild(child, sig));
}

child.on('exit', (code, signal) => exitWithChildStatus(code, signal));
