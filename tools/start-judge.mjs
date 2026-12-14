#!/usr/bin/env node
/**
 * Starts the local typed-decision judge (``v1/systemone``) used by the planner's
 * optional judge. Cross-platform (Windows, macOS, Linux).
 *
 * Usage:
 *   node tools/start-judge.mjs                                 # default auto device
 *   node tools/start-judge.mjs --model Qwen/Qwen2.5-0.5B-Instruct --device auto
 *   node tools/start-judge.mjs --backend rule                  # no model, keyword fallback
 */
import { spawn } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { exitWithChildStatus, resolveVenvPython, terminateChild, venvPythonPath } from './platform.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const VENV_DIR = join(ROOT, 'judge', '.venv');
const PYTHON = resolveVenvPython(VENV_DIR, { fallback: false });
if (!PYTHON) {
  const expected = venvPythonPath(VENV_DIR);
  console.error(
    `judge venv missing: ${expected}\n` +
      `create it with:\n` +
      `  uv venv judge/.venv --python 3.11\n` +
      `  uv pip install --python "${expected}" -e "judge[so1]" pytest`,
  );
  process.exit(1);
}
const args = ['-m', 'mc_judge.server', ...process.argv.slice(2)];
const child = spawn(PYTHON, args, {
  cwd: join(ROOT, 'judge'),
  stdio: 'inherit',
  env: {
    ...process.env,
    PYTHONUTF8: '1',
    HF_HOME: process.env.HF_HOME ?? join(ROOT, 'judge', '.hf-cache'),
  },
});
for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => terminateChild(child, sig));
}
child.on('exit', (code, signal) => exitWithChildStatus(code, signal));
