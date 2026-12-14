#!/usr/bin/env node
// Cross-platform launcher for the Push-to-Talk voice input + Bot TTS daemon.
// Uses planner/.venv Python (mlx-whisper on Apple Silicon, faster-whisper on Windows/Linux).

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
    `[voice] Missing planner venv python at ${expected}\n` +
      `Install voice deps with:\n` +
      `  uv pip install --python "${expected}" -e "planner[voice]"`,
  );
  process.exit(1);
}

const args = ['-u', '-B', '-m', 'mc_planner.voice', ...process.argv.slice(2)];
const child = spawn(PYTHON, args, {
  cwd: ROOT,
  stdio: 'inherit',
  env: {
    ...process.env,
    PYTHONUTF8: '1',
    PYTHONPATH: join(ROOT, 'planner', 'src'),
  },
});

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => terminateChild(child, sig));
}

child.on('exit', (code, signal) => exitWithChildStatus(code, signal));
