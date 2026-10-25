#!/usr/bin/env node
/**
 * Starts the local typed-decision judge (``v1/systemone``) used by the planner's
 * optional judge.  This is an open-source stand-in for the hosted JEV API: the
 * model reads option logits once per question, so answers come back with real
 * probabilities instead of generated text.
 *
 * Usage:
 *   node tools/start-judge.mjs                      # Qwen2.5-0.5B on mps
 *   node tools/start-judge.mjs --model Qwen/Qwen3.5-4B --device mps
 *   node tools/start-judge.mjs --backend rule       # no model, keyword fallback
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const PYTHON = join(ROOT, 'judge', '.venv', 'bin', 'python');
if (!existsSync(PYTHON)) {
  console.error(
    `judge venv missing: ${PYTHON}\n` +
      'create it with: uv venv judge/.venv --python 3.11 && ' +
      'uv pip install --python judge/.venv/bin/python -e "judge[so1]" pytest',
  );
  process.exit(1);
}
const args = ['-m', 'mc_judge.server', ...process.argv.slice(2)];
const child = spawn(PYTHON, args, {
  cwd: join(ROOT, 'judge'),
  stdio: 'inherit',
  env: { ...process.env, HF_HOME: process.env.HF_HOME ?? join(ROOT, 'judge', '.hf-cache') },
});
child.on('exit', (code, signal) => {
  if (signal) process.kill(process.pid, signal);
  else process.exit(code ?? 0);
});
