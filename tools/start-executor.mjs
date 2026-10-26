#!/usr/bin/env node
// Supervisor for the executor: restart it (with backoff) whenever the bot
// connection ends, so a server restart or network blip does not leave the bot
// offline until someone notices.
//
//   MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 HOST_PLAYER=you \
//     node tools/start-executor.mjs
import { spawn } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const ENTRY = join(ROOT, 'executor', 'dist', 'src', 'index.js');
const BACKOFF_MS = [5000, 10000, 20000, 40000, 60000];

let stopped = false;
let attempt = 0;
let child = null;

function start() {
  child = spawn(process.execPath, [ENTRY], {
    cwd: ROOT,
    stdio: 'inherit',
    env: process.env,
  });
  child.on('exit', (code, signal) => {
    child = null;
    if (stopped) {
      process.exit(code ?? 0);
    }
    const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];
    attempt += 1;
    console.error(
      `[executor-supervisor] exited code=${code} signal=${signal}; restarting in ${Math.round(delay / 1000)}s`,
    );
    setTimeout(() => {
      if (!stopped) start();
    }, delay);
  });
  // A successful spawn resets the backoff once the process stays up for a bit.
  setTimeout(() => {
    if (child) attempt = 0;
  }, 30000).unref?.();
}

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    stopped = true;
    if (child) child.kill(signal);
    else process.exit(0);
  });
}

start();
