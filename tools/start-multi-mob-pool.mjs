#!/usr/bin/env node
// Spawn N multi-mob bridges in the SAME server, each in its own arena.
// Arena i is at x = i * 1000; bridges use ports basePort+i.
import { spawn } from 'node:child_process';

const N = Number(process.env.ARENA_COUNT ?? 2);
const basePort = Number(process.env.ARENA_BASE_TCP ?? 8912);
const serverPort = process.env.MM_SERVER_PORT ?? '25568';
const rconPort = process.env.MM_RCON_PORT ?? '25577';
const rconPasswordPath = process.env.MM_RCON_PASSWORD_PATH ?? '.server-rl2/server.properties';
const children = [];

function launch(i) {
  const env = {
    ...process.env,
    MM_ARENA_ID: String(i),
    MM_ARENA_X: String(i * 1000),
    MM_TCP_PORT: String(basePort + i),
    MM_SERVER_PORT: serverPort,
    MM_RCON_PORT: rconPort,
    MM_RCON_PASSWORD_PATH: rconPasswordPath,
    MM_BOT: `MultiMob${i}`,
    MM_ALLY: `MultiMobAlly${i}`,
    MM_TARGETS: process.env.MM_TARGETS ?? '2',
    MM_TARGET_HEALTHS: process.env.MM_TARGET_HEALTHS ?? '8,20',
    MM_MAX_STEPS: process.env.MM_MAX_STEPS ?? '100',
    MM_DISTANCE_SHAPING: process.env.MM_DISTANCE_SHAPING ?? '0',
  };
  const p = spawn(process.execPath, ['tools/multi-mob-bridge.mjs'], {
    cwd: new URL('..', import.meta.url).pathname,
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  p.stdout.on('data', (d) => process.stdout.write(`[arena${i}] ${d}`));
  p.stderr.on('data', (d) => process.stderr.write(`[arena${i}] ${d}`));
  p.on('exit', (code, sig) => {
    console.error(`[arena${i}] exit ${code} ${sig}; restart in 2s`);
    setTimeout(() => launch(i), 2000);
  });
  children[i] = p;
}

for (let i = 0; i < N; i += 1) launch(i);

const stop = () => {
  for (const p of children) p?.kill('SIGTERM');
  process.exit(0);
};
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
