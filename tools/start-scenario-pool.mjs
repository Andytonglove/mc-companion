#!/usr/bin/env node
// Start a multi-mob scenario pool: different team sizes / opponent mixes
// in separate arenas on the same server.
//
// Default scenarios:
//   0: 1v2 zombie+zombie          (no ally)
//   1: 1v2 zombie+skeleton        (no ally)
//   2: 2v2 zombie+skeleton        (active ally)
//   3: 2v3 zombie+skeleton+spider (active ally)
//
// Env:
//   SCENARIOS  JSON array override
//   ARENA_BASE_TCP (default 8912)
import { spawn } from 'node:child_process';

const DEFAULT_SCENARIOS = [
  { name: '1v2_zombie', targets: 2, types: ['zombie', 'zombie'], healths: [8, 20], ally: false, allyAttack: false },
  { name: '1v2_mixed', targets: 2, types: ['zombie', 'skeleton'], healths: [8, 20], ally: false, allyAttack: false },
  { name: '2v2_mixed', targets: 2, types: ['zombie', 'skeleton'], healths: [8, 20], ally: true, allyAttack: true },
  { name: '2v3_mixed', targets: 3, types: ['zombie', 'skeleton', 'spider'], healths: [8, 14, 20], ally: true, allyAttack: true },
];

const scenarios = process.env.SCENARIOS ? JSON.parse(process.env.SCENARIOS) : DEFAULT_SCENARIOS;
const basePort = Number(process.env.ARENA_BASE_TCP ?? 8912);
const serverPort = process.env.MM_SERVER_PORT ?? '25568';
const rconPort = process.env.MM_RCON_PORT ?? '25577';
const rconPasswordPath = process.env.MM_RCON_PASSWORD_PATH ?? '.server-rl2/server.properties';
const children = [];

function launch(i, scenario) {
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
    MM_TARGETS: String(scenario.targets),
    MM_TARGET_TYPES: scenario.types.join(','),
    MM_TARGET_HEALTHS: scenario.healths.join(','),
    MM_MAX_STEPS: process.env.MM_MAX_STEPS ?? '100',
    MM_DISTANCE_SHAPING: process.env.MM_DISTANCE_SHAPING ?? '0',
    ...(scenario.ally ? {} : { MM_ALLY_DISABLE: '1' }),
    ...(scenario.allyAttack ? { MM_ALLY_ATTACK: '1' } : {}),
  };
  console.log(`[scenario ${i}] ${scenario.name} targets=${scenario.targets} types=${scenario.types.join(',')} ally=${scenario.ally} allyAttack=${scenario.allyAttack} port=${basePort + i}`);
  const p = spawn(process.execPath, ['tools/multi-mob-bridge.mjs'], {
    cwd: new URL('..', import.meta.url).pathname,
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  p.stdout.on('data', (d) => process.stdout.write(`[${scenario.name}] ${d}`));
  p.stderr.on('data', (d) => process.stderr.write(`[${scenario.name}] ${d}`));
  p.on('exit', (code, sig) => {
    console.error(`[${scenario.name}] exit ${code} ${sig}; restart in 2s`);
    setTimeout(() => launch(i, scenario), 2000);
  });
  children[i] = p;
}

scenarios.forEach((scenario, i) => launch(i, scenario));

const stop = () => {
  for (const p of children) p?.kill('SIGTERM');
  process.exit(0);
};
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
