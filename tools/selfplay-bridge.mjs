#!/usr/bin/env node
// Two-bot self-play bridge. Python controls A; B is a scripted aggressive
// opponent. One JSON line per TCP request; every step is 2 game ticks.
import net from 'node:net';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { rconCommand, readRconPasswordFromProperties } from './rcon.mjs';

const PORT = 25567;
const RCON = { host: '127.0.0.1', port: 25576, password: readRconPasswordFromProperties('.server-rl/server.properties') };
const TCP_PORT = 8899;
const rcon = (command) => rconCommand({ ...RCON, command });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const names = ['SelfPlayA', 'SelfPlayB'];
const bots = {};
for (const name of names) {
  bots[name] = mineflayer.createBot({ host: '127.0.0.1', port: PORT, version: '1.21.6', username: name, auth: 'offline', respawn: true });
  bots[name].on('error', (e) => console.error(name, e.message));
  bots[name].on('kicked', (r) => console.error(name, 'kicked', JSON.stringify(r)));
}
await sleep(5000);

let lastHealth = { SelfPlayA: 20, SelfPlayB: 20 };
let maxSteps = 300;
let stepCount = 0;

async function readHealth(name) {
  try {
    const text = await rcon(`data get entity ${name} Health`);
    const m = text.match(/has the following entity data: ([\d.]+)/);
    return m ? Number(m[1]) : null;
  } catch { return null; }
}

async function reset() {
  await rcon('kill @e[type=minecraft:skeleton]');
  for (const name of names) {
    await rcon(`gamemode survival ${name}`);
    await rcon(`clear ${name}`);
    await rcon(`give ${name} minecraft:iron_sword 1`);
    await rcon(`effect clear ${name}`);
    await rcon(`effect give ${name} minecraft:instant_health 1 10 true`);
  }
  await rcon('tp SelfPlayA -3 80 0');
  await rcon('tp SelfPlayB 3 80 0');
  await rcon('time set midnight');
  await sleep(1000);
  lastHealth = { SelfPlayA: (await readHealth('SelfPlayA')) ?? 20, SelfPlayB: (await readHealth('SelfPlayB')) ?? 20 };
  stepCount = 0;
  return obsFor('SelfPlayA');
}

function oppName(name) { return name === 'SelfPlayA' ? 'SelfPlayB' : 'SelfPlayA'; }
function angleTo(bot, target) {
  const dx = target.position.x - bot.entity.position.x;
  const dz = target.position.z - bot.entity.position.z;
  return Math.atan2(-dx, -dz);
}
function normAngle(a) { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; }

function obsFor(name) {
  const bot = bots[name];
  const other = bots[oppName(name)];
  const otherEntity = bot.players?.[oppName(name)]?.entity;
  const p = bot.entity;
  const result = new Array(24).fill(0);
  if (!p) return result;
  const hp = lastHealth[name] ?? 20;
  const ohp = lastHealth[oppName(name)] ?? 20;
  result[0] = Math.max(0, Math.min(1, hp / 20));
  result[1] = Math.max(0, Math.min(1, ohp / 20));
  if (otherEntity) {
    const dx = otherEntity.position.x - p.position.x;
    const dz = otherEntity.position.z - p.position.z;
    const dist = Math.hypot(dx, dz);
    const yaw = angleTo(bot, otherEntity);
    const yawErr = normAngle(yaw - p.yaw);
    const pitchErr = Math.atan2(otherEntity.position.y + 1.6 - (p.position.y + 1.6), Math.max(0.01, dist));
    result[2] = Math.min(1, dist / 12);
    result[3] = yawErr / Math.PI;
    result[4] = pitchErr / (Math.PI / 2);
    result[5] = p.position.x / 12;
    result[6] = p.position.z / 12;
    result[7] = Math.max(0, Math.min(1, Math.min(12 - Math.abs(p.position.x), 12 - Math.abs(p.position.z)) / 12));
    result[8] = p.onGround ? 1 : 0;
    const f = { x: -Math.sin(p.yaw), z: -Math.cos(p.yaw) };
    const r = { x: -f.z, z: f.x };
    const v = p.velocity ?? { x: 0, z: 0 };
    result[9] = (v.x * f.x + v.z * f.z) / 0.6;
    result[10] = (v.x * r.x + v.z * r.z) / 0.6;
    result[11] = (v.y ?? 0) / 0.6;
    result[12] = 0; // attackCooldown is set by the bridge after attacks
    result[13] = dist <= 3 ? 1 : 0;
    result[14] = 1;
    const ov = otherEntity.velocity ?? { x: 0, z: 0 };
    result[15] = (ov.x * f.x + ov.z * f.z) / 0.6;
    result[16] = (ov.x * r.x + ov.z * r.z) / 0.6;
    result[17] = dist / 16;
    result[18] = p.position.y / 100;
    result[19] = otherEntity.position.y / 100;
    result[20] = Math.abs(yawErr) < 0.2 ? 1 : 0;
    result[21] = lastHealth[name] === null ? 0 : 1;
    result[22] = lastHealth[oppName(name)] === null ? 0 : 1;
    result[23] = stepCount / maxSteps;
  }
  return result;
}

async function applyAction(name, action) {
  const bot = bots[name];
  const target = bot.players?.[oppName(name)]?.entity;
  if (!bot.entity) return;
  const [forward = 0, strafe = 0, yawHead = 3, pitchHead = 1, attack = 0, jump = 0, sprint = 0] = action;
  let yaw = bot.entity.yaw;
  let pitch = bot.entity.pitch;
  const yawDeltas = [-0.5, -0.25, -0.12, 0, 0.12, 0.25, 0.5];
  const pitchDeltas = [-0.25, 0, 0.25];
  yaw += yawDeltas[Math.max(0, Math.min(6, yawHead | 0))] ?? 0;
  pitch += pitchDeltas[Math.max(0, Math.min(2, pitchHead | 0))] ?? 0;
  pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch));
  try { await bot.look(yaw, pitch, true); } catch {}
  bot.setControlState('forward', forward === 1);
  bot.setControlState('back', forward === 2);
  bot.setControlState('left', strafe === 1);
  bot.setControlState('right', strafe === 2);
  bot.setControlState('jump', jump === 1);
  bot.setControlState('sprint', sprint === 1);
  if (attack === 1 && target && bot.entity) {
    const dist = bot.entity.position.distanceTo(target.position);
    if (dist <= 3.0) {
      try { bot.attack(target); } catch {}
    }
  }
}

async function scriptedB() {
  const bot = bots.SelfPlayB;
  const target = bot.players?.SelfPlayA?.entity;
  if (!bot.entity || !target) return;
  const dist = bot.entity.position.distanceTo(target.position);
  try { await bot.lookAt(target.position.offset(0, 1.6, 0), true); } catch {}
  bot.setControlState('forward', dist > 1.8);
  bot.setControlState('back', false);
  bot.setControlState('left', false);
  bot.setControlState('right', false);
  bot.setControlState('jump', false);
  bot.setControlState('sprint', dist > 2.2);
  if (dist <= 2.8) { try { bot.attack(target); } catch {} }
}

async function step(action, actionB = null) {
  stepCount += 1;
  const beforeA = lastHealth.SelfPlayA;
  const beforeB = lastHealth.SelfPlayB;
  await applyAction('SelfPlayA', action);
  if (actionB) await applyAction('SelfPlayB', actionB);
  else await scriptedB();
  await sleep(100);
  lastHealth.SelfPlayA = (await readHealth('SelfPlayA')) ?? lastHealth.SelfPlayA;
  lastHealth.SelfPlayB = (await readHealth('SelfPlayB')) ?? lastHealth.SelfPlayB;
  const damageToOpp = Math.max(0, beforeB - lastHealth.SelfPlayB);
  const damageToSelf = Math.max(0, beforeA - lastHealth.SelfPlayA);
  let reward = damageToOpp - 0.6 * damageToSelf;
  const targetA = bots.SelfPlayA.players?.SelfPlayB?.entity;
  if (action?.[4] === 1 && targetA && bots.SelfPlayA.entity && bots.SelfPlayA.entity.position.distanceTo(targetA.position) <= 3.0) reward += 0.02;
  let done = false;
  if (lastHealth.SelfPlayA <= 0) { reward -= 5; done = true; }
  if (lastHealth.SelfPlayB <= 0) { reward += 10; done = true; }
  if (stepCount >= maxSteps) done = true;
  return { obs: obsFor('SelfPlayA'), reward, done, info: { selfHealth: lastHealth.SelfPlayA, oppHealth: lastHealth.SelfPlayB, step: stepCount } };
}

const server = net.createServer((socket) => {
  let buffer = '';
  socket.on('data', async (chunk) => {
    buffer += chunk.toString();
    let idx;
    while ((idx = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, idx); buffer = buffer.slice(idx + 1);
      if (!line.trim()) continue;
      let req;
      try { req = JSON.parse(line); } catch { socket.write(JSON.stringify({ error: 'bad json' }) + '\n'); continue; }
      try {
        if (req.cmd === 'reset') { const obs = await reset(); socket.write(JSON.stringify({ obs, obsB: obsFor('SelfPlayB'), info: { selfHealth: lastHealth.SelfPlayA, oppHealth: lastHealth.SelfPlayB } }) + '\n'); }
        else if (req.cmd === 'step') socket.write(JSON.stringify(await step(req.action ?? [], req.actionB ?? null)) + '\n');
        else if (req.cmd === 'close') { socket.end(); }
        else socket.write(JSON.stringify({ error: 'unknown cmd' }) + '\n');
      } catch (e) { socket.write(JSON.stringify({ error: String(e?.message ?? e) }) + '\n'); }
    }
  });
});
server.listen(TCP_PORT, '127.0.0.1', () => console.log(`selfplay bridge listening ${TCP_PORT}`));
process.on('SIGINT', () => process.exit(0));
