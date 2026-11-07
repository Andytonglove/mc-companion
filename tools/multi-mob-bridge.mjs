#!/usr/bin/env node
// Multi-mob 1vK controller/bridge. Owns one bot, spawns K tagged mobs, tracks
// per-target health via RCON, and accepts an explicit target entity id per step.
import net from 'node:net';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { rconCommand, readRconPasswordFromProperties } from './rcon.mjs';

const PORT = Number(process.env.MM_SERVER_PORT ?? 25567);
const RCON = { host: '127.0.0.1', port: Number(process.env.MM_RCON_PORT ?? 25576), password: readRconPasswordFromProperties(process.env.MM_RCON_PASSWORD_PATH ?? '.server-rl/server.properties') };
const TCP_PORT = Number(process.env.MM_TCP_PORT ?? 8910);
const K = Math.max(1, Number(process.env.MM_TARGETS ?? 2));
const MAX_STEPS = Number(process.env.MM_MAX_STEPS ?? 200);
const BOT_NAME = process.env.MM_BOT ?? 'MultiMob0';
const TARGET_TYPE = process.env.MM_TARGET_TYPE ?? 'zombie';
const STATIC_TARGETS = process.env.MM_STATIC === '1' || process.env.MM_STATIC === 'true';
const rcon = (command) => rconCommand({ ...RCON, command });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const bot = mineflayer.createBot({ host: '127.0.0.1', port: PORT, version: '1.21.6', username: BOT_NAME, auth: 'offline', respawn: true });
bot.on('error', (e) => console.error('bot error', e.message));
bot.on('kicked', (r) => console.error('bot kicked', JSON.stringify(r)));
let lastPhysicsAt = Date.now();
bot.on('physicsTick', () => { lastPhysicsAt = Date.now(); });
await sleep(5000);

async function waitTicks(n) {
  if (!bot.waitForTicks) { await sleep(n * 50); return; }
  if (Date.now() - lastPhysicsAt > 500) { await sleep(n * 50); return; }
  const p = bot.waitForTicks(n); p.catch(() => {});
  await Promise.race([p, sleep(300)]);
}
const parseUuid = (text) => {
  const m = String(text).match(/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/i);
  return m ? m[1] : null;
};
const parseHealth = (text) => {
  const m = String(text).match(/has the following entity data: ([\d.]+)/);
  return m ? Number(m[1]) : null;
};
const healthOfBot = () => (typeof bot.health === 'number' ? bot.health : 20);

let targets = [];
let stepCount = 0;
let lastEntityId = new Map(); // entity id -> target index

function entitiesFor() {
  const self = bot.entity;
  if (!self) return [];
  const out = [];
  for (const e of Object.values(bot.entities ?? {})) {
    if (!e || e === self || !e.position) continue;
    const dx = e.position.x - self.position.x;
    const dz = e.position.z - self.position.z;
    const dy = e.position.y - self.position.y;
    const dist = Math.hypot(dx, dz);
    if (dist > 20) continue;
    const t = targets.find((x) => x.entityId === e.id);
    out.push({
      id: e.id, kind: e.type ?? 'unknown', name: e.username ?? e.name ?? e.displayName ?? 'unknown',
      isPlayer: Boolean(e.username) || e.type === 'player',
      x: e.position.x, y: e.position.y, z: e.position.z, dx, dy, dz, distance: dist,
      vx: e.velocity?.x ?? 0, vy: e.velocity?.y ?? 0, vz: e.velocity?.z ?? 0,
      height: e.height ?? 1.8, yaw: e.yaw ?? 0,
      health: t ? t.health : (typeof e.health === 'number' ? e.health : null),
    });
  }
  out.sort((a, b) => (Number(a.id) || 0) - (Number(b.id) || 0));
  return out.slice(0, 8);
}

function obs40() {
  const self = bot.entity;
  const o = new Array(40).fill(0);
  if (!self) return o;
  o[0] = Math.max(0, Math.min(1, healthOfBot() / 20));
  o[5] = self.position.x / 12;
  o[6] = self.position.z / 12;
  o[8] = self.onGround ? 1 : 0;
  o[12] = 1; // attack cooldown feature is only a hint here
  o[18] = self.position.y / 100;
  o[33] = self.onGround ? 1 : 0;
  o[34] = bot.controlState?.sprint ? 1 : 0;
  o[35] = String(bot.heldItem?.name ?? '').includes('sword') ? 1 : 0;
  o[36] = Boolean(bot.usingHeldItem && (bot.inventory?.slots?.[45]?.name ?? '').includes('shield')) ? 1 : 0;
  return o;
}

async function setupArena() {
  await rcon('setworldspawn 0 80 0');
  await rcon('fill -12 79 -12 12 79 12 minecraft:stone');
  await rcon('fill -12 80 -12 12 84 12 minecraft:air');
  await rcon('fill -13 80 -13 -12 84 13 minecraft:stone');
  await rcon('fill 12 80 -13 13 84 13 minecraft:stone');
  await rcon('fill -12 80 -13 12 84 -12 minecraft:stone');
  await rcon('fill -12 80 12 12 84 13 minecraft:stone');
  await rcon('time set midnight');
  await rcon('gamerule doDaylightCycle false');
  await rcon('gamerule keepInventory true');
}

async function spawnTargets(types) {
  await rcon('kill @e[tag=mm_target]');
  targets = [];
  const spots = [[5, 0], [-4, 4], [0, -5], [-5, -4]];
  for (let i = 0; i < K; i++) {
    const [x, z] = spots[i % spots.length];
    const type = types?.[i] ?? TARGET_TYPE;
    await rcon(`summon minecraft:${type} ${x} 80 ${z} {Tags:["mm_target","mm_target_${i}"],PersistenceRequired:1b,Silent:1b,NoAI:1b,DeathLootTable:"minecraft:empty"}`);
  }
  await waitTicks(3);
  for (let i = 0; i < K; i++) {
    const tag = `mm_target_${i}`;
    const health = parseHealth(await rcon(`data get entity @e[tag=${tag},limit=1] Health`));
    const ent = Object.values(bot.entities ?? {}).find((e) => e.position && Math.abs(e.position.x - spots[i % spots.length][0]) < 1.5 && Math.abs(e.position.z - spots[i % spots.length][1]) < 1.5);
    if (health == null) throw new Error(`target ${i} spawn/health failed`);
    targets.push({ index: i, tag, entityId: ent?.id ?? null, type: types?.[i] ?? TARGET_TYPE, health, maxHealth: health });
  }
  if (targets.length !== K) throw new Error(`expected ${K} targets, got ${targets.length}`);
  if (!STATIC_TARGETS) {
    for (const t of targets) {
      if (t.tag) await rcon(`data merge entity @e[tag=${t.tag},limit=1] {NoAI:0b}`);
    }
  }
  lastEntityId = new Map(targets.filter((t) => t.entityId != null).map((t) => [t.entityId, t.index]));
  await waitTicks(2);
}

async function refreshHealth() {
  const damages = {};
  const kills = [];
  for (const t of targets) {
    if (!t.tag) continue;
    const h = parseHealth(await rcon(`data get entity @e[tag=${t.tag},limit=1] Health`));
    if (h == null) continue;
    const d = Math.max(0, t.health - h);
    if (d > 0) damages[t.index] = d;
    if (t.health > 0 && h <= 0) kills.push(t.index);
    t.health = h;
  }
  return { damages, kills };
}

async function reset(options = {}) {
  stepCount = 0;
  await rcon('kill @e[tag=mm_target]');
  await setupArena();
  await rcon(`gamemode survival ${BOT_NAME}`);
  await rcon(`tp ${BOT_NAME} 0.5 80 0.5`);
  await rcon(`effect clear ${BOT_NAME}`);
  await rcon(`effect give ${BOT_NAME} minecraft:instant_health 1 10 true`);
  await rcon(`clear ${BOT_NAME}`);
  await rcon(`give ${BOT_NAME} minecraft:iron_sword 1`);
  await rcon(`item replace entity ${BOT_NAME} weapon.offhand with minecraft:shield 1`);
  await waitTicks(3);
  await spawnTargets(options.types);
  return { obs: obs40(), entities: entitiesFor(), info: { targets: targets.map((t) => ({ index: t.index, type: t.type, health: t.health, entityId: t.entityId })), selfHealth: healthOfBot() } };
}

async function applyAction(targetId, action) {
  const [forward = 0, strafe = 0, yawHead = 3, pitchHead = 1, attack = 0, shield = 0, jump = 0, sprint = 0] = action;
  const target = bot.entities?.[targetId];
  if (!target?.position || !bot.entity) return;
  try { await bot.lookAt(target.position.offset(0, 1.5, 0), true); } catch {}
  if (yawHead !== 3) {
    const yaw = bot.entity.yaw + (yawHead - 3) * 0.2;
    try { await bot.look(yaw, bot.entity.pitch, true); } catch {}
  }
  if (forward) bot.setControlState('forward', true);
  if (strafe === 1) bot.setControlState('left', true);
  if (strafe === 2) bot.setControlState('right', true);
  if (jump) bot.setControlState('jump', true);
  if (sprint) bot.setControlState('sprint', true);
  if (shield) { try { await bot.activateItem(true); } catch {} }
  const dist = bot.entity.position.distanceTo(target.position);
  if (attack && dist <= 3.2) { try { bot.attack(target); } catch {} }
  await waitTicks(2);
  bot.clearControlStates();
  if (bot.usingHeldItem) { try { await bot.deactivateItem(); } catch {} }
}

async function step(targetIndex, action) {
  stepCount++;
  const ti = Number(targetIndex);
  const t = ti > 0 ? targets.find((x) => x.index === ti - 1) : null;
  const targetId = t?.entityId ?? null;
  const beforeSelf = healthOfBot();
  if (targetId != null) await applyAction(targetId, action);
  const { damages, kills } = await refreshHealth();
  const selfAfter = healthOfBot();
  const dealt = Object.values(damages).reduce((s, x) => s + x, 0);
  const taken = Math.max(0, beforeSelf - selfAfter);
  const reward = 0.3 * dealt - 0.2 * taken + 2.0 * kills.length - 0.005;
  const alive = targets.filter((x) => x.health > 0).length;
  const done = alive === 0 || selfAfter <= 0 || stepCount >= MAX_STEPS;
  return {
    obs: obs40(), entities: entitiesFor(), reward, done,
    info: { step: stepCount, selectedTarget: targetIndex, damageByTarget: damages, kills, alive, selfHealth: selfAfter, targets: targets.map((x) => ({ index: x.index, health: x.health, entityId: x.entityId })) },
  };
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
        if (req.cmd === 'reset') { const r = await reset(req.options ?? {}); socket.write(JSON.stringify(r) + '\n'); }
        else if (req.cmd === 'step') { const r = await step(req.target ?? 0, req.action ?? []); socket.write(JSON.stringify(r) + '\n'); }
        else if (req.cmd === 'close') socket.end();
        else socket.write(JSON.stringify({ error: 'unknown cmd' }) + '\n');
      } catch (e) { socket.write(JSON.stringify({ error: String(e?.message ?? e) }) + '\n'); }
    }
  });
});
server.listen(TCP_PORT, '127.0.0.1', () => console.log(`multi-mob bridge listening ${TCP_PORT}`));
