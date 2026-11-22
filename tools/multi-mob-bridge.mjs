#!/usr/bin/env node
// Multi-mob 1vK controller/bridge. Owns one bot, spawns K tagged mobs, tracks
// per-target health via RCON, and accepts an explicit target **entity id** per
// step (the legacy 1-based target index is still accepted for old callers).
//
// The observation is the full 40-dim combat obs (same layout as the 1v1
// self-play bridge), not the old stub: target health/distance/aim error,
// cooldown, in-range, velocity, edges and aim-arc are all populated.  Heading
// is a real action:
//   assist=true  (default) -> lookAt(selected target) then apply the yaw/pitch
//                             residual bins; attack legality is checked on the
//                             final view, so a bad residual really misses.
//   assist=false            -> no lookAt; yaw/pitch bins turn from the current
//                             view (curriculum / pure-heading mode).
// If the selected target is missing/dead the bot still executes movement,
// shield, jump and sprint; only lookAt/attack are skipped.
import net from 'node:net';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { rconCommand, readRconPasswordFromProperties } from './rcon.mjs';
import { pitchDeltaRad, yawDeltaRad } from './action-bins.mjs';
import { ACTION_TICKS, checkAttack, pitchErrorTo, wrapPi, yawErrorTo } from './combat-rules.mjs';

const PORT = Number(process.env.MM_SERVER_PORT ?? 25567);
const RCON = { host: '127.0.0.1', port: Number(process.env.MM_RCON_PORT ?? 25576), password: readRconPasswordFromProperties(process.env.MM_RCON_PASSWORD_PATH ?? '.server-rl/server.properties') };
const TCP_PORT = Number(process.env.MM_TCP_PORT ?? 8910);
const K = Math.max(1, Number(process.env.MM_TARGETS ?? 2));
const MAX_STEPS = Number(process.env.MM_MAX_STEPS ?? 200);
const ARENA_ID = Number(process.env.MM_ARENA_ID ?? 0);
const ARENA_X = Number(process.env.MM_ARENA_X ?? ARENA_ID * 1000);
const TAG_PREFIX = `mm_a${ARENA_ID}`;
const BOT_NAME = process.env.MM_BOT ?? `MultiMob${ARENA_ID}`;
const TARGET_TYPE = process.env.MM_TARGET_TYPE ?? 'zombie';
const TARGET_TYPES = String(process.env.MM_TARGET_TYPES ?? '')
  .split(',').map((x) => x.trim()).filter(Boolean);
const STATIC_TARGETS = process.env.MM_STATIC === '1' || process.env.MM_STATIC === 'true';
const MOB_AI = process.env.MM_MOB_AI === '1' || process.env.MM_MOB_AI === 'true';
const TARGET_HEALTHS = String(process.env.MM_TARGET_HEALTHS ?? '').split(',').map((x) => Number(x)).filter((x) => Number.isFinite(x) && x > 0);
const ALLY_NAME = process.env.MM_ALLY ?? `MultiMobAlly${ARENA_ID}`;
const ALLY_ENABLED = process.env.MM_ALLY_DISABLE !== '1' && process.env.MM_ALLY_DISABLE !== 'true';
const ALLY_ATTACK = process.env.MM_ALLY_ATTACK === '1' || process.env.MM_ALLY_ATTACK === 'true';
const ALLY_ENEMY = process.env.MM_ALLY_ENEMY === '1' || process.env.MM_ALLY_ENEMY === 'true';
const ENEMY2_NAME = process.env.MM_ENEMY2_NAME ?? `MultiMobEnemy2${ARENA_ID}`;
const ENEMY2_ENABLED = process.env.MM_ENEMY2 === '1' || process.env.MM_ENEMY2 === 'true';
const MICRO_CONE_RAD = (20 * Math.PI) / 180;
const DISTANCE_SHAPING = Number(process.env.MM_DISTANCE_SHAPING ?? 0.03);
const COMBAT_TYPES = new Set(['player', 'mob', 'hostile', 'animal']);
const rcon = (command) => rconCommand({ ...RCON, command });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const bot = mineflayer.createBot({ host: '127.0.0.1', port: PORT, version: '1.21.6', username: BOT_NAME, auth: 'offline', respawn: true });
bot.on('error', (e) => console.error('bot error', e.message));
bot.on('kicked', (r) => console.error('bot kicked', JSON.stringify(r)));
const allyBot = ALLY_ENABLED
  ? mineflayer.createBot({ host: '127.0.0.1', port: PORT, version: '1.21.6', username: ALLY_NAME, auth: 'offline', respawn: true })
  : null;
allyBot?.on('error', (e) => console.error('ally error', e.message));
allyBot?.on('kicked', (r) => console.error('ally kicked', JSON.stringify(r)));
const enemy2Bot = ENEMY2_ENABLED
  ? mineflayer.createBot({ host: '127.0.0.1', port: PORT, version: '1.21.6', username: ENEMY2_NAME, auth: 'offline', respawn: true })
  : null;
enemy2Bot?.on('error', (e) => console.error('enemy2 error', e.message));
enemy2Bot?.on('kicked', (r) => console.error('enemy2 kicked', JSON.stringify(r)));
let lastPhysicsAt = Date.now();
bot.on('physicsTick', () => { lastPhysicsAt = Date.now(); });
await sleep(6000);

async function waitTicks(n) {
  if (!bot.waitForTicks) { await sleep(n * 50); return; }
  if (Date.now() - lastPhysicsAt > 500) { await sleep(n * 50); return; }
  const p = bot.waitForTicks(n); p.catch(() => {});
  await Promise.race([p, sleep(300)]);
}
const parseHealth = (text) => {
  const m = String(text).match(/has the following entity data: ([\d.]+)/);
  return m ? Number(m[1]) : null;
};
const healthOfBot = () => (typeof bot.health === 'number' ? bot.health : 20);
const heldWeaponName = () => bot.heldItem?.name ?? null;

let targets = [];
let stepCount = 0;
let allyAttackTimer = null;
let lastAllyAttackAt = 0;
let assistMode = 'full';
let allyAttackAttempts = 0;
let allyDamage = 0;
let lastAttackTick = -Infinity;
let attackIssued = false;
let lastAttackReason = 'none';
let recentSelfDamage = 0;
let recentTargetDamage = 0;

function allyEntity() {
  return allyBot?.entity ?? null;
}

function allyInSwingCone(selfPos, yaw, range = 3.2, cone = Math.PI / 3) {
  const ally = allyEntity();
  if (!selfPos || !ally?.position) return false;
  const dx = ally.position.x - selfPos.x;
  const dz = ally.position.z - selfPos.z;
  if (Math.hypot(dx, dz) > range) return false;
  return Math.abs(wrapPi(Math.atan2(-dx, -dz) - yaw)) <= cone;
}

function targetByEntityId(entityId) {
  if (entityId == null) return null;
  const id = Number(entityId);
  if (!Number.isFinite(id)) return null;
  return bot.entities?.[id] ?? null;
}

function targetHealthFor(entityId) {
  if (entityId != null && allyEntity()?.id === Number(entityId)) {
    return typeof allyBot?.health === 'number' ? allyBot.health : 20;
  }
  const t = targets.find((x) => x.entityId === entityId);
  if (t) return t.health;
  const e = targetByEntityId(entityId);
  return typeof e?.health === 'number' ? e.health : null;
}

function hasLineOfSight(target) {
  const self = bot.entity;
  if (!self || !target?.position) return false;
  try {
    const eye = self.position.offset(0, 1.62, 0);
    const aimY = Math.min(0.55 * (target.height ?? 1.8), 1.8);
    const to = target.position.offset(0, aimY, 0);
    const delta = to.minus(eye);
    const distance = delta.norm();
    if (distance <= 0.2) return true;
    const dir = delta.scaled(1 / distance);
    const hit = bot.world.raycast(eye, dir, Math.max(0.1, distance - 0.3));
    return hit == null;
  } catch {
    return true;
  }
}

function solidAt(offsetX, offsetZ) {
  const self = bot.entity;
  if (!self) return 0;
  try {
    const forward = { x: -Math.sin(self.yaw), z: -Math.cos(self.yaw) };
    const right = { x: -Math.cos(self.yaw), z: Math.sin(self.yaw) };
    const p = self.position.offset(forward.x * offsetX + right.x * offsetZ, -0.5, forward.z * offsetX + right.z * offsetZ);
    const block = bot.blockAt?.(p);
    return block?.boundingBox === 'block' ? 1 : 0;
  } catch {
    return 0;
  }
}

function entitiesFor() {
  const self = bot.entity;
  if (!self) return [];
  const out = [];
  const allyId = allyEntity()?.id;
  for (const e of Object.values(bot.entities ?? {})) {
    if (!e || e === self || !e.position) continue;
    const isAlly = !ALLY_ENEMY && allyId != null && e.id === allyId;
    const isEnemyPlayer = ALLY_ENEMY && allyId != null && e.id === allyId;
    const enemy2Id = enemy2Bot?.entity?.id;
    const isEnemyPlayer2 = enemy2Id != null && e.id === enemy2Id;
    const spawned = isAlly ? null : targets.find((x) => x.entityId === e.id);
    // Only tracked targets and the ally/enemy-player belong in the experiment observation.
    // Untagged leftovers from earlier runs must not become target slots.
    if (!spawned && !isAlly && !isEnemyPlayer && !isEnemyPlayer2) continue;
    const dx = e.position.x - self.position.x;
    const dz = e.position.z - self.position.z;
    const dy = e.position.y - self.position.y;
    const distance = Math.hypot(dx, dz);
    if (distance > 20) continue;
    const bearing = wrapPi(Math.atan2(-dx, -dz) - self.yaw);
    const health = isAlly
      ? (typeof allyBot?.health === 'number' ? allyBot.health : 20)
      : (isEnemyPlayer2
        ? (typeof enemy2Bot?.health === 'number' ? enemy2Bot.health : 20)
        : (spawned ? spawned.health : (typeof e.health === 'number' ? e.health : null)));
    out.push({
      id: e.id,
      kind: e.type ?? 'unknown',
      name: e.username ?? e.name ?? e.displayName ?? 'unknown',
      isPlayer: Boolean(e.username) || e.type === 'player',
      isAlly,
      isTarget: Boolean(spawned) || isEnemyPlayer || isEnemyPlayer2,
      x: e.position.x, y: e.position.y, z: e.position.z,
      dx, dy, dz, distance,
      bearing,
      vx: e.velocity?.x ?? 0, vy: e.velocity?.y ?? 0, vz: e.velocity?.z ?? 0,
      height: e.height ?? 1.8,
      yaw: e.yaw ?? 0,
      health,
      visible: hasLineOfSight(e) ? 1 : 0,
      threat: isAlly ? 0 : (distance < 4 && (e.type === 'hostile' || e.type === 'mob' || e.type === 'player') ? 1 : 0),
    });
  }
  out.sort((a, b) => (a.distance - b.distance) || ((Number(a.id) || 0) - (Number(b.id) || 0)));
  return out.slice(0, Math.max(K, 8));
}

function cooldownRatio(tick) {
  if (!Number.isFinite(lastAttackTick)) return 1;
  return Math.max(0, Math.min(1, (tick - lastAttackTick) / 13));
}

function obs40(selectedTargetId, tick) {
  const self = bot.entity;
  const o = new Array(40).fill(0);
  if (!self) return o;
  const target = targetByEntityId(selectedTargetId);
  const targetHealth = targetHealthFor(selectedTargetId);
  const forward = { x: -Math.sin(self.yaw), z: -Math.cos(self.yaw) };
  const right = { x: -Math.cos(self.yaw), z: Math.sin(self.yaw) };
  const velocity = self.velocity ?? { x: 0, y: 0, z: 0 };

  o[0] = Math.max(0, Math.min(1, healthOfBot() / 20));
  const localX = self.position.x - ARENA_X;
  o[5] = localX / 12;
  o[6] = self.position.z / 12;
  o[7] = Math.max(0, Math.min(1, Math.min(12 - Math.abs(localX), 12 - Math.abs(self.position.z)) / 12));
  o[8] = self.onGround ? 1 : 0;
  o[9] = (velocity.x * forward.x + velocity.z * forward.z) / 0.6;
  o[10] = (velocity.x * right.x + velocity.z * right.z) / 0.6;
  o[11] = (velocity.y ?? 0) / 0.6;
  o[12] = cooldownRatio(tick);
  o[18] = self.position.y / 100;
  o[21] = 1;
  o[23] = Math.max(0, 1 - stepCount / MAX_STEPS);
  o[24] = Math.max(0, Math.min(1, recentSelfDamage / 20));
  o[25] = Math.max(0, Math.min(1, recentTargetDamage / 20));
  o[26] = attackIssued ? 1 : 0;
  o[27] = Number.isFinite(lastAttackTick) ? Math.max(0, Math.min(1, (tick - lastAttackTick) / 13)) : 1;
  o[28] = 1;
  o[29] = solidAt(0.8, 0);
  o[30] = solidAt(0, -0.8);
  o[31] = solidAt(0, 0.8);
  o[32] = solidAt(-0.8, 0);
  o[33] = self.onGround ? 1 : 0;
  o[34] = bot.controlState?.sprint ? 1 : 0;
  o[35] = String(heldWeaponName() ?? '').includes('sword') ? 1 : 0;
  o[36] = Boolean(bot.usingHeldItem && (bot.inventory?.slots?.[45]?.name ?? '').includes('shield')) ? 1 : 0;

  if (target?.position) {
    const dx = target.position.x - self.position.x;
    const dz = target.position.z - self.position.z;
    const horizontal = Math.hypot(dx, dz);
    const yawError = yawErrorTo(self.position, target.position, self.yaw);
    const pitchError = pitchErrorTo(self.position, target.position, self.pitch, target.height ?? 1.8);
    const targetVelocity = target.velocity ?? { x: 0, y: 0, z: 0 };
    o[1] = targetHealth == null ? 0 : Math.max(0, Math.min(1, targetHealth / 20));
    o[2] = Math.min(1, horizontal / 12);
    o[3] = yawError / Math.PI;
    o[4] = pitchError / (Math.PI / 2);
    o[13] = Math.hypot(dx, (target.position.y - self.position.y), dz) <= 3.2 ? 1 : 0;
    o[14] = hasLineOfSight(target) ? 1 : 0;
    o[15] = (targetVelocity.x * forward.x + targetVelocity.z * forward.z) / 0.6;
    o[16] = (targetVelocity.x * right.x + targetVelocity.z * right.z) / 0.6;
    o[17] = (targetVelocity.y ?? 0) / 0.6;
    o[19] = target.position.y / 100;
    o[20] = Math.abs(yawError) < 0.22 ? 1 : 0;
    o[22] = targetHealth == null ? 0 : 1;
    o[38] = (target.height ?? 1.8) / 2;
    o[39] = Math.abs(yawError) < 0.35 ? 1 : 0;
  }
  return o;
}

async function setupArena() {
  const x0 = ARENA_X;
  if (ARENA_ID === 0) await rcon('setworldspawn 0 80 0');
  await rcon(`fill ${x0 - 12} 79 -12 ${x0 + 12} 79 12 minecraft:stone`);
  await rcon(`fill ${x0 - 12} 80 -12 ${x0 + 12} 84 12 minecraft:air`);
  await rcon(`fill ${x0 - 13} 80 -13 ${x0 - 12} 84 13 minecraft:stone`);
  await rcon(`fill ${x0 + 12} 80 -13 ${x0 + 13} 84 13 minecraft:stone`);
  await rcon(`fill ${x0 - 12} 80 -13 ${x0 + 12} 84 -12 minecraft:stone`);
  await rcon(`fill ${x0 - 12} 80 12 ${x0 + 12} 84 13 minecraft:stone`);
  await rcon('time set midnight');
  await rcon('gamerule doDaylightCycle false');
  await rcon('gamerule keepInventory true');
}

async function spawnTargets(types, options = {}) {
  const count = Math.max(1, Math.min(K, Number(options.targets ?? K)));
  const targetTypes = Array.from({ length: count }, (_, i) =>
    options.types?.[i] ?? types?.[i] ?? TARGET_TYPES[i % TARGET_TYPES.length] ?? TARGET_TYPE);
  const targetHealths = Array.from({ length: count }, (_, i) =>
    Number(options.healths?.[i] ?? TARGET_HEALTHS[i] ?? 20));
  const defaultSpots = [[5, 0], [-4, 4], [0, -5], [-5, -4]];
  const targetSpots = Array.from({ length: count }, (_, i) => {
    const p = options.positions?.[i];
    if (Array.isArray(p) && p.length >= 2) return [Number(p[0]), Number(p[1])];
    return defaultSpots[i % defaultSpots.length];
  });
  for (let i = 0; i < K; i++) {
    await rcon(`kill @e[tag=${TAG_PREFIX}_t${i}]`);
  }
  await rcon(`execute positioned ${ARENA_X} 80 0 run kill @e[type=minecraft:zombie,distance=..20]`);
  targets = [];
  // Summon in a high, unique stash first.  Old zombies (from earlier runs or
  // stale mineflayer cache) stay at y=80, so mapping by y>90 is unambiguous.
  const stash = [[ARENA_X, 95, 0], [ARENA_X + 2, 95, 0], [ARENA_X + 4, 95, 0], [ARENA_X + 6, 95, 0]];
  for (let i = 0; i < count; i++) {
    const [x, y, z] = stash[i % stash.length];
    const type = targetTypes[i];
    const spawnHealth = targetHealths[i];
    await rcon(`summon minecraft:${type} ${x} ${y} ${z} {Tags:["mm_target","${TAG_PREFIX}_t${i}"],PersistenceRequired:1b,Silent:1b,NoAI:${MOB_AI ? '0b' : '1b'},NoGravity:1b,Health:${spawnHealth}f,DeathLootTable:"minecraft:empty"}`);
  }
  await waitTicks(10);
  for (let i = 0; i < count; i++) {
    const tag = `${TAG_PREFIX}_t${i}`;
    const [sx, sy, sz] = stash[i % stash.length];
    const type = targetTypes[i];
    let ent = null;
    for (let attempt = 0; attempt < 20 && !ent; attempt++) {
      const candidates = Object.values(bot.entities ?? {})
        .filter((e) => e?.position && e.position.y > 90
          && String(e.name ?? e.displayName ?? '').toLowerCase().includes(String(type).toLowerCase()))
        .map((e) => ({ e, d: Math.hypot(e.position.x - sx, e.position.y - sy, e.position.z - sz) }))
        .filter(({ d }) => d < 3.5)
        .sort((a, b) => a.d - b.d);
      ent = candidates[0]?.e ?? null;
      if (!ent) await waitTicks(2);
    }
    if (!ent) throw new Error(`target ${i} entity id missing (entities=${Object.values(bot.entities ?? {}).length})`);
    const [sx2, sz2] = targetSpots[i];
    await rcon(`tp @e[tag=${tag},limit=1] ${ARENA_X + sx2} 80 ${sz2}`);
    await rcon(`data merge entity @e[tag=${tag},limit=1] {NoGravity:0b,NoAI:${STATIC_TARGETS ? '1' : '0'}b}`);
    await waitTicks(3);
    const health = parseHealth(await rcon(`data get entity @e[tag=${tag},limit=1] Health`));
    if (health == null) throw new Error(`target ${i} spawn/health failed`);
    targets.push({ index: i, tag, entityId: ent.id, type, health, maxHealth: health });
  }
  if (targets.length !== count) throw new Error(`expected ${count} targets, got ${targets.length}`);
  await waitTicks(3);
  startAllyAttackLoop();
}

async function entityExists(tag) {
  try {
    const response = String(await rcon(`execute if entity @e[tag=${tag},limit=1]`) ?? '');
    if (/test passed/i.test(response)) return true;
    if (/no entity|test failed|unknown|error/i.test(response)) return false;
    return response.trim() === '';
  } catch {
    return false;
  }
}

async function refreshHealth() {
  const damages = {};
  const kills = [];
  for (const t of targets) {
    if (!t.tag) continue;
    let h = parseHealth(await rcon(`data get entity @e[tag=${t.tag},limit=1] Health`));
    if (h == null) {
      // A dead target is removed from the entity list, so `data get` fails.
      // Only count it as dead if the tag really no longer exists.
      if (await entityExists(t.tag)) continue;
      h = 0;
    }
    const d = Math.max(0, t.health - h);
    if (d > 0) damages[t.index] = d;
    if (t.health > 0 && h <= 0) kills.push(t.index);
    t.health = h;
  }
  return { damages, kills };
}

function startAllyAttackLoop() {
  if (!ALLY_ATTACK || !allyBot || allyAttackTimer) return;
  allyAttackTimer = setInterval(async () => {
    try {
      if (!allyBot?.entity || (typeof allyBot.health === 'number' && allyBot.health <= 0)) return;
      const candidates = targets
        .filter((t) => t.health > 0)
        .map((t) => {
          const e = allyBot.entities?.[t.entityId] ?? bot.entities?.[t.entityId];
          return e?.position ? { e, d: allyBot.entity.position.distanceTo(e.position) } : null;
        })
        .filter(Boolean)
        .sort((a, b) => a.d - b.d);
      const nearest = candidates[0];
      if (!nearest) {
        allyBot.setControlState('forward', false);
        return;
      }
      await allyBot.lookAt(nearest.e.position.offset(0, 1.6, 0), true);
      allyBot.setControlState('forward', nearest.d > 2.9);
      if (nearest.d <= 3.2 && Date.now() - lastAllyAttackAt >= 1100) {
        allyBot.attack(nearest.e);
        lastAllyAttackAt = Date.now();
      }
    } catch {}
  }, 250);
}

async function reset(options = {}) {
  stepCount = 0;
  const rawAssist = options?.assist;
  assistMode = rawAssist === false || rawAssist === 'none' ? 'none' : (rawAssist === 'micro' ? 'micro' : 'full');
  allyAttackAttempts = 0;
  allyDamage = 0;
  lastAttackTick = -Infinity;
  attackIssued = false;
  lastAttackReason = 'none';
  recentSelfDamage = 0;
  recentTargetDamage = 0;
  await setupArena();
  await rcon(`gamemode survival ${BOT_NAME}`);
  await rcon(`tp ${BOT_NAME} ${ARENA_X + 0.5} 80 0.5`);
  await rcon(`effect clear ${BOT_NAME}`);
  await rcon(`effect give ${BOT_NAME} minecraft:instant_health 1 10 true`);
  await rcon(`clear ${BOT_NAME}`);
  await rcon(`give ${BOT_NAME} minecraft:iron_sword 1`);
  await rcon(`item replace entity ${BOT_NAME} weapon.offhand with minecraft:shield 1`);
  if (allyBot) {
    await rcon('gamerule doImmediateRespawn true');
    await rcon(`gamemode survival ${ALLY_NAME}`);
    await rcon(`tp ${ALLY_NAME} ${ARENA_X - 3} 80 -1`);
    await rcon(`effect clear ${ALLY_NAME}`);
    await rcon(`effect give ${ALLY_NAME} minecraft:instant_health 1 10 true`);
    if (ALLY_ENEMY) {
      await rcon(`give ${ALLY_NAME} minecraft:iron_sword 1`);
      await rcon(`item replace entity ${ALLY_NAME} weapon.offhand with minecraft:shield 1`);
    }
    if (ENEMY2_ENABLED && enemy2Bot) {
      await rcon(`gamemode survival ${ENEMY2_NAME}`);
      await rcon(`tp ${ENEMY2_NAME} ${ARENA_X - 1} 80 -3`);
      await rcon(`effect clear ${ENEMY2_NAME}`);
      await rcon(`effect give ${ENEMY2_NAME} minecraft:instant_health 1 10 true`);
      await rcon(`give ${ENEMY2_NAME} minecraft:iron_sword 1`);
      await rcon(`item replace entity ${ENEMY2_NAME} weapon.offhand with minecraft:shield 1`);
    }
  }
  await waitTicks(3);
  await spawnTargets(options.types, options);
  return {
    obs: obs40(null, 0),
    entities: entitiesFor(),
    selfYaw: bot.entity?.yaw ?? 0,
    info: {
      targets: targets.map((t) => ({ index: t.index, type: t.type, health: t.health, entityId: t.entityId })),
      selfHealth: healthOfBot(),
      assist: assistMode,
      ally: allyEntity() ? { entityId: allyEntity().id, health: allyBot?.health ?? 20 } : null,
    },
  };
}

async function applyAction(targetEntityId, action, tick) {
  const [forward = 0, strafe = 0, yawHead, pitchHead, attack = 0, shield = 0, jump = 0, sprint = 0] = action;
  const self = bot.entity;
  if (!self) return;
  const target = targetByEntityId(targetEntityId);
  let yaw = self.yaw;
  let pitch = self.pitch;
  attackIssued = false;
  if (target?.position) {
    if (assistMode !== 'none') {
      const yawError = Math.abs(yawErrorTo(self.position, target.position, self.yaw));
      if (assistMode === 'full' || yawError <= MICRO_CONE_RAD) {
        const aimY = Math.min(0.55 * (target.height ?? 1.8), 1.8);
        try { await bot.lookAt(target.position.offset(0, aimY, 0), true); } catch {}
        yaw = bot.entity?.yaw ?? yaw;
        pitch = bot.entity?.pitch ?? pitch;
      }
    }
    yaw += yawDeltaRad(yawHead);
    pitch += pitchDeltaRad(pitchHead);
    pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch));
    try { await bot.look(yaw, pitch, true); } catch {}
  } else {
    // No target: still let the policy turn to search / retreat.
    yaw += yawDeltaRad(yawHead);
    pitch += pitchDeltaRad(pitchHead);
    pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch));
    try { await bot.look(yaw, pitch, true); } catch {}
  }

  if (forward) bot.setControlState('forward', true);
  if (strafe === 1) bot.setControlState('left', true);
  if (strafe === 2) bot.setControlState('right', true);
  if (jump) bot.setControlState('jump', true);
  if (sprint) bot.setControlState('sprint', true);
  if (shield) { try { await bot.activateItem(true); } catch {} }

  if (attack && target?.position) {
    const visible = hasLineOfSight(target);
    const legality = checkAttack({
      selfPos: bot.entity.position,
      targetPos: target.position,
      yaw: bot.entity.yaw,
      pitch: bot.entity.pitch,
      targetHeight: target.height ?? 1.8,
      tick,
      lastAttackTick,
      weaponName: heldWeaponName(),
      visible,
      shielding: Boolean(shield),
      assist: false,
      targetIsAlly: Boolean(target && allyEntity()?.id === target.id),
      allyInCone: allyInSwingCone(bot.entity.position, bot.entity.yaw),
    });
    if (legality.ok) {
      try { bot.attack(target); attackIssued = true; lastAttackTick = tick; } catch {}
      lastAttackReason = 'ok';
    } else {
      lastAttackReason = legality.reason ?? 'invalid';
      if (lastAttackReason === 'ally_target' || lastAttackReason === 'ally_in_cone') allyAttackAttempts += 1;
    }
  } else if (attack) {
    lastAttackReason = 'target_missing';
  } else {
    lastAttackReason = 'none';
  }

  await waitTicks(2);
  bot.clearControlStates();
  if (bot.usingHeldItem) { try { await bot.deactivateItem(); } catch {} }
}

let lastEnemyAttackAt = 0;

let lastEnemy2AttackAt = 0;

async function attackLearnerWith(enemyBot, lastKey) {
  if (!enemyBot?.entity || (typeof enemyBot.health === 'number' && enemyBot.health <= 0) || !bot?.entity) return;
  const self = enemyBot.entity.position;
  const target = bot.entity.position;
  const distance = self.distanceTo(target);
  try { await enemyBot.lookAt(target.offset(0, 1.5, 0), true); } catch {}
  enemyBot.setControlState('forward', distance > 2.6);
  enemyBot.setControlState('sprint', distance > 3.0);
  const now = Date.now();
  const last = lastKey === 'ally' ? lastEnemyAttackAt : lastEnemy2AttackAt;
  if (distance <= 3.2 && now - last >= 900) {
    if (lastKey === 'ally') lastEnemyAttackAt = now; else lastEnemy2AttackAt = now;
    try { enemyBot.attack(bot.entity); } catch {}
  }
}

async function enemyPlayerAct() {
  if (!ALLY_ENEMY) return;
  await attackLearnerWith(allyBot, 'ally');
  if (ENEMY2_ENABLED) await attackLearnerWith(enemy2Bot, 'enemy2');
}

async function step(targetEntityId, action) {
  const tick = stepCount * ACTION_TICKS;
  stepCount += 1;
  const beforeSelf = healthOfBot();
  const beforeAlly = typeof allyBot?.health === 'number' ? allyBot.health : 20;
  const alliesAtStart = allyAttackAttempts;
  const beforeTarget = targetByEntityId(targetEntityId);
  const beforeDistance = beforeTarget?.position && bot.entity ? bot.entity.position.distanceTo(beforeTarget.position) : 0;
  const requestedAttack = Number(action?.[4] ?? 0) === 1;
  await applyAction(targetEntityId, action, tick);
  await enemyPlayerAct();
  const { damages, kills } = await refreshHealth();
  const selfAfter = healthOfBot();
  const dealt = Object.values(damages).reduce((sum, value) => sum + value, 0);
  const taken = Math.max(0, beforeSelf - selfAfter);
  const allyAfter = typeof allyBot?.health === 'number' ? allyBot.health : 20;
  allyDamage = Math.max(0, beforeAlly - allyAfter);
  const allyAttemptsThisStep = allyAttackAttempts - alliesAtStart;
  recentSelfDamage = taken;
  recentTargetDamage = dealt;
  const afterTarget = targetByEntityId(targetEntityId);
  const afterDistance = afterTarget?.position && bot.entity ? bot.entity.position.distanceTo(afterTarget.position) : 0;
  const distanceShaping = DISTANCE_SHAPING !== 0 && (beforeDistance || afterDistance)
    ? DISTANCE_SHAPING * (Math.min(beforeDistance, 8) - Math.min(afterDistance, 8))
    : 0;
  const invalidAttack = requestedAttack && lastAttackReason !== 'ok' ? 1 : 0;
  const timedOut = stepCount >= MAX_STEPS ? 1 : 0;
  const died = selfAfter <= 0 ? 1 : 0;
  // Same shape as the executor's combat reward (spec 10.5).
  const reward = 0.25 * dealt - 0.30 * taken + 5.0 * kills.length
    - 0.03 * invalidAttack - 0.5 * allyAttemptsThisStep
    - 0.01 - 0.5 * timedOut - 5.0 * died + distanceShaping;
  const alive = targets.filter((x) => x.health > 0).length;
  const done = alive === 0 || selfAfter <= 0 || stepCount >= MAX_STEPS;
  return {
    obs: obs40(targetEntityId, tick + ACTION_TICKS),
    entities: entitiesFor(),
    selfYaw: bot.entity?.yaw ?? 0,
    reward,
    done,
    info: {
      step: stepCount,
      selectedTarget: targetEntityId,
      damageByTarget: damages,
      kills,
      alive,
      selfHealth: selfAfter,
      assist: assistMode,
      allyDamage,
      allyAttackAttempts,
      attackIssued,
      attackReason: lastAttackReason,
      targets: targets.map((x) => ({ index: x.index, health: x.health, entityId: x.entityId })),
    },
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
        if (req.cmd === 'reset') {
          const r = await reset(req.options ?? {});
          socket.write(JSON.stringify(r) + '\n');
        } else if (req.cmd === 'step') {
          let targetId = req.targetId ?? null;
          if (targetId == null && req.target != null) {
            const ti = Number(req.target);
            targetId = targets.find((x) => x.index === ti - 1)?.entityId ?? null;
          }
          const r = await step(targetId, req.action ?? []);
          socket.write(JSON.stringify(r) + '\n');
        } else if (req.cmd === 'close') socket.end();
        else socket.write(JSON.stringify({ error: 'unknown cmd' }) + '\n');
      } catch (e) { socket.write(JSON.stringify({ error: String(e?.message ?? e) }) + '\n'); }
    }
  });
});
server.listen(TCP_PORT, '127.0.0.1', () => console.log(`multi-mob bridge listening ${TCP_PORT}`));
