#!/usr/bin/env node
// 2v2 (four player bot) N-bot bridge.  One JSON line per TCP request; every
// step is 2 game ticks.
//
//   A1 = learner   (target-lock 8-head action, 40-d base obs + 4 entity slots)
//   A2 = scripted enemy-team ally
//   B1, B2 = scripted opponents
//
// The learner observation keeps four fixed slots ([B1, B2, A2, empty]); the
// ally is flagged isAlly and excluded from the 5-wide target mask.  Scripted
// bots use RCON actual player positions for movement/aim/attack, so a reset
// teleport cannot leave them chasing a stale client-side position (the bug
// fixed for the two-bot bridge in docs/SELFPLAY_RCON_2026-11-11.md).
//
// Dead bots are NOT auto-respawned (mineflayer respawn:false): an episode is a
// deathmatch and `reset` explicitly respawns every dead bot before placing it.
import net from 'node:net';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { rconCommand, readRconPasswordFromProperties } from './rcon.mjs';
import { pitchDeltaRad, yawDeltaRad } from './action-bins.mjs';
import { ACTION_TICKS, checkAttack, wrapPi } from './combat-rules.mjs';
import {
  ALL_BOTS,
  K_ENTITY_SLOTS,
  TEAM_A,
  TEAM_B,
  enemiesOf,
  slotsFor,
  targetMaskFor,
  targetNameForSlot,
  teamOf,
  teamReward,
  teamWiped,
} from './nbot-rules.mjs';

const PORT = Number(process.env.NB_SERVER_PORT ?? 25568);
const RCON = {
  host: '127.0.0.1',
  port: Number(process.env.NB_RCON_PORT ?? 25577),
  password: readRconPasswordFromProperties(process.env.NB_RCON_PASSWORD_PATH ?? '.server-rl2/server.properties'),
};
const TCP_PORT = Number(process.env.NB_TCP_PORT ?? 8920);
const ARENA_ID = Number(process.env.NB_ARENA_ID ?? 0);
const ARENA_X = Number(process.env.NB_ARENA_X ?? ARENA_ID * 1000);
const BASE_MAX_STEPS = Number(process.env.NB_MAX_STEPS ?? 240);
const START_DISTANCE = Number(process.env.NB_DISTANCE ?? 3.5);
const SPAWN_Z = Number(process.env.NB_SPAWN_Z ?? 1.5);
const SCRIPT_ATTACK_RANGE = Number(process.env.NB_SCRIPT_ATTACK_RANGE ?? 3.0);
const SCRIPT_ATTACK_COOLDOWN_MS = Number(process.env.NB_SCRIPT_ATTACK_COOLDOWN_MS ?? 1050);
const SCRIPT_SPRINT = process.env.NB_SCRIPT_SPRINT !== '0' && process.env.NB_SCRIPT_SPRINT !== 'false';
const POS_TTL_MS = Number(process.env.NB_POS_TTL_MS ?? 60);
const A1_SCRIPTED = process.env.NB_A1_SCRIPTED === '1' || process.env.NB_A1_SCRIPTED === 'true';

const NAME = {
  A1: `NbotA1${ARENA_ID}`,
  A2: `NbotA2${ARENA_ID}`,
  B1: `NbotB1${ARENA_ID}`,
  B2: `NbotB2${ARENA_ID}`,
};
const rcon = (command) => rconCommand({ ...RCON, command });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value));

const bots = {};
const posCache = new Map(); // key -> {pos: {x,y,z}, at}
const deaths = Object.fromEntries(ALL_BOTS.map((key) => [key, 0]));
const deathsAtReset = Object.fromEntries(ALL_BOTS.map((key) => [key, 0]));
const lastHealth = Object.fromEntries(ALL_BOTS.map((key) => [key, 20]));
const lastAttackTick = Object.fromEntries(ALL_BOTS.map((key) => [key, -Infinity]));
const lastAttackAt = Object.fromEntries(ALL_BOTS.map((key) => [key, -1e9]));
const lastSwingAt = Object.fromEntries(ALL_BOTS.map((key) => [key, -1e9]));
const attackIssued = Object.fromEntries(ALL_BOTS.map((key) => [key, false]));
const recentDamage = Object.fromEntries(ALL_BOTS.map((key) => [key, 0]));
let recentDealt = 0;
let stepCount = 0;
let maxSteps = BASE_MAX_STEPS;
let selectedTargetName = null;
let lastPhysicsAt = Date.now();

for (const key of ALL_BOTS) {
  const bot = mineflayer.createBot({
    host: '127.0.0.1',
    port: PORT,
    version: '1.21.6',
    username: NAME[key],
    auth: 'offline',
    // Auto-respawn at the arena spawnpoint; death is still detected by the
    // death event / health transition, and reset repositions all bots.
    respawn: true,
  });
  bot.on('error', (error) => console.error(NAME[key], error.message));
  bot.on('kicked', (reason) => console.error(NAME[key], 'kicked', JSON.stringify(reason)));
  bot.on('death', () => { deaths[key] += 1; console.error(NAME[key], 'died'); });
  bots[key] = bot;
}
bots.A1.on('physicsTick', () => { lastPhysicsAt = Date.now(); });
await sleep(4000);

// Wait until every bot is spawned and its health packet arrived.
{
  const startedAt = Date.now();
  const ready = () => ALL_BOTS.every((key) => bots[key]?.entity && typeof bots[key].health === 'number');
  while (!ready() && Date.now() - startedAt < 15000) await sleep(250);
  if (!ready()) {
    const missing = ALL_BOTS.filter((key) => !bots[key]?.entity || typeof bots[key].health !== 'number');
    console.error('bots not ready:', missing.join(','));
  }
}

try {
  await rcon('time set midnight');
  await rcon('gamerule doDaylightCycle false');
  await rcon('gamerule keepInventory true');
  await rcon('gamerule doImmediateRespawn false');
} catch (error) {
  console.error('startup gamerules failed', error?.message ?? error);
}

async function waitTicks(n) {
  const bot = bots.A1;
  if (!bot?.waitForTicks) { await sleep(n * 50); return; }
  // The server can stop ticking under load; do not wait seconds for a tick
  // that will never come.
  if (Date.now() - lastPhysicsAt > 500) { await sleep(n * 50); return; }
  const pending = bot.waitForTicks(n);
  pending.catch(() => {});
  await Promise.race([pending, sleep(300)]);
}

function healthOf(key) {
  const health = bots[key]?.health;
  return typeof health === 'number' ? health : (lastHealth[key] ?? 20);
}

function isDead(key) {
  return deaths[key] > deathsAtReset[key] || healthOf(key) <= 0;
}

function aliveMap() {
  return Object.fromEntries(ALL_BOTS.map((key) => [key, !isDead(key)]));
}

/** Respawn a dead bot (mineflayer never auto-respawns with respawn:false). */
async function ensureAlive(key) {
  const bot = bots[key];
  // Manual respawn can be delayed under server load; retry in short cycles
  // instead of failing the whole env reset after one 4s wait.
  for (let cycle = 0; cycle < 4; cycle += 1) {
    if (bot?.health > 0 && bot?.isAlive) return;
    try { bot?.respawn?.(); } catch {}
    for (let attempt = 0; attempt < 60; attempt += 1) {
      if (bot?.health > 0 && bot?.isAlive) return;
      await sleep(100);
    }
  }
}

function Vec3Ctor() {
  return Object.values(bots).find((bot) => bot?.entity?.position)?.entity.position.constructor ?? null;
}

function makeVec(pos, dy = 0) {
  const Ctor = Vec3Ctor();
  if (!Ctor) return null;
  return new Ctor(pos.x, pos.y + dy, pos.z);
}

/**
 * Actual server-side player position from RCON (cached briefly).  The client
 * player-entity cache does not reliably follow `tp`, which is exactly the
 * stale-target bug the two-bot bridge hit after reset.
 */
async function serverPos(key) {
  const cached = posCache.get(key);
  if (cached && Date.now() - cached.at < POS_TTL_MS) return cached.pos;
  const name = NAME[key];
  try {
    const text = String(await rcon(`data get entity @e[type=player,name=${name},limit=1] Pos`) ?? '');
    const match = text.match(/\[(-?[\d.]+)d, (-?[\d.]+)d, (-?[\d.]+)d\]/);
    if (match) {
      const pos = { x: Number(match[1]), y: Number(match[2]), z: Number(match[3]) };
      posCache.set(key, { pos, at: Date.now() });
      return pos;
    }
  } catch {}
  const fallback = bots[key]?.entity?.position;
  if (fallback) {
    const pos = { x: fallback.x, y: fallback.y, z: fallback.z };
    posCache.set(key, { pos, at: Date.now() });
    return pos;
  }
  return cached?.pos ?? null;
}

async function refreshPositions() {
  await Promise.all(ALL_BOTS.map((key) => serverPos(key)));
}

function findEntity(bot, key) {
  if (!bot) return null;
  const name = NAME[key];
  const live = Object.values(bot.entities ?? {}).find((entity) => entity?.username === name && entity.position);
  if (live) return live;
  const cached = bot.players?.[name]?.entity;
  return cached?.position ? cached : null;
}

function hasLineOfSight(bot, target) {
  if (!bot?.entity || !target?.position) return false;
  try {
    const eye = bot.entity.position.offset(0, 1.62, 0);
    const aimY = Math.min(0.55 * (target.height ?? 1.8), 1.8);
    const to = target.position.offset(0, aimY, 0);
    const delta = to.minus(eye);
    const distance = delta.norm();
    if (distance <= 0.2) return true;
    return bot.world.raycast(eye, delta.scaled(1 / distance), Math.max(0.1, distance - 0.3)) == null;
  } catch {
    return true;
  }
}

function solidAt(bot, position) {
  try {
    const block = bot.blockAt(position);
    return Boolean(block && block.name !== 'air' && block.boundingBox === 'block');
  } catch {
    return false;
  }
}

/** Nearest living enemy of `key` using actual server positions. */
function nearestEnemyName(key) {
  const selfPos = posCache.get(key)?.pos ?? bots[key]?.entity?.position ?? null;
  if (!selfPos) return null;
  let best = null;
  let bestDistance = Infinity;
  for (const enemy of enemiesOf(key)) {
    if (isDead(enemy)) continue;
    const pos = posCache.get(enemy)?.pos ?? bots[enemy]?.entity?.position ?? null;
    if (!pos) continue;
    const distance = Math.hypot(pos.x - selfPos.x, pos.z - selfPos.z);
    if (distance < bestDistance) { best = enemy; bestDistance = distance; }
  }
  return best;
}

/** Target slot -> living enemy key; ally/empty/dead slots resolve to null. */
function scriptedTeacherAction(key = 'A1') {
  const alive = aliveMap();
  const targetName = nearestEnemyName(key);
  const slot = targetName ? Math.max(0, slotsFor(key).indexOf(targetName) + 1) : 0;
  const selfPos = posCache.get(key)?.pos ?? bots[key]?.entity?.position ?? null;
  const targetPos = targetName ? (posCache.get(targetName)?.pos ?? bots[targetName]?.entity?.position ?? null) : null;
  const dist = selfPos && targetPos ? Math.hypot(targetPos.x - selfPos.x, targetPos.z - selfPos.z) : 99;
  const attack = slot > 0 && dist <= 3.0 ? 1 : 0;
  // Match scriptedAct: only move forward when out of melee range; never
  // teach "back up while attacking" (that made BC learn to retreat and die).
  const forward = dist > 1.8 ? 1 : 0;
  const shield = dist < 2.0 && !attack ? 1 : 0;
  return [slot, forward, 0, attack, shield, 0, 0, 0];
}

function resolveTarget(key, slot) {
  const name = targetNameForSlot(key, slot);
  if (!name) return null;
  if (teamOf(name) === teamOf(key)) return null; // target-masked ally
  if (isDead(name)) return null;
  return name;
}

function targetHeadToNine(key, action) {
  const values = Array.from(action ?? []);
  const slot = Number(values[0] ?? 0);
  const target = resolveTarget(key, slot);
  // target, forward, strafe, attack, shield, jump, sprint, use -> 9-head with
  // neutral yaw/pitch; the target head aims by lookAt.
  return {
    slot,
    target,
    action: [
      Number(values[1] ?? 0), Number(values[2] ?? 0), 3, 1,
      Number(values[3] ?? 0), Number(values[4] ?? 0), Number(values[5] ?? 0),
      Number(values[6] ?? 0), Number(values[7] ?? 0),
    ],
  };
}

function buildEntitySlot(key, slotName) {
  const self = bots[key]?.entity?.position ?? null;
  const ally = slotName ? teamOf(slotName) === teamOf(key) : false;
  if (!slotName || !self) {
    return {
      present: false,
      id: null,
      kind: 'player',
      name: slotName ? NAME[slotName] : '',
      isPlayer: Boolean(slotName),
      isAlly: ally,
      isTarget: Boolean(slotName) && !ally,
      x: 0, y: 0, z: 0, dx: 0, dy: 0, dz: 0, distance: 16,
      vx: 0, vy: 0, vz: 0, height: 1.8, health: 0, visible: 0, threat: 0,
    };
  }
  const pos = posCache.get(slotName)?.pos ?? bots[slotName]?.entity?.position ?? null;
  const alive = !isDead(slotName);
  const entity = findEntity(bots[key], slotName);
  if (!pos || !alive) {
    return {
      present: false,
      id: null,
      kind: 'player',
      name: NAME[slotName],
      isPlayer: true,
      isAlly: ally,
      isTarget: !ally,
      x: 0, y: 0, z: 0, dx: 0, dy: 0, dz: 0, distance: 16,
      vx: 0, vy: 0, vz: 0, height: 1.8, health: 0, visible: 0, threat: 0,
    };
  }
  const dx = pos.x - self.x;
  const dy = pos.y - self.y;
  const dz = pos.z - self.z;
  const distance = Math.hypot(dx, dz);
  const aimPos = makeVec(pos, 0) ?? pos;
  return {
    present: true,
    id: entity?.id ?? null,
    kind: entity?.type ?? 'player',
    name: NAME[slotName],
    isPlayer: true,
    isAlly: ally,
    isTarget: !ally,
    x: pos.x, y: pos.y, z: pos.z,
    dx, dy, dz, distance,
    vx: entity?.velocity?.x ?? 0,
    vy: entity?.velocity?.y ?? 0,
    vz: entity?.velocity?.z ?? 0,
    height: entity?.height ?? 1.8,
    health: healthOf(slotName),
    visible: hasLineOfSight(bots[key], { position: aimPos, height: entity?.height ?? 1.8 }) ? 1 : 0,
    threat: !ally && distance < 4 ? 1 : 0,
  };
}

/** Four fixed A1 slots: [B1, B2, A2, empty]. */
function entitiesFor(key) {
  const slots = slotsFor(key);
  const out = [];
  for (let index = 0; index < K_ENTITY_SLOTS; index += 1) {
    out.push(buildEntitySlot(key, slots[index] ?? null));
  }
  return out;
}

function cooldownRatio(key, tick) {
  if (!Number.isFinite(lastAttackTick[key])) return 1;
  return clamp((tick - lastAttackTick[key]) / 13, 0, 1);
}

/**
 * 40-d combat obs, same layout as the two-bot bridge so the 8k target-head
 * checkpoint keeps its input distribution.  Target-relative fields follow the
 * selected target (or the nearest living enemy when no target was applied).
 */
function obsFor(key, targetName) {
  const bot = bots[key];
  const self = bot?.entity;
  const result = new Array(40).fill(0);
  result[12] = 1; // cooldown ready while no target is perceived
  if (!self) return result;
  const tick = stepCount * ACTION_TICKS;
  const selfPos = self.position;
  result[0] = clamp(healthOf(key) / 20, 0, 1);
  const localX = selfPos.x - ARENA_X;
  result[5] = localX / 12;
  result[6] = selfPos.z / 12;
  result[7] = clamp(Math.min(12 - Math.abs(localX), 12 - Math.abs(selfPos.z)) / 12, 0, 1);
  result[8] = self.onGround ? 1 : 0;
  const velocity = self.velocity ?? { x: 0, y: 0, z: 0 };
  const forward = { x: -Math.sin(self.yaw), z: -Math.cos(self.yaw) };
  const right = { x: -forward.z, z: forward.x };
  result[9] = (velocity.x * forward.x + velocity.z * forward.z) / 0.6;
  result[10] = (velocity.x * right.x + velocity.z * right.z) / 0.6;
  result[11] = (velocity.y ?? 0) / 0.6;
  result[18] = selfPos.y / 100;
  result[21] = 1;
  result[23] = clamp(1 - stepCount / Math.max(1, maxSteps), 0, 1);
  result[24] = clamp(recentDamage[key] / 20, 0, 1);
  result[25] = clamp(recentDealt / 20, 0, 1);
  result[26] = attackIssued[key] ? 1 : 0;
  result[27] = Math.min(1, (Date.now() - lastSwingAt[key]) / 1000);
  result[33] = self.onGround ? 1 : 0;
  result[34] = bot.controlState?.sprint ? 1 : 0;
  result[35] = String(bot.heldItem?.name ?? '').includes('sword') ? 1 : 0;
  result[36] = (bot.usingHeldItem && String(bot.inventory?.slots?.[45]?.name ?? '').includes('shield')) ? 1 : 0;
  result[37] = 0; // no armor in the snn loadout
  const targetPos = targetName ? (posCache.get(targetName)?.pos ?? bots[targetName]?.entity?.position ?? null) : null;
  if (targetName && targetPos) {
    const targetEntity = findEntity(bot, targetName);
    const dx = targetPos.x - selfPos.x;
    const dy = targetPos.y - selfPos.y;
    const dz = targetPos.z - selfPos.z;
    const distance = Math.hypot(dx, dz);
    const yawError = wrapPi(Math.atan2(-dx, -dz) - self.yaw);
    const pitchError = Math.atan2(dy, Math.max(0.01, distance));
    const targetVelocity = targetEntity?.velocity ?? { x: 0, y: 0, z: 0 };
    result[12] = cooldownRatio(key, tick);
    result[1] = clamp(healthOf(targetName) / 20, 0, 1);
    result[2] = Math.min(1, distance / 12);
    result[3] = yawError / Math.PI;
    result[4] = pitchError / (Math.PI / 2);
    result[13] = Math.hypot(dx, dy, dz) <= 3.2 ? 1 : 0;
    result[14] = hasLineOfSight(bot, { position: makeVec(targetPos, 0) ?? targetPos, height: targetEntity?.height ?? 1.8 }) ? 1 : 0;
    result[15] = (targetVelocity.x * forward.x + targetVelocity.z * forward.z) / 0.6;
    result[16] = (targetVelocity.x * right.x + targetVelocity.z * right.z) / 0.6;
    result[17] = (targetVelocity.y ?? 0) / 0.6;
    result[19] = targetPos.y / 100;
    result[20] = Math.abs(yawError) < 0.22 ? 1 : 0;
    result[22] = 1;
    result[28] = Math.min(1, (Date.now() - lastSwingAt[targetName]) / 1000);
    result[38] = (targetEntity?.height ?? 1.8) / 2;
    result[39] = Math.abs(yawError) < 0.35 ? 1 : 0;
  }
  result[29] = solidAt(bot, selfPos.offset(forward.x * 0.8, 0, forward.z * 0.8)) ? 1 : 0;
  result[30] = solidAt(bot, selfPos.offset(-right.x * 0.8, 0, -right.z * 0.8)) ? 1 : 0;
  result[31] = solidAt(bot, selfPos.offset(right.x * 0.8, 0, right.z * 0.8)) ? 1 : 0;
  result[32] = solidAt(bot, selfPos.offset(-forward.x * 0.8, 0, -forward.z * 0.8)) ? 1 : 0;
  return result;
}

async function setupArena() {
  const x0 = ARENA_X;
  await rcon(`forceload add ${x0 - 12} -12 ${x0 + 12} 12`);
  await rcon(`fill ${x0 - 12} 79 -12 ${x0 + 12} 79 12 minecraft:stone`);
  await rcon(`fill ${x0 - 12} 80 -12 ${x0 + 12} 84 12 minecraft:air`);
  await rcon('time set midnight');
  await rcon('gamerule doDaylightCycle false');
  await rcon('gamerule keepInventory true');
  await rcon('gamerule doImmediateRespawn false');
}

function spawnSpots(distance) {
  return {
    A1: { x: ARENA_X - distance, z: SPAWN_Z },
    A2: { x: ARENA_X - distance, z: -SPAWN_Z },
    B1: { x: ARENA_X + distance, z: SPAWN_Z },
    B2: { x: ARENA_X + distance, z: -SPAWN_Z },
  };
}

function resolveHealths(options = {}) {
  const healths = { A1: 20, A2: 20, B1: 20, B2: 20 };
  const perBot = options.healths ?? {};
  for (const key of ALL_BOTS) {
    if (perBot[key] != null) healths[key] = perBot[key];
  }
  if (options.aHealth != null) healths.A1 = options.aHealth;
  if (options.a2Health != null) healths.A2 = options.a2Health;
  if (options.bHealth != null) { healths.B1 = options.bHealth; healths.B2 = options.bHealth; }
  for (const key of ALL_BOTS) healths[key] = clamp(Math.round(Number(healths[key])), 1, 20);
  return healths;
}

async function applyLoadout(key) {
  const name = NAME[key];
  await rcon(`gamemode survival ${name}`);
  await rcon(`clear ${name}`);
  await rcon(`give ${name} minecraft:iron_sword 1`);
  await rcon(`item replace entity ${name} weapon.offhand with minecraft:shield 1`);
  await rcon(`effect clear ${name}`);
  await rcon(`effect give ${name} minecraft:instant_health 1 10 true`);
}

async function reset(options = {}) {
  maxSteps = Number.isFinite(Number(options.maxSteps)) ? Number(options.maxSteps) : BASE_MAX_STEPS;
  stepCount = 0;
  recentDealt = 0;
  selectedTargetName = null;
  await setupArena();
  for (const key of ALL_BOTS) await ensureAlive(key);
  const deadAfterRespawn = ALL_BOTS.filter((key) => !(bots[key]?.health > 0 && bots[key]?.isAlive));
  if (deadAfterRespawn.length > 0) {
    throw new Error(`failed to respawn before reset: ${deadAfterRespawn.map((key) => NAME[key]).join(',')}`);
  }
  const distance = clamp(Number(options.distance ?? START_DISTANCE), 2.2, 9);
  const spots = spawnSpots(distance);
  for (const key of ALL_BOTS) {
    const spot = spots[key];
    await rcon(`spawnpoint ${NAME[key]} ${spot.x} 80 ${spot.z}`);
  }
  for (const key of ALL_BOTS) {
    const spot = spots[key];
    await rcon(`tp ${NAME[key]} ${spot.x} 80 ${spot.z}`);
  }
  await waitTicks(3);
  await refreshPositions();
  // Chunk load / teleport can miss on a fresh arena; re-issue once and verify.
  for (const key of ALL_BOTS) {
    const spot = spots[key];
    const pos = posCache.get(key)?.pos;
    if (!pos || Math.abs(pos.x - spot.x) > 6 || Math.abs(pos.z - spot.z) > 6) {
      await rcon(`tp ${NAME[key]} ${spot.x} 80 ${spot.z}`);
    }
  }
  await waitTicks(2);
  await refreshPositions();
  for (const key of ALL_BOTS) await applyLoadout(key);
  await waitTicks(2);
  const healths = resolveHealths(options);
  for (const key of ALL_BOTS) {
    const missing = 20 - healths[key];
    if (missing > 0) await rcon(`damage ${NAME[key]} ${missing} minecraft:generic`);
  }
  await waitTicks(2);
  await refreshPositions();
  for (const key of ALL_BOTS) {
    lastHealth[key] = healthOf(key);
    deathsAtReset[key] = deaths[key];
    lastAttackTick[key] = -Infinity;
    lastAttackAt[key] = -1e9;
    lastSwingAt[key] = -1e9;
    attackIssued[key] = false;
    recentDamage[key] = 0;
  }
  await refreshPositions();
  selectedTargetName = nearestEnemyName('A1');
  const alive = aliveMap();
  return {
    obs: obsFor('A1', selectedTargetName),
    entities: entitiesFor('A1'),
    targetMask: targetMaskFor('A1', alive),
    selfYaw: bots.A1?.entity?.yaw ?? 0,
    selfPitch: bots.A1?.entity?.pitch ?? 0,
    info: {
      step: 0,
      maxSteps,
      selfHealth: healthOf('A1'),
      teamHP: Object.fromEntries(ALL_BOTS.map((key) => [key, healthOf(key)])),
      teamHPTotal: { A: TEAM_A.reduce((sum, key) => sum + healthOf(key), 0), B: TEAM_B.reduce((sum, key) => sum + healthOf(key), 0) },
      selectedTarget: selectedTargetName ? NAME[selectedTargetName] : null,
      targetMask: targetMaskFor('A1', alive),
      teacherAction: scriptedTeacherAction('A1'),
    },
  };
}

async function applyAction(key, action, targetName) {
  const bot = bots[key];
  if (!bot?.entity || isDead(key)) return;
  const [forward = 0, strafe = 0, yawHead = 3, pitchHead = 1, attack = 0, shield = 0, jump = 0, sprint = 0, use = 0] = action;
  let yaw = bot.entity.yaw + yawDeltaRad(yawHead);
  let pitch = bot.entity.pitch + pitchDeltaRad(pitchHead);
  pitch = clamp(pitch, -Math.PI / 2, Math.PI / 2);
  try { await bot.look(yaw, pitch, true); } catch {}
  const targetPos = targetName ? (posCache.get(targetName)?.pos ?? bots[targetName]?.entity?.position ?? null) : null;
  const targetEntity = targetName ? findEntity(bot, targetName) : null;
  if (targetPos) {
    const aim = makeVec(targetPos, Math.min(0.55 * (targetEntity?.height ?? 1.8), 1.8));
    if (aim) { try { await bot.lookAt(aim, true); } catch {} }
  }
  bot.setControlState('forward', forward === 1);
  bot.setControlState('back', forward === 2);
  bot.setControlState('left', strafe === 1);
  bot.setControlState('right', strafe === 2);
  bot.setControlState('jump', jump === 1);
  bot.setControlState('sprint', sprint === 1);
  if (shield === 1) { try { await bot.activateItem(true); } catch {} }
  else { try { bot.deactivateItem(); } catch {} }
  if (use === 1) { try { await bot.activateItem(); } catch {} }
  else if (use === 2) { try { bot.deactivateItem(); } catch {} }
  if (attack === 1 && targetPos && targetEntity) {
    const tick = stepCount * ACTION_TICKS;
    const attackPos = makeVec(targetPos, 0) ?? targetPos;
    const legality = checkAttack({
      selfPos: bot.entity.position,
      targetPos: attackPos,
      yaw: bot.entity.yaw,
      pitch: bot.entity.pitch,
      targetHeight: targetEntity.height ?? 1.8,
      tick,
      lastAttackTick: lastAttackTick[key],
      weaponName: bot.heldItem?.name ?? null,
      visible: hasLineOfSight(bot, { position: attackPos, height: targetEntity.height ?? 1.8 }),
      shielding: shield === 1,
      assist: false,
    });
    if (legality.ok) {
      lastAttackTick[key] = tick;
      lastAttackAt[key] = Date.now();
      lastSwingAt[key] = Date.now();
      attackIssued[key] = true;
      try { bot.attack(targetEntity); } catch {}
    }
  }
}

/** Simple scripted policy: chase nearest living enemy, aim, attack in range. */
async function scriptedAct(key) {
  const bot = bots[key];
  if (!bot?.entity || isDead(key)) return;
  bot.setControlState('forward', false);
  bot.setControlState('back', false);
  bot.setControlState('left', false);
  bot.setControlState('right', false);
  bot.setControlState('jump', false);
  bot.setControlState('sprint', false);
  const selfPos = posCache.get(key)?.pos ?? bot.entity.position;
  let best = null;
  let bestDistance = Infinity;
  for (const enemy of enemiesOf(key)) {
    if (isDead(enemy)) continue;
    const pos = posCache.get(enemy)?.pos ?? bots[enemy]?.entity?.position ?? null;
    if (!pos) continue;
    const distance = Math.hypot(pos.x - selfPos.x, pos.z - selfPos.z);
    if (distance < bestDistance) { best = enemy; bestDistance = distance; }
  }
  if (!best) return;
  const targetPos = posCache.get(best)?.pos ?? bots[best]?.entity?.position ?? null;
  const targetEntity = findEntity(bot, best);
  if (!targetPos || !targetEntity) return;
  const aim = makeVec(targetPos, Math.min(0.55 * (targetEntity.height ?? 1.8), 1.8));
  if (aim) { try { await bot.lookAt(aim, true); } catch {} }
  bot.setControlState('forward', bestDistance > 2.4);
  bot.setControlState('sprint', SCRIPT_SPRINT && bestDistance > 3.2);
  const now = Date.now();
  if (bestDistance > SCRIPT_ATTACK_RANGE || now - lastAttackAt[key] < SCRIPT_ATTACK_COOLDOWN_MS) return;
  const tick = stepCount * ACTION_TICKS;
  const attackPos = makeVec(targetPos, 0) ?? targetPos;
  const legality = checkAttack({
    selfPos: { x: selfPos.x, y: selfPos.y, z: selfPos.z },
    targetPos: attackPos,
    yaw: bot.entity.yaw,
    pitch: bot.entity.pitch,
    targetHeight: targetEntity.height ?? 1.8,
    tick,
    lastAttackTick: lastAttackTick[key],
    weaponName: bot.heldItem?.name ?? null,
    visible: hasLineOfSight(bot, { position: attackPos, height: targetEntity.height ?? 1.8 }),
    shielding: false,
    assist: false,
  });
  if (!legality.ok) return;
  lastAttackTick[key] = tick;
  lastAttackAt[key] = now;
  lastSwingAt[key] = now;
  attackIssued[key] = true;
  try { bot.attack(targetEntity); } catch {}
}

function snapshotHealth() {
  const out = {};
  for (const key of ALL_BOTS) out[key] = isDead(key) ? 0 : healthOf(key);
  return out;
}

async function step(action) {
  stepCount += 1;
  recentDealt = 0;
  for (const key of ALL_BOTS) {
    attackIssued[key] = false;
    recentDamage[key] = 0;
  }
  await refreshPositions();
  const before = snapshotHealth();
  if (A1_SCRIPTED) {
    selectedTargetName = nearestEnemyName('A1');
    await scriptedAct('A1');
  } else {
    const { action: nine, target } = targetHeadToNine('A1', action);
    selectedTargetName = target ?? nearestEnemyName('A1');
    await applyAction('A1', nine, target);
  }
  for (const key of ['A2', 'B1', 'B2']) await scriptedAct(key);
  await waitTicks(2);
  await refreshPositions();
  const after = snapshotHealth();
  const died = Object.fromEntries(ALL_BOTS.map((key) => [key, isDead(key) || after[key] <= 0]));
  const damageEnemies = TEAM_B.reduce((sum, key) => sum + Math.max(0, before[key] - after[key]), 0);
  const damageSelf = Math.max(0, before.A1 - after.A1);
  const damageAlly = Math.max(0, before.A2 - after.A2);
  recentDealt = damageEnemies;
  recentDamage.A1 = damageSelf;
  recentDamage.A2 = damageAlly;
  const alive = aliveMap();
  const aTeamWiped = teamWiped(alive, 'A');
  const bTeamWiped = teamWiped(alive, 'B');
  const won = bTeamWiped;
  const lost = aTeamWiped || (died.A1 && !bTeamWiped);
  const reward = teamReward({ damageEnemies, damageSelf, damageAlly, won, lost });
  const timeout = stepCount >= maxSteps;
  const done = won || lost || timeout;
  const teamHP = Object.fromEntries(ALL_BOTS.map((key) => [key, after[key]]));
  return {
    obs: obsFor('A1', selectedTargetName),
    entities: entitiesFor('A1'),
    targetMask: targetMaskFor('A1', alive),
    selfYaw: bots.A1?.entity?.yaw ?? 0,
    selfPitch: bots.A1?.entity?.pitch ?? 0,
    reward,
    done,
    teacherAction: scriptedTeacherAction('A1'),
    info: {
      step: stepCount,
      maxSteps,
      selfHealth: after.A1,
      teamHP,
      teamHPTotal: { A: after.A1 + after.A2, B: after.B1 + after.B2 },
      damageEnemies,
      damageSelf,
      damageAlly,
      a1Died: Boolean(died.A1),
      a2Died: Boolean(died.A2),
      b1Died: Boolean(died.B1),
      b2Died: Boolean(died.B2),
      aTeamWiped,
      bTeamWiped,
      won: Boolean(won),
      lost: Boolean(lost),
      timeout,
      selectedTarget: selectedTargetName ? NAME[selectedTargetName] : null,
      targetMask: targetMaskFor('A1', alive),
      teacherAction: scriptedTeacherAction('A1'),
      attackIssued: Boolean(attackIssued.A1),
      scriptedAttacks: { A2: Boolean(attackIssued.A2), B1: Boolean(attackIssued.B1), B2: Boolean(attackIssued.B2) },
      positions: Object.fromEntries(ALL_BOTS.map((key) => {
        const pos = posCache.get(key)?.pos ?? null;
        return [key, pos ? [pos.x, pos.y, pos.z] : null];
      })),
    },
  };
}

const server = net.createServer((socket) => {
  let buffer = '';
  socket.on('data', async (chunk) => {
    buffer += chunk.toString();
    let index;
    while ((index = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, index);
      buffer = buffer.slice(index + 1);
      if (!line.trim()) continue;
      let request;
      try { request = JSON.parse(line); } catch { socket.write(`${JSON.stringify({ error: 'bad json' })}\n`); continue; }
      try {
        if (request.cmd === 'reset') {
          const response = await reset(request.options ?? {});
          socket.write(`${JSON.stringify(response)}\n`);
        } else if (request.cmd === 'step') {
          const response = await step(request.action ?? []);
          socket.write(`${JSON.stringify(response)}\n`);
        } else if (request.cmd === 'close') {
          socket.end();
        } else {
          socket.write(`${JSON.stringify({ error: 'unknown cmd' })}\n`);
        }
      } catch (error) {
        socket.write(`${JSON.stringify({ error: String(error?.message ?? error) })}\n`);
      }
    }
  });
});
server.listen(TCP_PORT, '127.0.0.1', () => console.log(`nbot bridge listening ${TCP_PORT}`));
process.on('SIGINT', () => process.exit(0));
process.on('SIGTERM', () => process.exit(0));
