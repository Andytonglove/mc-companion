#!/usr/bin/env node
// Dynamic-roster NvN bridge: 1v1 .. 4v4 on one arena, 2-tick steps.
//
// Team A's first bot (A1) is the learner; every other bot runs the scripted
// chase/aim/attack policy.  `frozen` controllers are accepted in the roster
// config but run the scripted policy for now (checkpoint controllers land
// separately).  The roster/size comes from reset options:
//
//   { cmd: 'reset', options: { sizes: { A: 2, B: 3 }, distance: 3.5,
//                              healths: { A1: 20, B1: 12 }, maxSteps: 240 } }
//   { cmd: 'reset', options: { teams: { A: ['A1', 'A2'],
//                                       B: ['B1', { id: 'B2', controller: 'scripted' }] } } }
//   { cmd: 'step', action: [target, forward, strafe, attack, shield, jump, sprint, use] }
//   { cmd: 'step', action: { A1: [...] } }   // also accepted
//
// Response (same for reset and step):
//   40-d A1 combat obs, seven fixed entity slots for A1 (enemies first, then
//   allies, then padding), the 8-wide target mask, per-bot team HP and the
//   dense team reward.  A dead roster bot keeps its slot as present:false and
//   is masked; allies are present but target-masked.
//
// Scripted bots use RCON actual server positions for movement/aim/attack, so a
// reset teleport cannot leave them chasing a stale client-side position (the
// bug fixed for the two-bot bridge in docs/archive/selfplay-two-bot/SELFPLAY_RCON_2026-11-11.md).
//
// Bots auto-respawn (mineflayer respawn:true) at the spawnpoint configured by
// reset; reset also retries ensureAlive.  An episode is a deathmatch: once a
// bot dies it stays dead for the rest of the episode (deaths counter) even if
// its body auto-respawned, so target masks and team wipe are stable.
import net from 'node:net';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { RconClient, readRconPasswordFromProperties } from './rcon.mjs';
import { pitchDeltaRad, yawDeltaRad } from './action-bins.mjs';
import { ACTION_TICKS, checkAttack, wrapPi } from './combat-rules.mjs';
import {
  MAX_ENTITIES,
  TARGET_NVEC,
  attributeDamage,
  enemiesOf,
  entityFocusStats,
  isMobId,
  mobAggroOnViewer,
  mobIdsOf,
  normalizeRoster,
  playerIdsOf,
  resolveGear,
  rosterBots,
  scriptedCooldownTicks,
  slotForName,
  slotsFor,
  spawnSpots,
  targetMaskFor,
  targetNameForSlot,
  teamOf,
  teamReward,
  cooperationReward,
  teamWiped,
} from './nvn-rules.mjs';

const PORT = Number(process.env.NVN_SERVER_PORT ?? 25568);
const RCON = {
  host: '127.0.0.1',
  port: Number(process.env.NVN_RCON_PORT ?? 25577),
  password: readRconPasswordFromProperties(process.env.NVN_RCON_PASSWORD_PATH ?? '.server-rl2/server.properties'),
};
const TCP_PORT = Number(process.env.NVN_TCP_PORT ?? 8930);
const ARENA_ID = Number(process.env.NVN_ARENA_ID ?? 0);
const ARENA_X = Number(process.env.NVN_ARENA_X ?? ARENA_ID * 1000);
const BASE_MAX_STEPS = Number(process.env.NVN_MAX_STEPS ?? 240);
const START_DISTANCE = Number(process.env.NVN_DISTANCE ?? 3.5);
const SPAWN_Y = Number(process.env.NVN_SPAWN_Y ?? 80);
const SPAWN_Z_SPACING = Number(process.env.NVN_SPAWN_Z_SPACING ?? 1.5);
const SCRIPT_ATTACK_RANGE = Number(process.env.NVN_SCRIPT_ATTACK_RANGE ?? 3.0);
const SCRIPT_ATTACK_COOLDOWN_TICKS = Number(process.env.NVN_SCRIPT_ATTACK_COOLDOWN_TICKS ?? 20);
const SCRIPT_SPRINT = process.env.NVN_SCRIPT_SPRINT !== '0' && process.env.NVN_SCRIPT_SPRINT !== 'false';
const POS_TTL_MS = Number(process.env.NVN_POS_TTL_MS ?? 60);
const NAME_PREFIX = String(process.env.NVN_NAME_PREFIX ?? 'Nvn');
const MOB_TAG_PREFIX = `nvn_a${ARENA_ID}`;

// Capacity: 4 bots per team, i.e. at most eight connected clients.  Slots are
// roster-driven, so the bridge always speaks a fixed 7-slot/8-head contract.
const ALL_BOTS = ['A1', 'A2', 'A3', 'A4', 'B1', 'B2', 'B3', 'B4'];
const NAME = Object.fromEntries(ALL_BOTS.map((key) => [key, `${NAME_PREFIX}${key}${ARENA_ID}`]));
const KEY_BY_NAME = Object.fromEntries(ALL_BOTS.map((key) => [NAME[key], key]));
for (const [key, name] of Object.entries(NAME)) {
  if (name.length > 16) throw new Error(`bot name too long (${name.length} > 16): ${name} for ${key}`);
}

const rconClient = new RconClient(RCON);
const rcon = (command) => rconClient.send(command);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value));
const HAZARD_BLOCK_SET = new Set([
  'lava', 'flowing_lava', 'fire', 'soul_fire', 'magma_block',
  'cactus', 'sweet_berry_bush', 'water', 'flowing_water', 'campfire', 'soul_campfire',
]);
const WATER_BLOCK_SET = new Set(['water', 'flowing_water']);
const LETHAL_LIQUID_SET = new Set(['lava', 'flowing_lava', 'fire', 'soul_fire', 'magma_block']);

const bots = {};
const disconnectedBots = new Set();
const posCache = new Map(); // bot key -> {pos: {x,y,z}, at}
const deaths = Object.fromEntries(ALL_BOTS.map((key) => [key, 0]));
const deathsAtReset = Object.fromEntries(ALL_BOTS.map((key) => [key, 0]));
const lastHealth = Object.fromEntries(ALL_BOTS.map((key) => [key, 20]));
const lastAttackTick = Object.fromEntries(ALL_BOTS.map((key) => [key, -Infinity]));
const lastAttackAt = Object.fromEntries(ALL_BOTS.map((key) => [key, -1e9]));
const lastSwingAt = Object.fromEntries(ALL_BOTS.map((key) => [key, -1e9]));
const lastTarget = {};
const attackIssued = Object.fromEntries(ALL_BOTS.map((key) => [key, false]));
const attackTarget = Object.fromEntries(ALL_BOTS.map((key) => [key, null]));
const shieldRaised = Object.fromEntries(ALL_BOTS.map((key) => [key, false]));
const eatingFood = Object.fromEntries(ALL_BOTS.map((key) => [key, false]));
const eatingStartStep = Object.fromEntries(ALL_BOTS.map((key) => [key, -1]));
const eatingStartFood = Object.fromEntries(ALL_BOTS.map((key) => [key, 20]));
const recentDamage = Object.fromEntries(ALL_BOTS.map((key) => [key, 0]));
const shieldBlocked = Object.fromEntries(ALL_BOTS.map((key) => [key, false]));
const maxFallY = Object.fromEntries(ALL_BOTS.map((key) => [key, SPAWN_Y]));
const pendingFallHeight = Object.fromEntries(ALL_BOTS.map((key) => [key, 0]));
const pendingFallSteps = Object.fromEntries(ALL_BOTS.map((key) => [key, 0]));
const prevStepY = Object.fromEntries(ALL_BOTS.map((key) => [key, SPAWN_Y]));
const mobState = {};

let roster = normalizeRoster({});
let activeKeys = rosterBots(roster);
let activePlayerKeys = playerIdsOf(roster);
let activeMobKeys = mobIdsOf(roster);
let hadMobsPrev = false;
let hadTerrainPrev = false;
let hadDeepTerrainPrev = false;
let activeTerrainMode = 'flat';
let shieldMode = 'off';
let naturalRegenEnabled = false;
let learner = roster.learner;
let recentDealtByTeam = { A: 0, B: 0 };
let arenaReady = false;
let stepCount = 0;
let maxSteps = BASE_MAX_STEPS;
let selectedTargetName = null;
let bBehavior = 'standard';
let teamTermination = false;
let cooperationRewardEnabled = false;
let includeA2Obs = false;
let lastPhysicsAt = Date.now();

for (const key of ALL_BOTS) {
  const bot = mineflayer.createBot({
    host: '127.0.0.1',
    port: PORT,
    version: process.env.MC_VERSION?.trim() || '1.21.6',
    username: NAME[key],
    auth: 'offline',
    respawn: true,
    checkTimeoutInterval: Number(process.env.NVN_KEEPALIVE_MS ?? 120000),
  });
  bot.on('error', (error) => console.error(NAME[key], error.message));
  bot.on('kicked', (reason) => {
    disconnectedBots.add(key);
    console.error(NAME[key], 'kicked', JSON.stringify(reason));
  });
  bot.on('end', (reason) => {
    disconnectedBots.add(key);
    console.error(NAME[key], 'disconnected', String(reason ?? ''));
  });
  bot.on('spawn', () => { disconnectedBots.delete(key); });
  bot.on('death', () => { deaths[key] += 1; console.error(NAME[key], 'died'); });
  bot.on('physicsTick', () => {
    if (key === 'A1') lastPhysicsAt = Date.now();
    const pos = bot.entity?.position;
    if (!pos) return;
    if (Boolean(bot.entity?.isInWater) || isPosInWaterBlock(bot, pos)) {
      maxFallY[key] = pos.y;
      pendingFallHeight[key] = 0;
      pendingFallSteps[key] = 0;
      return;
    }
    if (!bot.entity?.onGround) {
      if (pos.y > maxFallY[key]) maxFallY[key] = pos.y;
    } else {
      const dropH = maxFallY[key] - pos.y;
      if (dropH >= 3.0) {
        pendingFallHeight[key] = Math.max(pendingFallHeight[key], dropH);
        pendingFallSteps[key] = 3;
      }
      maxFallY[key] = pos.y;
    }
  });
  bots[key] = bot;
}

function assertActiveConnected(keys = activeKeys) {
  const dropped = keys.filter((key) => disconnectedBots.has(key));
  if (dropped.length > 0) {
    throw new Error(`active bot(s) disconnected: ${dropped.map((key) => NAME[key]).join(',')}`);
  }
}
await sleep(4000);

// Wait until every bot is spawned and its health packet arrived.
{
  const startedAt = Date.now();
  const ready = () => ALL_BOTS.every((key) => bots[key]?.entity && typeof bots[key].health === 'number');
  while (!ready() && Date.now() - startedAt < 20000) await sleep(250);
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
  await rcon('gamerule mobGriefing false');
  await rcon('gamerule doMobSpawning false');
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

function displayNameFor(key) {
  if (!key) return null;
  if (isMobId(roster, key)) return `${roster.kinds[key]}_${key}`;
  return NAME[key];
}

function healthOf(key) {
  if (isMobId(roster, key)) return mobState[key]?.health ?? 0;
  const health = bots[key]?.health;
  return typeof health === 'number' ? health : (lastHealth[key] ?? 20);
}

function isDead(key) {
  if (isMobId(roster, key)) return !mobState[key] || !mobState[key].alive || mobState[key].health <= 0;
  return deaths[key] > deathsAtReset[key] || healthOf(key) <= 0;
}

function aliveMap() {
  return Object.fromEntries(rosterBots(roster).map((key) => [key, !isDead(key)]));
}

function isBotAlive(key) {
  const bot = bots[key];
  return Boolean(bot?.entity) && bot?.health > 0 && bot?.isAlive !== false;
}

/** Respawn a dead bot; auto-respawn can be delayed under server load. */
async function ensureAlive(key) {
  const bot = bots[key];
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

/**
 * Refresh bot positions with ONE RCON round-trip.
 *
 * Concurrent ``data get entity @e[...]`` RCON connections are unreliable on
 * this server (two simultaneous selector queries can both answer with the
 * first player's position), so eight parallel per-bot queries poison the
 * scripted bots' targets.  ``execute as @a run data get entity @s Pos`` returns
 * one named line per online player in a single response; per-bot queries are
 * only a serial fallback for players missing from that response.
 */
function parseRconFloat(text) {
  const match = String(text ?? '').match(/has the following entity data: (-?[\d.]+)/);
  return match ? Number(match[1]) : null;
}

async function mobEntityExists(tag) {
  try {
    const response = String(await rcon(`execute if entity @e[tag=${tag},limit=1]`) ?? '');
    if (/test passed/i.test(response)) return true;
    if (/no entity|test failed|unknown|error/i.test(response)) return false;
    return response.trim() === '';
  } catch {
    return false;
  }
}

async function clearMobs() {
  for (const key of Object.keys(mobState)) delete mobState[key];
  try {
    await rcon(`kill @e[tag=${MOB_TAG_PREFIX}_mob]`);
    await rcon(`execute positioned ${ARENA_X} ${SPAWN_Y} 0 run kill @e[type=!player,distance=..28]`);
  } catch {}
}

async function spawnMobs(spots, healths, options = {}) {
  if (activeMobKeys.length === 0) return;
  const mobStatic = Boolean(options.mobStatic ?? false);
  const stashBaseY = SPAWN_Y + 15;
  const stashes = {};
  for (let idx = 0; idx < activeMobKeys.length; idx += 1) {
    const key = activeMobKeys[idx];
    const kind = roster.kinds[key];
    const tag = `${MOB_TAG_PREFIX}_${key}`;
    const sx = ARENA_X + idx * 3;
    const sy = stashBaseY;
    const sz = 0;
    stashes[key] = { x: sx, y: sy, z: sz, tag, kind };
    const hasExplicitHp = options.healths && options.healths[key] != null;
    const hpTag = hasExplicitHp ? `,Health:${healths[key]}f` : '';
    const extraNbt = (kind === 'piglin_brute' || kind === 'hoglin') ? ',IsImmuneToZombification:1b' : '';
    await rcon(
      `summon minecraft:${kind} ${sx} ${sy} ${sz} `
      + `{Tags:["${MOB_TAG_PREFIX}_mob","${tag}"],PersistenceRequired:1b,Silent:1b,NoAI:1b,NoGravity:1b${hpTag}${extraNbt},DeathLootTable:"minecraft:empty"}`,
    );
    if (kind === 'skeleton' || kind === 'stray') {
      await rcon(`item replace entity @e[tag=${tag},limit=1] weapon.mainhand with minecraft:bow 1`);
    } else if (kind === 'pillager') {
      await rcon(`item replace entity @e[tag=${tag},limit=1] weapon.mainhand with minecraft:crossbow 1`);
    } else if (kind === 'vindicator') {
      await rcon(`item replace entity @e[tag=${tag},limit=1] weapon.mainhand with minecraft:iron_axe 1`);
    } else if (kind === 'piglin_brute') {
      await rcon(`item replace entity @e[tag=${tag},limit=1] weapon.mainhand with minecraft:golden_axe 1`);
    }
  }
  await waitTicks(6);
  const usedIds = new Set();
  for (const key of activeMobKeys) {
    const { x: sx, y: sy, z: sz, tag, kind } = stashes[key];
    let ent = null;
    for (let attempt = 0; attempt < 20 && !ent; attempt += 1) {
      const candidates = Object.values(bots.A1?.entities ?? {})
        .filter((e) => e?.position && !usedIds.has(e.id) && e.position.y > SPAWN_Y + 8 && e.type !== 'player')
        .map((e) => ({ e, d: Math.hypot(e.position.x - sx, e.position.y - sy, e.position.z - sz) }))
        .filter(({ d }) => d < 3.5)
        .sort((a, b) => a.d - b.d);
      ent = candidates[0]?.e ?? null;
      if (!ent) await waitTicks(2);
    }
    if (!ent) {
      throw new Error(`mob ${key} (${kind}) entity id missing after summon`);
    }
    usedIds.add(ent.id);
    const spot = spots[key];
    const spotY = Number.isFinite(Number(spot.y)) ? Number(spot.y) : SPAWN_Y;
    await rcon(`tp @e[tag=${tag},limit=1] ${spot.x} ${spotY} ${spot.z}`);
    await rcon(`data merge entity @e[tag=${tag},limit=1] {NoGravity:0b,NoAI:${mobStatic ? '1b' : '0b'}}`);
    const actualHp = parseRconFloat(await rcon(`data get entity @e[tag=${tag},limit=1] Health`)) ?? (healths[key] ?? 20);
    mobState[key] = {
      key, tag, kind, entityId: ent.id,
      health: actualHp, maxHealth: actualHp, alive: actualHp > 0,
    };
    posCache.set(key, { pos: { x: spot.x, y: spotY, z: spot.z }, at: Date.now() });
  }
  await waitTicks(2);
}

async function refreshMobs() {
  if (activeMobKeys.length === 0) return;
  for (const key of activeMobKeys) {
    const state = mobState[key];
    if (!state || !state.alive) continue;
    let h = parseRconFloat(await rcon(`data get entity @e[tag=${state.tag},limit=1] Health`));
    if (h == null) {
      if (await mobEntityExists(state.tag)) continue;
      h = 0;
    }
    state.health = Math.max(0, h);
    state.alive = state.health > 0;
  }
}

async function refreshPositions(keys = activeKeys) {
  const playerKeys = keys.filter((key) => !isMobId(roster, key));
  const mobKeys = keys.filter((key) => isMobId(roster, key));
  const wanted = new Set(playerKeys.map((key) => NAME[key]));
  const found = new Set();
  if (playerKeys.length > 0) {
    try {
      const text = String(await rcon('execute as @a run data get entity @s Pos') ?? '');
      const regex = /(\w+) has the following entity data: \[(-?[\d.]+)d, (-?[\d.]+)d, (-?[\d.]+)d\]/g;
      let match;
      while ((match = regex.exec(text)) !== null) {
        const key = KEY_BY_NAME[match[1]];
        if (!key || !wanted.has(match[1])) continue;
        posCache.set(key, {
          pos: { x: Number(match[2]), y: Number(match[3]), z: Number(match[4]) },
          at: Date.now(),
        });
        found.add(key);
      }
    } catch {}
    // Serial fallback: never issue these concurrently (see note above).
    for (const key of playerKeys) {
      if (found.has(key)) continue;
      const cached = posCache.get(key);
      if (cached && Date.now() - cached.at < POS_TTL_MS) continue;
      await serverPos(key);
    }
  }
  for (const key of mobKeys) {
    const state = mobState[key];
    if (!state || !state.alive) continue;
    const ent = findEntity(bots.A1, key);
    if (ent?.position) {
      posCache.set(key, {
        pos: { x: ent.position.x, y: ent.position.y, z: ent.position.z },
        at: Date.now(),
      });
      continue;
    }
    try {
      const text = String(await rcon(`data get entity @e[tag=${state.tag},limit=1] Pos`) ?? '');
      const match = text.match(/\[(-?[\d.]+)d, (-?[\d.]+)d, (-?[\d.]+)d\]/);
      if (match) {
        posCache.set(key, {
          pos: { x: Number(match[1]), y: Number(match[2]), z: Number(match[3]) },
          at: Date.now(),
        });
      }
    } catch {}
  }
}

function findEntity(bot, key) {
  if (!bot) return null;
  if (isMobId(roster, key)) {
    const id = mobState[key]?.entityId;
    if (id == null) return null;
    const mob = bot.entities?.[id];
    return mob?.position ? mob : null;
  }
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
  for (const enemy of enemiesOf(roster, key)) {
    if (isDead(enemy)) continue;
    const pos = posCache.get(enemy)?.pos ?? bots[enemy]?.entity?.position ?? null;
    if (!pos) continue;
    const distance = Math.hypot(pos.x - selfPos.x, pos.z - selfPos.z);
    if (distance < bestDistance) { best = enemy; bestDistance = distance; }
  }
  return best;
}

/** Scripted teacher action for the learner: nearest enemy in its slot list. */
function scriptedTeacherAction(key = learner) {
  const targetName = nearestEnemyName(key);
  const slot = targetName ? slotForName(roster, key, targetName) : 0;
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
  const name = targetNameForSlot(roster, key, slot);
  if (!name) return null;
  if (teamOf(roster, name) === teamOf(roster, key)) return null; // target-masked ally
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


const ITEM_TIERS = [
  ['netherite', 5], ['diamond', 4], ['iron', 3], ['stone', 2], ['golden', 1], ['wooden', 1],
];

function itemTier(name) {
  const n = String(name ?? '').replace('minecraft:', '');
  for (const [needle, tier] of ITEM_TIERS) if (n.includes(needle)) return tier;
  return 0;
}

function equipmentOf(key) {
  if (isMobId(roster, key)) {
    const kind = roster.kinds[key];
    const hasBow = kind === 'skeleton' || kind === 'stray' || kind === 'pillager';
    const heavyBoss = kind === 'piglin_brute' || kind === 'ravager';
    const hasWeapon = kind === 'vindicator' || kind === 'wither_skeleton' || kind === 'zombified_piglin';
    return {
      weaponTier: heavyBoss ? 4 : (hasWeapon ? 3 : 0),
      armorTier: 0,
      shield: 0,
      bow: hasBow ? 1 : 0,
      potion: kind === 'witch' ? 1 : 0,
    };
  }
  const bot = bots[key];
  const slots = bot?.inventory?.slots ?? [];
  const held = bot?.heldItem?.name ?? slots?.[36]?.name ?? '';
  const armorNames = [5, 6, 7, 8].map((index) => slots?.[index]?.name ?? '');
  const armorTier = Math.max(0, ...armorNames.map(itemTier));
  const offhand = slots?.[45]?.name ?? '';
  const inventoryNames = slots.map((slot) => slot?.name ?? '').join(' ');
  return {
    weaponTier: itemTier(held),
    armorTier,
    shield: String(offhand).includes('shield') || String(held).includes('shield') ? 1 : 0,
    bow: /bow|crossbow/.test(held) ? 1 : 0,
    potion: /potion/.test(inventoryNames) ? 1 : 0,
  };
}

const EDIBLE_FOOD_SET = new Set([
  'cooked_beef', 'cooked_porkchop', 'cooked_mutton', 'cooked_chicken',
  'cooked_salmon', 'cooked_cod', 'cooked_rabbit', 'bread', 'baked_potato',
  'golden_apple', 'enchanted_golden_apple', 'golden_carrot', 'apple',
  'carrot', 'melon_slice', 'sweet_berries', 'pumpkin_pie', 'cookie',
  'mushroom_stew', 'rabbit_stew', 'beetroot_soup', 'beef', 'porkchop',
  'mutton', 'chicken', 'rabbit',
]);

function stripNamespace(name) {
  const s = String(name ?? '').trim().toLowerCase();
  return s.startsWith('minecraft:') ? s.slice('minecraft:'.length) : s;
}

function hasEdibleFood(bot) {
  if (!bot) return false;
  const slots = bot.inventory?.slots ?? [];
  for (const item of slots) {
    if (item && EDIBLE_FOOD_SET.has(stripNamespace(item.name))) return true;
  }
  return false;
}

function blockNameAt(bot, x, y, z) {
  try {
    const pos = makeVec({ x: Math.floor(x), y: Math.floor(y), z: Math.floor(z) }, 0);
    if (!pos) return '';
    const b = bot.blockAt(pos);
    return stripNamespace(b?.name ?? '');
  } catch {
    return '';
  }
}

function solidAtXYZ(bot, x, y, z) {
  try {
    const pos = makeVec({ x: Math.floor(x), y: Math.floor(y), z: Math.floor(z) }, 0);
    if (!pos) return false;
    const block = bot.blockAt(pos);
    return Boolean(block && block.name !== 'air' && block.boundingBox === 'block');
  } catch {
    return false;
  }
}

function isPosInWaterBlock(bot, pos) {
  if (!bot || !pos) return false;
  const baseY = Math.floor(pos.y + 0.05);
  const sx = Math.floor(pos.x);
  const sz = Math.floor(pos.z);
  return WATER_BLOCK_SET.has(blockNameAt(bot, sx, baseY, sz))
    || WATER_BLOCK_SET.has(blockNameAt(bot, sx, baseY + 1, sz));
}

function isKeyInWater(key) {
  const bot = bots[key];
  const pos = posCache.get(key)?.pos ?? bot?.entity?.position ?? null;
  if (!bot || !pos) return false;
  return Boolean(bot.entity?.isInWater) || isPosInWaterBlock(bot, pos);
}

/**
 * Deterministic 10Hz Safe Action Shield matching `executor/src/rl/nvnPolicyCombat.ts:probeCombatDirectionHazard`.
 * Probes 0.85..1.55 blocks along the requested horizontal displacement vector and rejects
 * lethal liquids, stepping from dry land into water, or walking off a >= 3-block cliff drop.
 */
function probeCombatDirectionHazard(bot, selfPos, dirX, dirZ, opts) {
  const len = Math.hypot(dirX, dirZ);
  if (len < 1e-4) return 'safe';
  const ux = dirX / len;
  const uz = dirZ / len;
  const baseY = Math.floor(selfPos.y + 0.05);
  for (const dist of [0.85, 1.55]) {
    const tx = Math.floor(selfPos.x + ux * dist);
    const tz = Math.floor(selfPos.z + uz * dist);
    const feet = blockNameAt(bot, tx, baseY, tz);
    const head = blockNameAt(bot, tx, baseY + 1, tz);
    const below1 = blockNameAt(bot, tx, baseY - 1, tz);
    const below2 = blockNameAt(bot, tx, baseY - 2, tz);
    if (LETHAL_LIQUID_SET.has(feet) || LETHAL_LIQUID_SET.has(head) || LETHAL_LIQUID_SET.has(below1)) {
      return 'liquid';
    }
    if (!opts.inWaterSelf) {
      if (
        WATER_BLOCK_SET.has(feet)
        || WATER_BLOCK_SET.has(head)
        || WATER_BLOCK_SET.has(below1)
        || (!solidAtXYZ(bot, tx, baseY - 1, tz) && WATER_BLOCK_SET.has(below2))
      ) {
        return 'liquid';
      }
      if (
        opts.hasFloorUnderSelf
        && !solidAtXYZ(bot, tx, baseY - 1, tz)
        && !solidAtXYZ(bot, tx, baseY - 2, tz)
        && !solidAtXYZ(bot, tx, baseY - 3, tz)
      ) {
        return 'cliff';
      }
    }
  }
  return 'safe';
}

/**
 * 2.5D ego-centric height-slice grid: 5 channels x G x G (default 5 x 11 x 11 = 605).
 * Row 0 = +R ahead, Row G-1 = -R behind; Col 0 = -R left, Col G-1 = +R right.
 * Channels: [floor_solid(y-1), feet_solid(y), head_solid(y+1), ceil_solid(y+2), hazard].
 */
function terrainGridFor(key, gridSize = 11) {
  const g = gridSize;
  const half = Math.floor(g / 2);
  const plane = g * g;
  const out = new Array(5 * plane).fill(0);
  const bot = bots[key];
  const self = bot?.entity;
  if (!bot || !self) {
    out.fill(1, 0, plane);
    return out;
  }
  const cachedSelfPos = posCache.get(key)?.pos ?? null;
  const selfPos = cachedSelfPos ?? self.position;
  const yaw = self.yaw ?? 0;
  const fwdX = -Math.sin(yaw);
  const fwdZ = -Math.cos(yaw);
  const rightX = -fwdZ;
  const rightZ = fwdX;
  const baseY = Math.floor((selfPos.y ?? SPAWN_Y) + 0.05);

  for (let r = 0; r < g; r += 1) {
    const df = half - r;
    for (let c = 0; c < g; c += 1) {
      const dr = c - half;
      const wx = selfPos.x + df * fwdX + dr * rightX;
      const wz = selfPos.z + df * fwdZ + dr * rightZ;
      const idx = r * g + c;
      const floorSolid = solidAtXYZ(bot, wx, baseY - 1, wz) ? 1 : 0;
      const feetSolid = solidAtXYZ(bot, wx, baseY, wz) ? 1 : 0;
      const headSolid = solidAtXYZ(bot, wx, baseY + 1, wz) ? 1 : 0;
      const ceilSolid = solidAtXYZ(bot, wx, baseY + 2, wz) ? 1 : 0;
      const feetName = blockNameAt(bot, wx, baseY, wz);
      const floorName = blockNameAt(bot, wx, baseY - 1, wz);
      const deepDrop = !floorSolid && !solidAtXYZ(bot, wx, baseY - 2, wz) && !solidAtXYZ(bot, wx, baseY - 3, wz);
      const hazard = (HAZARD_BLOCK_SET.has(feetName) || HAZARD_BLOCK_SET.has(floorName) || deepDrop) ? 1 : 0;
      out[idx] = floorSolid;
      out[plane + idx] = feetSolid;
      out[2 * plane + idx] = headSolid;
      out[3 * plane + idx] = ceilSolid;
      out[4 * plane + idx] = hazard;
    }
  }
  return out;
}

function obstacleProbesFor(bot, selfPos, yaw) {
  if (!bot || !selfPos || typeof selfPos.offset !== 'function') return [0, 0, 0, 0];
  const forward = { x: -Math.sin(yaw), z: -Math.cos(yaw) };
  const right = { x: -forward.z, z: forward.x };
  return [
    solidAt(bot, selfPos.offset(forward.x * 0.8, 0, forward.z * 0.8)) ? 1 : 0,
    solidAt(bot, selfPos.offset(-right.x * 0.8, 0, -right.z * 0.8)) ? 1 : 0,
    solidAt(bot, selfPos.offset(right.x * 0.8, 0, right.z * 0.8)) ? 1 : 0,
    solidAt(bot, selfPos.offset(-forward.x * 0.8, 0, -forward.z * 0.8)) ? 1 : 0,
  ];
}

function emptyEquipment() {
  return { weaponTier: 0, armorTier: 0, shield: 0, bow: 0, potion: 0 };
}

function hasProjectileNearby(bot, selfPos) {
  if (!bot?.entities || !selfPos) return 0;
  for (const e of Object.values(bot.entities)) {
    if (!e?.position) continue;
    const n = String(e.name ?? e.type ?? '').toLowerCase();
    if (!/arrow|fireball|potion|trident/.test(n)) continue;
    const d = Math.hypot(e.position.x - selfPos.x, e.position.z - selfPos.z);
    if (d <= 6.0) return 1;
  }
  return 0;
}

function entityFocusInfo(viewerKey, slotName) {
  if (!slotName) return { focusGroup: 0, aggroOnLearner: 0, attackCooldown: 1 };
  const base = entityFocusStats({
    roster,
    viewer: viewerKey,
    target: slotName,
    lastTarget,
    activeKeys,
    attackCooldown: cooldownRatio(slotName, stepCount * ACTION_TICKS),
  });
  if (isMobId(roster, slotName)) {
    const mobEnt = findEntity(bots[viewerKey], slotName);
    const mobPos = posCache.get(slotName)?.pos ?? mobEnt?.position ?? null;
    const viewerPos = posCache.get(viewerKey)?.pos ?? bots[viewerKey]?.entity?.position ?? null;
    const myTeam = teamOf(roster, viewerKey);
    const allyPositions = (roster[myTeam] ?? [])
      .filter((k) => k !== viewerKey && !isDead(k))
      .map((k) => posCache.get(k)?.pos ?? bots[k]?.entity?.position ?? null)
      .filter(Boolean);
    base.aggroOnLearner = mobAggroOnViewer({
      mobPos,
      mobYaw: mobEnt?.headYaw ?? mobEnt?.yaw ?? 0,
      mobVel: mobEnt?.velocity ?? null,
      viewerPos,
      allyPositions,
    });
    base.attackCooldown = 1;
  }
  return base;
}

function buildEntitySlot(key, slotName) {
  const self = posCache.get(key)?.pos ?? bots[key]?.entity?.position ?? null;
  const ally = slotName ? teamOf(roster, slotName) === teamOf(roster, key) : false;
  const isMob = slotName ? isMobId(roster, slotName) : false;
  const slotKind = isMob ? roster.kinds[slotName] : 'player';
  if (!slotName || !self) {
    return {
      present: false,
      id: null,
      kind: slotKind,
      name: slotName ? displayNameFor(slotName) : '',
      isPlayer: Boolean(slotName) && !isMob,
      isAlly: ally,
      isTarget: Boolean(slotName) && !ally,
      x: 0, y: 0, z: 0, dx: 0, dy: 0, dz: 0, distance: 16,
      vx: 0, vy: 0, vz: 0, height: 1.8, health: 0, visible: 0, threat: 0,
      ...emptyEquipment(),
      focusGroup: 0, aggroOnLearner: 0,
    };
  }
  const pos = posCache.get(slotName)?.pos ?? (isMob ? findEntity(bots[key], slotName)?.position : bots[slotName]?.entity?.position) ?? null;
  const alive = !isDead(slotName);
  const entity = findEntity(bots[key], slotName);
  if (!pos || !alive) {
    return {
      present: false,
      id: null,
      kind: slotKind,
      name: displayNameFor(slotName),
      isPlayer: !isMob,
      isAlly: ally,
      isTarget: !ally,
      x: 0, y: 0, z: 0, dx: 0, dy: 0, dz: 0, distance: 16,
      vx: 0, vy: 0, vz: 0, height: 1.8, health: 0, visible: 0, threat: 0,
      ...emptyEquipment(),
      focusGroup: 0, aggroOnLearner: 0,
    };
  }
  const dx = pos.x - self.x;
  const dy = pos.y - self.y;
  const dz = pos.z - self.z;
  const distance = Math.hypot(dx, dz);
  const aimPos = makeVec(pos, 0) ?? pos;
  const creeperFuse = isMob && slotKind === 'creeper' && (entity?.metadata?.[16] === 1 || distance < 3.0) ? 1 : 0;
  const bowDrawn = isMob && (slotKind === 'skeleton' || slotKind === 'stray' || slotKind === 'pillager')
    && Boolean((entity?.metadata?.[8] ?? 0) & 0x10) ? 1 : 0;
  return {
    present: true,
    id: entity?.id ?? (isMob ? mobState[slotName]?.entityId ?? null : null),
    kind: isMob ? slotKind : (entity?.type ?? 'player'),
    name: displayNameFor(slotName),
    isPlayer: !isMob,
    isAlly: ally,
    isTarget: !ally,
    x: pos.x, y: pos.y, z: pos.z,
    dx, dy, dz, distance,
    vx: entity?.velocity?.x ?? 0,
    vy: entity?.velocity?.y ?? 0,
    vz: entity?.velocity?.z ?? 0,
    height: entity?.height ?? (slotKind === 'spider' ? 0.9 : 1.8),
    health: healthOf(slotName),
    visible: hasLineOfSight(bots[key], { position: aimPos, height: entity?.height ?? 1.8 }) ? 1 : 0,
    threat: !ally && distance < 4 ? 1 : 0,
    creeperFuse,
    bowDrawn,
    projectileNearby: isMob ? hasProjectileNearby(bots[key], self) : 0,
    ...equipmentOf(slotName),
    ...entityFocusInfo(key, slotName),
  };
}

/** Seven fixed slots for `key`: enemies first, then allies, then padding. */
function entitiesFor(key) {
  const slots = slotsFor(roster, key);
  const out = [];
  for (let index = 0; index < MAX_ENTITIES; index += 1) {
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
  const cachedSelfPos = posCache.get(key)?.pos ?? null;
  const selfPos = cachedSelfPos ? (makeVec(cachedSelfPos, 0) ?? self.position) : self.position;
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
  result[25] = clamp((recentDealtByTeam[teamOf(roster, key)] ?? 0) / 20, 0, 1);
  result[26] = attackIssued[key] ? 1 : 0;
  result[27] = Math.min(1, (Date.now() - lastSwingAt[key]) / 1000);
  result[33] = self.onGround ? 1 : 0;
  result[34] = bot.controlState?.sprint ? 1 : 0;
  const heldBare = stripNamespace(bot.heldItem?.name ?? '');
  result[35] = (heldBare.includes('sword') || heldBare.endsWith('_axe')) ? 1 : 0;
  result[36] = (bot.usingHeldItem && String(bot.inventory?.slots?.[45]?.name ?? '').includes('shield')) ? 1 : 0;
  result[37] = clamp((equipmentOf(key).armorTier ?? 0) / 5, 0, 1);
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

function seededRng(seed) {
  let a = (Number(seed) >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function clearArenaTerrain(deep = false) {
  const x0 = ARENA_X;
  if (deep) {
    await rcon(`fill ${x0 - 11} 68 -11 ${x0 + 11} 79 11 minecraft:stone`);
    await rcon(`fill ${x0 - 11} 80 -11 ${x0 + 11} 86 11 minecraft:air`);
  } else {
    await rcon(`fill ${x0 - 11} 79 -11 ${x0 + 11} 79 11 minecraft:stone`);
    await rcon(`fill ${x0 - 11} 80 -11 ${x0 + 11} 84 11 minecraft:air`);
  }
}

function isNearAnySpot(wx, wz, spots, minDist = 2.0) {
  for (const spot of Object.values(spots ?? {})) {
    if (!spot) continue;
    if (Math.hypot(wx - spot.x, wz - spot.z) < minDist) return true;
  }
  return false;
}

/**
 * Compute spawn-safe excavation strips along the 4 sides of the [-11, 11] arena
 * so every spawn spot stays >= 2.5 blocks from any cliff or deep-water edge.
 */
function safeHazardStrips(x0, spots) {
  const all = Object.values(spots ?? {}).filter(Boolean);
  const minX = all.length > 0 ? Math.min(...all.map((s) => s.x)) : x0 - 4;
  const maxX = all.length > 0 ? Math.max(...all.map((s) => s.x)) : x0 + 4;
  const minZ = all.length > 0 ? Math.min(...all.map((s) => s.z)) : -1.5;
  const maxZ = all.length > 0 ? Math.max(...all.map((s) => s.z)) : 1.5;

  const westMax = Math.min(x0 - 7, Math.floor(minX - 3.5));
  const eastMin = Math.max(x0 + 7, Math.ceil(maxX + 2.5));
  const northMax = Math.min(-5, Math.floor(minZ - 3.5));
  const southMin = Math.max(5, Math.ceil(maxZ + 2.5));

  const strips = {};
  if (westMax >= x0 - 11) {
    strips.west = { x1: x0 - 11, x2: westMax, z1: -11, z2: 11 };
  }
  if (eastMin <= x0 + 11) {
    strips.east = { x1: eastMin, x2: x0 + 11, z1: -11, z2: 11 };
  }
  if (northMax >= -11) {
    strips.north = { x1: x0 - 11, x2: x0 + 11, z1: -11, z2: northMax };
  }
  if (southMin <= 11) {
    strips.south = { x1: x0 - 11, x2: x0 + 11, z1: southMin, z2: 11 };
  }
  return strips;
}

function pickHazardSides(x0, spots, strips, rand, allowTwo = true) {
  const aSpot = spots?.A1 ?? Object.values(spots ?? {}).find((s) => s?.team === 'A') ?? null;
  const backSide = aSpot && aSpot.x > x0 ? 'east' : 'west';
  const sideOrder = [];
  const flankCandidates = ['north', 'south'].filter((s) => Boolean(strips[s]));
  const chosenFlank = flankCandidates.length > 0
    ? flankCandidates[Math.floor(rand() * flankCandidates.length)]
    : null;

  if (strips[backSide] && rand() < 0.7) {
    sideOrder.push(backSide);
    if (allowTwo && chosenFlank && rand() < 0.65) {
      sideOrder.push(chosenFlank);
    }
  } else if (chosenFlank) {
    sideOrder.push(chosenFlank);
    if (allowTwo && strips[backSide] && rand() < 0.65) {
      sideOrder.push(backSide);
    }
  } else {
    const avail = Object.keys(strips);
    if (avail.length > 0) sideOrder.push(avail[Math.floor(rand() * avail.length)]);
  }
  return sideOrder;
}

function pointInAnyRect(x, z, rects) {
  for (const r of rects) {
    if (x >= r.x1 && x <= r.x2 && z >= r.z1 && z <= r.z2) return true;
  }
  return false;
}

async function applyArenaTerrain(mode, spots, seed) {
  const x0 = ARENA_X;
  const rand = seededRng(seed ?? (Date.now() & 0xffffffff));
  const ri = (lo, hi) => lo + Math.floor(rand() * (hi - lo + 1));

  if (mode === 'micro') {
    // 2-3 two-block cover pillars (cobblestone y=80..81) for skeleton LOS cover & eating behind cover
    const nPillars = ri(2, 3);
    for (let i = 0; i < nPillars; i += 1) {
      for (let tries = 0; tries < 10; tries += 1) {
        const px = x0 + ri(-7, 7);
        const pz = ri(-7, 7);
        if (isNearAnySpot(px + 0.5, pz + 0.5, spots, 2.2)) continue;
        await rcon(`fill ${px} 80 ${pz} ${px} 81 ${pz} minecraft:cobblestone`);
        break;
      }
    }
    // 1-2 one-block jumpable dirt mounds (1x2 or 2x1 at y=80)
    const nMounds = ri(1, 2);
    for (let i = 0; i < nMounds; i += 1) {
      for (let tries = 0; tries < 10; tries += 1) {
        const mx = x0 + ri(-7, 6);
        const mz = ri(-7, 6);
        const horiz = rand() < 0.5;
        const x2 = horiz ? mx + 1 : mx;
        const z2 = horiz ? mz : mz + 1;
        if (isNearAnySpot(mx + 0.5, mz + 0.5, spots, 2.2) || isNearAnySpot(x2 + 0.5, z2 + 0.5, spots, 2.2)) continue;
        await rcon(`fill ${mx} 80 ${mz} ${x2} 80 ${z2} minecraft:dirt`);
        break;
      }
    }
    // 1 shallow 1-block pit (y=79 air over solid y=78 subfloor)
    for (let tries = 0; tries < 10; tries += 1) {
      const px = x0 + ri(-7, 6);
      const pz = ri(-7, 6);
      if (isNearAnySpot(px + 0.5, pz + 0.5, spots, 2.4) || isNearAnySpot(px + 1.5, pz + 0.5, spots, 2.4)) continue;
      await rcon(`fill ${px} 79 ${pz} ${px + 1} 79 ${pz} minecraft:air`);
      break;
    }
    return;
  }

  if (mode === 'cave') {
    // Low 2-block-high cave ceiling (y=82 deepslate) across central band -> activates ceil_solid
    const zBand = ri(3, 5);
    await rcon(`fill ${x0 - 8} 82 ${-zBand} ${x0 + 8} 82 ${zBand} minecraft:deepslate`);
    // 2 short cave corner/corridor walls (length 3, height 2) leaving >= 3-block passable aisles
    for (let w = 0; w < 2; w += 1) {
      for (let tries = 0; tries < 12; tries += 1) {
        const wx = x0 + ri(-6, 5);
        const wz = (w === 0 ? -1 : 1) * ri(2, 5);
        const alongX = rand() < 0.5;
        const x1 = wx;
        const x2 = alongX ? wx + 2 : wx;
        const z1 = wz;
        const z2 = alongX ? wz : wz + 2;
        if (
          isNearAnySpot(x1 + 0.5, z1 + 0.5, spots, 2.3)
          || isNearAnySpot((x1 + x2) / 2 + 0.5, (z1 + z2) / 2 + 0.5, spots, 2.3)
          || isNearAnySpot(x2 + 0.5, z2 + 0.5, spots, 2.3)
        ) continue;
        await rcon(`fill ${x1} 80 ${z1} ${x2} 81 ${z2} minecraft:cobbled_deepslate`);
        break;
      }
    }
    // 1 controlled hazard patch (magma_block or water at y=79) -> activates hazard channel safely
    const hazardBlock = rand() < 0.5 ? 'minecraft:magma_block' : 'minecraft:water';
    for (let tries = 0; tries < 12; tries += 1) {
      const hx = x0 + ri(-6, 5);
      const hz = ri(-6, 5);
      if (isNearAnySpot(hx + 0.5, hz + 0.5, spots, 2.5) || isNearAnySpot(hx + 1.5, hz + 0.5, spots, 2.5)) continue;
      await rcon(`fill ${hx} 79 ${hz} ${hx + 1} 79 ${hz} ${hazardBlock}`);
      break;
    }
    return;
  }

  if (mode === 'cliff') {
    // Open 10-block cliff drop (y=70..79 carved to air over solid y=69 stone floor -> ~7 HP fall damage, no climb back).
    const strips = safeHazardStrips(x0, spots);
    const chosenSides = pickHazardSides(x0, spots, strips, rand, true);
    const carvedRects = [];
    for (const side of chosenSides) {
      const r = strips[side];
      if (!r) continue;
      await rcon(`fill ${r.x1} 70 ${r.z1} ${r.x2} 79 ${r.z2} minecraft:air`);
      carvedRects.push(r);
    }
    // Add 1 narrow cliff promontory / bridge spur (3-4 blocks wide, jutting 2-3 blocks over the first cliff edge)
    if (chosenSides.length > 0 && rand() < 0.75) {
      const primary = chosenSides[0];
      const r = strips[primary];
      const spurW = ri(2, 3);
      if (primary === 'west') {
        const cz = ri(-3, 3);
        const sx1 = Math.max(r.x1, r.x2 - 2);
        await rcon(`fill ${sx1} 79 ${cz - 1} ${r.x2} 79 ${cz + spurW - 1} minecraft:stone`);
      } else if (primary === 'east') {
        const cz = ri(-3, 3);
        const sx2 = Math.min(r.x2, r.x1 + 2);
        await rcon(`fill ${r.x1} 79 ${cz - 1} ${sx2} 79 ${cz + spurW - 1} minecraft:stone`);
      } else if (primary === 'north') {
        const cx = x0 + ri(-3, 3);
        const sz1 = Math.max(r.z1, r.z2 - 2);
        await rcon(`fill ${cx - 1} 79 ${sz1} ${cx + spurW - 1} 79 ${r.z2} minecraft:stone`);
      } else if (primary === 'south') {
        const cx = x0 + ri(-3, 3);
        const sz2 = Math.min(r.z2, r.z1 + 2);
        await rcon(`fill ${cx - 1} 79 ${r.z1} ${cx + spurW - 1} 79 ${sz2} minecraft:stone`);
      }
    }
    // 1-2 small rock boulders on safe plateau for LOS/cover variety
    const nRocks = ri(1, 2);
    for (let i = 0; i < nRocks; i += 1) {
      for (let tries = 0; tries < 12; tries += 1) {
        const px = x0 + ri(-6, 6);
        const pz = ri(-4, 4);
        if (pointInAnyRect(px, pz, carvedRects)) continue;
        if (isNearAnySpot(px + 0.5, pz + 0.5, spots, 2.3)) continue;
        await rcon(`fill ${px} 80 ${pz} ${px} 81 ${pz} minecraft:cobblestone`);
        break;
      }
    }
    return;
  }

  if (mode === 'riverbank') {
    // 3-block deep river channel (y=77..79 minecraft:water over y=76 solid stone) with 2 shallow exit steps.
    const strips = safeHazardStrips(x0, spots);
    const chosenSides = pickHazardSides(x0, spots, strips, rand, true);
    const waterRects = [];
    for (const side of chosenSides) {
      const r = strips[side];
      if (!r) continue;
      await rcon(`fill ${r.x1} 77 ${r.z1} ${r.x2} 79 ${r.z2} minecraft:water`);
      waterRects.push({ side, ...r });
    }
    // Place 2 shallow 1-block-deep exit steps along the primary shoreline (y=77..78 stone, y=79 water)
    if (waterRects.length > 0) {
      const primary = waterRects[0];
      const offsets = [-4, 3];
      for (const off of offsets) {
        if (primary.side === 'west') {
          const z1 = clamp(off, -10, 8);
          await rcon(`fill ${primary.x2} 77 ${z1} ${primary.x2} 78 ${z1 + 2} minecraft:stone`);
        } else if (primary.side === 'east') {
          const z1 = clamp(off, -10, 8);
          await rcon(`fill ${primary.x1} 77 ${z1} ${primary.x1} 78 ${z1 + 2} minecraft:stone`);
        } else if (primary.side === 'north') {
          const x1 = x0 + clamp(off, -9, 7);
          await rcon(`fill ${x1} 77 ${primary.z2} ${x1 + 2} 78 ${primary.z2} minecraft:stone`);
        } else if (primary.side === 'south') {
          const x1 = x0 + clamp(off, -9, 7);
          await rcon(`fill ${x1} 77 ${primary.z1} ${x1 + 2} 78 ${primary.z1} minecraft:stone`);
        }
      }
    }
    // 1-2 riverbank boulders on dry land
    const nRocks = ri(1, 2);
    for (let i = 0; i < nRocks; i += 1) {
      for (let tries = 0; tries < 12; tries += 1) {
        const px = x0 + ri(-6, 6);
        const pz = ri(-4, 4);
        if (pointInAnyRect(px, pz, waterRects)) continue;
        if (isNearAnySpot(px + 0.5, pz + 0.5, spots, 2.3)) continue;
        await rcon(`fill ${px} 80 ${pz} ${px} 81 ${pz} minecraft:cobblestone`);
        break;
      }
    }
    return;
  }

  if (mode === 'outpost_slope') {
    // Stepped 2-3 tier outpost terrace (y=80..82) + 2 two-block cover pillars + 1 open 8-block cliff drop (y=72..79 air over y=71 stone).
    const strips = safeHazardStrips(x0, spots);
    const chosenSides = pickHazardSides(x0, spots, strips, rand, false);
    const cliffSide = chosenSides[0] ?? null;
    const carvedRects = [];
    if (cliffSide && strips[cliffSide]) {
      const r = strips[cliffSide];
      await rcon(`fill ${r.x1} 72 ${r.z1} ${r.x2} 79 ${r.z2} minecraft:air`);
      carvedRects.push(r);
    }

    // Place stepped terrace strictly on dry land opposite the cliff
    let t1;
    if (cliffSide === 'north') {
      t1 = { x1: x0 - 4, x2: x0 + 4, z1: 1, z2: 7 };
    } else if (cliffSide === 'south') {
      t1 = { x1: x0 - 4, x2: x0 + 4, z1: -7, z2: -1 };
    } else if (cliffSide === 'west') {
      t1 = { x1: x0 - 2, x2: x0 + 5, z1: -4, z2: 4 };
    } else if (cliffSide === 'east') {
      t1 = { x1: x0 - 5, x2: x0 + 2, z1: -4, z2: 4 };
    } else {
      t1 = { x1: x0 - 3, x2: x0 + 3, z1: -3, z2: 3 };
    }
    const t2 = { x1: t1.x1 + 1, x2: t1.x2 - 1, z1: t1.z1 + 1, z2: t1.z2 - 1 };
    const hasT3 = rand() < 0.65 && (t2.x2 - t2.x1 >= 2) && (t2.z2 - t2.z1 >= 2);
    const t3 = hasT3 ? { x1: t2.x1 + 1, x2: t2.x2 - 1, z1: t2.z1 + 1, z2: t2.z2 - 1 } : null;

    await rcon(`fill ${t1.x1} 80 ${t1.z1} ${t1.x2} 80 ${t1.z2} minecraft:cobblestone`);
    await rcon(`fill ${t2.x1} 81 ${t2.z1} ${t2.x2} 81 ${t2.z2} minecraft:stone_bricks`);
    if (t3) {
      await rcon(`fill ${t3.x1} 82 ${t3.z1} ${t3.x2} 82 ${t3.z2} minecraft:stone_bricks`);
    }

    const surfaceTopAt = (bx, bz) => {
      if (t3 && bx >= t3.x1 && bx <= t3.x2 && bz >= t3.z1 && bz <= t3.z2) return 82;
      if (bx >= t2.x1 && bx <= t2.x2 && bz >= t2.z1 && bz <= t2.z2) return 81;
      if (bx >= t1.x1 && bx <= t1.x2 && bz >= t1.z1 && bz <= t1.z2) return 80;
      return 79;
    };

    // Elevate any spawn spot that overlaps the terrace so nobody spawns suffocating inside stone
    for (const spot of Object.values(spots ?? {})) {
      if (!spot) continue;
      const topY = surfaceTopAt(Math.floor(spot.x), Math.floor(spot.z));
      spot.y = topY + 1;
    }

    // 2 two-block cover pillars (oak_log) for breaking pillager/skeleton LOS
    for (let i = 0; i < 2; i += 1) {
      for (let tries = 0; tries < 14; tries += 1) {
        const px = x0 + ri(-5, 5);
        const pz = ri(-5, 5);
        if (pointInAnyRect(px, pz, carvedRects)) continue;
        if (isNearAnySpot(px + 0.5, pz + 0.5, spots, 2.3)) continue;
        const baseY = surfaceTopAt(px, pz) + 1;
        await rcon(`fill ${px} ${baseY} ${pz} ${px} ${baseY + 1} ${pz} minecraft:oak_log`);
        break;
      }
    }
  }
}

async function setupArena() {
  const x0 = ARENA_X;
  await rcon(`forceload add ${x0 - 12} -12 ${x0 + 12} 12`);
  await rcon(`fill ${x0 - 12} 66 -12 ${x0 + 12} 66 12 minecraft:bedrock`);
  await rcon(`fill ${x0 - 12} 67 -12 ${x0 + 12} 79 12 minecraft:stone`);
  await rcon(`fill ${x0 - 12} 80 -12 ${x0 + 12} 86 12 minecraft:air`);
  await rcon('time set midnight');
  await rcon('gamerule doDaylightCycle false');
  await rcon('gamerule keepInventory true');
  await rcon('gamerule doImmediateRespawn false');
}

/** Drop any movement keys or held item/shield state left over from the previous episode. */
function clearControls(key) {
  const bot = bots[key];
  shieldRaised[key] = false;
  eatingFood[key] = false;
  shieldBlocked[key] = false;
  if (!bot) return;
  for (const state of ['forward', 'back', 'left', 'right', 'jump', 'sprint', 'sneak']) {
    try { bot.setControlState(state, false); } catch {}
  }
  try { bot.deactivateItem(); } catch {}
}

/** Park an off-roster bot out of sight; spectators cannot be seen or hit. */
async function deactivate(key) {
  clearControls(key);
  await rcon(`gamemode spectator ${NAME[key]}`);
  // Bench inside the arena's loaded chunks (the floor top is y=79); a
  // spectator client still sends gravity, so do not drop it into the void.
  await rcon(`tp ${NAME[key]} ${ARENA_X + 10} ${SPAWN_Y} ${-10}`);
}

async function applyLoadout(key, options = {}) {
  const name = NAME[key];
  const gear = resolveGear(roster, key, options);
  const presets = {
    bare:           { sword: null,              shield: false, armor: null,      healthBoost: 0 },
    none:           { sword: 'wooden_sword',    shield: false, armor: null,      healthBoost: 0 },
    wood_leather:   { sword: 'wooden_sword',    shield: false, armor: 'leather', healthBoost: 0 },
    stone_noshield: { sword: 'stone_sword',     shield: false, armor: null,      healthBoost: 0 },
    stone_food:     { sword: 'stone_sword',     shield: false, armor: null,      healthBoost: 0, food: 'cooked_beef', foodCount: 4 },
    sword_food:     { sword: 'iron_sword',      shield: false, armor: null,      healthBoost: 0, food: 'cooked_beef', foodCount: 4 },
    sword:          { sword: 'iron_sword',      shield: false, armor: null,      healthBoost: 0 },
    iron_noshield:  { sword: 'iron_sword',      shield: false, armor: 'iron',    healthBoost: 0 },
    leather:        { sword: 'stone_sword',     shield: true,  armor: 'leather', healthBoost: 0 },
    default:        { sword: 'iron_sword',      shield: true,  armor: null,      healthBoost: 0 },
    iron:           { sword: 'iron_sword',      shield: true,  armor: 'iron',    healthBoost: 0 },
    diamond:        { sword: 'diamond_sword',   shield: true,  armor: 'diamond', healthBoost: 0 },
    tank:           { sword: null,              shield: true,  armor: 'diamond', healthBoost: 4 },
    glass_dps:      { sword: 'netherite_sword', shield: false, armor: null,      healthBoost: 0 },
  };
  const kit = presets[gear] ?? presets.default;
  await rcon(`gamemode survival ${name}`);
  await rcon(`clear ${name}`);
  if (kit.sword) await rcon(`give ${name} minecraft:${kit.sword} 1`);
  if (kit.shield) {
    await rcon(`item replace entity ${name} weapon.offhand with minecraft:shield 1`);
  } else if (kit.food) {
    // Place food in offhand for unshielded food kits so mainhand weapon never swaps away.
    await rcon(`item replace entity ${name} weapon.offhand with minecraft:${kit.food} ${Number(kit.foodCount ?? 4)}`);
  }
  if (kit.food && kit.shield) {
    await rcon(`give ${name} minecraft:${kit.food} ${Number(kit.foodCount ?? 4)}`);
  }
  if (kit.armor) {
    const piece = { head: 'helmet', chest: 'chestplate', legs: 'leggings', feet: 'boots' };
    for (const [slot, suffix] of Object.entries(piece)) {
      await rcon(`item replace entity ${name} armor.${slot} with minecraft:${kit.armor}_${suffix} 1`);
    }
  }
  await rcon(`effect clear ${name}`);
  if (kit.healthBoost > 0) {
    await rcon(`effect give ${name} minecraft:health_boost 999 ${kit.healthBoost} true`);
  }
  await rcon(`effect give ${name} minecraft:instant_health 1 10 true`);
  if (kit.food) {
    // Enable vanilla naturalRegeneration on food episodes so eating cooked_beef heals real HP,
    // while draining hunger to <= 16 first so passive regen cannot fire before eating.
    if (!naturalRegenEnabled) {
      await rcon('gamerule naturalRegeneration true');
      naturalRegenEnabled = true;
    }
    const bot = bots[key];
    for (let attempt = 0; attempt < 10 && (bot?.food ?? 20) > 16; attempt += 1) {
      await rcon(`effect give ${name} minecraft:hunger 2 255 true`);
      await waitTicks(10);
    }
    await rcon(`effect clear ${name} minecraft:hunger`);
  } else {
    if (naturalRegenEnabled) {
      await rcon('gamerule naturalRegeneration false');
      naturalRegenEnabled = false;
    }
    // Restore food/saturation on non-food episodes so hunger never unexpectedly blocks sprinting.
    await rcon(`effect give ${name} minecraft:saturation 1 5 true`);
  }
}

function resolveHealths(options = {}) {
  const healths = Object.fromEntries(ALL_BOTS.map((key) => [key, 20]));
  const perBot = options.healths ?? {};
  for (const key of ALL_BOTS) {
    if (perBot[key] != null) healths[key] = perBot[key];
  }
  for (const key of ALL_BOTS) healths[key] = clamp(Math.round(Number(healths[key])), 1, 20);
  return healths;
}

async function reset(options = {}) {
  roster = normalizeRoster(options);
  activeKeys = rosterBots(roster);
  activePlayerKeys = playerIdsOf(roster);
  activeMobKeys = mobIdsOf(roster);
  learner = roster.learner;
  assertActiveConnected(activePlayerKeys);
  maxSteps = Number.isFinite(Number(options.maxSteps)) ? Number(options.maxSteps) : BASE_MAX_STEPS;
  bBehavior = String(options.bBehavior ?? 'standard');
  teamTermination = Boolean(options.teamTermination ?? false);
  cooperationRewardEnabled = Boolean(options.cooperationReward ?? false);
  includeA2Obs = Boolean(options.includeA2Obs ?? false);
  shieldMode = String(options.shieldMode ?? 'off').toLowerCase() === 'live' ? 'live' : 'off';
  stepCount = 0;
  recentDealtByTeam = { A: 0, B: 0 };
  selectedTargetName = null;
  if (!arenaReady || options.rebuildArena) {
    await setupArena();
    arenaReady = true;
    hadTerrainPrev = false;
    hadDeepTerrainPrev = false;
  } else if (hadTerrainPrev) {
    await clearArenaTerrain(hadDeepTerrainPrev);
    hadTerrainPrev = false;
    hadDeepTerrainPrev = false;
  }

  // 0. clear mobs from previous episode (or stray mobs whenever mobs are active)
  if (hadMobsPrev || activeMobKeys.length > 0) {
    await clearMobs();
  }
  hadMobsPrev = activeMobKeys.length > 0;

  // 1. park every player bot that is not part of this episode's player roster
  for (const key of ALL_BOTS) {
    if (!activePlayerKeys.includes(key)) await deactivate(key);
  }
  // 2. respawn / revive active player bots, then fail loudly if a body is missing
  for (const key of activePlayerKeys) await ensureAlive(key);
  for (const key of activePlayerKeys) clearControls(key);
  const missing = activePlayerKeys.filter((key) => !isBotAlive(key));
  if (missing.length > 0) {
    throw new Error(`failed to respawn before reset: ${missing.map((key) => NAME[key]).join(',')}`);
  }

  const distance = clamp(Number(options.distance ?? START_DISTANCE), 2.2, 9);
  const swapSides = options.randomSides ? Math.random() < 0.5 : Boolean(options.swapSides);
  const spots = spawnSpots(roster, {
    distance,
    arenaX: ARENA_X,
    zSpacing: SPAWN_Z_SPACING,
    aSign: swapSides ? 1 : -1,
    flankSpawn: Boolean(options.flankSpawn),
  });
  const terrainMode = String(options.terrainMode ?? 'flat').toLowerCase();
  activeTerrainMode = terrainMode;
  const DEEP_TERRAIN_MODES = new Set(['cliff', 'riverbank', 'outpost_slope']);
  if (terrainMode === 'micro' || terrainMode === 'cave' || DEEP_TERRAIN_MODES.has(terrainMode)) {
    await applyArenaTerrain(terrainMode, spots, options.terrainSeed ?? Date.now());
    hadTerrainPrev = true;
    hadDeepTerrainPrev = DEEP_TERRAIN_MODES.has(terrainMode);
    await waitTicks(2);
  }
  for (const key of activePlayerKeys) {
    const spot = spots[key];
    const spotY = Number.isFinite(Number(spot.y)) ? Number(spot.y) : SPAWN_Y;
    await rcon(`spawnpoint ${NAME[key]} ${spot.x} ${spotY} ${spot.z}`);
    // Zero accumulated FallDistance from a mid-fall episode end so `/tp` landing never kills on reset.
    await rcon(`effect give ${NAME[key]} minecraft:slow_falling 2 0 true`);
    await rcon(`effect give ${NAME[key]} minecraft:resistance 2 4 true`);
  }
  for (const key of activePlayerKeys) {
    const spot = spots[key];
    const spotY = Number.isFinite(Number(spot.y)) ? Number(spot.y) : SPAWN_Y;
    await rcon(`tp ${NAME[key]} ${spot.x} ${spotY} ${spot.z}`);
  }
  await waitTicks(3);
  for (const key of activePlayerKeys) await ensureAlive(key);
  await refreshPositions(activePlayerKeys);
  // Chunk load / teleport can miss on a fresh arena; re-issue once and verify.
  for (const key of activePlayerKeys) {
    const spot = spots[key];
    const spotY = Number.isFinite(Number(spot.y)) ? Number(spot.y) : SPAWN_Y;
    const pos = posCache.get(key)?.pos;
    if (!pos || Math.abs(pos.x - spot.x) > 6 || Math.abs(pos.z - spot.z) > 6) {
      await rcon(`tp ${NAME[key]} ${spot.x} ${spotY} ${spot.z}`);
    }
  }
  await waitTicks(2);
  await refreshPositions(activePlayerKeys);
  for (const key of activePlayerKeys) await applyLoadout(key, options);
  await waitTicks(2);
  const healths = resolveHealths(options);
  for (const key of activePlayerKeys) {
    const lacking = 20 - healths[key];
    if (lacking > 0) await rcon(`damage ${NAME[key]} ${lacking} minecraft:generic`);
  }
  if (activeMobKeys.length > 0) {
    await spawnMobs(spots, healths, options);
  }
  await waitTicks(2);
  await refreshPositions(activeKeys);
  await refreshMobs();
  assertActiveConnected(activePlayerKeys);

  for (const key of ALL_BOTS) {
    lastHealth[key] = healthOf(key);
    deathsAtReset[key] = deaths[key];
    lastAttackTick[key] = -Infinity;
    lastAttackAt[key] = -1e9;
    lastSwingAt[key] = -1e9;
    lastTarget[key] = undefined;
    attackIssued[key] = false;
    attackTarget[key] = null;
    recentDamage[key] = 0;
    shieldBlocked[key] = false;
    const curY = posCache.get(key)?.pos?.y ?? bots[key]?.entity?.position?.y ?? SPAWN_Y;
    maxFallY[key] = curY;
    prevStepY[key] = curY;
    pendingFallHeight[key] = 0;
    pendingFallSteps[key] = 0;
  }
  const deadAfterHeal = activePlayerKeys.filter((key) => healthOf(key) <= 0);
  if (deadAfterHeal.length > 0) {
    throw new Error(`bot health <= 0 after reset settle: ${deadAfterHeal.map((key) => NAME[key]).join(',')}`);
  }
  selectedTargetName = nearestEnemyName(learner);
  const alive = aliveMap();
  const teamHP = Object.fromEntries(activeKeys.map((key) => [key, healthOf(key)]));
  const mask = targetMaskFor(roster, learner, alive);
  const inWaterByBot = Object.fromEntries(activePlayerKeys.map((key) => [key, isKeyInWater(key)]));
  const selfYByBot = Object.fromEntries(activePlayerKeys.map((key) => [
    key,
    Number(posCache.get(key)?.pos?.y ?? bots[key]?.entity?.position?.y ?? SPAWN_Y),
  ]));
  const fallDamageByBot = Object.fromEntries(activePlayerKeys.map((key) => [key, 0]));
  const shieldBlockedByBot = Object.fromEntries(activePlayerKeys.map((key) => [key, false]));
  return {
    obs: obsFor(learner, selectedTargetName),
    entities: entitiesFor(learner),
    targetMask: mask,
    selfYaw: bots[learner]?.entity?.yaw ?? 0,
    selfPitch: bots[learner]?.entity?.pitch ?? 0,
    selfEquip: selfEquipFor(learner),
    terrainGrid: terrainGridFor(learner),
    ...dualEntityObs(),
    info: {
      step: 0,
      maxSteps,
      sizes: roster.sizes,
      roster: {
        A: [...roster.A], B: [...roster.B], learner: roster.learner,
        controllers: { ...roster.controllers }, kinds: { ...roster.kinds },
      },
      slotOrder: slotsFor(roster, learner).map((key) => displayNameFor(key)),
      teamHP,
      teamHPTotal: teamTotal(teamHP),
      selfHealth: healthOf(learner),
      selectedTarget: displayNameFor(selectedTargetName),
      targetMask: mask,
      teacherAction: scriptedTeacherAction(learner),
      teacherActionA2: teacherActionA2(),
      alive,
      terrainMode: activeTerrainMode,
      shieldMode,
      inWater: Boolean(inWaterByBot[learner]),
      fallDamage: 0,
      shieldBlocked: false,
      selfY: selfYByBot[learner] ?? SPAWN_Y,
      inWaterByBot,
      fallDamageByBot,
      shieldBlockedByBot,
      selfYByBot,
    },
  };
}

function teamTotal(teamHP) {
  const total = { A: 0, B: 0 };
  for (const [key, hp] of Object.entries(teamHP)) total[teamOf(roster, key)] += Number(hp) || 0;
  return total;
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
  // Preserve shield across consecutive steps without re-sending activateItem,
  // which would reset Minecraft's 5-tick shield-raise windup delay every step.
  const hasOffhandShield = Boolean(equipmentOf(key).shield);
  const effectiveShield = shield === 1 && hasOffhandShield;
  if (effectiveShield) {
    if (eatingFood[key]) {
      try { bot.deactivateItem(); } catch {}
      eatingFood[key] = false;
    }
    if (!shieldRaised[key]) {
      try { await bot.activateItem(true); } catch {}
      shieldRaised[key] = true;
    }
  } else if (shieldRaised[key]) {
    try { bot.deactivateItem(); } catch {}
    shieldRaised[key] = false;
  }
  const offhandName = stripNamespace(bot.inventory?.slots?.[45]?.name ?? '');
  const curFood = Number(bot.food ?? 20);
  const canEatOffhand = !effectiveShield && EDIBLE_FOOD_SET.has(offhandName) && curFood < 20;
  const targetHorizDist = targetPos ? Math.hypot(targetPos.x - bot.entity.position.x, targetPos.z - bot.entity.position.z) : Infinity;
  const meleeAttackInterrupt = attack === 1 && targetHorizDist <= 3.4;

  // Toggle semantics for 8th head `use`: 0 = keep current eating state until steak finishes
  // (32 ticks = 16 steps in vanilla MC), 1 = start eating, 2 = explicitly cancel eating.
  if (eatingFood[key]) {
    const finishedEating = curFood > eatingStartFood[key] || !canEatOffhand || (stepCount - eatingStartStep[key] >= 20);
    if (finishedEating || use === 2 || meleeAttackInterrupt || effectiveShield) {
      try { bot.deactivateItem(); } catch {}
      eatingFood[key] = false;
      eatingStartStep[key] = -1;
    }
  }
  if (!eatingFood[key] && use === 1 && canEatOffhand && !meleeAttackInterrupt) {
    try { await bot.activateItem(true); } catch {}
    eatingFood[key] = true;
    eatingStartStep[key] = stepCount;
    eatingStartFood[key] = curFood;
  } else if (!eatingFood[key] && use === 2 && !effectiveShield) {
    try { bot.deactivateItem(); } catch {}
  }

  let safeFwd = forward;
  let safeStrafe = strafe;
  let blockedByCliff = false;
  let wantJump = jump === 1;
  let wantSprint = sprint === 1 && !eatingFood[key];
  shieldBlocked[key] = false;

  if (shieldMode === 'live') {
    const selfPos = bot.entity.position ?? posCache.get(key)?.pos;
    let inWaterSelf = Boolean(bot.entity?.isInWater);
    if (selfPos && typeof bot.blockAt === 'function') {
      const baseY = Math.floor(selfPos.y + 0.05);
      const sx = Math.floor(selfPos.x);
      const sz = Math.floor(selfPos.z);
      if (!inWaterSelf) {
        inWaterSelf = WATER_BLOCK_SET.has(blockNameAt(bot, sx, baseY, sz))
          || WATER_BLOCK_SET.has(blockNameAt(bot, sx, baseY + 1, sz));
      }
      const hasFloorUnderSelf = solidAtXYZ(bot, sx, baseY - 1, sz) || solidAtXYZ(bot, sx, baseY - 2, sz);
      const effYaw = Number(bot.entity.yaw ?? 0);
      const fwdX = -Math.sin(effYaw);
      const fwdZ = -Math.cos(effYaw);
      const rightX = -fwdZ;
      const rightZ = fwdX;
      const probeOpts = { inWaterSelf, hasFloorUnderSelf };

      if (safeFwd !== 0) {
        const fSign = safeFwd === 1 ? 1 : -1;
        const hazard = probeCombatDirectionHazard(bot, selfPos, fwdX * fSign, fwdZ * fSign, probeOpts);
        if (hazard !== 'safe') {
          safeFwd = 0;
          if (hazard === 'cliff') blockedByCliff = true;
        }
      }
      if (safeStrafe !== 0) {
        const sSign = safeStrafe === 2 ? 1 : -1;
        const hazard = probeCombatDirectionHazard(bot, selfPos, rightX * sSign, rightZ * sSign, probeOpts);
        if (hazard !== 'safe') {
          safeStrafe = 0;
          if (hazard === 'cliff') blockedByCliff = true;
        }
      }
      if (safeFwd !== 0 && safeStrafe !== 0) {
        const fSign = safeFwd === 1 ? 1 : -1;
        const sSign = safeStrafe === 2 ? 1 : -1;
        const hazard = probeCombatDirectionHazard(
          bot,
          selfPos,
          fwdX * fSign + rightX * sSign,
          fwdZ * fSign + rightZ * sSign,
          probeOpts,
        );
        if (hazard !== 'safe') {
          safeFwd = 0;
          if (hazard === 'cliff') blockedByCliff = true;
        }
      }
    }
    if (inWaterSelf && safeFwd === 2) {
      safeFwd = 0;
    }
    shieldBlocked[key] = (safeFwd !== forward) || (safeStrafe !== strafe) || blockedByCliff;
    wantJump = inWaterSelf || (!blockedByCliff && jump === 1);
    wantSprint = sprint === 1 && safeFwd === 1 && !effectiveShield && !eatingFood[key] && !blockedByCliff && !inWaterSelf;
  }

  bot.setControlState('forward', safeFwd === 1);
  bot.setControlState('back', safeFwd === 2);
  bot.setControlState('left', safeStrafe === 1);
  bot.setControlState('right', safeStrafe === 2);
  bot.setControlState('jump', wantJump);
  bot.setControlState('sneak', blockedByCliff);
  bot.setControlState('sprint', wantSprint);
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
      shielding: effectiveShield,
      assist: false,
    });
    if (legality.ok) {
      lastAttackTick[key] = tick;
      lastAttackAt[key] = Date.now();
      lastSwingAt[key] = Date.now();
      attackIssued[key] = true;
      attackTarget[key] = targetName;
      try { bot.attack(targetEntity); } catch {}
    }
  }
}

/** Simple scripted policy: chase nearest living enemy, aim, attack in range. */
async function scriptedAct(key) {
  const bot = bots[key];
  if (!bot?.entity || isDead(key)) return;
  const behavior = teamOf(roster, key) === 'B' ? bBehavior : 'standard';
  bot.setControlState('forward', false);
  bot.setControlState('back', false);
  bot.setControlState('left', false);
  bot.setControlState('right', false);
  bot.setControlState('jump', false);
  bot.setControlState('sprint', false);
  if (behavior === 'passive') return;
  const selfPos = posCache.get(key)?.pos ?? bot.entity.position;
  let best = null;
  let bestDistance = Infinity;
  for (const enemy of enemiesOf(roster, key)) {
    if (isDead(enemy)) continue;
    if (behavior === 'focus' && enemy !== learner) continue;
    const pos = posCache.get(enemy)?.pos ?? bots[enemy]?.entity?.position ?? null;
    if (!pos) continue;
    const distance = Math.hypot(pos.x - selfPos.x, pos.z - selfPos.z);
    if (distance < bestDistance) { best = enemy; bestDistance = distance; }
  }
  if (!best) return;
  lastTarget[key] = best;
  const targetPos = posCache.get(best)?.pos ?? bots[best]?.entity?.position ?? null;
  const targetEntity = findEntity(bot, best);
  if (!targetPos || !targetEntity) return;
  const aim = makeVec(targetPos, Math.min(0.55 * (targetEntity.height ?? 1.8), 1.8));
  if (aim) { try { await bot.lookAt(aim, true); } catch {} }
  const forwardThreshold = behavior === 'aggressive' ? 1.6 : 2.4;
  bot.setControlState('forward', bestDistance > forwardThreshold);
  bot.setControlState('sprint', SCRIPT_SPRINT && bestDistance > (behavior === 'aggressive' ? 2.2 : 3.2));
  if (behavior === 'chase') return;
  const now = Date.now();
  const tick = stepCount * ACTION_TICKS;
  const attackRange = behavior === 'aggressive' ? 3.5 : SCRIPT_ATTACK_RANGE;
  const cooldownTicks = scriptedCooldownTicks(behavior, SCRIPT_ATTACK_COOLDOWN_TICKS);
  if (bestDistance > attackRange || tick - lastAttackTick[key] < cooldownTicks) return;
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
  attackTarget[key] = best;
  try { bot.attack(targetEntity); } catch {}
}

function snapshotHealth() {
  return Object.fromEntries(activeKeys.map((key) => [key, isDead(key) ? 0 : healthOf(key)]));
}

function actionForLearner(action) {
  if (Array.isArray(action)) return action;
  if (action && typeof action === 'object') {
    const byKey = action[learner] ?? action[NAME[learner]];
    if (Array.isArray(byKey)) return byKey;
  }
  return [];
}

function teacherActionA2() {
  return roster.A.includes('A2') ? scriptedTeacherAction('A2') : null;
}

function selfEquipFor(key) {
  const bot = bots[key];
  const self = bot?.entity;
  const cachedSelfPos = posCache.get(key)?.pos ?? null;
  const selfPos = cachedSelfPos ? (makeVec(cachedSelfPos, 0) ?? self?.position) : self?.position;
  const [obsF, obsL, obsR, obsB] = obstacleProbesFor(bot, selfPos, self?.yaw ?? 0);
  const eq = equipmentOf(key);
  const shieldUp = (shieldRaised[key] || (bot?.usingHeldItem && eq.shield)) ? 1 : 0;
  return [
    eq.shield ? 1 : 0,
    clamp((eq.weaponTier ?? 0) / 5, 0, 1),
    clamp((eq.armorTier ?? 0) / 5, 0, 1),
    cooldownRatio(key, stepCount * ACTION_TICKS),
    obsF,
    obsL,
    obsR,
    obsB,
    hasEdibleFood(bot) ? 1 : 0,
    clamp(Number(bot?.food ?? 20) / 20, 0, 1),
    shieldUp,
    clamp(Number(recentDamage[key] ?? 0) / 20, 0, 1),
  ];
}

function learnerEntityObs(key) {
  const chosen = (lastTarget[key] && !isDead(lastTarget[key])) ? lastTarget[key] : nearestEnemyName(key);
  return {
    [`obs${key}`]: obsFor(key, chosen),
    [`entities${key}`]: entitiesFor(key),
    [`targetMask${key}`]: targetMaskFor(roster, key, aliveMap()),
    [`selfYaw${key}`]: bots[key]?.entity?.yaw ?? 0,
    [`selfPitch${key}`]: bots[key]?.entity?.pitch ?? 0,
    [`selfEquip${key}`]: selfEquipFor(key),
    [`terrainGrid${key}`]: terrainGridFor(key),
  };
}

function dualEntityObs() {
  const out = {};
  for (const key of activePlayerKeys) {
    if (key === learner) continue;
    const isLearner = (roster.controllers[key] ?? 'scripted') === 'learner';
    if (isLearner || (key === 'A2' && includeA2Obs)) {
      Object.assign(out, learnerEntityObs(key));
    }
  }
  return out;
}

async function step(action, actionA2 = null, actionB1 = null, actionB2 = null, actionsMap = null) {
  assertActiveConnected(activePlayerKeys);
  stepCount += 1;
  recentDealtByTeam = { A: 0, B: 0 };
  for (const key of activeKeys) {
    attackIssued[key] = false;
    attackTarget[key] = null;
    recentDamage[key] = 0;
    if (!isMobId(roster, key)) {
      shieldBlocked[key] = false;
    }
  }
  await refreshPositions(activeKeys);
  for (const key of activePlayerKeys) {
    prevStepY[key] = Number(posCache.get(key)?.pos?.y ?? bots[key]?.entity?.position?.y ?? SPAWN_Y);
  }
  const before = snapshotHealth();
  const learnerController = roster.controllers[learner] ?? 'learner';
  const actionMap = (actionsMap && typeof actionsMap === 'object') ? actionsMap : {};
  // Simultaneous 2-tick step: randomize dispatch order within the same tick so
  // neither team gets a systematic first-hit edge, without inserting extra ticks.
  const order = [...activeKeys];
  if (Math.random() < 0.5) order.reverse();
  for (const key of order) {
    if (isMobId(roster, key) || (roster.controllers[key] ?? 'scripted') === 'mob') {
      continue; // Server AI drives mob entities natively.
    }
    if (key === learner) {
      if (learnerController !== 'learner') {
        // Teacher-demo collection: drive the learner slot with the scripted policy.
        selectedTargetName = nearestEnemyName(learner);
        await scriptedAct(learner);
      } else if (isDead(learner)) {
        selectedTargetName = nearestEnemyName(learner);
      } else {
        const rawAct = Array.isArray(actionMap[learner]) ? actionMap[learner] : actionForLearner(action);
        const { action: nine, target } = targetHeadToNine(learner, rawAct);
        selectedTargetName = target ?? nearestEnemyName(learner);
        lastTarget[learner] = selectedTargetName;
        await applyAction(learner, nine, target);
      }
      continue;
    }
    const legacyAction = key === 'A2' ? actionA2 : (key === 'B1' ? actionB1 : (key === 'B2' ? actionB2 : null));
    const learnerAction = Array.isArray(actionMap[key]) ? actionMap[key] : legacyAction;
    if (learnerAction && (roster.controllers[key] ?? 'scripted') === 'learner') {
      if (isDead(key)) continue;
      const parsed = targetHeadToNine(key, learnerAction);
      lastTarget[key] = parsed.target ?? nearestEnemyName(key);
      await applyAction(key, parsed.action, parsed.target);
    } else {
      await scriptedAct(key);
    }
  }
  await waitTicks(ACTION_TICKS);
  await refreshPositions(activeKeys);
  await refreshMobs();
  const after = snapshotHealth();

  const drops = Object.fromEntries(activeKeys.map((key) => [key, Math.max(0, (before[key] ?? 0) - (after[key] ?? 0))]));
  const dealtByBot = attributeDamage({ roster, drops, attackIssued, attackTarget });
  const damageEnemies = roster.B.reduce((sum, key) => sum + (drops[key] ?? 0), 0);
  const damageSelf = drops[learner] ?? 0;
  const damageAlly = roster.A.filter((key) => key !== learner).reduce((sum, key) => sum + (drops[key] ?? 0), 0);
  recentDealtByTeam = { A: damageEnemies, B: damageSelf + damageAlly };
  for (const key of activeKeys) recentDamage[key] = drops[key] ?? 0;

  const inWaterByBot = {};
  const selfYByBot = {};
  const fallDamageByBot = {};
  const shieldBlockedByBot = {};
  for (const key of activePlayerKeys) {
    const inW = isKeyInWater(key);
    const curY = Number(posCache.get(key)?.pos?.y ?? bots[key]?.entity?.position?.y ?? SPAWN_Y);
    inWaterByBot[key] = inW;
    selfYByBot[key] = curY;
    shieldBlockedByBot[key] = Boolean(shieldBlocked[key]);
    let fallDmg = 0;
    const drop = drops[key] ?? 0;
    const estDropH = Math.max(pendingFallHeight[key], !inW ? (maxFallY[key] - curY) : 0);
    if (drop > 0 && !inW && estDropH >= 3.0 && curY <= prevStepY[key] + 0.15) {
      const cap = Math.max(1, Math.ceil(estDropH - 2.5));
      fallDmg = Math.min(drop, cap);
      pendingFallHeight[key] = 0;
      pendingFallSteps[key] = 0;
      maxFallY[key] = curY;
    } else if (pendingFallSteps[key] > 0) {
      pendingFallSteps[key] -= 1;
      if (pendingFallSteps[key] <= 0) pendingFallHeight[key] = 0;
    }
    fallDamageByBot[key] = fallDmg;
  }

  const alive = aliveMap();
  const aTeamWiped = teamWiped(roster, alive, 'A');
  const bTeamWiped = teamWiped(roster, alive, 'B');
  const won = bTeamWiped;
  const lost = teamTermination ? aTeamWiped : (aTeamWiped || (isDead(learner) && !bTeamWiped));
  const cooperation = cooperationRewardEnabled
    ? cooperationReward({ learner, ally: 'A2', lastTarget, damage: drops, before, after })
    : 0;
  const reward = teamReward({ damageEnemies, damageSelf, damageAlly, won, lost, cooperation });
  const timeout = stepCount >= maxSteps;
  const done = won || lost || timeout;
  const teamHP = Object.fromEntries(activeKeys.map((key) => [key, after[key] ?? 0]));
  const mask = targetMaskFor(roster, learner, alive);
  const scriptedAttacks = {};
  for (const key of activeKeys) {
    if (key !== learner) scriptedAttacks[key] = Boolean(attackIssued[key]);
  }
  return {
    obs: obsFor(learner, selectedTargetName),
    entities: entitiesFor(learner),
    targetMask: mask,
    selfYaw: bots[learner]?.entity?.yaw ?? 0,
    selfPitch: bots[learner]?.entity?.pitch ?? 0,
    selfEquip: selfEquipFor(learner),
    terrainGrid: terrainGridFor(learner),
    ...dualEntityObs(),
    reward,
    done,
    teacherAction: scriptedTeacherAction(learner),
    teacherActionA2: teacherActionA2(),
    info: {
      step: stepCount,
      maxSteps,
      sizes: roster.sizes,
      roster: {
        A: [...roster.A], B: [...roster.B], learner: roster.learner,
        controllers: { ...roster.controllers }, kinds: { ...roster.kinds },
      },
      slotOrder: slotsFor(roster, learner).map((key) => displayNameFor(key)),
      selfHealth: after[learner] ?? 0,
      teamHP,
      teamHPTotal: teamTotal(teamHP),
      damageEnemies,
      damageSelf,
      damageAlly,
      dead: Object.fromEntries(rosterBots(roster).map((key) => [key, isDead(key)])),
      aTeamWiped,
      bTeamWiped,
      won: Boolean(won),
      cooperation,
      lost: Boolean(lost),
      timeout,
      selectedTarget: displayNameFor(selectedTargetName),
      targetMask: mask,
      teacherAction: scriptedTeacherAction(learner),
      attackIssued: Boolean(attackIssued[learner]),
      scriptedAttacks,
      damageByBot: drops,
      dealtByBot,
      attackIssuedByBot: Object.fromEntries(activeKeys.map((key) => [key, Boolean(attackIssued[key])])),
      positions: Object.fromEntries(activeKeys.map((key) => {
        const pos = posCache.get(key)?.pos ?? null;
        return [key, pos ? [pos.x, pos.y, pos.z] : null];
      })),
      terrainMode: activeTerrainMode,
      shieldMode,
      inWater: Boolean(inWaterByBot[learner]),
      fallDamage: Number(fallDamageByBot[learner] ?? 0),
      shieldBlocked: Boolean(shieldBlockedByBot[learner]),
      selfY: Number(selfYByBot[learner] ?? SPAWN_Y),
      inWaterByBot,
      fallDamageByBot,
      shieldBlockedByBot,
      selfYByBot,
    },
  };
}

// Park all bots and build the arena once, so the first reset only configures
// the episode.  The first reset (from the client) selects the real roster.
try {
  await setupArena();
  arenaReady = true;
  for (const key of ALL_BOTS) await deactivate(key);
  await sleep(500);
} catch (error) {
  console.error('startup arena setup failed', error?.message ?? error);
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
          const response = await step(
            request.action ?? [],
            request.actionA2 ?? null,
            request.actionB1 ?? null,
            request.actionB2 ?? null,
            request.actions ?? null,
          );
          socket.write(`${JSON.stringify(response)}\n`);
        } else if (request.cmd === 'status') {
          socket.write(`${JSON.stringify({
            roster: { A: [...roster.A], B: [...roster.B], learner, controllers: { ...roster.controllers } },
            sizes: roster.sizes,
            slots: MAX_ENTITIES,
            targetNvec: TARGET_NVEC,
            names: NAME,
          })}\n`);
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
server.listen(TCP_PORT, '127.0.0.1', () => console.log(`nvn bridge listening ${TCP_PORT} (arena ${ARENA_ID} x=${ARENA_X})`));
process.on('SIGINT', () => { rconClient.close(); process.exit(0); });
process.on('SIGTERM', () => { rconClient.close(); process.exit(0); });
