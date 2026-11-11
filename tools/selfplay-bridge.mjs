#!/usr/bin/env node
// Two-bot self-play bridge. Python controls A; B is a scripted aggressive
// opponent. One JSON line per TCP request; every step is 2 game ticks.
import net from 'node:net';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { rconCommand, readRconPasswordFromProperties } from './rcon.mjs';
import { pitchDeltaRad, yawDeltaRad } from './action-bins.mjs';
import { ACTION_TICKS, checkAttack } from './combat-rules.mjs';

const PORT = Number(process.env.SP_SERVER_PORT ?? 25567);
const RCON_PASSWORD_PATH = process.env.SP_RCON_PASSWORD_PATH ?? '.server-rl2/server.properties';
const RCON = { host: '127.0.0.1', port: Number(process.env.SP_RCON_PORT ?? 25576), password: readRconPasswordFromProperties(RCON_PASSWORD_PATH) };
const TCP_PORT = Number(process.env.SP_TCP_PORT ?? 8899);
const B_MODE = process.env.SP_B_MODE ?? 'full';
const B_REACTION_MS = Number(process.env.SP_B_REACTION_MS ?? 350);
const B_ATTACK_COOLDOWN_MS = Number(process.env.SP_B_ATTACK_COOLDOWN_MS ?? 1100);
const B_AIM_NOISE = Number(process.env.SP_B_AIM_NOISE ?? 0.12);
const B_SPRINT = process.env.SP_B_SPRINT === '1' || process.env.SP_B_SPRINT === 'true';
const B_START_HEALTH = Number(process.env.SP_B_HEALTH ?? 20);
const DEFAULT_OPPONENTS = [{ name: 'full20', mode: 'full', health: 20 }, { name: 'full15', mode: 'full', health: 15 }, { name: 'full10', mode: 'full', health: 10 }, { name: 'walk20', mode: 'walk', health: 20 }, { name: 'passive20', mode: 'passive', health: 20 }, { name: 'aggressive20', mode: 'full', health: 20, strafe: true, attackRange: 3.2 }, { name: 'full20slow', mode: 'full', health: 20, attackInterval: 10 }];
let OPPONENTS = DEFAULT_OPPONENTS;
if (process.env.SP_OPPONENT_POOL) { try { OPPONENTS = JSON.parse(process.env.SP_OPPONENT_POOL); } catch (e) { console.error('bad SP_OPPONENT_POOL', e.message); } }
let currentOpponent = { name: 'default', mode: B_MODE, health: B_START_HEALTH, strafe: false, attackRange: 2.8 };
const ARENA_ID = Number(process.env.SP_ARENA_ID ?? 0);
const ARENA_X = Number(process.env.SP_ARENA_X ?? ARENA_ID * 1000);
const REWARD_MODE = process.env.SP_REWARD_MODE ?? 'dense';
const DIRECTION_ONLY = process.env.SP_DIRECTION_ONLY === '1' || process.env.SP_DIRECTION_ONLY === 'true';
const TARGET_HEAD = process.env.SP_TARGET_HEAD === '1' || process.env.SP_TARGET_HEAD === 'true';
const RESET_FUNCTION = process.env.SP_RESET_FUNCTION ?? null;
const rcon = (command) => rconCommand({ ...RCON, command });

async function ensureLoadout(name) {
  try {
    await rcon(`gamemode survival ${name}`);
    await rcon(`item replace entity ${name} weapon.mainhand with minecraft:iron_sword 1`);
    await rcon(`item replace entity ${name} weapon.offhand with minecraft:shield 1`);
  } catch {}
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const names = [`SelfPlayA${ARENA_ID}`, `SelfPlayB${ARENA_ID}`];
const A = names[0], B = names[1];
const bots = {};
for (const name of names) {
  bots[name] = mineflayer.createBot({ host: '127.0.0.1', port: PORT, version: '1.21.6', username: name, auth: 'offline', respawn: true });
  bots[name].on('error', (e) => console.error(name, e.message));
  bots[name].on('kicked', (r) => console.error(name, 'kicked', JSON.stringify(r)));
}
await sleep(5000);
try {
  await rcon('time set midnight');
  await rcon('gamerule keepInventory true');
  await rcon('gamerule doImmediateRespawn true');
  for (const name of names) {
    await rcon(`gamemode survival ${name}`);
    await rcon(`clear ${name}`);
    await rcon(`give ${name} minecraft:iron_sword 1`);
    await ensureLoadout(name);
    await rcon(`effect clear ${name}`);
  }
} catch {}

let lastPhysicsAt = Date.now();
bots[A]?.on?.('physicsTick', () => { lastPhysicsAt = Date.now(); });
let lastHealth = { [A]: 20, [B]: 20 };
let lastAttackAt = { [A]: -1e9, [B]: -1e9 };
let lastAttackTick = { [A]: -Infinity, [B]: -Infinity };
let lastSwingAt = { [A]: -1e9, [B]: -1e9 };
let recentDamage = { [A]: 0, [B]: 0 };
let bPerceived = null;
let bPerceiveAt = 0;
let attackIssued = { [A]: false, [B]: false };
const BASE_MAX_STEPS = Number(process.env.SP_MAX_STEPS ?? 300);
let maxSteps = BASE_MAX_STEPS;
let stepCount = 0;

async function readHealth(name) {
  try {
    const text = await rcon(`data get entity ${name} Health`);
    const m = text.match(/has the following entity data: ([\d.]+)/);
    return m ? Number(m[1]) : null;
  } catch { return null; }
}

function healthOf(name) {
  const h = bots[name]?.health;
  return typeof h === 'number' ? h : lastHealth[name];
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

async function waitTicks(n) {
  const bot = bots[A];
  if (!bot?.waitForTicks) { await sleep(n * 50); return; }
  // The server can stop ticking under load; do not wait 5s for a tick that will never come.
  if (Date.now() - lastPhysicsAt > 500) { await sleep(n * 50); return; }
  const p = bot.waitForTicks(n);
  p.catch(() => {});
  await Promise.race([p, sleep(300)]);
}


async function setupArena() {
  const x0 = ARENA_X;
  await rcon(`forceload add ${x0 - 12} -12 ${x0 + 12} 12`);
  await rcon(`fill ${x0 - 12} 79 -12 ${x0 + 12} 79 12 minecraft:stone`);
  await rcon(`fill ${x0 - 12} 80 -12 ${x0 + 12} 84 12 minecraft:air`);
  await rcon('time set midnight');
  await rcon('gamerule doDaylightCycle false');
  await rcon('gamerule keepInventory true');
}

async function reset(opponentId = undefined, stepsOverride = undefined, options = {}) {
  maxSteps = Number.isFinite(Number(stepsOverride)) ? Number(stepsOverride) : BASE_MAX_STEPS;
  if (opponentId !== undefined && OPPONENTS.length) currentOpponent = OPPONENTS[Number(opponentId) % OPPONENTS.length];
  await setupArena();
  if (RESET_FUNCTION) {
    await rcon(`function ${RESET_FUNCTION}`);
  } else {
    const distance = Math.max(2.2, Math.min(9, Number(options.distance ?? 3)));
    await rcon(`spawnpoint ${A} ${ARENA_X - distance} 80 0`);
    await rcon(`spawnpoint ${B} ${ARENA_X + distance} 80 0`);
    await rcon('gamerule doImmediateRespawn false');
    await rcon(`tp ${A} ${ARENA_X - distance} 80 0`);
    await rcon(`tp ${B} ${ARENA_X + distance} 80 0`);
    await waitTicks(3);
    // Chunk load / teleport can fail on a fresh arena; re-issue once and verify.
    const ax = bots[A]?.entity?.position;
    if (!ax || Math.abs(ax.x - (ARENA_X - 3)) > 8 || Math.abs(ax.z) > 8) {
      await rcon(`tp ${A} ${ARENA_X - 3} 80 0`);
    }
    const bx = bots[B]?.entity?.position;
    if (!bx || Math.abs(bx.x - (ARENA_X + 3)) > 8 || Math.abs(bx.z) > 8) {
      await rcon(`tp ${B} ${ARENA_X + 3} 80 0`);
    }
    await rcon(`effect give ${A} minecraft:instant_health 1 10 true`);
    await rcon(`effect give ${B} minecraft:instant_health 1 10 true`);
    const aHealth = Math.max(1, Math.min(20, Number(options.aHealth ?? 20)));
    const bHealth = Math.max(1, Math.min(20, Number(options.bHealth ?? 20)));
    if (aHealth < 20) await rcon(`damage ${A} ${20 - aHealth} minecraft:generic`);
    if (bHealth < 20) await rcon(`damage ${B} ${20 - bHealth} minecraft:generic`);
  }
  if (currentOpponent.health < 20) await rcon(`damage ${B} ${20 - currentOpponent.health} minecraft:generic`);
  for (const name of names) await ensureLoadout(name);
  await waitTicks(2);
  for (const name of names) {
    const target = bots[name].players?.[oppName(name)]?.entity;
    if (!DIRECTION_ONLY && target && bots[name].entity) { try { await bots[name].lookAt(target.position.offset(0, 1.6, 0), true); } catch {} }
  }
  lastHealth = { [A]: healthOf(A), [B]: healthOf(B) };
  lastAttackAt = { [A]: -1e9, [B]: -1e9 };
  lastAttackTick = { [A]: -Infinity, [B]: -Infinity };
  lastSwingAt = { [A]: -1e9, [B]: -1e9 };
  bPerceived = null;
  bPerceiveAt = 0;
  recentDamage = { [A]: 0, [B]: 0 };
  attackIssued = { [A]: false, [B]: false };
  stepCount = 0;
  return obsFor(A);
}

function oppName(name) { return name === A ? B : A; }
function angleTo(bot, target) {
  const dx = target.position.x - bot.entity.position.x;
  const dz = target.position.z - bot.entity.position.z;
  return Math.atan2(-dx, -dz);
}
function normAngle(a) { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; }

function solidAt(bot, pos) {
  const block = bot.blockAt(pos);
  return Boolean(block && block.name !== 'air' && block.boundingBox === 'block');
}

function entitiesFor(name, limit = Number(process.env.SP_ENTITY_SLOTS ?? 4)) {
  const bot = bots[name];
  if (!bot?.entity) return [];
  const self = bot.entity;
  const out = [];
  for (const e of Object.values(bot.entities ?? {})) {
    if (!e || e === self || !e.position) continue;
    if (e.username && e.username === name) continue;
    const dx = e.position.x - self.position.x;
    const dz = e.position.z - self.position.z;
    const dy = e.position.y - self.position.y;
    const dist = Math.hypot(dx, dz);
    if (dist > 16) continue;
    out.push({
      id: e.id ?? null,
      kind: e.type ?? 'unknown',
      name: e.username ?? e.name ?? e.displayName ?? 'unknown',
      isPlayer: Boolean(e.username) || e.type === 'player',
      x: e.position.x, y: e.position.y, z: e.position.z,
      dx, dy, dz, distance: dist,
      vx: e.velocity?.x ?? 0, vy: e.velocity?.y ?? 0, vz: e.velocity?.z ?? 0,
      height: e.height ?? 1.8,
      yaw: e.yaw ?? 0,
      health: typeof e.health === 'number' ? e.health : null,
    });
  }
  // Stable slot order: target index must not change when entities move.
  out.sort((a, b) => (Number(a.id) || 0) - (Number(b.id) || 0));
  return out.slice(0, Math.max(1, limit));
}

function obsFor(name) {
  const bot = bots[name];
  const otherEntity = bot.players?.[oppName(name)]?.entity;
  const p = bot.entity;
  const result = new Array(40).fill(0);
  result[12] = 1; // cooldown ready when no target is perceived
  if (!p) return result;
  const opp = oppName(name);
  const hp = lastHealth[name] ?? 20;
  const ohp = lastHealth[opp] ?? 20;
  result[0] = Math.max(0, Math.min(1, hp / 20));
  result[1] = Math.max(0, Math.min(1, ohp / 20));
  if (otherEntity) {
    const dx = otherEntity.position.x - p.position.x;
    const dy = otherEntity.position.y - p.position.y;
    const dz = otherEntity.position.z - p.position.z;
    const dist = Math.hypot(dx, dz);
    const yaw = angleTo(bot, otherEntity);
    const yawErr = normAngle(yaw - p.yaw);
    const pitchErr = Math.atan2(otherEntity.position.y + 1.6 - (p.position.y + 1.6), Math.max(0.01, dist));
    const f = { x: -Math.sin(p.yaw), z: -Math.cos(p.yaw) };
    const r = { x: -f.z, z: f.x };
    const v = p.velocity ?? { x: 0, y: 0, z: 0 };
    const ov = otherEntity.velocity ?? { x: 0, y: 0, z: 0 };
    const now = Date.now();
    result[2] = Math.min(1, dist / 12);
    result[3] = yawErr / Math.PI;
    result[4] = pitchErr / (Math.PI / 2);
    result[5] = p.position.x / 12;
    result[6] = p.position.z / 12;
    result[7] = Math.max(0, Math.min(1, Math.min(12 - Math.abs(p.position.x), 12 - Math.abs(p.position.z)) / 12));
    result[8] = p.onGround ? 1 : 0;
    result[9] = (v.x * f.x + v.z * f.z) / 0.6;
    result[10] = (v.x * r.x + v.z * r.z) / 0.6;
    result[11] = (v.y ?? 0) / 0.6;
    const tick = stepCount * ACTION_TICKS;
    result[12] = Number.isFinite(lastAttackTick[name]) ? Math.max(0, Math.min(1, (tick - lastAttackTick[name]) / 13)) : 1;
    result[13] = Math.hypot(dx, dy, dz) <= 3.2 ? 1 : 0;
    result[14] = hasLineOfSight(bot, otherEntity) ? 1 : 0;
    result[15] = (ov.x * f.x + ov.z * f.z) / 0.6;
    result[16] = (ov.x * r.x + ov.z * r.z) / 0.6;
    result[17] = (ov.y ?? 0) / 0.6;
    result[18] = p.position.y / 100;
    result[19] = otherEntity.position.y / 100;
    result[20] = Math.abs(yawErr) < 0.22 ? 1 : 0;
    result[21] = lastHealth[name] === null ? 0 : 1;
    result[22] = lastHealth[opp] === null ? 0 : 1;
    result[23] = Math.max(0, 1 - stepCount / maxSteps);
    result[24] = recentDamage[name] / 20;
    result[25] = recentDamage[opp] / 20;
    result[26] = attackIssued[name] ? 1 : 0;
    result[27] = Math.min(1, (now - lastSwingAt[name]) / 1000);
    result[28] = Math.min(1, (now - lastSwingAt[opp]) / 1000);
    result[29] = solidAt(bot, p.position.offset(f.x * 0.8, 0, f.z * 0.8)) ? 1 : 0;
    result[30] = solidAt(bot, p.position.offset(-r.x * 0.8, 0, -r.z * 0.8)) ? 1 : 0;
    result[31] = solidAt(bot, p.position.offset(r.x * 0.8, 0, r.z * 0.8)) ? 1 : 0;
    result[32] = solidAt(bot, p.position.offset(-f.x * 0.8, 0, -f.z * 0.8)) ? 1 : 0;
    result[33] = p.onGround ? 1 : 0;
    result[34] = bot.controlState?.sprint ? 1 : 0;
    result[35] = String(bot.heldItem?.name ?? '').includes('sword') ? 1 : 0;
    result[36] = (bot.usingHeldItem && (bot.inventory?.slots?.[45]?.name ?? '').includes('shield')) ? 1 : 0;
    result[37] = 0; // no armor in snn
    result[38] = (otherEntity.height ?? 1.8) / 2;
    result[39] = Math.abs(yawErr) < 0.35 ? 1 : 0;
  }
  return result;
}

function targetHeadToNine(action, name) {
  const a = Array.from(action ?? []);
  const slot = Number(a[0] ?? 0);
  const opponent = bots[name]?.players?.[oppName(name)]?.entity;
  const targetId = slot === 1 && opponent ? opponent.id : null;
  // target, forward, strafe, attack, shield, jump, sprint, use -> 9-head with neutral yaw/pitch
  return { action: [a[1] ?? 0, a[2] ?? 0, 3, 1, a[3] ?? 0, a[4] ?? 0, a[5] ?? 0, a[6] ?? 0, a[7] ?? 0], targetId };
}

async function applyAction(name, action, targetId = null) {
  const bot = bots[name];
  const byId = targetId !== null && targetId !== undefined && bot.entities?.[targetId];
  const target = byId ?? bot.players?.[oppName(name)]?.entity;
  if (!bot.entity) return;
  const [forward = 0, strafe = 0, yawHead = 3, pitchHead = 1, attack = 0, shield = 0, jump = 0, sprint = 0, use = 0] = action;
  let yaw = bot.entity.yaw + yawDeltaRad(yawHead);
  let pitch = bot.entity.pitch + pitchDeltaRad(pitchHead);
  pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch));
  try { await bot.look(yaw, pitch, true); } catch {}
  if (TARGET_HEAD && target?.position) {
    const aimY = Math.min(0.55 * (target.height ?? 1.8), 1.8);
    try { await bot.lookAt(target.position.offset(0, aimY, 0), true); } catch {}
  }
  bot.setControlState('forward', forward === 1);
  bot.setControlState('back', forward === 2);
  bot.setControlState('left', strafe === 1);
  bot.setControlState('right', strafe === 2);
  bot.setControlState('jump', jump === 1);
  bot.setControlState('sprint', sprint === 1);
  // No shield/use item in the current PvP loadout; keep indices aligned.
  if (shield === 1) { try { bot.activateItem(true); } catch {} }
  else { try { bot.deactivateItem(); } catch {} }
  if (use === 1) { try { bot.activateItem(); } catch {} }
  else if (use === 2) { try { bot.deactivateItem(); } catch {} }
  if (attack === 1 && target && bot.entity) {
    const tick = stepCount * ACTION_TICKS;
    const legality = checkAttack({
      selfPos: bot.entity.position,
      targetPos: target.position,
      yaw: bot.entity.yaw,
      pitch: bot.entity.pitch,
      targetHeight: target.height ?? 1.8,
      tick,
      lastAttackTick: lastAttackTick[name],
      weaponName: bot.heldItem?.name ?? null,
      visible: hasLineOfSight(bot, target),
      shielding: shield === 1,
      assist: false,
    });
    if (legality.ok) {
      lastAttackTick[name] = tick;
      lastAttackAt[name] = Date.now();
      lastSwingAt[name] = Date.now();
      attackIssued[name] = true;
      try { bot.attack(target); } catch {}
    }
  }
}

let aServerPos = null;
let aServerPosAt = 0;

async function actualTargetPos() {
  if (aServerPos && Date.now() - aServerPosAt < 200) return aServerPos;
  try {
    const text = String(await rcon(`data get entity @e[type=player,name=${A},limit=1] Pos`) ?? '');
    const m = text.match(/\[(-?[\d.]+)d, (-?[\d.]+)d, (-?[\d.]+)d\]/);
    if (m && bots[B]?.entity?.position) {
      const Vec3 = bots[B].entity.position.constructor;
      aServerPos = new Vec3(Number(m[1]), Number(m[2]), Number(m[3]));
      aServerPosAt = Date.now();
    }
  } catch {}
  return aServerPos;
}

async function scriptedB() {
  const bot = bots[B];
  // player cache can lag behind a teleport; prefer the live entity list.
  const live = Object.values(bot.entities ?? {}).find((e) => e?.username === A && e.position);
  const target = live ?? bot.players?.[A]?.entity;
  if (!bot.entity || !target) return;
  const serverPos = await actualTargetPos();
  const targetPos = serverPos ?? target.position;
  bot.setControlState('forward', false);
  bot.setControlState('back', false);
  bot.setControlState('left', false);
  bot.setControlState('right', false);
  bot.setControlState('jump', false);
  bot.setControlState('sprint', false);
  if (currentOpponent.mode === 'passive') return;
  const dist = bot.entity.position.distanceTo(targetPos);
  const now = Date.now();
  const reactionMs = currentOpponent.reactionMs ?? B_REACTION_MS;
  if (!bPerceived || now - bPerceiveAt >= reactionMs) {
    bPerceived = targetPos.clone();
    bPerceiveAt = now;
  }
  const noise = currentOpponent.aimNoise ?? B_AIM_NOISE;
  const aim = bPerceived.offset((Math.random() * 2 - 1) * noise, 1.6, (Math.random() * 2 - 1) * noise);
  try { await bot.lookAt(aim, true); } catch {}
  bot.setControlState('forward', dist > 1.8);
  bot.setControlState('sprint', (currentOpponent.sprint ?? B_SPRINT) && dist > 2.2);
  if (currentOpponent.mode === 'walk') {
    if (dist <= 1.8) bot.setControlState('left', true);
    return;
  }
  if (currentOpponent.strafe) {
    bot.setControlState(stepCount % 20 < 10 ? 'left' : 'right', true);
  }
  const pdist = bot.entity.position.distanceTo(bPerceived);
  const cooldown = currentOpponent.attackCooldownMs ?? B_ATTACK_COOLDOWN_MS;
  if (pdist <= (currentOpponent.attackRange ?? 2.8) && now - lastAttackAt[B] > cooldown && stepCount % (currentOpponent.attackInterval ?? 1) === 0) {
    const tick = stepCount * ACTION_TICKS;
    const legality = checkAttack({
      selfPos: bot.entity.position,
      targetPos,
      yaw: bot.entity.yaw,
      pitch: bot.entity.pitch,
      targetHeight: target.height ?? 1.8,
      tick,
      lastAttackTick: lastAttackTick[B],
      weaponName: bot.heldItem?.name ?? null,
      visible: hasLineOfSight(bot, { position: targetPos, height: target.height ?? 1.8 }),
      assist: false,
    });
    if (legality.ok) {
      lastAttackTick[B] = tick;
      lastAttackAt[B] = now;
      lastSwingAt[B] = now;
      attackIssued[B] = true;
      try { bot.attack(target); } catch {}
    }
  }
}

function knightReward(dealt, taken, died, oppDied, shieldBlock) {
  const timeRatio = stepCount / Math.max(1, maxSteps);
  let r = -1 / Math.max(1, maxSteps);
  if (dealt > 0) r += 0.3;
  if (taken > 0) r -= 0.2;
  if (shieldBlock) r += 0.02;
  if (oppDied) r += 3 - timeRatio;
  if (died) r -= 3 - timeRatio;
  return r;
}

async function step(action, actionB = null, targetA = null, targetB = null) {
  stepCount += 1;
  attackIssued = { [A]: false, [B]: false };
  if (TARGET_HEAD) {
    const ta = targetHeadToNine(action, A);
    action = ta.action;
    targetA = ta.targetId;
    if (actionB) {
      const tb = targetHeadToNine(actionB, B);
      actionB = tb.action;
      targetB = tb.targetId;
    }
  }
  const beforeA = lastHealth[A];
  const beforeB = lastHealth[B];
  const targetBefore = bots[A].players?.[B]?.entity;
  const distBefore = targetBefore && bots[A].entity ? bots[A].entity.position.distanceTo(targetBefore.position) : 0;
  await applyAction(A, action, targetA);
  if (actionB) await applyAction(B, actionB, targetB);
  else await scriptedB();
  await waitTicks(2);
  lastHealth[A] = healthOf(A);
  lastHealth[B] = healthOf(B);
  const damageToOpp = Math.max(0, beforeB - lastHealth[B]);
  const damageToSelf = Math.max(0, beforeA - lastHealth[A]);
  recentDamage = { [A]: damageToSelf, [B]: damageToOpp };
  // Reward: only opponent damage, self damage, win/loss, and time pressure.
  // No distance shaping or proximity-attack bonus.
  const aDied = beforeA <= 0 || lastHealth[A] <= 0 || (beforeA < 15 && lastHealth[A] > beforeA + 5);
  const bDied = beforeB <= 0 || lastHealth[B] <= 0 || (beforeB < 15 && lastHealth[B] > beforeB + 5);
  const aShieldBlock = Boolean(bots[A]?.usingHeldItem && (bots[A]?.inventory?.slots?.[45]?.name ?? '').includes('shield')) && attackIssued[B] && damageToSelf === 0;
  const bShieldBlock = Boolean(bots[B]?.usingHeldItem && (bots[B]?.inventory?.slots?.[45]?.name ?? '').includes('shield')) && attackIssued[A] && damageToOpp === 0;
  let reward;
  if (REWARD_MODE === 'knight') {
    reward = knightReward(damageToOpp, damageToSelf, aDied, bDied, aShieldBlock);
  } else if (REWARD_MODE === 'potential') {
    const afterBForPhi = bDied ? 0 : lastHealth[B];
    const afterAForPhi = aDied ? 0 : lastHealth[A];
    const phiBefore = (beforeB - beforeA) / 40;
    const phiAfter = (afterBForPhi - afterAForPhi) / 40;
    reward = 0.99 * phiAfter - phiBefore;
    if (aDied) reward -= 0.2;
    if (bDied) reward += 0.2;
  } else reward = REWARD_MODE === 'damage_norm' ? (damageToOpp - 1.0 * damageToSelf) / maxSteps
    : REWARD_MODE === 'damage' ? damageToOpp - 1.0 * damageToSelf
    : REWARD_MODE === 'clean' ? -0.01
    : REWARD_MODE === 'terminal' ? 0.1 * damageToOpp - 0.02 * damageToSelf - 0.005
    : REWARD_MODE === 'hybrid' ? 0.2 * damageToOpp - 0.01
    : damageToOpp - 0.6 * damageToSelf - 0.01;
  let done = false;
  if (aDied) { if (REWARD_MODE !== 'damage' && REWARD_MODE !== 'damage_norm' && REWARD_MODE !== 'potential' && REWARD_MODE !== 'knight') reward -= REWARD_MODE === 'terminal' ? 10 : 5; done = true; }
  if (bDied) { if (REWARD_MODE !== 'damage' && REWARD_MODE !== 'damage_norm' && REWARD_MODE !== 'potential' && REWARD_MODE !== 'knight') reward += 10; done = true; }
  if (stepCount >= maxSteps) {
    if (REWARD_MODE === 'terminal' && !aDied && !bDied) reward -= 10;
    else if (REWARD_MODE === 'hybrid' && !aDied && !bDied) reward -= 5;
    done = true;
  }
  const distNow = bots[A]?.entity && bots[B]?.entity ? bots[A].entity.position.distanceTo(bots[B].entity.position) : null;
  const aEnt = bots[A]?.entity, bEnt = bots[B]?.entity;
  let rewardB = 0;
  if (REWARD_MODE === 'knight') rewardB = knightReward(damageToSelf, damageToOpp, bDied, aDied, bShieldBlock);
  else if (REWARD_MODE === 'potential') {
    const phiB = (beforeA - beforeB) / 40, phiB2 = ((aDied ? 0 : lastHealth[A]) - (bDied ? 0 : lastHealth[B])) / 40;
    rewardB = 0.99 * phiB2 - phiB;
    if (bDied) rewardB += 0.2;
    if (aDied) rewardB -= 0.2;
  }
  return { obs: obsFor(A), obsB: obsFor(B), reward, rewardB, done, info: {
    selfHealth: lastHealth[A], oppHealth: lastHealth[B], step: stepCount, aDied, bDied,
    distance: distNow, distBefore, dmgOpp: damageToOpp, dmgSelf: damageToSelf, reward, rewardB,
    aHurtTime: aEnt?.hurtTime ?? null, bHurtTime: bEnt?.hurtTime ?? null,
    aOnGround: aEnt?.onGround ?? null, bOnGround: bEnt?.onGround ?? null,
    aAttack: Boolean(attackIssued[A]), bAttack: Boolean(attackIssued[B]),
    aPos: aEnt ? [aEnt.position.x, aEnt.position.y, aEnt.position.z] : null,
    bPos: bEnt ? [bEnt.position.x, bEnt.position.y, bEnt.position.z] : null,
    aHeld: bots[A]?.heldItem?.name ?? null, bHeld: bots[B]?.heldItem?.name ?? null, aUsing: Boolean(bots[A]?.usingHeldItem), bUsing: Boolean(bots[B]?.usingHeldItem),
    aOffhand: bots[A]?.inventory?.slots?.[45]?.name ?? null, bOffhand: bots[B]?.inventory?.slots?.[45]?.name ?? null,
  } };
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
        if (req.cmd === 'reset') { const obs = await reset(req.opponent, req.max_steps, req.options || {}); socket.write(JSON.stringify({ obs, obsB: obsFor(B), entities: entitiesFor(A), entitiesB: entitiesFor(B), selfYaw: bots[A]?.entity?.yaw ?? 0, selfYawB: bots[B]?.entity?.yaw ?? 0, selfPitch: bots[A]?.entity?.pitch ?? 0, selfPitchB: bots[B]?.entity?.pitch ?? 0, info: { selfHealth: lastHealth[A], oppHealth: lastHealth[B] } }) + '\n'); }
        else if (req.cmd === 'step') { const r = await step(req.action ?? [], req.actionB ?? null, req.targetA ?? null, req.targetB ?? null); socket.write(JSON.stringify({ obs: r.obs, obsB: r.obsB, entities: entitiesFor(A), entitiesB: entitiesFor(B), selfYaw: bots[A]?.entity?.yaw ?? 0, selfYawB: bots[B]?.entity?.yaw ?? 0, selfPitch: bots[A]?.entity?.pitch ?? 0, selfPitchB: bots[B]?.entity?.pitch ?? 0, reward: r.reward, rewardB: r.rewardB, done: r.done, info: r.info }) + '\n'); }
        else if (req.cmd === 'close') { socket.end(); }
        else socket.write(JSON.stringify({ error: 'unknown cmd' }) + '\n');
      } catch (e) { socket.write(JSON.stringify({ error: String(e?.message ?? e) }) + '\n'); }
    }
  });
});
server.listen(TCP_PORT, '127.0.0.1', () => console.log(`selfplay bridge listening ${TCP_PORT}`));
process.on('SIGINT', () => process.exit(0));
