#!/usr/bin/env node
/**
 * Interactive Spectator Arena for testing Shared-Role-v1 in Minecraft 1.21.6.
 *
 * Team A (Aqua): ArenaA1..ArenaA4 — all controlled by Shared-Role-v1.
 * Team B (Red):  ArenaB1..ArenaB4 + any vanilla hostile mobs — each B slot can
 *                be `ai` (Shared-Role-v1), `script` (standard), `agg` (aggressive),
 *                or any mob name (zombie, skeleton, creeper, spider, pillager, etc.).
 */
import net from 'node:net';
import { createRequire } from 'node:module';
import { RconClient, readRconPasswordFromProperties } from './rcon.mjs';
import { mobAggroOnViewer } from './nvn-rules.mjs';

const require = createRequire(new URL('../executor/package.json', import.meta.url));
const mineflayer = require('mineflayer');

const MC_HOST = process.env.MC_HOST ?? '127.0.0.1';
const MC_PORT = Number(process.env.MC_PORT ?? 25568);
const RCON_HOST = process.env.RCON_HOST ?? '127.0.0.1';
const RCON_PORT = Number(process.env.RCON_PORT ?? 25577);
const RCON_PASSWORD =
  process.env.RCON_PASSWORD ??
  readRconPasswordFromProperties(process.env.RCON_PASSWORD_PATH ?? '.server-rl2/server.properties');
const POLICY_HOST = process.env.POLICY_HOST ?? '127.0.0.1';
const POLICY_PORT = Number(process.env.POLICY_PORT ?? 8940);

const ARENA_X = 0;
const ARENA_Y = 80;
const ARENA_Z = 0;
const ARENA_R = 12;
const MOB_TAG = 'nvn_live_mob';

const MOB_SPECS = {
  zombie:          { mcType: 'minecraft:zombie',          maxHealth: 20, nbt: 'IsBaby:0b' },
  husk:            { mcType: 'minecraft:husk',            maxHealth: 20, nbt: 'IsBaby:0b' },
  drowned:         { mcType: 'minecraft:drowned',         maxHealth: 20, nbt: 'IsBaby:0b' },
  zombie_villager: { mcType: 'minecraft:zombie_villager', maxHealth: 20, nbt: 'IsBaby:0b' },
  skeleton:        { mcType: 'minecraft:skeleton',        maxHealth: 20, nbt: 'equipment:{mainhand:{id:"minecraft:bow",count:1}}' },
  stray:           { mcType: 'minecraft:stray',           maxHealth: 20, nbt: 'equipment:{mainhand:{id:"minecraft:bow",count:1}}' },
  creeper:         { mcType: 'minecraft:creeper',         maxHealth: 20, nbt: '' },
  spider:          { mcType: 'minecraft:spider',          maxHealth: 16, nbt: '' },
  cave_spider:     { mcType: 'minecraft:cave_spider',     maxHealth: 12, nbt: '' },
  pillager:        { mcType: 'minecraft:pillager',        maxHealth: 24, nbt: 'equipment:{mainhand:{id:"minecraft:crossbow",count:1}}' },
  vindicator:      { mcType: 'minecraft:vindicator',      maxHealth: 24, nbt: 'equipment:{mainhand:{id:"minecraft:iron_axe",count:1}}' },
  wither_skeleton: { mcType: 'minecraft:wither_skeleton', maxHealth: 20, nbt: 'equipment:{mainhand:{id:"minecraft:stone_sword",count:1}}' },
  witch:           { mcType: 'minecraft:witch',           maxHealth: 26, nbt: '' },
  piglin_brute:    { mcType: 'minecraft:piglin_brute',    maxHealth: 50, nbt: 'IsImmuneToZombification:1b,equipment:{mainhand:{id:"minecraft:golden_axe",count:1}}' },
  ravager:         { mcType: 'minecraft:ravager',         maxHealth: 100, nbt: '' },
  hoglin:          { mcType: 'minecraft:hoglin',          maxHealth: 40, nbt: 'IsImmuneToZombification:1b' },
};

const A_KEYS = ['ArenaA1', 'ArenaA2', 'ArenaA3', 'ArenaA4'];
const B_KEYS = ['ArenaB1', 'ArenaB2', 'ArenaB3', 'ArenaB4'];
const BOT_KEYS = [...A_KEYS, ...B_KEYS];
const BOT_SET = new Set(BOT_KEYS);

const bots = {};
const shieldRaised = Object.fromEntries(BOT_KEYS.map((k) => [k, false]));
const lastSwingAt = Object.fromEntries(BOT_KEYS.map((k) => [k, 0]));
const lastTarget = {};

let rconClient = null;
let policySocket = null;
let policyBuf = '';
let policyResolve = null;

let currentGear = 'default';
let chaseGuard = true;
let match = null;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const wrapPi = (a) => {
  let x = a;
  while (x > Math.PI) x -= 2 * Math.PI;
  while (x < -Math.PI) x += 2 * Math.PI;
  return x;
};

async function rcon(cmd) {
  if (!rconClient) {
    rconClient = new RconClient({
      host: RCON_HOST,
      port: RCON_PORT,
      password: RCON_PASSWORD,
      useSentinel: false,
      quietMs: 12,
    });
  }
  return rconClient.send(cmd);
}

async function say(msg) {
  try { await rcon(`say ${msg}`); } catch {}
}

function connectPolicy() {
  return new Promise((resolve, reject) => {
    const sock = net.createConnection({ host: POLICY_HOST, port: POLICY_PORT }, () => {
      policySocket = sock;
      resolve();
    });
    sock.setEncoding('utf8');
    sock.on('data', (chunk) => {
      policyBuf += chunk;
      let idx;
      while ((idx = policyBuf.indexOf('\n')) >= 0) {
        const line = policyBuf.slice(0, idx).trim();
        policyBuf = policyBuf.slice(idx + 1);
        if (line && policyResolve) {
          const fn = policyResolve;
          policyResolve = null;
          fn(JSON.parse(line));
        }
      }
    });
    sock.on('error', reject);
  });
}

function policyRequest(obj) {
  return new Promise((resolve, reject) => {
    if (!policySocket || policySocket.destroyed) {
      return reject(new Error('policy socket closed'));
    }
    policyResolve = resolve;
    policySocket.write(JSON.stringify(obj) + '\n');
  });
}

async function setupArena() {
  const x0 = ARENA_X;
  const z0 = ARENA_Z;
  const r = ARENA_R;
  await rcon(`forceload add ${x0 - r - 2} ${z0 - r - 2} ${x0 + r + 2} ${z0 + r + 2}`);
  await rcon(`fill ${x0 - r} ${ARENA_Y - 1} ${z0 - r} ${x0 + r} ${ARENA_Y - 1} ${z0 + r} minecraft:stone_bricks`);
  await rcon(`fill ${x0 - r} ${ARENA_Y} ${z0 - r} ${x0 + r} ${ARENA_Y + 6} ${z0 + r} minecraft:air`);
  await rcon(`fill ${x0 - r} ${ARENA_Y} ${z0 - r} ${x0 + r} ${ARENA_Y + 2} ${z0 - r} minecraft:polished_deepslate`);
  await rcon(`fill ${x0 - r} ${ARENA_Y} ${z0 + r} ${x0 + r} ${ARENA_Y + 2} ${z0 + r} minecraft:polished_deepslate`);
  await rcon(`fill ${x0 - r} ${ARENA_Y} ${z0 - r} ${x0 - r} ${ARENA_Y + 2} ${z0 + r} minecraft:polished_deepslate`);
  await rcon(`fill ${x0 + r} ${ARENA_Y} ${z0 - r} ${x0 + r} ${ARENA_Y + 2} ${z0 + r} minecraft:polished_deepslate`);
  for (const [lx, lz] of [[0, 0], [-6, -6], [6, -6], [-6, 6], [6, 6]]) {
    await rcon(`setblock ${x0 + lx} ${ARENA_Y - 1} ${z0 + lz} minecraft:sea_lantern`);
  }
  await rcon(`setworldspawn ${x0} ${ARENA_Y} ${z0}`);
  await rcon('time set midnight');
  await rcon('gamerule doDaylightCycle false');
  await rcon('gamerule doWeatherCycle false');
  await rcon('weather clear');
  await rcon('gamerule doMobSpawning false');
  await rcon('gamerule keepInventory true');
  await rcon('gamerule doImmediateRespawn true');

  // Scoreboard teams for clear Aqua (Team A) vs Red (Team B) visual distinction
  await rcon('team add TeamA "Team A"');
  await rcon('team modify TeamA color aqua');
  await rcon('team modify TeamA friendlyFire false');
  await rcon('team add TeamB "Team B"');
  await rcon('team modify TeamB color red');
  await rcon('team modify TeamB friendlyFire false');
}

function clearControls(key) {
  const bot = bots[key];
  shieldRaised[key] = false;
  if (!bot) return;
  for (const s of ['forward', 'back', 'left', 'right', 'jump', 'sprint']) {
    try { bot.setControlState(s, false); } catch {}
  }
  try { bot.deactivateItem(); } catch {}
}

async function parkBot(key) {
  clearControls(key);
  await rcon(`gamemode spectator ${key}`);
  await rcon(`tp ${key} ${ARENA_X} ${ARENA_Y + 10} ${ARENA_Z}`);
}

async function giveLoadout(username, gear = currentGear) {
  const presets = {
    bare:          { sword: null,              shield: false, armor: null,      healthBoost: 0 },
    sword:         { sword: 'iron_sword',      shield: false, armor: null,      healthBoost: 0 },
    iron_noshield: { sword: 'iron_sword',      shield: false, armor: 'iron',    healthBoost: 0 },
    default:       { sword: 'iron_sword',      shield: true,  armor: null,      healthBoost: 0 },
    iron:          { sword: 'iron_sword',      shield: true,  armor: 'iron',    healthBoost: 0 },
    diamond:       { sword: 'diamond_sword',   shield: true,  armor: 'diamond', healthBoost: 0 },
    tank:          { sword: null,              shield: true,  armor: 'diamond', healthBoost: 4 },
    glass_dps:     { sword: 'netherite_sword', shield: false, armor: null,      healthBoost: 0 },
  };
  const kit = presets[gear] ?? presets.default;
  await rcon(`gamemode survival ${username}`);
  await rcon(`clear ${username}`);
  if (kit.sword) {
    await rcon(`give ${username} minecraft:${kit.sword} 1`);
  }
  if (kit.shield) {
    await rcon(`item replace entity ${username} weapon.offhand with minecraft:shield 1`);
  }
  if (kit.armor) {
    for (const [slot, suffix] of [
      ['head', 'helmet'], ['chest', 'chestplate'], ['legs', 'leggings'], ['feet', 'boots'],
    ]) {
      await rcon(`item replace entity ${username} armor.${slot} with minecraft:${kit.armor}_${suffix} 1`);
    }
  }
  await rcon(`effect clear ${username}`);
  if (kit.healthBoost > 0) {
    await rcon(`effect give ${username} minecraft:health_boost 999 ${kit.healthBoost} true`);
  }
  await rcon(`effect give ${username} minecraft:instant_health 1 10 true`);
  await rcon(`effect give ${username} minecraft:saturation 1 10 true`);
}

async function clearMobs() {
  await rcon(`kill @e[tag=${MOB_TAG}]`);
  await rcon('kill @e[type=minecraft:item]');
  await rcon('kill @e[type=minecraft:arrow]');
}

async function spawnArenaMob(kind, x, z) {
  const spec = MOB_SPECS[kind] ?? MOB_SPECS.zombie;
  const nbt = `{Tags:["${MOB_TAG}","kind_${kind}"],PersistenceRequired:1b${spec.nbt ? ',' + spec.nbt : ''}}`;
  await rcon(`summon ${spec.mcType} ${x} ${ARENA_Y} ${z} ${nbt}`);
}

function getLivingEntitiesForBot(bot, teamA, teamB, viewerKey) {
  const selfPos = bot.entity?.position;
  if (!selfPos) return [];
  const viewerTeam = teamA.includes(viewerKey) ? 'A' : 'B';
  const myTeamNames = new Set(viewerTeam === 'A' ? teamA : teamB);
  const enemyNames = new Set(viewerTeam === 'A' ? teamB : teamA);

  const enemies = [];
  const allies = [];

  for (const ent of Object.values(bot.entities ?? {})) {
    if (!ent || ent === bot.entity || !ent.position) continue;
    const isPlayer = ent.type === 'player';
    const isMob = ent.type === 'hostile' || ent.type === 'mob';
    if (!isPlayer && !isMob) continue;

    let isAlly = false;
    let kind = 'player';
    if (isPlayer) {
      const uname = ent.username;
      if (!uname) continue;
      if (myTeamNames.has(uname)) isAlly = true;
      else if (enemyNames.has(uname)) isAlly = false;
      else continue;
      const pinfo = bot.players?.[uname];
      if (pinfo && pinfo.gamemode === 3) continue;
    } else {
      const rawName = String(ent.name ?? '').toLowerCase();
      if (!MOB_SPECS[rawName]) continue;
      kind = rawName;
      isAlly = (viewerTeam === 'B');
    }

    const dx = ent.position.x - selfPos.x;
    const dy = ent.position.y - selfPos.y;
    const dz = ent.position.z - selfPos.z;
    const dist = Math.hypot(dx, dy, dz);
    if (dist > 30) continue;

    const yaw = bot.entity.yaw ?? 0;
    const bearing = wrapPi(Math.atan2(-dx, -dz) - yaw);
    const vel = ent.velocity ?? { x: 0, y: 0, z: 0 };
    const hp = Number(ent.health ?? (isPlayer ? 20 : (MOB_SPECS[kind]?.maxHealth ?? 20)));

    const tierInt = (nm) => {
      const s = String(nm ?? '');
      if (s.includes('netherite')) return 5;
      if (s.includes('diamond')) return 4;
      if (s.includes('iron')) return 3;
      if (s.includes('stone') || s.includes('golden') || s.includes('chainmail')) return 2;
      if (s.includes('wooden') || s.includes('leather')) return 1;
      return 0;
    };
    let eqFields = { weaponTier: 0, armorTier: 0, shield: 0, bow: 0, potion: 0 };
    if (isPlayer) {
      const targetBot = bots[ent.username];
      const tSlots = targetBot?.inventory?.slots ?? [];
      const tHeld = targetBot?.heldItem?.name ?? '';
      const tOff = tSlots[45]?.name ?? '';
      eqFields = {
        weaponTier: tierInt(tHeld),
        armorTier: Math.max(0, ...[5, 6, 7, 8].map((i) => tierInt(tSlots[i]?.name ?? ''))),
        shield: String(tOff).includes('shield') || String(tHeld).includes('shield') ? 1 : 0,
        bow: /bow|crossbow/.test(tHeld) ? 1 : 0,
        potion: 0,
      };
    } else {
      eqFields = {
        weaponTier: (kind === 'vindicator' || kind === 'piglin_brute' || kind === 'wither_skeleton') ? 3 : 0,
        armorTier: 0,
        shield: 0,
        bow: (kind === 'skeleton' || kind === 'stray' || kind === 'pillager') ? 1 : 0,
        potion: kind === 'witch' ? 1 : 0,
      };
    }

    const allyPositions = [];
    for (const uname of myTeamNames) {
      if (uname === viewerKey) continue;
      const ab = bots[uname];
      if (ab?.entity?.position && (ab.health ?? 0) > 0) allyPositions.push(ab.entity.position);
    }
    const mobAggro = (!isPlayer && !isAlly)
      ? mobAggroOnViewer({
          mobPos: ent.position,
          mobYaw: ent.headYaw ?? ent.yaw ?? 0,
          mobVel: ent.velocity ?? null,
          viewerPos: selfPos,
          allyPositions,
        })
      : (isAlly ? 0 : 1);

    const rec = {
      id: ent.id,
      name: isPlayer ? ent.username : `${kind}_${ent.id}`,
      entity: ent,
      present: true,
      isPlayer,
      isAlly,
      isTarget: !isAlly,
      kind,
      distance: dist,
      dx, dy, dz,
      vx: vel.x ?? 0,
      vy: vel.y ?? 0,
      vz: vel.z ?? 0,
      health: hp,
      bearing,
      visible: true,
      threat: isAlly ? 0 : clamp(1 - dist / 16, 0, 1),
      ...eqFields,
      creeperFuse: kind === 'creeper' && dist < 3.0 ? 1 : 0,
      bowDrawn: 0,
      projectileNearby: 0,
      focusGroup: 0,
      aggroOnLearner: mobAggro,
      attackCooldown: 1.0,
    };
    if (isAlly) allies.push(rec);
    else enemies.push(rec);
  }

  enemies.sort((a, b) => a.distance - b.distance);
  allies.sort((a, b) => a.distance - b.distance);
  return [...enemies, ...allies].slice(0, 7);
}

function buildRaw40(bot, targetRec) {
  const out = new Array(40).fill(0);
  const pos = bot.entity?.position ?? { x: 0, y: ARENA_Y, z: 0 };
  const vel = bot.entity?.velocity ?? { x: 0, y: 0, z: 0 };
  const yaw = bot.entity?.yaw ?? 0;
  const fwd = { x: -Math.sin(yaw), z: -Math.cos(yaw) };
  const right = { x: Math.cos(yaw), z: -Math.sin(yaw) };

  out[0] = clamp((bot.health ?? 20) / 20, 0, 1);
  out[1] = clamp((bot.food ?? 20) / 20, 0, 1);
  out[2] = clamp((Date.now() - (lastSwingAt[bot.username] ?? 0)) / 625, 0, 1);
  out[3] = bot.entity?.onGround ? 1 : 0;
  out[4] = shieldRaised[bot.username] ? 1 : 0;
  out[5] = clamp((pos.x - ARENA_X) / ARENA_R, -1, 1);
  out[6] = clamp((pos.z - ARENA_Z) / ARENA_R, -1, 1);
  const wallDist = Math.min(
    ARENA_R - Math.abs(pos.x - ARENA_X),
    ARENA_R - Math.abs(pos.z - ARENA_Z),
  );
  out[7] = clamp(wallDist / ARENA_R, 0, 1);
  out[8] = clamp((vel.x * fwd.x + vel.z * fwd.z) / 0.4, -1, 1);
  out[9] = clamp((vel.x * right.x + vel.z * right.z) / 0.4, -1, 1);
  out[10] = clamp((vel.y ?? 0) / 0.5, -1, 1);
  out[23] = 1.0;

  if (targetRec) {
    out[11] = clamp(targetRec.distance / 16, 0, 1);
    out[12] = clamp(targetRec.bearing / Math.PI, -1, 1);
    out[13] = clamp(targetRec.dy / 4, -1, 1);
    out[14] = clamp((targetRec.health ?? 20) / 20, 0, 1);
    out[15] = clamp((targetRec.vx * fwd.x + targetRec.vz * fwd.z) / 0.6, -1, 1);
    out[16] = clamp((targetRec.vx * right.x + targetRec.vz * right.z) / 0.6, -1, 1);
    out[17] = clamp((targetRec.vy ?? 0) / 0.6, -1, 1);
    out[19] = (targetRec.entity?.position?.y ?? ARENA_Y) / 100;
    out[20] = Math.abs(targetRec.bearing) < 0.22 ? 1 : 0;
    out[22] = 1;
    out[38] = (targetRec.entity?.height ?? 1.8) / 2;
    out[39] = Math.abs(targetRec.bearing) < 0.35 ? 1 : 0;
  }
  return out;
}

async function applyBotAction(key, act, slotEntities) {
  const bot = bots[key];
  if (!bot || !bot.entity) return;
  const [targetIdx, fwd, strafe, atk, shld, jmp, spr] = act;
  let targetRec = null;
  if (targetIdx >= 1 && targetIdx <= slotEntities.length) {
    const cand = slotEntities[targetIdx - 1];
    if (cand && !cand.isAlly) targetRec = cand;
  }
  if (!targetRec) targetRec = slotEntities.find((e) => !e.isAlly) ?? null;

  if (targetRec?.entity?.position) {
    const tp = targetRec.entity.position.offset(0, (targetRec.entity.height ?? 1.8) * 0.72, 0);
    try { await bot.lookAt(tp, true); } catch {}
    lastTarget[key] = targetRec.name;
  }

  const wantShield = shld === 1;
  if (wantShield && !shieldRaised[key]) {
    try { bot.activateItem(true); shieldRaised[key] = true; } catch {}
  } else if (!wantShield && shieldRaised[key]) {
    try { bot.deactivateItem(); shieldRaised[key] = false; } catch {}
  }

  bot.setControlState('forward', fwd === 1);
  bot.setControlState('back', fwd === 2);
  bot.setControlState('left', strafe === 1);
  bot.setControlState('right', strafe === 2);
  bot.setControlState('jump', jmp === 1);
  bot.setControlState('sprint', spr === 1 && fwd === 1 && !wantShield);

  if (atk === 1 && targetRec?.entity && targetRec.distance <= 3.6) {
    const now = Date.now();
    if (now - (lastSwingAt[key] ?? 0) >= 550) {
      if (shieldRaised[key]) {
        try { bot.deactivateItem(); shieldRaised[key] = false; } catch {}
      }
      try {
        bot.attack(targetRec.entity);
        lastSwingAt[key] = now;
      } catch {}
    }
  }
}

/** Scripted opponent bot matching training/eval standard (1000ms) or aggressive (700ms). */
async function applyScriptedAct(key, behavior, slotEntities) {
  const bot = bots[key];
  if (!bot || !bot.entity) return;
  const targetRec = slotEntities.find((e) => !e.isAlly) ?? null;
  if (!targetRec?.entity?.position) {
    clearControls(key);
    return;
  }
  const tp = targetRec.entity.position.offset(0, (targetRec.entity.height ?? 1.8) * 0.72, 0);
  try { await bot.lookAt(tp, true); } catch {}
  const d = targetRec.distance;
  bot.setControlState('forward', d > 2.2);
  bot.setControlState('back', d < 1.6);
  bot.setControlState('sprint', d > 3.2);
  bot.setControlState('jump', behavior === 'aggressive' && d <= 3.4 && bot.entity.onGround && Math.random() < 0.25);
  bot.setControlState('left', false);
  bot.setControlState('right', false);

  const cdMs = behavior === 'aggressive' ? 700 : 1000;
  const now = Date.now();
  if (d <= 3.2 && now - (lastSwingAt[key] ?? 0) >= cdMs) {
    try {
      bot.attack(targetRec.entity);
      lastSwingAt[key] = now;
    } catch {}
  }
}

async function stopMatch(announce = true) {
  if (match?.tickTimer) clearInterval(match.tickTimer);
  match = null;
  for (const k of BOT_KEYS) await parkBot(k);
  await clearMobs();
  if (announce) {
    await say('[Arena] 回合结束！输入 !1v1 / !1v2 / !2v2 / !2v3 / !fight <A人数> <对手...> 开启下一局');
  }
}

/**
 * Start a spectator match:
 *   aCount: 1..4 (all controlled by Shared-Role-v1)
 *   opponents: array of tokens, each one of: 'ai', 'script', 'agg', or a MOB_SPECS key
 */
async function startSpectatorMatch(aCount, opponents, spectatorName, perBotGear = null) {
  await stopMatch(false);
  const aSz = clamp(Number(aCount) || 1, 1, 4);
  const teamA = A_KEYS.slice(0, aSz);
  const teamB = [];
  const bControllers = {}; // key -> 'ai' | 'script' | 'agg'
  const mobList = [];

  for (const tok of opponents) {
    if (tok === 'ai' || tok === 'script' || tok === 'agg') {
      if (teamB.length < 4) {
        const bk = B_KEYS[teamB.length];
        teamB.push(bk);
        bControllers[bk] = tok;
      }
    } else if (MOB_SPECS[tok]) {
      mobList.push(tok);
    } else {
      await say(`[Arena] 未知对手类型: ${tok}（支持 ai / script / agg / ${Object.keys(MOB_SPECS).slice(0, 10).join(' / ')} ...）`);
      return;
    }
  }
  if (teamB.length === 0 && mobList.length === 0) {
    await say('[Arena] 请至少指定 1 个对手！例如: !fight 2 script zombie skeleton');
    return;
  }

  const aiBots = [
    ...teamA,
    ...teamB.filter((k) => bControllers[k] === 'ai'),
  ];
  const scriptedBots = teamB.filter((k) => bControllers[k] !== 'ai');
  const activeBots = [...teamA, ...teamB];

  await clearMobs();
  await policyRequest({ cmd: 'reset', bots: aiBots });

  for (let i = 0; i < teamA.length; i++) {
    const z = (i - (teamA.length - 1) / 2) * 1.8;
    const gearForBot = perBotGear?.[teamA[i]] ?? currentGear;
    await giveLoadout(teamA[i], gearForBot);
    await rcon(`team join TeamA ${teamA[i]}`);
    await rcon(`tp ${teamA[i]} ${ARENA_X - 4.5} ${ARENA_Y} ${z} -90 0`);
  }
  for (let i = 0; i < teamB.length; i++) {
    const z = (i - (teamB.length - 1) / 2) * 1.8;
    const gearForBot = perBotGear?.[teamB[i]] ?? currentGear;
    await giveLoadout(teamB[i], gearForBot);
    await rcon(`team join TeamB ${teamB[i]}`);
    await rcon(`tp ${teamB[i]} ${ARENA_X + 4.5} ${ARENA_Y} ${z} 90 0`);
  }
  for (let i = 0; i < mobList.length; i++) {
    const z = (i - (mobList.length - 1) / 2) * 2.0;
    await spawnArenaMob(mobList[i], ARENA_X + 5.5, z);
  }

  if (spectatorName) {
    await rcon(`gamemode spectator ${spectatorName}`);
  }

  await sleep(250);
  for (const k of activeBots) {
    const b = bots[k];
    const sword = b?.inventory?.items().find((it) => it.name.includes('sword'));
    if (sword) { try { await b.equip(sword, 'hand'); } catch {} }
  }

  const oppDesc = opponents.join(' + ');
  const gearDesc = perBotGear
    ? Object.entries(perBotGear).map(([k, v]) => `${k.replace('Arena', '')}=${v}`).join(' ')
    : currentGear;
  await say(`[Arena] 开战！青方(模型x${aSz}) vs 红方(${oppDesc}) | 装备=${gearDesc} | 追击保护=${chaseGuard ? '开' : '关'}`);

  const dead = new Set();
  const botStats = Object.fromEntries(
    aiBots.map((k) => [k, { steps: 0, shld: 0, atk: 0, bck: 0, strf: 0, role0Sum: 0 }]),
  );
  const startAt = Date.now();
  let stepping = false;
  const state = {
    teamA, teamB, bControllers, mobList, aiBots, scriptedBots, activeBots, dead, botStats, startAt, tickTimer: null,
  };
  match = state;

  const announceRoleStats = async () => {
    const parts = teamA.map((k) => {
      const s = botStats[k];
      if (!s || s.steps === 0) return `${k}:0步`;
      const pct = (n) => `${Math.round((n / s.steps) * 100)}%`;
      const r0 = (s.role0Sum / s.steps).toFixed(2);
      return `${k}(shld=${pct(s.shld)},bck=${pct(s.bck)},strf=${pct(s.strf)},r0=${r0})`;
    });
    await say(`[RoleStats] ${parts.join(' | ')}`);
  };

  state.tickTimer = setInterval(async () => {
    if (stepping || match !== state) return;
    stepping = true;
    try {
      for (const k of activeBots) {
        const b = bots[k];
        if (!b || !b.entity || (b.health ?? 20) <= 0) {
          if (!dead.has(k)) {
            dead.add(k);
            clearControls(k);
            await parkBot(k);
          }
        }
      }

      const aliveA = teamA.filter((n) => !dead.has(n));
      const aliveBPlayers = teamB.filter((n) => !dead.has(n));
      const probeBot = bots[aliveA[0] ?? aliveBPlayers[0] ?? BOT_KEYS[0]];
      let aliveMobs = 0;
      if (mobList.length > 0 && probeBot) {
        for (const ent of Object.values(probeBot.entities ?? {})) {
          if ((ent.type === 'hostile' || ent.type === 'mob') && MOB_SPECS[String(ent.name ?? '').toLowerCase()]) {
            if (ent.position && ent.position.distanceTo({ x: ARENA_X, y: ARENA_Y, z: ARENA_Z }) < 24) {
              aliveMobs += 1;
            }
          }
        }
      }

      const mobCheckReady = (Date.now() - startAt) > 1500;
      const elapsed = ((Date.now() - startAt) / 1000).toFixed(1);
      if (aliveA.length === 0) {
        await say(`[Arena] 红方(${oppDesc}) 获胜！耗时 ${elapsed}s | 红方剩余: 玩家${aliveBPlayers.length} + 怪${aliveMobs}`);
        await announceRoleStats();
        await stopMatch(true);
        return;
      }
      if (aliveBPlayers.length === 0 && (mobList.length === 0 || (mobCheckReady && aliveMobs === 0))) {
        const hpStr = aliveA.map((k) => `${k}:${Math.round(bots[k]?.health ?? 0)}HP`).join(' ');
        await say(`[Arena] 青方(模型x${aSz}) 获胜！耗时 ${elapsed}s | 存活: ${hpStr}`);
        await announceRoleStats();
        await stopMatch(true);
        return;
      }

      // Compute observations for all living bots
      const slotsByBot = {};
      for (const k of activeBots) {
        if (dead.has(k)) continue;
        slotsByBot[k] = getLivingEntitiesForBot(bots[k], teamA, teamB, k);
      }

      // 1. Batched neural inference for all living AI bots
      const livingAi = aiBots.filter((k) => !dead.has(k));
      if (livingAi.length > 0) {
        const reqBots = {};
        for (const k of livingAi) {
          const b = bots[k];
          const slots = slotsByBot[k] ?? [];
          const primary = slots.find((e) => !e.isAlly) ?? null;
          const invSlots = b?.inventory?.slots ?? [];
          const offhand = invSlots[45]?.name ?? '';
          const held = b?.heldItem?.name ?? '';
          const hasShield = String(offhand).includes('shield') || String(held).includes('shield') ? 1 : 0;
          const tierOf = (nm) => {
            const s = String(nm ?? '');
            if (s.includes('netherite')) return 1.0;
            if (s.includes('diamond')) return 0.8;
            if (s.includes('iron')) return 0.6;
            if (s.includes('stone') || s.includes('golden') || s.includes('chainmail')) return 0.4;
            if (s.includes('wooden') || s.includes('leather')) return 0.2;
            return 0.0;
          };
          const wTier = tierOf(held);
          const aTier = Math.max(0, ...[5, 6, 7, 8].map((idx) => tierOf(invSlots[idx]?.name ?? '')));
          const cd = clamp((Date.now() - (lastSwingAt[k] ?? 0)) / 625, 0, 1);
          reqBots[k] = {
            raw: buildRaw40(b, primary),
            entities: slots.map(({ entity, ...rest }) => rest),
            selfYaw: b.entity?.yaw ?? 0,
            selfEquip: [hasShield, wTier, aTier, cd],
          };
        }
        const resp = await policyRequest({ cmd: 'act', bots: reqBots, chaseGuard });
        if (resp?.ok && resp.actions) {
          for (const k of livingAi) {
            const act = resp.actions[k];
            const st = botStats[k];
            if (act && st) {
              st.steps += 1;
              if (act[4] === 1) st.shld += 1;
              if (act[3] === 1) st.atk += 1;
              if (act[1] === 2) st.bck += 1;
              if (act[2] !== 0) st.strf += 1;
              if (Array.isArray(resp.roles?.[k])) st.role0Sum += Number(resp.roles[k][0] ?? 0.5);
            }
          }
          await Promise.all(
            livingAi.map((k) =>
              resp.actions[k] ? applyBotAction(k, resp.actions[k], slotsByBot[k] ?? []) : Promise.resolve(),
            ),
          );
        }
      }

      // 2. Scripted opponents
      const livingScripted = scriptedBots.filter((k) => !dead.has(k));
      if (livingScripted.length > 0) {
        await Promise.all(
          livingScripted.map((k) =>
            applyScriptedAct(k, bControllers[k] === 'agg' ? 'aggressive' : 'standard', slotsByBot[k] ?? []),
          ),
        );
      }
    } catch (err) {
      console.error('tick error:', err.message);
    } finally {
      stepping = false;
    }
  }, 100);
}

function spawnBot(key) {
  return new Promise((resolve, reject) => {
    const bot = mineflayer.createBot({
      host: MC_HOST,
      port: MC_PORT,
      username: key,
      version: '1.21.6',
      auth: 'offline',
      checkTimeoutInterval: 120000,
    });
    bot.once('spawn', () => {
      bots[key] = bot;
      resolve(bot);
    });
    bot.on('death', () => {
      if (match && !match.dead.has(key)) {
        match.dead.add(key);
        clearControls(key);
      }
    });
    bot.on('error', (e) => console.error(`[${key}] error:`, e.message));
    bot.once('kicked', (r) => reject(new Error(`${key} kicked: ${r}`)));
  });
}

async function showHelp() {
  await say('[Arena] 快捷对局(青方模型 vs 红方标准脚本): !1v1 | !1v2 | !2v2 | !2v3 | !3v3 | !4v4');
  await say('[Arena] 角色分工展示: !role [hoglin/vindicator/piglin_brute/ravager] | !role swap <怪> | !rolepvp [sword/default/iron/mirror]');
  await say('[Arena] 自由混搭: !fight <青方人数1-4> <红方列表> (可选: ai/script/agg/zombie/skeleton/piglin_brute/ravager/hoglin/vindicator...)');
  await say('[Arena] 设置: !gear bare/sword/iron_noshield/default/iron/diamond | !chase on/off | !stop');
}

async function handleChat(username, rawMsg) {
  if (BOT_SET.has(username)) return;
  const msg = rawMsg.trim();
  if (!msg.startsWith('!')) return;
  const parts = msg.slice(1).trim().toLowerCase().split(/\s+/);
  const cmd = parts[0];

  if (cmd === 'help') {
    await showHelp();
  } else if (cmd === 'stop') {
    await stopMatch(true);
  } else if (cmd === 'gear') {
    const g = parts[1];
    if (['bare', 'sword', 'iron_noshield', 'default', 'iron', 'diamond'].includes(g)) {
      currentGear = g;
      await say(`[Arena] 装备已切换为: ${currentGear}`);
    } else {
      await say('[Arena] 可选装备: !gear bare | sword | iron_noshield | default | iron | diamond');
    }
  } else if (cmd === 'chase') {
    chaseGuard = parts[1] !== 'off';
    await say(`[Arena] 远距离追击自动放盾保护: ${chaseGuard ? '开' : '关'}`);
  } else if (cmd === 'role') {
    const isSwap = parts[1] === 'swap';
    const opps = isSwap ? parts.slice(2) : parts.slice(1);
    const targetOpps = opps.length > 0 ? opps : ['ravager'];
    await startSpectatorMatch(2, targetOpps, username, isSwap
      ? { ArenaA1: 'glass_dps', ArenaA2: 'tank' }
      : { ArenaA1: 'tank', ArenaA2: 'glass_dps' });
  } else if (cmd === 'rolepvp') {
    const isSwap = parts[1] === 'swap';
    const mode = (isSwap ? parts[2] : parts[1]) ?? 'default';
    const aMap = isSwap
      ? { ArenaA1: 'glass_dps', ArenaA2: 'tank' }
      : { ArenaA1: 'tank', ArenaA2: 'glass_dps' };
    if (mode === 'mirror') {
      await startSpectatorMatch(2, ['ai', 'ai'], username, {
        ...aMap,
        ArenaB1: 'tank',
        ArenaB2: 'glass_dps',
      });
    } else {
      const oppGear = ['bare', 'sword', 'iron_noshield', 'default', 'iron', 'diamond'].includes(mode) ? mode : 'default';
      const oppCtrl = parts.includes('ai') ? 'ai' : 'script';
      await startSpectatorMatch(2, [oppCtrl, oppCtrl], username, {
        ...aMap,
        ArenaB1: oppGear,
        ArenaB2: oppGear,
      });
    }
  } else if (cmd === 'fight') {
    const aCount = Number(parts[1]);
    const opps = parts.slice(2);
    if (!Number.isInteger(aCount) || aCount < 1 || aCount > 4 || opps.length === 0) {
      await say('[Arena] 用法: !fight <青方人数1-4> <对手1> [对手2 ...] 例如: !fight 2 script zombie skeleton');
      return;
    }
    await startSpectatorMatch(aCount, opps, username);
  } else if (/^([1-4])v([1-4])$/.test(cmd)) {
    const [, aStr, bStr] = cmd.match(/^([1-4])v([1-4])$/);
    const oppType = parts[1] ?? 'script'; // optional: e.g. "!2v2 ai" or "!2v3 agg" or "!1v2 zombie"
    const opps = Array.from({ length: Number(bStr) }, () => oppType);
    await startSpectatorMatch(Number(aStr), opps, username);
  } else {
    await say(`[Arena] 未知指令 !${cmd}，输入 !help 查看全部指令`);
  }
}

async function main() {
  await connectPolicy();
  await setupArena();
  for (const k of BOT_KEYS) {
    await spawnBot(k);
    await parkBot(k);
    await sleep(200);
  }

  const hostBot = bots[BOT_KEYS[0]];
  hostBot.on('chat', (username, message) => {
    handleChat(username, message).catch((e) => console.error('chat error:', e));
  });
  hostBot.on('playerJoined', async (player) => {
    const uname = player?.username;
    if (!uname || BOT_SET.has(uname)) return;
    await sleep(600);
    await rcon(`gamemode spectator ${uname}`);
    await rcon(`tp ${uname} ${ARENA_X} ${ARENA_Y + 7} ${ARENA_Z - 9} 0 38`);
    await say(`欢迎 ${uname} 进入 Shared-Role-v1 旁观斗兽场！(已为你切换旁观视角)`);
    await showHelp();
  });

  console.log(`SPECTATOR ARENA READY mc=${MC_HOST}:${MC_PORT} policy=${POLICY_HOST}:${POLICY_PORT} bots=${BOT_KEYS.length}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
