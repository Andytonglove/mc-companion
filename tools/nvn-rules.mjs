/**
 * Pure rules for the dynamic-roster NvN bridge (`tools/nvn-bridge.mjs`).
 *
 * One arena holds 1..4 bots per team (1v1 .. 4v4).  Team A's first bot is the
 * learner (`A1`); every other bot is scripted.  A `frozen` controller is
 * accepted as a config value but currently runs the scripted policy until
 * checkpoint controllers land.
 *
 * Target slots are fixed for the whole episode, at most seven:
 *   all other roster bots, enemies first, then allies, then padding.
 *   A1 in 2v3 -> [B1, B2, B3, A2, pad, pad, pad].
 * A dead bot keeps its slot as ``present: false`` (no index shift) and is
 * masked; an ally stays present (``isAlly``) but is target-masked as well.
 * That is why the target head is ``MAX_ENTITIES + 1`` wide: index 0 means
 * "no target".
 *
 * Reset options accept either sizes or an explicit roster:
 *   { sizes: { A: 2, B: 3 } }
 *   { teams: { A: ['A1', 'A2'], B: [{ id: 'B1' }, { id: 'B2' }] } }
 */

export const MAX_ENTITIES = 7;
export const MAX_TEAM_SIZE = 4;
/** Target head: 0 = no target, 1..7 = entity slots. */
export const TARGET_NVEC = MAX_ENTITIES + 1;
/** 8-head target-lock action: target, forward, strafe, attack, shield, jump, sprint, use. */
export const ACTION_NVEC = [TARGET_NVEC, 3, 3, 2, 2, 2, 2, 3];
export const DEFAULT_SIZES = Object.freeze({ A: 2, B: 2 });
export const CONTROLLERS = Object.freeze(['learner', 'scripted', 'frozen', 'mob']);
export const SUPPORTED_MOB_KINDS = Object.freeze([
  'zombie', 'skeleton', 'creeper', 'spider',
  'husk', 'stray', 'drowned', 'witch', 'pillager', 'vindicator',
  'enderman', 'blaze', 'wither_skeleton', 'zombified_piglin',
  'ravager', 'piglin_brute', 'hoglin',
]);
export const LEARNER_ID = 'A1';

const ENTITY_ID = /^([AB])([1-4])$/;

function normalizeKind(rawKind) {
  const kind = String(rawKind ?? 'player').trim().toLowerCase().replace(/^minecraft:/, '');
  if (kind === 'player' || SUPPORTED_MOB_KINDS.includes(kind)) return kind;
  throw new Error(`unsupported entity kind: ${JSON.stringify(rawKind)}`);
}

function sizeEntries(letter, count, bMobs = []) {
  const mobs = letter === 'B' && Array.isArray(bMobs)
    ? bMobs.map((m) => normalizeKind(m)).filter((k) => k !== 'player')
    : [];
  const n = Number(count);
  const minCount = letter === 'B' && mobs.length > 0 ? 0 : 1;
  if (!Number.isInteger(n) || n < minCount || n > MAX_TEAM_SIZE) {
    throw new Error(`team ${letter} size must be an integer in ${minCount}..${MAX_TEAM_SIZE}, got ${String(count)}`);
  }
  const total = n + mobs.length;
  if (total < 1 || total > MAX_TEAM_SIZE) {
    throw new Error(`team ${letter} total size (players + mobs) must be in 1..${MAX_TEAM_SIZE}, got ${total}`);
  }
  const entries = [];
  for (let index = 1; index <= n; index += 1) {
    entries.push({
      id: `${letter}${index}`,
      controller: letter === 'A' && index === 1 ? 'learner' : 'scripted',
      kind: 'player',
    });
  }
  mobs.forEach((kind, offset) => {
    entries.push({
      id: `${letter}${n + offset + 1}`,
      controller: 'mob',
      kind,
    });
  });
  return entries;
}

function explicitEntries(letter, team) {
  if (!Array.isArray(team)) throw new Error(`team ${letter} must be an array`);
  if (team.length < 1 || team.length > MAX_TEAM_SIZE) {
    throw new Error(`team ${letter} must have 1..${MAX_TEAM_SIZE} bots, got ${team.length}`);
  }
  return team.map((raw) => {
    const entry = typeof raw === 'string' ? { id: raw } : (raw ?? {});
    const id = String(entry.id ?? '');
    const match = ENTITY_ID.exec(id);
    if (!match || match[1] !== letter) {
      throw new Error(`invalid ${letter}-team bot id: ${JSON.stringify(entry.id)}`);
    }
    const kind = normalizeKind(entry.kind ?? 'player');
    if (letter === 'A' && kind !== 'player') {
      throw new Error(`team A only supports player entities (got ${kind} for ${id})`);
    }
    const defaultController = kind !== 'player'
      ? 'mob'
      : (letter === 'A' && id === LEARNER_ID ? 'learner' : 'scripted');
    const controller = String(entry.controller ?? defaultController);
    if (!CONTROLLERS.includes(controller)) {
      throw new Error(`unknown controller for ${id}: ${controller}`);
    }
    if (kind !== 'player' && controller !== 'mob') {
      throw new Error(`mob ${id} (${kind}) must use controller "mob", got ${controller}`);
    }
    if (kind === 'player' && controller === 'mob') {
      throw new Error(`player ${id} cannot use controller "mob"`);
    }
    return { id, controller, kind };
  });
}

/**
 * Build the canonical roster from reset options.
 *
 * Supports pure-player rosters (``sizes`` / ``teams``) and mixed player+mob
 * rosters via either ``options.bMobs`` (e.g. ``{ sizes: { A: 2, B: 1 },
 * bMobs: ['zombie'] }``) or explicit ``teams.B`` entries with ``kind``.
 *
 * @returns {{A: string[], B: string[], learner: string, controllers: Record<string,string>, kinds: Record<string,string>, sizes: {A:number,B:number}}}
 */
export function normalizeRoster(options = {}) {
  let entries;
  if (options.teams != null) {
    if (typeof options.teams !== 'object') throw new Error('teams must be an object with A/B arrays');
    entries = {
      A: explicitEntries('A', options.teams.A),
      B: explicitEntries('B', options.teams.B),
    };
  } else {
    const sizes = options.sizes ?? DEFAULT_SIZES;
    if (typeof sizes !== 'object') throw new Error('sizes must be an object like { A: 2, B: 2 }');
    const bMobs = Array.isArray(options.bMobs) ? options.bMobs : [];
    const defaultB = bMobs.length > 0 ? 0 : DEFAULT_SIZES.B;
    entries = {
      A: sizeEntries('A', sizes.A ?? DEFAULT_SIZES.A),
      B: sizeEntries('B', sizes.B ?? defaultB, bMobs),
    };
  }

  const all = [...entries.A, ...entries.B];
  const seen = new Set();
  for (const { id } of all) {
    if (seen.has(id)) throw new Error(`duplicate bot id: ${id}`);
    seen.add(id);
  }
  if (entries.A[0]?.id !== LEARNER_ID) {
    throw new Error(`team A must start with the learner ${LEARNER_ID}`);
  }

  const requestedControllers = options.controllers ?? {};
  for (const entry of all) {
    if (requestedControllers[entry.id] != null && entry.kind === 'player') {
      entry.controller = requestedControllers[entry.id];
    }
  }
  const controllers = {};
  const kinds = {};
  for (const { id, controller, kind } of all) {
    // Any player bot (A1..A4, B1..B4) may be a learner for full NvN multi-agent training/eval.
    if (controller === 'learner' && kind !== 'player') {
      throw new Error(`mob ${id} (${kind}) cannot be a learner`);
    }
    controllers[id] = controller;
    kinds[id] = kind;
  }

  return {
    A: entries.A.map((entry) => entry.id),
    B: entries.B.map((entry) => entry.id),
    learner: LEARNER_ID,
    controllers,
    kinds,
    sizes: { A: entries.A.length, B: entries.B.length },
  };
}

export function isMobId(roster, id) {
  return Boolean(roster?.kinds?.[id] && roster.kinds[id] !== 'player');
}

export function mobIdsOf(roster) {
  return rosterBots(roster).filter((id) => isMobId(roster, id));
}

export function playerIdsOf(roster) {
  return rosterBots(roster).filter((id) => !isMobId(roster, id));
}

export function rosterBots(roster) {
  return [...roster.A, ...roster.B];
}

export function teamOf(roster, id) {
  if (roster.A.includes(id)) return 'A';
  if (roster.B.includes(id)) return 'B';
  throw new Error(`bot ${id} is not in the roster`);
}

export function enemiesOf(roster, id) {
  return teamOf(roster, id) === 'A' ? [...roster.B] : [...roster.A];
}

export function alliesOf(roster, id) {
  const team = teamOf(roster, id) === 'A' ? roster.A : roster.B;
  return team.filter((name) => name !== id);
}

/**
 * Fixed entity slots for one bot: enemies in roster order, then allies,
 * truncated to ``MAX_ENTITIES`` (a 4v4 leaves at most six).
 */
export function slotsFor(roster, id) {
  return [...enemiesOf(roster, id), ...alliesOf(roster, id)].slice(0, MAX_ENTITIES);
}

/** Target head index -> bot id (0 = no target). Out-of-range -> null. */
export function targetNameForSlot(roster, id, slot) {
  const index = Number(slot);
  if (!Number.isInteger(index) || index <= 0 || index > MAX_ENTITIES) return null;
  return slotsFor(roster, id)[index - 1] ?? null;
}

/** 1-based target slot of `name` in `id`'s slot list; 0 when not present. */
export function slotForName(roster, id, name) {
  const index = slotsFor(roster, id).indexOf(name);
  return index < 0 ? 0 : index + 1;
}

export function isAllyOf(roster, id, other) {
  return teamOf(roster, id) === teamOf(roster, other);
}

/**
 * (MAX_ENTITIES + 1)-wide target mask: no-target is always legal; a slot is
 * legal only when that bot is alive and is NOT an ally.  Padding is 0.
 * `alive` maps bot id -> bool (ids missing from the map count as dead).
 */
export function targetMaskFor(roster, id, alive) {
  const mask = new Array(TARGET_NVEC).fill(0);
  mask[0] = 1;
  const myTeam = teamOf(roster, id);
  slotsFor(roster, id).forEach((name, index) => {
    if (!alive?.[name]) return;
    if (teamOf(roster, name) === myTeam) return;
    mask[index + 1] = 1;
  });
  return mask;
}

export function teamWiped(roster, alive, team) {
  return roster[team].every((name) => !alive?.[name]);
}

/**
 * Dense team reward, same scale as the 2v2 target bridge:
 * damage to enemies - 0.6 * team damage taken - 0.01, +10 win, -5 loss.
 */
export function cooperationReward({
  learner = 'A1', ally = 'A2', lastTarget = {}, damage = {}, before = {}, after = {},
} = {}) {
  const t1 = lastTarget[learner];
  const t2 = lastTarget[ally];
  const dmg1 = t1 ? Number(damage[t1] ?? 0) : 0;
  const dmg2 = t2 ? Number(damage[t2] ?? 0) : 0;
  let reward = 0;
  // focus fire: both A bots hit the same target.
  if (t1 && t1 === t2 && dmg1 > 0) reward += 0.4;
  // peel: ally is low and learner hits the enemy targeting the ally.
  const allyHp = Number(after[ally] ?? before[ally] ?? 20);
  if (allyHp < 8 && t1 && lastTarget[t1] === ally && dmg1 > 0) reward += 0.3;
  // rescue: learner is low and ally hits the enemy targeting the learner.
  const learnerHp = Number(after[learner] ?? before[learner] ?? 20);
  if (learnerHp < 8 && t2 && lastTarget[t2] === learner && dmg2 > 0) reward += 0.2;
  return reward;
}

export function teamReward({ damageEnemies = 0, damageSelf = 0, damageAlly = 0, won = false, lost = false, cooperation = 0 } = {}) {
  let reward = Number(damageEnemies) - 0.6 * (Number(damageSelf) + Number(damageAlly)) - 0.01 + Number(cooperation);
  if (won) reward += 10;
  if (lost) reward -= 5;
  return reward;
}

/**
 * Viewer-relative focus and aggro features for one entity slot.
 *
 * Unlike the earlier A1-hardcoded helper, this is symmetric across A1/A2/B1/B2:
 * `focusGroup` marks whether a teammate of `viewer` targets `target` (or
 * whether an ally slot has an active target), and `aggroOnLearner` marks
 * whether `target` (an enemy of `viewer`) is currently targeting `viewer`.
 */
export function entityFocusStats({
  roster,
  viewer,
  target,
  lastTarget = {},
  activeKeys = null,
  attackCooldown = 1,
} = {}) {
  if (!roster || !viewer || !target) {
    return { focusGroup: 0, aggroOnLearner: 0, attackCooldown: 1 };
  }
  const myTeam = teamOf(roster, viewer);
  const isAlly = teamOf(roster, target) === myTeam;
  const keys = activeKeys ?? rosterBots(roster);
  const allyFocus = keys.some(
    (key) => key !== viewer && teamOf(roster, key) === myTeam && lastTarget[key] === target,
  );
  return {
    focusGroup: isAlly ? (lastTarget[target] === undefined ? 0 : 1) : (allyFocus ? 1 : 0),
    aggroOnLearner: isAlly ? 0 : (lastTarget[target] === viewer ? 1 : 0),
    attackCooldown: Math.max(0, Math.min(1, Number(attackCooldown) || 0)),
  };
}

/**
 * Pure observable mob aggro estimation from mob heading, velocity, and proximity.
 *
 * Returns `1` when `viewerPos` appears to be the mob's active aggro target
 * compared to living `allyPositions`, and `0` when the mob is facing/chasing
 * an ally instead.  Uses only client-visible geometry (zero server internals).
 */
export function mobAggroOnViewer({
  mobPos,
  mobYaw = 0,
  mobVel = null,
  viewerPos,
  allyPositions = [],
} = {}) {
  if (!mobPos || !viewerPos) return 1;
  const allies = (allyPositions ?? []).filter(Boolean);
  if (allies.length === 0) return 1;

  const fwdX = -Math.sin(Number(mobYaw) || 0);
  const fwdZ = -Math.cos(Number(mobYaw) || 0);
  const vx = Number(mobVel?.x ?? 0);
  const vz = Number(mobVel?.z ?? 0);
  const vMag = Math.hypot(vx, vz);

  const scorePos = (pos) => {
    const dx = Number(pos.x) - Number(mobPos.x);
    const dz = Number(pos.z) - Number(mobPos.z);
    const d = Math.hypot(dx, dz);
    const inv = d > 1e-4 ? 1 / d : 0;
    const ux = dx * inv;
    const uz = dz * inv;
    const faceAlign = d > 1e-4 ? (fwdX * ux + fwdZ * uz) : 1;
    const velAlign = (vMag > 0.04 && d > 1e-4) ? ((vx / vMag) * ux + (vz / vMag) * uz) : faceAlign;
    return 1.6 * faceAlign + 1.0 * velAlign - 0.25 * d;
  };

  const myScore = scorePos(viewerPos);
  let bestAllyScore = -Infinity;
  for (const ap of allies) {
    const s = scorePos(ap);
    if (s > bestAllyScore) bestAllyScore = s;
  }
  return myScore >= bestAllyScore - 0.12 ? 1 : 0;
}

/**
 * Attribute observed per-victim health drops to attackers without inserting
 * extra per-bot simulation ticks.
 *
 * Drops on `victim` are split evenly across opposing-team bots that issued a
 * legal attack on `victim` in this step; if none directly matched (e.g. a
 * 1-tick delayed hit), credit falls back to opposing bots that swung this step.
 */
export function attributeDamage({ roster, drops = {}, attackIssued = {}, attackTarget = {} } = {}) {
  const bots = rosterBots(roster);
  const dealt = Object.fromEntries(bots.map((key) => [key, 0]));
  for (const victim of bots) {
    const drop = Number(drops[victim] ?? 0);
    if (!(drop > 0)) continue;
    const opposingTeam = teamOf(roster, victim) === 'A' ? 'B' : 'A';
    const enemies = roster[opposingTeam] ?? [];
    const direct = enemies.filter((key) => Boolean(attackIssued[key]) && attackTarget[key] === victim);
    const credit = direct.length > 0
      ? direct
      : enemies.filter((key) => Boolean(attackIssued[key]));
    if (credit.length === 0) continue;
    const share = drop / credit.length;
    for (const key of credit) dealt[key] += share;
  }
  return dealt;
}

/** Resolve gear preset for a bot (`botGear[key]` override -> `aGear` / `bGear` -> `'default'`). */
export function resolveGear(roster, key, options = {}) {
  if (options.botGear && typeof options.botGear === 'object' && options.botGear[key]) {
    return String(options.botGear[key]);
  }
  const team = teamOf(roster, key);
  return team === 'B' ? (options.bGear ?? 'default') : (options.aGear ?? 'default');
}

/**
 * Virtual-tick attack cooldown for scripted bots (load-independent).
 *
 * Replaces wall-clock `Date.now()` throttling, which caused scripted bots to
 * swing slower on a fast single shard than under 4-shard CPU load.
 */
export function scriptedCooldownTicks(behavior = 'standard', defaultTicks = 20) {
  if (behavior === 'aggressive') return 14;
  return Math.max(13, Number(defaultTicks) || 20);
}

/**
 * Arena spawn spots: team A on the -x side, team B on the +x side, spread
 * evenly on z around the arena centre.
 */
export function spawnSpots(roster, {
  distance = 3.5,
  arenaX = 0,
  zSpacing = 1.5,
  aSign = -1,
  flankSpawn = false,
} = {}) {
  const spots = {};
  if (flankSpawn && roster.A.length === 1 && roster.B.length >= 2) {
    // Semi-flanked / surrounded wilderness ambush: learner near center, enemies fanned across 150-240 deg.
    spots[roster.A[0]] = { team: 'A', x: arenaX, z: 0 };
    const radius = Math.max(2.6, Math.min(8.0, Number(distance) || 4.0));
    const nB = roster.B.length;
    const baseAngle = aSign > 0 ? Math.PI : 0;
    const arcSpan = nB === 2 ? Math.PI * 0.85 : Math.PI * 1.25;
    roster.B.forEach((id, index) => {
      const frac = nB === 1 ? 0 : (index / (nB - 1)) - 0.5;
      const angle = baseAngle + frac * arcSpan;
      spots[id] = {
        team: 'B',
        x: arenaX + Math.round(Math.cos(angle) * radius * 100) / 100,
        z: Math.round(Math.sin(angle) * radius * 100) / 100,
      };
    });
    return spots;
  }
  for (const team of ['A', 'B']) {
    const ids = roster[team];
    const sign = team === 'A' ? aSign : -aSign;
    ids.forEach((id, index) => {
      spots[id] = {
        team,
        x: arenaX + sign * distance,
        z: (index - (ids.length - 1) / 2) * zSpacing,
      };
    });
  }
  return spots;
}
