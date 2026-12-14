/**
 * Reflex engine (AGENT_REPRODUCTION_SPEC.md section 5.4).
 *
 * Reflex internal priorities/cooldowns are a separate scale from task
 * priorities:
 *
 *   selfPreservation 0 / 1000 ms, guardHost 1 / 1500 ms (guard before unstuck),
 *   unstuck 1 / 3000 ms, selfDefense 2 / 1500 ms, cowardice 3 / 4000 ms,
 *   regroup 4 / 5000 ms.
 *
 * At most one reflex starts per evaluation and a reflex may only take over a
 * strictly higher-priority (smaller number) reflex. Reflexes run as scheduler
 * tasks with `origin: 'reflex'`, submission priority 0. The four defensive
 * reflexes (selfPreservation, guardHost, selfDefense, cowardice) submit with
 * `interrupt: 'all'`; unstuck and regroup use `'at-or-below'` and therefore do
 * not preempt a Player task unless `reflexOverridesPlayer` is set.
 *
 * `onEvent` marks the raw event time *before* evaluation so telemetry latency
 * can never be negative. `start()` subscribes to mineflayer events and also
 * runs a ~50 ms timer; `stop()` removes both.
 *
 * The reflexes themselves are internal skills (`REFLEX_SKILLS`) so every body
 * action still holds scheduler ownership. They are not part of the public
 * thirteen-skill catalogue; `src/index.ts` adds them to the scheduler's
 * `skillLookup` only.
 */
import { Vec3 } from 'vec3';
import { createRequire } from 'node:module';
import type { Bot } from 'mineflayer';
import type {
  PreconditionResult,
  Priority,
  SchedulerPort,
  SkillContext,
  SkillDefinition,
  SkillRunResult,
  TaskResult,
  TaskSubmission,
  TelemetrySink,
} from '../core/types.js';
import { PRIORITY } from '../core/types.js';
import { sleepAbortable, tracked } from '../skills/abortable.js';
import { HOSTILE_WHITELIST } from '../skills/combat.js';
import { applyRestrictedMovements } from '../skills/miningSupport.js';
import {
  applyNvnCombatAction,
  buildLiveNvnPayload,
  clearNvnCombatControls,
  createNvnCombatBodyState,
  equipBestMeleeWeaponIfAvailable,
  equipOffhandShieldIfAvailable,
} from '../rl/nvnPolicyCombat.js';

const require = createRequire(import.meta.url);

export const SELF_PRESERVATION = 'selfPreservation';
export const GUARD_HOST = 'guardHost';
export const UNSTUCK = 'unstuck';
export const SELF_DEFENSE = 'selfDefense';
export const COWARDICE = 'cowardice';
export const REGROUP = 'regroup';

export type ReflexName =
  | typeof SELF_PRESERVATION
  | typeof GUARD_HOST
  | typeof UNSTUCK
  | typeof SELF_DEFENSE
  | typeof COWARDICE
  | typeof REGROUP;

export const REFLEX_PRIORITIES: Record<ReflexName, number> = {
  [SELF_PRESERVATION]: 0,
  [GUARD_HOST]: 1,
  [UNSTUCK]: 1,
  [SELF_DEFENSE]: 2,
  [COWARDICE]: 3,
  [REGROUP]: 4,
};

export const REFLEX_COOLDOWNS_MS: Record<ReflexName, number> = {
  [SELF_PRESERVATION]: 1000,
  [GUARD_HOST]: 1500,
  [UNSTUCK]: 3000,
  [SELF_DEFENSE]: 1500,
  [COWARDICE]: 4000,
  [REGROUP]: 5000,
};

export const REFLEX_DURATIONS_MS: Record<ReflexName, number> = {
  [SELF_PRESERVATION]: 1500,
  [GUARD_HOST]: 1200,
  [UNSTUCK]: 300,
  [SELF_DEFENSE]: 1200,
  [COWARDICE]: 3000,
  [REGROUP]: 2000,
};

/** Longest first: lava jump, low-oxygen surfacing and cowardice flee. */
export const REGROUP_BACKOFF_MS = [1000, 2000, 5000, 15000, 30000] as const;
export const DEFAULT_REFLEX_INTERVAL_MS = 50;
const HURT_MEMORY_MS = 3000;
const UNSTUCK_WINDOW_MS = 3000;
const UNSTUCK_PROGRESS_BLOCKS = 1.5;

export const REFLEX_SKILL_IDS = {
  selfPreservation: 'reflex_self_preservation',
  guardHost: 'reflex_guard_host',
  unstuck: 'reflex_unstuck',
  selfDefense: 'reflex_self_defense',
  cowardice: 'reflex_cowardice',
  regroup: 'reflex_regroup',
} as const;

// ---------------------------------------------------------------------------
// Small bot helpers (shared with the reflex skills)
// ---------------------------------------------------------------------------

function registryOf(bot: any): any {
  return bot?.registry ?? null;
}

export function isHostileEntity(bot: Bot, entity: any): boolean {
  if (!entity || entity.username) return false;
  const type = typeof entity.type === 'string' ? entity.type.toLowerCase() : '';
  if (type === 'player') return false;
  const rawName = typeof entity.name === 'string' ? entity.name : '';
  const name = rawName.startsWith('minecraft:') ? rawName.slice('minecraft:'.length) : rawName;
  const def = registryOf(bot as any)?.entitiesByName?.[name];
  if (def?.type === 'hostile') return true;
  if (def?.type === 'other') return false;
  // Some hostile mobs in minecraft-data 1.21.6 (e.g. phantom, ghast, slime,
  // magma_cube, shulker, ender_dragon, hoglin) carry type='mob'/'animal' with
  // category='Hostile mobs'. Recognise all whitelisted hostile mob names too.
  if (REFLEX_HOSTILE_SET.has(name)) return true;
  return false;
}

function isPassiveEntity(bot: Bot, entity: any): boolean {
  const name = typeof entity?.name === 'string' ? entity.name : '';
  const def = registryOf(bot as any)?.entitiesByName?.[name];
  if (def?.type === 'passive' || def?.type === 'animal' || def?.type === 'ambient' || def?.type === 'water_creature') {
    return true;
  }
  return false;
}

const RANGED_HOSTILE_SET = new Set<string>([
  'skeleton',
  'stray',
  'bogged',
  'pillager',
  'witch',
  'phantom',
  'blaze',
  'ghast',
]);

const SELF_DEFENSE_MELEE_RADIUS = 8;
const SELF_DEFENSE_RANGED_RADIUS = 16;
const SELF_HURT_RETALIATE_MS = 4000;
const PATH_EVAL_CACHE_TTL_MS = 1500;

const TRANSPARENT_LOS_BLOCKS = new Set<string>([
  'air',
  'cave_air',
  'void_air',
  'water',
  'bubble_column',
  'torch',
  'wall_torch',
  'soul_torch',
  'soul_wall_torch',
  'redstone_torch',
  'redstone_wall_torch',
  'grass',
  'short_grass',
  'tall_grass',
  'fern',
  'large_fern',
  'dead_bush',
  'dandelion',
  'poppy',
  'blue_orchid',
  'allium',
  'azure_bluet',
  'oxeye_daisy',
  'cornflower',
  'lily_of_the_valley',
  'sunflower',
  'vine',
  'snow',
  'sugar_cane',
  'seagrass',
  'tall_seagrass',
  'kelp',
  'kelp_plant',
  'wheat',
  'carrots',
  'potatoes',
  'beetroots',
  'sweet_berry_bush',
  'rail',
  'powered_rail',
  'detector_rail',
  'activator_rail',
]);

const MELEE_WEAPON_SUFFIXES = ['_sword', '_axe'];

function bareBlockName(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  return raw.startsWith('minecraft:') ? raw.slice('minecraft:'.length) : raw;
}

export interface WaterState {
  inWater: boolean;
  feetInWater: boolean;
  headInWater: boolean;
}

/**
 * Reliable water detection across Mineflayer 1.21.6: checks both entity flags
 * and actual blocks at feet / eye height so submerged bots always surface.
 */
export function readWaterState(bot: Bot): WaterState {
  const anyBot: any = bot;
  const entity = anyBot?.entity;
  const flagInWater = entity?.isInWater === true || anyBot?.inWater === true;
  let feetInWater = false;
  let headInWater = false;
  try {
    const pos = entity?.position;
    if (pos && typeof anyBot?.blockAt === 'function') {
      const feetBlk = anyBot.blockAt(new Vec3(Math.floor(pos.x), Math.floor(pos.y), Math.floor(pos.z)));
      const headBlk = anyBot.blockAt(new Vec3(Math.floor(pos.x), Math.floor(pos.y + 1.5), Math.floor(pos.z)));
      const feetName = bareBlockName(feetBlk?.name);
      const headName = bareBlockName(headBlk?.name);
      feetInWater = feetName === 'water' || feetName === 'bubble_column';
      headInWater = headName === 'water' || headName === 'bubble_column';
    }
  } catch {
    // ignore
  }
  return {
    inWater: flagInWater || feetInWater || headInWater,
    feetInWater,
    headInWater,
  };
}

function isWaterBlockName(name: string): boolean {
  return name === 'water' || name === 'bubble_column';
}

function isPassableForLos(block: any): boolean {
  if (!block || typeof block.name !== 'string') return true;
  const name = bareBlockName(block.name);
  if (TRANSPARENT_LOS_BLOCKS.has(name)) return true;
  if (block.boundingBox === 'empty') return true;
  return false;
}

/**
 * Lightweight 3D voxel raycast between bot eyes and target eyes.
 * Returns true if unobstructed (or when blockAt is unavailable in minimal mocks).
 */
export function hasLineOfSight(
  bot: Bot,
  fromPos: { x: number; y: number; z: number },
  toPos: { x: number; y: number; z: number },
): boolean {
  const blockAt = (bot as any)?.blockAt;
  if (typeof blockAt !== 'function') return true;
  const sx = fromPos.x;
  const sy = fromPos.y + 1.5;
  const sz = fromPos.z;
  const ex = toPos.x;
  const ey = toPos.y + 1.2;
  const ez = toPos.z;
  const dx = ex - sx;
  const dy = ey - sy;
  const dz = ez - sz;
  const total = Math.hypot(dx, dy, dz);
  if (!Number.isFinite(total) || total <= 1.0) return true;
  const maxDist = Math.min(total, 20);
  const steps = Math.max(2, Math.ceil(maxDist / 0.5));
  let lastKey = '';
  for (let i = 1; i < steps; i += 1) {
    const t = i / steps;
    const bx = Math.floor(sx + dx * t);
    const by = Math.floor(sy + dy * t);
    const bz = Math.floor(sz + dz * t);
    const key = `${bx},${by},${bz}`;
    if (key === lastKey) continue;
    lastKey = key;
    try {
      const blk = blockAt.call(bot, new Vec3(bx, by, bz));
      if (blk && !isPassableForLos(blk)) return false;
    } catch {
      return true;
    }
  }
  return true;
}

function hasMeleeWeapon(bot: Bot): boolean {
  try {
    const items: any[] = (bot as any)?.inventory?.items?.() ?? [];
    for (const item of items) {
      const name = bareBlockName(item?.name);
      if (MELEE_WEAPON_SUFFIXES.some((suffix) => name.endsWith(suffix))) return true;
    }
    const held = bareBlockName((bot as any)?.heldItem?.name);
    if (MELEE_WEAPON_SUFFIXES.some((suffix) => held.endsWith(suffix))) return true;
  } catch {
    // ignore
  }
  return false;
}

interface PathEvalEntry {
  at: number;
  key: string;
  reachable: boolean;
  pathLength: number | null;
}

const pathEvalCache = new WeakMap<object, Map<number, PathEvalEntry>>();

function estimatePathToEntity(
  bot: Bot,
  entity: any,
  nowMs: number,
): { reachable: boolean; pathLength: number | null } | null {
  const pathfinder = (bot as any)?.pathfinder;
  const selfPos = (bot as any)?.entity?.position;
  const targetPos = entity?.position;
  if (!pathfinder || typeof pathfinder.getPathTo !== 'function' || !selfPos || !targetPos) return null;
  const goals = loadGoals();
  if (!goals?.GoalNear) return null;
  const movements = pathfinder.movements;
  if (!movements) return null;

  const entityId = typeof entity.id === 'number' ? entity.id : -1;
  const key = `${Math.round(selfPos.x)},${Math.round(selfPos.y)},${Math.round(selfPos.z)}->${Math.round(targetPos.x)},${Math.round(targetPos.y)},${Math.round(targetPos.z)}`;
  let cache = pathEvalCache.get(bot as unknown as object);
  if (!cache) {
    cache = new Map();
    pathEvalCache.set(bot as unknown as object, cache);
  }
  const cached = cache.get(entityId);
  if (cached && cached.key === key && nowMs - cached.at < PATH_EVAL_CACHE_TTL_MS) {
    return { reachable: cached.reachable, pathLength: cached.pathLength };
  }
  try {
    const goal = new goals.GoalNear(targetPos.x, targetPos.y, targetPos.z, 2);
    const res = pathfinder.getPathTo(movements, goal, 35);
    if (!res || typeof res.status !== 'string') return null;
    const reachable = res.status === 'success' || res.status === 'partial';
    const pathLength = Array.isArray(res.path) ? res.path.length : null;
    cache.set(entityId, { at: nowMs, key, reachable, pathLength });
    if (cache.size > 32) {
      for (const [k, v] of cache) {
        if (nowMs - v.at > PATH_EVAL_CACHE_TTL_MS * 2) cache.delete(k);
      }
    }
    return { reachable, pathLength };
  } catch {
    return null;
  }
}

export interface CombatEngagementOptions {
  hostPlayer?: string;
  recentlyHurtBy?: boolean;
  recentlyHurtAny?: boolean;
  meleeRadius?: number;
  rangedRadius?: number;
  nowMs?: number;
}

export interface CombatEngagementAssessment {
  engage: boolean;
  reason: string;
  score: number;
  distance: number;
  dy: number;
  losBlocked: boolean;
  pathLength?: number;
}

/**
 * Evaluates whether a hostile mob is actually worth engaging based on:
 *  - Line-of-sight / wall occlusion (skip mobs sealed behind walls/ceilings)
 *  - Vertical level difference (skip mobs on other floors/cave layers)
 *  - Pathfinding reachability & detour cost (skip unreachable / huge-detour mobs)
 *  - Threat urgency (recently hit us/host, ranged with LOS, proximity to host, creeper risk)
 *  - Bot readiness (health, in-water state, melee weapon availability)
 */
export function assessCombatEngagement(
  bot: Bot,
  entity: any,
  opts: CombatEngagementOptions = {},
): CombatEngagementAssessment {
  const selfPos = (bot as any)?.entity?.position;
  const targetPos = entity?.position;
  if (!selfPos || !targetPos) {
    return { engage: false, reason: 'missing_position', score: 0, distance: Infinity, dy: Infinity, losBlocked: true };
  }
  const dist = distance(selfPos, targetPos);
  const dy = Math.abs(targetPos.y - selfPos.y);
  const ranged = isRangedHostile(entity);
  const name = bareBlockName(entity?.name);
  const recentlyHurtBy = opts.recentlyHurtBy === true;
  const meleeRadius = opts.meleeRadius ?? SELF_DEFENSE_MELEE_RADIUS;
  const rangedRadius = opts.rangedRadius ?? SELF_DEFENSE_RANGED_RADIUS;
  const maxDist = recentlyHurtBy ? Math.max(20, rangedRadius) : ranged ? rangedRadius : meleeRadius;

  if (!Number.isFinite(dist) || dist > maxDist) {
    return { engage: false, reason: 'out_of_range', score: 0, distance: dist, dy, losBlocked: false };
  }

  const los = hasLineOfSight(bot, selfPos, targetPos);
  const losBlocked = !los;

  // 1. Vertical floor/cave separation: ignore mobs on other levels unless they have clear LOS to shoot us.
  if (dy >= 3.0) {
    if (!ranged) {
      if (!(recentlyHurtBy && !losBlocked && dy <= 4.5)) {
        return { engage: false, reason: 'vertical_gap', score: 0, distance: dist, dy, losBlocked };
      }
    } else {
      if (losBlocked || (dy > 6.5 && !recentlyHurtBy)) {
        return { engage: false, reason: losBlocked ? 'wall_blocked' : 'vertical_gap', score: 0, distance: dist, dy, losBlocked };
      }
    }
  }

  // 2. Wall occlusion: do not charge mobs sealed behind walls/doors.
  if (losBlocked) {
    if (ranged) {
      // Ranged mobs cannot shoot through solid walls.
      if (!(recentlyHurtBy && dist <= 8)) {
        return { engage: false, reason: 'wall_blocked', score: 0, distance: dist, dy, losBlocked };
      }
    } else {
      // Melee mobs behind walls are ignored unless literally right around an adjacent corner or actively hitting us.
      if (!(dist <= 3.2 && dy <= 1.5) && !(recentlyHurtBy && dist <= 6)) {
        return { engage: false, reason: 'wall_blocked', score: 0, distance: dist, dy, losBlocked };
      }
    }
  }

  // 3. Water safety: don't proactively swim into fights while submerged; get out of water first.
  const water = readWaterState(bot);
  if (water.inWater && !recentlyHurtBy && dist > 4.5) {
    return { engage: false, reason: 'in_water', score: 0, distance: dist, dy, losBlocked };
  }

  // 4. Host proximity check: prioritize mobs threatening the host on the same floor.
  let nearHost = false;
  if (opts.hostPlayer) {
    const host = hostEntity(bot, opts.hostPlayer);
    if (host?.position) {
      const dHost = distance(host.position, targetPos);
      const dyHost = Math.abs(host.position.y - targetPos.y);
      if (dHost <= 6 && dyHost < 3 && hasLineOfSight(bot, host.position, targetPos)) {
        nearHost = true;
      }
    }
  }

  // 5. Creeper avoidance: don't needlessly sprint into distant creepers that aren't threatening the host.
  if (name === 'creeper' && !recentlyHurtBy && !nearHost && dist > 4.5) {
    return { engage: false, reason: 'creeper_avoid', score: 0, distance: dist, dy, losBlocked };
  }

  // 6. Pathfinding reachability & detour distance cost (when pathfinder is available).
  let pathLength: number | undefined;
  const pathEval = estimatePathToEntity(bot, entity, opts.nowMs ?? Date.now());
  if (pathEval) {
    if (!pathEval.reachable) {
      return { engage: false, reason: 'no_path', score: 0, distance: dist, dy, losBlocked };
    }
    if (typeof pathEval.pathLength === 'number') {
      pathLength = pathEval.pathLength;
      const maxPath = recentlyHurtBy ? 24 : ranged ? 20 : 13;
      if (pathLength > maxPath) {
        return { engage: false, reason: 'path_too_far', score: 0, distance: dist, dy, losBlocked, pathLength };
      }
      if (!recentlyHurtBy && !nearHost && pathLength > dist * 2.2 + 4) {
        return { engage: false, reason: 'path_detour', score: 0, distance: dist, dy, losBlocked, pathLength };
      }
    }
  }

  // 7. Composite threat-vs-readiness score.
  let score = 0;
  if (recentlyHurtBy) score += 50;
  else if (opts.recentlyHurtAny) score += 25;
  if (nearHost) score += 35;
  if (ranged && !losBlocked) score += 35;
  else if (!ranged && dist <= 5.5 && dy <= 2.2) score += 35;
  else if (!ranged && dist <= meleeRadius && dy <= 2.0) score += 18;

  const health = numberOr((bot as any).health, 20);
  if (health <= 10 && !recentlyHurtBy) score -= 15;
  if (!hasMeleeWeapon(bot) && !recentlyHurtBy && !opts.recentlyHurtAny && !nearHost && dist > 5) score -= 12;
  if (dy >= 2.0 && !recentlyHurtBy) score -= 10;
  if (pathLength != null && pathLength > dist + 4 && !recentlyHurtBy) {
    score -= Math.min(20, pathLength - dist);
  }

  const engage = score >= 15;
  return {
    engage,
    reason: engage ? 'engage' : 'low_threat',
    score,
    distance: dist,
    dy,
    losBlocked,
    ...(pathLength != null ? { pathLength } : {}),
  };
}

function isRangedHostile(entity: any): boolean {
  const rawName = typeof entity?.name === 'string' ? entity.name : '';
  const name = rawName.startsWith('minecraft:') ? rawName.slice('minecraft:'.length) : rawName;
  return RANGED_HOSTILE_SET.has(name);
}

function nearestCombatThreat(
  bot: Bot,
  meleeRadius: number,
  rangedRadius: number,
  opts: { hostPlayer?: string; recentlyHurtSourceId?: number; recentlyHurtAny?: boolean; nowMs?: number } = {},
): any | null {
  const self = (bot as any).entity;
  if (!self?.position) return null;
  let best: any = null;
  let bestRank = -Infinity;
  for (const entity of Object.values((bot as any).entities ?? {}) as any[]) {
    if (!entity || entity.id === self.id) continue;
    if (!isHostileEntity(bot, entity)) continue;
    const assessment = assessCombatEngagement(bot, entity, {
      hostPlayer: opts.hostPlayer,
      recentlyHurtBy: opts.recentlyHurtSourceId != null && entity.id === opts.recentlyHurtSourceId,
      recentlyHurtAny: opts.recentlyHurtAny === true,
      meleeRadius,
      rangedRadius,
      nowMs: opts.nowMs,
    });
    if (!assessment.engage) continue;
    const rank = assessment.score - assessment.distance * 1.5;
    if (rank > bestRank) {
      bestRank = rank;
      best = entity;
    }
  }
  return best;
}

function nearestHostile(bot: Bot, radius: number): any | null {
  const self = (bot as any).entity;
  if (!self?.position) return null;
  let best: any = null;
  let bestD = Infinity;
  for (const entity of Object.values((bot as any).entities ?? {}) as any[]) {
    if (!entity || entity.id === self.id) continue;
    if (!isHostileEntity(bot, entity)) continue;
    const d = distance(self.position, entity.position);
    if (!Number.isFinite(d) || d > radius) continue;
    if (d < bestD) {
      bestD = d;
      best = entity;
    }
  }
  return best;
}

export function hasNearbyHostile(bot: Bot, radius: number): boolean {
  return nearestHostile(bot, radius) !== null;
}

function distance(a: any, b: any): number {
  if (!a || !b) return Infinity;
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function horizontalDistance(a: any, b: any): number {
  if (!a || !b) return Infinity;
  return Math.hypot(a.x - b.x, a.z - b.z);
}

function hostEntity(bot: Bot, hostPlayer: string): any | null {
  const player = (bot as any).players?.[hostPlayer];
  return player?.entity ?? null;
}

function hasFood(bot: Bot): boolean {
  try {
    const items: any[] = (bot as any).inventory?.items?.() ?? [];
    const foods = registryOf(bot as any)?.foodsByName ?? {};
    return items.some((item) => item && (item.foodPoints != null || foods[item.name] != null));
  } catch {
    return false;
  }
}

function findFood(bot: Bot): any | null {
  try {
    const items: any[] = (bot as any).inventory?.items?.() ?? [];
    const foods = registryOf(bot as any)?.foodsByName ?? {};
    return items.find((item) => item && (item.foodPoints != null || foods[item.name] != null)) ?? null;
  } catch {
    return null;
  }
}

function isInLava(bot: Bot): boolean {
  const entity = (bot as any).entity;
  if (entity?.inLava === true) return true;
  try {
    const pos = entity?.position;
    if (!pos) return false;
    // mineflayer's blockAt() calls pos.floored(); passing a plain object throws
    // and would silently disable lava detection.
    const block = (bot as any).blockAt?.(new Vec3(Math.floor(pos.x), Math.floor(pos.y), Math.floor(pos.z)));
    return block?.name === 'lava';
  } catch {
    return false;
  }
}

/** Reads the entity fire flag, or null when unreadable (never guess false). */
export function readBurningFlag(bot: Bot): boolean | null {
  const entity = (bot as any).entity;
  if (!entity) return null;
  if (typeof entity.onFire === 'boolean') return entity.onFire;
  const metadata = entity.metadata;
  if (Array.isArray(metadata) && typeof metadata[0] === 'number' && Number.isFinite(metadata[0])) {
    return (metadata[0] & 0x01) !== 0;
  }
  if (metadata && typeof metadata === 'object') {
    const flags = (metadata as Record<string, unknown>)['shared_flags'] ?? (metadata as Record<string, unknown>)['0'];
    if (typeof flags === 'number' && Number.isFinite(flags)) return (flags & 0x01) !== 0;
  }
  return null;
}

/** Best-effort body look; force=true sends an instant packet to avoid preemption STOP_TIMEOUT. */
export async function applyBodyLook(bot: Bot, yaw: number, pitch: number, force = false): Promise<boolean> {
  const anyBot = bot as any;
  if (typeof anyBot.look === 'function' && anyBot.look !== anyBot.lookAt) {
    try {
      await anyBot.look(yaw, pitch, force);
      return true;
    } catch {
      // Never write entity.yaw locally instead: that would hide a failed look.
      return false;
    }
  }
  // Degenerate/fake bodies: keep the observation finite and deterministic.
  if (anyBot.entity) {
    anyBot.entity.yaw = yaw;
    anyBot.entity.pitch = pitch;
    return true;
  }
  return false;
}

function clearBodyControls(bot: Bot): void {
  const anyBot = bot as any;
  try {
    anyBot.clearControlStates?.();
  } catch {
    // ignore
  }
  try {
    anyBot.deactivateItem?.();
    anyBot.deactivateItem?.(true);
  } catch {
    // ignore
  }
}

function watchPvp(bot: Bot): any | null {
  const pvp = (bot as any).pvp;
  return pvp && typeof pvp.attack === 'function' ? pvp : null;
}

function stopPvp(bot: Bot): void {
  const pvp = (bot as any).pvp;
  try {
    if (typeof pvp?.forceStop === 'function') pvp.forceStop();
    else if (typeof pvp?.stop === 'function') pvp.stop();
  } catch {
    // ignore
  }
}

// ---------------------------------------------------------------------------
// Internal reflex skills (registered in src/index.ts, not in the public 13)
// ---------------------------------------------------------------------------

const REFLEX_PARAMS_SCHEMA = {
  type: 'object',
  properties: {
    mode: { type: 'string', enum: ['lava', 'oxygen', 'eat', 'flee', 'pvp', 'unstuck', 'regroup'] },
    targetId: { type: 'integer' },
    durationMs: { type: 'integer', minimum: 100, maximum: 15000 },
    // regroup passes a follow distance (1..16); the skill reads it as
    // params.distance, so the schema must allow it.
    distance: { type: 'integer', minimum: 1, maximum: 16 },
  },
  additionalProperties: false,
} as const;

function isSafeFleeStep(bot: Bot, self: { x: number; y: number; z: number }, yaw: number): boolean {
  const blockAt = (bot as any)?.blockAt;
  if (typeof blockAt !== 'function') return true;
  // Mineflayer yaw: forward vector is (-sin(yaw), -cos(yaw)).
  const fx = -Math.sin(yaw);
  const fz = -Math.cos(yaw);
  const baseY = Math.floor(self.y);
  let hasFloorContext = false;
  try {
    const under = blockAt.call(bot, new Vec3(Math.floor(self.x), baseY - 1, Math.floor(self.z)));
    const underName = bareBlockName(under?.name);
    hasFloorContext = Boolean(
      under && underName && underName !== 'air' && underName !== 'cave_air' && underName !== 'void_air',
    );
  } catch {
    hasFloorContext = false;
  }
  for (const dist of [1.0, 2.0]) {
    const tx = Math.floor(self.x + fx * dist);
    const tz = Math.floor(self.z + fz * dist);
    try {
      const feet = bareBlockName(blockAt.call(bot, new Vec3(tx, baseY, tz))?.name);
      const head = bareBlockName(blockAt.call(bot, new Vec3(tx, baseY + 1, tz))?.name);
      if (isWaterBlockName(feet) || feet === 'lava' || isWaterBlockName(head) || head === 'lava') {
        return false;
      }
      // Avoid running straight off a drop (> 2 blocks down) or into deep water below.
      let solidBelow = false;
      for (let dy = 1; dy <= 2; dy += 1) {
        const below = blockAt.call(bot, new Vec3(tx, baseY - dy, tz));
        const belowName = bareBlockName(below?.name);
        if (isWaterBlockName(belowName) || belowName === 'lava') return false;
        if (below && belowName && belowName !== 'air' && belowName !== 'cave_air' && belowName !== 'void_air') {
          solidBelow = true;
          break;
        }
      }
      if (hasFloorContext && !solidBelow) return false;
    } catch {
      return true;
    }
  }
  return true;
}

function chooseSafeFleeYaw(bot: Bot, self: { x: number; y: number; z: number }, awayYaw: number): number | null {
  const offsets = [
    0,
    Math.PI / 4,
    -Math.PI / 4,
    Math.PI / 2,
    -Math.PI / 2,
    (3 * Math.PI) / 4,
    (-3 * Math.PI) / 4,
  ];
  for (const offset of offsets) {
    const candidate = awayYaw + offset;
    if (isSafeFleeStep(bot, self, candidate)) return candidate;
  }
  return null;
}

function findNearestDryShore(bot: Bot, radius = 14): { x: number; y: number; z: number } | null {
  const anyBot: any = bot;
  const self = anyBot?.entity?.position;
  if (!self || typeof anyBot?.blockAt !== 'function') return null;
  const sx = Math.floor(self.x);
  const sy = Math.floor(self.y);
  const sz = Math.floor(self.z);
  let best: { x: number; y: number; z: number } | null = null;
  let bestDist = Infinity;
  for (let dx = -radius; dx <= radius; dx += 1) {
    for (let dz = -radius; dz <= radius; dz += 1) {
      if (dx === 0 && dz === 0) continue;
      for (let dy = -1; dy <= 2; dy += 1) {
        const tx = sx + dx;
        const ty = sy + dy;
        const tz = sz + dz;
        try {
          const feet = anyBot.blockAt(new Vec3(tx, ty, tz));
          const head = anyBot.blockAt(new Vec3(tx, ty + 1, tz));
          const floor = anyBot.blockAt(new Vec3(tx, ty - 1, tz));
          const feetName = bareBlockName(feet?.name);
          const headName = bareBlockName(head?.name);
          const floorName = bareBlockName(floor?.name);
          const airFeet = feetName === 'air' || feetName === 'cave_air' || feetName === 'void_air';
          const airHead = headName === 'air' || headName === 'cave_air' || headName === 'void_air';
          const solidFloor =
            floor &&
            floorName &&
            floorName !== 'air' &&
            floorName !== 'cave_air' &&
            floorName !== 'void_air' &&
            !isWaterBlockName(floorName) &&
            floorName !== 'lava';
          if (airFeet && airHead && solidFloor) {
            const d = Math.hypot(dx, dy, dz);
            if (d < bestDist) {
              bestDist = d;
              best = { x: tx + 0.5, y: ty, z: tz + 0.5 };
            }
          }
        } catch {
          // ignore
        }
      }
    }
  }
  return best;
}

async function fleeAwayFrom(ctx: SkillContext, signal: AbortSignal, targetPos: any, durationMs: number): Promise<void> {
  const bot: any = ctx.bot;
  const self = bot.entity?.position;
  if (!self || !targetPos) return;
  const computeAwayYaw = (pos: { x: number; y: number; z: number }): number =>
    Math.atan2(-(pos.x - targetPos.x), -(pos.z - targetPos.z));

  let activeYaw = chooseSafeFleeYaw(ctx.bot, self, computeAwayYaw(self));
  if (activeYaw != null) {
    await applyBodyLook(ctx.bot, activeYaw, 0, true);
    bot.setControlState?.('sneak', false);
    bot.setControlState?.('forward', true);
    bot.setControlState?.('sprint', true);
  } else {
    // Surrounded by cliff/water/lava: hold sneak at edge instead of jumping off.
    bot.setControlState?.('forward', false);
    bot.setControlState?.('sprint', false);
    bot.setControlState?.('sneak', true);
  }
  const deadline = Date.now() + durationMs;
  try {
    while (Date.now() < deadline && !signal.aborted) {
      const curPos = bot.entity?.position;
      const water = readWaterState(ctx.bot);
      if (water.inWater) {
        bot.setControlState?.('sneak', false);
        bot.setControlState?.('jump', true);
      } else if (curPos) {
        if (activeYaw == null || !isSafeFleeStep(ctx.bot, curPos, activeYaw)) {
          const nextYaw = chooseSafeFleeYaw(ctx.bot, curPos, computeAwayYaw(curPos));
          if (nextYaw != null) {
            activeYaw = nextYaw;
            await applyBodyLook(ctx.bot, activeYaw, 0, true);
            bot.setControlState?.('sneak', false);
            bot.setControlState?.('forward', true);
            bot.setControlState?.('sprint', true);
            bot.setControlState?.('jump', false);
          } else {
            activeYaw = null;
            bot.setControlState?.('forward', false);
            bot.setControlState?.('sprint', false);
            bot.setControlState?.('jump', false);
            bot.setControlState?.('sneak', true);
          }
        } else {
          bot.setControlState?.('jump', false);
        }
      }
      const waitMs = Math.min(100, Math.max(0, deadline - Date.now()));
      if (waitMs > 0) await sleepAbortable(waitMs, signal);
    }
  } finally {
    bot.setControlState?.('forward', false);
    bot.setControlState?.('sprint', false);
    bot.setControlState?.('jump', false);
    bot.setControlState?.('sneak', false);
  }
}

const selfPreservationSkill: SkillDefinition<{ mode?: string; targetId?: number; durationMs?: number }> = {
  id: REFLEX_SKILL_IDS.selfPreservation,
  title: 'Reflex: self preservation',
  description: 'Bounded lava jump, surfacing swim, one eat attempt or a 1.5 s flee.',
  paramsSchema: REFLEX_PARAMS_SCHEMA as unknown as Record<string, unknown>,
  interruptible: true,
  maxRuntimeMs: 5000,
  cleanupMs: 500,
  preconditions: (): PreconditionResult => ({ ok: true, reasons: [] }),
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    const mode = params?.mode ?? 'flee';
    try {
      if (mode === 'eat') {
        const food = findFood(ctx.bot);
        if (!food) return { ok: false, reason: 'no_food' };
        // The documented ordering stops after the eat attempt even when it
        // fails; it does not silently switch to fleeing in the same reflex.
        await tracked(ctx, 'reflex-equip', bot.equip(food, 'hand'));
        await tracked(ctx, 'reflex-consume', bot.consume());
        return { ok: true, data: { action: 'eat', item: food.name } };
      }
      if (mode === 'lava') {
        bot.setControlState?.('jump', true);
        try {
          for (let i = 0; i < 40; i++) {
            if (!isInLava(ctx.bot)) break;
            await sleepAbortable(100, signal);
          }
        } finally {
          bot.setControlState?.('jump', false);
        }
        return { ok: true, data: { action: 'lava_escape', remainingLava: isInLava(ctx.bot) } };
      }
      if (mode === 'oxygen') {
        bot.setControlState?.('jump', true);
        let steeringShore = false;
        const aimTowardDryShore = async (): Promise<boolean> => {
          const shore = findNearestDryShore(ctx.bot, 14);
          const host = hostEntity(ctx.bot, ctx.hostPlayer);
          const self = bot.entity?.position;
          const hostDry =
            host?.position &&
            self &&
            distance(self, host.position) <= 24 &&
            !isWaterBlockName(
              bareBlockName(
                bot.blockAt?.(
                  new Vec3(Math.floor(host.position.x), Math.floor(host.position.y), Math.floor(host.position.z)),
                )?.name,
              ),
            );
          const escapeTarget = shore ?? (hostDry ? host.position : null);
          if (escapeTarget && self) {
            const yaw = Math.atan2(-(escapeTarget.x - self.x), -(escapeTarget.z - self.z));
            await applyBodyLook(ctx.bot, yaw, 0, true);
            bot.setControlState?.('forward', true);
            return true;
          }
          return false;
        };
        try {
          steeringShore = await aimTowardDryShore();
          for (let i = 0; i < 40; i++) {
            const water = readWaterState(ctx.bot);
            const oxygen = typeof bot.oxygenLevel === 'number' ? bot.oxygenLevel : 20;
            // Exit once we've climbed completely onto dry land.
            if (!water.inWater) break;
            // Re-steer toward nearest dry bank every 300ms so we climb onto shore
            // rather than bobbing in place and ping-ponging with regroup.
            if (i > 0 && i % 3 === 0) {
              steeringShore = await aimTowardDryShore();
            }
            if (!water.headInWater && oxygen >= 18 && !steeringShore && i >= 12) break;
            await sleepAbortable(100, signal);
          }
        } finally {
          bot.setControlState?.('jump', false);
          bot.setControlState?.('forward', false);
        }
        return { ok: true, data: { action: 'surface', oxygen: typeof bot.oxygenLevel === 'number' ? bot.oxygenLevel : 20 } };
      }
      const target = params?.targetId != null ? bot.entities?.[params.targetId] : null;
      await fleeAwayFrom(ctx, signal, target?.position ?? nearestHostile(ctx.bot, 12)?.position ?? null, params?.durationMs ?? 1500);
      return { ok: true, data: { action: 'flee' } };
    } finally {
      bot.setControlState?.('jump', false);
      bot.setControlState?.('forward', false);
    }
  },
  cancel(ctx): void {
    clearBodyControls(ctx.bot);
  },
};

const REFLEX_HOSTILE_SET = new Set<string>(HOSTILE_WHITELIST);

/**
 * Runs a bounded reflex combat window using the Phase 4 NvN policy when
 * configured and healthy, automatically falling back to `mineflayer-pvp` /
 * `bot.attack` otherwise.
 */
async function runBoundedReflexCombat(
  ctx: SkillContext,
  target: any,
  durationMs: number,
  signal: AbortSignal,
): Promise<{ usedNvn: boolean }> {
  const bot: any = ctx.bot;
  const nvnClient = ctx.nvnCombat ?? null;
  const nvnState = createNvnCombatBodyState();
  const deadline = Date.now() + durationMs;
  let usedNvn = false;

  await equipBestMeleeWeaponIfAvailable(bot);
  await equipOffhandShieldIfAvailable(bot);

  if (nvnClient) {
    const botKey = String(bot.username ?? 'Companion');
    const anchor = bot.entity?.position ?? target.position ?? { x: 0, y: 64, z: 0 };
    const allowed = new Set<string>(REFLEX_HOSTILE_SET);
    if (typeof target.name === 'string' && target.name.length > 0) {
      allowed.add(target.name.replace(/^minecraft:/, '').toLowerCase());
    }
    let ok = await nvnClient.reset([botKey]);
    if (ok) {
      const clearWindowMs = durationMs > 2000 ? 600 : 0;
      let clearSince: number | null = null;
      let currentTarget: any = target;
      try {
        while (Date.now() < deadline && !signal.aborted) {
          // Yield immediately if health drops into emergency flee range.
          const hp = numberOr(bot.health, 20);
          if (durationMs > 2000 && hp <= 6) break;
          const liveTarget = bot.entities?.[currentTarget.id];
          const targetOutOfRange =
            durationMs > 2000 &&
            liveTarget?.position &&
            bot.entity?.position &&
            distance(bot.entity.position, liveTarget.position) > 18;
          if (!liveTarget || targetOutOfRange) {
            const nextThreat =
              durationMs > 2000 ? nearestCombatThreat(ctx.bot, 10, 16) : null;
            if (nextThreat) {
              currentTarget = nextThreat;
              clearSince = null;
            } else if (clearWindowMs <= 0) {
              break;
            } else {
              if (clearSince === null) clearSince = Date.now();
              if (Date.now() - clearSince >= clearWindowMs) break;
              await sleepAbortable(Math.min(100, clearWindowMs), signal);
              continue;
            }
          } else {
            clearSince = null;
          }
          const remainingRatio = Math.max(0, (deadline - Date.now()) / Math.max(durationMs, 1));
          const built = buildLiveNvnPayload(bot, {
            hostPlayer: ctx.hostPlayer,
            allowedHostiles: allowed,
            anchor: bot.entity?.position ?? anchor,
            radius: 14,
            state: nvnState,
            priorityTargetId: currentTarget.id,
            remainingRatio,
          });
          const res = await nvnClient.act(botKey, built.payload);
          if (!res) {
            ok = false;
            break;
          }
          usedNvn = true;
          await applyNvnCombatAction(bot, res.action, built, nvnState);
          if (readWaterState(ctx.bot).inWater) {
            bot.setControlState?.('jump', true);
          }
          const stepMs = Math.min(100, Math.max(0, deadline - Date.now()));
          if (stepMs > 0) await sleepAbortable(stepMs, signal);
        }
      } finally {
        clearNvnCombatControls(bot, nvnState);
        bot.setControlState?.('jump', false);
      }
      if (ok) return { usedNvn };
    }
  }

  const remainingMs = Math.max(0, deadline - Date.now());
  if (remainingMs <= 0 || signal.aborted || !bot.entities?.[target.id]) {
    return { usedNvn };
  }
  const pvp = watchPvp(ctx.bot);
  try {
    let activeTarget: any = target;
    if (pvp) {
      void Promise.resolve()
        .then(() => pvp.attack(activeTarget))
        .catch(() => undefined);
    } else {
      await tracked(ctx, 'reflex-attack', bot.attack(activeTarget));
    }
    const pollStep = durationMs > 2000 ? 150 : remainingMs;
    while (Date.now() < deadline && !signal.aborted) {
      if (durationMs > 2000 && numberOr(bot.health, 20) <= 6) break;
      if (readWaterState(ctx.bot).inWater) {
        bot.setControlState?.('jump', true);
      }
      if (!bot.entities?.[activeTarget.id]) {
        const nextThreat = durationMs > 2000 ? nearestCombatThreat(ctx.bot, 7, 14, { hostPlayer: ctx.hostPlayer }) : null;
        if (!nextThreat) break;
        activeTarget = nextThreat;
        if (pvp) {
          void Promise.resolve()
            .then(() => pvp.attack(activeTarget))
            .catch(() => undefined);
        }
      }
      const waitMs = Math.min(pollStep, Math.max(0, deadline - Date.now()));
      if (waitMs > 0) await sleepAbortable(waitMs, signal);
    }
  } finally {
    stopPvp(ctx.bot);
    bot.setControlState?.('jump', false);
  }
  return { usedNvn };
}

const guardHostSkill: SkillDefinition<{ targetId?: number; durationMs?: number }> = {
  id: REFLEX_SKILL_IDS.guardHost,
  title: 'Reflex: guard host',
  description: 'Bounded combat against the confirmed attacker of the host until threat clears.',
  paramsSchema: REFLEX_PARAMS_SCHEMA as unknown as Record<string, unknown>,
  interruptible: true,
  maxRuntimeMs: 16000,
  cleanupMs: 500,
  preconditions: (): PreconditionResult => ({ ok: true, reasons: [] }),
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    const targetId = params?.targetId;
    const target = targetId != null ? bot.entities?.[targetId] : null;
    if (!target) return { ok: false, reason: 'attacker_gone' };
    const durationMs = params?.durationMs ?? 1200;
    const { usedNvn } = await runBoundedReflexCombat(ctx, target, durationMs, signal);
    return {
      ok: true,
      data: { targeted: targetId, durationMs, ...(usedNvn ? { controller: 'nvn_policy' } : {}) },
    };
  },
  cancel(ctx): void {
    clearNvnCombatControls(ctx.bot);
    stopPvp(ctx.bot);
  },
};

const unstuckSkill: SkillDefinition<{ durationMs?: number }> = {
  id: REFLEX_SKILL_IDS.unstuck,
  title: 'Reflex: unstuck',
  description: 'Brief jump/left/back nudge after measured movement without progress.',
  paramsSchema: REFLEX_PARAMS_SCHEMA as unknown as Record<string, unknown>,
  interruptible: true,
  maxRuntimeMs: 2000,
  cleanupMs: 200,
  preconditions: (): PreconditionResult => ({ ok: true, reasons: [] }),
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    const durationMs = params?.durationMs ?? 300;
    if (bot?.isSleeping && typeof bot?.wake === 'function') {
      try {
        await Promise.race([
          Promise.resolve(bot.wake()),
          new Promise((resolve) => setTimeout(resolve, 1000)),
        ]);
      } catch {
        // ignore wake failure and continue unstuck nudge
      }
    }
    bot.setControlState?.('jump', true);
    bot.setControlState?.('left', true);
    bot.setControlState?.('back', true);
    try {
      await sleepAbortable(durationMs, signal);
      return { ok: true, data: { durationMs } };
    } finally {
      bot.setControlState?.('jump', false);
      bot.setControlState?.('left', false);
      bot.setControlState?.('back', false);
    }
  },
  cancel(ctx): void {
    const bot: any = ctx.bot;
    bot.setControlState?.('jump', false);
    bot.setControlState?.('left', false);
    bot.setControlState?.('back', false);
  },
};

const selfDefenseSkill: SkillDefinition<{ targetId?: number; durationMs?: number }> = {
  id: REFLEX_SKILL_IDS.selfDefense,
  title: 'Reflex: self defense',
  description: 'Reselect a hostile within 6 blocks and fight continuously until threat clears.',
  paramsSchema: REFLEX_PARAMS_SCHEMA as unknown as Record<string, unknown>,
  interruptible: true,
  maxRuntimeMs: 16000,
  cleanupMs: 500,
  preconditions: (): PreconditionResult => ({ ok: true, reasons: [] }),
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    // Re-select within 16 blocks so ranged attackers (skeleton/phantom) stay locked.
    const target =
      (params?.targetId != null ? bot.entities?.[params.targetId] : null) ??
      nearestCombatThreat(ctx.bot, 10, 16, { hostPlayer: ctx.hostPlayer });
    if (!target) return { ok: false, reason: 'no_hostile' };
    const durationMs = params?.durationMs ?? 1200;
    const { usedNvn } = await runBoundedReflexCombat(ctx, target, durationMs, signal);
    return {
      ok: true,
      data: { targeted: target.id, durationMs, ...(usedNvn ? { controller: 'nvn_policy' } : {}) },
    };
  },
  cancel(ctx): void {
    clearNvnCombatControls(ctx.bot);
    stopPvp(ctx.bot);
  },
};

const cowardiceSkill: SkillDefinition<{ targetId?: number; durationMs?: number }> = {
  id: REFLEX_SKILL_IDS.cowardice,
  title: 'Reflex: cowardice',
  description: 'Flee for 3 s when badly hurt and a hostile is within 10 blocks.',
  paramsSchema: REFLEX_PARAMS_SCHEMA as unknown as Record<string, unknown>,
  interruptible: true,
  maxRuntimeMs: 5000,
  cleanupMs: 500,
  preconditions: (): PreconditionResult => ({ ok: true, reasons: [] }),
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    const target =
      (params?.targetId != null ? bot.entities?.[params.targetId] : null) ?? nearestHostile(ctx.bot, 10);
    if (!target) return { ok: false, reason: 'no_hostile' };
    await fleeAwayFrom(ctx, signal, target.position, params?.durationMs ?? 3000);
    return { ok: true, data: { fledFrom: target.id } };
  },
  cancel(ctx): void {
    clearBodyControls(ctx.bot);
  },
};

const regroupSkill: SkillDefinition<{ distance?: number; durationMs?: number }> = {
  id: REFLEX_SKILL_IDS.regroup,
  title: 'Reflex: regroup',
  description: 'Follow the host within 4 blocks for 2 s (pathfinder when available).',
  paramsSchema: REFLEX_PARAMS_SCHEMA as unknown as Record<string, unknown>,
  interruptible: true,
  maxRuntimeMs: 4000,
  cleanupMs: 500,
  preconditions: (): PreconditionResult => ({ ok: true, reasons: [] }),
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    const host = hostEntity(ctx.bot, ctx.hostPlayer);
    if (!host?.position) return { ok: false, reason: 'host_not_visible' };
    const range = params?.distance ?? 4;
    const durationMs = params?.durationMs ?? 2000;
    const goals = loadGoals();
    if (goals && bot.pathfinder?.setGoal) {
      try {
        applyRestrictedMovements(ctx.bot);
        bot.pathfinder.setGoal(new goals.GoalNear(host.position.x, host.position.y, host.position.z, range));
        await sleepAbortable(durationMs, signal);
        return { ok: true, data: { mode: 'pathfinder', range } };
      } finally {
        try {
          bot.pathfinder.setGoal(null);
        } catch {
          // ignore
        }
      }
    }
    // Fallback for bodies without pathfinder: keep facing and walking at the
    // host for the bounded duration.
    bot.setControlState?.('forward', true);
    try {
      await sleepAbortable(durationMs, signal);
      return { ok: true, data: { mode: 'controls', range } };
    } finally {
      bot.setControlState?.('forward', false);
    }
  },
  cancel(ctx): void {
    const bot: any = ctx.bot;
    try {
      bot.pathfinder?.setGoal?.(null);
    } catch {
      // ignore
    }
    clearBodyControls(ctx.bot);
  },
};

function loadGoals(): any | null {
  try {
    const mod = require('mineflayer-pathfinder') as any;
    return mod?.goals ?? null;
  } catch {
    return null;
  }
}

export const REFLEX_SKILLS: readonly SkillDefinition<any>[] = [
  selfPreservationSkill,
  guardHostSkill,
  unstuckSkill,
  selfDefenseSkill,
  cowardiceSkill,
  regroupSkill,
];

export const REFLEX_SKILLS_BY_ID: ReadonlyMap<string, SkillDefinition<any>> = new Map(
  REFLEX_SKILLS.map((skill) => [skill.id, skill]),
);

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

export interface ReflexDeps {
  bot: Bot;
  /** Interface, not the concrete TaskScheduler: keeps the engine testable. */
  scheduler: SchedulerPort;
  hostPlayer: string;
  telemetry?: TelemetrySink;
  log?: (message: string, extra?: Record<string, unknown>) => void;
  now?: () => number;
  intervalMs?: number;
  /** Explicit escape hatch for at-or-below reflexes to preempt a Player task. */
  reflexOverridesPlayer?: boolean;
  /** Gate for regroup (the runtime supplies the current intent's movement flag). */
  movementAllowed?: () => boolean;
  /** Max continuous combat engagement window for guardHost / selfDefense (ms). */
  combatDurationMs?: number;
}

interface ActiveReflex {
  name: ReflexName;
  priority: number;
  taskId: string;
  startedAt: number;
  until: number;
  targetId?: number;
}

interface Candidate {
  name: ReflexName;
  priority: number;
  interrupt: 'all' | 'at-or-below';
  skillId: string;
  params: Record<string, unknown>;
  durationMs: number;
  targetId?: number;
  /** guardHost may bypass its cooldown for a new confirmed attacker. */
  bypassCooldown?: boolean;
}

const REFLEX_SKILL_PRIORITY = new Map<string, number>([
  [REFLEX_SKILL_IDS.selfPreservation, REFLEX_PRIORITIES[SELF_PRESERVATION]],
  [REFLEX_SKILL_IDS.guardHost, REFLEX_PRIORITIES[GUARD_HOST]],
  [REFLEX_SKILL_IDS.unstuck, REFLEX_PRIORITIES[UNSTUCK]],
  [REFLEX_SKILL_IDS.selfDefense, REFLEX_PRIORITIES[SELF_DEFENSE]],
  [REFLEX_SKILL_IDS.cowardice, REFLEX_PRIORITIES[COWARDICE]],
  [REFLEX_SKILL_IDS.regroup, REFLEX_PRIORITIES[REGROUP]],
]);

export class ReflexEngine {
  private readonly deps: ReflexDeps;
  private readonly now: () => number;
  private timer: NodeJS.Timeout | null = null;
  private unsubscribeTaskEnd: (() => void) | null = null;
  private started = false;
  private active: ActiveReflex | null = null;
  private pendingReflex: { taskId: string; name: ReflexName; priority: number } | null = null;
  private readonly cooldowns = new Map<ReflexName, number>();
  private readonly hurtMemory = new Map<number, { id: number; name: string; at: number }>();
  private selfHurtMemory: { at: number; sourceId?: number } | null = null;
  private lastEvent: { name: string; at: number } | null = null;
  private lastEventAt = 0;
  private lastProgressAt = 0;
  private lastProgressPos: { x: number; y: number; z: number } | null = null;
  private lastTickAt = 0;
  private regroupBackoffIndex = 0;
  private taskSeq = 0;
  private readonly boundHandlers: Array<{ event: string; handler: (...args: any[]) => void }> = [];

  constructor(deps: ReflexDeps) {
    this.deps = deps;
    this.now = deps.now ?? Date.now;
  }

  start(): void {
    if (this.started) return;
    this.started = true;
    this.listen('entityHurt', (entity: any, source: any) => {
      this.onEvent('entityHurt', { entity, source });
      this.evaluate();
    });
    this.listen('health', () => {
      this.onEvent('health', (this.bot as any).health);
      this.evaluate();
    });
    this.listen('death', () => {
      this.onEvent('death');
      this.evaluate();
    });
    this.listen('respawn', () => {
      this.onEvent('respawn');
      this.evaluate();
    });
    this.listen('breath', () => {
      this.onEvent('breath', (this.bot as any).oxygenLevel);
      this.evaluate();
    });
    this.listen('entityDead', (entity: any) => {
      this.onEvent('entityDead', entity);
      this.evaluate();
    });
    this.listen('entityGone', (entity: any) => {
      this.onEvent('entityGone', entity);
      this.evaluate();
    });
    this.listen('physicsTick', () => {
      this.onEvent('physicsTick');
      this.evaluate();
    });
    this.unsubscribeTaskEnd = this.deps.scheduler.onTaskEnd((result) => this.handleTaskEnd(result));
    this.timer = setInterval(() => this.evaluate(), this.deps.intervalMs ?? DEFAULT_REFLEX_INTERVAL_MS);
    this.timer.unref?.();
  }

  stop(): void {
    if (!this.started) return;
    this.started = false;
    const bot: any = this.bot;
    for (const { event, handler } of this.boundHandlers) {
      try {
        bot.removeListener?.(event, handler);
      } catch {
        // ignore
      }
    }
    this.boundHandlers.length = 0;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    if (this.unsubscribeTaskEnd) {
      this.unsubscribeTaskEnd();
      this.unsubscribeTaskEnd = null;
    }
    this.active = null;
    this.pendingReflex = null;
  }

  /**
   * Closes a reflex's takeover window as soon as its scheduler task ends and
   * applies the documented regroup failure backoff (1/2/5/15/30 s).
   */
  private handleTaskEnd(result: TaskResult): void {
    const active = this.active;
    if (active && active.taskId === result.taskId) this.active = null;
    if (this.pendingReflex && this.pendingReflex.taskId === result.taskId) {
      this.pendingReflex = null;
    }
    if (result.skillId === REFLEX_SKILL_IDS.selfPreservation) {
      // Enforce post-completion breathing room so fleeing in water/low HP does
      // not re-enter every 50ms immediately after a 1.5s cycle ends.
      const now = this.now();
      const prev = this.cooldowns.get(SELF_PRESERVATION) ?? 0;
      this.cooldowns.set(SELF_PRESERVATION, Math.max(prev, now + REFLEX_COOLDOWNS_MS[SELF_PRESERVATION]));
      return;
    }
    if (result.skillId !== REFLEX_SKILL_IDS.regroup) return;
    if (result.status === 'success') {
      this.regroupBackoffIndex = 0;
    } else {
      this.bumpRegroupBackoff(this.now());
    }
  }

  /** Marks the raw event time before evaluation; never evaluates on its own. */
  onEvent(name: string, payload?: unknown): void {
    const at = this.now();
    this.lastEventAt = at;
    this.lastEvent = { name, at };
    if (name === 'entityHurt') {
      const parts = parseHurtPayload(payload);
      if (parts.entity) {
        if (parts.source) this.rememberHurt(parts.entity, parts.source, at);
        const selfId = (this.bot as any).entity?.id;
        if (selfId != null && parts.entity.id === selfId) {
          const srcId = typeof parts.source?.id === 'number' && parts.source.id !== selfId ? parts.source.id : undefined;
          this.selfHurtMemory = { at, ...(srcId != null ? { sourceId: srcId } : {}) };
        }
      }
    } else if (name === 'death' || name === 'respawn') {
      this.active = null;
      this.pendingReflex = null;
      this.selfHurtMemory = null;
      if (name === 'death') this.cooldowns.set(SELF_PRESERVATION, at + 1500);
    } else if (name === 'physicsTick') {
      const now = at;
      if (now - this.lastTickAt >= 1000) this.lastTickAt = now;
    }
  }

  evaluate(): void {
    if (!this.started) return;
    const now = this.now();
    const eventAt = this.lastEventAt > 0 ? this.lastEventAt : now;
    const latencyMs = Math.max(0, now - eventAt);

    if (this.active && now >= this.active.until) {
      const current = this.safeCurrentTask();
      const stillRunning = current?.taskId === this.active.taskId;
      const stillQueued = this.pendingReflex?.taskId === this.active.taskId && this.safeQueueDepth() > 0;
      if (!stillRunning && !stillQueued) {
        this.active = null;
      }
    }
    if (this.pendingReflex && this.safeQueueDepth() === 0 && this.safeCurrentTask()?.taskId !== this.pendingReflex.taskId) {
      this.pendingReflex = null;
    }

    // Ordered by internal priority with guardHost before unstuck (both 1).
    // At most one reflex may *start* per evaluation; candidates whose gates
    // reject them (cooldown / takeover rule) do not prevent a lower-priority
    // reflex from being considered. Once a candidate is attempted, this call
    // never falls through to a second reflex, even when the submission fails
    // (documented selfPreservation ordering).
    for (const build of this.candidateBuilders()) {
      const candidate = build();
      if (!candidate) continue;
      if (!this.passesGate(candidate, now)) continue;
      this.attempt(candidate, now, latencyMs);
      return;
    }
  }

  // -- triggers ------------------------------------------------------------

  private candidateBuilders(): Array<() => Candidate | null> {
    // GuardHost is deliberately before unstuck at the same internal priority.
    return [
      () => this.triggerSelfPreservation(),
      () => this.triggerGuardHost(),
      () => this.triggerUnstuck(),
      () => this.triggerSelfDefense(),
      () => this.triggerCowardice(),
      () => this.triggerRegroup(),
    ];
  }

  /** Cooldown, one-per-evaluation and takeover rule gates. */
  private passesGate(candidate: Candidate, now: number): boolean {
    const active = this.active;
    if (active) {
      if (active.name === candidate.name && now < active.until) return false;
      // Only a strictly smaller internal number may take over.
      if (active.name !== candidate.name && candidate.priority >= active.priority) return false;
    }
    // Never pile equal/lower-priority reflexes into the scheduler queue behind
    // a currently running or already-queued reflex task.
    const current = this.safeCurrentTask();
    if (current && current.origin === 'reflex') {
      const currentPriority = REFLEX_SKILL_PRIORITY.get(current.skillId) ?? 0;
      if (candidate.priority >= currentPriority) return false;
    }
    if (this.pendingReflex && this.safeQueueDepth() > 0 && candidate.priority >= this.pendingReflex.priority) {
      return false;
    }
    const cooldownUntil = this.cooldowns.get(candidate.name) ?? 0;
    if (now < cooldownUntil && !candidate.bypassCooldown) return false;
    if (!this.canInterruptCurrent(candidate)) {
      this.telemetry('reflex:blocked', { name: candidate.name, reason: 'current-task-priority' });
      return false;
    }
    return true;
  }

  private triggerSelfPreservation(): Candidate | null {
    const bot: any = this.bot;
    const health = numberOr(bot.health, 20);
    if (health <= 0) return null;
    const food = numberOr(bot.food, 20);
    const oxygen = numberOr(bot.oxygenLevel, 20);
    const water = readWaterState(this.deps.bot);
    const burning = readBurningFlag(this.deps.bot);
    const lava = isInLava(this.deps.bot);
    // Only consider reachable/unobstructed hostiles as immediate threats for panic flee.
    const rawThreat = nearestHostile(this.deps.bot, 12);
    const threat =
      rawThreat &&
      hasLineOfSight(this.deps.bot, bot.entity?.position, rawThreat.position) &&
      Math.abs((rawThreat.position?.y ?? 0) - (bot.entity?.position?.y ?? 0)) < 3.5
        ? rawThreat
        : null;
    const fed = hasFood(this.deps.bot);
    // Mineflayer rejects bot.consume() with "Food is full" at food >= 19; never loop on eat when full.
    const canEat = fed && food <= 18;

    let mode: string | null = null;
    if (lava) mode = 'lava';
    else if ((water.inWater || water.headInWater) && oxygen <= 10) mode = 'oxygen';
    else if (burning === true) mode = 'flee';
    else if (canEat && (health <= 8 || food <= 16)) mode = 'eat';
    else if ((health <= 8 || food <= 10) && threat) mode = 'flee';

    // The hungry branch is attempted first and returns even if eating fails.
    if (!mode) return null;
    const durationMs = mode === 'lava' ? 4000 : mode === 'oxygen' ? 4000 : mode === 'eat' ? 1500 : 1500;
    return {
      name: SELF_PRESERVATION,
      priority: REFLEX_PRIORITIES[SELF_PRESERVATION],
      interrupt: 'all',
      skillId: REFLEX_SKILL_IDS.selfPreservation,
      params: { mode, durationMs, ...(threat ? { targetId: threat.id } : {}) },
      durationMs,
    };
  }

  private triggerGuardHost(): Candidate | null {
    const host = hostEntity(this.deps.bot, this.deps.hostPlayer);
    if (!host?.position) return null;
    const self = (this.bot as any).entity;
    if (!self?.position) return null;
    if (distance(self.position, host.position) > 12) return null;

    const now = this.now();
    let confirmed: { id: number; name: string } | null = null;
    for (const memory of this.hurtMemory.values()) {
      if (now - memory.at > HURT_MEMORY_MS) continue;
      const entity = (this.bot as any).entities?.[memory.id];
      // The attacker must still be loaded; never guess the nearest mob.
      if (!entity) continue;
      if (isPassiveEntity(this.deps.bot, entity)) continue;
      confirmed = { id: memory.id, name: memory.name };
      break;
    }
    if (!confirmed) return null;

    const cooldownUntil = this.cooldowns.get(GUARD_HOST) ?? 0;
    const bypassCooldown =
      now < cooldownUntil &&
      (!this.active || this.active.name !== GUARD_HOST || this.active.targetId !== confirmed.id);

    const durationMs = this.deps.combatDurationMs ?? REFLEX_DURATIONS_MS[GUARD_HOST];
    return {
      name: GUARD_HOST,
      priority: REFLEX_PRIORITIES[GUARD_HOST],
      interrupt: 'all',
      skillId: REFLEX_SKILL_IDS.guardHost,
      params: { targetId: confirmed.id, durationMs },
      durationMs,
      targetId: confirmed.id,
      bypassCooldown,
    };
  }

  private triggerUnstuck(): Candidate | null {
    const now = this.now();
    const position = (this.bot as any).entity?.position;
    if (!position) return null;
    const pathfinder = (this.bot as any).pathfinder;
    const velocity = (this.bot as any).entity?.velocity;
    const moving =
      pathfinder?.isMoving?.() === true ||
      Boolean((this.bot as any).getControlState?.('forward')) ||
      Math.hypot(velocity?.x ?? 0, velocity?.z ?? 0) > 0.05;

    if (!moving) {
      // Reset progress baseline whenever stationary so starting a new walk
      // never falsely trips unstuck 50ms later.
      this.lastProgressPos = { x: position.x, y: position.y, z: position.z };
      this.lastProgressAt = now;
      return null;
    }
    if (!this.lastProgressPos) {
      this.lastProgressPos = { x: position.x, y: position.y, z: position.z };
      this.lastProgressAt = now;
      return null;
    }
    if (now - this.lastProgressAt < UNSTUCK_WINDOW_MS) return null;
    const progress = distance(this.lastProgressPos, position);
    const stuck = progress <= UNSTUCK_PROGRESS_BLOCKS;
    this.lastProgressPos = { x: position.x, y: position.y, z: position.z };
    this.lastProgressAt = now;
    if (!stuck) return null;
    return {
      name: UNSTUCK,
      priority: REFLEX_PRIORITIES[UNSTUCK],
      interrupt: 'at-or-below',
      skillId: REFLEX_SKILL_IDS.unstuck,
      params: { durationMs: 300 },
      durationMs: 300,
    };
  }

  private triggerSelfDefense(): Candidate | null {
    if (numberOr((this.bot as any).health, 20) <= 0) return null;
    const now = this.now();
    let target: any = null;
    const recentHurt = this.selfHurtMemory && now - this.selfHurtMemory.at <= SELF_HURT_RETALIATE_MS
      ? this.selfHurtMemory
      : null;
    // If the bot was recently hit (e.g., shot by a skeleton from 12-16 blocks away),
    // immediately retaliate against the confirmed shooter if reachable.
    if (recentHurt) {
      if (recentHurt.sourceId != null) {
        const src = (this.bot as any).entities?.[recentHurt.sourceId];
        if (src && src.position && isHostileEntity(this.deps.bot, src)) {
          const check = assessCombatEngagement(this.deps.bot, src, {
            hostPlayer: this.deps.hostPlayer,
            recentlyHurtBy: true,
            meleeRadius: 12,
            rangedRadius: 20,
            nowMs: now,
          });
          if (check.engage) target = src;
        }
      }
      if (!target) {
        target = nearestCombatThreat(this.deps.bot, 12, SELF_DEFENSE_RANGED_RADIUS, {
          hostPlayer: this.deps.hostPlayer,
          recentlyHurtSourceId: recentHurt.sourceId,
          recentlyHurtAny: true,
          nowMs: now,
        });
      }
    }
    if (!target) {
      target = nearestCombatThreat(this.deps.bot, SELF_DEFENSE_MELEE_RADIUS, SELF_DEFENSE_RANGED_RADIUS, {
        hostPlayer: this.deps.hostPlayer,
        nowMs: now,
      });
    }
    if (!target) return null;
    const durationMs = this.deps.combatDurationMs ?? REFLEX_DURATIONS_MS[SELF_DEFENSE];
    return {
      name: SELF_DEFENSE,
      priority: REFLEX_PRIORITIES[SELF_DEFENSE],
      interrupt: 'all',
      skillId: REFLEX_SKILL_IDS.selfDefense,
      params: { targetId: target.id, durationMs },
      durationMs,
      targetId: target.id,
    };
  }

  private triggerCowardice(): Candidate | null {
    const health = numberOr((this.bot as any).health, 20);
    if (health <= 0 || health > 6) return null;
    const raw = nearestHostile(this.deps.bot, 10);
    const selfPos = (this.bot as any).entity?.position;
    const threat =
      raw &&
      selfPos &&
      raw.position &&
      Math.abs(raw.position.y - selfPos.y) < 3.5 &&
      hasLineOfSight(this.deps.bot, selfPos, raw.position)
        ? raw
        : null;
    if (!threat) return null;
    return {
      name: COWARDICE,
      priority: REFLEX_PRIORITIES[COWARDICE],
      interrupt: 'all',
      skillId: REFLEX_SKILL_IDS.cowardice,
      params: { targetId: threat.id, durationMs: 3000 },
      durationMs: 3000,
      targetId: threat.id,
    };
  }

  private triggerRegroup(): Candidate | null {
    if (this.deps.movementAllowed && !this.deps.movementAllowed()) return null;
    // Never preempt a task that is already moving toward the host or traveling to
    // an explicit destination (e.g. player "回家拿斧头" travel, go_to_host, follow),
    // and do not fight selfPreservation(oxygen) while the bot is still swimming in water.
    const current = this.safeCurrentTask();
    if (
      current &&
      (current.skillId === 'go_to_host' || current.skillId === 'follow' || current.skillId === 'travel')
    ) {
      return null;
    }
    if (readWaterState(this.deps.bot).inWater) {
      return null;
    }
    const host = hostEntity(this.deps.bot, this.deps.hostPlayer);
    const self = (this.bot as any).entity?.position;
    if (!host?.position || !self) return null;
    const d = horizontalDistance(self, host.position);
    if (d < 24) return null;
    if (d > 128) {
      // Too far to walk: back off for 30 s instead of chasing.
      this.cooldowns.set(REGROUP, this.now() + 30000);
      return null;
    }
    return {
      name: REGROUP,
      priority: REFLEX_PRIORITIES[REGROUP],
      interrupt: 'at-or-below',
      skillId: REFLEX_SKILL_IDS.regroup,
      params: { distance: 4, durationMs: 2000 },
      durationMs: 2000,
    };
  }

  // -- submission ----------------------------------------------------------

  private attempt(candidate: Candidate, now: number, latencyMs: number): void {
    const taskId = `reflex-${candidate.name}-${now}-${++this.taskSeq}`;
    const submission: TaskSubmission = {
      taskId,
      skillId: candidate.skillId,
      params: candidate.params,
      priority: PRIORITY.Reflex as Priority,
      origin: 'reflex',
      interrupt: candidate.interrupt,
    };
    let accepted = false;
    try {
      const outcome = this.deps.scheduler.submit(submission);
      accepted = outcome.accepted;
      if (!outcome.accepted) {
        this.log('reflex submission rejected', { name: candidate.name, reasons: outcome.reasons });
      }
    } catch (err) {
      this.log('reflex submission threw', { name: candidate.name, error: this.errorText(err) });
    }

    if (!accepted) {
      this.telemetry('reflex:submit-rejected', { name: candidate.name, latencyMs });
      if (candidate.name === REGROUP) this.bumpRegroupBackoff(now);
      return;
    }

    this.active = {
      name: candidate.name,
      priority: candidate.priority,
      taskId,
      startedAt: now,
      until: now + candidate.durationMs,
      ...(candidate.targetId != null ? { targetId: candidate.targetId } : {}),
    };
    this.pendingReflex = { taskId, name: candidate.name, priority: candidate.priority };
    this.cooldowns.set(candidate.name, now + REFLEX_COOLDOWNS_MS[candidate.name]);
    if (candidate.name === REGROUP) this.regroupBackoffIndex = 0;
    this.telemetry('reflex:start', {
      name: candidate.name,
      priority: candidate.priority,
      taskId,
      latencyMs,
      interrupt: candidate.interrupt,
    });
  }

  private canInterruptCurrent(candidate: Candidate): boolean {
    if (candidate.interrupt === 'all') return true;
    const current = this.safeCurrentTask();
    if (!current || current.origin === 'reflex') return true;
    if (this.deps.reflexOverridesPlayer) return true;
    return current.priority >= PRIORITY.Arbiter;
  }

  private bumpRegroupBackoff(now: number): void {
    const index = Math.min(this.regroupBackoffIndex, REGROUP_BACKOFF_MS.length - 1);
    const wait = REGROUP_BACKOFF_MS[index] ?? 30000;
    this.regroupBackoffIndex = Math.min(this.regroupBackoffIndex + 1, REGROUP_BACKOFF_MS.length - 1);
    this.cooldowns.set(REGROUP, now + wait);
  }

  private rememberHurt(entity: any, source: any, at: number): void {
    const host = hostEntity(this.deps.bot, this.deps.hostPlayer);
    const hostId = host?.id;
    const targetId = entity?.id;
    const isHostHit = (hostId != null && targetId === hostId) || entity?.username === this.deps.hostPlayer;
    if (!isHostHit) return;
    // Only a confirmed source is remembered. An unknown source must not clear
    // the previous confirmed attacker inside the 3 s memory window.
    if (!source || typeof source.id !== 'number' || source.id === (this.bot as any).entity?.id) return;
    this.hurtMemory.set(source.id, { id: source.id, name: String(source.name ?? 'unknown'), at });
    // Drop stale entries.
    for (const [id, memory] of this.hurtMemory) {
      if (at - memory.at > HURT_MEMORY_MS) this.hurtMemory.delete(id);
    }
  }

  // -- plumbing ------------------------------------------------------------

  private listen(event: string, handler: (...args: any[]) => void): void {
    const bot: any = this.bot;
    if (typeof bot?.on !== 'function') return;
    bot.on(event, handler);
    this.boundHandlers.push({ event, handler });
  }

  private get bot(): Bot {
    return this.deps.bot;
  }

  private safeCurrentTask(): { taskId: string; skillId: string; priority: number; origin: string; startedAt: number } | null {
    try {
      const current = this.deps.scheduler.state?.()?.current;
      return current ?? null;
    } catch {
      return null;
    }
  }

  private safeQueueDepth(): number {
    try {
      const depth = this.deps.scheduler.state?.()?.queueDepth;
      return typeof depth === 'number' && Number.isFinite(depth) ? depth : 0;
    } catch {
      return 0;
    }
  }

  private telemetry(kind: string, data: Record<string, unknown>): void {
    this.deps.telemetry?.mark(kind, data);
  }

  private log(message: string, extra?: Record<string, unknown>): void {
    this.deps.log?.(message, extra);
  }

  private errorText(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
  }
}

function parseHurtPayload(payload: unknown): { entity: any; source: any } {
  if (Array.isArray(payload)) return { entity: payload[0], source: payload[1] };
  if (payload && typeof payload === 'object') {
    const record = payload as Record<string, unknown>;
    if ('entity' in record || 'source' in record) {
      return { entity: record.entity, source: record.source };
    }
    return { entity: payload, source: null };
  }
  return { entity: null, source: null };
}

function numberOr(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}
