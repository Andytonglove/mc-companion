/**
 * Finding, crafting and safely placing the single 3x3 crafting table
 * (spec 7.5; used by `craft_item` and `place_block`).
 *
 * Placement is placed at most once, never retried after an ambiguous native
 * timeout, and only reported when both the world block and the inventory
 * consumption can be confirmed.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext } from '../core/types.js';
import { Vec3 } from 'vec3';
import { registry, stripNamespace } from './params.js';
import { ensureNotAborted, sleepAbortable, tracked } from './abortable.js';
import {
  countItem,
  countMap,
  createRecipeProvider,
  findInventoryItem,
  planCrafting,
} from './craftingSupport.js';
import { pathfinderGoals } from './miningSupport.js';

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface TableCandidate {
  position: Vec3;
  distance: number;
}

export interface PlacementTarget {
  position: Vec3;
  support: unknown;
  distanceToReference: number;
  distanceToBot: number;
}

export interface PlaceTableResult {
  ok: boolean;
  created: boolean;
  position: Vec3 | null;
  effectState: 'known' | 'unknown';
  reason?: string;
}

export interface EnsureTableResult extends PlaceTableResult {
  /** The reusable table item had to be crafted from planks/logs. */
  crafted: boolean;
}

const TABLE = 'crafting_table';
const CANDIDATE_LIMIT = 16;
export const TABLE_REUSE_RADIUS = 14;

export interface OwnedCraftingTable {
  x: number;
  y: number;
  z: number;
  placedAt: number;
}

const ownedTables = new WeakMap<object, OwnedCraftingTable>();

/** Remembers the most recent crafting table placed by this bot so it can be packed up when idle. */
export function noteOwnedCraftingTable(bot: Bot, position: Vec3Like, now = Date.now()): void {
  ownedTables.set(bot as unknown as object, {
    x: Math.floor(position.x),
    y: Math.floor(position.y),
    z: Math.floor(position.z),
    placedAt: now,
  });
}

export function getOwnedCraftingTable(bot: Bot): OwnedCraftingTable | null {
  return ownedTables.get(bot as unknown as object) ?? null;
}

export function clearOwnedCraftingTable(bot: Bot): void {
  ownedTables.delete(bot as unknown as object);
}

function blockAt(bot: Bot, position: Vec3Like): any {
  try {
    return (bot as any).blockAt(new Vec3(position.x, position.y, position.z)) ?? null;
  } catch {
    return null;
  }
}

export function isAirBlock(block: any): boolean {
  if (!block || typeof block.name !== 'string') return false;
  const name = stripNamespace(block.name);
  return name === 'air' || name === 'cave_air' || name === 'void_air';
}

export function isLiquidBlock(block: any): boolean {
  if (!block || typeof block.name !== 'string') return false;
  const name = stripNamespace(block.name);
  if (name === 'water' || name === 'lava') return true;
  return block.liquid === true;
}

export function isSolidBlock(block: any): boolean {
  if (!block || typeof block.name !== 'string') return false;
  if (isAirBlock(block)) return false;
  if (isLiquidBlock(block)) return false;
  if (block.boundingBox === 'empty') return false;
  return true;
}

export function isGravityDangerBlock(name: unknown): boolean {
  if (typeof name !== 'string') return false;
  const bare = stripNamespace(name);
  if (bare === 'sand' || bare === 'red_sand' || bare === 'gravel') return true;
  if (bare === 'pointed_dripstone') return true;
  if (bare === 'anvil' || bare === 'chipped_anvil' || bare === 'damaged_anvil') return true;
  return bare.endsWith('_concrete_powder');
}

export function entityOverlapsBlock(bot: Bot, position: Vec3Like): boolean {
  const entities = (bot as any).entities ?? {};
  const self = (bot as any).entity;
  for (const entity of Object.values(entities) as any[]) {
    if (!entity || entity === self) continue;
    if (!entity.position) continue;
    const dx = Math.abs(entity.position.x - (position.x + 0.5));
    const dz = Math.abs(entity.position.z - (position.z + 0.5));
    if (dx > 0.9 || dz > 0.9) continue;
    const height = typeof entity.height === 'number' ? entity.height : 1.8;
    const top = entity.position.y + height;
    if (top > position.y && entity.position.y < position.y + 1) return true;
  }
  return false;
}

function isBotBodyBlock(bot: Bot, position: Vec3Like): boolean {
  const self = (bot as any).entity?.position;
  if (!self) return false;
  const feet = { x: Math.floor(self.x), y: Math.floor(self.y), z: Math.floor(self.z) };
  const head = { x: feet.x, y: feet.y + 1, z: feet.z };
  return (
    (position.x === feet.x && position.y === feet.y && position.z === feet.z) ||
    (position.x === head.x && position.y === head.y && position.z === head.z)
  );
}

/**
 * Candidate tables for reuse: up to 16 within `range` blocks of the bot,
 * nearest first. Loaded chunks only (a missing block is not a table).
 */
export function findCraftingTables(bot: Bot, range = 6, limit = CANDIDATE_LIMIT): TableCandidate[] {
  const def = registry.blocksByName[TABLE];
  if (!def) return [];
  let positions: Vec3Like[] = [];
  const findBlocks = (bot as any).findBlocks;
  if (typeof findBlocks !== 'function') return [];
  try {
    positions = findBlocks.call(bot, {
      matching: def.id,
      maxDistance: range,
      count: Math.max(1, Math.min(CANDIDATE_LIMIT, limit * 2)),
    }) ?? [];
  } catch {
    return [];
  }
  const self = (bot as any).entity?.position ?? { x: 0, y: 0, z: 0 };
  const out: TableCandidate[] = [];
  for (const raw of positions) {
    if (!raw) continue;
    const block = blockAt(bot, raw);
    if (!block || stripNamespace(block.name) !== TABLE) continue;
    const distance = Math.hypot(raw.x - self.x, raw.y - self.y, raw.z - self.z);
    out.push({ position: new Vec3(raw.x, raw.y, raw.z), distance });
  }
  out.sort((a, b) => a.distance - b.distance);
  return out.slice(0, Math.min(CANDIDATE_LIMIT, limit));
}

export function nearestCraftingTable(bot: Bot, range = 6): TableCandidate | null {
  return findCraftingTables(bot, range)[0] ?? null;
}

/**
 * Finds an empty, supported, entity-free cell within `maxDistance` of the
 * reference point and within touch range of the bot. Table placement uses a
 * maximum range (place_block semantics), unlike the shelter's minimum
 * clearance.
 */
export function choosePlacementTarget(
  bot: Bot,
  reference: Vec3Like,
  maxDistance: number,
): PlacementTarget | null {
  const rx = Math.floor(reference.x);
  const ry = Math.floor(reference.y);
  const rz = Math.floor(reference.z);
  const self = (bot as any).entity?.position ?? { x: 0, y: 0, z: 0 };
  const candidates: Array<{ position: Vec3; dRef: number; dBot: number }> = [];
  for (let dx = -maxDistance; dx <= maxDistance; dx++) {
    for (let dz = -maxDistance; dz <= maxDistance; dz++) {
      const distance = Math.hypot(dx, dz);
      if (distance < 0.9 || distance > maxDistance) continue;
      const position = new Vec3(rx + dx, ry, rz + dz);
      const dRef = Math.hypot(position.x + 0.5 - reference.x, position.z + 0.5 - reference.z);
      if (dRef > maxDistance) continue;
      const dBot = Math.hypot(position.x + 0.5 - self.x, position.y + 0.5 - self.y, position.z + 0.5 - self.z);
      if (dBot > 10) continue;
      if (isBotBodyBlock(bot, position)) continue;
      const block = blockAt(bot, position);
      if (!isAirBlock(block)) continue;
      const support = blockAt(bot, { x: position.x, y: position.y - 1, z: position.z });
      if (!isSolidBlock(support)) continue;
      if (isGravityDangerBlock((support as any)?.name)) continue;
      const above = blockAt(bot, { x: position.x, y: position.y + 1, z: position.z });
      if (!isAirBlock(above)) continue;
      if (entityOverlapsBlock(bot, position)) continue;
      candidates.push({ position, dRef, dBot });
    }
  }
  candidates.sort((a, b) => {
    if (a.dBot !== b.dBot) return a.dBot - b.dBot;
    if (a.dRef !== b.dRef) return a.dRef - b.dRef;
    if (a.position.x !== b.position.x) return a.position.x - b.position.x;
    return a.position.z - b.position.z;
  });
  const best = candidates[0];
  if (!best) return null;
  return {
    position: best.position,
    support: blockAt(bot, { x: best.position.x, y: best.position.y - 1, z: best.position.z }),
    distanceToReference: best.dRef,
    distanceToBot: best.dBot,
  };
}

function withTimeout<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`${label}_timeout`)), ms);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (err: unknown) => {
        clearTimeout(timer);
        reject(err instanceof Error ? err : new Error(String(err)));
      },
    );
  });
}

function waitFor<T>(
  probe: () => T | null,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<T | null> {
  return new Promise<T | null>((resolve, reject) => {
    const started = Date.now();
    const tick = (): void => {
      if (signal.aborted) {
        reject(new Error('aborted'));
        return;
      }
      const value = probe();
      if (value != null) {
        resolve(value);
        return;
      }
      if (Date.now() - started >= timeoutMs) {
        resolve(null);
        return;
      }
      void sleepAbortable(20, signal).then(tick, () => resolve(null));
    };
    tick();
  });
}

/**
 * Sum of a material in the player inventory slots plus a held stack that is
 * not itself an inventory slot item (after an equip the hand stack sits in the
 * equipment slot, and inventory slots no longer contain it).
 */
export function totalMaterialCount(bot: Bot, name: string): number {
  let total = countItem(bot, name);
  const held = (bot as any).heldItem;
  const rawSlots = (bot as any).inventory?.slots;
  const heldInSlots = Array.isArray(rawSlots) && held != null ? rawSlots.includes(held) : false;
  if (
    !heldInSlots &&
    held &&
    typeof held.name === 'string' &&
    stripNamespace(held.name) === stripNamespace(name)
  ) {
    total += typeof held.count === 'number' ? held.count : 1;
  }
  return total;
}

/**
 * Makes sure a crafting_table item exists in the inventory. Logs/planks are
 * converted through the finite recipe planner only; no mining or smelting.
 */
export async function ensureTableMaterial(
  ctx: SkillContext,
  signal: AbortSignal,
  bot: Bot = ctx.bot,
): Promise<{ ok: boolean; crafted: boolean; reason?: string; shortages?: Array<{ name: string; count: number }> }> {
  ensureNotAborted(signal);
  if (countItem(bot, TABLE) > 0) return { ok: true, crafted: false };
  const recipes = createRecipeProvider(bot);
  const plan = planCrafting({
    item: TABLE,
    count: 1,
    stock: countMap(bot),
    recipes,
    hasNearbyTable: true,
  });
  if (!plan.ok) {
    return { ok: false, crafted: false, reason: plan.reason, shortages: plan.shortages };
  }
  for (const group of plan.groups) {
    ensureNotAborted(signal);
    if (group.requiresTable) {
      return { ok: false, crafted: false, reason: 'crafting_table_plan_requires_table' };
    }
    const before = countItem(bot, group.item);
    try {
      await tracked(ctx, 'craft', Promise.resolve((bot as any).craft(group.recipe, group.operations)));
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return { ok: false, crafted: false, reason: `craft_failed:${message}` };
    }
    const after = countItem(bot, group.item);
    if (after - before < group.resultCount * group.operations) {
      return { ok: false, crafted: false, reason: `craft_verification_failed:${group.item}` };
    }
  }
  if (countItem(bot, TABLE) <= 0) return { ok: false, crafted: false, reason: 'crafting_table_missing_after_craft' };
  return { ok: true, crafted: true };
}

/**
 * Places the crafting table exactly once. Confirmation needs the world block
 * to be `crafting_table` *and* a material decrease; a native rejection leaves
 * the effect unknown instead of retrying.
 */
export async function placeTableAt(
  ctx: SkillContext,
  signal: AbortSignal,
  target: PlacementTarget,
  bot: Bot = ctx.bot,
): Promise<PlaceTableResult> {
  ensureNotAborted(signal);
  const position = target.position;
  const block = blockAt(bot, position);
  if (!isAirBlock(block)) {
    return { ok: false, created: false, position: null, effectState: 'known', reason: 'target_not_empty' };
  }
  const support = blockAt(bot, { x: position.x, y: position.y - 1, z: position.z });
  if (!isSolidBlock(support)) {
    return { ok: false, created: false, position: null, effectState: 'known', reason: 'target_unsupported' };
  }
  if (entityOverlapsBlock(bot, position)) {
    return { ok: false, created: false, position: null, effectState: 'known', reason: 'target_occupied' };
  }
  const item = findInventoryItem(bot, TABLE);
  if (!item) {
    return { ok: false, created: false, position: null, effectState: 'known', reason: 'missing_material' };
  }
  const targetStillSafe = (): boolean => {
    if (!isAirBlock(blockAt(bot, position))) return false;
    const supportNow = blockAt(bot, { x: position.x, y: position.y - 1, z: position.z });
    if (!isSolidBlock(supportNow) || isLiquidBlock(supportNow)) return false;
    return !entityOverlapsBlock(bot, position);
  };
  // Reach the cell before equipping (spec 7.5: <=15s path, <=4 blocks touch).
  const self = (bot as any).entity?.position;
  const targetDistance = self
    ? Math.hypot(position.x + 0.5 - self.x, position.y + 0.5 - self.y, position.z + 0.5 - self.z)
    : 0;
  if (targetDistance > 4) {
    const pathfinder = (bot as any).pathfinder;
    const goals = pathfinderGoals();
    if (!pathfinder || typeof pathfinder.goto !== 'function' || !goals) {
      return { ok: false, created: false, position: null, effectState: 'known', reason: 'target_unreachable' };
    }
    try {
      await tracked(
        ctx,
        'goto',
        withTimeout(
          Promise.resolve(pathfinder.goto(new goals.GoalNear(position.x, position.y, position.z, 2))),
          15000,
          'table_goto',
        ),
      );
    } catch {
      return { ok: false, created: false, position: null, effectState: 'known', reason: 'target_unreachable' };
    }
    const afterPath = (bot as any).entity?.position;
    if (afterPath) {
      const afterDistance = Math.hypot(
        position.x + 0.5 - afterPath.x,
        position.y + 0.5 - afterPath.y,
        position.z + 0.5 - afterPath.z,
      );
      if (afterDistance > 4.5) {
        return { ok: false, created: false, position: null, effectState: 'known', reason: 'target_unreachable' };
      }
    }
  }
  if (!targetStillSafe()) {
    return { ok: false, created: false, position: null, effectState: 'known', reason: 'target_changed' };
  }
  const slotsBefore = countItem(bot, TABLE);
  const totalBefore = totalMaterialCount(bot, TABLE);
  try {
    await tracked(ctx, 'equip', Promise.resolve((bot as any).equip(item, 'hand')));
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { ok: false, created: false, position: null, effectState: 'known', reason: `equip_failed:${message}` };
  }
  const held = (bot as any).heldItem;
  if (!held || stripNamespace(held.name) !== TABLE) {
    return { ok: false, created: false, position: null, effectState: 'known', reason: 'equip_not_verified' };
  }
  if (!targetStillSafe()) {
    return { ok: false, created: false, position: null, effectState: 'known', reason: 'target_changed' };
  }
  ensureNotAborted(signal);
  let nativeError: Error | null = null;
  try {
    await tracked(ctx, 'placeBlock', Promise.resolve((bot as any).placeBlock(support, new Vec3(0, 1, 0))));
  } catch (err) {
    nativeError = err instanceof Error ? err : new Error(String(err));
  }
  const confirmed = await waitFor(
    () => {
      const placed = blockAt(bot, position);
      if (!placed || stripNamespace(placed.name) !== TABLE) return null;
      const slotsAfter = countItem(bot, TABLE);
      const totalAfter = totalMaterialCount(bot, TABLE);
      const decreased = slotsBefore - slotsAfter >= 1 || totalBefore - totalAfter >= 1;
      return decreased ? { placed } : null;
    },
    nativeError ? 200 : 2000,
    signal,
  ).catch(() => null);

  if (confirmed) {
    return { ok: true, created: true, position, effectState: 'known' };
  }
  const worldChanged = (() => {
    const placed = blockAt(bot, position);
    return Boolean(placed && stripNamespace(placed.name) === TABLE);
  })();
  if (worldChanged) {
    return {
      ok: false,
      created: false,
      position: null,
      effectState: 'unknown',
      reason: nativeError ? `placement_unconfirmed:${nativeError.message}` : 'placement_inventory_unconfirmed',
    };
  }
  return {
    ok: false,
    created: false,
    position: null,
    effectState: nativeError ? 'unknown' : 'known',
    reason: nativeError ? `placement_timeout:${nativeError.message}` : 'placement_not_confirmed',
  };
}

export interface EnsureTableOptions {
  /** Point the table should be placed near (host or bot). */
  reference: Vec3Like;
  /** Maximum horizontal placement range; default 3. */
  maxDistance?: number;
}

/**
 * Finds a nearby table, otherwise crafts the item and places it safely. This is
 * the entry point used by `craft_item` before the first 3x3 operation.
 */
export async function ensureCraftingTable(
  ctx: SkillContext,
  signal: AbortSignal,
  options: EnsureTableOptions,
  bot: Bot = ctx.bot,
): Promise<EnsureTableResult> {
  ensureNotAborted(signal);
  const existing = nearestCraftingTable(bot, TABLE_REUSE_RADIUS);
  if (existing) {
    return { ok: true, created: false, crafted: false, position: existing.position, effectState: 'known' };
  }
  const material = await ensureTableMaterial(ctx, signal, bot);
  if (!material.ok) {
    return {
      ok: false,
      created: false,
      crafted: false,
      position: null,
      effectState: 'known',
      reason: material.reason,
    };
  }
  const target = choosePlacementTarget(bot, options.reference, options.maxDistance ?? 3);
  if (!target) {
    return {
      ok: false,
      created: false,
      crafted: material.crafted,
      position: null,
      effectState: 'known',
      reason: 'no_safe_placement_target',
    };
  }
  const placed = await placeTableAt(ctx, signal, target, bot);
  if (placed.ok && placed.created && placed.position) {
    noteOwnedCraftingTable(bot, placed.position);
  }
  return { ...placed, crafted: material.crafted };
}
