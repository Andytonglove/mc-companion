/**
 * Scenario B survival & co-op skills (Stage 1):
 *  - `place_torch`: illuminate dark spots near bot or host
 *  - `sleep`: use (or place & use) a nearby bed during dusk/night
 *  - `chest`: inspect / deposit / withdraw from a nearby container and return a fresh snapshot
 *  - `smelt`: load fuel + input into a nearby furnace, wait abortably, collect output
 *  - `share_supply`: walk to host, face them and toss requested/inferred supplies
 *
 * Every native Mineflayer call is wrapped in `tracked(...)` and every block
 * coordinate passed to `bot.blockAt` is a `Vec3` instance (1.21.6 requirement).
 */
import { Vec3 } from 'vec3';
import { createRequire } from 'node:module';
import type { Bot } from 'mineflayer';
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import { ensureNotAborted, sleepAbortable, tracked } from './abortable.js';
import { countItem, countMap } from './craftingSupport.js';
import { applyRestrictedMovements } from './miningSupport.js';
import { compileParams, integerSchema, paramsSchema, stripNamespace } from './params.js';

const require = createRequire(import.meta.url);

const AIR_BLOCKS = new Set(['air', 'cave_air', 'void_air']);
const CHEST_BLOCKS = new Set(['chest', 'trapped_chest', 'barrel']);

function isChestBlockName(name: string): boolean {
  return CHEST_BLOCKS.has(name) || name.endsWith('copper_chest');
}
const FURNACE_BLOCKS = new Set(['furnace', 'blast_furnace', 'smoker']);
const DEFAULT_FUELS = ['coal', 'charcoal', 'blaze_rod', 'coal_block', 'oak_planks', 'spruce_planks', 'birch_planks', 'oak_log', 'spruce_log', 'birch_log', 'stick'];

function bare(name: unknown): string {
  if (typeof name !== 'string') return '';
  return stripNamespace(name);
}

function isBedName(name: string): boolean {
  return name.endsWith('_bed');
}

function dist3(a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function findNearbyBlocks(bot: Bot, matcher: (name: string) => boolean, maxDistance: number, count = 8): any[] {
  const anyBot = bot as any;
  if (typeof anyBot.findBlocks === 'function') {
    try {
      const positions: any[] = anyBot.findBlocks({
        matching: (blk: any) => matcher(bare(blk?.name)),
        maxDistance,
        count,
      });
      const out: any[] = [];
      for (const p of positions ?? []) {
        try {
          const block = anyBot.blockAt?.(new Vec3(Math.floor(p.x), Math.floor(p.y), Math.floor(p.z)));
          if (block && matcher(bare(block.name))) out.push(block);
        } catch {
          // skip
        }
      }
      return out;
    } catch {
      // fall through to manual scan
    }
  }
  const pos = anyBot.entity?.position;
  if (!pos || typeof anyBot.blockAt !== 'function') return [];
  const r = Math.min(8, Math.ceil(maxDistance));
  const out: any[] = [];
  const ox = Math.floor(pos.x);
  const oy = Math.floor(pos.y);
  const oz = Math.floor(pos.z);
  for (let dy = -2; dy <= 3; dy += 1) {
    for (let dx = -r; dx <= r; dx += 1) {
      for (let dz = -r; dz <= r; dz += 1) {
        try {
          const blk = anyBot.blockAt(new Vec3(ox + dx, oy + dy, oz + dz));
          if (blk && matcher(bare(blk.name))) out.push(blk);
          if (out.length >= count) return out;
        } catch {
          // ignore
        }
      }
    }
  }
  return out;
}

async function moveNear(ctx: SkillContext, target: { x: number; y: number; z: number }, range: number, signal: AbortSignal): Promise<void> {
  const bot: any = ctx.bot;
  const pos = bot.entity?.position;
  if (!pos || dist3(pos, target) <= range) return;
  if (!bot.pathfinder || typeof bot.pathfinder.goto !== 'function') return;
  let goal: unknown = null;
  try {
    applyRestrictedMovements(ctx.bot);
    const pf = require('mineflayer-pathfinder');
    goal = new pf.goals.GoalNear(Math.floor(target.x), Math.floor(target.y), Math.floor(target.z), range);
    await tracked(ctx, 'survival.goto', bot.pathfinder.goto(goal));
  } catch (err) {
    if (signal.aborted) throw err;
    // Allow close-enough fallback if already within interaction reach
    const after = bot.entity?.position;
    if (!after || dist3(after, target) > range + 1.5) throw err;
  } finally {
    if (goal != null && bot.pathfinder?.goal === goal) {
      try {
        bot.pathfinder.setGoal?.(null);
      } catch {
        // ignore
      }
    }
  }
}

function stopPathfinder(ctx: SkillContext): void {
  try {
    (ctx.bot as any).pathfinder?.stop?.();
  } catch {
    // ignore
  }
}

// ---------------------------------------------------------------------------
// 1. place_torch & shared lighting helpers
// ---------------------------------------------------------------------------

const LIGHT_SOURCE_BLOCKS = new Set<string>([
  'torch',
  'wall_torch',
  'soul_torch',
  'soul_wall_torch',
  'lantern',
  'soul_lantern',
  'campfire',
  'soul_campfire',
  'glowstone',
  'jack_o_lantern',
  'sea_lantern',
  'shroomlight',
  'redstone_lamp',
]);

export const AUTO_TORCH_MIN_SPACING = 7;

export interface EffectiveLight {
  light: number | null;
  blockLight: number | null;
  skyLight: number | null;
}

/** Reads light, blockLight and skyLight at `pos` safely (Vec3-compatible). */
export function readEffectiveLight(bot: any, pos: { x: number; y: number; z: number }): EffectiveLight {
  try {
    if (typeof bot?.blockAt !== 'function') {
      return { light: null, blockLight: null, skyLight: null };
    }
    const blk = bot.blockAt(new Vec3(Math.floor(pos.x), Math.floor(pos.y), Math.floor(pos.z)));
    const light = typeof blk?.light === 'number' && Number.isFinite(blk.light) ? blk.light : null;
    const blockLight = typeof blk?.blockLight === 'number' && Number.isFinite(blk.blockLight) ? blk.blockLight : null;
    const skyLight = typeof blk?.skyLight === 'number' && Number.isFinite(blk.skyLight) ? blk.skyLight : null;
    return { light, blockLight, skyLight };
  } catch {
    return { light: null, blockLight: null, skyLight: null };
  }
}

/**
 * Checks whether a torch/lantern/campfire already illuminates the area within `radius`
 * blocks of `pos` (prevents placing multiple torches in the same spot).
 */
export function hasNearbyLightSource(
  bot: any,
  pos: { x: number; y: number; z: number },
  radius = AUTO_TORCH_MIN_SPACING,
): boolean {
  if (!bot || !pos) return false;
  const r = Math.max(1, Math.min(12, Math.floor(radius)));
  // Fast path via bot.findBlocks when available and registry has block ids.
  try {
    if (typeof bot.findBlocks === 'function' && bot.registry?.blocksByName) {
      const ids: number[] = [];
      for (const name of LIGHT_SOURCE_BLOCKS) {
        const def = bot.registry.blocksByName[name];
        if (def && typeof def.id === 'number') ids.push(def.id);
      }
      if (ids.length > 0) {
        const found: any[] = bot.findBlocks({
          matching: ids,
          point: new Vec3(Math.floor(pos.x), Math.floor(pos.y), Math.floor(pos.z)),
          maxDistance: r,
          count: 1,
        }) ?? [];
        if (found.length > 0) return true;
        // Also verify via blockAt around feet in case a fake findBlocks didn't cover it.
      }
    }
  } catch {
    // fall through to local scan
  }
  if (typeof bot.blockAt !== 'function') return false;
  const ox = Math.floor(pos.x);
  const oy = Math.floor(pos.y);
  const oz = Math.floor(pos.z);
  const rSq = r * r;
  for (let dx = -r; dx <= r; dx += 1) {
    for (let dz = -r; dz <= r; dz += 1) {
      if (dx * dx + dz * dz > rSq) continue;
      for (let dy = -2; dy <= 2; dy += 1) {
        try {
          const blk = bot.blockAt(new Vec3(ox + dx, oy + dy, oz + dz));
          if (blk && LIGHT_SOURCE_BLOCKS.has(bare(blk.name))) {
            return true;
          }
        } catch {
          // ignore
        }
      }
    }
  }
  return false;
}

/** True when `pos` is outdoors under open sky (skyLight >= 11) so auto-torch should not waste torches. */
export function isOutdoorsOpenSky(bot: any, pos: { x: number; y: number; z: number }): boolean {
  const eff = readEffectiveLight(bot, pos);
  if (eff.skyLight !== null && eff.skyLight >= 11) return true;
  if (typeof bot?.blockAt === 'function' && pos) {
    try {
      const head = bot.blockAt(new Vec3(Math.floor(pos.x), Math.floor(pos.y) + 1, Math.floor(pos.z)));
      if (typeof head?.skyLight === 'number' && Number.isFinite(head.skyLight) && head.skyLight >= 11) {
        return true;
      }
    } catch {
      // ignore
    }
  }
  return false;
}

/** True when `pos` already has enough lighting or a nearby torch so auto-torch should skip. */
export function isAreaAlreadyLit(bot: any, pos: { x: number; y: number; z: number }, minSpacing = AUTO_TORCH_MIN_SPACING): boolean {
  if (hasNearbyLightSource(bot, pos, minSpacing)) return true;
  const eff = readEffectiveLight(bot, pos);
  if (eff.blockLight !== null && eff.blockLight >= 8) return true;
  if (eff.light !== null && eff.light >= 8) return true;
  const timeOfDay = typeof bot?.time?.timeOfDay === 'number' ? bot.time.timeOfDay % 24000 : null;
  if (timeOfDay !== null && timeOfDay < 12000 && eff.skyLight !== null && eff.skyLight >= 10) {
    return true;
  }
  return false;
}

const PLACE_TORCH_SCHEMA = paramsSchema(
  {
    near: { type: 'string', enum: ['bot', 'host'], default: 'bot' },
    radius: integerSchema(1, 5, 2),
    skipIfLit: { type: 'boolean', default: false },
  },
  [],
);
const bindPlaceTorch = compileParams(PLACE_TORCH_SCHEMA);

export const placeTorchSkill: SkillDefinition<{ near?: 'bot' | 'host'; radius?: number; skipIfLit?: boolean }> = {
  id: 'place_torch',
  title: 'Place torch',
  description: 'Place a torch from inventory onto a nearby solid floor block.',
  paramsSchema: PLACE_TORCH_SCHEMA,
  estimatedMs: 1500,
  interruptible: true,
  maxRuntimeMs: 8000,
  cleanupMs: 200,
  preconditions(ctx, params) {
    const bound = bindPlaceTorch(params ?? {});
    if (!bound.ok) return { ok: false, reasons: bound.reasons };
    if (countItem(ctx.bot, 'torch') < 1) {
      return { ok: false, reasons: ['no torch in inventory'] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindPlaceTorch(params ?? {});
    if (!bound.ok) return { ok: false, reason: bound.reasons.join('; '), effectState: 'known' };
    const bot: any = ctx.bot;
    const near = bound.value.near === 'host' ? 'host' : 'bot';
    const radius = typeof bound.value.radius === 'number' ? bound.value.radius : 2;
    const skipIfLit = bound.value.skipIfLit === true;

    const refPos =
      near === 'host'
        ? bot.players?.[ctx.hostPlayer]?.entity?.position ?? bot.entity?.position
        : bot.entity?.position;
    if (!refPos) return { ok: false, reason: 'position unavailable', effectState: 'known' };

    if (skipIfLit) {
      if (isOutdoorsOpenSky(bot, refPos)) {
        return {
          ok: true,
          effectState: 'known',
          data: { skipped: true, reason: 'outdoors_skip' },
        };
      }
      if (isAreaAlreadyLit(bot, refPos, AUTO_TORCH_MIN_SPACING)) {
        return {
          ok: true,
          effectState: 'known',
          data: { skipped: true, reason: 'already_lit' },
        };
      }
    }

    const torchItem = (bot.inventory?.items?.() ?? []).find((i: any) => bare(i?.name) === 'torch');
    if (!torchItem) return { ok: false, reason: 'no torch in inventory', effectState: 'known' };

    const ox = Math.floor(refPos.x);
    const oy = Math.floor(refPos.y);
    const oz = Math.floor(refPos.z);

    let chosenFloor: any = null;
    let chosenAirPos: Vec3 | null = null;
    for (let r = 0; r <= radius && !chosenFloor; r += 1) {
      for (let dx = -r; dx <= r && !chosenFloor; dx += 1) {
        for (let dz = -r; dz <= r && !chosenFloor; dz += 1) {
          if (Math.max(Math.abs(dx), Math.abs(dz)) !== r) continue;
          for (const dy of [0, -1, 1]) {
            const airPos = new Vec3(ox + dx, oy + dy, oz + dz);
            const floorPos = new Vec3(ox + dx, oy + dy - 1, oz + dz);
            try {
              const airBlk = bot.blockAt?.(airPos);
              const floorBlk = bot.blockAt?.(floorPos);
              const airName = bare(airBlk?.name);
              const floorName = bare(floorBlk?.name);
              if (
                AIR_BLOCKS.has(airName) &&
                floorBlk &&
                floorName &&
                !AIR_BLOCKS.has(floorName) &&
                floorName !== 'water' &&
                floorName !== 'lava' &&
                floorName !== 'torch'
              ) {
                chosenFloor = floorBlk;
                chosenAirPos = airPos;
                break;
              }
            } catch {
              // skip
            }
          }
        }
      }
    }

    if (!chosenFloor || !chosenAirPos) {
      return { ok: false, reason: 'no valid floor block for torch', effectState: 'known' };
    }

    const beforeCount = countItem(ctx.bot, 'torch');
    let placedAttempted = false;
    try {
      await tracked(ctx, 'place_torch.equip', bot.equip(torchItem, 'hand'));
      ensureNotAborted(signal);
      placedAttempted = true;
      await tracked(ctx, 'place_torch.place', bot.placeBlock(chosenFloor, new Vec3(0, 1, 0)));
    } catch (err) {
      const afterCount = countItem(ctx.bot, 'torch');
      const placedBlock = bare(bot.blockAt?.(chosenAirPos)?.name);
      if (placedBlock.includes('torch') || afterCount < beforeCount) {
        return {
          ok: true,
          effectState: 'known',
          data: { position: { x: chosenAirPos.x, y: chosenAirPos.y, z: chosenAirPos.z } },
        };
      }
      return {
        ok: false,
        reason: err instanceof Error ? err.message : String(err),
        effectState: placedAttempted ? 'unknown' : 'known',
        retrySafe: !placedAttempted,
      };
    }

    const afterCount = countItem(ctx.bot, 'torch');
    const worldBlock = bare(bot.blockAt?.(chosenAirPos)?.name);
    if (worldBlock.includes('torch') || afterCount < beforeCount) {
      return {
        ok: true,
        effectState: 'known',
        metrics: { placed: 1 },
        data: { position: { x: chosenAirPos.x, y: chosenAirPos.y, z: chosenAirPos.z } },
      };
    }
    return { ok: false, reason: 'torch placement unconfirmed', effectState: 'unknown', retrySafe: false };
  },
  cancel(ctx) {
    stopPathfinder(ctx);
  },
};

// ---------------------------------------------------------------------------
// 2. sleep
// ---------------------------------------------------------------------------

const SLEEP_SCHEMA = paramsSchema(
  {
    maxDistance: integerSchema(4, 24, 12),
    setSpawnOnly: { type: 'boolean', default: false },
  },
  [],
);
const bindSleep = compileParams(SLEEP_SCHEMA);

export function isNightOrDusk(bot: Bot): boolean | null {
  const t = (bot as any).time?.timeOfDay;
  if (typeof t !== 'number' || !Number.isFinite(t)) return null;
  const mod = ((t % 24000) + 24000) % 24000;
  return mod >= 12000 || mod < 1000;
}

export function isBedBlockOccupied(block: any): boolean {
  if (!block) return false;
  try {
    const props = typeof block.getProperties === 'function' ? block.getProperties() : block._properties;
    if (props && (props.occupied === true || props.occupied === 'true')) {
      return true;
    }
  } catch {
    // ignore
  }
  return false;
}

export function findNearbyBeds(
  bot: Bot,
  maxDistance: number,
  opts: { unoccupiedOnly?: boolean; maxBlocks?: number } = {},
): any[] {
  const raw = findNearbyBlocks(bot, isBedName, maxDistance, opts.maxBlocks ?? 16);
  if (!opts.unoccupiedOnly) return raw;
  return raw.filter((b) => !isBedBlockOccupied(b));
}

export function hasNearbyUnoccupiedBed(bot: Bot, maxDistance = 12): boolean {
  return findNearbyBeds(bot, maxDistance, { unoccupiedOnly: true }).length > 0;
}

export const sleepSkill: SkillDefinition<{ maxDistance?: number; setSpawnOnly?: boolean }> = {
  id: 'sleep',
  title: 'Sleep in nearby bed or set spawn',
  description:
    'Walk to a nearby unoccupied bed and sleep through the night (refuses during daytime unless setSpawnOnly=true, which right-clicks the bed to set the respawn point).',
  paramsSchema: SLEEP_SCHEMA,
  estimatedMs: 4000,
  interruptible: true,
  maxRuntimeMs: 15_000,
  cleanupMs: 250,
  preconditions(ctx, params) {
    const bound = bindSleep(params ?? {});
    if (!bound.ok) return { ok: false, reasons: bound.reasons };
    const setSpawnOnly = bound.value.setSpawnOnly === true;
    const night = isNightOrDusk(ctx.bot);
    if (!setSpawnOnly && night === false) {
      return { ok: false, reasons: ['daytime_cannot_sleep'] };
    }
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    const beds = findNearbyBeds(ctx.bot, maxDistance);
    if (beds.length === 0) {
      return { ok: false, reasons: ['no bed found nearby'] };
    }
    if (!setSpawnOnly && beds.every((b) => isBedBlockOccupied(b))) {
      return { ok: false, reasons: ['all_beds_occupied'] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindSleep(params ?? {});
    if (!bound.ok) return { ok: false, reason: bound.reasons.join('; '), effectState: 'known' };
    const setSpawnOnly = bound.value.setSpawnOnly === true;
    const isDaytime = isNightOrDusk(ctx.bot) === false;
    if (!setSpawnOnly && isDaytime) {
      return { ok: false, reason: 'daytime_cannot_sleep', effectState: 'known' };
    }
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    const allBeds = findNearbyBeds(ctx.bot, maxDistance);
    if (allBeds.length === 0) {
      return { ok: false, reason: 'no bed found nearby', effectState: 'known' };
    }

    const bot: any = ctx.bot;
    if (setSpawnOnly) {
      const bed = allBeds[0];
      await moveNear(ctx, bed.position, 2, signal);
      ensureNotAborted(signal);
      if (typeof bot.activateBlock !== 'function') {
        return { ok: false, reason: 'bot.activateBlock unavailable', effectState: 'known' };
      }
      try {
        await tracked(ctx, 'sleep.setSpawn', bot.activateBlock(bed));
        return {
          ok: true,
          effectState: 'known',
          data: {
            action: 'set_spawn',
            bed: bare(bed.name),
            position: { x: bed.position.x, y: bed.position.y, z: bed.position.z },
          },
        };
      } catch (err) {
        return {
          ok: false,
          reason: err instanceof Error ? err.message : String(err),
          effectState: 'known',
          retrySafe: true,
        };
      }
    }

    if (typeof bot.sleep !== 'function') {
      return { ok: false, reason: 'bot.sleep unavailable', effectState: 'known' };
    }

    // Filter out beds already known to be occupied, and try each distinct
    // candidate bed in distance order if `bot.sleep` reports "occupied".
    const unoccupied = allBeds.filter((b) => !isBedBlockOccupied(b));
    if (unoccupied.length === 0) {
      return { ok: false, reason: 'all_beds_occupied', effectState: 'known', retrySafe: true };
    }

    const failedClusters: Array<{ x: number; y: number; z: number }> = [];
    let lastError = 'all_beds_occupied';
    let occupiedCount = 0;

    for (const bed of unoccupied) {
      ensureNotAborted(signal);
      // Skip the other half (head/foot) of a bed that just failed as occupied.
      const sameFailedBed = failedClusters.some(
        (p) => Math.abs(p.y - bed.position.y) <= 0.5 && Math.hypot(p.x - bed.position.x, p.z - bed.position.z) <= 1.5,
      );
      if (sameFailedBed) continue;

      await moveNear(ctx, bed.position, 2, signal);
      ensureNotAborted(signal);
      try {
        await tracked(ctx, 'sleep.enter', bot.sleep(bed));
        return {
          ok: true,
          effectState: 'known',
          data: {
            action: 'sleep',
            bed: bare(bed.name),
            position: { x: bed.position.x, y: bed.position.y, z: bed.position.z },
          },
        };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        lastError = msg;
        if (/occupied/i.test(msg)) {
          occupiedCount += 1;
          failedClusters.push({ x: bed.position.x, y: bed.position.y, z: bed.position.z });
          continue;
        }
        return {
          ok: false,
          reason: msg,
          effectState: 'known',
          retrySafe: true,
        };
      }
    }

    return {
      ok: false,
      reason: occupiedCount > 0 ? 'all_beds_occupied' : lastError,
      effectState: 'known',
      retrySafe: true,
    };
  },
  cancel(ctx) {
    stopPathfinder(ctx);
    try {
      const bot: any = ctx.bot;
      if (bot.isSleeping && typeof bot.wake === 'function') {
        void bot.wake();
      }
    } catch {
      // ignore
    }
  },
};

// ---------------------------------------------------------------------------
// 3. chest
// ---------------------------------------------------------------------------

const CHEST_SCHEMA = paramsSchema(
  {
    action: { type: 'string', enum: ['inspect', 'deposit', 'withdraw'], default: 'inspect' },
    item: { type: 'string', minLength: 1, maxLength: 128 },
    count: integerSchema(1, 64, 1),
    maxDistance: integerSchema(4, 24, 12),
  },
  [],
);
const bindChest = compileParams(CHEST_SCHEMA);

function summarizeContainer(container: any): Array<{ name: string; count: number }> {
  const totals = new Map<string, number>();
  const items: any[] = container?.containerItems?.() ?? container?.items?.() ?? [];
  for (const item of items) {
    const name = bare(item?.name);
    if (!name) continue;
    const count = typeof item?.count === 'number' && Number.isFinite(item.count) ? item.count : 0;
    totals.set(name, (totals.get(name) ?? 0) + count);
  }
  return [...totals.entries()]
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
}

const AUTO_WITHDRAW_SWORDS = ['diamond_sword', 'iron_sword', 'stone_sword', 'wooden_sword'] as const;
const AUTO_WITHDRAW_PICKAXES = ['diamond_pickaxe', 'iron_pickaxe', 'stone_pickaxe', 'wooden_pickaxe'] as const;
const AUTO_WITHDRAW_AXES = ['diamond_axe', 'iron_axe', 'stone_axe', 'wooden_axe'] as const;
const AUTO_WITHDRAW_FOODS = [
  'cooked_beef',
  'cooked_porkchop',
  'cooked_mutton',
  'cooked_chicken',
  'cooked_salmon',
  'cooked_cod',
  'bread',
  'baked_potato',
  'golden_carrot',
  'apple',
] as const;
const AUTO_WITHDRAW_MATERIALS: ReadonlyArray<{ match: (name: string) => boolean; targetInv: number; maxTake: number }> = [
  { match: (n) => n === 'torch', targetInv: 8, maxTake: 8 },
  { match: (n) => n === 'iron_ingot', targetInv: 8, maxTake: 8 },
  { match: (n) => n === 'coal' || n === 'charcoal', targetInv: 12, maxTake: 8 },
  { match: (n) => n.endsWith('_log'), targetInv: 8, maxTake: 8 },
  { match: (n) => n.endsWith('_planks'), targetInv: 16, maxTake: 16 },
  { match: (n) => n === 'stick', targetInv: 8, maxTake: 8 },
  { match: (n) => n === 'cobblestone', targetInv: 16, maxTake: 16 },
];

function bestTierIndex(bot: Bot, ordered: readonly string[]): number {
  for (let i = 0; i < ordered.length; i += 1) {
    const item = ordered[i];
    if (item && countItem(bot, item) > 0) return i;
  }
  return ordered.length;
}

function selectAutoWithdrawPlan(
  bot: Bot,
  chestItems: any[],
): Array<{ name: string; type: number; count: number }> {
  const byName = new Map<string, { type: number; total: number }>();
  for (const it of chestItems) {
    const name = bare(it?.name);
    const count = typeof it?.count === 'number' && Number.isFinite(it.count) ? it.count : 0;
    if (!name || count <= 0 || typeof it?.type !== 'number') continue;
    const prev = byName.get(name);
    if (prev) prev.total += count;
    else byName.set(name, { type: it.type, total: count });
  }
  const plan: Array<{ name: string; type: number; count: number }> = [];
  const plannedNames = new Set<string>();
  const tryAdd = (name: string, desired: number): void => {
    if (desired <= 0 || plannedNames.has(name)) return;
    const avail = byName.get(name);
    if (!avail || avail.total <= 0) return;
    const count = Math.min(desired, avail.total);
    if (count <= 0) return;
    plan.push({ name, type: avail.type, count });
    plannedNames.add(name);
  };

  // 1. Essential combat & gathering gear (upgrade only if chest beats owned tier)
  for (const ladder of [AUTO_WITHDRAW_SWORDS, AUTO_WITHDRAW_PICKAXES, AUTO_WITHDRAW_AXES]) {
    const ownedIdx = bestTierIndex(bot, ladder);
    for (let i = 0; i < ownedIdx; i += 1) {
      const candidate = ladder[i];
      if (candidate && byName.has(candidate)) {
        tryAdd(candidate, 1);
        break;
      }
    }
  }
  if (countItem(bot, 'shield') < 1) {
    tryAdd('shield', 1);
  }

  // 2. Food if low (< 4 edible items)
  const ownedFood = AUTO_WITHDRAW_FOODS.reduce((sum, name) => sum + countItem(bot, name), 0);
  if (ownedFood < 4) {
    let need = 8 - ownedFood;
    for (const foodName of AUTO_WITHDRAW_FOODS) {
      if (need <= 0) break;
      const avail = byName.get(foodName);
      if (avail && avail.total > 0) {
        const take = Math.min(need, avail.total);
        tryAdd(foodName, take);
        need -= take;
      }
    }
  }

  // 3. Survival materials (cap at 5 total distinct entries so we never strip the whole chest)
  for (const rule of AUTO_WITHDRAW_MATERIALS) {
    if (plan.length >= 6) break;
    let matchedName: string | null = null;
    for (const name of byName.keys()) {
      if (rule.match(name)) {
        matchedName = name;
        break;
      }
    }
    if (!matchedName) continue;
    const owned = countItem(bot, matchedName);
    if (owned >= rule.targetInv) continue;
    tryAdd(matchedName, Math.min(rule.maxTake, rule.targetInv - owned));
  }
  return plan;
}

function countContainerItem(container: any, itemName: string): number {
  const items: any[] = container?.containerItems?.() ?? container?.items?.() ?? [];
  return items
    .filter((i: any) => bare(i?.name) === itemName)
    .reduce((sum: number, i: any) => sum + (Number(i.count) || 0), 0);
}

function dedupeContainerBlocks(blocks: any[]): any[] {
  const unique: any[] = [];
  for (const blk of blocks) {
    const pos = blk?.position;
    if (!pos) continue;
    const name = bare(blk?.name);
    const isChestHalf = name === 'chest' || name === 'trapped_chest' || name.endsWith('_chest');
    const isAdjacentDuplicate =
      isChestHalf &&
      unique.some((prev) => {
        const p = prev.position;
        const pn = bare(prev.name);
        return (
          pn === name &&
          p.y === pos.y &&
          Math.abs(p.x - pos.x) + Math.abs(p.z - pos.z) === 1
        );
      });
    if (!isAdjacentDuplicate) unique.push(blk);
  }
  return unique;
}

export const chestSkill: SkillDefinition<{
  action?: 'inspect' | 'deposit' | 'withdraw';
  item?: string;
  count?: number;
  maxDistance?: number;
}> = {
  id: 'chest',
  title: 'Use nearby chest',
  description:
    'Inspect, deposit into, or withdraw from a nearby chest/barrel and return a fresh container snapshot. Pass action=withdraw with item=auto (or omitted) to take needed survival gear/materials automatically.',
  paramsSchema: CHEST_SCHEMA,
  estimatedMs: 3000,
  interruptible: true,
  maxRuntimeMs: 12_000,
  cleanupMs: 250,
  preconditions(ctx, params) {
    const bound = bindChest(params ?? {});
    if (!bound.ok) return { ok: false, reasons: bound.reasons };
    const action = bound.value.action ?? 'inspect';
    const item = typeof bound.value.item === 'string' ? bare(bound.value.item) : '';
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    if (action === 'deposit' && !item) {
      return { ok: false, reasons: ['chest deposit requires an item name'] };
    }
    if (action === 'deposit' && countItem(ctx.bot, item) < 1) {
      return { ok: false, reasons: [`no ${item} in inventory to deposit`] };
    }
    const chests = findNearbyBlocks(ctx.bot, (name) => isChestBlockName(name), maxDistance, 4);
    if (chests.length === 0) {
      return { ok: false, reasons: ['no chest or barrel found nearby'] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindChest(params ?? {});
    if (!bound.ok) return { ok: false, reason: bound.reasons.join('; '), effectState: 'known' };
    const action = (bound.value.action ?? 'inspect') as 'inspect' | 'deposit' | 'withdraw';
    const itemName = typeof bound.value.item === 'string' ? bare(bound.value.item) : '';
    const requested = typeof bound.value.count === 'number' ? bound.value.count : 1;
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;

    const rawChests = findNearbyBlocks(ctx.bot, (name) => isChestBlockName(name), maxDistance, 8);
    const chests = dedupeContainerBlocks(rawChests);
    if (chests.length === 0) return { ok: false, reason: 'no chest or barrel found nearby', effectState: 'known' };

    const bot: any = ctx.bot;
    const openFn = bot.openContainer ?? bot.openChest;
    if (typeof openFn !== 'function') {
      return { ok: false, reason: 'openContainer unavailable', effectState: 'known' };
    }

    if (action === 'inspect') {
      const inspected: Array<{ position: { x: number; y: number; z: number }; snapshot: Array<{ name: string; count: number }> }> = [];
      for (const blk of chests.slice(0, 3)) {
        ensureNotAborted(signal);
        await moveNear(ctx, blk.position, 3, signal);
        ensureNotAborted(signal);
        let c: any = null;
        try {
          c = await tracked(ctx, 'chest.open', openFn.call(bot, blk));
          ensureNotAborted(signal);
          inspected.push({
            position: { x: blk.position.x, y: blk.position.y, z: blk.position.z },
            snapshot: summarizeContainer(c),
          });
        } catch {
          if (inspected.length === 0) throw new Error('failed to open nearby chest');
        } finally {
          try {
            c?.close?.();
          } catch {
            // ignore
          }
        }
      }
      const primary = inspected[0]!;
      return {
        ok: true,
        effectState: 'known',
        data: {
          action,
          position: primary.position,
          snapshot: primary.snapshot,
          ...(inspected.length > 1 ? { extraChests: inspected.slice(1) } : {}),
        },
      };
    }

    // For explicit withdraw, search up to 4 distinct nearby containers until we find the requested item.
    const extraSnapshots: Array<{ position: { x: number; y: number; z: number }; snapshot: Array<{ name: string; count: number }> }> = [];
    let chestBlock = chests[0];
    let container: any = null;
    let mutated = false;
    try {
      if (action === 'withdraw' && itemName && itemName !== 'auto' && chests.length > 1) {
        let foundBlock: any = null;
        let foundContainer: any = null;
        for (const blk of chests.slice(0, 4)) {
          ensureNotAborted(signal);
          await moveNear(ctx, blk.position, 3, signal);
          ensureNotAborted(signal);
          const candidate: any = await tracked(ctx, 'chest.open', openFn.call(bot, blk));
          ensureNotAborted(signal);
          const itemsHere: any[] = candidate.containerItems?.() ?? candidate.items?.() ?? [];
          if (itemsHere.some((i: any) => bare(i?.name) === itemName)) {
            foundBlock = blk;
            foundContainer = candidate;
            break;
          }
          extraSnapshots.push({
            position: { x: blk.position.x, y: blk.position.y, z: blk.position.z },
            snapshot: summarizeContainer(candidate),
          });
          try {
            candidate.close?.();
          } catch {
            // ignore
          }
        }
        if (foundBlock && foundContainer) {
          chestBlock = foundBlock;
          container = foundContainer;
        } else {
          const last = extraSnapshots[extraSnapshots.length - 1];
          return {
            ok: false,
            reason: `chest does not contain ${itemName}`,
            effectState: 'known',
            data: {
              action,
              item: itemName,
              position: last?.position ?? { x: chestBlock.position.x, y: chestBlock.position.y, z: chestBlock.position.z },
              snapshot: last?.snapshot ?? [],
              ...(extraSnapshots.length > 1 ? { extraChests: extraSnapshots.slice(0, -1) } : {}),
            },
          };
        }
      } else {
        await moveNear(ctx, chestBlock.position, 3, signal);
        ensureNotAborted(signal);
        container = await tracked(ctx, 'chest.open', openFn.call(bot, chestBlock));
        ensureNotAborted(signal);
      }

      if (action === 'deposit') {
        if (!itemName) return { ok: false, reason: 'chest deposit requires an item name', effectState: 'known' };
        const beforeInv = countItem(ctx.bot, itemName);
        const beforeChest = countContainerItem(container, itemName);
        const stack = (bot.inventory?.items?.() ?? []).find((i: any) => bare(i?.name) === itemName);
        if (!stack) return { ok: false, reason: `no ${itemName} in inventory`, effectState: 'known' };
        const toMove = Math.min(requested, beforeInv);
        mutated = true;
        await tracked(ctx, 'chest.deposit', container.deposit(stack.type, null, toMove));
        let moved = Math.max(
          0,
          beforeInv - countItem(ctx.bot, itemName),
          countContainerItem(container, itemName) - beforeChest,
        );
        if (moved === 0 && !signal.aborted) {
          await sleepAbortable(80, signal);
          moved = Math.max(
            0,
            beforeInv - countItem(ctx.bot, itemName),
            countContainerItem(container, itemName) - beforeChest,
          );
        }
        const snapshot = summarizeContainer(container);
        try {
          container.close?.();
          container = null;
        } catch {
          // ignore
        }
        return {
          ok: moved > 0,
          effectState: 'known',
          ...(moved === 0 ? { reason: 'deposit_no_inventory_change' } : {}),
          metrics: { moved },
          data: {
            action,
            item: itemName,
            moved,
            position: { x: chestBlock.position.x, y: chestBlock.position.y, z: chestBlock.position.z },
            snapshot,
          },
        };
      }

      // withdraw (either auto essentials or explicit item)
      const chestItems: any[] = container.containerItems?.() ?? container.items?.() ?? [];
      if (!itemName || itemName === 'auto') {
        const autoPlan = selectAutoWithdrawPlan(ctx.bot, chestItems);
        const taken: Array<{ name: string; count: number }> = [];
        let totalMoved = 0;
        for (const entry of autoPlan) {
          ensureNotAborted(signal);
          const beforeEach = countItem(ctx.bot, entry.name);
          const beforeChestEach = countContainerItem(container, entry.name);
          mutated = true;
          try {
            await tracked(ctx, 'chest.withdraw', container.withdraw(entry.type, null, entry.count));
          } catch {
            continue;
          }
          const movedEach = Math.max(
            0,
            countItem(ctx.bot, entry.name) - beforeEach,
            beforeChestEach - countContainerItem(container, entry.name),
          );
          if (movedEach > 0) {
            taken.push({ name: entry.name, count: movedEach });
            totalMoved += movedEach;
          }
        }
        const snapshot = summarizeContainer(container);
        try {
          container.close?.();
          container = null;
        } catch {
          // ignore
        }
        if (totalMoved > 0 && !signal.aborted) {
          await sleepAbortable(60, signal);
        }
        return {
          ok: true,
          effectState: 'known',
          metrics: { moved: totalMoved },
          data: {
            action,
            item: 'auto',
            taken,
            moved: totalMoved,
            position: { x: chestBlock.position.x, y: chestBlock.position.y, z: chestBlock.position.z },
            snapshot,
          },
        };
      }

      const beforeInv = countItem(ctx.bot, itemName);
      const chestStack = chestItems.find((i: any) => bare(i?.name) === itemName);
      if (!chestStack) {
        return {
          ok: false,
          reason: `chest does not contain ${itemName}`,
          effectState: 'known',
          data: {
            action,
            item: itemName,
            position: { x: chestBlock.position.x, y: chestBlock.position.y, z: chestBlock.position.z },
            snapshot: summarizeContainer(container),
          },
        };
      }
      const available = chestItems
        .filter((i: any) => bare(i?.name) === itemName)
        .reduce((sum: number, i: any) => sum + (Number(i.count) || 0), 0);
      const toMove = Math.min(requested, available);
      mutated = true;
      await tracked(ctx, 'chest.withdraw', container.withdraw(chestStack.type, null, toMove));
      // MC 1.21.6 may sync player inventory slots only after window packet/close;
      // check both chest delta and inventory delta so valid withdrawals never false-fail.
      let moved = Math.max(
        0,
        countItem(ctx.bot, itemName) - beforeInv,
        available - countContainerItem(container, itemName),
      );
      if (moved === 0 && !signal.aborted) {
        await sleepAbortable(80, signal);
        moved = Math.max(
          0,
          countItem(ctx.bot, itemName) - beforeInv,
          available - countContainerItem(container, itemName),
        );
      }
      const snapshot = summarizeContainer(container);
      try {
        container.close?.();
        container = null;
      } catch {
        // ignore
      }
      if (!signal.aborted) {
        await sleepAbortable(60, signal);
        moved = Math.max(moved, countItem(ctx.bot, itemName) - beforeInv);
      }
      return {
        ok: moved > 0,
        effectState: 'known',
        ...(moved === 0 ? { reason: 'withdraw_no_inventory_change' } : {}),
        metrics: { moved },
        data: {
          action,
          item: itemName,
          moved,
          position: { x: chestBlock.position.x, y: chestBlock.position.y, z: chestBlock.position.z },
          snapshot,
        },
      };
    } catch (err) {
      return {
        ok: false,
        reason: err instanceof Error ? err.message : String(err),
        effectState: mutated ? 'unknown' : 'known',
        retrySafe: !mutated,
      };
    } finally {
      try {
        container?.close?.();
      } catch {
        // ignore
      }
    }
  },
  cancel(ctx) {
    stopPathfinder(ctx);
  },
};

// ---------------------------------------------------------------------------
// 4. smelt
// ---------------------------------------------------------------------------

const SMELT_SCHEMA = paramsSchema(
  {
    action: { type: 'string', enum: ['smelt', 'start', 'collect'], default: 'smelt' },
    input: { type: 'string', minLength: 1, maxLength: 128 },
    count: integerSchema(1, 64, 1),
    fuel: { type: 'string', minLength: 1, maxLength: 128 },
    maxDistance: integerSchema(4, 32, 12),
    waitMs: integerSchema(500, 120_000, 30_000),
  },
  [],
);
const bindSmelt = compileParams(SMELT_SCHEMA);

function findFuelStack(bot: Bot, preferred?: string): any | null {
  const items: any[] = (bot as any).inventory?.items?.() ?? [];
  if (preferred) {
    const p = bare(preferred);
    return items.find((i) => bare(i?.name) === p && (i.count ?? 0) > 0) ?? null;
  }
  for (const name of DEFAULT_FUELS) {
    const found = items.find((i) => bare(i?.name) === name && (i.count ?? 0) > 0);
    if (found) return found;
  }
  return null;
}

export const smeltSkill: SkillDefinition<{
  action?: 'smelt' | 'start' | 'collect';
  input?: string;
  count?: number;
  fuel?: string;
  maxDistance?: number;
  waitMs?: number;
}> = {
  id: 'smelt',
  title: 'Smelt, start async smelting, or collect furnace output',
  description:
    'Load fuel and input items into a nearby furnace and wait to collect (action=smelt), load and return immediately so bot can do other work while smelting (action=start), or collect already-smelted output (action=collect).',
  paramsSchema: SMELT_SCHEMA,
  estimatedMs: 12_000,
  interruptible: true,
  maxRuntimeMs: 125_000,
  cleanupMs: 300,
  preconditions(ctx, params) {
    const bound = bindSmelt(params ?? {});
    if (!bound.ok) return { ok: false, reasons: bound.reasons };
    const action = bound.value.action === 'collect' ? 'collect' : bound.value.action === 'start' ? 'start' : 'smelt';
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    const furnaces = findNearbyBlocks(ctx.bot, (name) => FURNACE_BLOCKS.has(name), maxDistance, 4);
    if (furnaces.length === 0) {
      return { ok: false, reasons: ['no furnace found nearby'] };
    }
    if (action === 'collect') {
      return { ok: true, reasons: [] };
    }
    if (typeof bound.value.input !== 'string' || !bound.value.input.trim()) {
      return { ok: false, reasons: ['input is required when action is smelt or start'] };
    }
    const input = bare(bound.value.input);
    if (countItem(ctx.bot, input) < 1) {
      return { ok: false, reasons: [`no ${input} in inventory to smelt`] };
    }
    const fuel = findFuelStack(ctx.bot, typeof bound.value.fuel === 'string' ? bound.value.fuel : undefined);
    if (!fuel) {
      return { ok: false, reasons: ['no fuel available in inventory'] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindSmelt(params ?? {});
    if (!bound.ok) return { ok: false, reason: bound.reasons.join('; '), effectState: 'known' };
    const action = bound.value.action === 'collect' ? 'collect' : bound.value.action === 'start' ? 'start' : 'smelt';
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    const waitMs = typeof bound.value.waitMs === 'number' ? bound.value.waitMs : 30_000;

    const furnaces = findNearbyBlocks(ctx.bot, (name) => FURNACE_BLOCKS.has(name), maxDistance, 4);
    if (furnaces.length === 0) return { ok: false, reason: 'no furnace found nearby', effectState: 'known' };
    const furnaceBlock = furnaces[0];
    const furnacePos = {
      x: Math.floor(furnaceBlock.position.x),
      y: Math.floor(furnaceBlock.position.y),
      z: Math.floor(furnaceBlock.position.z),
    };
    await moveNear(ctx, furnaceBlock.position, 3, signal);
    ensureNotAborted(signal);

    const bot: any = ctx.bot;
    if (typeof bot.openFurnace !== 'function') {
      return { ok: false, reason: 'openFurnace unavailable', effectState: 'known' };
    }

    if (action === 'collect') {
      let furnace: any = null;
      try {
        furnace = await tracked(ctx, 'smelt.open', bot.openFurnace(furnaceBlock));
        ensureNotAborted(signal);
        // Wait briefly for window slot sync, or a few seconds if actively smelting.
        const syncDeadline = Date.now() + Math.min(waitMs, 1500);
        let outputItem: any = furnace.outputItem?.() ?? null;
        while ((!outputItem || (outputItem.count ?? 0) <= 0) && Date.now() < syncDeadline && !signal.aborted) {
          await sleepAbortable(100, signal);
          outputItem = furnace.outputItem?.() ?? null;
        }
        if ((!outputItem || (outputItem.count ?? 0) <= 0) && (furnace.inputItem?.()?.count ?? 0) > 0 && (furnace.fuel ?? 0) > 0) {
          const smeltDeadline = Date.now() + Math.min(waitMs, 10_000);
          while ((!outputItem || (outputItem.count ?? 0) <= 0) && Date.now() < smeltDeadline && !signal.aborted) {
            await sleepAbortable(250, signal);
            outputItem = furnace.outputItem?.() ?? null;
          }
        }
        if (!outputItem || (outputItem.count ?? 0) <= 0) {
          return {
            ok: false,
            reason: 'furnace_output_empty',
            effectState: 'known',
            retrySafe: true,
            data: { action: 'collect', produced: 0 },
          };
        }
        const outName = bare(outputItem.name);
        const beforeOut = countItem(ctx.bot, outName);
        await tracked(ctx, 'smelt.takeOutput', furnace.takeOutput());
        const afterOut = countItem(ctx.bot, outName);
        const produced = Math.max(outputItem.count ?? 0, afterOut - beforeOut);
        return {
          ok: true,
          effectState: 'known',
          metrics: { produced },
          data: { action: 'collect', output: outName, produced, position: furnacePos },
        };
      } catch (err) {
        return {
          ok: false,
          reason: err instanceof Error ? err.message : String(err),
          effectState: 'unknown',
          retrySafe: false,
        };
      } finally {
        try {
          furnace?.close?.();
        } catch {
          // ignore
        }
      }
    }

    if (typeof bound.value.input !== 'string' || !bound.value.input.trim()) {
      return { ok: false, reason: 'input is required when action is smelt', effectState: 'known' };
    }
    const inputName = bare(bound.value.input);
    const requested = typeof bound.value.count === 'number' ? bound.value.count : 1;

    const inputStack = (bot.inventory?.items?.() ?? []).find((i: any) => bare(i?.name) === inputName);
    const fuelStack = findFuelStack(ctx.bot, typeof bound.value.fuel === 'string' ? bound.value.fuel : undefined);
    if (!inputStack) return { ok: false, reason: `no ${inputName} in inventory`, effectState: 'known' };
    if (!fuelStack) return { ok: false, reason: 'no fuel available in inventory', effectState: 'known' };

    const inputCount = Math.min(requested, countItem(ctx.bot, inputName));
    const fuelCount = Math.min(Math.max(1, Math.ceil(inputCount / 2)), fuelStack.count ?? 1);

    let furnace: any = null;
    let loaded = false;
    try {
      furnace = await tracked(ctx, 'smelt.open', bot.openFurnace(furnaceBlock));
      ensureNotAborted(signal);
      loaded = true;
      await tracked(ctx, 'smelt.putFuel', furnace.putFuel(fuelStack.type, null, fuelCount));
      await tracked(ctx, 'smelt.putInput', furnace.putInput(inputStack.type, null, inputCount));

      // Async start mode: load fuel + input and return immediately so the bot can
      // do other work while a short-term commitment tracks when to come back and collect.
      if (action === 'start') {
        const estimatedReadySec = Math.max(10, inputCount * 10);
        return {
          ok: true,
          effectState: 'known',
          metrics: { loaded: inputCount },
          data: {
            action: 'started',
            input: inputName,
            count: inputCount,
            fuel: bare(fuelStack.name),
            estimatedReadySec,
            position: furnacePos,
          },
        };
      }

      const deadline = Date.now() + waitMs;
      let outputItem: any = null;
      while (Date.now() < deadline && !signal.aborted) {
        outputItem = furnace.outputItem?.() ?? null;
        if (outputItem && (outputItem.count ?? 0) >= inputCount) break;
        const remainingInput = furnace.inputItem?.()?.count ?? 0;
        if (remainingInput === 0 && outputItem && (outputItem.count ?? 0) > 0) break;
        await sleepAbortable(Math.min(500, Math.max(50, deadline - Date.now())), signal);
      }

      outputItem = furnace.outputItem?.() ?? null;
      if (outputItem && (outputItem.count ?? 0) > 0) {
        const outName = bare(outputItem.name);
        const beforeOut = countItem(ctx.bot, outName);
        await tracked(ctx, 'smelt.takeOutput', furnace.takeOutput());
        const afterOut = countItem(ctx.bot, outName);
        const produced = Math.max(outputItem.count ?? 0, afterOut - beforeOut);
        return {
          ok: true,
          effectState: 'known',
          metrics: { produced },
          data: {
            action: 'smelt',
            input: inputName,
            output: outName,
            produced,
            fuel: bare(fuelStack.name),
            position: furnacePos,
          },
        };
      }
      return {
        ok: false,
        reason: 'smelt_output_not_ready',
        effectState: 'unknown',
        retrySafe: false,
        data: { input: inputName, loaded: inputCount },
      };
    } catch (err) {
      return {
        ok: false,
        reason: err instanceof Error ? err.message : String(err),
        effectState: loaded ? 'unknown' : 'known',
        retrySafe: !loaded,
      };
    } finally {
      try {
        furnace?.close?.();
      } catch {
        // ignore
      }
    }
  },
  cancel(ctx) {
    stopPathfinder(ctx);
  },
};

// ---------------------------------------------------------------------------
// 5. share_supply
// ---------------------------------------------------------------------------

const SHARE_SCHEMA = paramsSchema(
  {
    category: { type: 'string', enum: ['food', 'torch', 'material', 'auto'], default: 'auto' },
    item: { type: 'string', minLength: 1, maxLength: 128 },
    count: integerSchema(1, 64, 1),
  },
  [],
);
const bindShare = compileParams(SHARE_SCHEMA);

const MATERIAL_PREFS = ['cobblestone', 'oak_planks', 'spruce_planks', 'birch_planks', 'oak_log', 'coal', 'iron_ingot'];

function pickShareCandidate(
  bot: Bot,
  category: 'food' | 'torch' | 'material' | 'auto',
  explicitItem?: string,
  requestedCount?: number,
): { stack: any; name: string; count: number } | null {
  const items: any[] = (bot as any).inventory?.items?.() ?? [];
  const counts = countMap(bot);

  if (explicitItem) {
    const name = bare(explicitItem);
    const total = counts.get(name) ?? 0;
    const stack = items.find((i) => bare(i?.name) === name);
    if (!stack || total < 1) return null;
    return { stack, name, count: Math.min(requestedCount ?? 1, total) };
  }

  const foods = (bot as any).registry?.foodsByName ?? {};
  const findFood = () => {
    for (const item of items) {
      const name = bare(item?.name);
      if (!name) continue;
      if (item.foodPoints != null || foods[name] != null) {
        const total = counts.get(name) ?? 0;
        const shareable = total > 2 ? Math.min(requestedCount ?? Math.floor(total / 2), total - 1) : total;
        if (shareable >= 1) return { stack: item, name, count: Math.max(1, shareable) };
      }
    }
    return null;
  };

  const findTorch = () => {
    const total = counts.get('torch') ?? 0;
    const stack = items.find((i) => bare(i?.name) === 'torch');
    if (!stack || total < 2) return null;
    const shareable = Math.min(requestedCount ?? Math.min(8, Math.floor(total / 2)), total - 1);
    return { stack, name: 'torch', count: Math.max(1, shareable) };
  };

  const findMaterial = () => {
    for (const pref of MATERIAL_PREFS) {
      const total = counts.get(pref) ?? 0;
      if (total >= 4) {
        const stack = items.find((i) => bare(i?.name) === pref);
        if (stack) {
          return { stack, name: pref, count: Math.min(requestedCount ?? Math.min(16, Math.floor(total / 2)), total) };
        }
      }
    }
    return null;
  };

  if (category === 'food') return findFood();
  if (category === 'torch') return findTorch();
  if (category === 'material') return findMaterial();
  return findFood() ?? findTorch() ?? findMaterial();
}

export const shareSupplySkill: SkillDefinition<{
  category?: 'food' | 'torch' | 'material' | 'auto';
  item?: string;
  count?: number;
}> = {
  id: 'share_supply',
  title: 'Share supply with host',
  description: 'Walk up to the host, face them, and toss food, torches or materials from inventory.',
  paramsSchema: SHARE_SCHEMA,
  estimatedMs: 3000,
  interruptible: true,
  maxRuntimeMs: 12_000,
  cleanupMs: 200,
  preconditions(ctx, params) {
    const bound = bindShare(params ?? {});
    if (!bound.ok) return { ok: false, reasons: bound.reasons };
    const host = (ctx.bot as any).players?.[ctx.hostPlayer]?.entity;
    if (!host?.position) return { ok: false, reasons: ['host is not visible'] };
    const category = (bound.value.category ?? 'auto') as 'food' | 'torch' | 'material' | 'auto';
    const candidate = pickShareCandidate(
      ctx.bot,
      category,
      typeof bound.value.item === 'string' ? bound.value.item : undefined,
      typeof bound.value.count === 'number' ? bound.value.count : undefined,
    );
    if (!candidate) return { ok: false, reasons: [`no shareable ${category} supply in inventory`] };
    return { ok: true, reasons: [] };
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindShare(params ?? {});
    if (!bound.ok) return { ok: false, reason: bound.reasons.join('; '), effectState: 'known' };
    const bot: any = ctx.bot;
    const host = bot.players?.[ctx.hostPlayer]?.entity;
    if (!host?.position) return { ok: false, reason: 'host is not visible', effectState: 'known' };

    const category = (bound.value.category ?? 'auto') as 'food' | 'torch' | 'material' | 'auto';
    const candidate = pickShareCandidate(
      ctx.bot,
      category,
      typeof bound.value.item === 'string' ? bound.value.item : undefined,
      typeof bound.value.count === 'number' ? bound.value.count : undefined,
    );
    if (!candidate) return { ok: false, reason: 'no shareable supply in inventory', effectState: 'known' };

    await moveNear(ctx, host.position, 2, signal);
    ensureNotAborted(signal);

    if (typeof bot.lookAt === 'function') {
      try {
        await tracked(
          ctx,
          'share.lookAt',
          bot.lookAt(new Vec3(host.position.x, host.position.y + 1.5, host.position.z)),
        );
      } catch {
        // non-fatal
      }
    }

    const before = countItem(ctx.bot, candidate.name);
    let tossed = false;
    try {
      tossed = true;
      await tracked(ctx, 'share.toss', bot.toss(candidate.stack.type, null, candidate.count));
    } catch (err) {
      return {
        ok: false,
        reason: err instanceof Error ? err.message : String(err),
        effectState: tossed ? 'unknown' : 'known',
        retrySafe: !tossed,
      };
    }

    const after = countItem(ctx.bot, candidate.name);
    const delivered = Math.max(0, before - after);
    return {
      ok: delivered > 0,
      effectState: delivered > 0 ? 'known' : 'unknown',
      retrySafe: false,
      metrics: { delivered },
      data: { item: candidate.name, count: delivered, category },
    };
  },
  cancel(ctx) {
    stopPathfinder(ctx);
  },
};

// ---------------------------------------------------------------------------
// 6. travel (return home / go to POI / walk to gaze coordinates)
// ---------------------------------------------------------------------------

const TRAVEL_SCHEMA = paramsSchema(
  {
    x: { type: 'number', minimum: -30_000_000, maximum: 30_000_000 },
    y: { type: 'number', minimum: -64, maximum: 320 },
    z: { type: 'number', minimum: -30_000_000, maximum: 30_000_000 },
    range: integerSchema(1, 6, 2),
    label: { type: 'string', minLength: 1, maxLength: 64 },
  },
  ['x', 'y', 'z'],
);
const bindTravel = compileParams(TRAVEL_SCHEMA);

export const travelSkill: SkillDefinition<{
  x: number;
  y: number;
  z: number;
  range?: number;
  label?: string;
}> = {
  id: 'travel',
  title: 'Travel to coordinates',
  description: 'Navigate to target coordinates (home, chest, POI, or host gaze target) with arrival verification.',
  paramsSchema: TRAVEL_SCHEMA,
  estimatedMs: 10_000,
  interruptible: true,
  maxRuntimeMs: 60_000,
  cleanupMs: 250,
  preconditions(ctx, params) {
    const bound = bindTravel(params ?? {});
    if (!bound.ok) return { ok: false, reasons: bound.reasons };
    const pos = (ctx.bot as any).entity?.position;
    if (!pos) return { ok: false, reasons: ['bot position unavailable'] };
    const dist = dist3(pos, {
      x: Number(bound.value.x),
      y: Number(bound.value.y),
      z: Number(bound.value.z),
    });
    if (dist > 512) {
      return { ok: false, reasons: [`destination too far (${Math.round(dist)}m > 512m)`] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindTravel(params ?? {});
    if (!bound.ok) return { ok: false, reason: bound.reasons.join('; '), effectState: 'known' };
    const target = {
      x: Number(bound.value.x),
      y: Number(bound.value.y),
      z: Number(bound.value.z),
    };
    const range = typeof bound.value.range === 'number' ? bound.value.range : 2;
    const label = typeof bound.value.label === 'string' ? bound.value.label : undefined;

    try {
      await moveNear(ctx, target, range, signal);
    } catch (err) {
      return {
        ok: false,
        reason: err instanceof Error ? err.message : String(err),
        effectState: 'known',
        retrySafe: true,
      };
    }

    const pos = (ctx.bot as any).entity?.position;
    const finalDist = pos ? dist3(pos, target) : Infinity;
    const arrived = finalDist <= range + 2.0;
    return {
      ok: arrived,
      ...(arrived ? {} : { reason: `stopped ${finalDist.toFixed(1)}m from destination` }),
      effectState: 'known',
      metrics: { distance: Math.round(finalDist * 10) / 10 },
      data: {
        position: target,
        ...(label ? { label } : {}),
        finalDistance: Math.round(finalDist * 10) / 10,
      },
    };
  },
  cancel(ctx) {
    stopPathfinder(ctx);
  },
};
