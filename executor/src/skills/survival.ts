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
import { compileParams, integerSchema, paramsSchema, stripNamespace } from './params.js';

const require = createRequire(import.meta.url);

const AIR_BLOCKS = new Set(['air', 'cave_air', 'void_air']);
const CHEST_BLOCKS = new Set(['chest', 'trapped_chest', 'barrel']);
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
  try {
    const pf = require('mineflayer-pathfinder');
    const goal = new pf.goals.GoalNear(Math.floor(target.x), Math.floor(target.y), Math.floor(target.z), range);
    await tracked(ctx, 'survival.goto', bot.pathfinder.goto(goal));
  } catch (err) {
    if (signal.aborted) throw err;
    // Allow close-enough fallback if already within interaction reach
    const after = bot.entity?.position;
    if (!after || dist3(after, target) > range + 1.5) throw err;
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
  },
  [],
);
const bindSleep = compileParams(SLEEP_SCHEMA);

function isNightOrDusk(bot: Bot): boolean | null {
  const t = (bot as any).time?.timeOfDay;
  if (typeof t !== 'number' || !Number.isFinite(t)) return null;
  const mod = ((t % 24000) + 24000) % 24000;
  return mod >= 12000 || mod < 1000;
}

export const sleepSkill: SkillDefinition<{ maxDistance?: number }> = {
  id: 'sleep',
  title: 'Sleep in nearby bed',
  description: 'Walk to a nearby bed and sleep through the night (refuses during daytime).',
  paramsSchema: SLEEP_SCHEMA,
  estimatedMs: 4000,
  interruptible: true,
  maxRuntimeMs: 15_000,
  cleanupMs: 250,
  preconditions(ctx, params) {
    const bound = bindSleep(params ?? {});
    if (!bound.ok) return { ok: false, reasons: bound.reasons };
    const night = isNightOrDusk(ctx.bot);
    if (night === false) {
      return { ok: false, reasons: ['daytime_cannot_sleep'] };
    }
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    const beds = findNearbyBlocks(ctx.bot, isBedName, maxDistance, 4);
    if (beds.length === 0) {
      return { ok: false, reasons: ['no bed found nearby'] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindSleep(params ?? {});
    if (!bound.ok) return { ok: false, reason: bound.reasons.join('; '), effectState: 'known' };
    if (isNightOrDusk(ctx.bot) === false) {
      return { ok: false, reason: 'daytime_cannot_sleep', effectState: 'known' };
    }
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    const beds = findNearbyBlocks(ctx.bot, isBedName, maxDistance, 4);
    if (beds.length === 0) {
      return { ok: false, reason: 'no bed found nearby', effectState: 'known' };
    }
    const bed = beds[0];
    await moveNear(ctx, bed.position, 2, signal);
    ensureNotAborted(signal);

    const bot: any = ctx.bot;
    if (typeof bot.sleep !== 'function') {
      return { ok: false, reason: 'bot.sleep unavailable', effectState: 'known' };
    }
    try {
      await tracked(ctx, 'sleep.enter', bot.sleep(bed));
      return {
        ok: true,
        effectState: 'known',
        data: { bed: bare(bed.name), position: { x: bed.position.x, y: bed.position.y, z: bed.position.z } },
      };
    } catch (err) {
      return {
        ok: false,
        reason: err instanceof Error ? err.message : String(err),
        effectState: 'known',
        retrySafe: true,
      };
    }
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

export const chestSkill: SkillDefinition<{
  action?: 'inspect' | 'deposit' | 'withdraw';
  item?: string;
  count?: number;
  maxDistance?: number;
}> = {
  id: 'chest',
  title: 'Use nearby chest',
  description: 'Inspect, deposit into, or withdraw from a nearby chest/barrel and return a fresh container snapshot.',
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
    if ((action === 'deposit' || action === 'withdraw') && !item) {
      return { ok: false, reasons: [`chest ${action} requires an item name`] };
    }
    if (action === 'deposit' && countItem(ctx.bot, item) < 1) {
      return { ok: false, reasons: [`no ${item} in inventory to deposit`] };
    }
    const chests = findNearbyBlocks(ctx.bot, (name) => CHEST_BLOCKS.has(name), maxDistance, 4);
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

    const chests = findNearbyBlocks(ctx.bot, (name) => CHEST_BLOCKS.has(name), maxDistance, 4);
    if (chests.length === 0) return { ok: false, reason: 'no chest or barrel found nearby', effectState: 'known' };
    const chestBlock = chests[0];
    await moveNear(ctx, chestBlock.position, 3, signal);
    ensureNotAborted(signal);

    const bot: any = ctx.bot;
    const openFn = bot.openContainer ?? bot.openChest;
    if (typeof openFn !== 'function') {
      return { ok: false, reason: 'openContainer unavailable', effectState: 'known' };
    }

    let container: any = null;
    let mutated = false;
    try {
      container = await tracked(ctx, 'chest.open', openFn.call(bot, chestBlock));
      ensureNotAborted(signal);

      if (action === 'inspect') {
        const snapshot = summarizeContainer(container);
        return {
          ok: true,
          effectState: 'known',
          data: {
            action,
            position: { x: chestBlock.position.x, y: chestBlock.position.y, z: chestBlock.position.z },
            snapshot,
          },
        };
      }

      const beforeInv = countItem(ctx.bot, itemName);
      if (action === 'deposit') {
        const stack = (bot.inventory?.items?.() ?? []).find((i: any) => bare(i?.name) === itemName);
        if (!stack) return { ok: false, reason: `no ${itemName} in inventory`, effectState: 'known' };
        const toMove = Math.min(requested, beforeInv);
        mutated = true;
        await tracked(ctx, 'chest.deposit', container.deposit(stack.type, null, toMove));
        const afterInv = countItem(ctx.bot, itemName);
        const moved = Math.max(0, beforeInv - afterInv);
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
            snapshot: summarizeContainer(container),
          },
        };
      }

      // withdraw
      const chestItems: any[] = container.containerItems?.() ?? container.items?.() ?? [];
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
      const afterInv = countItem(ctx.bot, itemName);
      const moved = Math.max(0, afterInv - beforeInv);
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
          snapshot: summarizeContainer(container),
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
    input: { type: 'string', minLength: 1, maxLength: 128 },
    count: integerSchema(1, 64, 1),
    fuel: { type: 'string', minLength: 1, maxLength: 128 },
    maxDistance: integerSchema(4, 24, 12),
    waitMs: integerSchema(500, 120_000, 30_000),
  },
  ['input'],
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
  input: string;
  count?: number;
  fuel?: string;
  maxDistance?: number;
  waitMs?: number;
}> = {
  id: 'smelt',
  title: 'Smelt items in furnace',
  description: 'Load fuel and input items into a nearby furnace, wait for smelting, and collect the output.',
  paramsSchema: SMELT_SCHEMA,
  estimatedMs: 12_000,
  interruptible: true,
  maxRuntimeMs: 125_000,
  cleanupMs: 300,
  preconditions(ctx, params) {
    const bound = bindSmelt(params ?? {});
    if (!bound.ok) return { ok: false, reasons: bound.reasons };
    const input = bare(bound.value.input);
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    if (countItem(ctx.bot, input) < 1) {
      return { ok: false, reasons: [`no ${input} in inventory to smelt`] };
    }
    const fuel = findFuelStack(ctx.bot, typeof bound.value.fuel === 'string' ? bound.value.fuel : undefined);
    if (!fuel) {
      return { ok: false, reasons: ['no fuel available in inventory'] };
    }
    const furnaces = findNearbyBlocks(ctx.bot, (name) => FURNACE_BLOCKS.has(name), maxDistance, 4);
    if (furnaces.length === 0) {
      return { ok: false, reasons: ['no furnace found nearby'] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindSmelt(params ?? {});
    if (!bound.ok) return { ok: false, reason: bound.reasons.join('; '), effectState: 'known' };
    const inputName = bare(bound.value.input);
    const requested = typeof bound.value.count === 'number' ? bound.value.count : 1;
    const maxDistance = typeof bound.value.maxDistance === 'number' ? bound.value.maxDistance : 12;
    const waitMs = typeof bound.value.waitMs === 'number' ? bound.value.waitMs : 30_000;

    const furnaces = findNearbyBlocks(ctx.bot, (name) => FURNACE_BLOCKS.has(name), maxDistance, 4);
    if (furnaces.length === 0) return { ok: false, reason: 'no furnace found nearby', effectState: 'known' };
    const furnaceBlock = furnaces[0];
    await moveNear(ctx, furnaceBlock.position, 3, signal);
    ensureNotAborted(signal);

    const bot: any = ctx.bot;
    if (typeof bot.openFurnace !== 'function') {
      return { ok: false, reason: 'openFurnace unavailable', effectState: 'known' };
    }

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
          data: { input: inputName, output: outName, produced, fuel: bare(fuelStack.name) },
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
