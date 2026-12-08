/**
 * `craft_item` — finite-whitelist crafting with virtual-stock pre-planning and
 * 1.21.6 window discipline (spec 7.4).
 *
 * Everything is planned before the first native call: material shortages fail
 * before a crafting table is crafted or placed. Each recipe group is one
 * `bot.craft` call, verified against the inventory delta before the next group.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import { Vec3 } from 'vec3';
import {
  canonicalItemName,
  compileParams,
  integerSchema,
  paramsSchema,
  stripNamespace,
} from './params.js';
import { ensureNotAborted, sleepAbortable, tracked } from './abortable.js';
import { pathfinderGoals } from './miningSupport.js';
import {
  countItem,
  countMap,
  createRecipeProvider,
  isCraftableItem,
  maxRequestCount,
  planCrafting,
  readCraftingWindowState,
  closeCraftingWindowAfterSync,
  ownsWindow,
  syncCraftingWindow,
  type CraftGroup,
} from './craftingSupport.js';
import {
  TABLE_REUSE_RADIUS,
  ensureCraftingTable,
  findCraftingTables,
  isAirBlock,
} from './craftingTable.js';

export interface CraftItemParams {
  item: string;
  count: number;
}

export interface CraftItemOptions {
  /** newgear-style callers must not place a crafting table. */
  allowTablePlacement: boolean;
}

const CRAFT_SCHEMA = paramsSchema(
  {
    item: { type: 'string', pattern: '^[a-z0-9_]{1,128}$' },
    count: integerSchema(1, 256, 1),
  },
  ['item'],
);

const bindCraftParams = compileParams(CRAFT_SCHEMA);

interface ExecutedCraft {
  item: string;
  operations: number;
  resultCount: number;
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

function blockAt(bot: Bot, position: { x: number; y: number; z: number }): any {
  try {
    // mineflayer requires a Vec3 (it calls pos.floored()).
    return (bot as any).blockAt(new Vec3(position.x, position.y, position.z)) ?? null;
  } catch {
    return null;
  }
}

function distanceTo(bot: Bot, position: { x: number; y: number; z: number }): number {
  const self = (bot as any).entity?.position;
  if (!self) return 0;
  return Math.hypot(self.x - position.x, self.y - position.y, self.z - position.z);
}

async function goNearTable(
  ctx: SkillContext,
  signal: AbortSignal,
  position: { x: number; y: number; z: number },
): Promise<void> {
  const bot: any = ctx.bot;
  if (distanceTo(bot, position) <= 3) return;
  const pathfinder = bot.pathfinder;
  if (!pathfinder || typeof pathfinder.goto !== 'function') return;
  ensureNotAborted(signal);
  const goals = pathfinderGoals();
  if (!goals) return;
  const goal = new goals.GoalNear(position.x, position.y, position.z, 2);
  try {
    await tracked(ctx, 'goto', withTimeout(Promise.resolve(pathfinder.goto(goal)), 10000, 'table_goto'));
  } catch {
    // The craft call reports the real failure if the table cannot be reached.
  }
}

async function waitForCount(
  bot: Bot,
  item: string,
  minimum: number,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<number> {
  const deadline = Date.now() + timeoutMs;
  let value = countItem(bot, item);
  while (value < minimum && Date.now() < deadline) {
    if (signal.aborted) break;
    try {
      await sleepAbortable(25, signal);
    } catch {
      break;
    }
    value = countItem(bot, item);
  }
  return value;
}

function failure(
  reason: string,
  data: Record<string, unknown>,
  options: { effectState?: 'known' | 'unknown'; retrySafe?: boolean } = {},
): SkillRunResult {
  return {
    ok: false,
    reason,
    effectState: options.effectState ?? 'known',
    retrySafe: options.retrySafe ?? true,
    data,
  };
}

async function closeOwnedCraftingWindow(ctx: SkillContext, bot: Bot, openedWindow: unknown): Promise<void> {
  const current = (bot as any).currentWindow;
  if (!current) return;
  if (typeof current.type === 'string' && !current.type.startsWith('minecraft:crafting')) return;
  if (openedWindow != null && !ownsWindow(bot, current)) return;
  try {
    await closeCraftingWindowAfterSync(ctx, bot, current);
  } catch {
    // closing is best effort; the scheduler's stop path owns hard failures
  }
}

/**
 * Shared implementation used by `craft_item` and by `newgear.ts`. The caller
 * has already validated `item`, `count` and the whitelist.
 */
export async function craftItemInternal(
  ctx: SkillContext,
  signal: AbortSignal,
  item: string,
  count: number,
  options: CraftItemOptions = { allowTablePlacement: true },
): Promise<SkillRunResult> {
  const bot = ctx.bot;
  ensureNotAborted(signal);
  const target = stripNamespace(item);
  const baseData = {
    kind: 'craft_failed',
    item: target,
    requestedCount: count,
  };

  if (!isCraftableItem(target)) {
    return failure(`item_not_in_finite_whitelist:${target}`, { ...baseData, shortages: [] });
  }
  if (!Number.isInteger(count) || count < 1 || count > 256) {
    return failure(`count_out_of_range:${count}`, { ...baseData, shortages: [] });
  }
  if (count > maxRequestCount(target)) {
    return failure(`count_exceeds_recipe_limit:${target}:${maxRequestCount(target)}`, {
      ...baseData,
      shortages: [],
    });
  }
  if ((bot as any).currentWindow != null) {
    return failure('window_busy', baseData);
  }

  const initialCount = countItem(bot, target);
  const tables = findCraftingTables(bot, TABLE_REUSE_RADIUS);
  const hasNearbyTable = tables.length > 0;
  const recipes = createRecipeProvider(bot);
  const plan = planCrafting({
    item: target,
    count,
    stock: countMap(bot),
    recipes,
    hasNearbyTable,
  });
  if (!plan.ok) {
    return failure(plan.reason, { ...baseData, shortages: plan.shortages });
  }

  let tablePosition: { x: number; y: number; z: number } | null = tables[0]?.position ?? null;
  let tableBlock: unknown = null;
  let tableUsed: { x: number; y: number; z: number } | null = tablePosition;
  const crafts: ExecutedCraft[] = [];
  let executedOperations = 0;
  let cursor: string | null = null;
  let openedWindow: unknown = null;
  let effectState: 'known' | 'unknown' = 'known';

  const partialData = (): Record<string, unknown> => ({
    kind: 'craft_partial',
    item: target,
    requestedCount: count,
    actualCount: Math.max(0, countItem(bot, target) - initialCount),
    consumed: plan.consumed,
    crafts,
    grid: plan.needsTable ? '3x3' : '2x2',
    cursor,
    ...(tableUsed ? { table: { x: tableUsed.x, y: tableUsed.y, z: tableUsed.z } } : {}),
  });

  const resolveTable = async (): Promise<{ ok: boolean; reason?: string; effectState: 'known' | 'unknown' }> => {
    if (tableBlock && tablePosition) {
      const block = blockAt(bot, tablePosition);
      if (block && stripNamespace(block.name) === 'crafting_table') {
        tableBlock = block;
        return { ok: true, effectState: 'known' };
      }
      tableBlock = null;
    }
    if (!options.allowTablePlacement) {
      const existing = findCraftingTables(bot, TABLE_REUSE_RADIUS)[0];
      if (!existing) return { ok: false, reason: 'crafting_table_unavailable', effectState: 'known' };
      tablePosition = existing.position;
      tableUsed = existing.position;
      tableBlock = blockAt(bot, existing.position);
      return tableBlock
        ? { ok: true, effectState: 'known' }
        : { ok: false, reason: 'crafting_table_unloaded', effectState: 'known' };
    }
    const ensured = await ensureCraftingTable(ctx, signal, {
      reference: (bot as any).entity?.position ?? { x: 0, y: 0, z: 0 },
      maxDistance: 3,
    });
    if (!ensured.ok || !ensured.position) {
      return {
        ok: false,
        reason: ensured.reason ?? 'crafting_table_placement_failed',
        effectState: ensured.effectState,
      };
    }
    tablePosition = ensured.position;
    tableUsed = ensured.position;
    tableBlock = blockAt(bot, ensured.position);
    return tableBlock
      ? { ok: true, effectState: 'known' }
      : { ok: false, reason: 'crafting_table_unloaded', effectState: 'known' };
  };

  try {
    for (const group of plan.groups as CraftGroup[]) {
      ensureNotAborted(signal);
      if (group.requiresTable) {
        const table = await resolveTable();
        if (!table.ok) {
          effectState = table.effectState;
          return failure(table.reason ?? 'crafting_table_unavailable', partialData(), {
            effectState,
            retrySafe: effectState === 'known' && crafts.length === 0,
          });
        }
        if (tablePosition) await goNearTable(ctx, signal, tablePosition);
      }
      const before = countItem(bot, group.item);
      openedWindow = (bot as any).currentWindow ?? null;
      // Craft and verify ONE operation at a time. Batching several operations
      // into a single bot.craft() call makes a single rejected click (stateId
      // desync on 1.21.6) silently lose an entire batch's output, which then
      // shows up as an unexplained shortfall.
      try {
        for (let op = 0; op < group.operations; op += 1) {
          ensureNotAborted(signal);
          const opBefore = countItem(bot, group.item);
          await tracked(
            ctx,
            'craft',
            withTimeout(
              Promise.resolve((bot as any).craft(group.recipe, 1, tableBlock ?? undefined)),
              30000,
              'craft',
            ),
          );
          const opAfter = await waitForCount(bot, group.item, opBefore + group.resultCount, 5000, signal);
          if (opAfter - opBefore < group.resultCount) {
            effectState = 'unknown';
            await closeOwnedCraftingWindow(ctx, bot, openedWindow);
            return failure(
              `craft_verification_failed:${group.item}`,
              { ...partialData(), delta: opAfter - before, required: group.resultCount * group.operations },
              { effectState, retrySafe: false },
            );
          }
          try {
            await syncCraftingWindow(ctx, bot, tableBlock ? (bot as any).currentWindow : (bot as any).inventory);
          } catch {
            // the inventory delta check below remains the authoritative evidence
          }
        }
      } catch (err) {
        effectState = 'unknown';
        await closeOwnedCraftingWindow(ctx, bot, openedWindow);
        const message = err instanceof Error ? err.message : String(err);
        return failure(`craft_native_error:${message}`, partialData(), {
          effectState: 'unknown',
          retrySafe: false,
        });
      }
      const required = group.resultCount * group.operations;
      const after = await waitForCount(bot, group.item, before + required, 5000, signal);
      const delta = after - before;
      if (delta < required) {
        effectState = 'unknown';
        await closeOwnedCraftingWindow(ctx, bot, openedWindow);
        return failure(`craft_verification_failed:${group.item}`, { ...partialData(), delta, required }, {
          effectState: 'unknown',
          retrySafe: false,
        });
      }
      crafts.push({ item: group.item, operations: group.operations, resultCount: group.resultCount });
      executedOperations += group.operations;
      cursor = readCraftingWindowState(bot).cursor;
      if (!group.requiresTable) {
        // 2x2 crafting uses the player inventory window (id 0); resync it too.
        try {
          await syncCraftingWindow(ctx, bot, (bot as any).inventory);
        } catch {
          // The inventory delta check below is the authoritative evidence.
        }
      }
      await closeOwnedCraftingWindow(ctx, bot, openedWindow);
    }

    const finalCount = await waitForCount(bot, target, initialCount + count, 5000, signal);
    const actualCount = finalCount - initialCount;
    if (actualCount < count) {
      return failure('final_output_shortfall', { ...partialData(), actualCount }, {
        effectState: 'unknown',
        retrySafe: false,
      });
    }
    return {
      ok: true,
      effectState: 'known',
      retrySafe: false,
      data: {
        kind: 'crafted',
        item: target,
        actualCount,
        requestedCount: count,
        consumed: plan.consumed,
        crafts,
        operations: executedOperations,
        grid: plan.needsTable ? '3x3' : '2x2',
        cursor,
        ...(tableUsed ? { table: { x: tableUsed.x, y: tableUsed.y, z: tableUsed.z } } : {}),
      },
    };
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw err;
    }
    const message = err instanceof Error ? err.message : String(err);
    if (message.includes('aborted') || message.includes('abort')) throw err;
    return failure(`craft_failed:${message}`, partialData(), {
      effectState,
      retrySafe: effectState !== 'known',
    });
  }
}

function parseCraftParams(raw: unknown): { ok: true; value: CraftItemParams } | { ok: false; reasons: string[] } {
  const bound = bindCraftParams(raw ?? {});
  if (!bound.ok) return { ok: false, reasons: bound.reasons };
  const item = canonicalItemName(bound.value.item);
  if (!item) return { ok: false, reasons: ['item must be a registered item name'] };
  if (!isCraftableItem(item)) {
    return { ok: false, reasons: [`item is not in the finite crafting whitelist: ${item}`] };
  }
  const count = typeof bound.value.count === 'number' ? bound.value.count : 1;
  if (!Number.isInteger(count) || count < 1 || count > 256) {
    return { ok: false, reasons: ['count must be an integer in 1..256'] };
  }
  if (count > maxRequestCount(item)) {
    return { ok: false, reasons: [`count for ${item} must be <= ${maxRequestCount(item)}`] };
  }
  return { ok: true, value: { item, count } };
}

export const craftItemSkill: SkillDefinition<CraftItemParams> = {
  id: 'craft_item',
  title: 'Craft item',
  description:
    'Crafts one item from the finite recipe whitelist using existing logs, planks and sticks. ' +
    'The count is added output, grouped recipes round up, and a 3x3 recipe crafts or reuses a safe table.',
  paramsSchema: CRAFT_SCHEMA,
  estimatedMs: 5000,
  interruptible: true,
  maxRuntimeMs: 120000,
  cleanupMs: 10000,
  preconditions(ctx: SkillContext, params?: Partial<CraftItemParams>) {
    const parsed = parseCraftParams(params ?? {});
    if (!parsed.ok) return { ok: false, reasons: parsed.reasons };
    if ((ctx.bot as any).currentWindow != null) {
      return { ok: false, reasons: ['another window is already open'] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx: SkillContext, params: CraftItemParams, signal: AbortSignal): Promise<SkillRunResult> {
    const parsed = parseCraftParams(params);
    if (!parsed.ok) {
      return failure(parsed.reasons.join('; '), {
        kind: 'craft_failed',
        item: null,
        requestedCount: null,
        shortages: [],
      });
    }
    return craftItemInternal(ctx, signal, parsed.value.item, parsed.value.count, { allowTablePlacement: true });
  },
  cancel(ctx: SkillContext, _params: CraftItemParams, reason: string) {
    // Never kill an in-flight bot.craft: the scheduler waits for the tracked
    // native promise. Cancellation only stops future groups (signal checks).
    ctx.log('craft_item_cancel_requested', { reason });
  },
};

/** Exported for unit tests: 2x2 vs 3x3 classification of a planned group. */
export function craftGridFor(group: CraftGroup): '2x2' | '3x3' {
  return group.requiresTable ? '3x3' : '2x2';
}

/** Exported for unit tests: true when the block is empty air. */
export function craftWindowIsCrafting(window: unknown): boolean {
  const anyWindow = window as { type?: unknown } | null;
  return Boolean(anyWindow && typeof anyWindow.type === 'string' && anyWindow.type.startsWith('minecraft:crafting'));
}

export const __test = { isAirBlock, blockAt };
