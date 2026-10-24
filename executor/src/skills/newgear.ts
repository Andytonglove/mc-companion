/**
 * Helper used by other skills: craft a missing wooden sword/pickaxe **only**
 * when the materials and an existing crafting table make it possible.
 *
 * It never gathers, mines or places a table on its own; a caller that wants
 * table placement must do that explicitly. `newgear` is deliberately not a
 * catalogue skill.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext, SkillRunResult } from '../core/types.js';
import { ensureNotAborted } from './abortable.js';
import { countMap, createRecipeProvider, planCrafting } from './craftingSupport.js';
import { findCraftingTables } from './craftingTable.js';
import { craftItemInternal } from './crafting.js';
import { stripNamespace } from './params.js';

export type GearKind = 'sword' | 'pickaxe';
const GEAR_MATERIALS = ['netherite', 'diamond', 'iron', 'stone', 'wooden', 'golden'] as const;

export interface GearHit {
  name: string;
  item: any;
}

/** First inventory sword/pickaxe (any material), or null. */
export function findGear(bot: Bot, kind: GearKind): GearHit | null {
  const inventory = (bot as any).inventory;
  if (!inventory || typeof inventory.items !== 'function') return null;
  try {
    for (const item of inventory.items() ?? []) {
      if (!item || typeof item.name !== 'string') continue;
      const name = stripNamespace(item.name);
      if (GEAR_MATERIALS.some((material) => name === `${material}_${kind}`)) {
        return { name, item };
      }
    }
  } catch {
    return null;
  }
  return null;
}

export interface GearCraftability {
  ok: boolean;
  reason?: string;
  /** The wooden tool would be the item to craft. */
  item: string;
  hasTable: boolean;
}

/**
 * Checks feasibility without touching anything: enough logs/planks/sticks for
 * the wooden recipe (virtual stock) and an existing 3x3 table within 6 blocks.
 */
export function canCraftWoodenGear(bot: Bot, kind: GearKind): GearCraftability {
  const item = `wooden_${kind}`;
  const existing = findGear(bot, kind);
  const hasTable = findCraftingTables(bot, 6).length > 0;
  if (existing) return { ok: true, item, hasTable };
  const plan = planCrafting({
    item,
    count: 1,
    stock: countMap(bot),
    recipes: createRecipeProvider(bot),
    hasNearbyTable: hasTable,
  });
  if (!plan.ok) return { ok: false, reason: plan.reason, item, hasTable };
  if (plan.needsTable && !hasTable) {
    return { ok: false, reason: 'no_crafting_table', item, hasTable };
  }
  return { ok: true, item, hasTable };
}

export interface EnsureGearOptions {
  /** Default false: newgear never changes the world by placing a table. */
  allowTablePlacement?: boolean;
}

export interface EnsureGearResult {
  ok: boolean;
  crafted: boolean;
  item: string | null;
  reason?: string;
}

/**
 * Crafts the wooden tool when it is missing and materials exist. Returns
 * `crafted:false` when the bot already owns any sword/pickaxe of that kind.
 */
export async function ensureWoodenGear(
  ctx: SkillContext,
  signal: AbortSignal,
  kind: GearKind,
  options: EnsureGearOptions = {},
): Promise<EnsureGearResult> {
  const bot = ctx.bot;
  ensureNotAborted(signal);
  const existing = findGear(bot, kind);
  if (existing) return { ok: true, crafted: false, item: existing.name };
  const craftability = canCraftWoodenGear(bot, kind);
  if (!craftability.ok) {
    return { ok: false, crafted: false, item: null, reason: craftability.reason ?? 'materials_missing' };
  }
  const result: SkillRunResult = await craftItemInternal(ctx, signal, `wooden_${kind}`, 1, {
    allowTablePlacement: options.allowTablePlacement === true,
  });
  if (!result.ok) {
    return { ok: false, crafted: false, item: null, reason: result.reason ?? 'craft_failed' };
  }
  const after = findGear(bot, kind);
  if (!after) return { ok: false, crafted: true, item: null, reason: 'crafted_gear_not_found' };
  return { ok: true, crafted: true, item: after.name };
}
