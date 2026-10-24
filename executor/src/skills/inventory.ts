/**
 * Own-inventory helpers and the read-only `inventory` skill.
 *
 * Spec 4.3/7.1: the observation snapshot keeps one entry per inventory stack
 * (duplicates by name are allowed). Only this module aggregates across slots; a
 * concrete item can therefore appear in several stacks and must be summed here.
 */
import type { Bot } from 'mineflayer';
import type { Item } from 'prismarine-item';
import type { SkillContext, SkillDefinition, PreconditionResult, SkillRunResult } from '../core/types.js';
import {
  compileParams,
  expandItemSelector,
  isItemGroup,
  isItemRegistered,
  ITEM_SELECTOR,
  paramsSchema,
  stripNamespace,
} from './params.js';
import { ensureNotAborted } from './abortable.js';

export interface InventoryStackCount {
  /** Item name without namespace. */
  name: string;
  count: number;
  slot: number;
}

function rawItems(bot: Bot): Item[] {
  try {
    const items = bot.inventory.items();
    return Array.isArray(items) ? items : [];
  } catch {
    return [];
  }
}

/**
 * One entry per occupied inventory slot (hotbar included, armor/offhand are
 * equipment and not part of the inventory view). Duplicate names are kept.
 */
export function inventoryStacks(bot: Bot): InventoryStackCount[] {
  const items = rawItems(bot);
  const slots = (bot.inventory as unknown as { slots?: Array<Item | null> }).slots;
  const out: InventoryStackCount[] = [];
  for (let index = 0; index < items.length; index++) {
    const item = items[index];
    if (!item) continue;
    const name = stripNamespace(item.name);
    let slot = typeof item.slot === 'number' ? item.slot : -1;
    if (slot < 0 && Array.isArray(slots)) slot = slots.indexOf(item);
    if (slot < 0) slot = index;
    out.push({ name, count: item.count, slot });
  }
  return out;
}

/** Aggregates the whole own inventory by item name. */
export function sumInventoryByName(bot: Bot): Map<string, number> {
  const totals = new Map<string, number>();
  for (const stack of inventoryStacks(bot)) {
    totals.set(stack.name, (totals.get(stack.name) ?? 0) + stack.count);
  }
  return totals;
}

/** Total count of the named items across every own-inventory slot. */
export function countItems(bot: Bot, names: string[]): number {
  if (!Array.isArray(names) || names.length === 0) return 0;
  const wanted = new Set(names.map((name) => stripNamespace(name)));
  let total = 0;
  for (const stack of inventoryStacks(bot)) {
    if (wanted.has(stack.name)) total += stack.count;
  }
  return total;
}

// ---------------------------------------------------------------------------
// inventory skill
// ---------------------------------------------------------------------------

const INVENTORY_SCHEMA = paramsSchema({
  item: { type: 'string', pattern: ITEM_SELECTOR.source },
});

const bindInventoryParams = compileParams(INVENTORY_SCHEMA);

function isKnownSelector(selector: string): boolean {
  const bare = stripNamespace(selector);
  if (!ITEM_SELECTOR.test(bare)) return false;
  return isItemGroup(bare) || isItemRegistered(bare);
}

function selectorFrom(params: unknown): string | null {
  if (!params || typeof params !== 'object') return null;
  const value = (params as { item?: unknown }).item;
  return typeof value === 'string' ? value : null;
}

function inventoryPreconditions(_ctx: SkillContext, params?: Record<string, unknown>): PreconditionResult {
  const reasons: string[] = [];
  const selector = selectorFrom(params);
  if (selector != null && !isKnownSelector(selector)) {
    reasons.push(`unknown item selector: ${selector}`);
  }
  return { ok: reasons.length === 0, reasons };
}

/**
 * Read-only aggregation. `item` accepts a bare item name or a finite group;
 * `wood`/`logs` expand to logs only and can never match planks.
 */
export const inventorySkill: SkillDefinition<Record<string, unknown>> = {
  id: 'inventory',
  title: 'Inspect own inventory',
  description:
    'Aggregate the bot own inventory across every slot, highest count first. Optional `item` filters by a bare item name or a finite group (wood/logs never match planks).',
  paramsSchema: INVENTORY_SCHEMA,
  estimatedMs: 50,
  interruptible: true,
  maxRuntimeMs: 1000,
  cleanupMs: 100,
  preconditions: inventoryPreconditions,
  cancel(): void {
    // Read-only skill: there is no native body operation to stop.
  },
  async run(ctx, params, signal): Promise<SkillRunResult> {
    ensureNotAborted(signal);
    const bound = bindInventoryParams(params);
    if (!bound.ok) {
      return {
        ok: false,
        reason: `invalid params: ${bound.reasons.join('; ')}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    const selector = typeof bound.value.item === 'string' ? bound.value.item : null;
    let allowed: Set<string> | null = null;
    if (selector != null) {
      const expanded = expandItemSelector(selector);
      if (expanded.length === 0) {
        return {
          ok: false,
          reason: `unknown item selector: ${selector}`,
          effectState: 'known',
          retrySafe: true,
        };
      }
      allowed = new Set(expanded.map((name) => stripNamespace(name)));
    }
    const totals = new Map<string, number>();
    for (const stack of inventoryStacks(ctx.bot)) {
      if (allowed && !allowed.has(stack.name)) continue;
      totals.set(stack.name, (totals.get(stack.name) ?? 0) + stack.count);
    }
    const items = [...totals.entries()]
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => (b.count - a.count) || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    const totalCount = items.reduce((sum, entry) => sum + entry.count, 0);
    const data: Record<string, unknown> = { kind: 'inventory', items, totalCount };
    if (selector != null) data.item = stripNamespace(selector);
    return {
      ok: true,
      effectState: 'known',
      retrySafe: true,
      metrics: { totalCount },
      data,
    };
  },
};
