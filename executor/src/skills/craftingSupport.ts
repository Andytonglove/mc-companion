/**
 * Finite crafting whitelist, recipe normalisation, dependency expansion and
 * virtual-stock planning (spec 7.4).
 *
 * The planner never touches the world: it consumes a *copy* of the inventory,
 * expands only the convertible base items (logs -> planks -> sticks), merges
 * shortages and reports the exact operation groups that `craft_item` will run.
 * Nothing is mined, smelted or substituted: an absent ingredient is a shortage.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext } from '../core/types.js';
import { tracked } from './abortable.js';
import { registry, stripNamespace, WOOD_TYPES } from './params.js';

/** Hard caps from spec 7.4. */
export const MAX_OPERATIONS = 160;
export const MAX_RECIPE_VARIANTS = 96;
/** Maximum recipe nesting (target -> ingredient -> ... -> raw log). */
export const MAX_VARIANT_DEPTH = 3;
/**
 * Automatic dependency expansion below the direct ingredients. With
 * `MAX_VARIANT_DEPTH = 3` this allows exactly `logs -> planks -> sticks`
 * below a tool and nothing deeper (no auto-smelting of ore).
 */
export const MAX_DEPENDENCY_DEPTH = 2;
/** Internal guard so a malformed recipe graph can never recurse forever. */
const MAX_RECIPE_DEPTH = 4;

const TOOL_KINDS = ['sword', 'pickaxe', 'axe', 'shovel', 'hoe'] as const;
const ARMOR_KINDS = ['helmet', 'chestplate', 'leggings', 'boots'] as const;
const TOOL_MATERIALS = ['wooden', 'stone', 'iron', 'diamond'] as const;
const ARMOR_MATERIALS = ['iron', 'diamond'] as const;
const BED_COLORS = [
  'white',
  'light_gray',
  'gray',
  'black',
  'brown',
  'red',
  'orange',
  'yellow',
  'lime',
  'green',
  'cyan',
  'light_blue',
  'blue',
  'purple',
  'magenta',
  'pink',
] as const;

function buildWhitelist(): Set<string> {
  const out = new Set<string>();
  const add = (name: string): void => {
    if (registry.itemsByName[name]) out.add(name);
  };
  for (const wood of WOOD_TYPES) {
    add(`${wood}_planks`);
    add(`${wood}_door`);
  }
  for (const color of BED_COLORS) {
    add(`${color}_bed`);
  }
  add('crafting_table');
  add('stick');
  for (const material of TOOL_MATERIALS) {
    for (const kind of TOOL_KINDS) add(`${material}_${kind}`);
  }
  for (const material of ARMOR_MATERIALS) {
    for (const kind of ARMOR_KINDS) add(`${material}_${kind}`);
  }
  add('furnace');
  add('chest');
  add('shield');
  add('torch');
  add('iron_door');
  add('shears');
  add('bucket');
  add('bread');
  add('flint_and_steel');
  add('bow');
  add('arrow');
  return out;
}

/** Every output the finite whitelist can produce (spec 7.4). */
export const CRAFTABLE_ITEMS: ReadonlySet<string> = buildWhitelist();

export function isCraftableItem(name: unknown): name is string {
  return typeof name === 'string' && CRAFTABLE_ITEMS.has(stripNamespace(name));
}

/**
 * `count` is the added output count. Plank recipes are allowed up to 256,
 * every other whitelisted recipe stops at 64 (spec 7.1/7.4).
 */
export function maxRequestCount(item: string): number {
  const bare = stripNamespace(item);
  return bare.endsWith('_planks') ? 256 : 64;
}

export interface CraftIngredient {
  name: string;
  count: number;
}

export interface NormalizedRecipe {
  /** Result item name (bare). */
  item: string;
  resultCount: number;
  requiresTable: boolean;
  /** Consumption of one craft operation. */
  ingredients: CraftIngredient[];
  /** Original recipe object, handed back to `bot.craft`. */
  raw: unknown;
}

export interface CraftGroup {
  item: string;
  /** Number of `bot.craft` operations for this group. */
  operations: number;
  resultCount: number;
  requiresTable: boolean;
  ingredients: CraftIngredient[];
  recipe: unknown;
}

export interface CraftPlan {
  target: string;
  requestedCount: number;
  groups: CraftGroup[];
  /** Every ingredient consumed across all groups (aggregated). */
  consumed: CraftIngredient[];
  /** Output of the target item that the groups will produce. */
  produced: number;
  needsTable: boolean;
  /** True when a crafting table itself had to be included in the plan. */
  tablePlanned: boolean;
  totalOperations: number;
}

export interface CraftPlanFailure {
  ok: false;
  reason: string;
  shortages: CraftIngredient[];
}

export type CraftPlanResult = ({ ok: true } & CraftPlan) | CraftPlanFailure;

export type RecipeProvider = (item: string) => NormalizedRecipe[];

interface PlanSuccess {
  ok: true;
  groups: CraftGroup[];
  consumed: Map<string, number>;
  operations: number;
  needsTable: boolean;
}

interface PlanFailure {
  ok: false;
  reason: string;
  shortages: Map<string, number>;
}

function entryId(entry: unknown): number | null {
  if (typeof entry === 'number') return entry;
  if (Array.isArray(entry)) {
    for (const nested of entry) {
      const id = entryId(nested);
      if (id != null) return id;
    }
    return null;
  }
  if (entry && typeof entry === 'object') {
    const id = (entry as { id?: unknown }).id;
    if (typeof id === 'number') return id;
  }
  return null;
}

function collectIngredient(
  counts: Map<number, number>,
  entry: unknown,
): void {
  if (entry == null) return;
  const id = entryId(entry);
  if (id == null || id < 0) return;
  counts.set(id, (counts.get(id) ?? 0) + 1);
}

/** Normalises a mineflayer/prismarine-recipe object (real or fake) to bare names. */
export function normalizeRecipe(expectedItem: string, raw: unknown): NormalizedRecipe | null {
  if (!raw || typeof raw !== 'object') return null;
  const recipe = raw as {
    inShape?: unknown;
    ingredients?: unknown;
    result?: { id?: unknown; count?: unknown };
    requiresTable?: unknown;
  };
  const resultId = typeof recipe.result?.id === 'number' ? recipe.result.id : null;
  if (resultId == null) return null;
  const resultDef = registry.items[resultId];
  if (!resultDef) return null;
  const item = stripNamespace(resultDef.name);
  if (item !== stripNamespace(expectedItem)) return null;
  const resultCountRaw = recipe.result?.count;
  const resultCount = typeof resultCountRaw === 'number' && resultCountRaw > 0 ? resultCountRaw : 1;

  const counts = new Map<number, number>();
  let shapedRows = 0;
  let shapedCols = 0;
  if (Array.isArray(recipe.inShape)) {
    shapedRows = recipe.inShape.length;
    for (const row of recipe.inShape) {
      if (!Array.isArray(row)) continue;
      shapedCols = Math.max(shapedCols, row.length);
      for (const cell of row) collectIngredient(counts, cell);
    }
  } else if (Array.isArray(recipe.ingredients)) {
    for (const cell of recipe.ingredients) collectIngredient(counts, cell);
  }
  const ingredients: CraftIngredient[] = [];
  for (const [id, count] of counts) {
    const def = registry.items[id];
    if (!def) continue;
    ingredients.push({ name: stripNamespace(def.name), count });
  }
  ingredients.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  if (ingredients.length === 0) return null;

  let requiresTable: boolean;
  if (typeof recipe.requiresTable === 'boolean') {
    requiresTable = recipe.requiresTable;
  } else if (shapedRows > 2 || shapedCols > 2) {
    requiresTable = true;
  } else if (!Array.isArray(recipe.inShape) && ingredients.length > 4) {
    requiresTable = true;
  } else {
    requiresTable = false;
  }
  return { item, resultCount, requiresTable, ingredients, raw };
}

/**
 * Returns every variant the bot can craft for `item`, with a stable order.
 * The caller passes a live bot so both mineflayer's prismarine-recipe objects
 * and the fake harness' raw recipe rows are accepted.
 */
export function recipeVariants(bot: Bot, item: string): NormalizedRecipe[] {
  const bare = stripNamespace(item);
  const def = registry.itemsByName[bare];
  if (!def) return [];
  const recipesAll = (bot as unknown as {
    recipesAll?: (id: number, metadata?: unknown, craftingTable?: unknown) => unknown[];
  }).recipesAll;
  if (typeof recipesAll !== 'function') return [];
  let raw: unknown[] = [];
  try {
    raw = recipesAll.call(bot, def.id, null, true) ?? [];
  } catch {
    return [];
  }
  const out: NormalizedRecipe[] = [];
  const seen = new Set<string>();
  for (const entry of raw) {
    const normalized = normalizeRecipe(bare, entry);
    if (!normalized) continue;
    const key = JSON.stringify([normalized.item, normalized.resultCount, normalized.ingredients]);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(normalized);
    if (out.length >= MAX_RECIPE_VARIANTS) break;
  }
  return out;
}

/** Cached recipe provider used by a single skill run. */
export function createRecipeProvider(bot: Bot): RecipeProvider {
  const cache = new Map<string, NormalizedRecipe[]>();
  return (item: string): NormalizedRecipe[] => {
    const bare = stripNamespace(item);
    const cached = cache.get(bare);
    if (cached) return cached;
    const variants = recipeVariants(bot, bare);
    cache.set(bare, variants);
    return variants;
  };
}

// ---------------------------------------------------------------------------
// Inventory helpers (player inventory only: slots, not equipped armour)
// ---------------------------------------------------------------------------

export interface InventoryStack {
  name: string;
  count: number;
}

export function inventoryStacks(bot: Bot): InventoryStack[] {
  const inventory = (bot as unknown as { inventory?: { items?: () => unknown[] } }).inventory;
  if (!inventory || typeof inventory.items !== 'function') return [];
  const out: InventoryStack[] = [];
  let items: unknown[] = [];
  try {
    items = inventory.items() ?? [];
  } catch {
    return [];
  }
  for (const raw of items) {
    if (!raw || typeof raw !== 'object') continue;
    const item = raw as { name?: unknown; count?: unknown };
    if (typeof item.name !== 'string') continue;
    const count = typeof item.count === 'number' ? item.count : 0;
    if (count <= 0) continue;
    out.push({ name: stripNamespace(item.name), count });
  }
  return out;
}

export function countMap(bot: Bot): Map<string, number> {
  const map = new Map<string, number>();
  for (const stack of inventoryStacks(bot)) {
    map.set(stack.name, (map.get(stack.name) ?? 0) + stack.count);
  }
  return map;
}

export function countItem(bot: Bot, name: string): number {
  return countMap(bot).get(stripNamespace(name)) ?? 0;
}

export function totalCount(bot: Bot, names: readonly string[]): number {
  const map = countMap(bot);
  let total = 0;
  for (const name of names) total += map.get(stripNamespace(name)) ?? 0;
  return total;
}

/** Finds the first inventory item object matching a bare item name. */
export function findInventoryItem(bot: Bot, name: string): unknown | null {
  const inventory = (bot as unknown as { inventory?: { items?: () => unknown[] } }).inventory;
  if (!inventory || typeof inventory.items !== 'function') return null;
  const bare = stripNamespace(name);
  try {
    for (const raw of inventory.items() ?? []) {
      if (!raw || typeof raw !== 'object') continue;
      const item = raw as { name?: unknown; count?: unknown };
      if (typeof item.name !== 'string') continue;
      if (stripNamespace(item.name) !== bare) continue;
      if (typeof item.count === 'number' && item.count <= 0) continue;
      return raw;
    }
  } catch {
    return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------

interface PlanRequest {
  item: string;
  count: number;
  /** Virtual stock; cloned internally, never mutated. */
  stock: Map<string, number>;
  recipes: RecipeProvider;
  hasNearbyTable: boolean;
}

function cloneStock(stock: Map<string, number>): Map<string, number> {
  return new Map(stock);
}

function commitStock(target: Map<string, number>, source: Map<string, number>): void {
  target.clear();
  for (const [name, count] of source) {
    if (count > 0) target.set(name, count);
  }
}

function shortageTotal(shortages: Map<string, number>): number {
  let total = 0;
  for (const count of shortages.values()) total += Math.max(0, count);
  return total;
}

function mergeShortages(target: Map<string, number>, source: Map<string, number>): void {
  for (const [name, count] of source) {
    target.set(name, Math.max(target.get(name) ?? 0, count));
  }
}

const PREFERRED_OVERWORLD_MATERIALS: ReadonlySet<string> = new Set([
  'oak_log',
  'oak_planks',
  'birch_log',
  'spruce_log',
  'cobblestone',
  'stone',
  'coal',
  'stick',
  'iron_ingot',
]);

function shortagePenalty(shortages: Map<string, number>): number {
  // Prefer fewer total missing items; break ties toward common Overworld materials
  // (e.g., cobblestone over blackstone/cobbled_deepslate, oak_log over crimson_stem).
  let total = 0;
  let exotic = 0;
  for (const [name, count] of shortages) {
    const c = Math.max(0, count);
    total += c;
    if (c > 0 && !PREFERRED_OVERWORLD_MATERIALS.has(name)) exotic += 1;
  }
  return total * 100 + exotic * 10 + shortages.size;
}

function pickBetterFailure(previous: PlanFailure | null, next: PlanFailure): PlanFailure {
  if (!previous) return next;
  if (previous.shortages.size === 0) return next;
  if (next.shortages.size === 0) return previous;
  return shortagePenalty(next.shortages) < shortagePenalty(previous.shortages) ? next : previous;
}

function shortageList(shortages: Map<string, number>): CraftIngredient[] {
  return [...shortages.entries()]
    .filter(([, count]) => count > 0)
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .map(([name, count]) => ({ name, count }));
}

function failure(reason: string, shortages: Map<string, number> = new Map()): PlanFailure {
  return { ok: false, reason, shortages };
}

function success(groups: CraftGroup[], consumed: Map<string, number>, operations: number, needsTable: boolean): PlanSuccess {
  return { ok: true, groups, consumed, operations, needsTable };
}

/**
 * Automatic dependency expansion is restricted to planks and sticks (built
 * from existing logs). Anything else — ingots, blocks, wool — must already be
 * in the inventory; the planner never auto-smelts or auto-crafts unrelated
 * intermediates just because a recipe exists.
 */
function isAutoDependency(item: string): boolean {
  const bare = stripNamespace(item);
  return bare === 'stick' || bare === 'crafting_table' || bare.endsWith('_planks');
}

function planItem(
  item: string,
  need: number,
  stock: Map<string, number>,
  level: number,
  recipes: RecipeProvider,
): PlanSuccess | PlanFailure {
  if (need <= 0) return success([], new Map(), 0, false);
  const have = stock.get(item) ?? 0;
  // The root request means "produce `need` NEW items" (the executor verifies the
  // inventory delta), so existing stock of the target must not cancel the work.
  // Dependencies may legitimately consume stock.
  const use = level === 0 ? 0 : Math.min(have, need);
  if (use > 0) stock.set(item, have - use);
  const remaining = need - use;
  if (remaining === 0) return success([], new Map(), 0, false);
  if (level > MAX_RECIPE_DEPTH) {
    return failure(`dependency_depth_exceeded:${item}`, new Map([[item, remaining]]));
  }
  if (level > 0 && !isAutoDependency(item)) {
    return failure(`missing_material:${item}`, new Map([[item, remaining]]));
  }
  const variants = recipes(item).slice(0, MAX_RECIPE_VARIANTS);
  if (variants.length === 0) {
    return failure(`missing_material:${item}`, new Map([[item, remaining]]));
  }

  let bestFailure: PlanFailure | null = null;
  for (const variant of variants) {
    const work = cloneStock(stock);
    const groups: CraftGroup[] = [];
    const consumed = new Map<string, number>();
    const operations = Math.ceil(remaining / variant.resultCount);
    if (!Number.isFinite(operations) || operations <= 0) continue;
    let totalOperations = 0;
    let needsTable = false;
    const variantShortages = new Map<string, number>();

    // Evaluate every ingredient even after one is missing so the caller gets a
    // merged shortage list instead of only the first absent material.
    for (const ingredient of variant.ingredients) {
      const child = planItem(ingredient.name, ingredient.count * operations, work, level + 1, recipes);
      if (!child.ok) {
        mergeShortages(variantShortages, child.shortages);
        continue;
      }
      groups.push(...child.groups);
      totalOperations += child.operations;
      needsTable = needsTable || child.needsTable;
      for (const [name, count] of child.consumed) {
        consumed.set(name, (consumed.get(name) ?? 0) + count);
      }
    }

    if (variantShortages.size > 0) {
      bestFailure = pickBetterFailure(bestFailure, {
        ok: false,
        reason: `missing_materials:${item}`,
        shortages: variantShortages,
      });
      continue;
    }

    groups.push({
      item,
      operations,
      resultCount: variant.resultCount,
      requiresTable: variant.requiresTable,
      ingredients: variant.ingredients.map((ingredient) => ({ ...ingredient })),
      recipe: variant.raw,
    });
    totalOperations += operations;
    needsTable = needsTable || variant.requiresTable;
    for (const ingredient of variant.ingredients) {
      consumed.set(ingredient.name, (consumed.get(ingredient.name) ?? 0) + ingredient.count * operations);
    }
    if (totalOperations > MAX_OPERATIONS) {
      bestFailure = failure('too_many_operations');
      continue;
    }
    const leftover = operations * variant.resultCount - remaining;
    if (leftover > 0) work.set(item, (work.get(item) ?? 0) + leftover);

    commitStock(stock, work);
    return success(groups, consumed, totalOperations, needsTable);
  }

  return bestFailure ?? failure(`craft_failed:${item}`, new Map([[item, remaining]]));
}

/**
 * Plans `count` added output of `item` from a virtual stock. When the plan
 * needs a 3x3 table and no table is nearby, the crafting-table cost is planned
 * *first* (and any resulting shortage fails before a table is ever placed).
 */
export function planCrafting(request: PlanRequest): CraftPlanResult {
  const item = stripNamespace(request.item);
  if (!isCraftableItem(item)) {
    return { ok: false, reason: `item_not_in_finite_whitelist:${item}`, shortages: [] };
  }
  if (!Number.isInteger(request.count) || request.count < 1 || request.count > 256) {
    return { ok: false, reason: `count_out_of_range:${request.count}`, shortages: [] };
  }
  if (request.count > maxRequestCount(item)) {
    return { ok: false, reason: `count_exceeds_recipe_limit:${item}:${maxRequestCount(item)}`, shortages: [] };
  }

  const stock = cloneStock(request.stock);
  const provisional = planItem(item, request.count, cloneStock(stock), 0, request.recipes);
  if (!provisional.ok) {
    return { ok: false, reason: provisional.reason, shortages: shortageList(provisional.shortages) };
  }

  let groups: CraftGroup[];
  let tablePlanned = false;
  let needsTable = provisional.needsTable;
  if (needsTable && !request.hasNearbyTable) {
    const tablePlan = planItem('crafting_table', 1, stock, 0, request.recipes);
    if (!tablePlan.ok) {
      return {
        ok: false,
        reason: `missing_materials_for_crafting_table:${tablePlan.reason}`,
        shortages: shortageList(tablePlan.shortages),
      };
    }
    const targetPlan = planItem(item, request.count, stock, 0, request.recipes);
    if (!targetPlan.ok) {
      return { ok: false, reason: targetPlan.reason, shortages: shortageList(targetPlan.shortages) };
    }
    groups = [...tablePlan.groups, ...targetPlan.groups];
    tablePlanned = true;
    needsTable = targetPlan.needsTable;
  } else {
    groups = provisional.groups;
  }

  const totalOperations = groups.reduce((sum, group) => sum + group.operations, 0);
  if (totalOperations > MAX_OPERATIONS) {
    return { ok: false, reason: 'too_many_operations', shortages: [] };
  }
  const consumed = new Map<string, number>();
  let produced = 0;
  for (const group of groups) {
    for (const ingredient of group.ingredients) {
      consumed.set(ingredient.name, (consumed.get(ingredient.name) ?? 0) + ingredient.count * group.operations);
    }
    if (group.item === item) produced += group.operations * group.resultCount;
  }
  const consumedList = [...consumed.entries()]
    .filter(([, count]) => count > 0)
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .map(([name, count]) => ({ name, count }));
  return {
    ok: true,
    target: item,
    requestedCount: request.count,
    groups,
    consumed: consumedList,
    produced,
    needsTable,
    tablePlanned,
    totalOperations,
  };
}

// ---------------------------------------------------------------------------
// 1.21.6 window sync discipline
// ---------------------------------------------------------------------------

export interface CraftingWindowState {
  id: number | null;
  type: string | null;
  /** Cursor (selectedItem) snapshot; null when nothing is carried. */
  cursor: string | null;
  cursorCount: number | null;
}

export function readCraftingWindowState(bot: Bot): CraftingWindowState {
  const window = (bot as unknown as { currentWindow?: any }).currentWindow ?? null;
  if (!window) return { id: null, type: null, cursor: null, cursorCount: null };
  const selected = window.selectedItem ?? null;
  return {
    id: typeof window.id === 'number' ? window.id : null,
    type: typeof window.type === 'string' ? window.type : null,
    cursor: selected && typeof selected.name === 'string' ? stripNamespace(selected.name) : null,
    cursorCount: selected && typeof selected.count === 'number' ? selected.count : null,
  };
}

/** True when the live window is still the one the skill opened. */
export function ownsWindow(bot: Bot, window: unknown): boolean {
  return window != null && (bot as unknown as { currentWindow?: unknown }).currentWindow === window;
}

/**
 * Server-authoritative re-sync of a crafting window (`_syncWindow` on 1.21.6).
 * Returns false when the runtime has no sync primitive (e.g. the fake harness).
 */
export async function syncCraftingWindow(
  ctx: SkillContext,
  bot: Bot,
  window: unknown,
): Promise<boolean> {
  const isPlayerInventory = window != null && window === (bot as unknown as { inventory?: unknown }).inventory;
  if (!isPlayerInventory && !ownsWindow(bot, window)) return false;
  const sync = (bot as unknown as { _syncWindow?: (w: unknown) => Promise<void> })._syncWindow;
  if (typeof sync !== 'function') return false;
  await tracked(ctx, 'syncWindow', Promise.resolve(sync.call(bot, window)));
  return true;
}

/**
 * Closing a 3x3 window without syncing leaves the server's view of the
 * crafting grid ahead of the client. `craft_item` only closes windows it
 * opened, and always re-syncs first.
 */
export async function closeCraftingWindowAfterSync(
  ctx: SkillContext,
  bot: Bot,
  window: unknown,
): Promise<void> {
  if (!ownsWindow(bot, window)) return;
  await syncCraftingWindow(ctx, bot, window);
  const close = (bot as unknown as { closeWindow?: (w: unknown) => Promise<void> | void }).closeWindow;
  if (typeof close !== 'function') return;
  await tracked(ctx, 'closeWindow', Promise.resolve(close.call(bot, window)));
  // Mineflayer copies the window inventory on close; do it explicitly too so
  // the player inventory is authoritative after a 1.21.6 resync.
  copyWindowInventory(window, bot);
}

/**
 * Maps the player-inventory region of a copied crafting window back onto the
 * player inventory. Mineflayer does this internally on close; skills still run
 * it after a manual window sync because 1.21.6 can leave the copied window
 * ahead of `bot.inventory`.
 */
export function copyWindowInventory(window: unknown, bot: Bot): void {
  const win = window as any;
  const inventory = (bot as unknown as { inventory?: any }).inventory;
  if (!win || !inventory || !Array.isArray(win.slots) || !Array.isArray(inventory.slots)) return;
  if (typeof win.inventoryStart !== 'number' || typeof win.inventoryEnd !== 'number') return;
  const offset =
    typeof inventory.inventoryStart === 'number' ? win.inventoryStart - inventory.inventoryStart : 0;
  for (let slot = win.inventoryStart; slot < win.inventoryEnd; slot++) {
    const targetSlot = slot - offset;
    if (targetSlot < 0 || targetSlot >= inventory.slots.length) continue;
    inventory.slots[targetSlot] = win.slots[slot] ?? null;
  }
}
