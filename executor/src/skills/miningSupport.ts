/**
 * Shared body-safety helpers: tool selection (spec 7.7), the surface-mining
 * gates (spec 7.8) and the restricted pathfinder settings used by the movement
 * skills (spec 7.2).
 *
 * Nothing in this module mutates the world. Every check reads the loaded
 * snapshot through `bot.blockAt`; `null` means "no block present in the loaded
 * snapshot at that position". A candidate is only accepted when the target
 * block itself is present, visible and reachable from an exposed face, so an
 * unloaded region can never authorise a dig.
 */
import { createRequire } from 'node:module';
import vec3Module from 'vec3';
import type { Bot } from 'mineflayer';
import type { Block } from 'prismarine-block';
import type { Entity } from 'prismarine-entity';
import type { Item } from 'prismarine-item';
import type { Vec3 } from 'vec3';
import type { Pathfinder } from 'mineflayer-pathfinder';
import type { SkillContext } from '../core/types.js';
import {
  blockHarvestTools,
  canHarvestWith,
  canonicalItemName,
  expectedDrops,
  registry,
  stripNamespace,
} from './params.js';
import { horizontalDistance } from './abortable.js';
import { inventoryStacks } from './inventory.js';

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

const Vec3Ctor: new (x: number, y: number, z: number) => Vec3 = ((vec3Module as unknown as { Vec3?: unknown })
  .Vec3 ?? vec3Module) as new (x: number, y: number, z: number) => Vec3;

function vec(pos: Vec3Like): Vec3 {
  return new Vec3Ctor(pos.x, pos.y, pos.z);
}

// ---------------------------------------------------------------------------
// Pathfinder access (CJS plugin, loaded lazily through createRequire)
// ---------------------------------------------------------------------------

export type PathGoal = NonNullable<Pathfinder['goal']>;
export type MovementSettings = Pathfinder['movements'];

export interface PathfinderGoals {
  GoalNear: new (x: number, y: number, z: number, range: number) => PathGoal;
  GoalFollow: new (entity: Entity, range: number) => PathGoal;
}

interface PathfinderCjs {
  Movements: new (bot: Bot) => MovementSettings;
  goals: PathfinderGoals;
}

const requireCjs = createRequire(import.meta.url);
let pathfinderCache: PathfinderCjs | null | undefined;

function pathfinderRuntime(): PathfinderCjs | null {
  if (pathfinderCache === undefined) {
    try {
      pathfinderCache = requireCjs('mineflayer-pathfinder') as PathfinderCjs;
    } catch {
      pathfinderCache = null;
    }
  }
  return pathfinderCache ?? null;
}

/** Goal constructors, or null when the pathfinder plugin cannot be loaded. */
export function pathfinderGoals(): PathfinderGoals | null {
  return pathfinderRuntime()?.goals ?? null;
}

/**
 * Movements that never dig, never tower up and never place scaffolding. Follow,
 * collect_blocks and every safe-mining path use these (spec 7.2/7.8).
 */
export function createRestrictedMovements(bot: Bot): MovementSettings | null {
  const api = pathfinderRuntime();
  if (!api) return null;
  try {
    const movements = new api.Movements(bot);
    movements.canDig = false;
    movements.allow1by1towers = false;
    movements.scafoldingBlocks = [];
    // Host-facing walks must never dive off dangerous cliffs (>=4 blocks causes
    // fall damage in Minecraft), while still stepping down harmless 1-3 block
    // ledges so the bot never freezes on stepped terrain.
    movements.maxDropDown = 3;
    movements.allowParkour = false;
    return movements;
  } catch {
    return null;
  }
}

/** Applies {@link createRestrictedMovements}; returns the applied settings. */
export function applyRestrictedMovements(bot: Bot): MovementSettings | null {
  const movements = createRestrictedMovements(bot);
  if (!movements) return null;
  const pathfinder = (bot as { pathfinder?: Pathfinder }).pathfinder;
  if (!pathfinder) return null;
  try {
    if (typeof pathfinder.setMovements === 'function') pathfinder.setMovements(movements);
    else (pathfinder as unknown as { movements?: MovementSettings }).movements = movements;
  } catch {
    return null;
  }
  return movements;
}

const SAFE_ESCAPE_SCAFFOLD_NAMES = [
  'dirt',
  'cobblestone',
  'cobbled_deepslate',
  'netherrack',
  'sandstone',
] as const;

export const MINING_SCAFFOLD_MIN_DY = 2;
export const MINING_SCAFFOLD_MAX_DY = 7;

export function scaffoldBlockIdsFor(bot: Bot, excludeNames?: readonly string[]): number[] {
  const excluded = new Set((excludeNames ?? []).map((n) => stripNamespace(n)));
  const blocksByName = (bot as unknown as { registry?: { blocksByName?: Record<string, { id?: number }> } })
    .registry?.blocksByName;
  const scaffoldIds: number[] = [];
  if (blocksByName) {
    for (const name of SAFE_ESCAPE_SCAFFOLD_NAMES) {
      if (excluded.has(name)) continue;
      const id = blocksByName[name]?.id;
      if (typeof id === 'number') scaffoldIds.push(id);
    }
  }
  return scaffoldIds;
}

/**
 * True when a mining target sits 2..7 blocks above the bot's current feet so
 * placing 1..3 cheap scaffold blocks lets the bot reach cave-wall ores/logs
 * safely without ever building tall fall-hazard towers (`maxDropDown = 3`).
 */
export function shouldAllowMiningScaffold(bot: Bot, targetPos: Vec3Like): boolean {
  const feetY = bot.entity?.position?.y;
  if (typeof feetY !== 'number' || !Number.isFinite(feetY)) return false;
  const dy = Math.floor(targetPos.y) - Math.floor(feetY);
  return dy >= MINING_SCAFFOLD_MIN_DY && dy <= MINING_SCAFFOLD_MAX_DY;
}

export interface CollectBlockMovementsOptions {
  allowScaffold?: boolean;
  excludeScaffoldNames?: readonly string[];
}

/**
 * Configures `mineflayer-collectblock`'s internal Movements. By default, 1x1
 * towering and scaffolding stay disabled; when `allowScaffold` is true for an
 * elevated target (`dy` in 2..7), cheap natural scaffold blocks are enabled
 * with high `placeCost` and `maxDropDown = 3` so natural slopes are still
 * preferred and stepping back down takes zero fall damage.
 */
export function applyCollectBlockMovements(
  bot: Bot,
  opts?: CollectBlockMovementsOptions,
): MovementSettings | null {
  const api = pathfinderRuntime();
  if (!api) return null;
  const collectBlock = (bot as unknown as { collectBlock?: { movements?: MovementSettings } }).collectBlock;
  if (!collectBlock) return null;
  try {
    const movements = new api.Movements(bot);
    movements.canDig = true;
    (movements as unknown as { digCost?: number }).digCost = 30;
    const allowScaffold = opts?.allowScaffold === true;
    movements.allow1by1towers = allowScaffold;
    movements.scafoldingBlocks = allowScaffold ? scaffoldBlockIdsFor(bot, opts?.excludeScaffoldNames) : [];
    if (allowScaffold) {
      (movements as unknown as { placeCost?: number }).placeCost = 10;
    }
    movements.maxDropDown = 3;
    movements.allowParkour = false;
    collectBlock.movements = movements;
    return movements;
  } catch {
    return null;
  }
}

/**
 * Safe bounded scaffolding movements for elevated `mine_blocks` targets: never
 * digs through terrain (`canDig = false`) and caps drop height at `3` blocks,
 * while allowing 1..3 cheap natural blocks to step up to cave-wall blocks.
 */
export function createMiningScaffoldMovements(
  bot: Bot,
  excludeScaffoldNames?: readonly string[],
): MovementSettings | null {
  const api = pathfinderRuntime();
  if (!api) return null;
  try {
    const movements = new api.Movements(bot);
    movements.canDig = false;
    movements.maxDropDown = 3;
    movements.allowParkour = false;
    movements.allow1by1towers = true;
    (movements as unknown as { placeCost?: number }).placeCost = 10;
    movements.scafoldingBlocks = scaffoldBlockIdsFor(bot, excludeScaffoldNames);
    return movements;
  } catch {
    return null;
  }
}

export function applyMiningScaffoldMovements(
  bot: Bot,
  excludeScaffoldNames?: readonly string[],
): MovementSettings | null {
  const movements = createMiningScaffoldMovements(bot, excludeScaffoldNames);
  if (!movements) return null;
  const pathfinder = (bot as { pathfinder?: Pathfinder }).pathfinder;
  if (!pathfinder) return null;
  try {
    if (typeof pathfinder.setMovements === 'function') pathfinder.setMovements(movements);
    else (pathfinder as unknown as { movements?: MovementSettings }).movements = movements;
  } catch {
    return null;
  }
  return movements;
}

/**
 * Safe stuck-recovery movements: never digs through structures (`canDig=false`)
 * and never jumps off damaging cliffs (`maxDropDown=3`), while allowing 1-block
 * parkour and cheap natural scaffolding blocks (`placeCost=8`) to bridge to a
 * safe descent slope or climb out of pits when normal walking has no path.
 */
export function createTerrainEscapeMovements(bot: Bot): MovementSettings | null {
  const api = pathfinderRuntime();
  if (!api) return null;
  try {
    const movements = new api.Movements(bot);
    movements.canDig = false;
    movements.maxDropDown = 3;
    movements.allowParkour = true;
    movements.allow1by1towers = true;
    (movements as unknown as { placeCost?: number }).placeCost = 8;
    movements.scafoldingBlocks = scaffoldBlockIdsFor(bot);
    return movements;
  } catch {
    return null;
  }
}

/** Applies {@link createTerrainEscapeMovements}; returns the applied settings. */
export function applyTerrainEscapeMovements(bot: Bot): MovementSettings | null {
  const movements = createTerrainEscapeMovements(bot);
  if (!movements) return null;
  const pathfinder = (bot as { pathfinder?: Pathfinder }).pathfinder;
  if (!pathfinder) return null;
  try {
    if (typeof pathfinder.setMovements === 'function') pathfinder.setMovements(movements);
    else (pathfinder as unknown as { movements?: MovementSettings }).movements = movements;
  } catch {
    return null;
  }
  return movements;
}

const AIR_LIKE_NAMES = new Set(['air', 'cave_air', 'void_air', 'short_grass', 'tall_grass', 'snow']);

/**
 * When the bot is stranded >=4 blocks above `targetPos` (jumping down would
 * cause fall damage), places one cheap scaffolding block onto the cliff wall
 * below its feet `(ox, oy - 2, oz)` to create a safe 1-2 block step down.
 */
export async function tryPlaceStepDownBlock(
  ctx: SkillContext,
  bot: Bot,
  targetPos: Vec3Like,
): Promise<boolean> {
  const self = bot.entity?.position;
  const anyBot = bot as unknown as {
    blockAt?: (pos: Vec3) => Block | null;
    equip?: (item: Item, dest: string) => Promise<void>;
    placeBlock?: (ref: Block, face: Vec3) => Promise<void>;
  };
  if (!self || typeof anyBot.blockAt !== 'function' || typeof anyBot.placeBlock !== 'function') {
    return false;
  }
  if (self.y - targetPos.y < 4) return false;
  const filler = inventoryItems(bot).find((item) =>
    (SAFE_ESCAPE_SCAFFOLD_NAMES as readonly string[]).includes(stripNamespace(item.name)),
  );
  if (!filler) return false;

  const ox = Math.floor(self.x);
  const oy = Math.floor(self.y);
  const oz = Math.floor(self.z);
  const dirs: Array<[number, number]> = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ];
  dirs.sort((a, b) => {
    const da = Math.hypot(ox + a[0] + 0.5 - targetPos.x, oz + a[1] + 0.5 - targetPos.z);
    const db = Math.hypot(ox + b[0] + 0.5 - targetPos.x, oz + b[1] + 0.5 - targetPos.z);
    return da - db;
  });

  // Try placing a step 2 blocks below feet (against wall at oy-2), or 1 block below (against oy-1)
  for (const wallDy of [-2, -1]) {
    const wallPos = vec({ x: ox, y: oy + wallDy, z: oz });
    let wallBlk: Block | null = null;
    try {
      wallBlk = anyBot.blockAt(wallPos);
    } catch {
      continue;
    }
    const wallName = wallBlk ? stripNamespace(wallBlk.name) : '';
    if (!wallBlk || !wallName || AIR_LIKE_NAMES.has(wallName) || wallName === 'water' || wallName === 'lava') {
      continue;
    }
    for (const [dx, dz] of dirs) {
      try {
        const destBlk = anyBot.blockAt(vec({ x: ox + dx, y: oy + wallDy, z: oz + dz }));
        const stand1 = anyBot.blockAt(vec({ x: ox + dx, y: oy + wallDy + 1, z: oz + dz }));
        const stand2 = anyBot.blockAt(vec({ x: ox + dx, y: oy + wallDy + 2, z: oz + dz }));
        const isAir = (b: Block | null) => !b || AIR_LIKE_NAMES.has(stripNamespace(b.name));
        if (!isAir(destBlk) || !isAir(stand1) || !isAir(stand2)) continue;
        if (typeof anyBot.equip === 'function') {
          const equipOp = Promise.resolve(anyBot.equip(filler, 'hand'));
          await (ctx.track ? ctx.track(equipOp, 'escape-equip') : equipOp);
        }
        const placeOp = Promise.resolve(anyBot.placeBlock(wallBlk, vec({ x: dx, y: 0, z: dz })));
        await (ctx.track ? ctx.track(placeOp, 'escape-step-down') : placeOp);
        return true;
      } catch {
        // Try next direction
      }
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Ownership-aware navigation / collect cleanup
// ---------------------------------------------------------------------------

const OWNER_KEY_PREFIX = 'skills.body.ownerToken:';

function ownerKey(skillId: string): string {
  return `${OWNER_KEY_PREFIX}${skillId}`;
}

/**
 * Records the current ownership token under the skill's own key so late
 * cleanup can be guarded (spec 5.1). Keys are per skill: one skill's late
 * cancel can never clear a successor skill's goal.
 */
export function rememberOwnerToken(ctx: SkillContext, skillId: string): number | null {
  const token = ctx.ownership?.current() ?? null;
  if (token != null) ctx.shared.set(ownerKey(skillId), token);
  return token;
}

/** False when a successor already took the body; cleanup must then be skipped. */
export function stillOwnsBody(ctx: SkillContext, skillId: string): boolean {
  const token = ctx.shared.get(ownerKey(skillId));
  if (typeof token !== 'number') return true;
  if (!ctx.ownership) return true;
  return ctx.ownership.holds(token);
}

/**
 * Stops navigation without pretending a native action finished. Late callers
 * that lost ownership never clear the successor's goal (spec 5.1).
 */
export function releaseNavigation(ctx: SkillContext, skillId: string): void {
  if (!stillOwnsBody(ctx, skillId)) return;
  const pathfinder = (ctx.bot as { pathfinder?: Pathfinder }).pathfinder;
  if (!pathfinder) return;
  try {
    pathfinder.setGoal(null);
  } catch {
    // Older plugins may not accept a null goal; stop() below still applies.
  }
  try {
    if (typeof pathfinder.stop === 'function') pathfinder.stop();
  } catch {
    // A stop failure surfaces through the scheduler's raw-operation tracking.
  }
}

/** Cancels mineflayer-collectblock targets and active digging; never reports completion by itself. */
export function cancelCollectBlock(ctx: SkillContext, skillId: string): void {
  if (!stillOwnsBody(ctx, skillId)) return;
  const bot = ctx.bot as unknown as {
    collectBlock?: { cancelTask?: () => void };
    stopDigging?: () => void;
  };
  try {
    bot.collectBlock?.cancelTask?.();
  } catch {
    // The scheduler verifies the body settled; a throw here would mask that.
  }
  try {
    bot.stopDigging?.();
  } catch {
    // Same as above: best-effort immediate stop of any in-flight dig packet.
  }
}

// ---------------------------------------------------------------------------
// Loaded-snapshot reads
// ---------------------------------------------------------------------------

const AIR_LIKE = new Set(['air', 'cave_air', 'void_air']);

export function blockAtPosition(bot: Bot, pos: Vec3Like): Block | null {
  try {
    return bot.blockAt(vec(pos)) ?? null;
  } catch {
    return null;
  }
}

export function blockNameAt(bot: Bot, pos: Vec3Like): string | null {
  const block = blockAtPosition(bot, pos);
  return block ? stripNamespace(block.name) : null;
}

function isAirLike(block: Block | null): boolean {
  return block == null || AIR_LIKE.has(stripNamespace(block.name));
}

// ---------------------------------------------------------------------------
// Gravity danger (spec 7.8: gravel / anvil / dripstone / concrete powder ...)
// ---------------------------------------------------------------------------

const GRAVITY_DANGER = new Set([
  'sand',
  'red_sand',
  'suspicious_sand',
  'gravel',
  'suspicious_gravel',
  'pointed_dripstone',
]);

/**
 * True when a block is subject to gravity (or is an anvil/dripstone hazard)
 * and must never be allowed to fall into the block being mined.
 */
export function isGravityDanger(blockName: string): boolean {
  const name = stripNamespace(blockName.trim());
  if (name.length === 0) return false;
  if (GRAVITY_DANGER.has(name)) return true;
  if (name.endsWith('_concrete_powder')) return true;
  if (name === 'anvil' || name.endsWith('_anvil')) return true;
  return false;
}

// ---------------------------------------------------------------------------
// Tool selection (spec 7.7)
// ---------------------------------------------------------------------------

function remainingDurability(item: Item): number {
  const max = typeof item.maxDurability === 'number' ? item.maxDurability : 0;
  if (max <= 0) return Number.POSITIVE_INFINITY;
  const used = typeof item.durabilityUsed === 'number' ? item.durabilityUsed : 0;
  return max - used;
}

function inventoryItems(bot: Bot): Item[] {
  let items: Item[] = [];
  try {
    const read = bot.inventory.items();
    if (Array.isArray(read)) items = read;
  } catch {
    items = [];
  }
  const held = bot.heldItem;
  if (held && !items.includes(held)) items = [...items, held];
  return items;
}

function itemAtSlot(bot: Bot, slot: number): Item | null {
  const slots = (bot.inventory as unknown as { slots?: Array<Item | null> }).slots;
  if (!Array.isArray(slots)) return null;
  if (slot < 0 || slot >= slots.length) return null;
  return slots[slot] ?? null;
}

/** True when the block requires a tool to yield a drop in the first place. */
export function requiresTool(blockName: string): boolean {
  return blockHarvestTools(blockName).length > 0;
}

const TOOL_MATERIAL_RANK: Record<string, number> = {
  wooden: 1,
  golden: 1,
  stone: 2,
  copper: 2.5,
  iron: 3,
  diamond: 4,
  netherite: 5,
};

function toolRank(itemName: string): number {
  const prefix = itemName.split('_', 1)[0] ?? '';
  return TOOL_MATERIAL_RANK[prefix] ?? 0;
}

/**
 * True when the bot owns a usable (durability > 0) copy of `itemName` and that
 * item is a legal harvest tool for the block according to the 1.21.6 registry.
 */
export function harvestableWith(bot: Bot, blockName: string, itemName: string): boolean {
  const name = stripNamespace(itemName);
  if (!canHarvestWith(blockName, name)) return false;
  return inventoryItems(bot).some((item) => stripNamespace(item.name) === name && remainingDurability(item) > 0);
}

/**
 * Best legal tool the bot already owns for the block. Returns null when hand
 * mining is legal (never swap in a slower tool) or when no usable tool exists.
 */
export function pickToolFor(bot: Bot, blockName: string): { name: string; slot: number } | null {
  if (!requiresTool(blockName)) return null;
  const stacks = inventoryStacks(bot);
  let best: { name: string; slot: number; rank: number; durability: number } | null = null;
  for (const stack of stacks) {
    if (!canHarvestWith(blockName, stack.name)) continue;
    const item = itemAtSlot(bot, stack.slot) ?? inventoryItems(bot).find((candidate) => candidate.name === stack.name);
    if (!item) continue;
    const durability = remainingDurability(item);
    if (durability <= 0) continue;
    const rank = toolRank(stack.name);
    if (!best || rank > best.rank || (rank === best.rank && durability > best.durability)) {
      best = { name: stack.name, slot: stack.slot, rank, durability };
    }
  }
  return best ? { name: best.name, slot: best.slot } : null;
}

const TOOL_OR_WEAPON_SUFFIXES = ['_sword', '_pickaxe', '_axe', '_shovel', '_hoe'] as const;

export function isToolOrWeaponName(itemName: string): boolean {
  const bare = stripNamespace(itemName);
  if (bare === 'shears') return true;
  return TOOL_OR_WEAPON_SUFFIXES.some((suffix) => bare.endsWith(suffix));
}

/** Preferred tool kind from the 1.21.6 block registry (`axe`, `pickaxe`, `shovel`, `hoe`, `shears`). */
export function preferredToolKindFor(blockName: string): string | null {
  const bare = stripNamespace(blockName);
  const def = (registry.blocksByName as Record<string, { material?: string } | undefined>)[bare];
  const material = typeof def?.material === 'string' ? def.material : '';
  const match = /^mineable\/([a-z_]+)$/.exec(material);
  if (match && match[1]) return match[1];
  if (bare.endsWith('_leaves') || bare.endsWith('_wool') || bare === 'cobweb') return 'shears';
  return null;
}

/**
 * Best speed-matching tool in inventory for any block — including hand-mineable
 * blocks like logs (prefers `*_axe`) and dirt/sand/gravel (prefers `*_shovel`).
 * Returns null if the bot owns no matching tool (caller should use bare hand).
 */
export function pickPreferredToolFor(bot: Bot, blockName: string): { name: string; slot: number } | null {
  if (requiresTool(blockName)) return pickToolFor(bot, blockName);
  const kind = preferredToolKindFor(blockName);
  if (!kind) return null;
  const stacks = inventoryStacks(bot);
  let best: { name: string; slot: number; rank: number; durability: number } | null = null;
  for (const stack of stacks) {
    const matches = kind === 'shears' ? stack.name === 'shears' : stack.name.endsWith(`_${kind}`);
    if (!matches) continue;
    const item = itemAtSlot(bot, stack.slot) ?? inventoryItems(bot).find((candidate) => candidate.name === stack.name);
    if (!item) continue;
    const durability = remainingDurability(item);
    if (durability <= 0) continue;
    const rank = kind === 'shears' ? 1 : toolRank(stack.name);
    if (!best || rank > best.rank || (rank === best.rank && durability > best.durability)) {
      best = { name: stack.name, slot: stack.slot, rank, durability };
    }
  }
  return best ? { name: best.name, slot: best.slot } : null;
}

/**
 * Switches to an empty hand when no matching tool/weapon is available
 * (e.g. holding a torch, block, pickaxe, or sword while chopping wood without
 * an axe, or punching bare-handed).
 */
export async function unequipMismatchedHand(ctx: SkillContext, bot: Bot): Promise<void> {
  const held = bot.heldItem;
  if (!held || typeof held.name !== 'string' || held.name.length === 0) return;
  const rawBot = bot as unknown as {
    heldItem?: unknown | null;
    unequip?: (dest: string) => Promise<void>;
    setQuickBarSlot?: (slot: number) => void;
    inventory?: { slots?: Array<unknown | null> };
  };
  try {
    const slots = rawBot.inventory?.slots;
    if (Array.isArray(slots) && slots.length >= 45 && typeof rawBot.setQuickBarSlot === 'function') {
      for (let i = 0; i < 9; i++) {
        if (slots[36 + i] == null) {
          rawBot.setQuickBarSlot(i);
          if (!rawBot.heldItem) return;
          break;
        }
      }
    }
  } catch {
    // Fall through to unequip('hand').
  }
  try {
    if (typeof rawBot.unequip === 'function') {
      const op = Promise.resolve(rawBot.unequip('hand'));
      await (ctx.track ? ctx.track(op, 'unequip') : op);
      return;
    }
  } catch {
    // Best-effort only.
  }
}

// ---------------------------------------------------------------------------
// Expected drops (re-uses expectedDrops() from ./params.ts)
// ---------------------------------------------------------------------------

/**
 * Item names a block is expected to yield without Silk Touch. Falls back to the
 * block's own item form (logs, dirt, ...) when the registry has no drop row.
 * Fortune bonuses only add items; block counts are never multiplied here.
 */
export function expectedDropNames(blockName: string): string[] {
  const drops = expectedDrops(stripNamespace(blockName))
    .map((drop) => stripNamespace(drop.name))
    .filter((name) => name.length > 0);
  if (drops.length > 0) return [...new Set(drops)];
  const self = canonicalItemName(blockName);
  return self ? [self] : [];
}

/** True when `itemName` is one of the expected drops of `blockName`. */
export function expectsDrop(blockName: string, itemName: string): boolean {
  return expectedDropNames(blockName).includes(stripNamespace(itemName));
}

// ---------------------------------------------------------------------------
// Surface-mining gates (spec 7.8)
// ---------------------------------------------------------------------------

const STONE_LIKE = new Set([
  'stone',
  'deepslate',
  'granite',
  'diorite',
  'andesite',
  'tuff',
  'calcite',
  'basalt',
  'blackstone',
  'netherrack',
  'end_stone',
  'obsidian',
  'dripstone_block',
  'magma_block',
  'ancient_debris',
]);

/**
 * Blocks that get the full 7.8 surface-mining gates before a dig: the stone /
 * deepslate / ore / ancient_debris family mandated for collect, plus the log
 * family that 7.8 also treats as natural surface blocks.
 */
export function requiresSurfaceSafety(blockName: string): boolean {
  const name = stripNamespace(blockName);
  if (name.length === 0) return false;
  if (STONE_LIKE.has(name)) return true;
  if (name.endsWith('_ore')) return true;
  if (name.endsWith('stone')) return true;
  if (name.endsWith('_log') || name.endsWith('_wood') || name.endsWith('_stem') || name.endsWith('_hyphae')) {
    return true;
  }
  return false;
}

/** True when the candidate is the block the bot is currently standing on. */
export function isUnderOwnFeet(bot: Bot, pos: Vec3Like): boolean {
  const feet = bot.entity.position;
  return (
    Math.floor(feet.x) === Math.floor(pos.x) &&
    Math.floor(feet.z) === Math.floor(pos.z) &&
    Math.floor(pos.y) === Math.floor(feet.y) - 1
  );
}

/** True when the candidate occupies the bot's own body column. */
export function isDirectlyOverhead(bot: Bot, pos: Vec3Like): boolean {
  const feet = bot.entity.position;
  if (Math.floor(feet.x) !== Math.floor(pos.x)) return false;
  if (Math.floor(feet.z) !== Math.floor(pos.z)) return false;
  const height = typeof bot.entity.height === 'number' ? bot.entity.height : 1.8;
  const low = Math.floor(feet.y);
  const high = Math.floor(feet.y + height);
  return Math.floor(pos.y) >= low && Math.floor(pos.y) <= high;
}

/** Any loaded gravity-danger block within a short column above the candidate. */
export function hasGravityDangerAbove(bot: Bot, pos: Vec3Like): boolean {
  for (let dy = 1; dy <= 4; dy++) {
    const name = blockNameAt(bot, { x: pos.x, y: pos.y + dy, z: pos.z });
    if (name == null) continue;
    if (isGravityDanger(name)) return true;
  }
  return false;
}

/** At least one of the six neighbours is loaded and empty (an approach face). */
export function hasExposedFace(bot: Bot, pos: Vec3Like): boolean {
  const offsets: Array<[number, number, number]> = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
  ];
  for (const [dx, dy, dz] of offsets) {
    if (isAirLike(blockAtPosition(bot, { x: pos.x + dx, y: pos.y + dy, z: pos.z + dz }))) return true;
  }
  return false;
}

export type SurfaceGate =
  | 'ok'
  | 'out_of_radius'
  | 'block_missing'
  | 'block_mismatch'
  | 'not_diggable'
  | 'under_own_feet'
  | 'vertical_downward'
  | 'directly_overhead'
  | 'gravity_above'
  | 'not_visible'
  | 'no_exposed_face';

export interface SurfaceCandidateInput {
  position: Vec3Like;
  blockName: string;
  origin: Vec3Like;
  radius: number;
}

export interface SurfaceCheck {
  ok: boolean;
  gate: SurfaceGate;
  reason: string;
}

const PASS: SurfaceCheck = { ok: true, gate: 'ok', reason: '' };

function reject(gate: SurfaceGate, pos: Vec3Like, detail?: string): SurfaceCheck {
  const at = `${Math.floor(pos.x)},${Math.floor(pos.y)},${Math.floor(pos.z)}`;
  return { ok: false, gate, reason: detail ?? `${gate} at ${at}` };
}

/**
 * Full per-block re-check required before digging a natural surface block:
 * inside the radius, still the expected block, not the support under our feet,
 * not directly overhead, no loaded gravity danger above, visible, diggable and
 * reachable from an exposed face.
 */
export function checkSurfaceCandidate(bot: Bot, input: SurfaceCandidateInput): SurfaceCheck {
  const pos = { x: Math.floor(input.position.x), y: Math.floor(input.position.y), z: Math.floor(input.position.z) };
  const wanted = stripNamespace(input.blockName);
  if (horizontalDistance(input.origin, pos) > input.radius) {
    return reject('out_of_radius', pos, `outside radius ${input.radius}`);
  }
  const block = blockAtPosition(bot, pos);
  if (!block) return reject('block_missing', pos);
  if (stripNamespace(block.name) !== wanted) {
    return reject('block_mismatch', pos, `expected ${wanted} but found ${stripNamespace(block.name)}`);
  }
  if (isUnderOwnFeet(bot, pos)) return reject('under_own_feet', pos, 'block supports the bot');
  // Never dig vertical shafts straight down below the starting/standing elevation
  // when mining terrain/stone blocks. Exposed ores (`*_ore` / `ancient_debris`)
  // on cave slopes/floors are exempt (isUnderOwnFeet + hasExposedFace still guard them).
  const feetY = Math.floor(bot.entity?.position?.y ?? input.origin.y);
  const originY = Math.floor(input.origin.y);
  const isOre = wanted.endsWith('_ore') || wanted === 'ancient_debris';
  if (!isOre && requiresSurfaceSafety(wanted) && (pos.y < feetY - 1 || pos.y < originY - 2)) {
    return reject('vertical_downward', pos, 'block is below safe floor level (no vertical shaft digging)');
  }
  if (isDirectlyOverhead(bot, pos)) return reject('directly_overhead', pos, 'block is in the bot body column');
  if (hasGravityDangerAbove(bot, pos)) return reject('gravity_above', pos, 'gravity danger above the block');
  // mineflayer's bot.canDigBlock() is a REACH check (block centre within 5.1
  // blocks of the eye), not a diggability check. Using it at scan time would
  // reject every surface candidate that still needs pathfinding. Reach is
  // enforced at execution time (spec 7.8 "触及4格"); this gate only asks
  // whether the block itself may be broken at all.
  if (block.diggable === false) return reject('not_diggable', pos, 'block is not diggable');
  const hardness = typeof block.hardness === 'number' ? block.hardness : 0;
  if (hardness < 0) return reject('not_diggable', pos, 'block has negative hardness');
  if ((block as { blockEntity?: unknown }).blockEntity) {
    return reject('not_diggable', pos, 'block carries a block entity');
  }
  if (!hasExposedFace(bot, pos)) return reject('no_exposed_face', pos, 'block has no loaded empty neighbour');
  // Like bot.canDigBlock(), bot.canSeeBlock() raycasts from the bot's CURRENT
  // eye position. Calling it on distant (6..32 block) surface candidates falsely
  // rejects trees/surface blocks occluded by leaves or terrain hills before the
  // bot has walked over; hasExposedFace() above already enforces surface exposure.
  const center = { x: pos.x + 0.5, y: pos.y + 0.5, z: pos.z + 0.5 };
  const feet = bot.entity?.position;
  const dist = feet ? Math.hypot(center.x - feet.x, center.y - feet.y, center.z - feet.z) : 0;
  if (dist <= 5.0 && typeof bot.canSeeBlock === 'function' && !bot.canSeeBlock(block)) {
    return reject('not_visible', pos, 'block is not visible to the bot');
  }
  return PASS;
}

// ---------------------------------------------------------------------------
// Candidate scan over the loaded world snapshot (max 256, spec 7.8)
// ---------------------------------------------------------------------------

export const MAX_SURFACE_CANDIDATES = 256;

export interface SurfaceScanOptions {
  blockName: string;
  radius: number;
  maxCandidates?: number;
  origin?: Vec3Like;
}

/**
 * Snapshot of up to {@link MAX_SURFACE_CANDIDATES} loaded blocks of one name
 * within the horizontal radius, nearest first. This is a one-shot scan: newly
 * exposed blocks are never re-scanned automatically.
 */
export function scanSurfaceCandidates(bot: Bot, options: SurfaceScanOptions): Vec3Like[] {
  const name = stripNamespace(options.blockName);
  const def = (registry.blocksByName as Record<string, { id: number } | undefined>)[name];
  if (!def) return [];
  const radius = Math.max(1, Math.floor(options.radius));
  const cap = Math.min(
    Math.max(1, Math.floor(options.maxCandidates ?? MAX_SURFACE_CANDIDATES)),
    MAX_SURFACE_CANDIDATES,
  );
  const origin = options.origin ?? bot.entity.position;
  // For surface-safety blocks (stone/ore/logs), filter by exposed face during
  // the chunk scan so buried underground stone cannot fill all 256 slots and
  // hide exposed hillside stone further out. Fall back to numeric id matching
  // if a mock/plugin only accepts numeric ids.
  const surfaceOnly = requiresSurfaceSafety(name);
  let found: Vec3Like[] = [];
  try {
    if (surfaceOnly) {
      found = bot.findBlocks({
        matching: (b: Block | null) => Boolean(b && b.type === def.id && b.position && hasExposedFace(bot, b.position)),
        maxDistance: radius,
        count: MAX_SURFACE_CANDIDATES,
      });
    }
    if (found.length === 0) {
      found = bot.findBlocks({ matching: def.id, maxDistance: radius, count: MAX_SURFACE_CANDIDATES });
    }
  } catch {
    return [];
  }
  const seen = new Set<string>();
  const out: Vec3Like[] = [];
  for (const raw of found) {
    const pos = { x: Math.floor(raw.x), y: Math.floor(raw.y), z: Math.floor(raw.z) };
    const key = `${pos.x},${pos.y},${pos.z}`;
    if (seen.has(key)) continue;
    if (horizontalDistance(origin, pos) > radius) continue;
    seen.add(key);
    out.push(pos);
  }
  const originY = Math.floor(origin.y);
  out.sort((a, b) => {
    // Strongly prefer same-level / wall blocks (y >= feetY) over digging into the floor below feet.
    const belowA = a.y < originY ? 1 : 0;
    const belowB = b.y < originY ? 1 : 0;
    if (belowA !== belowB) return belowA - belowB;
    const da = horizontalDistance(origin, a);
    const db = horizontalDistance(origin, b);
    const dya = Math.abs(a.y - originY);
    const dyb = Math.abs(b.y - originY);
    const scoreA = Math.hypot(da, dya * 2.5) + (dya > 3 ? 6 : 0);
    const scoreB = Math.hypot(db, dyb * 2.5) + (dyb > 3 ? 6 : 0);
    if (Math.abs(scoreA - scoreB) > 1e-6) return scoreA - scoreB;
    if (da !== db) return da - db;
    if (a.y !== b.y) return b.y - a.y;
    if (a.x !== b.x) return a.x - b.x;
    return a.z - b.z;
  });
  return out.slice(0, cap);
}
