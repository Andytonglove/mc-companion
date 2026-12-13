/**
 * `mine_blocks` — visible-surface mining only (spec 7.8).
 *
 * The 7.8 safety gates (support/overhead, gravity danger, visibility, exposed
 * face, per-block re-check) and the restricted pathfinder live in
 * `miningSupport.ts` (single source of truth). This module keeps the
 * mining-specific parts: natural-block whitelist, one-shot surface snapshot,
 * per-block budgets, real tool levels, world+drop verification and the
 * `kind:'mined'` result shape.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import { Vec3 } from 'vec3';
import {
  blockHardness,
  canonicalBlockName,
  compileParams,
  integerSchema,
  paramsSchema,
  registry,
  stripNamespace,
} from './params.js';
import { AbortError, ensureNotAborted, sleepAbortable, tracked } from './abortable.js';
import {
  MAX_SURFACE_CANDIDATES,
  applyMiningScaffoldMovements,
  applyRestrictedMovements,
  checkSurfaceCandidate,
  expectedDropNames,
  harvestableWith,
  pathfinderGoals,
  pickPreferredToolFor,
  pickToolFor,
  requiresTool,
  scanSurfaceCandidates,
  shouldAllowMiningScaffold,
  unequipMismatchedHand,
  type Vec3Like,
} from './miningSupport.js';

export interface MineBlocksParams {
  block: string;
  count: number;
  radius: number;
  tool?: string;
}

const DIG_TIMEOUT_MS = 20000;
const PATH_TIMEOUT_MS = 6000;
const DROP_WAIT_MS = 2000;
const TOUCH_DISTANCE = 4.5;

const NATURAL_BLOCKS = new Set<string>([
  'stone',
  'deepslate',
  'granite',
  'diorite',
  'andesite',
  'tuff',
  'calcite',
  'dripstone_block',
  'basalt',
  'smooth_basalt',
  'blackstone',
  'netherrack',
  'soul_sand',
  'soul_soil',
  'end_stone',
  'obsidian',
  'ancient_debris',
  'dirt',
  'coarse_dirt',
  'rooted_dirt',
  'grass_block',
  'podzol',
  'mycelium',
  'mud',
  'clay',
  'sand',
  'red_sand',
  'sandstone',
  'red_sandstone',
  'gravel',
  'terracotta',
  'bamboo_block',
  'nether_quartz_ore',
  'nether_gold_ore',
]);

const FORBIDDEN_BLOCKS = new Set<string>([
  'chest',
  'trapped_chest',
  'barrel',
  'furnace',
  'blast_furnace',
  'smoker',
  'hopper',
  'dispenser',
  'dropper',
  'ender_chest',
  'crafting_table',
  'anvil',
  'chipped_anvil',
  'damaged_anvil',
  'enchanting_table',
  'spawner',
  'trial_spawner',
  'vault',
  'structure_block',
  'jigsaw',
  'command_block',
  'chain_command_block',
  'repeating_command_block',
  'barrier',
  'light',
  'end_portal_frame',
  'beacon',
  'conduit',
  'respawn_anchor',
  'bedrock',
]);

const TOOL_KINDS = ['pickaxe', 'axe', 'shovel', 'hoe'] as const;

const MINE_SCHEMA = paramsSchema(
  {
    block: { type: 'string', pattern: '^[a-z0-9_]{1,128}$' },
    count: integerSchema(1, 64, 1),
    radius: integerSchema(4, 32, 16),
    tool: { type: 'string', pattern: '^[a-z0-9_]{1,128}$' },
  },
  ['block'],
);

const bindMineParams = compileParams(MINE_SCHEMA);

interface BoundMine {
  block: string;
  count: number;
  radius: number;
  tool: string | null;
}

function blockAt(bot: Bot, position: Vec3Like): any {
  try {
    // mineflayer requires a Vec3 (it calls pos.floored()); a plain object must
    // never be passed or the lookup silently degrades to "no block".
    return (bot as any).blockAt(new Vec3(position.x, position.y, position.z)) ?? null;
  } catch {
    return null;
  }
}

function blockName(block: any): string | null {
  if (!block || typeof block.name !== 'string') return null;
  return stripNamespace(block.name);
}

function expectedToolKind(blockNameValue: string): string | null {
  const def = registry.blocksByName[stripNamespace(blockNameValue)];
  const material = typeof def?.material === 'string' ? def.material : '';
  const match = /^mineable\/([a-z_]+)$/.exec(material);
  if (!match) return null;
  const kind = match[1];
  return typeof kind === 'string' && (TOOL_KINDS as readonly string[]).includes(kind) ? kind : null;
}

function isToolName(name: string): boolean {
  return TOOL_KINDS.some((kind) => stripNamespace(name).endsWith(`_${kind}`));
}

/**
 * Expected drop names for the world+inventory proof. `expectedDropNames`
 * handles stone/deepslate/ore/log mapping; Silk Touch returning the block
 * itself is added here because it is a mining-result concern, not a gate.
 */
function possibleDropNames(blockNameValue: string): string[] {
  const names = new Set<string>(expectedDropNames(blockNameValue));
  const bare = stripNamespace(blockNameValue);
  if (registry.itemsByName[bare]) names.add(bare);
  return [...names].filter((name) => registry.itemsByName[name] != null);
}

function countMap(bot: Bot): Map<string, number> {
  const map = new Map<string, number>();
  const inventory = (bot as any).inventory;
  if (!inventory || typeof inventory.items !== 'function') return map;
  try {
    for (const item of inventory.items() ?? []) {
      if (!item || typeof item.name !== 'string') continue;
      const name = stripNamespace(item.name);
      const count = typeof item.count === 'number' ? item.count : 0;
      map.set(name, (map.get(name) ?? 0) + count);
    }
  } catch {
    return map;
  }
  return map;
}

function inventoryItemByName(bot: Bot, name: string): any | null {
  const bare = stripNamespace(name);
  const inventory = (bot as any).inventory;
  if (!inventory || typeof inventory.items !== 'function') return null;
  try {
    for (const item of inventory.items() ?? []) {
      if (item && typeof item.name === 'string' && stripNamespace(item.name) === bare) return item;
    }
  } catch {
    return null;
  }
  return null;
}

function itemAtSlot(bot: Bot, slot: number): any | null {
  const slots = (bot as any).inventory?.slots;
  if (!Array.isArray(slots)) return null;
  return slots[slot] ?? null;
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

function parseMineParams(raw: unknown): { ok: true; value: BoundMine } | { ok: false; reasons: string[] } {
  const bound = bindMineParams(raw ?? {});
  if (!bound.ok) return { ok: false, reasons: bound.reasons };
  const blockRaw = bound.value.block;
  if (typeof blockRaw !== 'string') return { ok: false, reasons: ['block is required'] };
  const block = canonicalBlockName(blockRaw);
  if (!block) return { ok: false, reasons: [`unknown block: ${blockRaw}`] };
  const count = typeof bound.value.count === 'number' ? bound.value.count : 1;
  if (!Number.isInteger(count) || count < 1 || count > 64) {
    return { ok: false, reasons: ['count must be an integer in 1..64'] };
  }
  const radius = typeof bound.value.radius === 'number' ? bound.value.radius : 16;
  if (!Number.isInteger(radius) || radius < 4 || radius > 32) {
    return { ok: false, reasons: ['radius must be an integer in 4..32'] };
  }
  let tool: string | null = null;
  if (bound.value.tool !== undefined) {
    if (typeof bound.value.tool !== 'string') return { ok: false, reasons: ['tool must be an item id'] };
    const bare = stripNamespace(bound.value.tool);
    if (!registry.itemsByName[bare]) return { ok: false, reasons: [`unknown tool: ${bare}`] };
    tool = bare;
  }
  return { ok: true, value: { block, count, radius, tool } };
}

function whitelistReason(block: string): string | null {
  const bare = stripNamespace(block);
  if (registry.blocksByName[bare] == null) return `unknown_block:${bare}`;
  if (FORBIDDEN_BLOCKS.has(bare)) return `forbidden_block:${bare}`;
  if (bare.endsWith('_shulker_box')) return `forbidden_block:${bare}`;
  if (bare.endsWith('_bed')) return `forbidden_block:${bare}`;
  if (bare.endsWith('_ore')) return null;
  if (/(_log|_wood|_stem|_hyphae)$/.test(bare)) return null;
  if (NATURAL_BLOCKS.has(bare)) return null;
  return `not_a_natural_block:${bare}`;
}

function validateSpecifiedTool(
  bot: Bot,
  block: string,
  tool: string,
): { ok: boolean; name?: string; reason?: string } {
  const bare = stripNamespace(tool);
  if (!isToolName(bare)) return { ok: false, reason: `tool_not_a_tool:${bare}` };
  const expectedKind = expectedToolKind(block);
  if (expectedKind && !bare.endsWith(`_${expectedKind}`)) {
    return { ok: false, reason: `tool_wrong_type:${bare}` };
  }
  if (!harvestableWith(bot, block, bare)) {
    const owned = inventoryItemByName(bot, bare) != null;
    return { ok: false, reason: owned ? `tool_too_weak:${bare}` : `tool_missing:${bare}` };
  }
  return { ok: true, name: bare };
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

export const mineBlocksSkill: SkillDefinition<MineBlocksParams> = {
  id: 'mine_blocks',
  title: 'Mine surface blocks',
  description:
    'Mines up to count visible surface blocks of one type inside the radius, using real harvest levels. ' +
    'No tunnelling, no rescan and no block count without both the world change and the drop.',
  paramsSchema: MINE_SCHEMA,
  estimatedMs: 12000,
  interruptible: true,
  maxRuntimeMs: 600000,
  cleanupMs: 800,
  preconditions(ctx: SkillContext, params?: Partial<MineBlocksParams>) {
    const parsed = parseMineParams(params ?? {});
    if (!parsed.ok) return { ok: false, reasons: parsed.reasons };
    const bound = parsed.value;
    const forbidden = whitelistReason(bound.block);
    if (forbidden) return { ok: false, reasons: [forbidden] };
    const hardness = blockHardness(bound.block);
    if (!(hardness >= 0)) return { ok: false, reasons: [`block is unbreakable: ${bound.block}`] };
    const def = registry.blocksByName[stripNamespace(bound.block)];
    if (def?.diggable === false) return { ok: false, reasons: [`block is not diggable: ${bound.block}`] };
    if (bound.tool) {
      const tool = validateSpecifiedTool(ctx.bot, bound.block, bound.tool);
      if (!tool.ok) return { ok: false, reasons: [tool.reason ?? 'tool_unavailable'] };
      return { ok: true, reasons: [] };
    }
    if (requiresTool(bound.block) && !pickToolFor(ctx.bot, bound.block)) {
      return { ok: false, reasons: [`no usable tool for ${bound.block}`] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx: SkillContext, params: MineBlocksParams, signal: AbortSignal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    const parsed = parseMineParams(params);
    const mined: Array<{ x: number; y: number; z: number; name: string }> = [];
    const drops = new Map<string, number>();
    const dataOf = (): Record<string, unknown> => ({
      kind: 'mined',
      count: mined.length,
      countUnit: 'blocks',
      block: parsed.ok ? parsed.value.block : null,
      blocks: mined,
      drops: [...drops.entries()].map(([name, count]) => ({ name, count })),
    });
    if (!parsed.ok) return failure(parsed.reasons.join('; '), dataOf());
    const bound = parsed.value;
    const forbidden = whitelistReason(bound.block);
    if (forbidden) return failure(forbidden, dataOf());

    if (bound.tool) {
      const tool = validateSpecifiedTool(bot, bound.block, bound.tool);
      if (!tool.ok) return failure(tool.reason ?? 'tool_unavailable', dataOf());
    }
    ensureNotAborted(signal);

    const anchor = bot.entity?.position;
    if (!anchor) return failure('bot_position_unavailable', dataOf());
    const anchorPos = { x: anchor.x, y: anchor.y, z: anchor.z };

    // One-shot snapshot of the currently loaded surface (max 256), nearest
    // first. Newly exposed blocks are never re-scanned.
    const snapshot = scanSurfaceCandidates(bot, {
      blockName: bound.block,
      radius: bound.radius,
      maxCandidates: MAX_SURFACE_CANDIDATES,
      origin: anchorPos,
    });
    if (snapshot.length === 0) return failure('no_visible_candidates', dataOf());

    const candidates: Vec3Like[] = [];
    for (const position of snapshot) {
      const check = checkSurfaceCandidate(bot, {
        position,
        blockName: bound.block,
        origin: anchorPos,
        radius: bound.radius,
      });
      if (check.ok) candidates.push(position);
    }
    if (candidates.length === 0) return failure('no_visible_candidates', dataOf());

    const def = registry.blocksByName[stripNamespace(bound.block)];
    if (def?.harvestTools && Object.keys(def.harvestTools).length > 0 && !bound.tool && !pickToolFor(bot, bound.block)) {
      return failure(`no_usable_tool:${bound.block}`, dataOf());
    }

    let effectState: 'known' | 'unknown' = 'known';
    try {
      for (const position of candidates) {
        if (mined.length >= bound.count) break;
        ensureNotAborted(signal);
        // Full per-block re-check: support/overhead, gravity above, loaded
        // visibility, diggability, exposed face and radius.
        const recheck = checkSurfaceCandidate(bot, {
          position,
          blockName: bound.block,
          origin: anchorPos,
          radius: bound.radius,
        });
        if (!recheck.ok) continue;
        const block = blockAt(bot, position);
        if (!block) continue;

        const mustHaveTool = requiresTool(bound.block);
        const heldBefore = bot.heldItem;
        const heldToolName =
          !bound.tool &&
          mustHaveTool &&
          heldBefore &&
          typeof heldBefore.name === 'string' &&
          harvestableWith(bot, bound.block, stripNamespace(heldBefore.name))
            ? stripNamespace(heldBefore.name)
            : null;
        const preferred = mustHaveTool ? pickToolFor(bot, bound.block) : pickPreferredToolFor(bot, bound.block);
        const toolName = bound.tool ?? preferred?.name ?? heldToolName ?? null;
        if (bound.tool && !toolName) return failure(`tool_missing:${bound.tool}`, dataOf());
        if (!bound.tool && mustHaveTool && !toolName) {
          return failure(`no_usable_tool:${bound.block}`, dataOf());
        }
        if (toolName) {
          const held = bot.heldItem;
          if (!held || stripNamespace(held.name ?? '') !== toolName) {
            const slot = preferred?.name === toolName ? preferred.slot : undefined;
            const item = (typeof slot === 'number' ? itemAtSlot(bot, slot) : null) ?? inventoryItemByName(bot, toolName);
            if (!item) return failure(`tool_missing:${toolName}`, dataOf());
            try {
              await tracked(ctx, 'equip', Promise.resolve(bot.equip(item, 'hand')));
            } catch (err) {
              const message = err instanceof Error ? err.message : String(err);
              return failure(`tool_equip_failed:${message}`, dataOf());
            }
          }
          const heldAfter = bot.heldItem;
          if (!heldAfter || stripNamespace(heldAfter.name ?? '') !== toolName) {
            return failure('tool_equip_not_verified', dataOf());
          }
          if (mustHaveTool && !harvestableWith(bot, bound.block, toolName)) {
            return failure(`tool_too_weak:${toolName}`, dataOf());
          }
        } else {
          // Hand-mineable block with no matching tool (e.g. dirt without a shovel):
          // unequip any mismatched tool/weapon so we mine bare-handed.
          await unequipMismatchedHand(ctx, bot);
        }

        const botNow = bot.entity?.position;
        if (botNow && Math.hypot(botNow.x - anchorPos.x, botNow.z - anchorPos.z) > bound.radius) {
          return failure('bot_out_of_radius', dataOf(), { effectState: 'known', retrySafe: false });
        }
        const distance = Math.hypot(
          position.x + 0.5 - anchorPos.x,
          position.y + 0.5 - anchorPos.y,
          position.z + 0.5 - anchorPos.z,
        );
        let scaffoldedApproach = false;
        if (distance > TOUCH_DISTANCE) {
          if (typeof bot.pathfinder?.goto !== 'function') return failure('pathfinder_unavailable', dataOf());
          const allowScaffold = shouldAllowMiningScaffold(bot, position);
          const movApplied = allowScaffold
            ? (applyMiningScaffoldMovements(bot, [bound.block, ...possibleDropNames(bound.block)]) ??
              applyRestrictedMovements(bot))
            : applyRestrictedMovements(bot);
          if (!movApplied) return failure('pathfinder_unavailable', dataOf());
          scaffoldedApproach = allowScaffold;
          const goals = pathfinderGoals();
          if (!goals) return failure('pathfinder_unavailable', dataOf());
          ensureNotAborted(signal);
          const goal = new goals.GoalNear(position.x, position.y, position.z, 2);
          try {
            await tracked(
              ctx,
              'goto',
              withTimeout(Promise.resolve(bot.pathfinder.goto(goal)), PATH_TIMEOUT_MS, 'mine_goto'),
            );
          } catch {
            continue;
          }
          const afterPath = bot.entity?.position;
          if (!afterPath) return failure('bot_position_unavailable', dataOf());
          const afterDistance = Math.hypot(
            position.x + 0.5 - afterPath.x,
            position.y + 0.5 - afterPath.y,
            position.z + 0.5 - afterPath.z,
          );
          if (afterDistance > TOUCH_DISTANCE) continue;
          if (Math.hypot(afterPath.x - anchorPos.x, afterPath.z - anchorPos.z) > bound.radius) {
            return failure('bot_out_of_radius', dataOf(), { effectState: 'known', retrySafe: false });
          }
          // Scaffolding temporarily equips dirt/cobblestone; restore the mining tool before digging.
          if (scaffoldedApproach && toolName) {
            const heldNow = bot.heldItem;
            if (!heldNow || stripNamespace(heldNow.name ?? '') !== toolName) {
              const toolItem = inventoryItemByName(bot, toolName);
              if (toolItem && typeof bot.equip === 'function') {
                await tracked(ctx, 'equip', Promise.resolve(bot.equip(toolItem, 'hand')));
              }
            }
          }
        }

        const dropNames = possibleDropNames(bound.block);
        const before = countMap(bot);
        try {
          await tracked(ctx, 'dig', withTimeout(Promise.resolve(bot.dig(block)), DIG_TIMEOUT_MS, 'dig'));
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          return failure(`dig_error:${message}`, dataOf(), { effectState: 'unknown', retrySafe: false });
        }
        const afterBlock = blockAt(bot, position);
        if (afterBlock && blockName(afterBlock) === bound.block) {
          return failure('dig_world_change_unconfirmed', dataOf(), { effectState: 'unknown', retrySafe: false });
        }
        let observed: Array<{ name: string; count: number }> = [];
        const deadline = Date.now() + DROP_WAIT_MS;
        // Drops spawn at the broken block and are only collected when the bot is
        // close enough; within the bounded drop window take one short step
        // towards the block so an item that lands out of pickup range can still
        // be confirmed. A failed walk is not an unknown effect.
        let walkedToDrop = false;
        const walkAfter = Date.now() + 600;
        while (Date.now() < deadline) {
          const now = countMap(bot);
          observed = [];
          for (const name of dropNames) {
            const delta = (now.get(name) ?? 0) - (before.get(name) ?? 0);
            if (delta > 0) observed.push({ name, count: delta });
          }
          if (observed.length > 0) break;
          if (!walkedToDrop && Date.now() > walkAfter && typeof bot.pathfinder?.goto === 'function') {
            walkedToDrop = true;
            const dropGoals = pathfinderGoals();
            if (dropGoals) {
              try {
                const pickupGoal = new dropGoals.GoalNear(position.x, position.y, position.z, 1);
                await tracked(
                  ctx,
                  'goto',
                  withTimeout(Promise.resolve(bot.pathfinder.goto(pickupGoal)), 1200, 'mine_drop'),
                );
              } catch {
                // fall through: the remaining window still polls the inventory
              }
            }
          }
          try {
            await sleepAbortable(25, signal);
          } catch {
            break;
          }
        }
        if (observed.length === 0) {
          return failure('drop_not_confirmed', dataOf(), { effectState: 'known', retrySafe: false });
        }
        for (const entry of observed) {
          drops.set(entry.name, (drops.get(entry.name) ?? 0) + entry.count);
        }
        mined.push({ x: position.x, y: position.y, z: position.z, name: bound.block });
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') throw err;
      const message = err instanceof Error ? err.message : String(err);
      return failure(`mine_failed:${message}`, dataOf(), { effectState, retrySafe: effectState === 'known' });
    }
    if (mined.length < bound.count) {
      return failure('partial_mined', dataOf(), { effectState: 'known', retrySafe: false });
    }
    return {
      ok: true,
      effectState: 'known',
      retrySafe: false,
      metrics: { collected: mined.length },
      data: dataOf(),
    };
  },
  cancel(ctx: SkillContext, _params: MineBlocksParams, reason: string) {
    try {
      (ctx.bot as any).pathfinder?.stop?.();
    } catch {
      // stop is best effort; a tracked dig keeps running to its own settlement
    }
    ctx.log('mine_blocks_cancel_requested', { reason });
  },
};

export const __test = { possibleDropNames, expectedToolKind, whitelistReason };
