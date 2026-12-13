/**
 * `collect_blocks` and `pickup_items` (spec 7.1/7.2/7.8).
 *
 * collect_blocks re-implements the legacy collect loop over a one-shot snapshot
 * of the loaded world: every target coordinate is tried at most once (native dig
 * within 4 blocks, mineflayer-collectblock farther out), natural stone/ore
 * candidates must pass the same gates as safe surface mining, and a block only
 * counts when its expected drop actually entered the inventory. An unknown dig
 * error stops the run immediately with `effectState: 'unknown'` instead of
 * hiding it behind another block.
 *
 * pickup_items only walks toward nearby dropped items for the requested window;
 * completion is the timer ending and `approached` counts navigation attempts,
 * never a pickup count.
 */
import type { Bot } from 'mineflayer';
import type { Block } from 'prismarine-block';
import type { SkillDefinition, SkillContext, PreconditionResult, SkillRunResult } from '../core/types.js';
import {
  AbortError,
  distance3,
  ensureNotAborted,
  horizontalDistance,
  isAbortError,
  sleepAbortable,
  tracked,
} from './abortable.js';
import {
  canonicalBlockName,
  compileParams,
  intInRange,
  integerSchema,
  ITEM_SELECTOR,
  paramsSchema,
  stripNamespace,
} from './params.js';
import { countItems } from './inventory.js';
import {
  MAX_SURFACE_CANDIDATES,
  applyCollectBlockMovements,
  applyRestrictedMovements,
  blockAtPosition,
  cancelCollectBlock,
  checkSurfaceCandidate,
  expectedDropNames,
  pathfinderGoals,
  pickPreferredToolFor,
  pickToolFor,
  releaseNavigation,
  rememberOwnerToken,
  requiresSurfaceSafety,
  requiresTool,
  scanSurfaceCandidates,
  shouldAllowMiningScaffold,
  unequipMismatchedHand,
  type PathfinderGoals,
  type SurfaceGate,
  type Vec3Like,
} from './miningSupport.js';

/** Per-block collect budget (fail fast on unreachable cave ledges) and drop-confirmation window. */
const BLOCK_BUDGET_MS = 12_000;
const SCAFFOLD_BLOCK_BUDGET_MS = 16_000;
const DROP_CONFIRM_MS = 800;
const NEAR_REACH = 4;
const DROP_NAVIGATION_RANGE = 2.5;
const PICKUP_POLL_MS = 250;
const PICKUP_REACH = 0.5;
const PICKUP_MAX_RADIUS = 24;
const PICKUP_TARGET_STALL_MS = 3500;
const PICKUP_EMPTY_EXIT_MS = 750;

export interface CollectParams extends Record<string, unknown> {
  block: string;
  count: number;
  radius: number;
}

export interface PickupParams extends Record<string, unknown> {
  seconds: number;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isPurePathfindFailure(reason?: string): boolean {
  if (!reason) return false;
  return /took too? long to decide path|no path to the goal|path was stopped|pathstopped/i.test(reason);
}

function pointOf(position: { x: number; y: number; z: number }): Vec3Like {
  return { x: position.x, y: position.y, z: position.z };
}

function positionKey(position: Vec3Like): string {
  return `${Math.floor(position.x)},${Math.floor(position.y)},${Math.floor(position.z)}`;
}

function inventoryIsFull(bot: Bot): boolean {
  try {
    return bot.inventory.emptySlotCount() <= 0;
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------------------
// collect_blocks
// ---------------------------------------------------------------------------

const COLLECT_SCHEMA = paramsSchema(
  {
    block: { type: 'string', pattern: ITEM_SELECTOR.source },
    count: integerSchema(1, 256, 1),
    radius: integerSchema(4, 128, 32),
  },
  ['block'],
);

const bindCollectParams = compileParams(COLLECT_SCHEMA);

function collectPreconditions(ctx: SkillContext, params?: Partial<CollectParams>): PreconditionResult {
  const reasons: string[] = [];
  if (params?.block === undefined) {
    reasons.push('block is required');
  } else if (canonicalBlockName(params.block) == null) {
    reasons.push(`unknown block: ${String(params.block)}`);
  }
  if (params?.count !== undefined) {
    const checked = intInRange(params.count, 1, 256, 'count');
    if (!checked.ok) reasons.push(checked.reason);
  }
  if (params?.radius !== undefined) {
    const checked = intInRange(params.radius, 4, 128, 'radius');
    if (!checked.ok) reasons.push(checked.reason);
  }
  if (inventoryIsFull(ctx.bot)) reasons.push('inventory is full');
  return { ok: reasons.length === 0, reasons };
}

interface CandidateCheck {
  ok: boolean;
  gate: SurfaceGate;
  reason: string;
}

/**
 * Safe blocks get the full 7.8 gate; other blocks still need to be present,
 * inside the radius, diggable and visible.
 */
function validateCandidate(
  bot: Bot,
  position: Vec3Like,
  blockName: string,
  origin: Vec3Like,
  radius: number,
): CandidateCheck {
  if (requiresSurfaceSafety(blockName)) {
    return checkSurfaceCandidate(bot, { position, blockName, origin, radius });
  }
  if (horizontalDistance(origin, position) > radius) {
    return { ok: false, gate: 'out_of_radius', reason: 'candidate outside radius' };
  }
  const block = blockAtPosition(bot, position);
  if (!block) return { ok: false, gate: 'block_missing', reason: 'no loaded block at candidate' };
  if (stripNamespace(block.name) !== blockName) {
    return { ok: false, gate: 'block_mismatch', reason: `expected ${blockName}, found ${block.name}` };
  }
  if (block.diggable === false) {
    return { ok: false, gate: 'not_diggable', reason: 'block cannot be dug' };
  }
  const center = { x: position.x + 0.5, y: position.y + 0.5, z: position.z + 0.5 };
  if (distance3(bot.entity.position, center) <= 5.0) {
    if (typeof bot.canDigBlock === 'function' && !bot.canDigBlock(block)) {
      return { ok: false, gate: 'not_diggable', reason: 'block cannot be dug' };
    }
    if (typeof bot.canSeeBlock === 'function' && !bot.canSeeBlock(block)) {
      return { ok: false, gate: 'not_visible', reason: 'block is not visible' };
    }
  }
  return { ok: true, gate: 'ok', reason: '' };
}

interface EquipOutcome {
  ok: boolean;
  reason?: string;
  aborted?: boolean;
}

async function equipToolFor(
  ctx: SkillContext,
  bot: Bot,
  blockName: string,
  signal: AbortSignal,
): Promise<EquipOutcome> {
  const mustHaveTool = requiresTool(blockName);
  const choice = mustHaveTool ? pickToolFor(bot, blockName) : pickPreferredToolFor(bot, blockName);
  if (!choice) {
    if (mustHaveTool) return { ok: false, reason: 'missing_tool' };
    // No matching tool for a hand-mineable block (e.g. chopping wood without an axe):
    // switch off any wrong tool/weapon so we use bare hands instead of wasting durability.
    await unequipMismatchedHand(ctx, bot);
    return { ok: true };
  }
  const held = bot.heldItem;
  if (held && stripNamespace(held.name) === choice.name) return { ok: true };
  const slots = (bot.inventory as unknown as { slots?: Array<{ name: string } | null> }).slots;
  const fromSlot = Array.isArray(slots) ? slots[choice.slot] : null;
  const item =
    fromSlot ??
    bot.inventory.items().find((candidate) => stripNamespace(candidate.name) === choice.name) ??
    null;
  if (!item) return { ok: false, reason: 'tool_unavailable' };
  try {
    await tracked(ctx, 'equip', bot.equip(item as never, 'hand'));
  } catch (error) {
    if (signal.aborted || isAbortError(error)) {
      return { ok: false, reason: 'aborted', aborted: true };
    }
    return { ok: false, reason: `equip_failed: ${messageOf(error)}` };
  }
  const equipped = bot.heldItem;
  if (!equipped || stripNamespace(equipped.name) !== choice.name) {
    return { ok: false, reason: 'tool_not_equipped' };
  }
  return { ok: true };
}

interface BlockAttempt {
  ok: boolean;
  aborted?: boolean;
  budgetExceeded?: boolean;
  unknownEffect?: boolean;
  reason?: string;
}

/**
 * One attempt at one coordinate. The per-block watchdog stops what can be
 * stopped (collectblock targets, navigation) and marks the budget exceeded; the
 * native promise is still awaited to settlement, never raced away.
 */
async function attemptBlock(
  ctx: SkillContext,
  bot: Bot,
  block: Block,
  signal: AbortSignal,
  budgetMs = BLOCK_BUDGET_MS,
): Promise<BlockAttempt> {
  const center = { x: block.position.x + 0.5, y: block.position.y + 0.5, z: block.position.z + 0.5 };
  const reach = distance3(bot.entity.position, center);
  let budgetExceeded = false;
  const timer = setTimeout(() => {
    budgetExceeded = true;
    cancelCollectBlock(ctx, 'collect_blocks');
    releaseNavigation(ctx, 'collect_blocks');
  }, budgetMs);
  try {
    if (reach <= NEAR_REACH) {
      await tracked(ctx, 'dig', bot.dig(block));
    } else {
      const collectBlock = (bot as unknown as { collectBlock?: { collect?: (target: Block) => Promise<void> } })
        .collectBlock;
      if (!collectBlock || typeof collectBlock.collect !== 'function') {
        return { ok: false, reason: 'collectblock_unavailable' };
      }
      await tracked(ctx, 'collectBlock.collect', collectBlock.collect(block));
    }
    return { ok: true, budgetExceeded };
  } catch (error) {
    if (signal.aborted) return { ok: false, aborted: true, reason: messageOf(error) };
    if (isAbortError(error)) return { ok: false, aborted: true, reason: messageOf(error) };
    if (budgetExceeded) return { ok: false, budgetExceeded: true, reason: messageOf(error) };
    return { ok: false, unknownEffect: true, reason: messageOf(error) };
  } finally {
    clearTimeout(timer);
  }
}

async function waitForDrop(
  bot: Bot,
  dropNames: string[],
  before: number,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    ensureNotAborted(signal);
    if (countItems(bot, dropNames) > before) return true;
    const left = deadline - Date.now();
    if (left <= 0) return false;
    await sleepAbortable(Math.min(left, 50), signal);
  }
}

interface DroppedEntity {
  id?: number;
  position: Vec3Like;
}

function droppedEntities(bot: Bot): DroppedEntity[] {
  const entities = (
    bot as unknown as { entities?: Record<string, { id?: number; name?: string; position?: Vec3Like }> }
  ).entities;
  if (!entities) return [];
  const out: DroppedEntity[] = [];
  for (const entity of Object.values(entities)) {
    if (!entity || entity.name !== 'item' || entity.position == null) continue;
    out.push({ id: typeof entity.id === 'number' ? entity.id : undefined, position: pointOf(entity.position) });
  }
  return out;
}

function nearestDropNear(bot: Bot, near: Vec3Like, maxDistance: number): Vec3Like | null {
  let best: Vec3Like | null = null;
  let bestDistance = maxDistance;
  for (const entity of droppedEntities(bot)) {
    const distance = distance3(entity.position, near);
    if (distance <= bestDistance) {
      bestDistance = distance;
      best = entity.position;
    }
  }
  return best;
}

/**
 * Confirms the drop entered the inventory; when a dropped item entity is
 * visible near the block, one tracked navigation attempt is allowed before the
 * final limited wait. Never retries the dig itself.
 */
async function confirmDrop(
  ctx: SkillContext,
  bot: Bot,
  block: Block,
  dropNames: string[],
  before: number,
  signal: AbortSignal,
  goals: PathfinderGoals | null,
): Promise<boolean> {
  if (await waitForDrop(bot, dropNames, before, DROP_CONFIRM_MS, signal)) return true;
  if (!goals) return false;
  const drop = nearestDropNear(bot, pointOf(block.position), DROP_NAVIGATION_RANGE);
  if (!drop) return false;
  try {
    await tracked(ctx, 'pathfinder.goto', bot.pathfinder.goto(new goals.GoalNear(drop.x, drop.y, drop.z, 1)));
  } catch (error) {
    if (signal.aborted || isAbortError(error)) {
      throw error instanceof AbortError ? error : new AbortError('aborted while walking to the drop');
    }
    return false;
  }
  return waitForDrop(bot, dropNames, before, DROP_CONFIRM_MS, signal);
}

function takeNextCandidate(candidates: Vec3Like[], attempted: Set<string>): Vec3Like | null {
  for (const position of candidates) {
    const key = positionKey(position);
    if (attempted.has(key)) continue;
    attempted.add(key);
    return position;
  }
  return null;
}

type StopCause = 'exhausted' | 'inventory_full';

export const collectBlocksSkill: SkillDefinition<CollectParams> = {
  id: 'collect_blocks',
  title: 'Collect blocks',
  description:
    'Collect up to `count` blocks of the required type inside `radius` (skill defaults: count 1, radius 32). Each coordinate is tried once; stone/deepslate/ore/ancient_debris candidates must pass the safe surface-mining gates and only count when their expected drop entered the inventory.',
  paramsSchema: COLLECT_SCHEMA,
  estimatedMs: 60000,
  interruptible: true,
  maxRuntimeMs: 600000,
  cleanupMs: 2500,
  preconditions: collectPreconditions,
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bound = bindCollectParams(params);
    if (!bound.ok) {
      return {
        ok: false,
        reason: `invalid params: ${bound.reasons.join('; ')}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    const blockName = canonicalBlockName(bound.value.block);
    if (!blockName) {
      return {
        ok: false,
        reason: `unknown_block: ${String(bound.value.block)}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    const count = bound.value.count;
    const radius = bound.value.radius;
    if (typeof count !== 'number' || typeof radius !== 'number') {
      return { ok: false, reason: 'count and radius must be numbers', effectState: 'known', retrySafe: true };
    }
    const bot = ctx.bot;
    if (inventoryIsFull(bot)) {
      return {
        ok: false,
        reason: 'inventory_full',
        effectState: 'known',
        retrySafe: true,
        metrics: { collected: 0, requested: count },
        data: { kind: 'collect', block: blockName, requested: count, collected: 0 },
      };
    }
    const movements = applyRestrictedMovements(bot);
    if (!movements) {
      return {
        ok: false,
        reason: 'movements_unavailable: pathfinder not ready',
        effectState: 'known',
        retrySafe: true,
      };
    }
    applyCollectBlockMovements(bot);
    rememberOwnerToken(ctx, 'collect_blocks');
    const goals = pathfinderGoals();
    const origin = pointOf(bot.entity.position);
    const candidates = scanSurfaceCandidates(bot, {
      blockName,
      radius,
      origin,
      maxCandidates: MAX_SURFACE_CANDIDATES,
    });
    const dropNames = expectedDropNames(blockName);
    if (candidates.length === 0) {
      return {
        ok: false,
        reason: `no_visible_block: ${blockName}`,
        effectState: 'known',
        retrySafe: true,
        metrics: { collected: 0, requested: count },
        data: { kind: 'collect', block: blockName, requested: count, collected: 0 },
      };
    }
    let collected = 0;
    let skipped = 0;
    let lastReason = '';
    let stopCause: StopCause = 'exhausted';
    const attempted = new Set<string>();
    try {
      for (;;) {
        if (collected >= count) break;
        ensureNotAborted(signal);
        if (inventoryIsFull(bot)) {
          stopCause = 'inventory_full';
          break;
        }
        const position = takeNextCandidate(candidates, attempted);
        if (!position) {
          stopCause = 'exhausted';
          break;
        }
        const check = validateCandidate(bot, position, blockName, origin, radius);
        if (!check.ok) {
          skipped++;
          lastReason = `skipped:${check.gate}`;
          if (skipped <= 3) {
            ctx.log('collect_skip', { position, gate: check.gate, reason: check.reason });
          }
          continue;
        }
        const tool = await equipToolFor(ctx, bot, blockName, signal);
        if (!tool.ok) {
          if (tool.aborted) throw new AbortError(tool.reason ?? 'task aborted');
          skipped++;
          lastReason = tool.reason ?? 'tool_unavailable';
          continue;
        }
        const block = blockAtPosition(bot, position);
        if (!block) {
          skipped++;
          lastReason = 'block_missing';
          continue;
        }
        const before = countItems(bot, dropNames);
        const allowScaffold = shouldAllowMiningScaffold(bot, block.position);
        applyCollectBlockMovements(bot, {
          allowScaffold,
          excludeScaffoldNames: [blockName, ...dropNames],
        });
        const attempt = await attemptBlock(
          ctx,
          bot,
          block,
          signal,
          allowScaffold ? SCAFFOLD_BLOCK_BUDGET_MS : BLOCK_BUDGET_MS,
        );
        if (!attempt.ok) {
          if (attempt.aborted) throw new AbortError(attempt.reason ?? 'task aborted');
          if (attempt.unknownEffect) {
            // If mineflayer-pathfinder failed BEFORE touching the block (target block
            // still intact at that coordinate), there is zero unknown world side effect:
            // skip this unreachable coordinate and try the next candidate.
            if (isPurePathfindFailure(attempt.reason)) {
              const stillThere = blockAtPosition(bot, position);
              if (stillThere && stripNamespace(stillThere.name) === blockName) {
                skipped++;
                lastReason = 'path_unreachable';
                if (skipped <= 3) {
                  ctx.log('collect_skip', {
                    position,
                    gate: 'path_unreachable',
                    reason: attempt.reason ?? 'pathfind failed before digging',
                  });
                }
                continue;
              }
            }
            return {
              ok: false,
              reason: `dig_error: ${attempt.reason ?? 'unknown native error'}`,
              effectState: 'unknown',
              retrySafe: false,
              metrics: { collected, requested: count },
              data: { kind: 'collect', block: blockName, requested: count, collected },
            };
          }
          if (attempt.budgetExceeded) {
            const confirmed = await waitForDrop(bot, dropNames, before, DROP_CONFIRM_MS, signal);
            if (confirmed) {
              collected += 1;
              continue;
            }
            // If pathfinder timed out before breaking the block (block still intact),
            // there is zero unknown world side effect — skip this stuck coordinate and try the next tree.
            const stillThere = blockAtPosition(bot, position);
            if (stillThere && stripNamespace(stillThere.name) === blockName) {
              skipped++;
              lastReason = 'block_budget_exceeded';
              ctx.log('collect_skip', { position, gate: 'budget_intact', reason: 'timed out before breaking block; trying next candidate' });
              continue;
            }
            return {
              ok: false,
              reason: 'block_budget_exceeded',
              effectState: 'unknown',
              retrySafe: false,
              metrics: { collected, requested: count },
              data: { kind: 'collect', block: blockName, requested: count, collected },
            };
          }
          skipped++;
          lastReason = attempt.reason ?? 'dig_failed';
          continue;
        }
        const confirmed = await confirmDrop(ctx, bot, block, dropNames, before, signal, goals);
        if (confirmed) {
          collected += 1;
        } else {
          skipped++;
          lastReason = 'drop_not_confirmed';
        }
      }
    } finally {
      releaseNavigation(ctx, 'collect_blocks');
    }
    // A cancel during the last native action must not be reported as completion.
    ensureNotAborted(signal);
    if (collected >= count) {
      return {
        ok: true,
        effectState: 'known',
        retrySafe: true,
        metrics: { collected },
        data: { kind: 'collect', block: blockName, requested: count, collected, radius },
      };
    }
    if (collected > 0 && stopCause === 'exhausted') {
      return {
        ok: false,
        reason: 'partial',
        effectState: 'known',
        retrySafe: true,
        metrics: { collected, requested: count },
        data: { kind: 'collect', block: blockName, requested: count, collected },
      };
    }
    const reason = stopCause === 'inventory_full' ? 'inventory_full' : lastReason || 'no_confirmed_blocks';
    return {
      ok: false,
      reason,
      effectState: 'known',
      retrySafe: true,
      metrics: { collected, requested: count, skipped },
      data: { kind: 'collect', block: blockName, requested: count, collected, skipped },
    };
  },
  cancel(ctx): void {
    cancelCollectBlock(ctx, 'collect_blocks');
    releaseNavigation(ctx, 'collect_blocks');
  },
};

// ---------------------------------------------------------------------------
// pickup_items
// ---------------------------------------------------------------------------

const PICKUP_SCHEMA = paramsSchema({
  seconds: integerSchema(1, 120, 20),
});

const bindPickupParams = compileParams(PICKUP_SCHEMA);

function pickupPreconditions(_ctx: SkillContext, params?: Partial<PickupParams>): PreconditionResult {
  const reasons: string[] = [];
  if (params?.seconds !== undefined) {
    const checked = intInRange(params.seconds, 1, 120, 'seconds');
    if (!checked.ok) reasons.push(checked.reason);
  }
  return { ok: reasons.length === 0, reasons };
}

function nearestDroppedItem(
  bot: Bot,
  skippedKeys?: ReadonlySet<string>,
  maxRadius = PICKUP_MAX_RADIUS,
): { key: string; position: Vec3Like; distance: number } | null {
  let best: { key: string; position: Vec3Like; distance: number } | null = null;
  let bestDistance = maxRadius;
  for (const entity of droppedEntities(bot)) {
    const key = entity.id != null ? `entity:${entity.id}` : `pos:${positionKey(entity.position)}`;
    if (skippedKeys?.has(key)) continue;
    const distance = distance3(entity.position, bot.entity.position);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = { key, position: entity.position, distance };
    }
  }
  return best;
}

function totalInventoryCount(bot: Bot): number {
  const items = (bot as any).inventory?.items?.() ?? [];
  let total = 0;
  for (const it of items) {
    if (it && typeof it.count === 'number' && it.count > 0) total += it.count;
  }
  return total;
}

/**
 * Walks toward nearby dropped items for `seconds`. Completion is the timer
 * ending (`kind=pickup_finished`); `approached` reports navigation attempts and
 * is explicitly not proof that anything was picked up.
 */
export const pickupItemsSkill: SkillDefinition<PickupParams> = {
  id: 'pickup_items',
  title: 'Approach dropped items',
  description:
    'Walk toward nearby dropped items for the requested window. Completion is the timer ending (`kind=pickup_finished`); `approached` is the number of navigation attempts, not a pickup count.',
  paramsSchema: PICKUP_SCHEMA,
  estimatedMs: 20000,
  interruptible: true,
  maxRuntimeMs: 120000,
  cleanupMs: 150,
  preconditions: pickupPreconditions,
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bound = bindPickupParams(params);
    if (!bound.ok) {
      return {
        ok: false,
        reason: `invalid params: ${bound.reasons.join('; ')}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    const seconds = bound.value.seconds;
    if (typeof seconds !== 'number') {
      return { ok: false, reason: 'seconds must be a number', effectState: 'known', retrySafe: true };
    }
    const goals = pathfinderGoals();
    if (!goals) {
      return { ok: false, reason: 'pathfinder_unavailable', effectState: 'known', retrySafe: true };
    }
    rememberOwnerToken(ctx, 'pickup_items');
    const bot = ctx.bot;
    applyRestrictedMovements(bot);
    const beforeTotal = totalInventoryCount(bot);
    const durationMs = seconds * 1000;
    const startedAt = Date.now();
    const deadline = startedAt + durationMs;
    let approached = 0;
    let targetKey: string | null = null;
    let targetStartedAt = 0;
    let targetBestDist = Number.POSITIVE_INFINITY;
    let lastProgressAt = 0;
    let nudgedCurrent = false;
    let emptySince: number | null = null;
    const skippedKeys = new Set<string>();
    try {
      for (;;) {
        ensureNotAborted(signal);
        const now = Date.now();
        const remaining = deadline - now;
        if (remaining <= 0) break;
        const target = nearestDroppedItem(bot, skippedKeys, PICKUP_MAX_RADIUS);
        if (target) {
          emptySince = null;
          if (target.key !== targetKey) {
            bot.pathfinder.setGoal(
              new goals.GoalNear(target.position.x, target.position.y, target.position.z, PICKUP_REACH),
            );
            approached += 1;
            targetKey = target.key;
            targetStartedAt = now;
            targetBestDist = target.distance;
            lastProgressAt = now;
            nudgedCurrent = false;
          } else {
            if (target.distance < targetBestDist - 0.25) {
              targetBestDist = target.distance;
              lastProgressAt = now;
            } else if (
              !nudgedCurrent &&
              target.distance <= 2.4 &&
              Math.abs(target.position.y - bot.entity.position.y) <= 1.2 &&
              !(bot.pathfinder as any).isMoving?.() &&
              now - targetStartedAt >= 750
            ) {
              // Tight close-range nudge when pathfinder stopped slightly outside pickup range.
              nudgedCurrent = true;
              bot.pathfinder.setGoal(
                new goals.GoalNear(target.position.x, target.position.y, target.position.z, 0.2),
              );
            } else if (now - lastProgressAt >= PICKUP_TARGET_STALL_MS) {
              // This dropped item is unreachable/stuck; skip it and move on to the next one.
              skippedKeys.add(target.key);
              releaseNavigation(ctx, 'pickup_items');
              targetKey = null;
              continue;
            }
          }
        } else {
          if (targetKey != null) {
            releaseNavigation(ctx, 'pickup_items');
            targetKey = null;
          }
          if (approached > 0 && seconds >= 5) {
            if (emptySince == null) emptySince = now;
            else if (now - emptySince >= PICKUP_EMPTY_EXIT_MS) break;
          }
        }
        await sleepAbortable(Math.min(remaining, PICKUP_POLL_MS), signal);
      }
    } catch (error) {
      releaseNavigation(ctx, 'pickup_items');
      if (isAbortError(error) || signal.aborted) {
        throw error instanceof AbortError ? error : new AbortError(messageOf(error));
      }
      return {
        ok: false,
        reason: `pickup_failed: ${messageOf(error)}`,
        effectState: 'known',
        retrySafe: true,
        metrics: { approached },
      };
    }
    releaseNavigation(ctx, 'pickup_items');
    ensureNotAborted(signal);
    const elapsed = Date.now() - startedAt;
    const pickedUp = Math.max(0, totalInventoryCount(bot) - beforeTotal);
    const skipped = skippedKeys.size;
    return {
      ok: true,
      effectState: 'known',
      retrySafe: true,
      metrics: { approached, pickedUp, skipped, seconds },
      data: { kind: 'pickup_finished', approached, pickedUp, skipped, seconds, durationMs: elapsed },
    };
  },
  cancel(ctx): void {
    releaseNavigation(ctx, 'pickup_items');
  },
};
