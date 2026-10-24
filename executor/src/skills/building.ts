/**
 * `build_shelter` — exact 5x5 hut blueprint (spec 7.9).
 *
 * Requires all 68 material blocks up front, never gathers/crafts/terraforms.
 * Walls go bottom-up, the roof from the outside ring towards the centre, and
 * every cell needs world material + material consumption. Only a complete
 * 68/25/25/27/2/3 structure succeeds; anything else is `build_partial`.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import { Vec3 } from 'vec3';
import { compileParams, integerSchema, paramsSchema, registry, stripNamespace } from './params.js';
import { AbortError, ensureNotAborted, sleepAbortable, tracked } from './abortable.js';
import { applyRestrictedMovements, pathfinderGoals } from './miningSupport.js';
import {
  HUT_MATERIALS,
  HUT_REQUIRED_BLOCKS,
  HUT_REACH,
  canReachCell,
  eyeDistanceToCell,
  footprintClearance,
  hutBase,
  hutBlocks,
  hutDoorway,
  hutInterior,
  hutOutsideRing,
  hutWindows,
  isAirName,
  roofPlacementOrder,
  verifyHut,
  wallPlacementOrder,
  worldCountsComplete,
  type BlockReader,
  type BlueprintBlock,
  type HutMaterial,
  type HutWorldCounts,
  type Vec3Like,
} from './blueprints.js';
import { entityOverlapsBlock, isAirBlock, isLiquidBlock, isSolidBlock } from './craftingTable.js';
import { countItem } from './craftingSupport.js';

export interface BuildShelterParams {
  blueprint: 'hut_5x5';
  material: HutMaterial;
  near: 'host' | 'bot';
  distance: number;
}

const BUILD_SCHEMA = paramsSchema(
  {
    blueprint: { type: 'string', enum: ['hut_5x5'], default: 'hut_5x5' },
    material: { type: 'string', enum: [...HUT_MATERIALS], default: 'oak_planks' },
    near: { type: 'string', enum: ['host', 'bot'], default: 'host' },
    distance: integerSchema(4, 16, 8),
  },
  [],
);

const bindBuildParams = compileParams(BUILD_SCHEMA);

interface BoundBuild {
  material: HutMaterial;
  near: 'host' | 'bot';
  distance: number;
}

interface CellState {
  x: number;
  y: number;
  z: number;
  kind: 'wall' | 'roof';
  status: 'pending' | 'placed' | 'skipped';
}

function parseBuildParams(
  raw: unknown,
): { ok: true; value: BoundBuild } | { ok: false; reasons: string[] } {
  const bound = bindBuildParams(raw ?? {});
  if (!bound.ok) return { ok: false, reasons: bound.reasons };
  const material = bound.value.material;
  if (typeof material !== 'string' || !(HUT_MATERIALS as readonly string[]).includes(material)) {
    return { ok: false, reasons: [`material must be one of ${HUT_MATERIALS.join(', ')}`] };
  }
  const near = bound.value.near === 'bot' ? 'bot' : 'host';
  const distance = typeof bound.value.distance === 'number' ? bound.value.distance : 8;
  if (!Number.isInteger(distance) || distance < 4 || distance > 16) {
    return { ok: false, reasons: ['distance must be an integer in 4..16'] };
  }
  return { ok: true, value: { material: material as HutMaterial, near, distance } };
}

function referencePosition(ctx: SkillContext, near: 'host' | 'bot'): Vec3Like | null {
  if (near === 'host') {
    const entity = (ctx.bot as any).players?.[ctx.hostPlayer]?.entity;
    if (!entity?.position) return null;
    return { x: entity.position.x, y: entity.position.y, z: entity.position.z };
  }
  const position = (ctx.bot as any).entity?.position;
  if (!position) return null;
  return { x: position.x, y: position.y, z: position.z };
}

function blockAt(bot: Bot, position: Vec3Like): any {
  try {
    // mineflayer requires a Vec3 (it calls pos.floored()).
    return (bot as any).blockAt(new Vec3(position.x, position.y, position.z)) ?? null;
  } catch {
    return null;
  }
}

function nameAt(bot: Bot, position: Vec3Like): string | null {
  const block = blockAt(bot, position);
  if (!block || typeof block.name !== 'string') return null;
  return stripNamespace(block.name);
}

function materialCounts(bot: Bot, material: string): { slots: number; total: number } {
  const slots = countItem(bot, material);
  const held = (bot as any).heldItem;
  const rawSlots = (bot as any).inventory?.slots;
  const heldInSlots = Array.isArray(rawSlots) && held != null ? rawSlots.includes(held) : false;
  const heldCount =
    !heldInSlots && held && typeof held.name === 'string' && stripNamespace(held.name) === material
      ? typeof held.count === 'number'
        ? held.count
        : 1
      : 0;
  return { slots, total: slots + heldCount };
}

function entityInsideFootprint(bot: Bot, origin: Vec3Like): boolean {
  const entities = (bot as any).entities ?? {};
  const self = (bot as any).entity;
  for (const entity of Object.values(entities) as any[]) {
    if (!entity || entity === self || !entity.position) continue;
    const { x, z } = entity.position;
    if (x < origin.x - 0.5 || x > origin.x + 5.5) continue;
    if (z < origin.z - 0.5 || z > origin.z + 5.5) continue;
    const bottom = typeof entity.position.y === 'number' ? entity.position.y : origin.y;
    const height = typeof entity.height === 'number' ? entity.height : 1.8;
    if (bottom + height <= origin.y - 0.5) continue;
    if (bottom >= origin.y + 4.5) continue;
    return true;
  }
  return false;
}

function siteIsClear(bot: Bot, origin: Vec3Like): boolean {
  for (const base of hutBase(origin)) {
    const block = blockAt(bot, base);
    if (!isSolidBlock(block)) return false;
    if (isLiquidBlock(block)) return false;
  }
  const cells: Vec3Like[] = [
    ...hutBlocks(origin).map((block) => ({ x: block.x, y: block.y, z: block.z })),
    ...hutInterior(origin),
    ...hutDoorway(origin),
    ...hutWindows(origin),
  ];
  for (const cell of cells) {
    if (!isAirBlock(blockAt(bot, cell))) return false;
  }
  if (entityInsideFootprint(bot, origin)) return false;
  return true;
}

function findOrigin(bot: Bot, reference: Vec3Like, distance: number): Vec3Like | null {
  const y = Math.floor(reference.y);
  const rx = Math.floor(reference.x);
  const rz = Math.floor(reference.z);
  const extent = distance + 8;
  const candidates: Array<{ x: number; z: number; clearance: number; center: number }> = [];
  for (let x0 = rx - extent; x0 <= rx + extent; x0++) {
    for (let z0 = rz - extent; z0 <= rz + extent; z0++) {
      const origin = { x: x0, y, z: z0 };
      const clearance = footprintClearance(origin, reference);
      if (clearance < distance - 1e-9 || clearance > distance + 3) continue;
      const center = Math.hypot(x0 + 2.5 - reference.x, z0 + 2.5 - reference.z);
      candidates.push({ x: x0, z: z0, clearance, center });
    }
  }
  candidates.sort((a, b) => {
    if (a.clearance !== b.clearance) return a.clearance - b.clearance;
    if (a.center !== b.center) return a.center - b.center;
    if (a.x !== b.x) return a.x - b.x;
    return a.z - b.z;
  });
  for (const candidate of candidates) {
    const origin = { x: candidate.x, y, z: candidate.z };
    if (siteIsClear(bot, origin)) return origin;
  }
  return null;
}

function standingCandidates(origin: Vec3Like, target: Vec3Like, kind: 'wall' | 'roof'): Vec3Like[] {
  const ring = hutOutsideRing(origin);
  const interior: Vec3Like[] = [];
  for (let z = 1; z <= 3; z++) {
    for (let x = 1; x <= 3; x++) {
      interior.push({ x: origin.x + x, y: origin.y, z: origin.z + z });
    }
  }
  const list = kind === 'roof' ? [...interior, ...ring] : [...ring, ...interior];
  return list
    .filter((position) => !(position.x === target.x && position.y === target.y && position.z === target.z))
    // Keep at least two cells of Chebyshev distance: pathfinder goals have a
    // tolerance, and a 1-cell standing spot lets the bot stop *inside* the
    // target column, where the server refuses the placement.
    .filter((position) => Math.max(Math.abs(position.x - target.x), Math.abs(position.z - target.z)) >= 2)
    .filter((position) => canReachCell(position, target))
    .sort((a, b) => eyeDistanceToCell(a, target) - eyeDistanceToCell(b, target));
}

/** True when the player's bounding box intersects the given block cell. */
function occupiesCell(bot: Bot, cell: Vec3Like): boolean {
  const pos = (bot as any).entity?.position;
  if (!pos) return false;
  const key = `${Math.floor(cell.x)},${Math.floor(cell.y)},${Math.floor(cell.z)}`;
  const minX = Math.floor(pos.x - 0.3);
  const maxX = Math.floor(pos.x + 0.3);
  const minZ = Math.floor(pos.z - 0.3);
  const maxZ = Math.floor(pos.z + 0.3);
  const minY = Math.floor(pos.y + 0.01);
  const maxY = Math.floor(pos.y + 1.7);
  for (let x = minX; x <= maxX; x++) {
    for (let z = minZ; z <= maxZ; z++) {
      for (let y = minY; y <= maxY; y++) {
        if (`${x},${y},${z}` === key) return true;
      }
    }
  }
  return false;
}

function standingIsSafe(bot: Bot, standing: Vec3Like): boolean {
  if (!isAirBlock(blockAt(bot, standing))) return false;
  if (!isAirBlock(blockAt(bot, { x: standing.x, y: standing.y + 1, z: standing.z }))) return false;
  const support = blockAt(bot, { x: standing.x, y: standing.y - 1, z: standing.z });
  if (!isSolidBlock(support) || isLiquidBlock(support)) return false;
  if (entityOverlapsBlock(bot, standing)) return false;
  return true;
}

function pickStanding(bot: Bot, origin: Vec3Like, target: Vec3Like, kind: 'wall' | 'roof'): Vec3Like | null {
  for (const standing of standingCandidates(origin, target, kind)) {
    if (standingIsSafe(bot, standing)) return standing;
  }
  return null;
}

function ensureSafeMovements(bot: Bot): void {
  applyRestrictedMovements(bot);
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

interface ReferenceFace {
  block: any;
  face: Vec3;
}

function findReference(bot: Bot, target: Vec3Like): ReferenceFace | null {
  const options: Array<{ offset: Vec3Like; face: Vec3 }> = [
    { offset: { x: 0, y: -1, z: 0 }, face: new Vec3(0, 1, 0) },
    { offset: { x: 0, y: 0, z: -1 }, face: new Vec3(0, 0, 1) },
    { offset: { x: 0, y: 0, z: 1 }, face: new Vec3(0, 0, -1) },
    { offset: { x: -1, y: 0, z: 0 }, face: new Vec3(1, 0, 0) },
    { offset: { x: 1, y: 0, z: 0 }, face: new Vec3(-1, 0, 0) },
    { offset: { x: 0, y: 1, z: 0 }, face: new Vec3(0, -1, 0) },
  ];
  for (const option of options) {
    const position = {
      x: target.x + option.offset.x,
      y: target.y + option.offset.y,
      z: target.z + option.offset.z,
    };
    const block = blockAt(bot, position);
    if (isSolidBlock(block) && !isLiquidBlock(block)) return { block, face: option.face };
  }
  return null;
}

function findInventoryMaterial(bot: Bot, material: string): any | null {
  const inventory = (bot as any).inventory;
  if (!inventory || typeof inventory.items !== 'function') return null;
  try {
    for (const item of inventory.items() ?? []) {
      if (item && typeof item.name === 'string' && stripNamespace(item.name) === material) return item;
    }
  } catch {
    return null;
  }
  return null;
}

async function equipMaterial(
  ctx: SkillContext,
  signal: AbortSignal,
  material: string,
): Promise<boolean> {
  ensureNotAborted(signal);
  const bot = ctx.bot;
  const slotItem = findInventoryMaterial(bot, material);
  if (!slotItem) {
    const held = (bot as any).heldItem;
    return Boolean(held && typeof held.name === 'string' && stripNamespace(held.name) === material);
  }
  try {
    await tracked(ctx, 'equip', Promise.resolve((bot as any).equip(slotItem, 'hand')));
  } catch {
    return false;
  }
  const held = (bot as any).heldItem;
  return Boolean(held && typeof held.name === 'string' && stripNamespace(held.name) === material);
}

function completionData(
  origin: Vec3Like | null,
  material: string,
  cells: CellState[],
  placed: number,
  skipped: number,
  attempted: number,
  uncertain: number,
  worldCounts: HutWorldCounts,
  effectState: 'known' | 'unknown',
): Record<string, unknown> {
  return {
    kind: 'build_partial',
    complete: false,
    blueprint: 'hut_5x5',
    material,
    origin: origin ? { ...origin } : null,
    positions: cells.map((cell) => ({
      x: cell.x,
      y: cell.y,
      z: cell.z,
      kind: cell.kind,
      status: cell.status,
    })),
    placed,
    skipped,
    attempted,
    uncertain,
    worldCounts,
    effectState,
    retrySafe: effectState === 'known',
  };
}

export const buildShelterSkill: SkillDefinition<BuildShelterParams> = {
  id: 'build_shelter',
  title: 'Build 5x5 shelter',
  description:
    'Builds the exact hut_5x5 blueprint (43 walls, 25 roof, existing 25-block base, 27 interior air, ' +
    'doorway and windows) only when all 68 material blocks are already in the inventory.',
  paramsSchema: BUILD_SCHEMA,
  estimatedMs: 180000,
  interruptible: true,
  maxRuntimeMs: 300000,
  cleanupMs: 10000,
  preconditions(ctx: SkillContext, params?: Partial<BuildShelterParams>) {
    const parsed = parseBuildParams(params ?? {});
    if (!parsed.ok) return { ok: false, reasons: parsed.reasons };
    const reference = referencePosition(ctx, parsed.value.near);
    if (!reference) return { ok: false, reasons: [`reference ${parsed.value.near} is not available`] };
    const available = materialCounts(ctx.bot, parsed.value.material).total;
    if (available < HUT_REQUIRED_BLOCKS) {
      return {
        ok: false,
        reasons: [`need ${HUT_REQUIRED_BLOCKS} ${parsed.value.material} blocks up front (have ${available})`],
      };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx: SkillContext, params: BuildShelterParams, signal: AbortSignal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    const parsed = parseBuildParams(params);
    const emptyCounts: HutWorldCounts = {
      total: 0,
      roof: 0,
      base: 0,
      interiorAir: 0,
      doorway: 0,
      windows: 0,
    };
    if (!parsed.ok) {
      return {
        ok: false,
        reason: parsed.reasons.join('; '),
        effectState: 'known',
        retrySafe: true,
        data: completionData(null, 'oak_planks', [], 0, 0, 0, 0, emptyCounts, 'known'),
      };
    }
    const bound = parsed.value;
    const reference = referencePosition(ctx, bound.near);
    if (!reference) {
      return {
        ok: false,
        reason: `reference_unavailable:${bound.near}`,
        effectState: 'known',
        retrySafe: true,
        data: completionData(null, bound.material, [], 0, 0, 0, 0, emptyCounts, 'known'),
      };
    }
    const available = materialCounts(bot, bound.material).total;
    if (available < HUT_REQUIRED_BLOCKS) {
      return {
        ok: false,
        reason: `insufficient_material:${available}<${HUT_REQUIRED_BLOCKS}`,
        effectState: 'known',
        retrySafe: true,
        data: completionData(null, bound.material, [], 0, 0, 0, 0, emptyCounts, 'known'),
      };
    }

    const origin = findOrigin(bot, reference, bound.distance);
    if (!origin) {
      return {
        ok: false,
        reason: 'no_safe_build_site',
        effectState: 'known',
        retrySafe: true,
        data: completionData(null, bound.material, [], 0, 0, 0, 0, emptyCounts, 'known'),
      };
    }
    const clearance = footprintClearance(origin, reference);
    const planned: BlueprintBlock[] = [...wallPlacementOrder(origin), ...roofPlacementOrder(origin)];
    const cells: CellState[] = planned.map((block) => ({
      x: block.x,
      y: block.y,
      z: block.z,
      kind: block.kind,
      status: 'pending',
    }));
    let placed = 0;
    let skipped = 0;
    let attempted = 0;
    let uncertain = 0;
    let effectState: 'known' | 'unknown' = 'known';

    const finish = (reason?: string): SkillRunResult => {
      const worldCounts = verifyHut(((position: Vec3Like) => blockAt(bot, position)) as BlockReader, origin, bound.material);
      if (!reason && worldCountsComplete(worldCounts)) {
        return {
          ok: true,
          effectState: 'known',
          retrySafe: false,
          metrics: { placed, skipped, attempted, uncertain },
          data: {
            kind: 'built',
            complete: true,
            blueprint: 'hut_5x5',
            material: bound.material,
            origin,
            clearance,
            placed,
            skipped,
            attempted,
            uncertain,
            worldCounts,
          },
        };
      }
      return {
        ok: false,
        reason: reason ?? 'structure_incomplete',
        effectState,
        retrySafe: effectState === 'known',
        metrics: { placed, skipped, attempted, uncertain },
        data: completionData(origin, bound.material, cells, placed, skipped, attempted, uncertain, worldCounts, effectState),
      };
    };

    try {
      for (let index = 0; index < planned.length; index++) {
        ensureNotAborted(signal);
        const block = planned[index];
        const cell = cells[index];
        if (!block || !cell) continue;
        const target = { x: block.x, y: block.y, z: block.z };
        const existing = nameAt(bot, target);
        if (existing === bound.material) {
          skipped += 1;
          cell.status = 'skipped';
          continue;
        }
        if (existing != null && !isAirName(existing)) {
          attempted += 1;
          return finish(`cell_blocked:${target.x},${target.y},${target.z}:${existing}`);
        }
        attempted += 1;
        const referenceFace = findReference(bot, target);
        if (!referenceFace) {
          return finish(`no_placement_reference:${target.x},${target.y},${target.z}`);
        }
        const standing = pickStanding(bot, origin, target, block.kind);
        if (!standing) {
          return finish(`no_safe_standing_position:${target.x},${target.y},${target.z}`);
        }
        const pathfinder = bot.pathfinder;
        if (pathfinder && typeof pathfinder.goto === 'function') {
          ensureSafeMovements(bot);
          const goals = pathfinderGoals();
          if (!goals) {
            return finish('pathfinder_unavailable');
          }
          try {
            const goal = new goals.GoalNear(standing.x, standing.y, standing.z, 1);
            await tracked(ctx, 'goto', withTimeout(Promise.resolve(pathfinder.goto(goal)), 15000, 'build_goto'));
          } catch {
            return finish(`standing_unreachable:${target.x},${target.y},${target.z}`);
          }
          // The pathfinder goal has a tolerance; if it stopped inside the target
          // column the server refuses the placement ("the block is still air"),
          // so re-position exactly once before giving up.
          if (occupiesCell(bot, target)) {
            try {
              const GoalBlockCtor = (goals as any).GoalBlock;
              const exact = GoalBlockCtor
                ? new GoalBlockCtor(standing.x, standing.y, standing.z)
                : new goals.GoalNear(standing.x, standing.y, standing.z, 0);
              await tracked(ctx, 'goto', withTimeout(Promise.resolve(pathfinder.goto(exact)), 15000, 'build_goto_exact'));
            } catch {
              // fall through to the overlap check below
            }
            if (occupiesCell(bot, target)) {
              return finish(`standing_overlaps_target:${target.x},${target.y},${target.z}`);
            }
          }
        }
        if (!(await equipMaterial(ctx, signal, bound.material))) {
          return finish(`material_equip_failed:${target.x},${target.y},${target.z}`);
        }
        const before = materialCounts(bot, bound.material);
        let nativeError: Error | null = null;
        try {
          await tracked(
            ctx,
            'placeBlock',
            withTimeout(
              Promise.resolve(bot.placeBlock(referenceFace.block, referenceFace.face)),
              15000,
              'build_place',
            ),
          );
        } catch (err) {
          nativeError = err instanceof Error ? err : new Error(String(err));
        }
        const deadline = Date.now() + (nativeError ? 200 : 2000);
        let confirmed = false;
        // Do not give up on the first poll: the server's block update and the
        // inventory sync arrive asynchronously after placeBlock resolves, so an
        // immediate "neither world nor inventory changed yet" is not evidence of
        // failure. Keep polling until the deadline and only then report unknown.
        while (Date.now() < deadline) {
          const after = materialCounts(bot, bound.material);
          const world = nameAt(bot, target) === bound.material;
          const consumed = before.total - after.total >= 1 || before.slots - after.slots >= 1;
          if (world && consumed) {
            confirmed = true;
            break;
          }
          try {
            await sleepAbortable(25, signal);
          } catch {
            break;
          }
        }
        if (!confirmed) {
          effectState = 'unknown';
          uncertain += 1;
          const botPos = bot.entity?.position;
          const held = bot.heldItem;
          ctx.log('build_placement_unconfirmed', {
            target: { x: target.x, y: target.y, z: target.z },
            reference: referenceFace
              ? { name: referenceFace.block?.name, position: referenceFace.block?.position, face: referenceFace.face }
              : null,
            standing,
            bot: botPos ? { x: botPos.x, y: botPos.y, z: botPos.z } : null,
            held: held ? { name: held.name, count: held.count } : null,
            world: nameAt(bot, target),
            native: nativeError ? nativeError.message : null,
          });
          return finish(
            nativeError
              ? `placement_unconfirmed:${nativeError.message}`
              : 'placement_not_confirmed',
          );
        }
        placed += 1;
        cell.status = 'placed';
      }
      return finish();
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') throw err;
      const message = err instanceof Error ? err.message : String(err);
      effectState = 'unknown';
      return finish(`build_error:${message}`);
    }
  },
  cancel(ctx: SkillContext, _params: BuildShelterParams, reason: string) {
    try {
      (ctx.bot as any).pathfinder?.stop?.();
    } catch {
      // tracked native placement/equip settle independently
    }
    ctx.log('build_shelter_cancel_requested', { reason });
  },
};

export const __test = { findOrigin, siteIsClear, standingCandidates, findReference, materialCounts };
