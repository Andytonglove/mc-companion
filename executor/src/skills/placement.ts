/**
 * `place_block` — the only placeable block is a crafting table (spec 7.5).
 *
 * `distance` is the maximum horizontal range from the reference point (host or
 * bot) — the opposite of build_shelter's minimum clearance. An existing table
 * nearby is a successful no-op (`created=false`, `count=0`), a new table needs
 * both the world block and the inventory decrease.
 */
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import { compileParams, integerSchema, paramsSchema } from './params.js';
import { ensureNotAborted } from './abortable.js';
import { countItem, countMap } from './craftingSupport.js';
import {
  choosePlacementTarget,
  ensureTableMaterial,
  findCraftingTables,
  placeTableAt,
  type PlacementTarget,
} from './craftingTable.js';

export interface PlaceBlockParams {
  block: string;
  near: 'host' | 'bot';
  distance: number;
}

const PLACE_SCHEMA = paramsSchema(
  {
    block: { type: 'string', enum: ['crafting_table'], default: 'crafting_table' },
    near: { type: 'string', enum: ['host', 'bot'], default: 'host' },
    distance: integerSchema(1, 6, 3),
  },
  [],
);

const bindPlaceParams = compileParams(PLACE_SCHEMA);

interface BoundPlace {
  block: 'crafting_table';
  near: 'host' | 'bot';
  distance: number;
}

function parsePlaceParams(raw: unknown): { ok: true; value: BoundPlace } | { ok: false; reasons: string[] } {
  const bound = bindPlaceParams(raw ?? {});
  if (!bound.ok) return { ok: false, reasons: bound.reasons };
  const block = bound.value.block;
  if (block !== 'crafting_table') {
    return { ok: false, reasons: ['only crafting_table may be placed'] };
  }
  const near = bound.value.near;
  if (near !== 'host' && near !== 'bot') return { ok: false, reasons: ['near must be host or bot'] };
  const distance = typeof bound.value.distance === 'number' ? bound.value.distance : 3;
  if (!Number.isInteger(distance) || distance < 1 || distance > 6) {
    return { ok: false, reasons: ['distance must be an integer in 1..6'] };
  }
  return { ok: true, value: { block: 'crafting_table', near, distance } };
}

function referencePosition(ctx: SkillContext, near: 'host' | 'bot'): { x: number; y: number; z: number } | null {
  if (near === 'host') {
    const entity = (ctx.bot as any).players?.[ctx.hostPlayer]?.entity;
    if (!entity?.position) return null;
    return { x: entity.position.x, y: entity.position.y, z: entity.position.z };
  }
  const position = (ctx.bot as any).entity?.position;
  if (!position) return null;
  return { x: position.x, y: position.y, z: position.z };
}

function distance3(a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function findReusableTable(
  ctx: SkillContext,
  reference: { x: number; y: number; z: number },
  distance: number,
): { x: number; y: number; z: number } | null {
  const candidates = findCraftingTables(ctx.bot, Math.max(6, Math.ceil(distance)));
  for (const candidate of candidates) {
    const horizontal = Math.hypot(
      candidate.position.x - reference.x,
      candidate.position.z - reference.z,
    );
    if (horizontal <= distance) {
      return { x: candidate.position.x, y: candidate.position.y, z: candidate.position.z };
    }
  }
  return null;
}

function tableMaterialAvailable(ctx: SkillContext): boolean {
  const bot = ctx.bot;
  if (countItem(bot, 'crafting_table') > 0) return true;
  const counts = countMap(bot);
  let planks = 0;
  for (const [name, count] of counts) {
    if (name.endsWith('_planks')) planks += count;
  }
  if (planks >= 4) return true;
  for (const name of counts.keys()) {
    if (/(_log|_wood|_stem|_hyphae)$/.test(name)) return true;
  }
  return false;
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

export const placeBlockSkill: SkillDefinition<PlaceBlockParams> = {
  id: 'place_block',
  title: 'Place crafting table',
  description:
    'Places a crafting table safely within range of the host or bot. An existing nearby table is a ' +
    'successful no-op; a new one needs both the world block and the inventory decrease.',
  paramsSchema: PLACE_SCHEMA,
  estimatedMs: 5000,
  interruptible: true,
  maxRuntimeMs: 90000,
  cleanupMs: 10000,
  preconditions(ctx: SkillContext, params?: Partial<PlaceBlockParams>) {
    const parsed = parsePlaceParams(params ?? {});
    if (!parsed.ok) return { ok: false, reasons: parsed.reasons };
    const reference = referencePosition(ctx, parsed.value.near);
    if (!reference) {
      return { ok: false, reasons: [`reference ${parsed.value.near} is not available`] };
    }
    if (findReusableTable(ctx, reference, parsed.value.distance)) {
      return { ok: true, reasons: [] };
    }
    if (!tableMaterialAvailable(ctx)) {
      return { ok: false, reasons: ['no crafting_table item, planks or logs available'] };
    }
    return { ok: true, reasons: [] };
  },
  async run(ctx: SkillContext, params: PlaceBlockParams, signal: AbortSignal): Promise<SkillRunResult> {
    const parsed = parsePlaceParams(params);
    if (!parsed.ok) {
      return failure(parsed.reasons.join('; '), {
        kind: 'placed',
        created: false,
        block: 'crafting_table',
        position: null,
        count: 0,
      });
    }
    const bound = parsed.value;
    const reference = referencePosition(ctx, bound.near);
    if (!reference) return failure(`reference_unavailable:${bound.near}`, {
      kind: 'placed',
      created: false,
      block: bound.block,
      position: null,
      count: 0,
    });

    const existing = findReusableTable(ctx, reference, bound.distance);
    if (existing) {
      return {
        ok: true,
        effectState: 'known',
        retrySafe: true,
        data: {
          kind: 'placed',
          created: false,
          block: bound.block,
          position: { ...existing },
          count: 0,
          reused: true,
        },
      };
    }

    const target: PlacementTarget | null = choosePlacementTarget(ctx.bot, reference, bound.distance);
    if (!target) {
      return failure('no_safe_placement_target', {
        kind: 'placed',
        created: false,
        block: bound.block,
        position: null,
        count: 0,
        reference,
      });
    }

    ensureNotAborted(signal);
    const material = await ensureTableMaterial(ctx, signal);
    if (!material.ok) {
      return failure(material.reason ?? 'missing_material', {
        kind: 'placed',
        created: false,
        block: bound.block,
        position: null,
        count: 0,
        shortages: material.shortages ?? [],
      });
    }
    ensureNotAborted(signal);

    const placed = await placeTableAt(ctx, signal, target);
    if (!placed.ok) {
      const retrySafe =
        placed.effectState === 'known' &&
        (placed.reason?.startsWith('target_') === true ||
          placed.reason === 'missing_material' ||
          placed.reason?.startsWith('equip_failed') === true);
      return failure(placed.reason ?? 'placement_failed', {
        kind: 'placed',
        created: false,
        block: bound.block,
        position: null,
        count: 0,
        effectState: placed.effectState,
      }, { effectState: placed.effectState, retrySafe });
    }
    return {
      ok: true,
      effectState: 'known',
      retrySafe: false,
      data: {
        kind: 'placed',
        created: true,
        block: bound.block,
        position: placed.position
          ? { x: placed.position.x, y: placed.position.y, z: placed.position.z }
          : null,
        count: 1,
      },
    };
  },
  cancel(ctx: SkillContext, _params: PlaceBlockParams, reason: string) {
    try {
      (ctx.bot as any).pathfinder?.stop?.();
    } catch {
      // best effort; tracked native placement/equip keep their own settlement
    }
    ctx.log('place_block_cancel_requested', { reason });
  },
};

export const __test = { parsePlaceParams, distance3 };
