/**
 * `give_item` and `drop_item` — conservative toss/delivery attribution
 * (spec 7.3).
 *
 * Only item entities spawned by this skill's own tosses are considered. A host
 * pickup is accepted only when the collector is the host and, without a
 * server-count support, the same entity also disappears. Delivery is capped by
 * the inventory decrease that was actually observed. Old ground items and
 * other players' pickups never count.
 */
import type { Bot } from 'mineflayer';
import { Vec3 } from 'vec3';
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import {
  canonicalItemName,
  compileParams,
  expandItemSelector,
  paramsSchema,
  registry,
  stripNamespace,
} from './params.js';
import { AbortError, ensureNotAborted, sleepAbortable, tracked, waitTicks } from './abortable.js';
import { pathfinderGoals } from './miningSupport.js';

export interface ItemTransferParams {
  item: string;
  count?: number;
  all?: boolean;
}

interface BoundTransfer {
  selector: string;
  names: Set<string>;
  count: number | null;
  all: boolean;
}

interface InventorySnapshotEntry {
  name: string;
  count: number;
  item: any;
}

interface TossRecord {
  name: string;
  itemId: number | null;
  count: number;
  origin: { x: number; y: number; z: number };
  entityIds: number[];
  failed: boolean;
  collectedByHost: boolean;
  gone: boolean;
  counted: boolean;
  delivered: number;
  rawPickupCount: number | null;
}

const TRANSFER_SCHEMA = paramsSchema(
  {
    item: { type: 'string', pattern: '^[a-z0-9_]{1,128}$' },
    count: { type: 'integer', minimum: 1, maximum: 2147483647 },
    all: { type: 'boolean', default: false },
  },
  ['item'],
);

const bindTransferParams = compileParams(TRANSFER_SCHEMA);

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

function inventoryEntries(bot: Bot, names: Set<string>): InventorySnapshotEntry[] {
  const inventory = (bot as any).inventory;
  if (!inventory || typeof inventory.items !== 'function') return [];
  const out: InventorySnapshotEntry[] = [];
  for (const item of inventory.items() ?? []) {
    if (!item || typeof item.name !== 'string') continue;
    const name = stripNamespace(item.name);
    const count = typeof item.count === 'number' ? item.count : 0;
    if (count <= 0 || !names.has(name)) continue;
    out.push({ name, count, item });
  }
  return out;
}

function totalForEntries(entries: InventorySnapshotEntry[]): number {
  return entries.reduce((sum, entry) => sum + entry.count, 0);
}

function currentTotal(bot: Bot, names: Set<string>): number {
  return totalForEntries(inventoryEntries(bot, names));
}

function parseTransferParams(
  raw: unknown,
): { ok: true; value: BoundTransfer } | { ok: false; reasons: string[] } {
  const rawObject = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const bound = bindTransferParams(rawObject);
  if (!bound.ok) return { ok: false, reasons: bound.reasons };
  const selectorRaw = bound.value.item;
  if (typeof selectorRaw !== 'string') return { ok: false, reasons: ['item is required'] };
  const expanded = expandItemSelector(selectorRaw);
  if (expanded.length === 0) {
    const canonical = canonicalItemName(selectorRaw);
    if (!canonical) return { ok: false, reasons: [`unknown item or item group: ${selectorRaw}`] };
    expanded.push(canonical);
  }
  const names = new Set(expanded.map((name) => stripNamespace(name)));
  const all = bound.value.all === true;
  const countRaw = bound.value.count;
  if (all) {
    if (countRaw !== undefined) {
      return { ok: false, reasons: ['count must be omitted when all=true'] };
    }
    return { ok: true, value: { selector: stripNamespace(selectorRaw), names, count: null, all: true } };
  }
  const count = countRaw === undefined ? 1 : countRaw;
  if (typeof count !== 'number' || !Number.isInteger(count) || count < 1 || count > 2147483647) {
    return { ok: false, reasons: ['count must be an integer in 1..2147483647'] };
  }
  return { ok: true, value: { selector: stripNamespace(selectorRaw), names, count, all: false } };
}

function hostEntity(bot: Bot, hostPlayer: string): any | null {
  const players = (bot as any).players ?? {};
  return players[hostPlayer]?.entity ?? null;
}

function hostPosition(bot: Bot, hostPlayer: string): { x: number; y: number; z: number } | null {
  const entity = hostEntity(bot, hostPlayer);
  const position = entity?.position;
  if (!position) return null;
  return { x: position.x, y: position.y, z: position.z };
}

function distance3(a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function isHostCollector(bot: Bot, hostPlayer: string, collector: any): boolean {
  if (!collector) return false;
  const self = (bot as any).entity;
  if (self && collector === self) return false;
  if (typeof collector.username === 'string' && collector.username === hostPlayer) return true;
  const host = hostEntity(bot, hostPlayer);
  if (host && collector === host) return true;
  if (host && typeof host.id === 'number' && collector.id === host.id) return true;
  return false;
}

function droppedItemInfo(entity: any): { name: string; id: number | null; count: number | null } | null {
  if (!entity || typeof entity !== 'object') return null;
  const entityName = typeof entity.name === 'string' ? entity.name : '';
  if (entityName && !['item', 'Item', 'item_stack'].includes(entityName)) return null;
  let name: string | null = null;
  let count: number | null = null;
  let id: number | null = null;
  if (typeof entity.getDroppedItem === 'function') {
    try {
      const item = entity.getDroppedItem();
      if (item && typeof item.name === 'string') {
        name = stripNamespace(item.name);
        if (typeof item.count === 'number') count = item.count;
        if (typeof item.type === 'number') id = item.type;
      }
    } catch {
      // fall through to metadata parsing
    }
  }
  const metadata = Array.isArray(entity.metadata) ? entity.metadata : [];
  if (id == null) {
    // 1.21.6 keeps the item slot at metadata index 8 (often an object with
    // `itemId` or `type`); the fake harness uses index 0 as a numeric item id.
    const candidate = metadata[8] ?? metadata[0];
    if (typeof candidate === 'number') {
      id = candidate;
    } else if (candidate && typeof candidate === 'object') {
      const slot = candidate as { itemId?: unknown; type?: unknown; itemCount?: unknown; count?: unknown };
      if (typeof slot.itemId === 'number') id = slot.itemId;
      else if (typeof slot.type === 'number') id = slot.type;
      if (count == null && typeof slot.itemCount === 'number') count = slot.itemCount;
      else if (count == null && typeof slot.count === 'number') count = slot.count;
    }
  }
  if (id != null) {
    const def = registry.items[id];
    if (def && typeof def.name === 'string') {
      name = stripNamespace(def.name);
      if (count == null && typeof def.stackSize === 'number') count = null;
    }
  }
  if (!name && typeof entity.label === 'string') name = stripNamespace(entity.label);
  if (!name || name === 'unknown') return null;
  if (registry.itemsByName[name] == null) return null;
  return { name, id, count };
}

function withinTossRegion(
  position: { x: number; y: number; z: number } | undefined,
  origin: { x: number; y: number; z: number },
): boolean {
  if (!position) return false;
  const horizontal = Math.hypot(position.x - origin.x, position.z - origin.z);
  const dy = position.y - origin.y;
  return horizontal <= 1.5 && dy >= -0.5 && dy <= 2.2;
}

function transferData(
  kind: 'delivered' | 'dropped',
  bound: BoundTransfer,
  hostPlayer: string,
  requestedCount: number,
  droppedCount: number,
  deliveredCount: number,
  items: InventorySnapshotEntry[],
  records: TossRecord[],
): Record<string, unknown> {
  const droppedItems = records
    .filter((record) => !record.failed)
    .map((record) => ({ name: record.name, count: record.count }));
  const deliveredItems = records
    .filter((record) => record.delivered > 0)
    .map((record) => ({ name: record.name, count: record.delivered }));
  const data: Record<string, unknown> = {
    kind,
    requestedCount,
    droppedCount,
    deliveredCount,
    remainingCount: Math.max(0, requestedCount - (kind === 'delivered' ? deliveredCount : droppedCount)),
    items: items.map((entry) => ({ name: entry.name, count: entry.count })),
    droppedItems,
    deliveredItems,
    selector: bound.selector,
    all: bound.all,
  };
  const distinctNames = new Set(items.map((entry) => entry.name));
  if (distinctNames.size === 1) data.item = [...distinctNames][0];
  if (kind === 'delivered') data.recipient = hostPlayer;
  return data;
}

interface TossOutcome {
  ok: boolean;
  reason?: string;
  records: TossRecord[];
  droppedCount: number;
}

async function tossStacks(
  ctx: SkillContext,
  signal: AbortSignal,
  plan: Array<{ entry: InventorySnapshotEntry; amount: number }>,
  allowedNames: Set<string>,
  hostPlayer: string,
  countMode: 'give' | 'drop',
): Promise<TossOutcome> {
  const bot = ctx.bot;
  const records: TossRecord[] = [];
  const entityToRecord = new Map<number, TossRecord>();
  const oldIds = new Set<number>();
  const entities = (bot as any).entities ?? {};
  for (const entity of Object.values(entities) as any[]) {
    if (entity && typeof entity.id === 'number') oldIds.add(entity.id);
  }
  let droppedCount = 0;

  const applyDelivery = (record: TossRecord, amount: number): void => {
    if (record.counted) return;
    record.counted = true;
    record.delivered = Math.max(0, Math.min(record.count, Math.floor(amount)));
  };

  // In Minecraft 1.21.6, `spawn_entity` (`entitySpawn`) arrives BEFORE
  // `entity_metadata` (`entityUpdate`), so `droppedItemInfo(entity)` is often
  // null at spawn time. Track newly spawned item entities until metadata
  // arrives or the host collects them right away.
  const unidentifiedSpawns = new Map<number, { entity: any; spawnPos: { x: number; y: number; z: number } | null }>();
  const pendingGoneIds = new Set<number>();
  const pendingHostCollects = new Map<number, number | null>();

  const isDroppedItemEntity = (entity: any): boolean => {
    if (!entity || typeof entity !== 'object') return false;
    const entityName = typeof entity.name === 'string' ? entity.name : '';
    return !entityName || ['item', 'Item', 'item_stack'].includes(entityName);
  };

  const bindEntityToRecord = (entityId: number, record: TossRecord): void => {
    record.entityIds.push(entityId);
    entityToRecord.set(entityId, record);
    unidentifiedSpawns.delete(entityId);
    if (pendingGoneIds.has(entityId)) {
      pendingGoneIds.delete(entityId);
      record.gone = true;
    }
    if (pendingHostCollects.has(entityId)) {
      const rawCount = pendingHostCollects.get(entityId) ?? null;
      pendingHostCollects.delete(entityId);
      record.collectedByHost = true;
      if (rawCount != null) {
        record.rawPickupCount = rawCount;
        applyDelivery(record, rawCount);
      } else if (record.gone) {
        applyDelivery(record, record.count);
      }
    }
  };

  const tryMatchEntity = (
    entity: any,
    fallbackPos?: { x: number; y: number; z: number } | null,
  ): TossRecord | null => {
    if (!entity || typeof entity.id !== 'number') return null;
    const existing = entityToRecord.get(entity.id);
    if (existing) return existing;
    const info = droppedItemInfo(entity);
    if (!info || !allowedNames.has(info.name)) return null;
    const pos = fallbackPos ?? entity.position;
    const record = records.find(
      (candidate) =>
        candidate.name === info.name &&
        candidate.entityIds.length === 0 &&
        !candidate.failed &&
        (candidate.itemId == null || info.id == null || candidate.itemId === info.id) &&
        withinTossRegion(pos, candidate.origin),
    );
    if (!record) return null;
    bindEntityToRecord(entity.id, record);
    return record;
  };

  const tryMatchUnidentifiedOnHostCollect = (entityId: number): TossRecord | null => {
    const trackedSpawn = unidentifiedSpawns.get(entityId);
    if (!trackedSpawn) return null;
    const byMeta = tryMatchEntity(trackedSpawn.entity, trackedSpawn.spawnPos);
    if (byMeta) return byMeta;
    // Host picked up the item before entity_metadata arrived: match the first
    // still-unmatched toss record whose origin is within the toss region.
    const pos = trackedSpawn.spawnPos ?? trackedSpawn.entity?.position;
    const record = records.find(
      (candidate) =>
        candidate.entityIds.length === 0 &&
        !candidate.failed &&
        withinTossRegion(pos, candidate.origin),
    );
    if (!record) return null;
    bindEntityToRecord(entityId, record);
    return record;
  };

  const onSpawn = (entity: any): void => {
    if (!entity || typeof entity.id !== 'number') return;
    if (oldIds.has(entity.id)) return;
    if (!isDroppedItemEntity(entity)) return;
    if (tryMatchEntity(entity)) return;
    const pos = entity.position
      ? { x: entity.position.x, y: entity.position.y, z: entity.position.z }
      : null;
    unidentifiedSpawns.set(entity.id, { entity, spawnPos: pos });
  };

  const onUpdate = (entity: any): void => {
    if (!entity || typeof entity.id !== 'number') return;
    if (oldIds.has(entity.id) || entityToRecord.has(entity.id)) return;
    const trackedSpawn = unidentifiedSpawns.get(entity.id);
    if (!trackedSpawn) return;
    tryMatchEntity(entity, trackedSpawn.spawnPos);
  };

  const onCollect = (collector: any, collected: any): void => {
    if (!collected || typeof collected.id !== 'number') return;
    if (!isHostCollector(bot, hostPlayer, collector)) return;
    let record = entityToRecord.get(collected.id);
    if (!record) {
      record = tryMatchEntity(collected) ?? tryMatchUnidentifiedOnHostCollect(collected.id) ?? undefined;
    }
    if (!record) {
      if (!oldIds.has(collected.id) && isDroppedItemEntity(collected)) {
        pendingHostCollects.set(collected.id, null);
      }
      return;
    }
    record.collectedByHost = true;
    if (record.rawPickupCount == null) {
      // Without a server count the full stack needs both events; if the
      // entity disappeared first this is the second half of the proof.
      if (record.gone) applyDelivery(record, record.count);
      return;
    }
    applyDelivery(record, record.rawPickupCount);
  };

  const onGone = (entity: any): void => {
    if (!entity || typeof entity.id !== 'number') return;
    const record = entityToRecord.get(entity.id);
    if (!record) {
      if (unidentifiedSpawns.has(entity.id) || pendingHostCollects.has(entity.id)) {
        pendingGoneIds.add(entity.id);
      }
      return;
    }
    record.gone = true;
    if (!record.collectedByHost) return;
    applyDelivery(record, record.rawPickupCount ?? record.count);
  };

  // Raw `collect` packets carry pickupItemCount on 1.21.6; mineflayer's public
  // playerCollect event does not. Keep both so the server count is preferred.
  const client = (bot as any)._client;
  const onRawCollect = (packet: any): void => {
    if (!packet || typeof packet !== 'object') return;
    const collectedId = packet.collectedEntityId;
    if (typeof collectedId !== 'number') return;
    const collectorId = packet.collectorEntityId;
    const host = hostEntity(bot, hostPlayer);
    const hostId = host && typeof host.id === 'number' ? host.id : null;
    if (hostId == null || collectorId !== hostId) return;
    let record = entityToRecord.get(collectedId);
    if (!record) {
      const ent = (bot as any).entities?.[collectedId];
      record = (ent ? tryMatchEntity(ent) : null) ?? tryMatchUnidentifiedOnHostCollect(collectedId) ?? undefined;
    }
    if (!record) {
      if (!oldIds.has(collectedId)) {
        const rawCount = typeof packet.pickupItemCount === 'number' ? packet.pickupItemCount : null;
        pendingHostCollects.set(collectedId, rawCount);
      }
      return;
    }
    const count = typeof packet.pickupItemCount === 'number' ? packet.pickupItemCount : record.count;
    record.rawPickupCount = count;
    record.collectedByHost = true;
    applyDelivery(record, count);
  };

  (bot as any).on('entitySpawn', onSpawn);
  (bot as any).on('entityUpdate', onUpdate);
  (bot as any).on('playerCollect', onCollect);
  (bot as any).on('entityGone', onGone);
  if (client && typeof client.on === 'function') client.on('collect', onRawCollect);

  try {
    for (const { entry, amount } of plan) {
      ensureNotAborted(signal);
      const origin = (bot as any).entity?.position;
      if (!origin) {
        return { ok: false, reason: 'bot_position_unavailable', records, droppedCount };
      }
      const record: TossRecord = {
        name: entry.name,
        itemId: typeof entry.item.type === 'number' ? entry.item.type : null,
        count: amount,
        origin: { x: origin.x, y: origin.y, z: origin.z },
        entityIds: [],
        failed: false,
        collectedByHost: false,
        gone: false,
        counted: false,
        delivered: 0,
        rawPickupCount: null,
      };
      records.push(record);
      try {
        await tracked(
          ctx,
          'toss',
          withTimeout(
            Promise.resolve(
              (bot as any).toss(entry.item.type, entry.item.metadata ?? null, amount),
            ),
            8000,
            'toss',
          ),
        );
      } catch (err) {
        record.failed = true;
        const message = err instanceof Error ? err.message : String(err);
        return { ok: false, reason: message.includes('timeout') ? 'toss_timeout' : `toss_failed:${message}`, records, droppedCount };
      }
      droppedCount += amount;
    }

    if (countMode === 'give') {
      const settleDeadline = Date.now() + 5000;
      while (Date.now() < settleDeadline) {
        const pending = records.some((record) => {
          if (record.failed) return false;
          if (record.counted) return false;
          if (record.gone) return false;
          if (record.entityIds.length === 0) return true;
          return record.entityIds.some((id) => (bot as any).entities?.[id] != null);
        });
        if (!pending) break;
        if (signal.aborted) break;
        try {
          await sleepAbortable(25, signal);
        } catch {
          break;
        }
      }
    }
    return { ok: true, records, droppedCount };
  } finally {
    (bot as any).removeListener('entitySpawn', onSpawn);
    (bot as any).removeListener('entityUpdate', onUpdate);
    (bot as any).removeListener('playerCollect', onCollect);
    (bot as any).removeListener('entityGone', onGone);
    if (client && typeof client.removeListener === 'function') client.removeListener('collect', onRawCollect);
  }
}

/** Waits (<=timeoutMs) for the matching inventory total to fall below `before`. */
async function waitForDecrease(
  bot: Bot,
  names: Set<string>,
  before: number,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<number> {
  const deadline = Date.now() + timeoutMs;
  let total = currentTotal(bot, names);
  while (total >= before && Date.now() < deadline) {
    if (signal.aborted) break;
    try {
      await sleepAbortable(25, signal);
    } catch {
      break;
    }
    total = currentTotal(bot, names);
  }
  return total;
}

function buildTossPlan(
  entries: InventorySnapshotEntry[],
  requested: number,
): Array<{ entry: InventorySnapshotEntry; amount: number }> {
  const plan: Array<{ entry: InventorySnapshotEntry; amount: number }> = [];
  let remaining = requested;
  for (const entry of entries) {
    if (remaining <= 0) break;
    const amount = Math.min(entry.count, remaining);
    if (amount <= 0) continue;
    plan.push({ entry, amount });
    remaining -= amount;
  }
  return plan;
}

async function navigateToHost(
  ctx: SkillContext,
  signal: AbortSignal,
  hostPlayer: string,
): Promise<{ ok: boolean; reason?: string; position?: { x: number; y: number; z: number } }> {
  const bot: any = ctx.bot;
  const first = hostPosition(bot, hostPlayer);
  if (!first) return { ok: false, reason: 'host_unavailable' };
  let position = first;
  const self = bot.entity?.position;
  if (self && distance3(self, position) > 2) {
    const pathfinder = bot.pathfinder;
    if (!pathfinder || typeof pathfinder.goto !== 'function') {
      return { ok: false, reason: 'pathfinder_unavailable' };
    }
    ensureNotAborted(signal);
    const goals = pathfinderGoals();
    if (!goals) return { ok: false, reason: 'pathfinder_unavailable' };
    const goal = new goals.GoalNear(position.x, position.y, position.z, 2);
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        await tracked(ctx, 'goto', withTimeout(Promise.resolve(pathfinder.goto(goal)), 20000, 'host_goto'));
        break;
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (attempt === 0 && /Path was stopped/i.test(message) && !signal.aborted) {
          // A preceding skill (e.g. craft_item) may have called pathfinder.stop()
          // 1ms earlier; wait one physics tick and retry cleanly once.
          try {
            pathfinder.setGoal?.(null);
          } catch {}
          await sleepAbortable(100, signal);
          continue;
        }
        return { ok: false, reason: `host_goto_failed:${message}` };
      }
    }
  }
  // Re-read the host after navigation; grid centres are not a real stop point.
  const actual = hostPosition(bot, hostPlayer);
  if (!actual) return { ok: false, reason: 'host_unavailable' };
  position = actual;
  const me = bot.entity?.position;
  if (me && distance3(me, position) > 2.6) {
    return { ok: false, reason: 'host_too_far', position };
  }
  return { ok: true, position };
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

async function runGive(
  ctx: SkillContext,
  params: ItemTransferParams,
  signal: AbortSignal,
): Promise<SkillRunResult> {
  const bound = parseTransferParams(params);
  const bot = ctx.bot;
  const hostPlayer = ctx.hostPlayer;
  const emptyData = { kind: 'delivered', requestedCount: 0, droppedCount: 0, deliveredCount: 0, remainingCount: 0 };
  if (!bound.ok) return failure(bound.reasons.join('; '), { ...emptyData, effectState: 'known' });
  const parsed = bound.value;
  const host = hostEntity(bot, hostPlayer);
  if (!host) return failure('host_unavailable', emptyData);

  const navigation = await navigateToHost(ctx, signal, hostPlayer);
  if (!navigation.ok) return failure(navigation.reason ?? 'host_unavailable', emptyData);
  const position = navigation.position;
  if (!position) return failure('host_unavailable', emptyData);

  // lookAt needs a Vec3 (it calls point.minus); a plain object throws.
  const lookTarget = new Vec3(position.x, position.y + 1.6, position.z);
  try {
    await tracked(ctx, 'lookAt', Promise.resolve((bot as any).lookAt(lookTarget, true)));
    await waitTicks(ctx, bot as any, 2);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return failure(`look_at_failed:${message}`, emptyData);
  }
  ensureNotAborted(signal);

  const entries = inventoryEntries(bot, parsed.names);
  const available = totalForEntries(entries);
  const requestedCount = parsed.all ? available : Math.min(parsed.count ?? 1, 2147483647);
  if (requestedCount <= 0 || available <= 0) {
    return failure('no_items', {
      ...emptyData,
      requestedCount: 0,
      items: entries.map((entry) => ({ name: entry.name, count: entry.count })),
    });
  }
  if (available < requestedCount) {
    return failure('insufficient_items', {
      ...emptyData,
      requestedCount,
      remainingCount: requestedCount,
      available,
      items: entries.map((entry) => ({ name: entry.name, count: entry.count })),
    });
  }
  const before = available;
  const plan = buildTossPlan(entries, requestedCount);
  const outcome = await tossStacks(ctx, signal, plan, parsed.names, hostPlayer, 'give');
  const after = outcome.ok ? await waitForDecrease(bot, parsed.names, before, 5000, signal) : before;
  const confirmedDecrease = Math.max(0, before - after);
  const droppedCount = Math.min(outcome.droppedCount, confirmedDecrease);
  const attributed = outcome.records.reduce((sum, record) => sum + record.delivered, 0);
  const deliveredCount = Math.min(attributed, confirmedDecrease);
  const data = transferData(
    'delivered',
    parsed,
    hostPlayer,
    requestedCount,
    droppedCount,
    deliveredCount,
    entries,
    outcome.records,
  );
  if (signal.aborted) throw new AbortError('task aborted');
  if (!outcome.ok) {
    return failure(outcome.reason ?? 'toss_failed', { ...data, effectState: 'unknown' }, {
      effectState: 'unknown',
      retrySafe: false,
    });
  }
  if (deliveredCount <= 0) {
    return failure('delivery_unconfirmed', { ...data, effectState: 'unknown' }, {
      effectState: 'unknown',
      retrySafe: false,
    });
  }
  const result: SkillRunResult = {
    ok: true,
    effectState: 'known',
    retrySafe: false,
    metrics: { requested: requestedCount, dropped: droppedCount, delivered: deliveredCount },
    data,
  };
  if (deliveredCount < requestedCount) result.reason = 'partial_delivery';
  return result;
}

async function runDrop(
  ctx: SkillContext,
  params: ItemTransferParams,
  signal: AbortSignal,
): Promise<SkillRunResult> {
  const bound = parseTransferParams(params);
  const bot = ctx.bot;
  const emptyData = { kind: 'dropped', requestedCount: 0, droppedCount: 0, deliveredCount: 0, remainingCount: 0 };
  if (!bound.ok) return failure(bound.reasons.join('; '), emptyData);
  const parsed = bound.value;
  ensureNotAborted(signal);
  const entries = inventoryEntries(bot, parsed.names);
  const available = totalForEntries(entries);
  const requestedCount = parsed.all ? available : Math.min(parsed.count ?? 1, 2147483647);
  if (requestedCount <= 0 || available <= 0) {
    return failure('no_items', {
      ...emptyData,
      requestedCount: 0,
      items: entries.map((entry) => ({ name: entry.name, count: entry.count })),
    });
  }
  if (available < requestedCount) {
    return failure('insufficient_items', {
      ...emptyData,
      requestedCount,
      available,
      remainingCount: requestedCount,
      items: entries.map((entry) => ({ name: entry.name, count: entry.count })),
    });
  }
  const before = available;
  const plan = buildTossPlan(entries, requestedCount);
  // drop_item never waits for (or claims) a host pickup.
  const outcome = await tossStacks(ctx, signal, plan, parsed.names, ctx.hostPlayer, 'drop');
  const after = outcome.ok ? await waitForDecrease(bot, parsed.names, before, 5000, signal) : before;
  const confirmedDecrease = Math.max(0, before - after);
  const droppedCount = Math.min(outcome.droppedCount, confirmedDecrease);
  const data = transferData('dropped', parsed, ctx.hostPlayer, requestedCount, droppedCount, 0, entries, outcome.records);
  if (signal.aborted) throw new AbortError('task aborted');
  if (!outcome.ok) {
    return failure(outcome.reason ?? 'toss_failed', { ...data, effectState: 'unknown' }, {
      effectState: 'unknown',
      retrySafe: false,
    });
  }
  if (droppedCount <= 0) {
    return failure('drop_unconfirmed', { ...data, effectState: 'unknown' }, {
      effectState: 'unknown',
      retrySafe: false,
    });
  }
  return {
    ok: true,
    effectState: 'known',
    retrySafe: false,
    metrics: { requested: requestedCount, dropped: droppedCount },
    data,
  };
}

function transferPreconditions(raw: unknown): { ok: boolean; reasons: string[] } {
  const parsed = parseTransferParams(raw);
  if (!parsed.ok) return { ok: false, reasons: parsed.reasons };
  return { ok: true, reasons: [] };
}

export const giveItemSkill: SkillDefinition<ItemTransferParams> = {
  id: 'give_item',
  title: 'Give item to host',
  description:
    'Navigates to the host, faces them, tosses the requested stacks once and reports only deliveries ' +
    'confirmed by a new item entity from this toss, a host pickup and an inventory decrease.',
  paramsSchema: TRANSFER_SCHEMA,
  estimatedMs: 12000,
  interruptible: true,
  maxRuntimeMs: 120000,
  cleanupMs: 250,
  preconditions(ctx: SkillContext, params?: Partial<ItemTransferParams>) {
    const parsed = transferPreconditions(params ?? {});
    if (!parsed.ok) return parsed;
    if (!hostEntity(ctx.bot, ctx.hostPlayer)) {
      return { ok: false, reasons: [`host ${ctx.hostPlayer} is not present`] };
    }
    return { ok: true, reasons: [] };
  },
  run(ctx: SkillContext, params: ItemTransferParams, signal: AbortSignal): Promise<SkillRunResult> {
    return runGive(ctx, params, signal);
  },
  cancel(ctx: SkillContext, _params: ItemTransferParams, reason: string) {
    try {
      (ctx.bot as any).pathfinder?.stop?.();
    } catch {
      // stop is best effort; the native toss/equip promises stay tracked
    }
    ctx.log('give_item_cancel_requested', { reason });
  },
};

export const dropItemSkill: SkillDefinition<ItemTransferParams> = {
  id: 'drop_item',
  title: 'Drop item',
  description:
    'Tosses the requested stacks once and succeeds only when the toss settles and the inventory ' +
    'actually decreases. It never claims that the host picked the items up.',
  paramsSchema: TRANSFER_SCHEMA,
  estimatedMs: 6000,
  interruptible: true,
  maxRuntimeMs: 120000,
  cleanupMs: 250,
  preconditions(_ctx: SkillContext, params?: Partial<ItemTransferParams>) {
    return transferPreconditions(params ?? {});
  },
  run(ctx: SkillContext, params: ItemTransferParams, signal: AbortSignal): Promise<SkillRunResult> {
    return runDrop(ctx, params, signal);
  },
  cancel(ctx: SkillContext, _params: ItemTransferParams, reason: string) {
    ctx.log('drop_item_cancel_requested', { reason });
  },
};

export const __test = {
  droppedItemInfo,
  withinTossRegion,
  parseTransferParams,
};
