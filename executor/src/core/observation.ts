/**
 * Structured observation snapshot (AGENT_REPRODUCTION_SPEC.md section 4.3).
 *
 * The snapshot is factual data, never authority: chat lines may be recorded for
 * context but a speaker name in `chat` does not grant command rights (see
 * `core/chatRouter.ts`).
 *
 * Optional fields degrade to `null`/absent and are logged instead of throwing.
 * In particular `onFire` stays `null` when the underlying entity flag cannot be
 * read; unknown must never be folded into `false` (1.21.6 limitation).
 */
import minecraftData from 'minecraft-data';
import type { Bot } from 'mineflayer';
import type { HostTracker } from './hostTracker.js';
import { readWorldSnapshot } from './hostTracker.js';
import type {
  ChatLine,
  CurrentTaskSnapshot,
  EntityCategory,
  EquipmentSlot,
  HostSnapshot,
  InventoryStack,
  Observation,
  ObservedEntity,
  Vec3Like,
} from './types.js';

const FALLBACK_REGISTRY: any = minecraftData('1.21.6');

export interface BuildObservationOptions {
  hostPlayer: string;
  sessionId: () => string;
  chat?: ChatHistory;
  currentTask?: () => CurrentTaskSnapshot | null;
  hostTracker?: HostTracker;
  now?: () => number;
  entityRadius?: number;
  maxEntities?: number;
  log?: (message: string, extra?: Record<string, unknown>) => void;
}

export const DEFAULT_CHAT_LIMIT = 50;
export const DEFAULT_ENTITY_RADIUS = 16;
export const DEFAULT_MAX_ENTITIES = 24;
export const OBSERVATION_CHAT_LINES = 20;

/** Bounded ring buffer of chat lines, newest last. */
export class ChatHistory {
  private readonly limit: number;
  private lines: ChatLine[] = [];

  constructor(limit: number = DEFAULT_CHAT_LIMIT) {
    this.limit = Number.isFinite(limit) ? Math.max(0, Math.floor(limit)) : DEFAULT_CHAT_LIMIT;
  }

  push(username: string, message: string, ts: number = Date.now()): void {
    if (this.limit <= 0) return;
    const name = typeof username === 'string' ? username.trim() : '';
    const text = typeof message === 'string' ? message.trim() : '';
    if (!name || !text) return;
    this.lines.push({ ts: Number.isFinite(ts) ? ts : Date.now(), username: name, message: text });
    while (this.lines.length > this.limit) this.lines.shift();
  }

  recent(limit: number = this.limit): ChatLine[] {
    const n = Number.isFinite(limit) ? Math.max(0, Math.floor(limit)) : this.limit;
    if (n <= 0) return [];
    return this.lines.slice(Math.max(0, this.lines.length - n)).map((line) => ({ ...line }));
  }

  clear(): void {
    this.lines = [];
  }

  size(): number {
    return this.lines.length;
  }
}

function num(value: unknown, fallback: number, label: string, log?: BuildObservationOptions['log']): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  log?.(`observation: ${label} unreadable, degraded`, { value: String(value) });
  return fallback;
}

function vec(value: unknown, fallback: Vec3Like, label: string, log?: BuildObservationOptions['log']): Vec3Like {
  const v = value as Vec3Like | undefined;
  if (v && typeof v.x === 'number' && typeof v.y === 'number' && typeof v.z === 'number') {
    if (Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z)) {
      return { x: v.x, y: v.y, z: v.z };
    }
  }
  log?.(`observation: ${label} unreadable, degraded`, {});
  return { ...fallback };
}

function distance3(a: Vec3Like, b: Vec3Like): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function bareName(item: { name?: unknown } | null | undefined): string | null {
  if (!item || typeof item.name !== 'string' || item.name.length === 0) return null;
  return item.name.startsWith('minecraft:') ? item.name.slice('minecraft:'.length) : item.name;
}

function registryOf(bot: Bot): any {
  const reg = (bot as any).registry;
  return reg && reg.entitiesByName ? reg : FALLBACK_REGISTRY;
}

function categorizeEntity(bot: Bot, entity: any): EntityCategory {
  if (!entity) return 'unknown';
  if (typeof entity.username === 'string' && entity.username.length > 0) return 'player';
  const type = typeof entity.type === 'string' ? entity.type.toLowerCase() : '';
  const name = typeof entity.name === 'string' ? entity.name.toLowerCase() : '';
  if (type === 'player' || name === 'player') return 'player';
  const def = registryOf(bot).entitiesByName?.[name];
  const declared = typeof def?.type === 'string' ? def.type.toLowerCase() : '';
  if (declared === 'hostile') return 'hostile';
  if (declared === 'passive' || declared === 'animal' || declared === 'ambient' || declared === 'water_creature' || declared === 'water_mob') {
    return 'passive';
  }
  // Keep the raw unfiltered `type` in the entity entry; only aggregate the
  // coarse category. 'mob' without registry evidence is genuinely unknown.
  return 'unknown';
}

/** Reads the entity "on fire" flag, or null when nothing readable exists. */
function readOnFire(bot: Bot, log?: BuildObservationOptions['log']): boolean | null {
  const entity = (bot as any).entity;
  if (!entity) {
    log?.('observation: onFire unreadable (no bot.entity)');
    return null;
  }
  if (typeof entity.onFire === 'boolean') return entity.onFire;
  const metadata = entity.metadata;
  if (Array.isArray(metadata)) {
    // Entities 1.21.6 entity_flags is metadata index 0; onFire is bit 0x01.
    const flags = metadata[0];
    if (typeof flags === 'number' && Number.isFinite(flags)) return (flags & 0x01) !== 0;
  } else if (metadata && typeof metadata === 'object') {
    const flags = (metadata as Record<string, unknown>)['shared_flags'] ?? (metadata as Record<string, unknown>)['0'];
    if (typeof flags === 'number' && Number.isFinite(flags)) return (flags & 0x01) !== 0;
  }
  log?.('observation: onFire unknown (entity flag unreadable); keeping null');
  return null;
}

function readEquipment(bot: Bot, log?: BuildObservationOptions['log']): Record<EquipmentSlot, string | null> {
  const out: Record<EquipmentSlot, string | null> = {
    hand: null,
    'off-hand': null,
    head: null,
    torso: null,
    legs: null,
    feet: null,
  };
  try {
    const slots: any[] | undefined = (bot as any).inventory?.slots;
    const equipment: any[] | undefined = (bot as any).entity?.equipment;
    out['off-hand'] = bareName(slots?.[45]);
    out.head = bareName(slots?.[5]) ?? bareName(equipment?.[5]);
    out.torso = bareName(slots?.[6]) ?? bareName(equipment?.[6]);
    out.legs = bareName(slots?.[7]) ?? bareName(equipment?.[7]);
    out.feet = bareName(slots?.[8]) ?? bareName(equipment?.[8]);
    // Mineflayer sets heldItem when the server confirms the selected hotbar
    // slot; fall back to the hotbar slot index when it is unavailable.
    const quickBarSlot = typeof (bot as any).quickBarSlot === 'number' ? (bot as any).quickBarSlot : 0;
    out.hand = bareName((bot as any).heldItem) ?? bareName(slots?.[36 + quickBarSlot]) ?? bareName(equipment?.[0]);
  } catch (err) {
    log?.('observation: equipment unreadable, degraded', { error: err instanceof Error ? err.message : String(err) });
  }
  return out;
}

function readInventory(bot: Bot, log?: BuildObservationOptions['log']): InventoryStack[] {
  try {
    const items: any[] = (bot as any).inventory?.items?.() ?? [];
    const stacks: InventoryStack[] = [];
    for (const item of items) {
      const name = bareName(item);
      if (!name) continue;
      const count = typeof item.count === 'number' && Number.isFinite(item.count) ? item.count : 0;
      const stack: InventoryStack = { name, count };
      if (typeof item.slot === 'number') stack.slot = item.slot;
      stacks.push(stack);
    }
    // One entry per stack (duplicates allowed), highest count first.
    stacks.sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
    return stacks;
  } catch (err) {
    log?.('observation: inventory unreadable, degraded', { error: err instanceof Error ? err.message : String(err) });
    return [];
  }
}

function readEntities(
  bot: Bot,
  position: Vec3Like,
  radius: number,
  maxEntities: number,
  log?: BuildObservationOptions['log'],
): ObservedEntity[] {
  try {
    const entities: Record<string, any> = (bot as any).entities ?? {};
    const selfId = (bot as any).entity?.id;
    const out: ObservedEntity[] = [];
    for (const raw of Object.values(entities)) {
      const entity = raw as any;
      if (!entity || entity.id === selfId) continue;
      if (entity.isValid === false) continue;
      const pos = entity.position;
      if (!pos || typeof pos.x !== 'number' || typeof pos.y !== 'number' || typeof pos.z !== 'number') continue;
      const entityPos: Vec3Like = { x: pos.x, y: pos.y, z: pos.z };
      const d = distance3(position, entityPos);
      if (!Number.isFinite(d) || d > radius) continue;
      const name = typeof entity.name === 'string' && entity.name.length > 0 ? entity.name : 'unknown';
      const type = typeof entity.type === 'string' ? entity.type : 'unknown';
      const observed: ObservedEntity = {
        id: typeof entity.id === 'number' ? entity.id : -1,
        name,
        type,
        category: categorizeEntity(bot, entity),
        position: entityPos,
        distance: d,
      };
      if (typeof entity.username === 'string' && entity.username.length > 0) observed.username = entity.username;
      if (name === 'item' || type === 'object') {
        try {
          const drop = typeof entity.getDroppedItem === 'function' ? entity.getDroppedItem() : null;
          const dropName = bareName(drop);
          if (dropName) {
            const dropCount = typeof drop?.count === 'number' && Number.isFinite(drop.count) && drop.count > 0 ? Math.floor(drop.count) : 1;
            observed.droppedItem = { name: dropName, count: dropCount };
          }
        } catch {
          // ignore unreadable item metadata
        }
      }
      out.push(observed);
    }
    out.sort((a, b) => a.distance - b.distance || a.id - b.id);
    return out.slice(0, maxEntities);
  } catch (err) {
    log?.('observation: entities unreadable, degraded', { error: err instanceof Error ? err.message : String(err) });
    return [];
  }
}

function readHost(bot: Bot, hostPlayer: string, position: Vec3Like, log?: BuildObservationOptions['log']): HostSnapshot | null {
  if (!hostPlayer) return null;
  try {
    const players: Record<string, any> = (bot as any).players ?? {};
    const player = players[hostPlayer];
    if (!player) return null;
    const entity = player.entity;
    if (!entity?.position) return { username: hostPlayer, present: false };
    const hostPos = vec(entity.position, position, 'host.position', log);
    const distance = distance3(position, hostPos);
    return {
      username: hostPlayer,
      present: true,
      position: hostPos,
      distance: Number.isFinite(distance) ? distance : undefined,
    };
  } catch (err) {
    log?.('observation: host unreadable, degraded', { error: err instanceof Error ? err.message : String(err) });
    return null;
  }
}

function readCurrentTask(opts: BuildObservationOptions, log?: BuildObservationOptions['log']): CurrentTaskSnapshot | null {
  if (!opts.currentTask) return null;
  try {
    const task = opts.currentTask();
    if (!task) return null;
    return {
      taskId: String(task.taskId),
      skillId: String(task.skillId),
      startedAt: Number(task.startedAt),
      priority: task.priority,
      origin: task.origin,
    };
  } catch (err) {
    log?.('observation: currentTask unreadable, degraded', { error: err instanceof Error ? err.message : String(err) });
    return null;
  }
}

export function buildObservation(bot: Bot, opts: BuildObservationOptions): Observation {
  const log = opts.log;
  const now = opts.now ?? Date.now;
  const entityRadius = opts.entityRadius ?? DEFAULT_ENTITY_RADIUS;
  const maxEntities = opts.maxEntities ?? DEFAULT_MAX_ENTITIES;
  const position = vec((bot as any).entity?.position, { x: 0, y: 0, z: 0 }, 'bot.position', log);

  let sessionId = 'unknown';
  try {
    sessionId = String(opts.sessionId());
  } catch (err) {
    log?.('observation: sessionId unreadable, degraded', { error: err instanceof Error ? err.message : String(err) });
  }

  const username =
    typeof (bot as any).username === 'string'
      ? (bot as any).username
      : typeof (bot as any).entity?.username === 'string'
        ? (bot as any).entity.username
        : '';
  if (!username) log?.('observation: username unreadable, degraded');

  const game = (bot as any).game;
  const dimension =
    typeof game?.dimension === 'string' ? game.dimension : typeof game?.worldName === 'string' ? game.worldName : 'unknown';
  if (dimension === 'unknown') log?.('observation: dimension unreadable, degraded');

  const entity = (bot as any).entity;
  const inWater =
    typeof entity?.isInWater === 'boolean'
      ? entity.isInWater
      : typeof (bot as any).inWater === 'boolean'
        ? Boolean((bot as any).inWater)
        : false;

  const host = opts.hostTracker
    ? opts.hostTracker.buildHostSnapshot(position)
    : readHost(bot, opts.hostPlayer, position, log);

  return {
    ts: now(),
    sessionId,
    bot: {
      username,
      position,
      health: num((bot as any).health, 0, 'health', log),
      food: num((bot as any).food, 0, 'food', log),
      oxygen: num((bot as any).oxygenLevel, 20, 'oxygen', log),
      inWater,
      onFire: readOnFire(bot, log),
      dimension,
    },
    inventory: readInventory(bot, log),
    equipment: readEquipment(bot, log),
    entities: readEntities(bot, position, entityRadius, maxEntities, log),
    currentTask: readCurrentTask(opts, log),
    chat: opts.chat ? opts.chat.recent(OBSERVATION_CHAT_LINES) : [],
    host,
    ...(opts.hostTracker ? { world: readWorldSnapshot(bot, position) } : {}),
  };
}
