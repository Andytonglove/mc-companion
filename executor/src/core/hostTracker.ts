/**
 * Host activity tracker, gaze raycaster, 60s behavior timeline and generic
 * companion change-signal generator (Stage 1).
 *
 * Design rules:
 *  - pure observation & signal generation (never touches body controls);
 *  - always passes `Vec3` to `bot.blockAt` (1.21.6 mineflayer requirement);
 *  - emits only 4 generic coarse change signals (`activity_shift`,
 *    `world_transition`, `social_cue`, `coop_milestone`) plus a change-gated
 *    low-frequency `change_heartbeat` (skips completely when the world is AFK).
 */
import { Vec3 } from 'vec3';
import type { Bot } from 'mineflayer';
import type {
  CompanionSignal,
  CompanionSignalKind,
  DayPhase,
  HostActivity,
  HostGazeTarget,
  HostSnapshot,
  Vec3Like,
  WorldSnapshot,
} from './types.js';

export const TIMELINE_WINDOW_MS = 60_000;
export const DEFAULT_HEARTBEAT_MS = 45_000;
export const DEFAULT_SAMPLE_MS = 500;
export const MAX_SIGNALS = 200;

export type HostActionKind =
  | 'mined'
  | 'placed'
  | 'attacked'
  | 'hurt'
  | 'dropped'
  | 'sneak_wave'
  | 'chat';

export interface HostActionRecord {
  ts: number;
  kind: HostActionKind;
  target?: string;
  position?: Vec3Like;
}

export interface HostTrackerOptions {
  bot: Bot;
  hostPlayer: string;
  now?: () => number;
  sampleMs?: number;
  heartbeatMs?: number;
  signalCooldownMs?: number;
  onSignal?: (signal: CompanionSignal) => void;
  log?: (message: string, extra?: Record<string, unknown>) => void;
}

const INTERACTABLE_BLOCKS = new Set([
  'crafting_table',
  'furnace',
  'blast_furnace',
  'smoker',
  'chest',
  'trapped_chest',
  'barrel',
  'copper_chest',
  'exposed_copper_chest',
  'weathered_copper_chest',
  'oxidized_copper_chest',
  'waxed_copper_chest',
  'waxed_exposed_copper_chest',
  'waxed_weathered_copper_chest',
  'waxed_oxidized_copper_chest',
  'spawner',
  'end_portal_frame',
  'white_bed',
  'red_bed',
  'blue_bed',
  'black_bed',
  'brown_bed',
  'cyan_bed',
  'gray_bed',
  'green_bed',
  'light_blue_bed',
  'light_gray_bed',
  'lime_bed',
  'magenta_bed',
  'orange_bed',
  'pink_bed',
  'purple_bed',
  'yellow_bed',
]);

const AIR_LIKE_BLOCKS = new Set(['air', 'cave_air', 'void_air', 'water', 'flowing_water']);

function bareName(raw: unknown): string | null {
  if (typeof raw === 'string' && raw.length > 0) {
    return raw.startsWith('minecraft:') ? raw.slice('minecraft:'.length) : raw;
  }
  if (raw && typeof raw === 'object' && typeof (raw as { name?: unknown }).name === 'string') {
    const name = (raw as { name: string }).name;
    return name.startsWith('minecraft:') ? name.slice('minecraft:'.length) : name;
  }
  return null;
}

function dist3(a: Vec3Like | null | undefined, b: Vec3Like | null | undefined): number {
  if (!a || !b) return Infinity;
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

/** Maps Minecraft tick timeOfDay (0..23999) to a coarse day phase. */
export function dayPhaseFromTime(timeOfDay: unknown): DayPhase {
  if (typeof timeOfDay !== 'number' || !Number.isFinite(timeOfDay)) return 'unknown';
  const t = ((timeOfDay % 24000) + 24000) % 24000;
  if (t >= 23000 || t < 1000) return 'dawn';
  if (t < 11500) return 'day';
  if (t < 13000) return 'dusk';
  return 'night';
}

function readEntityFlag(entity: any, bit: number): boolean | undefined {
  if (!entity) return undefined;
  const meta = entity.metadata;
  if (Array.isArray(meta) && typeof meta[0] === 'number' && Number.isFinite(meta[0])) {
    return (meta[0] & bit) !== 0;
  }
  if (meta && typeof meta === 'object') {
    const raw = meta.shared_flags ?? meta['0'];
    if (typeof raw === 'number' && Number.isFinite(raw)) {
      return (raw & bit) !== 0;
    }
  }
  return undefined;
}

function readHostSneaking(entity: any): boolean {
  if (!entity) return false;
  if (typeof entity.crouching === 'boolean') return entity.crouching;
  if (typeof entity.isSneaking === 'boolean') return entity.isSneaking;
  const flag = readEntityFlag(entity, 0x02);
  if (typeof flag === 'boolean') return flag;
  if (entity.pose === 5 || entity.pose === 'crouching') return true;
  return false;
}

function readHostSprinting(entity: any): boolean {
  if (!entity) return false;
  if (typeof entity.sprinting === 'boolean') return entity.sprinting;
  return readEntityFlag(entity, 0x08) ?? false;
}

function isBedBlockAt(bot: Bot, pos: Vec3Like, requireOccupied: boolean): boolean {
  const blockAt = (bot as any)?.blockAt;
  if (typeof blockAt !== 'function') return false;
  const bx = Math.floor(pos.x);
  const by = Math.floor(pos.y);
  const bz = Math.floor(pos.z);
  for (let dx = -1; dx <= 1; dx += 1) {
    for (let dz = -1; dz <= 1; dz += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        try {
          const blk = blockAt.call(bot, new Vec3(bx + dx, by + dy, bz + dz));
          const name = bareName(blk?.name);
          if (!name || !name.endsWith('_bed')) continue;
          if (!requireOccupied) return true;
          const props = typeof blk.getProperties === 'function' ? blk.getProperties() : blk._properties;
          if (props && (props.occupied === true || props.occupied === 'true')) return true;
        } catch {
          // ignore
        }
      }
    }
  }
  return false;
}

function readHostSleepingDirect(bot: Bot, entity: any): boolean {
  if (!entity) return false;
  if (entity.isSleeping === true) return true;
  if (entity.pose === 2 || entity.pose === 'sleeping') return true;
  const meta = entity.metadata;
  if (Array.isArray(meta) && meta[6] === 2) return true;
  if (entity.position && isBedBlockAt(bot, entity.position, true)) return true;
  return false;
}

function readHostEquipment(entity: any): {
  heldItem: string | null;
  offhandItem: string | null;
  armor: { head: string | null; torso: string | null; legs: string | null; feet: string | null };
} {
  const eq = Array.isArray(entity?.equipment) ? entity.equipment : [];
  const heldItem = bareName(entity?.heldItem) ?? bareName(eq[0]);
  const offhandItem = bareName(eq[1]);
  return {
    heldItem,
    offhandItem,
    armor: {
      feet: bareName(eq[2]),
      legs: bareName(eq[3]),
      torso: bareName(eq[4]),
      head: bareName(eq[5]),
    },
  };
}

/**
 * Raycasts from the host's eye along `(yaw, pitch)` to identify whether the
 * host is looking at the bot, another entity, or a specific block (<= 6 blocks).
 */
export function computeHostGaze(
  bot: Bot,
  hostEntity: any,
  sneaking: boolean,
  maxDist = 6.0,
): { lookingAtBot: boolean; gazeTarget: HostGazeTarget | null } {
  const pos = hostEntity?.position;
  const yaw = typeof hostEntity?.yaw === 'number' && Number.isFinite(hostEntity.yaw) ? hostEntity.yaw : null;
  const pitch = typeof hostEntity?.pitch === 'number' && Number.isFinite(hostEntity.pitch) ? hostEntity.pitch : null;
  if (!pos || yaw === null || pitch === null) {
    return { lookingAtBot: false, gazeTarget: null };
  }
  const eyeY = pos.y + (sneaking ? 1.27 : 1.62);
  const dx = -Math.sin(yaw) * Math.cos(pitch);
  const dy = Math.sin(pitch);
  const dz = -Math.cos(yaw) * Math.cos(pitch);

  // Check if host is looking at the bot (within 10 blocks, dot >= 0.90)
  let lookingAtBot = false;
  const selfEntity = (bot as any).entity;
  if (selfEntity?.position) {
    const bx = selfEntity.position.x - pos.x;
    const by = selfEntity.position.y + 1.4 - eyeY;
    const bz = selfEntity.position.z - pos.z;
    const bDist = Math.hypot(bx, by, bz);
    if (bDist > 0.2 && bDist <= 10.0) {
      const dot = (bx * dx + by * dy + bz * dz) / bDist;
      if (dot >= 0.9) lookingAtBot = true;
    }
  }

  // Check nearest non-host entity along the gaze cone (up to maxDist)
  let bestEntity: HostGazeTarget | null = null;
  const entities: Record<string, any> = (bot as any).entities ?? {};
  for (const entity of Object.values(entities)) {
    if (!entity || entity.id === hostEntity.id || entity.id === selfEntity?.id) continue;
    if (entity.isValid === false || !entity.position) continue;
    const ex = entity.position.x - pos.x;
    const ey = entity.position.y + 0.9 - eyeY;
    const ez = entity.position.z - pos.z;
    const eDist = Math.hypot(ex, ey, ez);
    if (eDist < 0.3 || eDist > maxDist) continue;
    const proj = ex * dx + ey * dy + ez * dz;
    if (proj <= 0) continue;
    const perpSq = Math.max(0, eDist * eDist - proj * proj);
    if (perpSq <= 0.85 * 0.85) {
      if (!bestEntity || eDist < bestEntity.distance) {
        bestEntity = {
          kind: 'entity',
          name: bareName(entity.name) ?? (typeof entity.username === 'string' ? entity.username : 'entity'),
          position: { x: entity.position.x, y: entity.position.y, z: entity.position.z },
          distance: Math.round(eDist * 10) / 10,
          ...(typeof entity.id === 'number' ? { entityId: entity.id } : {}),
        };
      }
    }
  }
  if (bestEntity) {
    return { lookingAtBot, gazeTarget: bestEntity };
  }

  // Block raymarch (0.4-block steps, always using Vec3 for 1.21.6 mineflayer)
  const blockAt = (bot as any).blockAt;
  if (typeof blockAt === 'function') {
    let lastKey = '';
    for (let step = 0.5; step <= maxDist; step += 0.4) {
      const fx = Math.floor(pos.x + dx * step);
      const fy = Math.floor(eyeY + dy * step);
      const fz = Math.floor(pos.z + dz * step);
      const key = `${fx},${fy},${fz}`;
      if (key === lastKey) continue;
      lastKey = key;
      try {
        const block = blockAt.call(bot, new Vec3(fx, fy, fz));
        const name = bareName(block?.name);
        if (name && !AIR_LIKE_BLOCKS.has(name)) {
          return {
            lookingAtBot,
            gazeTarget: {
              kind: 'block',
              name,
              position: { x: fx, y: fy, z: fz },
              distance: Math.round(step * 10) / 10,
            },
          };
        }
      } catch {
        break;
      }
    }
  }

  return { lookingAtBot, gazeTarget: null };
}

/** Reads coarse world context around the bot (day phase, light, nearby chests/furnaces/beds). */
const NEARBY_RESOURCE_BLOCKS = new Set<string>([
  'coal_ore',
  'deepslate_coal_ore',
  'iron_ore',
  'deepslate_iron_ore',
  'copper_ore',
  'deepslate_copper_ore',
  'gold_ore',
  'deepslate_gold_ore',
  'diamond_ore',
  'deepslate_diamond_ore',
  'emerald_ore',
  'deepslate_emerald_ore',
  'lapis_ore',
  'deepslate_lapis_ore',
  'redstone_ore',
  'deepslate_redstone_ore',
  'ancient_debris',
  'oak_log',
  'birch_log',
  'spruce_log',
  'jungle_log',
  'acacia_log',
  'dark_oak_log',
  'cherry_log',
  'mangrove_log',
  'wheat',
  'sugar_cane',
]);

export function readWorldSnapshot(bot: Bot, originPos: Vec3Like): WorldSnapshot {
  const rawTime = (bot as any).time?.timeOfDay;
  const timeOfDay = typeof rawTime === 'number' && Number.isFinite(rawTime) ? Math.floor(rawTime) : undefined;
  const dayPhase = dayPhaseFromTime(timeOfDay);

  let lightLevel: number | null = null;
  let skyLight: number | null = null;
  const blockAt = (bot as any).blockAt;
  if (typeof blockAt === 'function') {
    try {
      const fx = Math.floor(originPos.x);
      const fy = Math.floor(originPos.y);
      const fz = Math.floor(originPos.z);
      const feet = blockAt.call(bot, new Vec3(fx, fy, fz));
      const head = blockAt.call(bot, new Vec3(fx, fy + 1, fz));
      if (typeof feet?.light === 'number' && Number.isFinite(feet.light)) {
        lightLevel = feet.light;
      }
      const fSky = typeof feet?.skyLight === 'number' && Number.isFinite(feet.skyLight) ? feet.skyLight : null;
      const hSky = typeof head?.skyLight === 'number' && Number.isFinite(head.skyLight) ? head.skyLight : null;
      if (fSky !== null && hSky !== null) skyLight = Math.max(fSky, hSky);
      else skyLight = fSky ?? hSky;
    } catch {
      lightLevel = null;
      skyLight = null;
    }
  }
  const outdoors = skyLight !== null ? skyLight >= 11 : undefined;

  const nearby = new Set<string>();
  const resourceMap = new Map<string, { count: number; nearestDistance: number }>();
  const findBlocks = (bot as any).findBlocks;
  if (typeof findBlocks === 'function') {
    try {
      const positions: any[] = findBlocks.call(bot, {
        matching: (block: any) => {
          const name = bareName(block?.name);
          return name !== null && (INTERACTABLE_BLOCKS.has(name) || NEARBY_RESOURCE_BLOCKS.has(name));
        },
        maxDistance: 12,
        count: 32,
      });
      for (const p of positions ?? []) {
        try {
          const px = Math.floor(p.x);
          const py = Math.floor(p.y);
          const pz = Math.floor(p.z);
          const blk = blockAt?.call(bot, new Vec3(px, py, pz));
          const name = bareName(blk?.name);
          if (!name) continue;
          if (INTERACTABLE_BLOCKS.has(name)) {
            nearby.add(name);
          } else if (NEARBY_RESOURCE_BLOCKS.has(name)) {
            // Skip ores far above/below the bot (e.g. high cave ceilings or deep pits)
            // that are not reasonably reachable on foot.
            if (Math.abs(py - originPos.y) > 5) continue;
            // Only report resources that actually have at least one dry exposed face
            // (never report ores 100% buried inside solid rock or underwater as visible resources).
            let exposed = typeof blockAt !== 'function';
            if (!exposed) {
              const dirs: ReadonlyArray<readonly [number, number, number]> = [
                [1, 0, 0],
                [-1, 0, 0],
                [0, 1, 0],
                [0, -1, 0],
                [0, 0, 1],
                [0, 0, -1],
              ];
              for (const [dx, dy, dz] of dirs) {
                const nb = blockAt.call(bot, new Vec3(px + dx, py + dy, pz + dz));
                const nbName = bareName(nb?.name);
                if (
                  nbName &&
                  (AIR_LIKE_BLOCKS.has(nbName) ||
                    nbName === 'torch' ||
                    nbName === 'wall_torch' ||
                    nbName === 'short_grass' ||
                    nbName === 'tall_grass' ||
                    nbName === 'snow')
                ) {
                  exposed = true;
                  break;
                }
              }
            }
            if (!exposed) continue;
            const d = Math.hypot(p.x + 0.5 - originPos.x, p.y - originPos.y, p.z + 0.5 - originPos.z);
            const cur = resourceMap.get(name);
            if (!cur) {
              resourceMap.set(name, { count: 1, nearestDistance: d });
            } else {
              cur.count += 1;
              if (d < cur.nearestDistance) cur.nearestDistance = d;
            }
          }
        } catch {
          // ignore unreadable block
        }
      }
    } catch {
      // ignore if findBlocks unsupported on fake bot
    }
  }

  const nearbyResources = Array.from(resourceMap.entries())
    .map(([name, info]) => ({
      name,
      count: info.count,
      nearestDistance: Math.round(info.nearestDistance * 10) / 10,
    }))
    .sort((a, b) => a.nearestDistance - b.nearestDistance || b.count - a.count)
    .slice(0, 6);

  return {
    ...(timeOfDay !== undefined ? { timeOfDay } : {}),
    dayPhase,
    lightLevel,
    ...(skyLight !== null ? { skyLight } : {}),
    ...(outdoors !== undefined ? { outdoors } : {}),
    nearbyInteractables: [...nearby].sort(),
    ...(nearbyResources.length > 0 ? { nearbyResources } : {}),
  };
}

export class HostTracker {
  private readonly bot: Bot;
  private readonly hostPlayer: string;
  private readonly now: () => number;
  private readonly sampleMs: number;
  private readonly heartbeatMs: number;
  private readonly signalCooldownMs: number;
  private readonly onSignal?: (signal: CompanionSignal) => void;
  private readonly log?: HostTrackerOptions['log'];

  private readonly actions: HostActionRecord[] = [];
  private readonly signals: CompanionSignal[] = [];
  private signalCursor = 0;

  private timer: ReturnType<typeof setInterval> | null = null;
  private started = false;

  private lastHostPos: { ts: number; pos: Vec3Like } | null = null;
  private recentDisplacement = 0;
  private lastSwingTs = 0;
  private recentCombatTarget: { id: number; ts: number } | null = null;

  private prevSneaking = false;
  private sneakRiseTimestamps: number[] = [];
  private lookingAtBotSince: number | null = null;
  private lastStareSignalTs = 0;
  private lastSneakWaveSignalTs = 0;
  private hostSleepSince: number | null = null;
  private hostSleepingConfirmed = false;
  private lastSleepSignalTs = 0;

  private currentActivity: HostActivity = 'unknown';
  private lastDayPhase: DayPhase = 'unknown';
  private lastHeartbeatTs = 0;
  private lastWorldFingerprint = '';
  private actionCountTotal = 0;
  private readonly lastEmitByKey = new Map<string, number>();

  private readonly listeners: Array<{ event: string; fn: (...args: any[]) => void }> = [];

  constructor(opts: HostTrackerOptions) {
    this.bot = opts.bot;
    this.hostPlayer = opts.hostPlayer;
    this.now = opts.now ?? Date.now;
    this.sampleMs = opts.sampleMs ?? DEFAULT_SAMPLE_MS;
    this.heartbeatMs = opts.heartbeatMs ?? DEFAULT_HEARTBEAT_MS;
    this.signalCooldownMs = opts.signalCooldownMs ?? 15_000;
    this.onSignal = opts.onSignal;
    this.log = opts.log;
    this.lastHeartbeatTs = this.now();
  }

  start(): void {
    if (this.started) return;
    this.started = true;

    const on = (event: string, fn: (...args: any[]) => void) => {
      try {
        (this.bot as any).on?.(event, fn);
        this.listeners.push({ event, fn });
      } catch {
        // tolerate minimal fake bots
      }
    };

    on('entitySwingArm', (entity: any) => this.handleSwing(entity));
    on('entityHurt', (entity: any) => this.handleEntityHurt(entity));
    on('blockUpdate', (oldBlock: any, newBlock: any) => this.handleBlockUpdate(oldBlock, newBlock));
    on('entitySpawn', (entity: any) => this.handleEntitySpawn(entity));
    on('message', (jsonMsg: any) => this.handleSystemMessage(jsonMsg));

    this.sample();
    this.timer = setInterval(() => this.sample(), this.sampleMs);
    this.timer.unref?.();
  }

  stop(): void {
    if (!this.started) return;
    this.started = false;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    for (const { event, fn } of this.listeners) {
      try {
        (this.bot as any).removeListener?.(event, fn);
      } catch {
        // ignore
      }
    }
    this.listeners.length = 0;
  }

  /** External milestone notification (e.g. a subgoal or plan finished). */
  noteCoopMilestone(code: string, summary: string, data?: Record<string, unknown>): CompanionSignal {
    return this.emitSignal('coop_milestone', code, summary, data, 0);
  }

  /** Records a host action explicitly (used both internally and by tests). */
  recordAction(kind: HostActionKind, target?: string, position?: Vec3Like): void {
    const ts = this.now();
    this.actionCountTotal += 1;
    this.actions.push({ ts, kind, ...(target ? { target } : {}), ...(position ? { position } : {}) });
    this.pruneActions(ts);
  }

  /** Returns signals with `id > after` for HTTP polling. */
  signalsAfter(after = 0, limit = 50): { signals: CompanionSignal[]; nextCursor: number } {
    const filtered = this.signals.filter((s) => s.id > after).slice(0, Math.max(1, limit));
    const nextCursor = filtered.length > 0 ? filtered[filtered.length - 1]!.id : after;
    return { signals: filtered, nextCursor };
  }

  /** Returns the most recent combat target id engaged by the host (within 10s). */
  recentCombatTargetId(): number | null {
    if (!this.recentCombatTarget) return null;
    if (this.now() - this.recentCombatTarget.ts > 10_000) {
      this.recentCombatTarget = null;
      return null;
    }
    return this.recentCombatTarget.id;
  }

  /** Builds a compact, LLM-ready 60s timeline string array. */
  summarizeTimeline(maxEntries = 8): string[] {
    const now = this.now();
    this.pruneActions(now);
    if (this.actions.length === 0) return [];

    // Merge consecutive actions of the same kind + target within 12 seconds.
    const groups: Array<{ kind: HostActionKind; target?: string; count: number; lastTs: number }> = [];
    for (const act of this.actions) {
      const prev = groups[groups.length - 1];
      if (prev && prev.kind === act.kind && prev.target === act.target && act.ts - prev.lastTs <= 12_000) {
        prev.count += 1;
        prev.lastTs = act.ts;
      } else {
        groups.push({ kind: act.kind, target: act.target, count: 1, lastTs: act.ts });
      }
    }

    const verb: Record<HostActionKind, string> = {
      mined: '挖掘',
      placed: '放置',
      attacked: '攻击',
      hurt: '受伤',
      dropped: '丢出物品',
      sneak_wave: '蹲起打招呼',
      chat: '发言',
    };

    return groups.slice(Math.max(0, groups.length - maxEntries)).map((g) => {
      const ago = Math.max(0, Math.round((now - g.lastTs) / 1000));
      const targetPart = g.target ? ` ${g.target}` : '';
      const countPart = g.count > 1 ? ` x${g.count}` : '';
      return `t-${ago}s ${verb[g.kind]}${targetPart}${countPart}`;
    });
  }

  /** Builds the enriched HostSnapshot for `observation.ts`. */
  buildHostSnapshot(botPosition: Vec3Like): HostSnapshot | null {
    if (!this.hostPlayer) return null;
    const players: Record<string, any> = (this.bot as any).players ?? {};
    const player = players[this.hostPlayer];
    if (!player) return null;
    const entity = player.entity;
    if (!entity?.position) return { username: this.hostPlayer, present: false };

    const hostPos: Vec3Like = { x: entity.position.x, y: entity.position.y, z: entity.position.z };
    const distance = dist3(botPosition, hostPos);
    const sneaking = readHostSneaking(entity);
    const sprinting = readHostSprinting(entity);
    const eq = readHostEquipment(entity);
    const { lookingAtBot, gazeTarget } = computeHostGaze(this.bot, entity, sneaking);
    const activity = this.inferActivity(this.now(), gazeTarget);

    return {
      username: this.hostPlayer,
      present: true,
      position: hostPos,
      distance: Number.isFinite(distance) ? distance : undefined,
      ...(typeof entity.yaw === 'number' && Number.isFinite(entity.yaw) ? { yaw: entity.yaw } : {}),
      ...(typeof entity.pitch === 'number' && Number.isFinite(entity.pitch) ? { pitch: entity.pitch } : {}),
      heldItem: eq.heldItem,
      offhandItem: eq.offhandItem,
      armor: eq.armor,
      sneaking,
      sprinting,
      sleeping: this.hostSleepingConfirmed || readHostSleepingDirect(this.bot, entity),
      lookingAtBot,
      gazeTarget,
      activity,
      timeline: this.summarizeTimeline(),
      recentCombatTargetId: this.recentCombatTargetId(),
    };
  }

  /** Periodic tick (also directly callable in unit tests). */
  sample(): void {
    const now = this.now();
    this.pruneActions(now);

    const botPos = (this.bot as any).entity?.position ?? { x: 0, y: 0, z: 0 };
    const hostEntity = this.getHostEntity();

    // 1. World dayPhase transition check
    const phase = dayPhaseFromTime((this.bot as any).time?.timeOfDay);
    if (this.lastDayPhase !== 'unknown' && phase !== 'unknown' && phase !== this.lastDayPhase) {
      if (phase === 'dusk' || phase === 'night' || phase === 'dawn') {
        const label = phase === 'dusk' ? '黄昏降临，快天黑了' : phase === 'night' ? '已经天黑了' : '天亮了';
        this.emitSignal('world_transition', `phase_${phase}`, label, {
          from: this.lastDayPhase,
          to: phase,
        });
      }
    }
    if (phase !== 'unknown') this.lastDayPhase = phase;

    if (!hostEntity?.position) {
      this.prevSneaking = false;
      this.lookingAtBotSince = null;
      this.hostSleepSince = null;
      this.hostSleepingConfirmed = false;
      return;
    }

    const hostPos: Vec3Like = { x: hostEntity.position.x, y: hostEntity.position.y, z: hostEntity.position.z };
    const distanceToBot = dist3(botPos, hostPos);

    // 2. Host displacement tracking
    if (this.lastHostPos) {
      const dt = Math.max(1, now - this.lastHostPos.ts);
      const moved = dist3(this.lastHostPos.pos, hostPos);
      // Exponential decay over ~6s window
      const decay = Math.exp(-dt / 6000);
      this.recentDisplacement = this.recentDisplacement * decay + moved;
    }
    this.lastHostPos = { ts: now, pos: hostPos };

    // 3. Sneak-wave detection (2+ crouch pulses within 2.5s while near bot)
    const sneaking = readHostSneaking(hostEntity);
    if (sneaking && !this.prevSneaking && distanceToBot <= 10) {
      this.sneakRiseTimestamps.push(now);
      this.sneakRiseTimestamps = this.sneakRiseTimestamps.filter((t) => now - t <= 2500);
      if (this.sneakRiseTimestamps.length >= 2 && now - this.lastSneakWaveSignalTs >= 8_000) {
        this.lastSneakWaveSignalTs = now;
        this.sneakRiseTimestamps = [];
        this.recordAction('sneak_wave', undefined, hostPos);
        this.emitSignal('social_cue', 'host_sneak_wave', '玩家在附近连续蹲起打招呼', {
          distance: Math.round(distanceToBot * 10) / 10,
        });
      }
    }
    this.prevSneaking = sneaking;

    // 4. Gaze & stare detection
    const { lookingAtBot, gazeTarget } = computeHostGaze(this.bot, hostEntity, sneaking);
    if (lookingAtBot && distanceToBot <= 10) {
      if (this.lookingAtBotSince === null) this.lookingAtBotSince = now;
      if (now - this.lookingAtBotSince >= 2000 && now - this.lastStareSignalTs >= 20_000) {
        this.lastStareSignalTs = now;
        this.emitSignal('social_cue', 'host_staring', '玩家停下来看着你', {
          distance: Math.round(distanceToBot * 10) / 10,
          heldItem: readHostEquipment(hostEntity).heldItem,
        });
      }
    } else {
      this.lookingAtBotSince = null;
    }

    // 4.5. Host sleeping / resting at bed detection (generic across 1.21.6 pose/occupied/stillness)
    const isSleepTime = phase === 'dusk' || phase === 'night';
    const directSleep = readHostSleepingDirect(this.bot, hostEntity);
    const stillAtBed = isSleepTime && this.recentDisplacement < 0.35 && isBedBlockAt(this.bot, hostPos, false);
    if (isSleepTime && (directSleep || stillAtBed)) {
      if (this.hostSleepSince === null) this.hostSleepSince = now;
      // Require brief persistence (>= 2.5s) so walking past a bed never false-triggers.
      if (now - this.hostSleepSince >= 2500) {
        this.hostSleepingConfirmed = true;
        if (now - this.lastSleepSignalTs >= 25_000 && distanceToBot <= 20) {
          this.lastSleepSignalTs = now;
          this.emitSignal('social_cue', 'host_sleeping', '玩家已经上床休息了', {
            distance: Math.round(distanceToBot * 10) / 10,
            directSleep,
          });
        }
      }
    } else {
      this.hostSleepSince = null;
      this.hostSleepingConfirmed = false;
    }

    // 5. Activity shift detection
    const nextActivity = this.inferActivity(now, gazeTarget);
    if (this.currentActivity !== 'unknown' && nextActivity !== this.currentActivity) {
      // Only emit meaningful shifts (avoid noisy moving <-> idle flicker)
      const trivial =
        (this.currentActivity === 'idle' && nextActivity === 'moving') ||
        (this.currentActivity === 'moving' && nextActivity === 'idle');
      if (!trivial) {
        this.emitSignal(
          'activity_shift',
          `activity_${nextActivity}`,
          `玩家行为切换: ${this.currentActivity} -> ${nextActivity}`,
          {
            from: this.currentActivity,
            to: nextActivity,
            timeline: this.summarizeTimeline(6),
          },
        );
      }
    }
    this.currentActivity = nextActivity;

    // 6. Change-gated low-frequency heartbeat (skips completely when AFK/static)
    const invTotal = ((this.bot as any).inventory?.items?.() ?? []).reduce(
      (sum: number, item: any) => sum + (typeof item?.count === 'number' ? item.count : 0),
      0,
    );
    const fingerprint = [
      phase,
      Math.floor(hostPos.x / 4),
      Math.floor(hostPos.z / 4),
      Math.floor(botPos.x / 4),
      Math.floor(botPos.z / 4),
      this.actionCountTotal,
      invTotal,
      nextActivity,
    ].join('|');

    if (now - this.lastHeartbeatTs >= this.heartbeatMs) {
      this.lastHeartbeatTs = now;
      if (this.lastWorldFingerprint && fingerprint !== this.lastWorldFingerprint) {
        this.emitSignal(
          'change_heartbeat',
          'world_changed',
          '周期变化心跳：近期有新动态，可评估是否主动配合或保持静默',
          {
            activity: nextActivity,
            dayPhase: phase,
            timeline: this.summarizeTimeline(6),
          },
          0,
        );
      }
      this.lastWorldFingerprint = fingerprint;
    } else if (!this.lastWorldFingerprint) {
      this.lastWorldFingerprint = fingerprint;
    }
  }

  // -------------------------------------------------------------------------
  // Event handlers
  // -------------------------------------------------------------------------

  private getHostEntity(): any | null {
    return (this.bot as any).players?.[this.hostPlayer]?.entity ?? null;
  }

  private handleSwing(entity: any): void {
    const host = this.getHostEntity();
    if (!host || entity?.id !== host.id) return;
    this.lastSwingTs = this.now();
  }

  private handleEntityHurt(entity: any): void {
    const host = this.getHostEntity();
    if (!host?.position || !entity?.position) return;
    const now = this.now();
    if (entity.id === host.id) {
      this.recordAction('hurt', undefined, { x: host.position.x, y: host.position.y, z: host.position.z });
      this.emitSignal('world_transition', 'host_hurt', '玩家刚刚受到伤害', {
        distance: Math.round(dist3((this.bot as any).entity?.position, host.position) * 10) / 10,
      });
      return;
    }
    const selfId = (this.bot as any).entity?.id;
    if (entity.id === selfId) return;
    const dHost = dist3(host.position, entity.position);
    const dBot = dist3((this.bot as any).entity?.position, entity.position);
    const hostSwungRecently = now - this.lastSwingTs <= 1500;
    if (dHost <= 5.5 && (hostSwungRecently || dHost < dBot)) {
      const name = bareName(entity.name) ?? 'mob';
      this.recordAction('attacked', name, { x: entity.position.x, y: entity.position.y, z: entity.position.z });
      if (typeof entity.id === 'number') {
        this.recentCombatTarget = { id: entity.id, ts: now };
      }
    }
  }

  private handleBlockUpdate(oldBlock: any, newBlock: any): void {
    const host = this.getHostEntity();
    if (!host?.position) return;
    const pos = newBlock?.position ?? oldBlock?.position;
    if (!pos) return;
    const oldName = bareName(oldBlock?.name);
    const newName = bareName(newBlock?.name);
    if (!oldName || !newName || oldName === newName) return;

    const dHost = dist3(host.position, pos);
    if (dHost > 6.5) return;

    // Avoid misattributing blocks the bot itself is actively digging nearby
    const botDigPos = (this.bot as any).targetDigBlock?.position;
    if (botDigPos && dist3(botDigPos, pos) < 1.1) return;

    const oldAir = AIR_LIKE_BLOCKS.has(oldName);
    const newAir = AIR_LIKE_BLOCKS.has(newName);
    const vecPos: Vec3Like = { x: pos.x, y: pos.y, z: pos.z };
    if (oldAir && !newAir) {
      this.recordAction('placed', newName, vecPos);
    } else if (!oldAir && newAir) {
      this.recordAction('mined', oldName, vecPos);
    }
  }

  private handleEntitySpawn(entity: any): void {
    const host = this.getHostEntity();
    if (!host?.position || !entity?.position) return;
    const name = bareName(entity.name);
    if (name !== 'item' && entity.type !== 'object') return;
    const dHost = dist3(host.position, entity.position);
    const dBot = dist3((this.bot as any).entity?.position, entity.position);
    if (dHost <= 2.5 && dBot <= 6.0 && this.now() - this.lastSwingTs <= 1500) {
      this.recordAction('dropped', undefined, { x: entity.position.x, y: entity.position.y, z: entity.position.z });
      this.emitSignal('social_cue', 'host_dropped_item', '玩家在附近丢出了物品', {
        distance: Math.round(dBot * 10) / 10,
      });
    }
  }

  private handleSystemMessage(jsonMsg: any): void {
    const translate = typeof jsonMsg?.translate === 'string' ? jsonMsg.translate : '';
    if (!translate.startsWith('death.')) return;
    const rawVictim = Array.isArray(jsonMsg?.with) ? jsonMsg.with[0] : undefined;
    const victimName =
      typeof rawVictim === 'string'
        ? rawVictim
        : typeof rawVictim?.text === 'string' && rawVictim.text.length > 0
          ? rawVictim.text
          : typeof rawVictim?.toString === 'function'
            ? String(rawVictim.toString())
            : '';
    const text = typeof jsonMsg?.toString === 'function' ? String(jsonMsg.toString()) : '';
    const matchesHost =
      victimName.trim() === this.hostPlayer ||
      (victimName.trim().length === 0 && text.startsWith(`${this.hostPlayer} `));
    if (!matchesHost) return;
    const botName = typeof (this.bot as any)?.username === 'string' ? (this.bot as any).username : '';
    if (botName && this.hostPlayer === botName) return;

    const now = this.now();
    const livePos = this.getHostEntity()?.position;
    const recentPos =
      livePos && Number.isFinite(livePos.x) && Number.isFinite(livePos.y) && Number.isFinite(livePos.z)
        ? { x: livePos.x, y: livePos.y, z: livePos.z }
        : this.lastHostPos && now - this.lastHostPos.ts <= 60_000
          ? { ...this.lastHostPos.pos }
          : null;
    if (!recentPos) return;

    const rawDim = (this.bot as any)?.game?.dimension;
    const dimension =
      typeof rawDim === 'string' && rawDim.length > 0 ? rawDim.replace(/^minecraft:/, '') : 'overworld';
    this.noteCoopMilestone(
      'host_died',
      `${this.hostPlayer} died at (${Math.round(recentPos.x)}, ${Math.round(recentPos.y)}, ${Math.round(recentPos.z)})`,
      {
        player: this.hostPlayer,
        position: recentPos,
        dimension,
        cause: text || translate,
        diedAt: now / 1000,
      },
    );
  }

  private inferActivity(now: number, gazeTarget: HostGazeTarget | null): HostActivity {
    const recent20 = this.actions.filter((a) => now - a.ts <= 20_000);
    const recent15 = recent20.filter((a) => now - a.ts <= 15_000);
    const recent8 = recent15.filter((a) => now - a.ts <= 8_000);

    if (recent8.some((a) => a.kind === 'attacked' || a.kind === 'hurt')) {
      return 'combat';
    }
    const placedActs = recent20.filter((a) => a.kind === 'placed');
    const placed = placedActs.length;
    const mined = recent20.filter((a) => a.kind === 'mined').length;
    const onlyDirt = placed > 0 && placedActs.every((a) => a.target === 'dirt' || a.target === 'grass_block');
    const minPlaceThreshold = onlyDirt ? 5 : 4;
    if (placed >= minPlaceThreshold && placed > mined * 1.5) return 'building';
    if (mined >= 2) return 'mining';
    if (gazeTarget?.kind === 'block' && INTERACTABLE_BLOCKS.has(gazeTarget.name) && gazeTarget.distance <= 4.5) {
      return 'organizing';
    }
    if (this.recentDisplacement >= 4.0) return 'moving';
    return 'idle';
  }

  private pruneActions(now: number): void {
    const cutoff = now - TIMELINE_WINDOW_MS;
    while (this.actions.length > 0 && this.actions[0]!.ts < cutoff) {
      this.actions.shift();
    }
  }

  private emitSignal(
    kind: CompanionSignalKind,
    code: string,
    summary: string,
    data?: Record<string, unknown>,
    cooldownOverride?: number,
  ): CompanionSignal {
    const now = this.now();
    const key = `${kind}:${code}`;
    const cd = cooldownOverride ?? this.signalCooldownMs;
    const last = this.lastEmitByKey.get(key) ?? -Infinity;
    if (cd > 0 && now - last < cd) {
      // Return a non-queued synthetic copy when suppressed by cooldown
      return { id: this.signalCursor, ts: now, kind, code, summary, ...(data ? { data } : {}) };
    }
    this.lastEmitByKey.set(key, now);
    const signal: CompanionSignal = {
      id: ++this.signalCursor,
      ts: now,
      kind,
      code,
      summary,
      ...(data ? { data } : {}),
    };
    this.signals.push(signal);
    while (this.signals.length > MAX_SIGNALS) this.signals.shift();
    try {
      this.onSignal?.(signal);
    } catch (err) {
      this.log?.('hostTracker onSignal failed', {
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return signal;
  }
}
