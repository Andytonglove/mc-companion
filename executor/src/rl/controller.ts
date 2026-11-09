/**
 * RL episode controller (AGENT_REPRODUCTION_SPEC.md sections 10.2, 10.3, 10.4,
 * 10.5 and 10.6).
 *
 * Hard rules implemented here:
 *  - reset kills only `mc_rl_target` entities and arena items, respawns
 *    explicitly (never relies on auto-respawn), gives/equips the fixed kit and
 *    fails instead of returning a fake observation when equipment, the unique
 *    target or the authoritative target health cannot be confirmed;
 *  - the episode takes body ownership through the scheduler task
 *    `rl_combat_episode`; only after that does reset return;
 *  - a step applies look deltas, held movement, shield and at most one legal
 *    attack, then waits at least `RL_ACTION_TICKS` real physics ticks with a 5 s
 *    watchdog and clears controls/shield in `finally`;
 *  - only the most recent step response is cached; duplicate (episode, step,
 *    action) replays return the cached response without touching the body,
 *    conflicting/out-of-order requests are 409 and never stop the live episode;
 *  - termination priority: kill > death > out-of-arena > target-lost
 *    (truncated) > 400 ticks / 60 s wall clock (timeout).
 *
 * Documented gaps kept deliberately (section 15.1):
 *  - the 32-dim `shieldActive` feature is usually 0 because controls are
 *    cleared before the observation is taken;
 *  - `attackIssued` is not explicitly reset by reset and may carry over from
 *    the previous episode;
 *  - damage attribution is coarse: UUID health deltas plus a recent legal
 *    attack, not a server killer event;
 *  - the HTTP owner has no TTL and a failed reset can leave it held.
 */
import type { Bot } from 'mineflayer';
import { Vec3 } from 'vec3';
import type { SchedulerPort, SubmitOutcome, TaskSubmission } from '../core/types.js';
import { pitchDeltaDegFor, yawDeltaDegFor } from './actionSpace.js';
import { PRIORITY } from '../core/types.js';
import {
  RL_ACTION_NVEC,
  RL_ACTION_TICKS,
  RL_COMBAT_ACTION_TICKS,
  RL_ACTION_TICK_MODE,
  RL_ACTION_NVEC_COMBAT,
  RL_COMBAT_FEATURE_NAMES,
  RL_COMBAT_OBSERVATION_SIZE,
  RL_DEFAULT_COMBAT_LOADOUT,
  isRlCombatLoadout,
  RL_FEATURE_NAMES,
  RL_OBSERVATION_SIZE,
  RL_PROTOCOL_VERSION,
  RL_TASK_INFO,
  validateAction,
  type RlTask,
  type RlStage,
  type RlCombatOpponent,
  type RlCombatLoadout,
} from './contract.js';
import {
  NAV_FALL_Y,
  NAV_GOAL_RADIUS,
  NAV_MAX_TICKS,
  NAV_MAX_WALL_MS,
  NAV_OUT_LIMIT_X,
  NAV_OUT_LIMIT_Z,
  NAV_MAX_Y,
  NAV_REWARD,
  NAV_SUCCESS_Y_MAX,
  NAV_SUCCESS_Y_MIN,
  buildNavCourse,
  isNavFallen,
  isNavGoalReached,
  isNavOutOfCourse,
  navDistance,
  navHorizontalDistance,
  type NavCourse,
  type NavPoint,
} from './navigate.js';
import {
  EpisodeChannel,
  RL_EPISODE_SKILL_ID,
  aimBody,
  discardPendingEpisodeChannel,
  registerPendingEpisodeChannel,
  releaseRlBody,
  RlChannelError,
} from './episodeSkill.js';
import type { RconPort } from './rcon.js';
import { appendFileSync } from 'node:fs';

export const RL_TRAINING_SERVER = { host: '127.0.0.1', port: 25567 } as const;
export const RL_TRAINING_RCON = { host: '127.0.0.1', port: 25576 } as const;
export const RL_MAX_EPISODE_TICKS = 400;
export const RL_MAX_EPISODE_WALL_MS = 60000;
export const RL_OWNERSHIP_TIMEOUT_MS = 5000;
export const RL_ATTACK_RANGE = 3.2;
export const RL_ATTACK_YAW_TOLERANCE = 0.22;
export const RL_ATTACK_PITCH_TOLERANCE = 0.5;
export const RL_ATTACK_COOLDOWN_TICKS = 13;
export const RL_ATTACK_ATTRIBUTION_TICKS = 40;
// Curriculum-only: relax aim tolerances while retaining range/visibility/cooldown/weapon.
export const RL_ATTACK_ASSIST = process.env.MC_RL_ATTACK_ASSIST === '1' || process.env.MC_RL_ATTACK_ASSIST === 'true';
export const RL_CURRICULUM_SPAWN_MIN = Number(process.env.MC_RL_SPAWN_MIN ?? 4.5);
export const RL_CURRICULUM_SPAWN_MAX = Number(process.env.MC_RL_SPAWN_MAX ?? 5.5);
// The physical barrier walls are at +/-12. The old 10-block out-of-arena
// line left a 2-block ring where a ranged mob could legally stand and shoot
// while a melee player following it lost the episode. Align the soft limit
// with the wall interior so the walled area is the actual arena.
export const RL_ARENA_LIMIT_XZ = 11.8;
export const RL_ARENA_MIN_Y = 79.5;
export const RL_ARENA_MAX_Y = 82.5;
export const RL_JOURNAL_CAPACITY = 10000;
export const RL_EQUIPMENT_NAMES = ['iron_sword', 'shield', 'iron_chestplate'] as const;
export const RL_LOADOUT_ITEMS = ['iron_sword', 'shield', 'iron_chestplate'] as const;

/**
 * Fair-information stats for the combat task. The agent never reads the live
 * target health; these constants describe the opponent's visible kit and are
 * used to turn observed hits into an estimated health fraction.
 */
export const RL_COMBAT_STATS: Record<
  RlCombatOpponent,
  {
    maxHealth: number;
    armorPoints: number;
    weaponClass: number;
    height: number;
    cooldownTicks: number;
    equipment: readonly string[];
  }
> = {
  zombie: { maxHealth: 20, armorPoints: 0, weaponClass: 1, height: 1.95, cooldownTicks: 20, equipment: [] },
  skeleton: { maxHealth: 20, armorPoints: 0, weaponClass: 2, height: 1.99, cooldownTicks: 30, equipment: ['bow'] },
  creeper: { maxHealth: 20, armorPoints: 0, weaponClass: 0, height: 1.7, cooldownTicks: 30, equipment: [] },
  spider: { maxHealth: 16, armorPoints: 0, weaponClass: 1, height: 0.9, cooldownTicks: 20, equipment: [] },
  cow: { maxHealth: 10, armorPoints: 0, weaponClass: 0, height: 1.4, cooldownTicks: 40, equipment: [] },
};

/** Player kit stats used only to estimate damage; the live inventory is visible. */
export const RL_WEAPON_STATS: Record<string, { damage: number; speed: number }> = {
  iron_sword: { damage: 6, speed: 1.6 },
  iron_axe: { damage: 9, speed: 0.9 },
  fist: { damage: 1, speed: 4.0 },
  bow: { damage: 6, speed: 1.0 },
};
export const RL_ARMOR_POINTS: Record<string, number> = {
  leather_chestplate: 3,
  golden_chestplate: 5,
  chainmail_chestplate: 5,
  iron_chestplate: 6,
  diamond_chestplate: 8,
  netherite_chestplate: 8,
};

interface CombatEvent {
  tick: number;
  actor: 'self' | 'target' | 'other';
  type: 'swing' | 'hit' | 'damaged' | 'projectile' | 'death' | 'fuse';
  magnitude: number;
  dirForward: number;
  dirRight: number;
}

export interface RlRconTarget {
  host: string;
  port: number;
  /** Never logged, never placed in error messages. */
  password: string;
}

export interface RlControllerDeps {
  bot: Bot;
  scheduler: SchedulerPort;
  rcon: RconPort;
  rconTarget?: Partial<RlRconTarget>;
  playerName?: string;
  log?: (message: string, extra?: Record<string, unknown>) => void;
  now?: () => number;
  /** Optional append target for terminal episode journal lines. */
  journalPath?: string;
  server?: { host: string; port: number };
  tickSource?: () => number;
  spawnTimeoutMs?: number;
  ownershipTimeoutMs?: number;
  maxEpisodeWallMs?: number;
}

export class RlRequestError extends Error {
  readonly status: number;
  readonly code: string;
  readonly reasons: string[];

  constructor(status: number, code: string, message: string, reasons: string[] = []) {
    super(message);
    this.name = 'RlRequestError';
    this.status = status;
    this.code = code;
    this.reasons = reasons.length > 0 ? reasons : [message];
  }
}

export class RlConflictError extends RlRequestError {
  constructor(message: string, reasons: string[] = []) {
    super(409, 'conflict', message, reasons);
    this.name = 'RlConflictError';
  }
}

export class RlUnavailableError extends RlRequestError {
  constructor(message: string) {
    super(503, 'unavailable', message);
    this.name = 'RlUnavailableError';
  }
}

export class RlTransportError extends RlRequestError {
  constructor(message: string) {
    super(500, 'transport', message);
    this.name = 'RlTransportError';
  }
}

export class RlBadRequestError extends RlRequestError {
  constructor(message: string, reasons: string[] = []) {
    super(400, 'invalid', message, reasons);
    this.name = 'RlBadRequestError';
  }
}

export interface ResetRequest {
  seed?: number;
  stage?: RlStage;
  task?: RlTask;
  /** combat only: which single opponent this episode spawns. */
  opponent?: RlCombatOpponent;
  loadout?: RlCombatLoadout;
  clientId: string;
}

export interface StepRequest {
  episodeId: string;
  stepId: number;
  action: number[];
  clientId: string;
}

export interface RlInfo {
  episodeId: string;
  stepId: number;
  task: RlTask;
  stage: RlStage;
  seed: number;
  rewardComponents: Record<string, number>;
  controlTicks: number;
  death: boolean;
  killConfirmed: boolean;
  featureNames: readonly string[];
  episodeTicks: number;
  terminated: boolean;
  truncated: boolean;
  reason: string | null;
  selfHealth: number;
  targetHealth: number;
  opponent: RlCombatOpponent | null;
  outOfArena: boolean;
  invalidAttack: boolean;
  /** navigate only: body stands on the goal pad (reason === 'success'). */
  success: boolean;
  /** navigate only: horizontal distance to the goal; 0 for duel. */
  goalDistance: number;
}

export interface RlResetResponse {
  observation: number[];
  info: RlInfo;
}

export interface RlStepResponse {
  observation: number[];
  reward: number;
  terminated: boolean;
  truncated: boolean;
  info: RlInfo;
}

export interface RlHealth {
  protocolVersion: string;
  ready: boolean;
  fullReady: boolean;
  observationSize: number;
  actionNvec: readonly number[];
  actionTicks: number;
  actionTickMode: string;
  featureNames: readonly string[];
  tasks: readonly {
    id: string;
    stages: readonly string[];
    observationSize: number;
    actionNvec: readonly number[];
    featureNames: readonly string[];
  }[];
  ownerActive: boolean;
  server: { host: string; port: number };
  isolated: boolean;
  reason: string | null;
}

export interface RlJournalRecord {
  episodeId: string;
  stepId: number;
  seed: number;
  task: RlTask;
  stage: RlStage;
  reward: number;
  terminated: boolean;
  truncated: boolean;
  reason: string | null;
  at: number;
}

interface TargetSnapshot {
  x: number;
  y: number;
  z: number;
}

interface EpisodeState {
  episodeId: string;
  serial: number;
  seed: number;
  task: RlTask;
  stage: RlStage;
  clientId: string;
  taskId: string;
  channel: EpisodeChannel;
  targetUuid: string;
  targetEntityId: number;
  targetHeight: number;
  targetLastPos: TargetSnapshot;
  /** navigate only: deterministic goal and course for this episode. */
  goal: NavPoint | null;
  course: NavCourse | null;
  initialGoalDistance: number;
  prevGoalDistance: number;
  success: boolean;
  fell: boolean;
  stepId: number;
  episodeTicks: number;
  startedAt: number;
  lastAttackTick: number;
  lastLegalAttackTick: number;
  attackedTarget: boolean;
  targetDead: boolean;
  targetGone: boolean;
  killConfirmed: boolean;
  selfHealth: number;
  targetHealth: number;
  /** combat only */
  opponent: RlCombatOpponent | null;
  loadout: RlCombatLoadout;
  targetMaxHealth: number;
  targetArmorPoints: number;
  targetWeaponClass: number;
  expectedDamagePerHit: number;
  estimatedTargetHealth: number;
  targetHitsLanded: number;
  targetHealthUncertainty: number;
  lastTargetSwingTick: number;
  lastTargetHitTick: number;
  lastProjectileTick: number;
  projectileEntityId: number | null;
  projectileLastPos: TargetSnapshot | null;
  projectileVelocity: TargetSnapshot | null;
  projectileSpawnTick: number;
  targetAttackIntervals: number[];
  combatEvents: CombatEvent[];
  recentTargetDamageFair: number;
  lastSelfDamage: number;
  lastTargetDamage: number;
  oldDistance: number;
  died: boolean;
  outOfArena: boolean;
  terminal: boolean;
  terminalReason: string | null;
  shieldActive: boolean;
  usingItem: boolean;
  useStartTick: number;
  activeItemClass: 'sword' | 'bow' | 'other';
  lastReleaseTick: number;
  projectileInFlight: boolean;
  controlTicks: number;
}

interface CachedStep {
  episodeId: string;
  stepId: number;
  actionKey: string;
  response: RlStepResponse;
}

function round4(value: number): number {
  return Math.round(value * 10000) / 10000;
}

/** LCG from spec 10.2: state = 1664525*state + 1013904223 (low 32 bits). */
export function createLcg(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export interface LcgSpawn {
  x: number;
  z: number;
  y: 80;
  r1: number;
  r2: number;
  r3: number;
  theta: number;
  range: number;
}

/** Deterministic spawn geometry, rounded to four decimals at y=80. */
export function lcgSpawn(
  seed: number,
  options: { minRange?: number; maxRange?: number } = {},
): LcgSpawn {
  const next = createLcg(seed);
  const r1 = next();
  const r2 = next();
  const r3 = next();
  const theta = (2 * r1 - 1) * Math.PI;
  const minRange = options.minRange ?? 2.5;
  const maxRange = options.maxRange ?? 4;
  const range = minRange + (maxRange - minRange) * r2;
  return {
    x: round4(0.5 - Math.sin(theta) * range),
    z: round4(0.5 - Math.cos(theta) * range),
    y: 80,
    r1,
    r2,
    r3,
    theta,
    range,
  };
}

function finiteOr(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function wrapPi(angle: number): number {
  let value = angle;
  while (value > Math.PI) value -= 2 * Math.PI;
  while (value < -Math.PI) value += 2 * Math.PI;
  return value;
}

function bareName(item: any): string | null {
  if (!item || typeof item.name !== 'string') return null;
  return item.name.startsWith('minecraft:') ? item.name.slice('minecraft:'.length) : item.name;
}

function actionKey(action: readonly number[]): string {
  return action.join(',');
}

function cloneResponse<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

export function parseUuid(text: string): string | null {
  const dashed = /[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}/.exec(text);
  if (dashed) return dashed[0].toLowerCase();
  // Minecraft 1.21.6 answers `data get entity <selector> UUID` with an int
  // array: `[I; 723619576, -873184567, -1796739271, -905544689]`. Two signed
  // 32-bit halves per 64-bit half, big-endian.
  const asInts = /\[\s*I;\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]/.exec(text);
  if (!asInts) return null;
  const hex = asInts
    .slice(1, 5)
    .map((raw) => (Number(raw) >>> 0).toString(16).padStart(8, '0'))
    .join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20, 32)}`;
}

export function parseHealthText(text: string): number | null {
  const labeled = /Health:\s*(-?\d+(?:\.\d+)?)/i.exec(text);
  if (labeled) {
    const value = Number(labeled[1]);
    return Number.isFinite(value) ? value : null;
  }
  const bare = /(-?\d+(?:\.\d+)?)f?\s*$/.exec(text.trim());
  if (bare) {
    const value = Number(bare[1]);
    return Number.isFinite(value) ? value : null;
  }
  return null;
}

export function parsePositionText(text: string): TargetSnapshot | null {
  // `data get entity <uuid> Pos` answers with the bare list
  // `[x d, y d, z d]`; accept an explicit `Pos:` prefix as well.
  const match =
    /Pos:\s*\[\s*(-?\d+(?:\.\d+)?)d?,\s*(-?\d+(?:\.\d+)?)d?,\s*(-?\d+(?:\.\d+)?)d?\s*\]/i.exec(text) ??
    /\[\s*(-?\d+(?:\.\d+)?)d?,\s*(-?\d+(?:\.\d+)?)d?,\s*(-?\d+(?:\.\d+)?)d?\s*\]/i.exec(text);
  if (!match) return null;
  const x = Number(match[1]);
  const y = Number(match[2]);
  const z = Number(match[3]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
  return { x, y, z };
}

export class RlEpisodeController {
  private readonly deps: RlControllerDeps;
  private readonly now: () => number;
  private readonly playerName: string;
  private readonly ownershipTimeoutMs: number;
  private readonly spawnTimeoutMs: number;
  private readonly maxEpisodeWallMs: number;
  private readonly rconTarget: RlRconTarget;

  private ownerClientId: string | null = null;
  private episode: EpisodeState | null = null;
  private cache: CachedStep | null = null;
  private busy = false;
  private serial = 0;

  /**
   * Deliberately NOT reset by `reset()`: section 10.3 documents that the
   * `attackIssued` feature can carry over from the previous episode. A step
   * clears it before issuing a new action.
   */
  private actionIssued = false;

  private physicsTicks = 0;
  private diedSinceReset = false;
  /** The training arena is prepared once per bridge process (spec 10.1). */
  private arenaPrepared = false;
  /** Which task's static geometry is currently built into the arena. */
  private preparedTask: RlTask | null = null;
  private readonly journal: RlJournalRecord[] = [];
  private readonly journalIds = new Set<string>();
  private readonly unsubscribers: Array<() => void> = [];
  private visibleFallbackWarned = false;

  constructor(deps: RlControllerDeps) {
    this.deps = deps;
    this.now = deps.now ?? Date.now;
    this.playerName = deps.playerName ?? deps.bot.username ?? 'RLFighter';
    this.ownershipTimeoutMs = deps.ownershipTimeoutMs ?? RL_OWNERSHIP_TIMEOUT_MS;
    this.spawnTimeoutMs = deps.spawnTimeoutMs ?? 10000;
    this.maxEpisodeWallMs = deps.maxEpisodeWallMs ?? RL_MAX_EPISODE_WALL_MS;
    this.rconTarget = {
      host: deps.rconTarget?.host ?? RL_TRAINING_RCON.host,
      port: deps.rconTarget?.port ?? RL_TRAINING_RCON.port,
      password: deps.rconTarget?.password ?? '',
    };
    this.subscribeBody();
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * One-time arena preparation on the training server (spec 10.1). Reset never
   * rebuilds the whole world; the platform, walls, gamerules and spawn point are
   * created once and only entities/items are reset per episode.
   */
  private async prepareArena(): Promise<void> {
    const commands = [
      'gamerule doDaylightCycle false',
      'gamerule doWeatherCycle false',
      'gamerule doMobSpawning false',
      'gamerule doPatrolSpawning false',
      'gamerule doTraderSpawning false',
      'gamerule doFireTick false',
      'gamerule naturalRegeneration false',
      'gamerule keepInventory true',
      'gamerule mobGriefing false',
      'time set midnight',
      'weather clear',
      'difficulty normal',
      'setworldspawn 0 80 0',
      'forceload add -16 -16 16 16',
      'fill -12 79 -12 12 79 12 minecraft:stone',
      'fill -12 80 -12 12 84 12 minecraft:air',
      'fill -12 80 -12 -12 83 12 minecraft:barrier',
      'fill 12 80 -12 12 83 12 minecraft:barrier',
      'fill -12 80 -12 12 83 -12 minecraft:barrier',
      'fill -12 80 12 12 83 12 minecraft:barrier',
      `spawnpoint ${this.playerName} 0 80 0`,
      `tp ${this.playerName} 0.5 80 0.5`,
    ];
    for (const command of commands) {
      await this.rcon(command);
    }
    await this.waitTicks(5);
    // Never teleport the body onto a missing platform: a fall into the void
    // kills it and (with respawn:false) wedges the next bridge start.
    const platform = await this.rcon('execute if block 0 79 0 minecraft:stone');
    if (!platform.includes('Test passed')) {
      throw new RlUnavailableError('arena platform missing after prepare');
    }
    this.arenaPrepared = true;
  }

  /**
   * Ensures the static arena matches the requested task, then rebuilds the
   * deterministic navigation course for this seed. Switching tasks re-runs the
   * common preparation, which clears the previous task's geometry.
   */
  private async ensureArena(task: RlTask, seed: number): Promise<void> {
    if (!this.arenaPrepared || this.preparedTask !== task) {
      await this.prepareArena();
      if (task === 'combat') {
        // Trees give low-defense loadouts a line-of-sight break against
        // skeleton arrows. Trunks stop arrows; the canopy breaks vision.
        // Bounded to the combat arena only.
        // Tree trunks at the four corners act as arrow cover for low-defense
        // loadouts; canopy trees were tested and blocked movement more than
        // they helped, so keep the compact trunk cover.
        // Cardinal positions keep the trunks out of the target spawn ring:
        // the ring is centred at (0.5, 0.5) with radius 4.5-5.5, so corners at
        // (+/-4, +/-4) were ~4.95 away and could spawn a skeleton inside a
        // trunk. These trunks are ~3.5 from the centre.
        for (const [x, z] of [[-4, 0], [4, 0], [0, -4], [0, 4]]) {
          await this.rcon(`fill ${x} 80 ${z} ${x} 82 ${z} minecraft:oak_log`);
        }
      }
      this.preparedTask = task;
    }
    if (task !== 'navigate') return;
    const course = buildNavCourse(seed);
    for (const command of course.commands) {
      await this.rcon(command);
    }
    await this.waitTicks(2);
    for (const x of [-10, 9]) {
      const support = await this.rcon(`execute if block ${x} 79 0 minecraft:stone`);
      if (!support.includes('Test passed')) {
        throw new RlUnavailableError(`navigation course support missing at x=${x}`);
      }
    }
  }

  async reset(req: ResetRequest): Promise<RlResetResponse> {
    return this.withMutation(async () => {
      // A navigation fall (or any death) can leave the body dead before the
      // readiness check; explicit respawn is the only accepted recovery and
      // must run before `readiness()` rejects the reset with 503.
      await this.ensureAlive();
      const readiness = this.readiness();
      if (!readiness.ready) throw new RlUnavailableError(readiness.reason ?? 'rl bridge not ready');
      if (this.ownerClientId && this.ownerClientId !== req.clientId) {
        throw new RlConflictError('training session is owned by another client');
      }
      // Documented gap: a failed reset may leave the HTTP owner held; only a
      // matching-client stop (or a restart) releases it.
      this.ownerClientId = req.clientId;

      await this.stopEpisode('reset');
      this.cache = null;

      const seed = req.seed ?? 42;
      const task: RlTask = req.task ?? 'duel';
      const stage: RlStage = task === 'navigate' ? 'stationary' : (req.stage ?? 'stationary');
      const opponent: RlCombatOpponent | null =
        task === 'combat' ? (req.opponent ?? 'zombie') : null;
      if (req.loadout !== undefined && !isRlCombatLoadout(req.loadout)) {
        throw new RlBadRequestError('loadout must be {weapon, shield, armor}');
      }
      const loadout: RlCombatLoadout = req.loadout ?? RL_DEFAULT_COMBAT_LOADOUT;
      if (!Number.isSafeInteger(seed) || seed < 0) throw new RlBadRequestError('seed must be a non-negative safe integer');
      await this.ensureArena(task, seed);
      if (task === 'navigate') {
        return this.resetNavigate(seed, req.clientId);
      }
      // A pursuit target that is already active during setup can hit the body
      // before the episode starts (opening at 12.6 HP instead of 20). Spawn it
      // further away and keep it frozen until the kit/aim are confirmed; AI is
      // enabled just before the first observation.
      const spawn = lcgSpawn(
        seed,
        stage === 'pursuit' || task === 'combat'
          ? { minRange: RL_CURRICULUM_SPAWN_MIN, maxRange: RL_CURRICULUM_SPAWN_MAX }
          : undefined,
      );

      // 1) Kill only RL-tagged targets and arena items; never touch the rest of
      //    the world.
      await this.rcon(`kill @e[tag=mc_rl_target]`);
      await this.rcon(`kill @e[type=minecraft:item,x=-12,y=79,z=-12,dx=24,dy=5,dz=24]`);

      // 2) Explicit respawn only when the body is dead/invalid. Auto-respawn is
      //    disabled for the training bot so the death latch survives.
      const entityInvalid = (this.bot as any).entity == null || (this.bot as any).entity?.isValid === false;
      const healthNow = finiteOr((this.bot as any).health, 0);
      if (healthNow <= 0 || this.diedSinceReset || entityInvalid) {
        await this.respawnExplicit();
      }

      // 3) Fix the player state.
      await this.rcon(`effect clear ${this.playerName}`);
      await this.rcon(`gamemode survival ${this.playerName}`);
      await this.rcon(`tp ${this.playerName} 0.5 80 0.5`);
      await this.rcon(`effect give ${this.playerName} minecraft:instant_health 1 10 true`);
      await this.rcon(`effect give ${this.playerName} minecraft:saturation 1 10 true`);
      await this.rcon(`clear ${this.playerName}`);
      const kit = [
        loadout.weapon === 'fist' ? null : loadout.weapon,
        loadout.shield ? 'shield' : null,
        loadout.armor === 'none' ? null : loadout.armor,
      ].filter((item): item is string => item !== null);
      for (const item of kit) {
        await this.rcon(`give ${this.playerName} minecraft:${item} 1`);
      }
      if (kit.length > 0) await this.waitForInventory(kit);
      await this.waitTicks(1);
      await this.waitForTeleport();
      await this.equipPlayer(loadout);
      // Combat opponents are vanilla mobs: keep the arena at night so zombies
      // and skeletons do not burn and spiders stay hostile.
      if (task === 'combat') {
        await this.rcon(`time set midnight`);
        await this.rcon(`gamerule doDaylightCycle false`);
      }

      // 4) Summon exactly one tagged zombie at the deterministic point. It is
      //    frozen during reset for both stages and only released for pursuit
      //    after the kit, aim and target health are confirmed.
      const known = new Set(Object.keys((this.bot as any).entities ?? {}).map((id) => Number(id)));
      const targetType = opponent ?? 'zombie';
      await this.rcon(
        `summon minecraft:${targetType} ${spawn.x} 80 ${spawn.z} ` +
          `{Tags:["mc_rl_target"],PersistenceRequired:1b,Silent:1b,NoAI:1b,DeathLootTable:"minecraft:empty"}`,
      );
      await this.waitTicks(3);
      const target = this.adoptTarget(known, spawn, targetType);
      const targetAudit = await this.rcon(
        `data get entity @e[tag=mc_rl_target,limit=1] UUID`,
      );
      const targetUuid = parseUuid(targetAudit);
      if (!targetUuid) throw new RlConflictError('target uuid unconfirmed');
      const posText = await this.rcon(`data get entity ${targetUuid} Pos`);
      const targetPos = parsePositionText(posText);
      if (!targetPos || Math.hypot(targetPos.x - spawn.x, targetPos.y - 80, targetPos.z - spawn.z) > 1.5) {
        throw new RlConflictError('target position unconfirmed');
      }

      // 5) Equip the target and confirm the equipment via RCON. Combat
      //    opponents keep their observable kit: zombie is the armoured melee
      //    baseline, skeleton gets a bow, creeper is unarmed.
      if (opponent === 'skeleton') {
        await this.rcon(`item replace entity ${targetUuid} weapon.mainhand with minecraft:bow`);
        const targetEquipment = await this.rcon(`data get entity ${targetUuid} equipment`);
        if (!targetEquipment.includes('bow')) {
          throw new RlConflictError('skeleton bow unconfirmed');
        }
      }
      // 6) Initial look: idealYaw +- pi/3 around the target.
      const botPos = this.botPosition();
      const idealYaw = Math.atan2(-(spawn.x - botPos.x), -(spawn.z - botPos.z));
      const initialYaw = idealYaw + (2 * spawn.r3 - 1) * (Math.PI / 3);
      await aimBody(this.bot, initialYaw, 0);
      await this.waitTicks(2);

      // 6b) Release the frozen target only after setup. It starts 4.5..5.5
      //     blocks away, so the first policy decision is not taken while the
      //     opponent is already in melee/aim range.
      if (stage === 'pursuit' || task === 'combat') {
        await this.rcon(`data merge entity ${targetUuid} {NoAI:0b}`);
        await this.waitTicks(1);
      }

      // 7) Read back the player's own sword and off-hand slot 45.
      this.requirePlayerEquipment(loadout);

      // 8) Authoritative target health before the episode exists.
      const healthText = await this.rcon(`data get entity ${targetUuid} Health`);
      const targetHealth = parseHealthText(healthText);
      if (targetHealth == null || !Number.isFinite(targetHealth)) {
        throw new RlConflictError('target health unconfirmed');
      }

      // 9) Episode identity, then body ownership; only then return.
      const selfHealthAfterSetup = Math.max(0, finiteOr((this.bot as any).health, healthNow));
      const serial = ++this.serial;
      const episodeId = `rl-${serial}-${seed}`;
      const taskId = `rl-task-${serial}-${seed}`;
      const channel = new EpisodeChannel(episodeId);
      const episode: EpisodeState = {
        episodeId,
        serial,
        seed,
        task: task === 'combat' ? 'combat' : 'duel',
        stage: task === 'combat' ? 'pursuit' : stage,
        clientId: req.clientId,
        taskId,
        channel,
        targetUuid,
        targetEntityId: target.id,
        targetHeight: finiteOr(target.height, opponent ? RL_COMBAT_STATS[opponent].height : 1.8),
        targetLastPos: { x: spawn.x, y: 80, z: spawn.z },
        opponent,
        loadout,
        targetMaxHealth: opponent ? RL_COMBAT_STATS[opponent].maxHealth : 20,
        targetArmorPoints: opponent ? RL_COMBAT_STATS[opponent].armorPoints : 0,
        targetWeaponClass: opponent ? RL_COMBAT_STATS[opponent].weaponClass : 0,
        expectedDamagePerHit: opponent
          ? (RL_WEAPON_STATS[loadout.weapon]?.damage ?? 1) *
            (1 - Math.min(20, RL_COMBAT_STATS[opponent].armorPoints) / 25)
          : 0,
        goal: null,
        course: null,
        initialGoalDistance: 0,
        prevGoalDistance: 0,
        success: false,
        fell: false,
        stepId: 0,
        episodeTicks: 0,
        startedAt: this.now(),
        lastAttackTick: this.tick() - RL_ATTACK_COOLDOWN_TICKS,
        lastLegalAttackTick: -1000,
        attackedTarget: false,
        targetDead: false,
        targetGone: false,
        killConfirmed: false,
        selfHealth: selfHealthAfterSetup,
        targetHealth,
        estimatedTargetHealth: 1,
        targetHitsLanded: 0,
        targetHealthUncertainty: 0.2,
        lastTargetSwingTick: -1000,
        lastTargetHitTick: -1000,
        lastProjectileTick: -1000,
        projectileEntityId: null,
        projectileLastPos: null,
        projectileVelocity: null,
        projectileSpawnTick: -1000,
        targetAttackIntervals: [],
        combatEvents: [],
        recentTargetDamageFair: 0,
        lastSelfDamage: 0,
        lastTargetDamage: 0,
        oldDistance: 0,
        died: false,
        outOfArena: false,
        terminal: false,
        terminalReason: null,
        shieldActive: false,
        usingItem: false,
        useStartTick: -1000,
        activeItemClass: 'sword',
        lastReleaseTick: -1000,
        projectileInFlight: false,
        controlTicks: 0,
      };
      this.episode = episode;
      await this.acquireBody(episode);

      this.diedSinceReset = false;
      const distance = this.distanceToTarget(episode);
      episode.oldDistance = distance;
      const observation = this.buildObservation(episode);
      const info = this.buildInfo(episode, {
        rewardComponents: this.zeroComponents(),
        controlTicks: 0,
        terminated: false,
        truncated: false,
        reason: null,
      });
      this.log('rl reset complete', {
        episodeId,
        seed,
        stage: task === 'combat' ? 'pursuit' : stage,
        opponent,
        spawnX: spawn.x,
        spawnZ: spawn.z,
        targetUuid,
        targetHealth,
      });
      return { observation, info };
    });
  }

  /**
   * Navigation reset: the seeded course was rebuilt in `ensureArena`; this only
   * places the body on the start pad and takes body ownership (no target, no
   * kit). The goal, course and initial distance are part of the episode state.
   */
  private async resetNavigate(seed: number, clientId: string): Promise<RlResetResponse> {
    const course = buildNavCourse(seed);
    const { start, goal } = course;

    await this.rcon(`kill @e[tag=mc_rl_target]`);
    await this.rcon(`kill @e[type=minecraft:item,x=-12,y=79,z=-12,dx=24,dy=5,dz=24]`);

    await this.ensureAlive();

    await this.rcon(`effect clear ${this.playerName}`);
    await this.rcon(`gamemode survival ${this.playerName}`);
    await this.rcon(`clear ${this.playerName}`);
    await this.rcon(`tp ${this.playerName} ${start.x} ${start.y} ${start.z}`);
    await this.rcon(`effect give ${this.playerName} minecraft:instant_health 1 10 true`);
    await this.rcon(`effect give ${this.playerName} minecraft:saturation 1 10 true`);
    await this.waitTicks(2);
    await this.waitForTeleportTo(start, 1.6);

    const botPos = this.botPosition();
    const yaw = Math.atan2(-(goal.x - botPos.x), -(goal.z - botPos.z));
    await aimBody(this.bot, yaw, 0);
    await this.waitTicks(1);

    const selfHealthAfterSetup = Math.max(0, finiteOr((this.bot as any).health, 0));
    const serial = ++this.serial;
    const episodeId = `rl-${serial}-${seed}`;
    const taskId = `rl-task-${serial}-${seed}`;
    const channel = new EpisodeChannel(episodeId);
    const distance = navDistance(this.botPosition(), goal);
    const episode: EpisodeState = {
      episodeId,
      serial,
      seed,
      task: 'navigate',
      stage: 'stationary',
      clientId,
      taskId,
      channel,
      targetUuid: '',
      targetEntityId: -1,
      targetHeight: 0,
      targetLastPos: { x: goal.x, y: goal.y, z: goal.z },
      goal,
      course,
      initialGoalDistance: distance,
      prevGoalDistance: distance,
      success: false,
      fell: false,
      stepId: 0,
      episodeTicks: 0,
      startedAt: this.now(),
      lastAttackTick: 0,
      lastLegalAttackTick: -1000,
      attackedTarget: false,
      targetDead: false,
      targetGone: false,
      killConfirmed: false,
      selfHealth: selfHealthAfterSetup,
      targetHealth: 0,
      opponent: null,
      loadout: RL_DEFAULT_COMBAT_LOADOUT,
      targetMaxHealth: 20,
      targetArmorPoints: 0,
      targetWeaponClass: 0,
      expectedDamagePerHit: 0,
      estimatedTargetHealth: 1,
      targetHitsLanded: 0,
      targetHealthUncertainty: 0.2,
      lastTargetSwingTick: -1000,
      lastTargetHitTick: -1000,
      lastProjectileTick: -1000,
      projectileEntityId: null,
      projectileLastPos: null,
      projectileVelocity: null,
      projectileSpawnTick: -1000,
      targetAttackIntervals: [],
      combatEvents: [],
      recentTargetDamageFair: 0,
      lastSelfDamage: 0,
      lastTargetDamage: 0,
      oldDistance: 0,
      died: false,
      outOfArena: false,
      terminal: false,
      terminalReason: null,
      shieldActive: false,
      usingItem: false,
      useStartTick: -1000,
      activeItemClass: 'sword',
      lastReleaseTick: -1000,
      projectileInFlight: false,
      controlTicks: 0,
    };
    this.episode = episode;
    await this.acquireBody(episode);
    this.diedSinceReset = false;

    const observation = this.buildObservation(episode);
    const info = this.buildInfo(episode, {
      rewardComponents: this.zeroComponents(),
      controlTicks: 0,
      terminated: false,
      truncated: false,
      reason: null,
    });
    this.log('rl navigate reset complete', {
      episodeId,
      seed,
      goalX: goal.x,
      goalZ: goal.z,
      startX: start.x,
      startZ: start.z,
    });
    return { observation, info };
  }

  /** Registers the episode channel, submits the body-owning task and waits. */
  private async acquireBody(episode: EpisodeState): Promise<void> {
    const { channel, episodeId, taskId } = episode;
    registerPendingEpisodeChannel(channel);
    const submission: TaskSubmission = {
      taskId,
      skillId: RL_EPISODE_SKILL_ID,
      params: {},
      priority: PRIORITY.Plan,
      origin: 'rl',
      sessionId: this.safeSessionId(),
      intentRevision: this.safeIntentRevision(),
    };
    let outcome: SubmitOutcome = { accepted: false, status: 'unavailable', reasons: ['not submitted'] };
    // A terminal episode releases its scheduler task asynchronously. A reset
    // issued immediately after kill/death can otherwise race the release and
    // fail with a spurious 409; retry briefly before giving up.
    for (let attempt = 0; attempt < 12; attempt += 1) {
      try {
        outcome = this.deps.scheduler.submit(submission);
      } catch (err) {
        outcome = { accepted: false, status: 'unavailable', reasons: [this.errorText(err)] };
      }
      if (outcome.accepted) break;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    if (!outcome.accepted) {
      discardPendingEpisodeChannel(episodeId);
      this.episode = null;
      throw new RlConflictError('body ownership not acquired', outcome.reasons);
    }
    try {
      await channel.waitReady(this.ownershipTimeoutMs);
      if (!channel.isReady() || channel.isClosed()) throw new Error('episode skill did not claim the channel');
    } catch (err) {
      discardPendingEpisodeChannel(episodeId);
      this.episode = null;
      try {
        this.deps.scheduler.cancel({ taskId, reason: 'rl-reset-ownership-timeout' });
      } catch {
        // ignore
      }
      releaseRlBody(this.bot);
      throw new RlUnavailableError(`body ownership not acquired: ${this.errorText(err)}`);
    }
  }

  async step(req: StepRequest): Promise<RlStepResponse> {
    return this.withMutation(async () => {
      if (this.ownerClientId && this.ownerClientId !== req.clientId) {
        throw new RlConflictError('training session is owned by another client');
      }
      if (!this.ownerClientId) throw new RlConflictError('training session has no owner; reset first');
      const readiness = this.readiness();
      if (!readiness.ready) throw new RlUnavailableError(readiness.reason ?? 'rl bridge not ready');
      const episode = this.episode;
      if (!episode || episode.episodeId !== req.episodeId) {
        throw new RlConflictError('stale episode');
      }
      const action = validateAction(
        req.action,
        episode.task === 'combat' ? RL_ACTION_NVEC_COMBAT : RL_ACTION_NVEC,
      );
      if (!action.ok) throw new RlBadRequestError('invalid action', action.reasons);
      const value = action.value;
      const key = actionKey(value);
      // Duplicate replay: same episode + step + action returns the cached
      // response without issuing a new action.
      if (this.cache && this.cache.episodeId === req.episodeId && this.cache.stepId === req.stepId) {
        if (this.cache.actionKey === key) return cloneResponse(this.cache.response);
        throw new RlConflictError('conflicting replay for the same stepId');
      }
      if (req.stepId !== episode.stepId + 1) {
        throw new RlConflictError(`out-of-order stepId: expected ${episode.stepId + 1}, got ${req.stepId}`);
      }
      if (episode.terminal) throw new RlConflictError('episode already terminated');

      // The body can die between two steps, which closes the episode skill
      // channel before the next action arrives. That is a real terminal death,
      // not an unknown transport failure: return it so the env can finish.
      const actionTicks = episode.task === 'combat' ? RL_COMBAT_ACTION_TICKS : RL_ACTION_TICKS;
      if (episode.channel.isClosed()) {
        const healthNow = this.currentSelfHealth(episode);
        if (episode.died || healthNow <= 0 || (this.bot as any)?.entity == null) {
          episode.stepId = req.stepId;
          episode.episodeTicks += actionTicks;
          episode.died = true;
          episode.selfHealth = 0;
          episode.terminal = true;
          episode.terminalReason = 'death';
          const components = this.zeroComponents();
          components.selfDamage = -0.3 * 20;
          components.deathOrArena = -5;
          components.timeCost = -0.01;
          components.total = Object.values(components).reduce((sum, value) => sum + value, 0);
          const observation = this.buildObservation(episode);
          const info = this.buildInfo(episode, {
            rewardComponents: components,
            controlTicks: actionTicks,
            terminated: true,
            truncated: false,
            reason: 'death',
          });
          const response = {
            observation,
            reward: components.total,
            terminated: true,
            truncated: false,
            info,
          };
          this.cache = { episodeId: episode.episodeId, stepId: req.stepId, actionKey: key, response };
          this.recordJournal(response, episode);
          return cloneResponse(response);
        }
      }

      const response =
        episode.task === 'navigate'
          ? await this.runNavigateStep(episode, req.stepId, value)
          : await this.runDuelStep(episode, req.stepId, value);
      this.cache = { episodeId: episode.episodeId, stepId: req.stepId, actionKey: key, response };
      if (response.terminated || response.truncated) {
        this.recordJournal(response, episode);
      }
      return cloneResponse(response);
    });
  }

  async stop(clientId: string): Promise<{ stopped: true }> {
    return this.withMutation(async () => {
      if (this.ownerClientId && this.ownerClientId !== clientId) {
        throw new RlConflictError('training session is owned by another client');
      }
      await this.stopEpisode('stop');
      this.ownerClientId = null;
      this.cache = null;
      return { stopped: true };
    });
  }

  health(): RlHealth {
    const readiness = this.readiness();
    const episode = this.episode;
    return {
      protocolVersion: RL_PROTOCOL_VERSION,
      ready: readiness.ready,
      fullReady: readiness.ready && this.arenaPrepared && (episode == null || !episode.terminal),
      observationSize: RL_OBSERVATION_SIZE,
      actionNvec: [...RL_ACTION_NVEC],
      actionTicks: RL_ACTION_TICKS,
      actionTickMode: RL_ACTION_TICK_MODE,
      featureNames: [...RL_FEATURE_NAMES],
      tasks: RL_TASK_INFO.map((task) => ({
        id: task.id,
        stages: [...task.stages],
        observationSize: task.observationSize,
        actionNvec: [...task.actionNvec],
        featureNames: [...task.featureNames],
      })),
      ownerActive: this.ownerClientId !== null,
      server: this.deps.server ?? { host: RL_TRAINING_SERVER.host, port: RL_TRAINING_SERVER.port },
      isolated: true,
      reason: readiness.reason ?? (episode?.terminal ? `episode_terminal:${episode.terminalReason ?? 'unknown'}` : null),
    };
  }

  /** Test/observation hook: terminal journal (capped, deduplicated by episode). */
  journalEntries(): readonly RlJournalRecord[] {
    return this.journal.slice();
  }

  journalSize(): number {
    return this.journal.length;
  }

  /** Detaches bot event handlers (used by tests and graceful shutdown). */
  close(): void {
    for (const off of this.unsubscribers.splice(0)) {
      try {
        off();
      } catch {
        // ignore
      }
    }
  }

  // -------------------------------------------------------------------------
  // Step execution
  // -------------------------------------------------------------------------

  private async runDuelStep(episode: EpisodeState, stepId: number, action: number[]): Promise<RlStepResponse> {
    const [
      forwardHead = 0,
      strafeHead = 0,
      yawHead,
      pitchHead,
      attackHead = 0,
      shieldHead = 0,
      jumpHead = 0,
      sprintHead = 0,
      useHead = 0,
    ] = action;
    // Combat uses the centred 9-head layout (yaw 3 / pitch 1 = neutral);
    // duel/navigation keep the legacy zero-at-index-0 layout (spec 10.4).
    const yawDeltaDeg = yawDeltaDegFor(episode.task, yawHead);
    const pitchDeltaDeg = pitchDeltaDegFor(episode.task, pitchHead);
    const combatUse = episode.task === 'combat' ? useHead : 0;
    const shielding =
      episode.task === 'combat'
        ? episode.loadout.shield && shieldHead === 1 && combatUse === 0
        : shieldHead === 1 && combatUse === 0;

    const channel = episode.channel;
    if (channel.isClosed()) throw new RlConflictError('episode body ownership is gone');

    const selfAtStart = this.currentSelfHealth(episode);
    const targetAtStart = episode.targetHealth;
    const targetHitsAtStart = episode.targetHitsLanded;
    const oldDistance = this.distanceToTarget(episode);
    episode.controlTicks = 0;
    this.actionIssued = false;

    const actionTicks = episode.task === 'combat' ? RL_COMBAT_ACTION_TICKS : RL_ACTION_TICKS;
    let invalidAttack = false;
    let controlTicks = 0;
    try {
      // Clear stale controls/actionIssued before the new action. The shield
      // state is carried over between steps on purpose: deactivating it in the
      // gap between two steps gives the zombie a free hit. It is switched
      // explicitly to the new action's value and released when the episode ends.
      if (shielding !== episode.shieldActive) {
        await this.send(channel, { kind: 'shield', on: shielding });
        episode.shieldActive = shielding;
      }

      if (episode.task === 'combat') {
        if (useHead === 1 && (episode.loadout as { weapon?: string }).weapon === 'bow') {
          if (episode.activeItemClass !== 'bow') {
            await this.send(channel, { kind: 'equip', item: 'bow' }, 2000);
            episode.activeItemClass = 'bow';
          }
          if (!episode.usingItem) episode.useStartTick = this.tick();
          await this.send(channel, { kind: 'use', on: true }, 2000);
          episode.usingItem = true;
        } else if (useHead === 2 && (episode.loadout as { weapon?: string }).weapon === 'bow') {
          if (episode.usingItem) {
            await this.send(channel, { kind: 'use', on: false }, 2000);
            episode.usingItem = false;
          }
          episode.lastReleaseTick = this.tick();
          episode.projectileInFlight = true;
        } else {
          if (episode.usingItem) {
            await this.send(channel, { kind: 'use', on: false }, 2000);
            episode.usingItem = false;
          }
          if (episode.activeItemClass !== 'sword') {
            await this.send(channel, { kind: 'equip', item: 'iron_sword' }, 2000);
            episode.activeItemClass = 'sword';
          }
        }
      }

      // Non-force look increments; skip a zero-delta round-trip.
      if (yawDeltaDeg !== 0 || pitchDeltaDeg !== 0) {
        await this.send(channel, { kind: 'look', yawDeltaDeg, pitchDeltaDeg });
      }

      // Movement held for the whole step.
      await this.send(channel, {
        kind: 'controls',
        forward: forwardHead === 1,
        back: forwardHead === 2,
        left: strafeHead === 1,
        right: strafeHead === 2,
        jump: jumpHead === 1,
        sprint: sprintHead === 1,
      });
      // Attack decision: one legal single attack at most.
      if (attackHead === 1) {
        const legality =
          combatUse !== 0 || episode.activeItemClass !== 'sword'
            ? { ok: false as const, reason: 'not_melee' }
            : this.attackLegality(episode, shielding);
        if (!legality.ok) {
          invalidAttack = true;
          this.log('rl: invalid attack', { episodeId: episode.episodeId, reason: legality.reason });
        } else {
          // Mark the attribution window before the packets go out: the kill
          // event can arrive while `attack` is still resolving.
          episode.attackedTarget = true;
          episode.lastLegalAttackTick = this.tick();
          const result = await channel.request({ kind: 'attack', targetId: legality.targetId }, 2000);
          if (result.attackIssued === true) {
            this.actionIssued = true;
            episode.lastAttackTick = this.tick();
          } else {
            episode.attackedTarget = false;
            episode.lastLegalAttackTick = -1000;
            invalidAttack = true;
          }
        }
      }

      // Hold for at least 4 real physics ticks; death/target-dead may interrupt
      // early, but accounting still credits at least RL_ACTION_TICKS.
      const tickBefore = this.tick();
      const wait = await this.send(
        channel,
        { kind: 'waitTicks', ticks: actionTicks, targetId: episode.targetEntityId },
        5000,
      );
      const tickAfter = this.tick();
      controlTicks = Math.max(0, tickAfter - tickBefore, wait.controlTicks ?? 0);
      episode.episodeTicks += Math.max(actionTicks, controlTicks);
      episode.controlTicks = controlTicks;
    } catch (err) {
      // A command can fail because the body died (or the target vanished)
      // while the command was in flight; that is a real terminal outcome, not
      // an unknown effect. Only genuinely unexplained failures stay fatal.
      const healthNow = finiteOr((this.bot as any).health, 0);
      const entity = (this.bot as any).entity;
      const deadNow =
        episode.died ||
        healthNow <= 0 ||
        this.diedSinceReset ||
        entity == null ||
        entity?.isValid === false;
      const killNow = episode.killConfirmed;
      const lostNow = !killNow && !deadNow && (episode.targetDead || episode.targetGone);
      this.releaseEpisodeBody(episode, deadNow ? 'death-during-control' : 'control-error');
      if (killNow || deadNow || lostNow) {
        episode.stepId = stepId;
        episode.episodeTicks += actionTicks;
        episode.controlTicks = actionTicks;
        if (deadNow) {
          episode.died = true;
          episode.selfHealth = 0;
        }
        const reason = killNow ? 'kill' : deadNow ? 'death' : 'target-lost-unconfirmed';
        const terminated = killNow || deadNow;
        const truncated = !terminated;
        const components: Record<string, number> = {
          targetDamage: 0,
          selfDamage: deadNow ? -0.3 * Math.max(0, selfAtStart) : 0,
          kill: killNow ? 5 : 0,
          deathOrArena: deadNow ? -5 : 0,
          invalidAttack: 0,
          timeCost: -0.01,
          timeout: 0,
          distanceShaping: 0,
        };
        const reward = Object.values(components).reduce((sum, value) => sum + value, 0);
        components.total = reward;
        episode.terminal = true;
        episode.terminalReason = reason;
        const observation = this.buildObservation(episode);
        const info = this.buildInfo(episode, {
          rewardComponents: components,
          controlTicks: actionTicks,
          terminated,
          truncated,
          reason,
        });
        return { observation, reward, terminated, truncated, info };
      }
      // Unexplained control/transport failures are failures, never a fake
      // truncated step.
      throw new RlTransportError(`rl step control failure: ${this.errorText(err)}`);
    }

    // Authoritative target health (RCON), or 0 when the target is dead.
    const targetPresent = this.targetEntity(episode) != null;
    if (targetPresent) {
      const entity = this.targetEntity(episode) as any;
      episode.targetLastPos = {
        x: finiteOr(entity.position?.x, episode.targetLastPos.x),
        y: finiteOr(entity.position?.y, episode.targetLastPos.y),
        z: finiteOr(entity.position?.z, episode.targetLastPos.z),
      };
      episode.targetHeight = finiteOr(entity.height, episode.targetHeight);
    }
    let newTargetHealth: number;
    if (episode.targetDead) {
      newTargetHealth = 0;
    } else if (!this.actionIssued && targetPresent && !episode.targetGone) {
      // A mob's health only changes on a landed player attack in this task.
      // Skip the RCON read on every other step: it is the single largest
      // per-step cost and does not feed observations (fair-info rule).
      newTargetHealth = episode.targetHealth;
    } else {
      try {
        const text = await this.rcon(`data get entity ${episode.targetUuid} Health`);
        const parsed = parseHealthText(text);
        if (parsed == null || !Number.isFinite(parsed)) throw new Error('target health unreadable');
        newTargetHealth = parsed;
      } catch (err) {
        if (!targetPresent || episode.targetGone) {
          newTargetHealth = episode.targetHealth;
        } else {
          throw new RlTransportError(`target health query failed: ${this.errorText(err)}`);
        }
      }
    }
    const newSelfHealth = this.currentSelfHealth(episode);
    const distance = this.distanceToTarget(episode);
    const outOfArena = this.isOutOfArena();

    const selfDamage = Math.max(0, selfAtStart - newSelfHealth);
    const targetDamage = Math.max(0, targetAtStart - newTargetHealth);
    const hitsLanded = Math.max(0, episode.targetHitsLanded - targetHitsAtStart);
    // Combat is trained for a no-hit ceiling: damage is punished harder than in
    // the duel baseline and a flawless kill gets an explicit bonus.  A landed
    // hit also pays a small weapon-independent reward so a fist (1 damage) is
    // not drowned out by the self-damage penalty.
    const weaponDamage = RL_WEAPON_STATS[episode.loadout.weapon]?.damage ?? 1;
    const selfDamagePenalty = episode.task === 'combat' ? (weaponDamage <= 1 ? -0.4 : -0.8) : -0.3;
    const kill = episode.killConfirmed ||
      (episode.task === 'combat' && episode.targetHealth <= 0 && !episode.died && episode.selfHealth > 0);
    const flawless = episode.task === 'combat' && kill && newSelfHealth >= 19.99 ? 2 : 0;
    const death = episode.died || newSelfHealth <= 0;
    const wallMs = this.now() - episode.startedAt;
    const timeout = episode.episodeTicks >= RL_MAX_EPISODE_TICKS || wallMs > this.maxEpisodeWallMs;
    const distanceShaping = 0.03 * (Math.min(oldDistance, 8) - Math.min(distance, 8));
    const rewardComponents: Record<string, number> = {
      // Damage is the primary shaping signal: a stronger weapon lands more
      // damage per successful action and naturally earns more reward.
      targetDamage: 0.5 * targetDamage,
      selfDamage: selfDamagePenalty * selfDamage,
      kill: kill ? 5 : 0,
      flawless,
      deathOrArena: death || outOfArena ? -5 : 0,
      invalidAttack: invalidAttack ? -0.03 : 0,
      timeCost: -0.01,
      timeout: timeout ? -0.5 : 0,
      distanceShaping,
    };
    const reward =
      0.5 * targetDamage +
      selfDamagePenalty * selfDamage +
      (kill ? 5 : 0) +
      flawless -
      (death || outOfArena ? 5 : 0) -
      (invalidAttack ? 0.03 : 0) -
      0.01 -
      (timeout ? 0.5 : 0) +
      distanceShaping;
    rewardComponents.total = reward;

    // Update latches / previous-step values for the next observation.
    episode.selfHealth = newSelfHealth;
    episode.targetHealth = newTargetHealth;
    episode.lastSelfDamage = selfDamage;
    episode.lastTargetDamage = targetDamage;
    episode.oldDistance = distance;
    episode.controlTicks = controlTicks;
    episode.stepId = stepId;
    episode.outOfArena = outOfArena;

    // Termination priority: kill > death > out-of-arena > target-lost
    // (truncated) > 400 ticks / 60 s wall clock (timeout).
    let terminated = false;
    let truncated = false;
    let reason: string | null = null;
    if (kill) {
      terminated = true;
      reason = 'kill';
    } else if (death) {
      terminated = true;
      reason = 'death';
    } else if (outOfArena) {
      terminated = true;
      reason = 'out-of-arena';
    } else if (episode.targetDead || !targetPresent || episode.targetGone) {
      truncated = true;
      reason = 'target-lost-unconfirmed';
    } else if (episode.episodeTicks >= RL_MAX_EPISODE_TICKS || wallMs > this.maxEpisodeWallMs) {
      truncated = true;
      reason = 'timeout';
    }

    if (terminated || truncated) {
      episode.terminal = true;
      episode.terminalReason = reason;
    }

    const observation = this.buildObservation(episode);
    const info = this.buildInfo(episode, {
      rewardComponents,
      controlTicks,
      terminated,
      truncated,
      reason,
      invalidAttack,
    });
    const response: RlStepResponse = { observation, reward, terminated, truncated, info };

    if (terminated || truncated) {
      // A terminal episode keeps the HTTP owner (documented gap) but releases
      // the body so the next reset can take it without waiting for cleanup.
      this.releaseEpisodeBody(episode, `terminal-${reason ?? 'end'}`);
    }
    return response;
  }

  /**
   * Navigation step: hold movement/jump/sprint for one minimum step, then score
   * progress toward the goal. Success > fall/death > out-of-course > timeout.
   */
  private async runNavigateStep(
    episode: EpisodeState,
    stepId: number,
    action: number[],
  ): Promise<RlStepResponse> {
    const goal = episode.goal;
    if (!goal) throw new RlUnavailableError('navigation episode has no goal');
    const forwardHead = action[0] ?? 0;
    const strafeHead = action[1] ?? 0;
    const yawHead = action[2];
    const pitchHead = action[3];
    const jumpHead = action[6] ?? 0;
    const sprintHead = action[7] ?? 0;
    // Same layout as runDuelStep; navigation is never a combat task but keep
    // the helper call so a future combat-navigation path cannot drift.
    const yawDeltaDeg = yawDeltaDegFor(episode.task, yawHead);
    const pitchDeltaDeg = pitchDeltaDegFor(episode.task, pitchHead);

    const channel = episode.channel;
    if (channel.isClosed()) throw new RlConflictError('episode body ownership is gone');

    const selfAtStart = this.currentSelfHealth(episode);
    const oldDistance = navDistance(this.botPosition(), goal);
    episode.controlTicks = 0;
    this.actionIssued = false;
    episode.shieldActive = false;

    const actionTicks = RL_ACTION_TICKS;
    let controlTicks = 0;
    try {
      await this.send(channel, { kind: 'controls', clear: true });
      await this.send(channel, { kind: 'look', yawDeltaDeg, pitchDeltaDeg });
      await this.send(channel, {
        kind: 'controls',
        forward: forwardHead === 1,
        back: forwardHead === 2,
        left: strafeHead === 1,
        right: strafeHead === 2,
        jump: jumpHead === 1,
        sprint: sprintHead === 1,
      });
      const tickBefore = this.tick();
      const wait = await this.send(
        channel,
        { kind: 'waitTicks', ticks: RL_ACTION_TICKS },
        5000,
      );
      const tickAfter = this.tick();
      controlTicks = Math.max(0, tickAfter - tickBefore, wait.controlTicks ?? 0);
      episode.episodeTicks += Math.max(actionTicks, controlTicks);
      episode.controlTicks = controlTicks;
    } catch (err) {
      const healthNow = finiteOr((this.bot as any).health, 0);
      const deadNow =
        episode.died ||
        healthNow <= 0 ||
        this.diedSinceReset ||
        (this.bot as any).entity == null ||
        (this.bot as any).entity?.isValid === false;
      this.releaseEpisodeBody(episode, deadNow ? 'death-during-control' : 'control-error');
      if (deadNow) {
        episode.died = true;
        episode.selfHealth = 0;
        episode.stepId = stepId;
        episode.episodeTicks += actionTicks;
        episode.controlTicks = actionTicks;
        episode.terminal = true;
        episode.terminalReason = 'death';
        const components: Record<string, number> = {
          progress: 0,
          timeCost: -NAV_REWARD.timePenalty,
          success: 0,
          fell: NAV_REWARD.fell,
          outOfCourse: 0,
          timeout: 0,
        };
        const reward = Object.values(components).reduce((sum, value) => sum + value, 0);
        components.total = reward;
        const observation = this.buildObservation(episode);
        const info = this.buildInfo(episode, {
          rewardComponents: components,
          controlTicks: RL_ACTION_TICKS,
          terminated: true,
          truncated: false,
          reason: 'death',
        });
        return { observation, reward, terminated: true, truncated: false, info };
      }
      throw new RlTransportError(`rl step control failure: ${this.errorText(err)}`);
    } finally {
      try {
        await channel.request({ kind: 'controls', clear: true }, 1000);
      } catch {
        // ignore
      }
    }

    const pos = this.botPosition();
    const distance = navDistance(pos, goal);
    const horizontal = navHorizontalDistance(pos, goal);
    const success = isNavGoalReached(pos, goal);
    const newSelfHealth = Math.max(0, finiteOr((this.bot as any).health, episode.selfHealth));
    const died = episode.died || newSelfHealth <= 0;
    const fell = isNavFallen(pos);
    const outOfCourse = !fell && isNavOutOfCourse(pos);
    const wallMs = this.now() - episode.startedAt;
    const timeout = episode.episodeTicks >= NAV_MAX_TICKS || wallMs > NAV_MAX_WALL_MS;
    const progress = episode.prevGoalDistance - distance;

    const rewardComponents: Record<string, number> = {
      progress: NAV_REWARD.progressWeight * progress,
      timeCost: -NAV_REWARD.timePenalty,
      success: success ? NAV_REWARD.success : 0,
      fell: fell ? NAV_REWARD.fell : 0,
      outOfCourse: outOfCourse ? NAV_REWARD.outOfCourse : 0,
      timeout: timeout && !success ? NAV_REWARD.timeout : 0,
    };
    const reward = Object.values(rewardComponents).reduce((sum, value) => sum + value, 0);
    rewardComponents.total = reward;

    episode.selfHealth = newSelfHealth;
    episode.lastSelfDamage = Math.max(0, selfAtStart - newSelfHealth);
    episode.lastTargetDamage = 0;
    episode.prevGoalDistance = distance;
    episode.oldDistance = distance;
    episode.stepId = stepId;
    episode.outOfArena = outOfCourse;
    episode.fell = fell;
    episode.success = success;

    let terminated = false;
    let truncated = false;
    let reason: string | null = null;
    if (success) {
      terminated = true;
      reason = 'success';
    } else if (fell || died) {
      terminated = true;
      reason = fell ? 'fell' : 'death';
    } else if (outOfCourse) {
      terminated = true;
      reason = 'out-of-course';
    } else if (timeout) {
      truncated = true;
      reason = 'timeout';
    }

    if (terminated || truncated) {
      episode.terminal = true;
      episode.terminalReason = reason;
    }

    const observation = this.buildObservation(episode);
    const info = this.buildInfo(episode, {
      rewardComponents,
      controlTicks,
      terminated,
      truncated,
      reason,
      goalDistance: horizontal,
    });
    const response: RlStepResponse = { observation, reward, terminated, truncated, info };

    if (terminated || truncated) {
      this.releaseEpisodeBody(episode, `terminal-${reason ?? 'end'}`);
    }
    return response;
  }

  /** Sends one body command and treats an unacknowledged command as fatal. */
  private async send(
    channel: EpisodeChannel,
    input: Parameters<EpisodeChannel['request']>[0],
    timeoutMs = 2000,
  ): Promise<Awaited<ReturnType<EpisodeChannel['request']>>> {
    const result = await channel.request(input, timeoutMs);
    if (!result.ok) {
      throw new RlTransportError(`rl body command ${input.kind} failed: ${result.error ?? 'unknown'}`);
    }
    return result;
  }

  private buildInfo(
    episode: EpisodeState,
    overrides: {
      rewardComponents: Record<string, number>;
      controlTicks: number;
      terminated: boolean;
      truncated: boolean;
      reason: string | null;
      invalidAttack?: boolean;
      goalDistance?: number;
    },
  ): RlInfo {
    return {
      episodeId: episode.episodeId,
      stepId: episode.stepId,
      task: episode.task,
      stage: episode.stage,
      seed: episode.seed,
      rewardComponents: overrides.rewardComponents,
      controlTicks: overrides.controlTicks,
      death: episode.died || episode.selfHealth <= 0,
      killConfirmed: episode.killConfirmed,
      featureNames:
        episode.task === 'combat' ? RL_COMBAT_FEATURE_NAMES : RL_FEATURE_NAMES,
      episodeTicks: episode.episodeTicks,
      terminated: overrides.terminated,
      truncated: overrides.truncated,
      reason: overrides.reason,
      selfHealth: episode.selfHealth,
      targetHealth: episode.targetHealth,
      opponent: episode.opponent,
      outOfArena: episode.outOfArena,
      invalidAttack: overrides.invalidAttack === true,
      success: episode.success,
      goalDistance:
        overrides.goalDistance ??
        (episode.goal ? navHorizontalDistance(this.botPosition(), episode.goal) : 0),
    };
  }

  private zeroComponents(): Record<string, number> {
    return {
      targetDamage: 0,
      selfDamage: 0,
      kill: 0,
      deathOrArena: 0,
      invalidAttack: 0,
      timeCost: 0,
      timeout: 0,
      distanceShaping: 0,
      progress: 0,
      success: 0,
      fell: 0,
      outOfCourse: 0,
      total: 0,
    };
  }

  // -------------------------------------------------------------------------
  // Observation (exact 10.3 order)
  // -------------------------------------------------------------------------

  private buildObservation(episode: EpisodeState): number[] {
    if (episode.task === 'navigate') return this.buildNavigateObservation(episode);
    if (episode.task === 'combat') return this.buildCombatObservation(episode);
    return this.buildDuelObservation(episode);
  }

  private buildDuelObservation(episode: EpisodeState): number[] {
    const bot: any = this.bot;
    const selfPos = this.botPosition();
    const targetEntity = this.targetEntity(episode);
    const targetPresent = targetEntity != null;
    const t = targetPresent
      ? {
          x: finiteOr(targetEntity.position?.x, episode.targetLastPos.x),
          y: finiteOr(targetEntity.position?.y, episode.targetLastPos.y),
          z: finiteOr(targetEntity.position?.z, episode.targetLastPos.z),
        }
      : episode.targetLastPos;
    const dx = t.x - selfPos.x;
    const dy = t.y - selfPos.y;
    const dz = t.z - selfPos.z;
    const d = Math.hypot(dx, dy, dz);
    const h = Math.hypot(dx, dz);
    const H = Math.min(finiteOr(targetEntity?.height, 1.8), 1.8);
    const yaw = finiteOr(bot.entity?.yaw, 0);
    const pitch = finiteOr(bot.entity?.pitch, 0);
    const yawTarget = Math.atan2(-dx, -dz);
    const yawError = wrapPi(yawTarget - yaw);
    const pitchTarget = Math.atan2(dy + 0.55 * H - 1.62, h);
    const pitchError = pitchTarget - pitch;
    const forward = { x: -Math.sin(yaw), y: 0, z: -Math.cos(yaw) };
    const right = { x: -Math.cos(yaw), y: 0, z: Math.sin(yaw) };
    const velocity = {
      x: finiteOr(bot.entity?.velocity?.x, 0),
      y: finiteOr(bot.entity?.velocity?.y, 0),
      z: finiteOr(bot.entity?.velocity?.z, 0),
    };
    const targetVelocity = targetPresent
      ? {
          x: finiteOr(targetEntity?.velocity?.x, 0),
          y: finiteOr(targetEntity?.velocity?.y, 0),
          z: finiteOr(targetEntity?.velocity?.z, 0),
        }
      : { x: 0, y: 0, z: 0 };
    const dot = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number =>
      a.x * b.x + a.y * b.y + a.z * b.z;
    const tick = this.tick();
    const visible = this.isVisible(selfPos, t, H, targetPresent);
    const inAttackRange = d <= RL_ATTACK_RANGE;
    const hasWeapon = this.heldWeaponName() === 'iron_sword';
    const edges = {
      forward: this.groundAt(selfPos.x + forward.x * 0.5, selfPos.y - 0.5, selfPos.z + forward.z * 0.5),
      back: this.groundAt(selfPos.x - forward.x * 0.5, selfPos.y - 0.5, selfPos.z - forward.z * 0.5),
      left: this.groundAt(selfPos.x - right.x * 0.5, selfPos.y - 0.5, selfPos.z - right.z * 0.5),
      right: this.groundAt(selfPos.x + right.x * 0.5, selfPos.y - 0.5, selfPos.z + right.z * 0.5),
    };
    const frontBlocked = this.solidAt(
      selfPos.x + forward.x * 0.6,
      selfPos.y + 0.5,
      selfPos.z + forward.z * 0.6,
    );

    const features = [
      episode.selfHealth / 20,
      episode.targetHealth / 20,
      d / 12,
      yawError / Math.PI,
      pitchError / (Math.PI / 2),
      Math.sin(yawError),
      Math.cos(yawError),
      clamp((tick - episode.lastAttackTick) / RL_ATTACK_COOLDOWN_TICKS, 0, 1),
      visible ? 1 : 0,
      bot.entity?.onGround === false ? 0 : 1,
      dot(velocity, forward) / 0.6,
      dot(velocity, right) / 0.6,
      velocity.y / 0.6,
      dot(targetVelocity, forward) / 0.6,
      dot(targetVelocity, right) / 0.6,
      targetPresent ? 1 : 0,
      episode.lastSelfDamage / 20,
      episode.lastTargetDamage / 20,
      Math.max(0, 1 - episode.episodeTicks / RL_MAX_EPISODE_TICKS),
      edges.forward ? 1 : 0,
      edges.back ? 1 : 0,
      edges.left ? 1 : 0,
      edges.right ? 1 : 0,
      frontBlocked ? 1 : 0,
      dx / 12,
      dz / 12,
      dy / 4,
      episode.shieldActive ? 1 : 0,
      this.actionIssued ? 1 : 0,
      episode.stage === 'pursuit' ? 1 : 0,
      inAttackRange ? 1 : 0,
      hasWeapon ? 1 : 0,
    ];
    const extras = this.buildTaskExtras(episode, selfPos, yaw, forward, right, velocity);
    return this.finalizeFeatures([...features, ...extras]);
  }

  /**
   * Fair-information combat observation (80 dims). No RCON health is used
   * here: the target health fraction comes from the episode's hit estimate.
   */
  private buildCombatObservation(episode: EpisodeState): number[] {
    const bot: any = this.bot;
    const selfPos = this.botPosition();
    const targetEntity = this.targetEntity(episode);
    const targetPresent = targetEntity != null;
    const t = targetPresent
      ? {
          x: finiteOr(targetEntity.position?.x, episode.targetLastPos.x),
          y: finiteOr(targetEntity.position?.y, episode.targetLastPos.y),
          z: finiteOr(targetEntity.position?.z, episode.targetLastPos.z),
        }
      : episode.targetLastPos;
    const dx = t.x - selfPos.x;
    const dy = t.y - selfPos.y;
    const dz = t.z - selfPos.z;
    const d = Math.hypot(dx, dy, dz);
    const h = Math.hypot(dx, dz);
    const H = Math.min(finiteOr(targetEntity?.height, 1.8), 3);
    const yaw = finiteOr(bot.entity?.yaw, 0);
    const pitch = finiteOr(bot.entity?.pitch, 0);
    const yawTarget = Math.atan2(-dx, -dz);
    const yawError = wrapPi(yawTarget - yaw);
    const pitchTarget = Math.atan2(dy + 0.55 * H - 1.62, h);
    const pitchError = pitchTarget - pitch;
    const forward = { x: -Math.sin(yaw), y: 0, z: -Math.cos(yaw) };
    const right = { x: -Math.cos(yaw), y: 0, z: Math.sin(yaw) };
    const velocity = {
      x: finiteOr(bot.entity?.velocity?.x, 0),
      y: finiteOr(bot.entity?.velocity?.y, 0),
      z: finiteOr(bot.entity?.velocity?.z, 0),
    };
    const targetVelocity = targetPresent
      ? {
          x: finiteOr(targetEntity?.velocity?.x, 0),
          y: finiteOr(targetEntity?.velocity?.y, 0),
          z: finiteOr(targetEntity?.velocity?.z, 0),
        }
      : { x: 0, y: 0, z: 0 };
    const dot = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number =>
      a.x * b.x + a.y * b.y + a.z * b.z;
    const tick = this.tick();
    const visible = this.isVisible(selfPos, t, H, targetPresent);
    const inAttackRange = d <= RL_ATTACK_RANGE;
    const opponent = episode.opponent ?? 'zombie';
    const typeFlags = [
      opponent === 'zombie' ? 1 : 0,
      opponent === 'skeleton' ? 1 : 0,
      opponent === 'creeper' ? 1 : 0,
      opponent === 'zombie' || opponent === 'skeleton' || opponent === 'creeper' ? 0 : 1,
    ];
    const edges = {
      forward: this.groundAt(selfPos.x + forward.x * 0.5, selfPos.y - 0.5, selfPos.z + forward.z * 0.5),
      back: this.groundAt(selfPos.x - forward.x * 0.5, selfPos.y - 0.5, selfPos.z - forward.z * 0.5),
      left: this.groundAt(selfPos.x - right.x * 0.5, selfPos.y - 0.5, selfPos.z - right.z * 0.5),
      right: this.groundAt(selfPos.x + right.x * 0.5, selfPos.y - 0.5, selfPos.z + right.z * 0.5),
    };
    const frontBlocked = this.solidAt(
      selfPos.x + forward.x * 0.6,
      selfPos.y + 0.5,
      selfPos.z + forward.z * 0.6,
    );
    const weaponName = this.heldWeaponName();
    const weapon = (weaponName ? RL_WEAPON_STATS[weaponName] : undefined) ?? { damage: 1, speed: 4 };
    const armorPoints = this.playerArmorPoints();
    const boundaryDistance = Math.min(12 - Math.abs(selfPos.x), 12 - Math.abs(selfPos.z));
    const cooldown = clamp((tick - episode.lastAttackTick) / RL_ATTACK_COOLDOWN_TICKS, 0, 1);
    const ageSinceTargetSwing =
      episode.lastTargetSwingTick < 0 ? 1 : clamp((tick - episode.lastTargetSwingTick) / 40, 0, 1);
    const ageSinceTargetHit =
      episode.lastTargetHitTick < 0 ? 1 : clamp((tick - episode.lastTargetHitTick) / 40, 0, 1);
    const attacksLast2s = episode.combatEvents.filter(
      (event) =>
        tick - event.tick <= 40 && (event.type === 'swing' || event.type === 'projectile'),
    ).length;
    const expectedCooldown = RL_COMBAT_STATS[opponent].cooldownTicks;
    const readinessSamples = episode.targetAttackIntervals.length;
    const estimatedReady =
      episode.lastTargetSwingTick < 0
        ? 0.5
        : clamp((tick - episode.lastTargetSwingTick) / expectedCooldown, 0, 1);
    const readyUncertainty = clamp(1 - Math.min(readinessSamples, 5) / 5, 0.2, 1);
    const projectileRecent = episode.lastProjectileTick >= 0 && tick - episode.lastProjectileTick <= 40;
    const projectileEntity =
      episode.projectileEntityId == null ? null : (this.bot as any).entities?.[episode.projectileEntityId];
    let projectileRelativeForward = 0;
    let projectileRelativeRight = 0;
    let projectileDistance = 1;
    let projectileTimeToImpact = 1;
    if (projectileEntity?.position) {
      const rel = {
        x: finiteOr(projectileEntity.position.x, selfPos.x) - selfPos.x,
        y: finiteOr(projectileEntity.position.y, selfPos.y) - selfPos.y,
        z: finiteOr(projectileEntity.position.z, selfPos.z) - selfPos.z,
      };
      const horizontal = Math.hypot(rel.x, rel.z);
      projectileRelativeForward = dot(rel, forward) / 16;
      projectileRelativeRight = dot(rel, right) / 16;
      projectileDistance = clamp(horizontal / 16, 0, 1);
      const velocity = projectileEntity.velocity ?? { x: 0, y: 0, z: 0 };
      const closing = horizontal > 0.05 ? -dot(rel, velocity) / horizontal : 0;
      const tti = closing > 0.05 ? horizontal / closing : 40;
      projectileTimeToImpact = clamp(tti / 40, 0, 1);
    }
    const fuseEstimate =
      opponent === 'creeper' ? clamp(1 - d / 4, 0, 1) : 0;

    const features: number[] = [
      clamp(episode.selfHealth / 20, 0, 1),
      0, // absorption is not exposed reliably by the client
      clamp(finiteOr(bot.food, 20) / 20, 0, 1),
      armorPoints / 20,
      weapon.damage / 10,
      weapon.speed / 4,
      episode.shieldActive ? 1 : 0,
      cooldown,
      bot.entity?.onGround === false ? 0 : 1,
      dot(velocity, forward) / 0.6,
      dot(velocity, right) / 0.6,
      velocity.y / 0.6,
      selfPos.x / 12,
      selfPos.z / 12,
      clamp(boundaryDistance / 12, 0, 1),
      targetPresent ? 1 : 0,
      ...typeFlags,
      d / 16,
      dx / 16,
      dz / 16,
      dy / 4,
      yawError / Math.PI,
      pitchError / (Math.PI / 2),
      visible ? 1 : 0,
      dot(targetVelocity, forward) / 0.6,
      dot(targetVelocity, right) / 0.6,
      clamp(episode.estimatedTargetHealth, 0, 1),
      clamp(episode.targetHealthUncertainty, 0, 1),
      estimatedReady,
      readyUncertainty,
      inAttackRange ? 1 : 0,
      episode.targetArmorPoints / 20,
      episode.targetWeaponClass / 2,
      ageSinceTargetSwing,
      ageSinceTargetHit,
      attacksLast2s / 4,
      clamp(episode.lastSelfDamage / 20, 0, 1),
      clamp((tick - episode.lastTargetHitTick <= 40 ? episode.recentTargetDamageFair : 0) / 20, 0, 1),
      episode.lastProjectileTick < 0 ? 1 : clamp((tick - episode.lastProjectileTick) / 40, 0, 1),
      projectileRecent ? 1 : 0,
      fuseEstimate,
      Math.max(0, 1 - episode.episodeTicks / RL_MAX_EPISODE_TICKS),
      edges.forward ? 1 : 0,
      edges.back ? 1 : 0,
      edges.left ? 1 : 0,
      edges.right ? 1 : 0,
      frontBlocked ? 1 : 0,
      bot.entity?.onGround === false ? 0 : 1,
      bot.getControlState?.('sprint') ? 1 : 0,
      yaw / Math.PI,
      pitch / (Math.PI / 2),
      projectileRelativeForward,
      projectileRelativeRight,
      projectileDistance,
      projectileTimeToImpact,
    ];

    const actorCode: Record<CombatEvent['actor'], number> = { self: 1 / 3, target: 2 / 3, other: 1 };
    const typeCode: Record<CombatEvent['type'], number> = {
      swing: 1 / 6,
      hit: 2 / 6,
      damaged: 3 / 6,
      projectile: 4 / 6,
      death: 5 / 6,
      fuse: 1,
    };
    const slots: number[] = [];
    const start = Math.max(0, episode.combatEvents.length - 4);
    for (let index = 0; index < 4; index += 1) {
      const event = episode.combatEvents[start + index];
      if (!event) {
        slots.push(1, 0, 0, 0, 0, 0);
      } else {
        slots.push(
          clamp((tick - event.tick) / 40, 0, 1),
          actorCode[event.actor],
          typeCode[event.type],
          clamp(event.magnitude / 10, 0, 1),
          event.dirForward,
          event.dirRight,
        );
      }
    }
    features.push(...slots);
    features.push(clamp(finiteOr(bot.entity?.fireTicks, 0) / 20, 0, 1));
    features.push(clamp(finiteOr(targetEntity?.height, 1.8) / 3, 0, 1));
    const arrowCount = ((this.bot as any).inventory?.items?.() ?? []).filter(
      (item: any) => item?.name === 'arrow',
    ).reduce((sum: number, item: any) => sum + finiteOr(item.count, 0), 0);
    const offhand = (this.bot as any).inventory?.slots?.[45];
    features.push(
      episode.usingItem ? 1 : 0,
      episode.usingItem
        ? clamp((tick - episode.useStartTick) / 20, 0, 1)
        : 0,
      clamp(arrowCount / 64, 0, 1),
      episode.activeItemClass === 'bow' ? 0.5 : episode.activeItemClass === 'sword' ? 0 : 1,
      offhand?.name === 'shield' ? 1 : 0,
      episode.projectileInFlight ? 1 : 0,
      episode.lastReleaseTick < 0
        ? 1
        : clamp((tick - episode.lastReleaseTick) / 40, 0, 1),
      Math.abs(yawError) < 0.15 && Math.abs(pitchError) < 0.25 ? 1 : 0,
    );
    return this.finalizeFeatures(features, RL_COMBAT_OBSERVATION_SIZE);
  }

  private playerArmorPoints(): number {
    const slots = (this.bot as any).inventory?.slots ?? [];
    let points = 0;
    for (const slot of [5, 6, 7, 8]) {
      const name = slots[slot]?.name;
      if (typeof name === 'string') points += RL_ARMOR_POINTS[name] ?? 0;
    }
    return points;
  }

  private buildNavigateObservation(episode: EpisodeState): number[] {
    const goal = episode.goal;
    if (!goal) throw new RlUnavailableError('navigation episode has no goal');
    const bot: any = this.bot;
    const selfPos = this.botPosition();
    const dx = goal.x - selfPos.x;
    const dy = goal.y + 0.5 - selfPos.y;
    const dz = goal.z - selfPos.z;
    const d = Math.hypot(dx, dy, dz);
    const yaw = finiteOr(bot.entity?.yaw, 0);
    const pitch = finiteOr(bot.entity?.pitch, 0);
    const yawError = wrapPi(Math.atan2(-dx, -dz) - yaw);
    const forward = { x: -Math.sin(yaw), y: 0, z: -Math.cos(yaw) };
    const right = { x: -Math.cos(yaw), y: 0, z: Math.sin(yaw) };
    const velocity = {
      x: finiteOr(bot.entity?.velocity?.x, 0),
      y: finiteOr(bot.entity?.velocity?.y, 0),
      z: finiteOr(bot.entity?.velocity?.z, 0),
    };
    const dot = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number =>
      a.x * b.x + a.y * b.y + a.z * b.z;
    const edges = {
      forward: this.groundAt(selfPos.x + forward.x * 0.5, selfPos.y - 0.5, selfPos.z + forward.z * 0.5),
      back: this.groundAt(selfPos.x - forward.x * 0.5, selfPos.y - 0.5, selfPos.z - forward.z * 0.5),
      left: this.groundAt(selfPos.x - right.x * 0.5, selfPos.y - 0.5, selfPos.z - right.z * 0.5),
      right: this.groundAt(selfPos.x + right.x * 0.5, selfPos.y - 0.5, selfPos.z + right.z * 0.5),
    };
    const frontBlocked = this.solidAt(
      selfPos.x + forward.x * 0.6,
      selfPos.y + 0.5,
      selfPos.z + forward.z * 0.6,
    );

    const base = [
      episode.selfHealth / 20,
      0,
      d / 24,
      yawError / Math.PI,
      -pitch / (Math.PI / 2),
      Math.sin(yawError),
      Math.cos(yawError),
      0,
      1,
      bot.entity?.onGround === false ? 0 : 1,
      dot(velocity, forward) / 0.6,
      dot(velocity, right) / 0.6,
      velocity.y / 0.6,
      0,
      0,
      1,
      0,
      0,
      Math.max(0, 1 - episode.episodeTicks / NAV_MAX_TICKS),
      edges.forward ? 1 : 0,
      edges.back ? 1 : 0,
      edges.left ? 1 : 0,
      edges.right ? 1 : 0,
      frontBlocked ? 1 : 0,
      dx / 12,
      dz / 12,
      dy / 4,
      0,
      0,
      0,
      0,
      0,
    ];
    const extras = this.buildTaskExtras(episode, selfPos, yaw, forward, right, velocity);
    return this.finalizeFeatures([...base, ...extras]);
  }

  /** The 16 task extras (indices 32..47); zeroed for duel. */
  private buildTaskExtras(
    episode: EpisodeState,
    selfPos: { x: number; y: number; z: number },
    yaw: number,
    forward: { x: number; y: number; z: number },
    right: { x: number; y: number; z: number },
    velocity: { x: number; y: number; z: number },
  ): number[] {
    const bot: any = this.bot;
    const onGround = bot.entity?.onGround !== false;
    const sprintActive = bot.controlState?.sprint === true;
    const jumpReady = onGround && !this.solidAt(selfPos.x, selfPos.y + 1.9, selfPos.z);
    const goal = episode.goal;
    if (!goal) {
      const extras: number[] = new Array(16).fill(0);
      extras[13] = jumpReady ? 1 : 0;
      extras[14] = sprintActive ? 1 : 0;
      return extras;
    }
    const dx = goal.x - selfPos.x;
    const dy = goal.y + 0.5 - selfPos.y;
    const dz = goal.z - selfPos.z;
    const d = Math.hypot(dx, dy, dz);
    const horizontal = Math.hypot(dx, dz);
    const yawError = wrapPi(Math.atan2(-dx, -dz) - yaw);
    const goalForward = (dx * forward.x + dz * forward.z) / 16;
    const goalRight = (dx * right.x + dz * right.z) / 16;
    const goalDirX = horizontal > 1e-6 ? dx / horizontal : 0;
    const goalDirZ = horizontal > 1e-6 ? dz / horizontal : 0;
    const goalVelocityAlign = (velocity.x * goalDirX + velocity.z * goalDirZ) / 0.6;
    const gapAhead = !this.solidAt(
      selfPos.x + forward.x * 1.5,
      selfPos.y - 0.5,
      selfPos.z + forward.z * 1.5,
    );
    const headBlocked = this.solidAt(
      selfPos.x + forward.x * 0.6,
      selfPos.y + 1.1,
      selfPos.z + forward.z * 0.6,
    );
    const wallAhead = this.solidAt(
      selfPos.x + forward.x * 1.5,
      selfPos.y + 0.5,
      selfPos.z + forward.z * 1.5,
    );
    const solidLeft = this.solidAt(
      selfPos.x - right.x * 0.9,
      selfPos.y + 0.5,
      selfPos.z - right.z * 0.9,
    );
    const solidRight = this.solidAt(
      selfPos.x + right.x * 0.9,
      selfPos.y + 0.5,
      selfPos.z + right.z * 0.9,
    );
    const progress =
      episode.initialGoalDistance > 1e-6 ? clamp(1 - d / episode.initialGoalDistance, 0, 1) : 0;
    return [
      goalForward,
      goalRight,
      dy / 8,
      d / 24,
      Math.sin(yawError),
      Math.cos(yawError),
      gapAhead ? 1 : 0,
      headBlocked ? 1 : 0,
      wallAhead ? 1 : 0,
      solidLeft ? 1 : 0,
      solidRight ? 1 : 0,
      goalVelocityAlign,
      episode.task === 'navigate' ? 1 : 0,
      jumpReady ? 1 : 0,
      sprintActive ? 1 : 0,
      progress,
    ];
  }

  private finalizeFeatures(values: number[], expected: number = RL_OBSERVATION_SIZE): number[] {
    if (values.length !== expected) {
      throw new RlUnavailableError(
        `observation has ${values.length} features, expected ${expected}`,
      );
    }
    return values.map((value) => {
      if (!Number.isFinite(value)) return 0;
      return clamp(value, -1, 1);
    });
  }

  private isVisible(
    selfPos: { x: number; y: number; z: number },
    targetPos: { x: number; y: number; z: number },
    targetHeight: number,
    targetPresent: boolean,
  ): boolean {
    if (!targetPresent) return false;
    const world: any = (this.bot as any).world;
    if (typeof world?.raycast !== 'function') {
      if (!this.visibleFallbackWarned) {
        this.visibleFallbackWarned = true;
        this.log('rl visibility: world.raycast unavailable, degrading to target-present');
      }
      return true;
    }
    const eye = { x: selfPos.x, y: selfPos.y + 1.62, z: selfPos.z };
    const aim = { x: targetPos.x, y: targetPos.y + 0.55 * targetHeight, z: targetPos.z };
    const full = Math.hypot(aim.x - eye.x, aim.y - eye.y, aim.z - eye.z);
    if (!Number.isFinite(full) || full <= 0.3) return true;
    const range = Math.max(0, full - 0.3);
    const dir = { x: (aim.x - eye.x) / full, y: (aim.y - eye.y) / full, z: (aim.z - eye.z) / full };
    try {
      const hit = world.raycast(eye, dir, range);
      return hit == null;
    } catch {
      return true;
    }
  }

  private groundAt(x: number, y: number, z: number): boolean {
    return this.solidAt(x, y, z);
  }

  private solidAt(x: number, y: number, z: number): boolean {
    try {
      // mineflayer's blockAt() calls pos.floored(); a plain object throws and
      // the old catch would silently turn every terrain probe into "air".
      const block = (this.bot as any).blockAt?.(
        new Vec3(Math.floor(x), Math.floor(y), Math.floor(z)),
      );
      return block?.boundingBox === 'block';
    } catch {
      return false;
    }
  }

  // -------------------------------------------------------------------------
  // Attack legality
  // -------------------------------------------------------------------------

  private attackLegality(
    episode: EpisodeState,
    shielding: boolean,
  ): { ok: true; targetId: number } | { ok: false; reason: string } {
    if (shielding) return { ok: false, reason: 'shielding' };
    const target = this.targetEntity(episode);
    if (!target) return { ok: false, reason: 'target_missing' };
    const selfPos = this.botPosition();
    const t = target.position;
    const dx = t.x - selfPos.x;
    const dy = t.y - selfPos.y;
    const dz = t.z - selfPos.z;
    const d = Math.hypot(dx, dy, dz);
    if (!(d <= RL_ATTACK_RANGE)) return { ok: false, reason: 'out_of_range' };
    const bot: any = this.bot;
    const yaw = finiteOr(bot.entity?.yaw, 0);
    const pitch = finiteOr(bot.entity?.pitch, 0);
    const yawError = wrapPi(Math.atan2(-dx, -dz) - yaw);
    const H = Math.min(finiteOr(target.height, 1.8), 1.8);
    const pitchTarget = Math.atan2(dy + 0.55 * H - 1.62, Math.hypot(dx, dz));
    if (!RL_ATTACK_ASSIST) {
      if (!(Math.abs(yawError) < RL_ATTACK_YAW_TOLERANCE)) return { ok: false, reason: 'yaw_error' };
      if (!(Math.abs(pitchTarget - pitch) < RL_ATTACK_PITCH_TOLERANCE)) return { ok: false, reason: 'pitch_error' };
    }
    if (!this.isVisible(selfPos, t, H, true)) return { ok: false, reason: 'not_visible' };
    if (this.tick() - episode.lastAttackTick < RL_ATTACK_COOLDOWN_TICKS) return { ok: false, reason: 'cooldown' };
    if (this.heldWeaponName() !== 'iron_sword') return { ok: false, reason: 'no_weapon' };
    return { ok: true, targetId: episode.targetEntityId };
  }

  // -------------------------------------------------------------------------
  // Reset helpers
  // -------------------------------------------------------------------------

  private adoptTarget(
    known: Set<number>,
    spawn: { x: number; z: number },
    targetType = 'zombie',
  ): any {
    const candidates: any[] = [];
    for (const entity of Object.values((this.bot as any).entities ?? {}) as any[]) {
      if (!entity || known.has(entity.id)) continue;
      if (entity.name !== targetType) continue;
      const d = Math.hypot(
        finiteOr(entity.position?.x, Infinity) - spawn.x,
        finiteOr(entity.position?.y, 80) - 80,
        finiteOr(entity.position?.z, Infinity) - spawn.z,
      );
      if (d < 1.5) candidates.push(entity);
    }
    if (candidates.length === 0) throw new RlConflictError('target not spawned');
    if (candidates.length > 1) throw new RlConflictError('target not unique');
    const target = candidates[0];
    if (target.id == null) throw new RlConflictError('target id unconfirmed');
    return target;
  }

  private async equipPlayer(loadout: RlCombatLoadout = RL_DEFAULT_COMBAT_LOADOUT): Promise<void> {
    const bot: any = this.bot;
    const find = (name: string): any | null =>
      ((bot.inventory?.items?.() ?? []) as any[]).find((item) => bareName(item) === name) ?? null;
    try {
      if (loadout.weapon !== 'fist') {
        const weapon = find(loadout.weapon);
        if (!weapon) throw new RlConflictError(`player ${loadout.weapon} missing from inventory`);
        await bot.equip(weapon, 'hand');
      }
      if (loadout.shield) {
        const shield = find('shield');
        if (!shield) throw new RlConflictError('player shield missing from inventory');
        await bot.equip(shield, 'off-hand');
      }
      if (loadout.armor !== 'none') {
        const chestplate = find(loadout.armor);
        if (!chestplate) throw new RlConflictError(`player ${loadout.armor} missing from inventory`);
        await bot.equip(chestplate, 'torso');
      }
    } catch (err) {
      if (err instanceof RlConflictError) throw err;
      throw new RlConflictError(`player equip failed: ${this.errorText(err)}`);
    }
  }

  private requirePlayerEquipment(loadout: RlCombatLoadout = RL_DEFAULT_COMBAT_LOADOUT): void {
    const hand = this.heldWeaponName();
    if (loadout.weapon === 'fist') {
      if (hand !== null) throw new RlConflictError(`player hand is not empty: ${hand}`);
    } else if (hand !== loadout.weapon) {
      throw new RlConflictError(`player ${loadout.weapon} unconfirmed`);
    }
    const slots: any[] | undefined = (this.bot as any).inventory?.slots;
    const offHand = bareName(slots?.[45]);
    if (loadout.shield && offHand !== 'shield') {
      throw new RlConflictError('player off-hand slot 45 unconfirmed');
    }
    if (!loadout.shield && offHand === 'shield') {
      throw new RlConflictError('player shield should be absent');
    }
    const torso = bareName(slots?.[6]) ?? bareName((this.bot as any).entity?.equipment?.[6]);
    if (loadout.armor === 'none') {
      if (torso === 'iron_chestplate') throw new RlConflictError('player chestplate should be absent');
    } else if (torso !== loadout.armor) {
      throw new RlConflictError(`player ${loadout.armor} unconfirmed`);
    }
  }

  private async waitForInventory(names: readonly string[]): Promise<void> {
    const deadline = this.now() + 5000;
    for (;;) {
      const items = ((this.bot as any).inventory?.items?.() ?? []) as any[];
      const present = new Set(items.map((item) => bareName(item)));
      if (names.every((name) => present.has(name))) return;
      if (this.now() > deadline) throw new RlConflictError(`equipment unconfirmed: ${names.join(',')}`);
      await this.waitTicks(1);
    }
  }

  private async waitForTeleport(): Promise<void> {
    await this.waitForTeleportTo({ x: 0.5, y: 80, z: 0.5 }, 1.5);
  }

  private async waitForTeleportTo(point: { x: number; y: number; z: number }, tolerance: number): Promise<void> {
    const deadline = this.now() + 3000;
    for (;;) {
      const pos = this.botPosition();
      if (Math.hypot(pos.x - point.x, pos.z - point.z) <= tolerance) return;
      if (this.now() > deadline) throw new RlConflictError('teleport unconfirmed');
      await this.waitTicks(1);
    }
  }

  /**
   * Best-effort explicit respawn when the body is dead/invalid. Failures are
   * logged here and surfaced by the subsequent readiness check instead of
   * masking the original reset error.
   */
  private async ensureAlive(): Promise<void> {
    const entity = (this.bot as any).entity;
    const health = finiteOr((this.bot as any).health, 0);
    if (!(health <= 0 || this.diedSinceReset || entity == null || entity.isValid === false)) return;
    try {
      await this.respawnExplicit();
    } catch (err) {
      this.log('rl: explicit respawn before reset failed', { error: this.errorText(err) });
    }
  }

  private async respawnExplicit(): Promise<void> {
    const bot: any = this.bot;
    // A client can still report isAlive=false after it has already been
    // respawned server-side; calling respawn() then never resolves.  Trust the
    // live health/entity when both are valid.
    if (finiteOr(bot.health, 0) > 0 && (bot.entity == null || bot.entity.isValid !== false)) {
      await this.waitTicks(1);
      return;
    }
    if (typeof bot.respawn !== 'function') {
      throw new RlUnavailableError('explicit respawn requested but bot.respawn is unavailable');
    }
    try {
      await bot.respawn();
    } catch (err) {
      throw new RlUnavailableError(`respawn failed: ${this.errorText(err)}`);
    }
    const deadline = this.now() + this.spawnTimeoutMs;
    for (;;) {
      const alive = bot.isAlive !== false && finiteOr(bot.health, 0) > 0;
      if (alive) break;
      if (this.now() > deadline) throw new RlUnavailableError('respawn timeout');
      await this.waitTicks(1);
    }
    await this.waitTicks(3);
  }

  private async waitTicks(ticks: number, timeoutMs = 5000): Promise<void> {
    const bot: any = this.bot;
    const tickWait =
      typeof bot.waitForTicks === 'function'
        ? Promise.resolve(bot.waitForTicks(ticks))
        : new Promise<void>((resolve) => setTimeout(resolve, Math.max(0, ticks) * 50));
    let timer: NodeJS.Timeout | null = null;
    try {
      await Promise.race([
        tickWait,
        new Promise<never>((_, reject) => {
          timer = setTimeout(() => reject(new RlUnavailableError(`tick wait timed out after ${timeoutMs}ms`)), timeoutMs);
          timer.unref?.();
        }),
      ]);
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  // -------------------------------------------------------------------------
  // RCON and state helpers
  // -------------------------------------------------------------------------

  private async rcon(command: string): Promise<string> {
    try {
      return await this.deps.rcon.command({
        host: this.rconTarget.host,
        port: this.rconTarget.port,
        password: this.rconTarget.password,
        command,
      });
    } catch (err) {
      // Never include the password; commands are controlled training commands.
      throw new RlTransportError(`rcon failed: ${this.errorText(err)}`);
    }
  }

  private async stopEpisode(reason: string): Promise<void> {
    const episode = this.episode;
    this.episode = null;
    if (!episode) {
      releaseRlBody(this.bot);
      return;
    }
    try {
      await episode.channel.request({ kind: 'finish', reason }, 1000);
    } catch {
      // Channel may already be closed; the cancel below is authoritative.
    }
    episode.channel.shutdown(reason);
    discardPendingEpisodeChannel(episode.episodeId);
    releaseRlBody(this.bot);
    try {
      this.deps.scheduler.cancel({ taskId: episode.taskId, reason: `rl-${reason}` });
    } catch (err) {
      this.log('rl: scheduler cancel failed', { episodeId: episode.episodeId, error: this.errorText(err) });
    }
  }

  private releaseEpisodeBody(episode: EpisodeState, reason: string): void {
    try {
      episode.channel.shutdown(reason);
    } catch {
      // ignore
    }
    releaseRlBody(this.bot);
    try {
      this.deps.scheduler.cancel({ taskId: episode.taskId, reason: `rl-${reason}` });
    } catch {
      // ignore
    }
  }

  private recordJournal(response: RlStepResponse, episode: EpisodeState): void {
    if (this.journalIds.has(episode.episodeId)) return;
    const record: RlJournalRecord = {
      episodeId: episode.episodeId,
      stepId: response.info.stepId,
      seed: episode.seed,
      task: episode.task,
      stage: episode.stage,
      reward: response.reward,
      terminated: response.terminated,
      truncated: response.truncated,
      reason: response.info.reason,
      at: this.now(),
    };
    this.journalIds.add(record.episodeId);
    this.journal.push(record);
    while (this.journal.length > RL_JOURNAL_CAPACITY) {
      const dropped = this.journal.shift();
      if (dropped) this.journalIds.delete(dropped.episodeId);
    }
    if (this.deps.journalPath) {
      try {
        appendFileSync(this.deps.journalPath, `${JSON.stringify(record)}\n`, 'utf8');
      } catch (err) {
        this.log('rl: journal append failed', { error: this.errorText(err) });
      }
    }
  }

  private subscribeBody(): void {
    const bot: any = this.bot;
    const on = (event: string, handler: (...args: any[]) => void): void => {
      if (typeof bot?.on !== 'function') return;
      bot.on(event, handler);
      this.unsubscribers.push(() => {
        try {
          bot.removeListener(event, handler);
        } catch {
          // ignore
        }
      });
    };
    on('physicsTick', () => {
      this.physicsTicks += 1;
    });
    // Client-visible explosion packet: a creeper that self-destructs is a win
    // for the player even though there is no player attack to attribute it to.
    const client: any = (this.bot as any)._client;
    if (client && typeof client.on === 'function') {
      const onExplosion = (): void => {
        const episode = this.episode;
        if (!episode || episode.task !== 'combat' || episode.terminal) return;
        if (episode.opponent !== 'creeper') return;
        if (episode.died) return;
        episode.targetDead = true;
        episode.estimatedTargetHealth = 0;
        episode.killConfirmed = true;
        this.recordCombatEvent(episode, 'target', 'fuse', 0, episode.targetLastPos);
      };
      client.on('explosion', onExplosion);
      this.unsubscribers.push(() => {
        try {
          client.removeListener('explosion', onExplosion);
        } catch {
          // ignore
        }
      });
    }
    on('death', () => {
      this.diedSinceReset = true;
      const episode = this.episode;
      if (!episode || episode.terminal) return;
      episode.died = true;
      episode.selfHealth = 0;
      // Death immediately clears controls; the tick wait also breaks early.
      releaseRlBody(this.bot);
    });
    on('health', () => {
      const episode = this.episode;
      if (!episode) return;
      const health = finiteOr((this.bot as any).health, NaN);
      if (!Number.isFinite(health)) return;
      const previous = episode.selfHealth;
      if (health <= 0) {
        episode.died = true;
        episode.selfHealth = 0;
      } else if (!episode.died) {
        episode.selfHealth = health;
      }
      if (episode.task === 'combat' && previous > health + 0.01 && !episode.terminal) {
        const target = this.targetEntity(episode);
        this.recordCombatEvent(
          episode,
          'target',
          'damaged',
          previous - health,
          target?.position ?? episode.targetLastPos,
        );
      }
    });
    on('entitySwingArm', (entity: any) => {
      const episode = this.episode;
      if (!episode || episode.task !== 'combat' || episode.terminal) return;
      if (entity?.id !== episode.targetEntityId) return;
      this.noteTargetAttack(episode);
      const target = this.targetEntity(episode);
      this.recordCombatEvent(episode, 'target', 'swing', 0, target?.position ?? episode.targetLastPos);
    });
    on('entityHurt', (entity: any) => {
      const episode = this.episode;
      if (!episode || episode.task !== 'combat' || episode.terminal) return;
      if (entity?.id !== episode.targetEntityId) return;
      const tick = this.tick();
      const bySelf =
        episode.attackedTarget &&
        tick - episode.lastLegalAttackTick >= 0 &&
        tick - episode.lastLegalAttackTick < RL_ATTACK_ATTRIBUTION_TICKS;
      const arrowHit =
        episode.projectileInFlight &&
        episode.lastReleaseTick >= 0 &&
        tick - episode.lastReleaseTick < 60;
      const target = this.targetEntity(episode);
      if (bySelf || arrowHit) {
        episode.projectileInFlight = false;
        episode.targetHitsLanded += 1;
        episode.estimatedTargetHealth = Math.max(
          0,
          episode.estimatedTargetHealth - episode.expectedDamagePerHit / episode.targetMaxHealth,
        );
        episode.targetHealthUncertainty = clamp(0.03 + 0.02 * episode.targetHitsLanded, 0, 0.4);
        episode.recentTargetDamageFair = episode.expectedDamagePerHit;
        this.recordCombatEvent(
          episode,
          'self',
          'hit',
          episode.expectedDamagePerHit,
          target?.position ?? episode.targetLastPos,
        );
      } else {
        this.recordCombatEvent(
          episode,
          'other',
          'hit',
          0,
          target?.position ?? episode.targetLastPos,
        );
      }
      episode.lastTargetHitTick = tick;
    });
    on('entitySpawn', (entity: any) => {
      const episode = this.episode;
      if (!episode || episode.task !== 'combat' || episode.terminal) return;
      const name = String(entity?.name ?? entity?.displayName ?? '').toLowerCase();
      if (!name.includes('arrow') && !name.includes('trident')) return;
      if (episode.opponent !== 'skeleton') return;
      episode.lastProjectileTick = this.tick();
      episode.projectileEntityId = Number.isFinite(entity?.id) ? entity.id : null;
      episode.projectileLastPos = entity?.position
        ? { x: finiteOr(entity.position.x, 0), y: finiteOr(entity.position.y, 80), z: finiteOr(entity.position.z, 0) }
        : null;
      episode.projectileVelocity = entity?.velocity
        ? { x: finiteOr(entity.velocity.x, 0), y: finiteOr(entity.velocity.y, 0), z: finiteOr(entity.velocity.z, 0) }
        : null;
      episode.projectileSpawnTick = this.tick();
      this.noteTargetAttack(episode);
      this.recordCombatEvent(episode, 'target', 'projectile', 0, entity?.position ?? episode.targetLastPos);
    });
    on('entityDead', (entity: any) => {
      const episode = this.episode;
      if (!episode || entity?.id !== episode.targetEntityId) return;
      episode.targetDead = true;
      if (episode.task === 'combat') {
        episode.estimatedTargetHealth = 0;
        this.recordCombatEvent(episode, 'target', 'death', 0, episode.targetLastPos);
        // Combat targets are tagged/tracked for this episode. When the target
        // dies and the player is alive it is a combat win even if the packet
        // attribution window was missed; otherwise reward/eval silently lose kills.
        if (!episode.died) {
          episode.killConfirmed = true;
        }
      }
      const recent = this.tick() - episode.lastLegalAttackTick;
      if (episode.attackedTarget && recent >= 0 && recent < RL_ATTACK_ATTRIBUTION_TICKS) {
        episode.killConfirmed = true;
      }
    });
    on('entityGone', (entity: any) => {
      const episode = this.episode;
      if (!episode || entity?.id !== episode.targetEntityId) return;
      episode.targetGone = true;
    });
  }

  private recordCombatEvent(
    episode: EpisodeState,
    actor: CombatEvent['actor'],
    type: CombatEvent['type'],
    magnitude: number,
    source?: { x: number; z: number },
  ): void {
    const self = this.botPosition();
    const yaw = finiteOr((this.bot as any).entity?.yaw, 0);
    const forward = { x: -Math.sin(yaw), z: -Math.cos(yaw) };
    const right = { x: -Math.cos(yaw), z: Math.sin(yaw) };
    const dx = (source?.x ?? self.x) - self.x;
    const dz = (source?.z ?? self.z) - self.z;
    episode.combatEvents.push({
      tick: this.tick(),
      actor,
      type,
      magnitude: clamp(magnitude, 0, 100),
      dirForward: clamp(dx * forward.x + dz * forward.z, -1, 1),
      dirRight: clamp(dx * right.x + dz * right.z, -1, 1),
    });
    if (episode.combatEvents.length > 4) episode.combatEvents.shift();
  }

  private noteTargetAttack(episode: EpisodeState): void {
    const tick = this.tick();
    const last = episode.lastTargetSwingTick;
    if (last >= 0) {
      const interval = tick - last;
      if (interval > 0 && interval < 200) {
        episode.targetAttackIntervals.push(interval);
        if (episode.targetAttackIntervals.length > 5) episode.targetAttackIntervals.shift();
      }
    }
    episode.lastTargetSwingTick = tick;
  }

  private currentSelfHealth(episode: EpisodeState): number {
    if (episode.died) return 0;
    const health = finiteOr((this.bot as any).health, episode.selfHealth);
    if (Number.isFinite(health)) episode.selfHealth = health;
    return Math.max(0, episode.selfHealth);
  }

  private targetEntity(episode: EpisodeState): any | null {
    return (this.bot as any).entities?.[episode.targetEntityId] ?? null;
  }

  private distanceToTarget(episode: EpisodeState): number {
    const self = this.botPosition();
    const target = this.targetEntity(episode);
    const t = target?.position ?? episode.targetLastPos;
    return Math.hypot(t.x - self.x, t.y - self.y, t.z - self.z);
  }

  private botPosition(): { x: number; y: number; z: number } {
    const pos = (this.bot as any).entity?.position;
    return {
      x: finiteOr(pos?.x, 0.5),
      y: finiteOr(pos?.y, 80),
      z: finiteOr(pos?.z, 0.5),
    };
  }

  private heldWeaponName(): string | null {
    const bot: any = this.bot;
    const quickBarSlot = typeof bot.quickBarSlot === 'number' ? bot.quickBarSlot : 0;
    return bareName(bot.heldItem) ?? bareName(bot.inventory?.slots?.[36 + quickBarSlot]) ?? null;
  }

  private isOutOfArena(): boolean {
    const pos = this.botPosition();
    return Math.abs(pos.x) > RL_ARENA_LIMIT_XZ || Math.abs(pos.z) > RL_ARENA_LIMIT_XZ || pos.y < RL_ARENA_MIN_Y || pos.y > RL_ARENA_MAX_Y;
  }

  private tick(): number {
    if (this.deps.tickSource) return this.deps.tickSource();
    const counter = (this.bot as any).physicsTickCounter;
    if (typeof counter === 'number' && Number.isFinite(counter)) return counter;
    return this.physicsTicks;
  }

  private readiness(): { ready: boolean; reason: string | null } {
    const bot: any = this.bot;
    if (!bot) return { ready: false, reason: 'bot unavailable' };
    if (!bot.entity) return { ready: false, reason: 'bot has no entity yet' };
    if (bot.entity.isValid === false) return { ready: false, reason: 'bot entity invalid' };
    if (typeof bot.health !== 'number' || !Number.isFinite(bot.health)) {
      return { ready: false, reason: 'bot health unreadable' };
    }
    if (!bot.game) return { ready: false, reason: 'game state not ready' };
    return { ready: true, reason: null };
  }

  private safeSessionId(): string {
    try {
      return this.deps.scheduler.sessionId();
    } catch {
      return 'unknown';
    }
  }

  private safeIntentRevision(): number {
    try {
      return this.deps.scheduler.intentRevision();
    } catch {
      return 0;
    }
  }

  private async withMutation<T>(work: () => Promise<T>): Promise<T> {
    if (this.busy) throw new RlConflictError('another mutation is in progress');
    this.busy = true;
    try {
      return await work();
    } finally {
      this.busy = false;
    }
  }

  private log(message: string, extra?: Record<string, unknown>): void {
    this.deps.log?.(message, extra);
  }

  private errorText(err: unknown): string {
    if (err instanceof RlRequestError) return err.message;
    if (err instanceof RlChannelError) return err.message;
    return err instanceof Error ? err.message : String(err);
  }

  private get bot(): Bot {
    return this.deps.bot;
  }
}
