/**
 * Core cross-layer types for the mc-companion executor.
 *
 * These declarations are the contract shared by the scheduler, the skills, the
 * HTTP bridge and the RL bridge. They mirror section 4 of
 * AGENT_REPRODUCTION_SPEC.md: one body owner at a time, priority driven by the
 * controller (never by the model), exactly one terminal state per task, and an
 * explicit effect-state channel for ambiguous side effects.
 */
import type { Bot } from 'mineflayer';
import type { NvnPolicyPort } from '../rl/nvnPolicyCombat.js';

// ---------------------------------------------------------------------------
// Priority and status vocabularies
// ---------------------------------------------------------------------------

/** Lower number = higher priority. The model never picks these. */
export type Priority = 0 | 1 | 2 | 3 | 4;

export const PRIORITY = {
  Reflex: 0,
  Player: 1,
  Arbiter: 2,
  Plan: 3,
  Proactive: 4,
} as const satisfies Record<string, Priority>;

export type PriorityName = keyof typeof PRIORITY;

/** Priority value -> canonical name, for diagnostics. */
export function priorityName(p: Priority): PriorityName {
  switch (p) {
    case 0:
      return 'Reflex';
    case 1:
      return 'Player';
    case 2:
      return 'Arbiter';
    case 3:
      return 'Plan';
    default:
      return 'Proactive';
  }
}

export const TASK_STATUSES = [
  'success',
  'failed',
  'preempted',
  'timeout',
  'unavailable',
  'cancelled',
] as const;

/** Exactly one of these is written per accepted task. `unknown` is never a status. */
export type TaskStatus = (typeof TASK_STATUSES)[number];

export function isTaskStatus(value: unknown): value is TaskStatus {
  return typeof value === 'string' && (TASK_STATUSES as readonly string[]).includes(value);
}

/** Whether the side effects of a terminal task are fully accounted for. */
export type EffectState = 'known' | 'unknown';

export const PLAN_STATUSES = [
  'accepted',
  'running',
  'done',
  'failed',
  'cancelled',
  'unknown',
] as const;

export type PlanStatus = (typeof PLAN_STATUSES)[number];

export function isPlanStatus(value: unknown): value is PlanStatus {
  return typeof value === 'string' && (PLAN_STATUSES as readonly string[]).includes(value);
}

/**
 * Who asked for the task. Origin is informational; priority is authoritative and
 * is assigned by the controller, never taken from the caller.
 */
export type TaskOrigin = 'player' | 'plan' | 'arbiter' | 'reflex' | 'rl' | 'proactive';

export type SchedulerStateName = 'idle' | 'running' | 'handover' | 'fault';

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface InventoryStack {
  /** Item name without namespace (e.g. "oak_log"). */
  name: string;
  count: number;
  /** Optional slot index when the producer knows it. */
  slot?: number;
}

export type EquipmentSlot =
  | 'hand'
  | 'off-hand'
  | 'head'
  | 'torso'
  | 'legs'
  | 'feet';

export type EntityCategory = 'hostile' | 'passive' | 'player' | 'unknown';

export interface ObservedEntity {
  id: number;
  /** Entity name as reported by minecraft-data (e.g. "zombie"). */
  name: string;
  /** Entity kind (e.g. "mob", "player", "object"). */
  type: string;
  category: EntityCategory;
  position: Vec3Like;
  distance: number;
  /** Present for players. */
  username?: string;
  /** Present for dropped item entities when readable via Mineflayer getDroppedItem(). */
  droppedItem?: { name: string; count: number };
}

export interface ChatLine {
  ts: number;
  username: string;
  message: string;
}

export interface CurrentTaskSnapshot {
  taskId: string;
  skillId: string;
  startedAt: number;
  priority: Priority;
  origin: TaskOrigin;
}

export type HostActivity =
  | 'idle'
  | 'moving'
  | 'mining'
  | 'building'
  | 'combat'
  | 'organizing'
  | 'unknown';

export type DayPhase = 'dawn' | 'day' | 'dusk' | 'night' | 'unknown';

export interface HostGazeTarget {
  kind: 'block' | 'entity';
  name: string;
  position: Vec3Like;
  distance: number;
  entityId?: number;
}

export interface HostSnapshot {
  username: string;
  present: boolean;
  position?: Vec3Like;
  distance?: number;
  yaw?: number;
  pitch?: number;
  heldItem?: string | null;
  offhandItem?: string | null;
  armor?: {
    head: string | null;
    torso: string | null;
    legs: string | null;
    feet: string | null;
  };
  sneaking?: boolean;
  sprinting?: boolean;
  sleeping?: boolean;
  lookingAtBot?: boolean;
  gazeTarget?: HostGazeTarget | null;
  activity?: HostActivity;
  /** Compact human-readable 60s timeline summary (oldest -> newest). */
  timeline?: string[];
  /** Recent hostile entity id the host engaged, if any. */
  recentCombatTargetId?: number | null;
}

export interface NearbyResourceSummary {
  name: string;
  count: number;
  nearestDistance: number;
}

export interface WorldSnapshot {
  timeOfDay?: number;
  dayPhase: DayPhase;
  lightLevel?: number | null;
  skyLight?: number | null;
  outdoors?: boolean;
  nearbyInteractables?: string[];
  nearbyResources?: NearbyResourceSummary[];
}

export type CompanionSignalKind =
  | 'activity_shift'
  | 'world_transition'
  | 'social_cue'
  | 'coop_milestone'
  | 'change_heartbeat';

export interface CompanionSignal {
  id: number;
  ts: number;
  kind: CompanionSignalKind;
  code: string;
  summary: string;
  data?: Record<string, unknown>;
}

/**
 * Structured factual snapshot. It carries no authority: a speaker name in
 * `chat` never grants command rights.
 */
export interface Observation {
  ts: number;
  sessionId: string;
  bot: {
    username: string;
    position: Vec3Like;
    health: number;
    food: number;
    oxygen: number;
    inWater: boolean;
    /** `null` when the underlying flag cannot be read (1.21.6 limitation). */
    onFire: boolean | null;
    dimension: string;
  };
  /** One entry per inventory stack, highest count first. Duplicates allowed. */
  inventory: InventoryStack[];
  equipment: Record<EquipmentSlot, string | null>;
  entities: ObservedEntity[];
  currentTask: CurrentTaskSnapshot | null;
  chat: ChatLine[];
  host: HostSnapshot | null;
  /** Optional world context (day phase, light, nearby chests/furnaces/beds). */
  world?: WorldSnapshot;
}

// ---------------------------------------------------------------------------
// Skills
// ---------------------------------------------------------------------------

/**
 * Ownership view handed to a skill so it can avoid cleaning up a successor's
 * body after a handover. `current()` returns the live ownership token.
 */
export interface OwnershipView {
  current(): number;
  /** True while `token` is still the active owner. */
  holds(token: number): boolean;
}

export interface TelemetrySink {
  mark(kind: string, data?: Record<string, unknown>): void;
}

export interface SkillContext {
  bot: Bot;
  hostPlayer: string;
  /** Cross-skill scratch space, cleared per session. */
  shared: Map<string, unknown>;
  observation(): Observation;
  ownership?: OwnershipView;
  log(message: string, extra?: Record<string, unknown>): void;
  telemetry?: TelemetrySink;
  /**
   * Registers a native body promise with the scheduler so a stop waits for it.
   * Skills MUST wrap `dig/equip/consume/placeBlock/activateBlock/craft/toss/
   * lookAt`, `pathfinder.goto`, `collectBlock.collect` and `tool.equipForBlock`.
   */
  track?: <T>(promise: Promise<T>, label?: string) => Promise<T>;
  /** Optional Phase 4 live NvN policy client for combat skills and reflexes. */
  nvnCombat?: NvnPolicyPort | null;
}

export interface PreconditionResult {
  ok: boolean;
  reasons: string[];
}

/** What a skill's `run` resolves with. Throwing means failure with no data. */
export interface SkillRunResult {
  /** Defaults to true. `false` maps to TaskStatus.failed. */
  ok?: boolean;
  reason?: string;
  effectState?: EffectState;
  metrics?: Record<string, number>;
  data?: Record<string, unknown>;
  /** Set false once an irreversible packet may have been sent. */
  retrySafe?: boolean;
}

export interface SkillDefinition<P = Record<string, unknown>> {
  id: string;
  title: string;
  description: string;
  /** JSON schema (draft 2020-12) for params; must forbid additional properties. */
  paramsSchema?: Record<string, unknown>;
  estimatedMs?: number;
  interruptible: boolean;
  maxRuntimeMs: number;
  cleanupMs?: number;
  preconditions(ctx: SkillContext, params?: Partial<P>): PreconditionResult;
  run(ctx: SkillContext, params: P, signal: AbortSignal): Promise<SkillRunResult>;
  cancel?(ctx: SkillContext, params: P, reason: string): Promise<void> | void;
}

export interface SkillDiagnosis {
  skillId: string;
  ok: boolean;
  reasons: string[];
}

/** Catalogue entry returned by GET /skills. */
export interface SkillSummary {
  id: string;
  title: string;
  description: string;
  paramsSchema?: Record<string, unknown>;
  estimatedMs?: number;
  interruptible: boolean;
  maxRuntimeMs: number;
  cleanupMs?: number;
}

// ---------------------------------------------------------------------------
// Tasks
// ---------------------------------------------------------------------------

export interface TaskResult {
  taskId: string;
  skillId: string;
  status: TaskStatus;
  durationMs: number;
  effectState?: EffectState;
  reason?: string;
  cancelReason?: string;
  metrics?: Record<string, number>;
  data?: Record<string, unknown>;
  planId?: string;
  stepIndex?: number;
  /** False once an irreversible packet may have been sent. */
  retrySafe?: boolean;
}

export interface TaskSubmission {
  taskId: string;
  skillId: string;
  params: Record<string, unknown>;
  /** Assigned by the controller; callers cannot raise it. */
  priority: Priority;
  origin: TaskOrigin;
  planId?: string;
  stepIndex?: number;
  /** Hard cap for this task; skills also carry maxRuntimeMs. */
  timeoutMs?: number;
  /** When present the submission is rejected unless it matches the live session. */
  sessionId?: string;
  intentRevision?: number;
  /**
   * Reflex semantics. `all` may interrupt a non-interruptible task;
   * `at-or-below` (default) only preempts interruptible tasks at priority >= 2.
   */
  interrupt?: 'all' | 'at-or-below';
}

export type SubmitRejectionStatus = 'unavailable' | 'cancelled' | 'failed';

export type SubmitOutcome =
  | { accepted: true }
  | { accepted: false; status: SubmitRejectionStatus; reasons: string[] };

export interface CancelRequest {
  /** Cancel a whole plan (takes precedence over taskId). */
  planId?: string;
  taskId?: string;
  reason?: string;
  sessionId?: string;
  intentRevision?: number;
}

export interface CancelOutcome {
  ok: boolean;
  /** Tasks that received a cancel request (may still be stopping). */
  cancelled: string[];
  reasons: string[];
  /** True when the request was rejected because identity was stale. */
  stale: boolean;
}

export interface ActiveTaskView {
  taskId: string;
  skillId: string;
  priority: Priority;
  origin: TaskOrigin;
  startedAt: number;
  planId?: string;
  stepIndex?: number;
}

export interface FaultInfo {
  code: string;
  reason: string;
  at: number;
}

export interface SchedulerState {
  sessionId: string;
  intentRevision: number;
  state: SchedulerStateName;
  faults: FaultInfo[];
  current: ActiveTaskView | null;
  queueDepth: number;
  /** Number of tracked native body operations still running. */
  bodyOperations: number;
  metrics: Record<string, number>;
}

export interface TaskEvent {
  cursor: number;
  ts: number;
  kind: 'task_end' | 'plan_end';
  taskId?: string;
  planId?: string;
  result?: TaskResult;
  planStatus?: PlanStatus;
}

export interface EventPage {
  events: TaskEvent[];
  nextCursor: number;
  /** True when history was dropped and the cursor jumped. */
  gap: boolean;
}

/**
 * The slice of the scheduler the HTTP bridge and the RL controller may use.
 * Implemented by core/scheduler.ts; faked in tests.
 */
export interface SchedulerPort {
  submit(submission: TaskSubmission): SubmitOutcome;
  cancel(request: CancelRequest): CancelOutcome;
  result(taskId: string): TaskResult | null;
  state(): SchedulerState;
  sessionId(): string;
  intentRevision(): number;
  /** Starts a new session; returns the new id. Old writes must be rejected. */
  beginSession(reason: string): string;
  /** Bumps the intent revision for host stop/control commands. */
  beginIntent(reason: string, kind: 'command' | 'stop'): number;
  clearFault(reason?: string): { ok: boolean; reasons: string[] };
  eventsAfter(cursor: number, limit?: number): EventPage;
  onTaskEnd(listener: (result: TaskResult) => void): () => void;
  onPlanEnd(listener: (planId: string, status: PlanStatus) => void): () => void;
}

// ---------------------------------------------------------------------------
// Plans (atomic, at most four steps)
// ---------------------------------------------------------------------------

export const MAX_PLAN_STEPS = 4;

export interface PlanStepRequest {
  taskId: string;
  skillId: string;
  params: Record<string, unknown>;
  timeoutMs?: number;
  reason?: string;
}

export interface PlanStepRecord {
  taskId: string;
  skillId: string;
  params: Record<string, unknown>;
  originalParams?: Record<string, unknown>;
  status: TaskStatus | 'pending' | 'running';
  result?: TaskResult;
}

export interface PlanRecord {
  schemaVersion: '1';
  sessionId: string;
  intentRevision: number;
  requestId: string;
  planId: string;
  commandId?: number;
  priority: Priority;
  acceptedAt: number;
  updatedAt: number;
  revision: number;
  status: PlanStatus;
  steps: PlanStepRecord[];
  expiresAt?: number;
  rootFailureId?: string;
  recoveryAttempt?: number;
}

export interface PlanAcceptEnvelope {
  plan: PlanRecord;
  duplicate: boolean;
  enforced: { priority: Priority; origin: 'plan' };
}

export type PlanAcceptOutcome =
  | { ok: true; plan: PlanRecord; duplicate: boolean }
  | { ok: false; code: 'invalid' | 'conflict' | 'stale' | 'capacity'; reasons: string[] };

// ---------------------------------------------------------------------------
// Commands (trusted input log fed to the planner)
// ---------------------------------------------------------------------------

/**
 * Commands are appended by the trusted chat router only. `chat` and `query`
 * commands are read-only and can never authorise a body plan.
 */
export type CommandKind = 'control' | 'chat' | 'query';

export type CommandStatus = 'pending' | 'claimed' | 'done' | 'failed';

export interface CommandRecord {
  id: number;
  kind: CommandKind;
  text: string;
  from: string;
  sessionId: string;
  intentRevision: number;
  createdAt: number;
  status: CommandStatus;
  /** Rule-based handling (no planner round trip needed). */
  handledByRule?: boolean;
  requestId?: string;
  claimedAt?: number;
  finishedAt?: number;
  detail?: string;
}

export interface CommandPage {
  commands: CommandRecord[];
  nextCursor: number;
  gap: boolean;
  sessionId: string;
  intentRevision: number;
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

export interface TelemetryEvent {
  /** Event kind, e.g. "command:raw", "task:end", "control:issue". */
  kind: string;
  ts: number;
  runId: string;
  sessionId: string;
  data?: Record<string, unknown>;
}

export interface TelemetryOptions {
  runId: string;
  sessionId: () => string;
  /** Per-kind detail cap; defaults to 5000. */
  maxPerKind?: number;
}

/** Error used when a stop could not be confirmed; keeps the body faulted. */
export class StopTimeoutError extends Error {
  readonly code = 'STOP_TIMEOUT';
  readonly effectState: EffectState = 'unknown';

  constructor(message: string) {
    super(message);
    this.name = 'StopTimeoutError';
  }
}

/** Error used when the caller's session/intent identity is stale. */
export class StaleIdentityError extends Error {
  readonly code = 'STALE_IDENTITY';

  constructor(message: string) {
    super(message);
    this.name = 'StaleIdentityError';
  }
}
