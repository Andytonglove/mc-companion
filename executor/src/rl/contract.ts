/**
 * RL wire contract (mc-rl-v2), task-oriented.
 *
 * v2 replaces the combat-only `mc-rl-v1` fixed duel contract with a small task
 * registry while keeping one observation/action space for every task:
 *
 *  - `mc-rl-v2`, a fixed 48-dim float32 observation in [-1, 1];
 *  - eight discrete action heads (the v1 six plus `jump` and `sprint`);
 *  - two tasks: `duel` (stages `stationary`/`pursuit`) and `navigate`
 *    (seeded obstacle course, goal-reaching reward).
 *
 * Feature order is part of the model contract: demonstrations were collected
 * against exactly this order and must be re-collected before changing it. The
 * first 32 features keep the v1 duel order; features 32..47 are navigation
 * extras (`taskNavigate` distinguishes the tasks for a future shared policy).
 */

export const RL_PROTOCOL_VERSION = 'mc-rl-v2';
export const RL_OBSERVATION_SIZE = 48;
export const RL_OBSERVATION_VERSION = 'mc-rl-obs-v2';

/**
 * Feature order is part of the model contract: demos were collected against
 * exactly this order and must be re-collected before changing it.
 */
export const RL_FEATURE_NAMES = [
  // v1 duel features (indices 0..31, order unchanged)
  'selfHealth',
  'targetHealth',
  'distance',
  'yawError',
  'pitchError',
  'sinYawError',
  'cosYawError',
  'attackCooldown',
  'visible',
  'onGround',
  'velocityForward',
  'velocityRight',
  'velocityY',
  'targetVelocityForward',
  'targetVelocityRight',
  'targetPresent',
  'lastSelfDamage',
  'lastTargetDamage',
  'timeRemaining',
  'edgeForward',
  'edgeBack',
  'edgeLeft',
  'edgeRight',
  'frontBlocked',
  'targetDx',
  'targetDz',
  'targetDy',
  'shieldActive',
  'attackIssued',
  'stagePursuit',
  'inAttackRange',
  'hasWeapon',
  // v2 task extras (indices 32..47)
  'goalForward',
  'goalRight',
  'goalDy',
  'goalDistance',
  'goalSinYawError',
  'goalCosYawError',
  'gapAhead',
  'headBlocked',
  'wallAhead',
  'solidLeft',
  'solidRight',
  'goalVelocityAlign',
  'taskNavigate',
  'jumpReady',
  'sprintActive',
  'courseProgress',
] as const;

export const RL_ACTION_NVEC = [3, 3, 5, 3, 2, 2, 2, 2] as const;
export const RL_ACTION_HEADS = [
  'forward',
  'strafe',
  'yaw',
  'pitch',
  'attack',
  'shield',
  'jump',
  'sprint',
] as const;
export const RL_ACTION_TICKS = 4;
export const RL_ACTION_TICK_MODE = 'hold-minimum-variable-step';

export const RL_CLIENT_ID_PATTERN = /^[A-Za-z0-9_-]{8,128}$/;
export const RL_MAX_BODY_BYTES = 8192;

/** Task ids understood by the bridge; reset bodies select one of these. */
export const RL_TASKS = ['duel', 'navigate'] as const;
export type RlTask = (typeof RL_TASKS)[number];

/** Duel stages (`navigate` has no stages). */
export const RL_DUEL_STAGES = ['stationary', 'pursuit'] as const;
export type RlStage = (typeof RL_DUEL_STAGES)[number];

/** Default task when a reset body omits `task` (v1 clients stay valid). */
export const RL_DEFAULT_TASK: RlTask = 'duel';

export function isRlTask(value: unknown): value is RlTask {
  return value === 'duel' || value === 'navigate';
}

export function isRlStage(value: unknown): value is RlStage {
  return value === 'stationary' || value === 'pursuit';
}

/** Per-task metadata advertised by `/health`. */
export interface RlTaskInfo {
  id: RlTask;
  stages: readonly string[];
  observationSize: number;
  actionNvec: readonly number[];
  featureNames: readonly string[];
}

export const RL_TASK_INFO: readonly RlTaskInfo[] = [
  {
    id: 'duel',
    stages: [...RL_DUEL_STAGES],
    observationSize: RL_OBSERVATION_SIZE,
    actionNvec: [...RL_ACTION_NVEC],
    featureNames: [...RL_FEATURE_NAMES],
  },
  {
    id: 'navigate',
    stages: [],
    observationSize: RL_OBSERVATION_SIZE,
    actionNvec: [...RL_ACTION_NVEC],
    featureNames: [...RL_FEATURE_NAMES],
  },
] as const;

export type RlActionResult =
  | { ok: true; value: number[] }
  | { ok: false; reasons: string[] };

/** Validates eight integer action indices, one per head, against each head size. */
export function validateAction(action: unknown): RlActionResult {
  if (!Array.isArray(action)) return { ok: false, reasons: ['action must be an array'] };
  if (action.length !== RL_ACTION_NVEC.length) {
    return { ok: false, reasons: [`action must have ${RL_ACTION_NVEC.length} entries, got ${action.length}`] };
  }
  const value: number[] = [];
  const reasons: string[] = [];
  for (let head = 0; head < RL_ACTION_NVEC.length; head++) {
    const nvec = RL_ACTION_NVEC[head] as number;
    const raw = action[head];
    if (typeof raw !== 'number' || !Number.isInteger(raw)) {
      reasons.push(`head ${head} must be an integer`);
      continue;
    }
    if (raw < 0 || raw >= nvec) {
      reasons.push(`head ${head} out of range [0, ${nvec - 1}]: ${raw}`);
      continue;
    }
    value.push(raw);
  }
  if (reasons.length > 0) return { ok: false, reasons };
  return { ok: true, value };
}

export type ResetValidation =
  | { ok: true; value: { seed?: number; stage: RlStage; task: RlTask } }
  | { ok: false; reasons: string[] };

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function validateResetBody(body: unknown): ResetValidation {
  if (!isPlainObject(body)) return { ok: false, reasons: ['body must be a JSON object'] };
  const reasons: string[] = [];
  let seed: number | undefined;
  if (body.seed !== undefined) {
    if (typeof body.seed !== 'number' || !Number.isSafeInteger(body.seed)) {
      reasons.push('seed must be a JavaScript safe integer');
    } else if (body.seed < 0) {
      reasons.push('seed must be >= 0');
    } else {
      seed = body.seed;
    }
  }
  let task: RlTask = RL_DEFAULT_TASK;
  if (body.task !== undefined) {
    if (!isRlTask(body.task)) {
      reasons.push(`task must be one of ${RL_TASKS.join(', ')}`);
    } else {
      task = body.task;
    }
  }
  let stage: RlStage = 'stationary';
  if (body.stage !== undefined) {
    if (!isRlStage(body.stage)) {
      reasons.push(`stage must be one of ${RL_DUEL_STAGES.join(', ')}`);
    } else if (task !== 'duel') {
      reasons.push(`stage is only valid for the duel task, got task=${task}`);
    } else {
      stage = body.stage;
    }
  }
  if (reasons.length > 0) return { ok: false, reasons };
  return seed === undefined
    ? { ok: true, value: { stage, task } }
    : { ok: true, value: { seed, stage, task } };
}

export type StepValidation =
  | { ok: true; value: { episodeId: string; stepId: number; action: number[] } }
  | { ok: false; reasons: string[] };

export function validateStepBody(body: unknown): StepValidation {
  if (!isPlainObject(body)) return { ok: false, reasons: ['body must be a JSON object'] };
  const reasons: string[] = [];
  let episodeId = '';
  if (typeof body.episodeId !== 'string' || body.episodeId.length === 0 || body.episodeId.length > 128) {
    reasons.push('episodeId must be a non-empty string of at most 128 characters');
  } else {
    episodeId = body.episodeId;
  }
  let stepId = 0;
  if (typeof body.stepId !== 'number' || !Number.isInteger(body.stepId) || body.stepId < 1) {
    reasons.push('stepId must be an integer >= 1');
  } else {
    stepId = body.stepId;
  }
  const action = validateAction(body.action);
  if (!action.ok) reasons.push(...action.reasons);
  if (reasons.length > 0) return { ok: false, reasons };
  return { ok: true, value: { episodeId, stepId, action: (action as { ok: true; value: number[] }).value } };
}

export type ClientValidation = { ok: true; value: string } | { ok: false; reasons: string[] };

export function validateClientId(value: unknown): ClientValidation {
  if (typeof value !== 'string' || !RL_CLIENT_ID_PATTERN.test(value)) {
    return { ok: false, reasons: ['X-Training-Client must be 8..128 characters of [A-Za-z0-9_-]'] };
  }
  return { ok: true, value };
}
