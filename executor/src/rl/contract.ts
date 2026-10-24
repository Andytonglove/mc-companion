/**
 * RL wire contract (AGENT_REPRODUCTION_SPEC.md section 10.3-10.6).
 *
 * The RL bridge is independent of the planner bridge schema (`schemaVersion:
 * '1'`): it speaks `protocolVersion: 'mc-rl-v1'`, a fixed 32-dim float
 * observation, six discrete action heads and a 4-tick minimum variable step.
 */

export const RL_PROTOCOL_VERSION = 'mc-rl-v1';
export const RL_OBSERVATION_SIZE = 32;

/**
 * Feature order is part of the model contract: demos were collected against
 * exactly this order and must be re-collected before changing it.
 */
export const RL_FEATURE_NAMES = [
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
] as const;

export const RL_ACTION_NVEC = [3, 3, 5, 3, 2, 2] as const;
export const RL_ACTION_TICKS = 4;
export const RL_ACTION_TICK_MODE = 'hold-minimum-variable-step';

export const RL_CLIENT_ID_PATTERN = /^[A-Za-z0-9_-]{8,128}$/;
export const RL_MAX_BODY_BYTES = 8192;

export type RlStage = 'stationary' | 'pursuit';

export type RlActionResult =
  | { ok: true; value: number[] }
  | { ok: false; reasons: string[] };

/** Validates six integer action indices, one per head, against each head size. */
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
  | { ok: true; value: { seed?: number; stage: RlStage } }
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
  let stage: RlStage = 'stationary';
  if (body.stage !== undefined) {
    if (body.stage !== 'stationary' && body.stage !== 'pursuit') {
      reasons.push("stage must be 'stationary' or 'pursuit'");
    } else {
      stage = body.stage;
    }
  }
  if (reasons.length > 0) return { ok: false, reasons };
  return seed === undefined ? { ok: true, value: { stage } } : { ok: true, value: { seed, stage } };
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

export function isRlStage(value: unknown): value is RlStage {
  return value === 'stationary' || value === 'pursuit';
}
