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
 * ``combat`` is the fair-information task added for the general combat policy
 * (P0/P1 of docs/archive/rl-v3-typed/RL_V3_PLAN.md). It keeps the protocol envelope so v2 clients
 * stay valid, but uses a larger, task-specific observation:
 *
 *  - no RCON target health: ``estimatedTargetHealth`` is derived from observed
 *    hits and a weapon/armour damage model;
 *  - explicit opponent type (zombie / skeleton / creeper), self coordinates,
 *    loadout stats and an event-history ring;
 *  - same eight action heads as duel (single opponent, target selection is a
 *    later P2 addition).
 */
export const RL_COMBAT_OBSERVATION_SIZE = 92;
export const RL_COMBAT_OBSERVATION_VERSION = 'mc-rl-combat-obs-v2';
export const RL_COMBAT_OPPONENTS = ['zombie', 'skeleton', 'creeper', 'spider', 'cow'] as const;
export type RlCombatOpponent = (typeof RL_COMBAT_OPPONENTS)[number];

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

export type RlCombatWeapon = 'iron_sword' | 'iron_axe' | 'fist';
export type RlCombatArmor = 'iron_chestplate' | 'none';

export interface RlCombatLoadout {
  weapon: RlCombatWeapon;
  shield: boolean;
  armor: RlCombatArmor;
}

export const RL_DEFAULT_COMBAT_LOADOUT: RlCombatLoadout = {
  weapon: 'iron_sword',
  shield: true,
  armor: 'iron_chestplate',
};

export function isRlCombatLoadout(value: unknown): value is RlCombatLoadout {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const candidate = value as Record<string, unknown>;
  return (
    (candidate.weapon === 'iron_sword' || candidate.weapon === 'iron_axe' || candidate.weapon === 'fist') &&
    typeof candidate.shield === 'boolean' &&
    (candidate.armor === 'iron_chestplate' || candidate.armor === 'none')
  );
}

export const RL_COMBAT_FEATURE_NAMES = [
  // self / loadout (0..14)
  'selfHealth',
  'selfAbsorption',
  'selfFood',
  'armorPoints',
  'weaponDamage',
  'weaponSpeed',
  'shieldActive',
  'attackCooldown',
  'onGround',
  'velocityForward',
  'velocityRight',
  'velocityY',
  'selfX',
  'selfZ',
  'boundaryDistance',
  // target (15..35)
  'targetPresent',
  'targetZombie',
  'targetSkeleton',
  'targetCreeper',
  'targetOther',
  'distance',
  'targetDx',
  'targetDz',
  'targetDy',
  'yawError',
  'pitchError',
  'visible',
  'targetVelocityForward',
  'targetVelocityRight',
  'estimatedTargetHealth',
  'targetHealthUncertainty',
  'estimatedTargetReady',
  'targetReadyUncertainty',
  'inAttackRange',
  'targetArmorPoints',
  'targetWeaponClass',
  // history summary (36..43)
  'ageSinceTargetSwing',
  'ageSinceTargetHit',
  'targetAttacksLast2s',
  'recentSelfDamage',
  'recentTargetDamage',
  'projectileAge',
  'projectileThreat',
  'fuseEstimate',
  // arena / misc (44..53)
  'timeRemaining',
  'edgeForward',
  'edgeBack',
  'edgeLeft',
  'edgeRight',
  'frontBlocked',
  'jumpReady',
  'sprintActive',
  'selfYaw',
  'selfPitch',
  // event ring, oldest -> newest, 4 events x 6 (54..77)
  'event0Age',
  'event0Actor',
  'event0Type',
  'event0Magnitude',
  'event0DirForward',
  'event0DirRight',
  'event1Age',
  'event1Actor',
  'event1Type',
  'event1Magnitude',
  'event1DirForward',
  'event1DirRight',
  'event2Age',
  'event2Actor',
  'event2Type',
  'event2Magnitude',
  'event2DirForward',
  'event2DirRight',
  'event3Age',
  'event3Actor',
  'event3Type',
  'event3Magnitude',
  'event3DirForward',
  'event3DirRight',
  // extra self state (78..79)
  'selfFireTicks',
  'targetHeight',
  // use/bow (80..87)
  'usingItem',
  'bowDrawTicks',
  'arrowCount',
  'selectedItemClass',
  'offhandShield',
  'projectileInFlight',
  'lastProjectileAge',
  'aimArc',
  'projectileRelativeForward',
  'projectileRelativeRight',
  'projectileDistance',
  'projectileTimeToImpact',
] as const;

export const RL_ACTION_NVEC = [3, 3, 5, 3, 2, 2, 2, 2] as const;
export const RL_ACTION_NVEC_COMBAT = [3, 3, 7, 3, 2, 2, 2, 2, 3] as const;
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
export const RL_ACTION_HEADS_COMBAT = [...RL_ACTION_HEADS, 'use'] as const;
export const RL_ACTION_TICKS = 4;
/** Combat needs a faster control loop than duel: 2 ticks (100 ms) per action. */
export const RL_COMBAT_ACTION_TICKS = 2;
export const RL_ACTION_TICK_MODE = 'hold-minimum-variable-step';

export const RL_CLIENT_ID_PATTERN = /^[A-Za-z0-9_-]{8,128}$/;
export const RL_MAX_BODY_BYTES = 8192;

/** Task ids understood by the bridge; reset bodies select one of these. */
export const RL_TASKS = ['duel', 'navigate', 'combat'] as const;
export type RlTask = (typeof RL_TASKS)[number];

/** Duel stages (`navigate` has no stages). */
export const RL_DUEL_STAGES = ['stationary', 'pursuit'] as const;
export type RlStage = (typeof RL_DUEL_STAGES)[number];

/** Default task when a reset body omits `task` (v1 clients stay valid). */
export const RL_DEFAULT_TASK: RlTask = 'duel';

export function isRlTask(value: unknown): value is RlTask {
  return value === 'duel' || value === 'navigate' || value === 'combat';
}

export function isRlCombatOpponent(value: unknown): value is RlCombatOpponent {
  return value === 'zombie' || value === 'skeleton' || value === 'creeper' || value === 'spider' || value === 'cow';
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
  {
    id: 'combat',
    stages: [],
    observationSize: RL_COMBAT_OBSERVATION_SIZE,
    actionNvec: [...RL_ACTION_NVEC_COMBAT],
    featureNames: [...RL_COMBAT_FEATURE_NAMES],
  },
] as const;

export type RlActionResult =
  | { ok: true; value: number[] }
  | { ok: false; reasons: string[] };

/** Validates eight integer action indices, one per head, against each head size. */
export function validateAction(
  action: unknown,
  nvecSpec: readonly number[] = RL_ACTION_NVEC,
): RlActionResult {
  if (!Array.isArray(action)) return { ok: false, reasons: ['action must be an array'] };
  if (action.length !== nvecSpec.length) {
    return { ok: false, reasons: [`action must have ${nvecSpec.length} entries, got ${action.length}`] };
  }
  const value: number[] = [];
  const reasons: string[] = [];
  for (let head = 0; head < nvecSpec.length; head++) {
    const nvec = nvecSpec[head] as number;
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
  | {
      ok: true;
      value: { seed?: number; stage: RlStage; task: RlTask; opponent?: RlCombatOpponent; loadout?: RlCombatLoadout };
    }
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
  let opponent: RlCombatOpponent | undefined;
  if (body.opponent !== undefined) {
    if (!isRlCombatOpponent(body.opponent)) {
      reasons.push(`opponent must be one of ${RL_COMBAT_OPPONENTS.join(', ')}`);
    } else if (task !== 'combat') {
      reasons.push(`opponent is only valid for the combat task, got task=${task}`);
    } else {
      opponent = body.opponent;
    }
  }
  let loadout: RlCombatLoadout | undefined;
  if (body.loadout !== undefined) {
    if (!isRlCombatLoadout(body.loadout)) {
      reasons.push("loadout must be {weapon: iron_sword|iron_axe|fist, shield: bool, armor: iron_chestplate|none}");
    } else if (task !== 'combat') {
      reasons.push(`loadout is only valid for the combat task, got task=${task}`);
    } else {
      loadout = body.loadout;
    }
  }
  if (reasons.length > 0) return { ok: false, reasons };
  const value: {
    stage: RlStage;
    task: RlTask;
    seed?: number;
    opponent?: RlCombatOpponent;
    loadout?: RlCombatLoadout;
  } = { stage, task };
  if (seed !== undefined) value.seed = seed;
  if (opponent !== undefined) value.opponent = opponent;
  if (loadout !== undefined) value.loadout = loadout;
  return { ok: true, value };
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
  const action = Array.isArray(body.action) && body.action.length === RL_ACTION_NVEC_COMBAT.length
    ? validateAction(body.action, RL_ACTION_NVEC_COMBAT)
    : validateAction(body.action, RL_ACTION_NVEC);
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
