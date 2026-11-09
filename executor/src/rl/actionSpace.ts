/**
 * Canonical discrete look-action bins for the RL contract.
 *
 * The 9-head combat action (the one used by mc-rl-v2 combat and the
 * multi-mob/multi-entity bridges) uses a *centred* yaw/pitch layout:
 *
 *   yaw   head 0..6 -> [-15, -5, -1, 0, +1, +5, +15] degrees (neutral = 3)
 *   pitch head 0..2 -> [-10, 0, +10] degrees              (neutral = 1)
 *
 * The legacy 6/8-head duel/navigation action keeps the original layout from
 * AGENT_REPRODUCTION_SPEC.md §10.4 (zero at index 0):
 *
 *   yaw   head 0..4 -> [0, -15, -5, +5, +15] degrees
 *   pitch head 0..2 -> [0, -10, +10] degrees
 *
 * These constants are the single source of truth for the executor.  The
 * Python (`mc_rl.action_bins`) and JS (`tools/action-bins.mjs`) modules mirror
 * them; keep all three in sync.
 */

export const COMBAT_YAW_OPTIONS_DEG = [-15, -5, -1, 0, 1, 5, 15] as const;
export const COMBAT_PITCH_OPTIONS_DEG = [-10, 0, 10] as const;
export const COMBAT_NEUTRAL_YAW_HEAD = 3;
export const COMBAT_NEUTRAL_PITCH_HEAD = 1;

export const DEFAULT_YAW_OPTIONS_DEG = [0, -15, -5, 5, 15] as const;
export const DEFAULT_PITCH_OPTIONS_DEG = [0, -10, 10] as const;
export const DEFAULT_NEUTRAL_YAW_HEAD = 0;
export const DEFAULT_NEUTRAL_PITCH_HEAD = 0;

export function isCombatTask(task: string | undefined): boolean {
  return task === 'combat';
}

export function yawOptionsFor(task: string | undefined): readonly number[] {
  return isCombatTask(task) ? COMBAT_YAW_OPTIONS_DEG : DEFAULT_YAW_OPTIONS_DEG;
}

export function pitchOptionsFor(task: string | undefined): readonly number[] {
  return isCombatTask(task) ? COMBAT_PITCH_OPTIONS_DEG : DEFAULT_PITCH_OPTIONS_DEG;
}

export function neutralYawHeadFor(task: string | undefined): number {
  return isCombatTask(task) ? COMBAT_NEUTRAL_YAW_HEAD : DEFAULT_NEUTRAL_YAW_HEAD;
}

export function neutralPitchHeadFor(task: string | undefined): number {
  return isCombatTask(task) ? COMBAT_NEUTRAL_PITCH_HEAD : DEFAULT_NEUTRAL_PITCH_HEAD;
}

export function yawDeltaDegFor(task: string | undefined, head: number | undefined): number {
  const options = yawOptionsFor(task);
  const index = head ?? neutralYawHeadFor(task);
  return options[index] ?? 0;
}

export function pitchDeltaDegFor(task: string | undefined, head: number | undefined): number {
  const options = pitchOptionsFor(task);
  const index = head ?? neutralPitchHeadFor(task);
  return options[index] ?? 0;
}
