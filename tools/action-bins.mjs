/**
 * Canonical discrete look-action bins for the 9-head combat action.
 *
 * Mirrors `mc_rl.action_bins` (Python) and
 * `executor/src/rl/actionSpace.ts` (TypeScript).
 *
 *   yaw   head 0..6 -> [-15, -5, -1, 0, +1, +5, +15] degrees (neutral = 3)
 *   pitch head 0..2 -> [-10, 0, +10] degrees                (neutral = 1)
 */

export const YAW_OPTIONS_DEG = [-15, -5, -1, 0, 1, 5, 15];
export const PITCH_OPTIONS_DEG = [-10, 0, 10];
export const YAW_OPTIONS_RAD = YAW_OPTIONS_DEG.map((value) => (value * Math.PI) / 180);
export const PITCH_OPTIONS_RAD = PITCH_OPTIONS_DEG.map((value) => (value * Math.PI) / 180);
export const NEUTRAL_YAW_HEAD = 3;
export const NEUTRAL_PITCH_HEAD = 1;

const YAW_DEADBAND_RAD = 0.005;
const PITCH_DEADBAND_RAD = 0.005;

export function quantizeHead(errorRad, optionsRad) {
  let best = 0;
  let bestError = Infinity;
  for (let index = 0; index < optionsRad.length; index += 1) {
    const delta = Math.abs(errorRad - optionsRad[index]);
    if (delta < bestError) {
      best = index;
      bestError = delta;
    }
  }
  return best;
}

export function yawHead(errorRad, deadband = YAW_DEADBAND_RAD) {
  if (Math.abs(errorRad) <= deadband) return NEUTRAL_YAW_HEAD;
  return quantizeHead(errorRad, YAW_OPTIONS_RAD);
}

export function pitchHead(errorRad, deadband = PITCH_DEADBAND_RAD) {
  if (Math.abs(errorRad) <= deadband) return NEUTRAL_PITCH_HEAD;
  return quantizeHead(errorRad, PITCH_OPTIONS_RAD);
}

export function yawDeltaRad(head) {
  return YAW_OPTIONS_RAD[head] ?? 0;
}

export function pitchDeltaRad(head) {
  return PITCH_OPTIONS_RAD[head] ?? 0;
}
