/**
 * Shared melee attack legality for the RL bridges.
 *
 * Mirrors the executor's `attackLegality` (executor/src/rl/controller.ts):
 * range <= 3.2, |yawError| < 0.22 rad, |pitchError| < 0.5 rad, 13-tick
 * cooldown, iron sword.  The Minecraft server itself only checks interaction
 * distance, so the bridges must enforce the same rules explicitly or training
 * and evaluation describe different games.
 */

export const ATTACK_RANGE = 3.2;
export const YAW_TOLERANCE_RAD = 0.22;
export const PITCH_TOLERANCE_RAD = 0.5;
export const ATTACK_COOLDOWN_TICKS = 13;
export const ALLY_CONE_RAD = Math.PI / 3;
export const ACTION_TICKS = 2;

export function wrapPi(angle) {
  let value = angle;
  while (value > Math.PI) value -= 2 * Math.PI;
  while (value < -Math.PI) value += 2 * Math.PI;
  return value;
}

export function yawErrorTo(selfPos, targetPos, yaw) {
  const dx = targetPos.x - selfPos.x;
  const dz = targetPos.z - selfPos.z;
  return wrapPi(Math.atan2(-dx, -dz) - yaw);
}

export function pitchErrorTo(selfPos, targetPos, pitch, targetHeight = 1.8) {
  const dx = targetPos.x - selfPos.x;
  const dy = targetPos.y - selfPos.y;
  const dz = targetPos.z - selfPos.z;
  const horizontal = Math.hypot(dx, dz);
  const height = Math.min(Number.isFinite(targetHeight) ? targetHeight : 1.8, 1.8);
  const pitchTarget = Math.atan2(dy + 0.55 * height - 1.62, Math.max(horizontal, 1e-6));
  return pitchTarget - pitch;
}

/**
 * @returns {{ok: boolean, reason?: string, yawError?: number, pitchError?: number, distance?: number}}
 */
export function checkAttack({
  selfPos,
  targetPos,
  yaw,
  pitch,
  targetHeight = 1.8,
  tick = 0,
  lastAttackTick = -Infinity,
  weaponName = null,
  visible = true,
  shielding = false,
  assist = false,
  targetIsAlly = false,
  allyInCone = false,
} = {}) {
  if (shielding) return { ok: false, reason: 'shielding' };
  if (!selfPos || !targetPos) return { ok: false, reason: 'target_missing' };
  if (targetIsAlly) return { ok: false, reason: 'ally_target' };

  const dx = targetPos.x - selfPos.x;
  const dy = targetPos.y - selfPos.y;
  const dz = targetPos.z - selfPos.z;
  const distance = Math.hypot(dx, dy, dz);
  if (!(distance <= ATTACK_RANGE)) return { ok: false, reason: 'out_of_range', distance };
  if (allyInCone) return { ok: false, reason: 'ally_in_cone', distance };

  const yawError = yawErrorTo(selfPos, targetPos, yaw);
  const pitchError = pitchErrorTo(selfPos, targetPos, pitch, targetHeight);
  if (!assist) {
    if (!(Math.abs(yawError) < YAW_TOLERANCE_RAD)) {
      return { ok: false, reason: 'yaw_error', yawError, pitchError, distance };
    }
    if (!(Math.abs(pitchError) < PITCH_TOLERANCE_RAD)) {
      return { ok: false, reason: 'pitch_error', yawError, pitchError, distance };
    }
  }
  if (!visible) return { ok: false, reason: 'not_visible', yawError, pitchError, distance };
  if (tick - lastAttackTick < ATTACK_COOLDOWN_TICKS) {
    return { ok: false, reason: 'cooldown', yawError, pitchError, distance };
  }
  if (weaponName) {
    const bare = String(weaponName).replace(/^minecraft:/, '').toLowerCase();
    const isMeleeWeapon =
      bare.endsWith('_sword') ||
      bare.endsWith('_axe') ||
      bare === 'trident' ||
      bare === 'mace';
    if (!isMeleeWeapon) {
      return { ok: false, reason: 'no_weapon', yawError, pitchError, distance };
    }
  }
  return { ok: true, yawError, pitchError, distance };
}
