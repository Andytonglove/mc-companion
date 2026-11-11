/**
 * Pure rules for the 2v2 N-bot bridge (no mineflayer, no sockets).
 *
 * Keeping slot mapping, target masking and team reward here makes the parts
 * that a unit test can cover independent from the live server loop.
 *
 * Teams: A = {A1 learner, A2 scripted ally}, B = {B1, B2 scripted opponents}.
 * The observation has four fixed entity slots per bot:
 *   enemies first (stable team order), then the ally, then empty padding.
 * For A1 that is exactly [B1, B2, A2, empty], so slot k in the 5-wide target
 * head maps to entity slot k-1 (0 = "no target").
 */

export const TEAM_A = ['A1', 'A2'];
export const TEAM_B = ['B1', 'B2'];
export const ALL_BOTS = [...TEAM_A, ...TEAM_B];
export const K_ENTITY_SLOTS = 4;
export const TARGET_NVEC = K_ENTITY_SLOTS + 1;
/** 8-head target-lock action: target, forward, strafe, attack, shield, jump, sprint, use. */
export const ACTION_NVEC = [5, 3, 3, 2, 2, 2, 2, 3];

export function teamOf(key) {
  if (TEAM_A.includes(key)) return 'A';
  if (TEAM_B.includes(key)) return 'B';
  throw new Error(`unknown bot key: ${key}`);
}

export function enemiesOf(key) {
  return teamOf(key) === 'A' ? [...TEAM_B] : [...TEAM_A];
}

export function alliesOf(key) {
  return (teamOf(key) === 'A' ? [...TEAM_A] : [...TEAM_B]).filter((name) => name !== key);
}

/**
 * Fixed entity slots for one bot: live-team enemies in canonical order, then
 * its ally, then placeholders (at most four). `A1` -> ['B1', 'B2', 'A2'].
 */
export function slotsFor(key) {
  return [...enemiesOf(key), ...alliesOf(key)].slice(0, K_ENTITY_SLOTS);
}

/** Target head index -> bot key (0 = no target). Out-of-range / unknown -> null. */
export function targetNameForSlot(key, slot) {
  const index = Number(slot);
  if (!Number.isInteger(index) || index <= 0 || index > K_ENTITY_SLOTS) return null;
  return slotsFor(key)[index - 1] ?? null;
}

/**
 * 5-wide target mask: no-target is always legal; an entity slot is legal only
 * when that bot is alive, present and NOT an ally. `alive` maps bot key -> bool.
 */
export function targetMaskFor(key, alive) {
  const mask = new Array(TARGET_NVEC).fill(0);
  mask[0] = 1;
  const myTeam = teamOf(key);
  slotsFor(key).forEach((name, index) => {
    if (!alive[name]) return;
    if (teamOf(name) === myTeam) return; // ally: flagged isAlly + masked
    mask[index + 1] = 1;
  });
  return mask;
}

export function teamWiped(alive, team) {
  return (team === 'A' ? TEAM_A : TEAM_B).every((name) => !alive[name]);
}

/**
 * Dense team reward, same scale as the 2-bot target bridge
 * (`damage_to_enemies - 0.6 * damage_to_team - 0.01`, +10 win, -5 loss).
 * Ally damage taken is a team cost, not a separate friendly-fire term.
 */
export function teamReward({ damageEnemies = 0, damageSelf = 0, damageAlly = 0, won = false, lost = false } = {}) {
  let reward = Number(damageEnemies) - 0.6 * (Number(damageSelf) + Number(damageAlly)) - 0.01;
  if (won) reward += 10;
  if (lost) reward -= 5;
  return reward;
}
