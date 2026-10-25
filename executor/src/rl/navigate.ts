/**
 * Navigation task for the isolated RL bridge (`mc-rl-v2`, task `navigate`).
 *
 * The task is a seeded obstacle course on the existing training arena floor
 * (stone at y=79, barrier perimeter at +-12).  Everything here is pure and
 * deterministic so the Node controller only has to send the RCON commands and
 * the Python side can reason about rewards without touching the world.
 *
 * Geometry (world coordinates):
 *
 *   - floor:        stone at y=79, x,z in [-12, 12];
 *   - side walls:   stone at z = -4 and z = 4, x in [-10, 10], y = 80..82;
 *   - corridor:     interior z in [-3, 3], start at x=-9.5, goal at x=9.5;
 *   - two cross walls at x=-4 and x=2 with a seeded 2-wide, 2-high doorway;
 *   - one 2-wide floor gap at x in [-7, -6] (jump required);
 *   - one 1-block step at x=6 across the corridor (jump-up required);
 *   - two seeded 1x1 pillars in the middle of the corridor.
 *
 * Rewards are computed by the controller but the constants live here so tests
 * and tools share one definition.
 */

export interface NavPoint {
  x: number;
  y: number;
  z: number;
}

export interface NavCourse {
  seed: number;
  start: NavPoint;
  goal: NavPoint;
  /** RCON commands that rebuild the course; idempotent per seed. */
  commands: string[];
  /** Doorway columns per cross wall (debug/verification). */
  doors: { wallX: number; z0: number; z1: number }[];
  pillars: { x: number; z: number }[];
}

export const NAV_START_X = -9.5;
export const NAV_GOAL_X = 9.5;
export const NAV_Y = 80;
export const NAV_FLOOR_Y = 79;
export const NAV_CORRIDOR_MIN_Z = -4;
export const NAV_CORRIDOR_MAX_Z = 4;
export const NAV_INTERIOR_MIN_Z = -3;
export const NAV_INTERIOR_MAX_Z = 3;
export const NAV_MAX_TICKS = 600;
export const NAV_MAX_WALL_MS = 60000;
/** Below this y the body has fallen off the course (terminated, not timeout). */
export const NAV_FALL_Y = 79.0;
export const NAV_OUT_LIMIT_X = 11.5;
export const NAV_OUT_LIMIT_Z = 5.5;
export const NAV_MAX_Y = 84;
export const NAV_GOAL_RADIUS = 1.0;
export const NAV_SUCCESS_Y_MIN = 79.5;
export const NAV_SUCCESS_Y_MAX = 81.5;

export const NAV_REWARD = {
  progressWeight: 0.5,
  timePenalty: 0.01,
  success: 10,
  fell: -5,
  outOfCourse: -5,
  timeout: -0.5,
} as const;

/** Deterministic LCG shared with `controller.createLcg` (spec 10.2). */
function createLcg(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function pickInt(next: () => number, min: number, max: number): number {
  return min + Math.floor(next() * (max - min + 1));
}

/** Builds the deterministic course for a seed (pure; no I/O). */
export function buildNavCourse(seed: number): NavCourse {
  const next = createLcg(seed);
  // The straight corridor axis (z=0.5) stays clear in phase 1: doors cover the
  // centre and pillars are placed on the sides. Steering around arbitrary
  // obstacles is a later curriculum stage.
  const start: NavPoint = { x: NAV_START_X, y: NAV_Y, z: 0.5 };
  const goal: NavPoint = { x: NAV_GOAL_X, y: NAV_Y, z: 0.5 };

  const commands: string[] = [
    // Restore the floor and clear the build volume before every episode.
    'fill -12 79 -12 12 79 12 minecraft:stone',
    'fill -12 80 -12 12 84 12 minecraft:air',
  ];

  // Side walls keep the course a corridor so the gap cannot be walked around.
  commands.push(
    `fill -10 ${NAV_Y} ${NAV_CORRIDOR_MIN_Z} 10 ${NAV_Y + 2} ${NAV_CORRIDOR_MIN_Z} minecraft:stone`,
    `fill -10 ${NAV_Y} ${NAV_CORRIDOR_MAX_Z} 10 ${NAV_Y + 2} ${NAV_CORRIDOR_MAX_Z} minecraft:stone`,
  );

  const doors: NavCourse['doors'] = [];
  for (const wallX of [-4, 2]) {
    // Two-wide doorway covering the centre line: z0 in {-1, 0} so the straight
    // path through z=0.5 is always open.
    const z0 = pickInt(next, -1, 0);
    const z1 = z0 + 1;
    commands.push(
      `fill ${wallX} ${NAV_Y} ${NAV_INTERIOR_MIN_Z} ${wallX} ${NAV_Y + 2} ${NAV_INTERIOR_MAX_Z} minecraft:stone`,
      `fill ${wallX} ${NAV_Y} ${z0} ${wallX} ${NAV_Y + 1} ${z1} minecraft:air`,
    );
    doors.push({ wallX, z0, z1 });
  }

  // Two-wide gap: the body must jump; a fall ends the episode below y=79.
  commands.push(
    `fill -7 ${NAV_FLOOR_Y} ${NAV_INTERIOR_MIN_Z} -6 ${NAV_FLOOR_Y} ${NAV_INTERIOR_MAX_Z} minecraft:air`,
  );

  // One-block step up: walk into it and jump, or the body is blocked.
  commands.push(
    `fill 6 ${NAV_Y} ${NAV_INTERIOR_MIN_Z} 6 ${NAV_Y} ${NAV_INTERIOR_MAX_Z} minecraft:stone`,
  );

  // Two 1x1 pillars in open corridor sections (never on a door/wall/gap cell).
  const blockedX = new Set([-4, 2, -7, -6, 6]);
  const pillars: NavCourse['pillars'] = [];
  const used = new Set<string>();
  for (let attempt = 0; attempt < 40 && pillars.length < 2; attempt++) {
    const x = pickInt(next, -2, 5);
    // Side columns only: |z| in {2, 3} keeps the centre line clear.
    const z = next() < 0.5 ? -2 : 2;
    if (blockedX.has(x) || used.has(`${x},${z}`)) continue;
    used.add(`${x},${z}`);
    pillars.push({ x, z });
    commands.push(`fill ${x} ${NAV_Y} ${z} ${x} ${NAV_Y + 1} ${z} minecraft:stone`);
  }

  return { seed, start, goal, commands, doors, pillars };
}

export function navDistance(a: { x: number; y: number; z: number }, b: NavPoint): number {
  return Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
}

export function navHorizontalDistance(a: { x: number; z: number }, b: { x: number; z: number }): number {
  return Math.hypot(b.x - a.x, b.z - a.z);
}

/** True when the body stands on the goal pad. */
export function isNavGoalReached(
  pos: { x: number; y: number; z: number },
  goal: NavPoint,
): boolean {
  return (
    navHorizontalDistance(pos, goal) <= NAV_GOAL_RADIUS &&
    pos.y >= NAV_SUCCESS_Y_MIN &&
    pos.y <= NAV_SUCCESS_Y_MAX
  );
}

/** True when the body fell off (or below) the course. */
export function isNavFallen(pos: { x: number; y: number; z: number }): boolean {
  return pos.y < NAV_FALL_Y;
}

/** True when the body left the course bounds without falling. */
export function isNavOutOfCourse(pos: { x: number; y: number; z: number }): boolean {
  return Math.abs(pos.x) > NAV_OUT_LIMIT_X || Math.abs(pos.z) > NAV_OUT_LIMIT_Z || pos.y > NAV_MAX_Y;
}
