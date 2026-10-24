/**
 * HUT_5X5 blueprint data and verification helpers (spec 7.9).
 *
 * Local coordinates: feet level y=0, the existing ground is y=-1. The 5x5
 * perimeter is walled at y=0..2 except for a two-block doorway and three window
 * apertures; the 5x5 roof sits at y=3. Nothing is placed for the base (the
 * existing ground is the floor) and the 3x3x3 interior stays air.
 */
import { stripNamespace } from './params.js';

export interface BlueprintBlock {
  x: number;
  y: number;
  z: number;
  kind: 'wall' | 'roof';
}

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export const HUT_MATERIALS = ['oak_planks', 'spruce_planks', 'birch_planks', 'cobblestone'] as const;
export type HutMaterial = (typeof HUT_MATERIALS)[number];

export const HUT_SIZE = [5, 4, 5] as const;
/** Blocks the bot must own before it starts (43 walls + 25 roof). */
export const HUT_REQUIRED_BLOCKS = 68;
/** Real placement reach; never widened for convenience. */
export const HUT_REACH = 4.3;
export const HUT_EYE_HEIGHT = 1.62;
/** Keep the body half a block away from the target cell. */
export const HUT_STANDING_MARGIN = 0.5;

const DOORWAY: ReadonlyArray<readonly [number, number, number]> = [
  [2, 0, 0],
  [2, 1, 0],
];
const WINDOWS: ReadonlyArray<readonly [number, number, number]> = [
  [0, 1, 2],
  [4, 1, 2],
  [2, 1, 4],
];

function openingKey(x: number, y: number, z: number): string {
  return `${x},${y},${z}`;
}

const OPENINGS = new Set<string>([
  ...DOORWAY.map(([x, y, z]) => openingKey(x, y, z)),
  ...WINDOWS.map(([x, y, z]) => openingKey(x, y, z)),
]);

function buildBlocks(): BlueprintBlock[] {
  const blocks: BlueprintBlock[] = [];
  for (let y = 0; y <= 2; y++) {
    for (let z = 0; z < 5; z++) {
      for (let x = 0; x < 5; x++) {
        const perimeter = x === 0 || x === 4 || z === 0 || z === 4;
        if (!perimeter) continue;
        if (OPENINGS.has(openingKey(x, y, z))) continue;
        blocks.push({ x, y, z, kind: 'wall' });
      }
    }
  }
  for (let z = 0; z < 5; z++) {
    for (let x = 0; x < 5; x++) {
      blocks.push({ x, y: 3, z, kind: 'roof' });
    }
  }
  return blocks;
}

const BLOCKS = buildBlocks();

export const HUT_5X5 = {
  size: [5, 4, 5] as [number, number, number],
  blocks: BLOCKS,
  expected: {
    total: 68,
    roof: 25,
    base: 25,
    interiorAir: 27,
    doorway: 2,
    windows: 3,
  },
} as const;

export interface HutWorldCounts {
  total: number;
  roof: number;
  base: number;
  interiorAir: number;
  doorway: number;
  windows: number;
}

export type BlockReader = (position: Vec3Like) => { name?: unknown } | null | undefined;

function blockNameAt(getBlock: BlockReader, position: Vec3Like): string | null {
  const block = getBlock(position);
  if (!block || typeof block.name !== 'string') return null;
  return stripNamespace(block.name);
}

export function isAirName(name: string | null): boolean {
  return name === 'air' || name === 'cave_air' || name === 'void_air';
}

/** All 68 world positions of the hut, anchored at local (0,0,0). */
export function hutBlocks(origin: Vec3Like): BlueprintBlock[] {
  return BLOCKS.map((block) => ({
    x: origin.x + block.x,
    y: origin.y + block.y,
    z: origin.z + block.z,
    kind: block.kind,
  }));
}

export function hutDoorway(origin: Vec3Like): Vec3Like[] {
  return DOORWAY.map(([x, y, z]) => ({ x: origin.x + x, y: origin.y + y, z: origin.z + z }));
}

export function hutWindows(origin: Vec3Like): Vec3Like[] {
  return WINDOWS.map(([x, y, z]) => ({ x: origin.x + x, y: origin.y + y, z: origin.z + z }));
}

/** The 3x3x3 interior that must stay air. */
export function hutInterior(origin: Vec3Like): Vec3Like[] {
  const out: Vec3Like[] = [];
  for (let y = 0; y <= 2; y++) {
    for (let z = 1; z <= 3; z++) {
      for (let x = 1; x <= 3; x++) {
        out.push({ x: origin.x + x, y: origin.y + y, z: origin.z + z });
      }
    }
  }
  return out;
}

/** The 25 existing-ground cells at y=-1. */
export function hutBase(origin: Vec3Like): Vec3Like[] {
  const out: Vec3Like[] = [];
  for (let z = 0; z < 5; z++) {
    for (let x = 0; x < 5; x++) {
      out.push({ x: origin.x + x, y: origin.y - 1, z: origin.z + z });
    }
  }
  return out;
}

/** 7x7 outer ring around the footprint (world positions at feet level). */
export function hutOutsideRing(origin: Vec3Like): Vec3Like[] {
  const out: Vec3Like[] = [];
  for (let z = -1; z <= 5; z++) {
    for (let x = -1; x <= 5; x++) {
      const onRing = x === -1 || x === 5 || z === -1 || z === 5;
      if (!onRing) continue;
      out.push({ x: origin.x + x, y: origin.y, z: origin.z + z });
    }
  }
  return out;
}

/**
 * Roof placement order: perimeter ring first, then the inner ring, centre last
 * (edges towards the middle).
 */
export function roofPlacementOrder(origin: Vec3Like): BlueprintBlock[] {
  const roof = BLOCKS.filter((block) => block.kind === 'roof');
  const ring = (block: BlueprintBlock): number => Math.max(Math.abs(block.x - 2), Math.abs(block.z - 2));
  return roof
    .slice()
    .sort((a, b) => {
      const ringDelta = ring(b) - ring(a);
      if (ringDelta !== 0) return ringDelta;
      if (a.z !== b.z) return a.z - b.z;
      if (a.x !== b.x) return a.x - b.x;
      return 0;
    })
    .map((block) => ({ x: origin.x + block.x, y: origin.y + block.y, z: origin.z + block.z, kind: block.kind }));
}

/** Wall order: bottom-up, then a stable x/z sweep (never places a floating cell first). */
export function wallPlacementOrder(origin: Vec3Like): BlueprintBlock[] {
  return BLOCKS.filter((block) => block.kind === 'wall')
    .slice()
    .sort((a, b) => {
      if (a.y !== b.y) return a.y - b.y;
      if (a.z !== b.z) return a.z - b.z;
      if (a.x !== b.x) return a.x - b.x;
      return 0;
    })
    .map((block) => ({ x: origin.x + block.x, y: origin.y + block.y, z: origin.z + block.z, kind: block.kind }));
}

/**
 * Minimum horizontal clearance between the reference point and the whole 5x5
 * footprint rectangle. This is the "distance" semantics of build_shelter (a
 * minimum), the opposite of place_block's maximum range.
 */
export function footprintClearance(origin: Vec3Like, reference: Vec3Like): number {
  const minX = origin.x;
  const maxX = origin.x + 5;
  const minZ = origin.z;
  const maxZ = origin.z + 5;
  const dx = Math.max(minX - reference.x, 0, reference.x - maxX);
  const dz = Math.max(minZ - reference.z, 0, reference.z - maxZ);
  return Math.hypot(dx, dz);
}

/** Distance from a standing position's eye to a cell centre, used for reach. */
export function eyeDistanceToCell(standing: Vec3Like, cell: Vec3Like): number {
  const eyeY = standing.y + HUT_EYE_HEIGHT;
  return Math.hypot(cell.x + 0.5 - standing.x, cell.y + 0.5 - eyeY, cell.z + 0.5 - standing.z);
}

export function canReachCell(standing: Vec3Like, cell: Vec3Like): boolean {
  if (eyeDistanceToCell(standing, cell) > HUT_REACH) return false;
  const horizontal = Math.hypot(cell.x + 0.5 - standing.x, cell.z + 0.5 - standing.z);
  return horizontal >= HUT_STANDING_MARGIN;
}

/**
 * Verifies the whole structure by world material. `total` counts confirmed
 * wall+roof material cells; base/interior/doorway/windows are separate
 * observations so a wall-only building can never look complete.
 */
export function verifyHut(getBlock: BlockReader, origin: Vec3Like, material: string): HutWorldCounts {
  const wanted = stripNamespace(material);
  let total = 0;
  let roof = 0;
  for (const block of hutBlocks(origin)) {
    const name = blockNameAt(getBlock, block);
    if (name !== wanted) continue;
    total += 1;
    if (block.kind === 'roof') roof += 1;
  }
  let base = 0;
  for (const position of hutBase(origin)) {
    const name = blockNameAt(getBlock, position);
    if (name != null && !isAirName(name)) base += 1;
  }
  let interiorAir = 0;
  for (const position of hutInterior(origin)) {
    if (isAirName(blockNameAt(getBlock, position))) interiorAir += 1;
  }
  let doorway = 0;
  for (const position of hutDoorway(origin)) {
    if (isAirName(blockNameAt(getBlock, position))) doorway += 1;
  }
  let windows = 0;
  for (const position of hutWindows(origin)) {
    if (isAirName(blockNameAt(getBlock, position))) windows += 1;
  }
  return { total, roof, base, interiorAir, doorway, windows };
}

export function worldCountsComplete(counts: HutWorldCounts): boolean {
  return (
    counts.total === HUT_5X5.expected.total &&
    counts.roof === HUT_5X5.expected.roof &&
    counts.base === HUT_5X5.expected.base &&
    counts.interiorAir === HUT_5X5.expected.interiorAir &&
    counts.doorway === HUT_5X5.expected.doorway &&
    counts.windows === HUT_5X5.expected.windows
  );
}
