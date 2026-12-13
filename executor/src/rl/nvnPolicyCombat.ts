/**
 * Production NvN RL combat adapter for the mc-companion executor (Phase 4).
 *
 * Bridges Mineflayer combat skills (`attack_mob`, reflex `guardHost` /
 * `selfDefense`) to the Python `scripts/nvn_live_policy_server.py` inference
 * daemon hosting frozen single-weight policies (`Equip-Kite-v1` 721-d or
 * `Shared-Role-v1` 717-d).
 *
 * Safety & fallback invariants:
 * - Every TCP call is strictly time-bounded (`timeoutMs`); on timeout or
 *   disconnect the client enters a short cooldown and returns `null`, allowing
 *   callers to fall back immediately to `mineflayer-pvp` without stalling.
 * - `clearNvnCombatControls` unconditionally drops all movement keys and
 *   lowers the shield so single-body scheduler handover stays clean.
 */
import net from 'node:net';
import type { Bot } from 'mineflayer';

export interface LiveNvnEntity {
  id: number | null;
  name: string;
  present: boolean;
  isPlayer: boolean;
  isAlly: boolean;
  isTarget: boolean;
  kind: string;
  distance: number;
  dx: number;
  dy: number;
  dz: number;
  vx: number;
  vy: number;
  vz: number;
  height: number;
  health: number;
  bearing: number;
  visible: boolean;
  threat: number;
  weaponTier: number;
  armorTier: number;
  shield: number;
  bow: number;
  potion: number;
  creeperFuse: number;
  bowDrawn: number;
  projectileNearby: number;
  focusGroup: number;
  aggroOnLearner: number;
  attackCooldown: number;
}

export interface LiveNvnBotPayload {
  raw: number[];
  entities: LiveNvnEntity[];
  selfYaw: number;
  /**
   * 12-d self-equipment & local survival state vector:
   * `[hasShield, weaponNorm, armorNorm, attackCd, obsFront, obsLeft, obsRight, obsBack, hasFood, foodNorm, shieldRaised, recentDamageNorm]`.
   * Legacy 4-d checkpoints automatically slice `[:4]` on the inference server.
   */
  selfEquip: number[];
  /**
   * Optional 2.5D ego-centric height-slice terrain grid (`5 * 11 * 11 = 605`):
   * `[floor_solid(y-1), feet_solid(y), head_solid(y+1), ceil_solid(y+2), hazard]`.
   */
  terrainGrid?: number[];
}

export interface NvnPolicyActionResult {
  action: number[];
  roles?: number[];
}

export interface NvnPolicyPort {
  reset(botIds: string[]): Promise<boolean>;
  act(
    botId: string,
    payload: LiveNvnBotPayload,
    opts?: { chaseGuard?: boolean },
  ): Promise<NvnPolicyActionResult | null>;
  close(): void;
}

export interface NvnPolicyClientOptions {
  host: string;
  port: number;
  timeoutMs?: number;
  chaseGuard?: boolean;
  reconnectBackoffMs?: number;
}

export interface NvnCombatBodyState {
  shieldRaised: boolean;
  eatingFood: boolean;
  lastSwingAt: number;
  lastTargetId: number | null;
  lastHealth: number | null;
  recentDamage: number;
}

export function createNvnCombatBodyState(): NvnCombatBodyState {
  return {
    shieldRaised: false,
    eatingFood: false,
    lastSwingAt: 0,
    lastTargetId: null,
    lastHealth: null,
    recentDamage: 0,
  };
}

const EDIBLE_FOOD_SET = new Set([
  'cooked_beef',
  'cooked_porkchop',
  'cooked_mutton',
  'cooked_chicken',
  'cooked_salmon',
  'cooked_cod',
  'cooked_rabbit',
  'bread',
  'baked_potato',
  'golden_apple',
  'enchanted_golden_apple',
  'golden_carrot',
  'apple',
  'carrot',
  'melon_slice',
  'sweet_berries',
  'pumpkin_pie',
  'cookie',
  'mushroom_stew',
  'rabbit_stew',
  'beetroot_soup',
  'beef',
  'porkchop',
  'mutton',
  'chicken',
  'rabbit',
]);

const HAZARD_BLOCK_SET = new Set([
  'lava',
  'flowing_lava',
  'fire',
  'soul_fire',
  'magma_block',
  'cactus',
  'sweet_berry_bush',
  'water',
  'flowing_water',
  'campfire',
  'soul_campfire',
]);

function findEdibleFoodItem(bot: Bot): any | null {
  const anyBot = bot as any;
  const inv = anyBot.inventory;
  if (typeof inv?.items === 'function') {
    for (const item of inv.items() ?? []) {
      if (item && EDIBLE_FOOD_SET.has(stripNamespace(item.name ?? ''))) return item;
    }
  }
  const slots: any[] = inv?.slots ?? [];
  for (const item of slots) {
    if (item && EDIBLE_FOOD_SET.has(stripNamespace(item.name ?? ''))) return item;
  }
  return null;
}

export function botHasEdibleFood(bot: Bot): boolean {
  return findEdibleFoodItem(bot) !== null;
}

function blockNameAt(bot: Bot, x: number, y: number, z: number): string {
  const anyBot = bot as any;
  if (typeof anyBot.blockAt !== 'function') return '';
  try {
    const pos = anyBot.entity?.position;
    if (!pos || typeof pos.offset !== 'function') return '';
    const target = pos.offset(Math.floor(x) - pos.x, Math.floor(y) - pos.y, Math.floor(z) - pos.z);
    const block = anyBot.blockAt(target);
    return stripNamespace(block?.name ?? '');
  } catch {
    return '';
  }
}

/**
 * Builds the 2.5D ego-centric height-slice grid (`5 * G * G`, default `5 * 11 * 11 = 605`)
 * matching `tools/nvn-bridge.mjs` and `rl/src/mc_rl/nvn_target_env.py`:
 *   - ch0: floor_solid (y-1)
 *   - ch1: feet_solid  (y)
 *   - ch2: head_solid  (y+1, LOS cover)
 *   - ch3: ceil_solid  (y+2, cave low ceiling)
 *   - ch4: hazard      (lava/fire/water/magma/cactus/deep drop >= 3)
 */
export function buildTerrainGrid(
  bot: Bot,
  selfPos: { x: number; y: number; z: number },
  yaw: number,
  gridSize = 11,
): number[] {
  const g = gridSize;
  const half = Math.floor(g / 2);
  const plane = g * g;
  const out = new Array<number>(5 * plane).fill(0);
  const anyBot = bot as any;
  if (typeof anyBot.blockAt !== 'function' || typeof anyBot.entity?.position?.offset !== 'function') {
    out.fill(1, 0, plane);
    return out;
  }
  const fwdX = -Math.sin(yaw);
  const fwdZ = -Math.cos(yaw);
  const rightX = -fwdZ;
  const rightZ = fwdX;
  const baseY = Math.floor(selfPos.y + 0.05);

  for (let r = 0; r < g; r += 1) {
    const df = half - r;
    for (let c = 0; c < g; c += 1) {
      const dr = c - half;
      const wx = selfPos.x + df * fwdX + dr * rightX;
      const wz = selfPos.z + df * fwdZ + dr * rightZ;
      const idx = r * g + c;
      const floorSolid = solidAt(bot, Math.floor(wx), baseY - 1, Math.floor(wz)) ? 1 : 0;
      const feetSolid = solidAt(bot, Math.floor(wx), baseY, Math.floor(wz)) ? 1 : 0;
      const headSolid = solidAt(bot, Math.floor(wx), baseY + 1, Math.floor(wz)) ? 1 : 0;
      const ceilSolid = solidAt(bot, Math.floor(wx), baseY + 2, Math.floor(wz)) ? 1 : 0;
      const feetName = blockNameAt(bot, wx, baseY, wz);
      const floorName = blockNameAt(bot, wx, baseY - 1, wz);
      const deepDrop =
        !floorSolid &&
        !solidAt(bot, Math.floor(wx), baseY - 2, Math.floor(wz)) &&
        !solidAt(bot, Math.floor(wx), baseY - 3, Math.floor(wz));
      const hazard = HAZARD_BLOCK_SET.has(feetName) || HAZARD_BLOCK_SET.has(floorName) || deepDrop ? 1 : 0;
      out[idx] = floorSolid;
      out[plane + idx] = feetSolid;
      out[2 * plane + idx] = headSolid;
      out[3 * plane + idx] = ceilSolid;
      out[4 * plane + idx] = hazard;
    }
  }
  return out;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function wrapPi(angle: number): number {
  let a = angle;
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}

function stripNamespace(name: string): string {
  const s = String(name ?? '').trim().toLowerCase();
  return s.startsWith('minecraft:') ? s.slice('minecraft:'.length) : s;
}

export function itemTier(name: string): number {
  const bare = stripNamespace(name);
  if (!bare) return 0;
  if (bare.startsWith('netherite_')) return 5;
  if (bare.startsWith('diamond_')) return 4;
  if (bare.startsWith('iron_')) return 3;
  if (bare.startsWith('stone_') || bare.startsWith('chainmail_') || bare.startsWith('golden_')) return 2;
  if (bare.startsWith('wooden_') || bare.startsWith('leather_')) return 1;
  return 0;
}

export function botHasShield(bot: Bot): boolean {
  const anyBot = bot as any;
  const slots: any[] = anyBot.inventory?.slots ?? [];
  const offhand = stripNamespace(slots[45]?.name ?? '');
  const held = stripNamespace(anyBot.heldItem?.name ?? '');
  return offhand.includes('shield') || held.includes('shield');
}

export function computeSelfEquip(bot: Bot, lastSwingAt: number, now = Date.now()): [number, number, number, number] {
  const anyBot = bot as any;
  const slots: any[] = anyBot.inventory?.slots ?? [];
  const heldName = stripNamespace(anyBot.heldItem?.name ?? '');
  const hasShield = botHasShield(bot) ? 1 : 0;
  const weaponNorm = clamp(itemTier(heldName) / 5, 0, 1);
  const armorTiers = [5, 6, 7, 8].map((idx) => itemTier(slots[idx]?.name ?? ''));
  const armorNorm = clamp(Math.max(0, ...armorTiers) / 5, 0, 1);
  const cooldownMs = heldName.endsWith('_axe') ? 1000 : 625;
  const attackCd = lastSwingAt > 0 ? clamp((now - lastSwingAt) / cooldownMs, 0, 1) : 1;
  return [hasShield, weaponNorm, armorNorm, attackCd];
}

function solidAt(bot: Bot, x: number, y: number, z: number): boolean {
  const anyBot = bot as any;
  if (typeof anyBot.blockAt !== 'function') return false;
  try {
    const pos = anyBot.entity?.position;
    if (!pos || typeof pos.offset !== 'function') return false;
    const target = pos.offset(x - pos.x, y - pos.y, z - pos.z);
    const block = anyBot.blockAt(target);
    return Boolean(block && block.boundingBox === 'block');
  } catch {
    return false;
  }
}

function hasProjectileNearby(bot: Bot, selfPos: { x: number; z: number }): number {
  const entities = Object.values((bot as any).entities ?? {}) as any[];
  for (const e of entities) {
    if (!e?.position) continue;
    const n = stripNamespace(e.name ?? e.type ?? '');
    if (!/arrow|fireball|potion|trident/.test(n)) continue;
    const d = Math.hypot(e.position.x - selfPos.x, e.position.z - selfPos.z);
    if (d <= 6.0) return 1;
  }
  return 0;
}

export interface BuildPayloadOptions {
  hostPlayer: string;
  allowedHostiles: ReadonlySet<string>;
  anchor: { x: number; y: number; z: number };
  radius: number;
  state: NvnCombatBodyState;
  priorityTargetId?: number | null;
  remainingRatio?: number;
  now?: number;
}

export interface BuiltLivePayload {
  payload: LiveNvnBotPayload;
  slotEntities: any[];
}

/**
 * Builds the exact 40-d raw + top-7 entity tokens + 4-d selfEquip payload
 * expected by `scripts/nvn_live_policy_server.py`.
 *
 * Hostile mobs within `radius` are sorted by distance (with an optional
 * `priorityTargetId` boosted first), followed by `hostPlayer` encoded as
 * `isAlly: true` so the policy coordinates around the human owner.
 */
export function buildLiveNvnPayload(bot: Bot, opts: BuildPayloadOptions): BuiltLivePayload {
  const anyBot = bot as any;
  const selfEntity = anyBot.entity;
  const selfPos = selfEntity?.position ?? opts.anchor;
  const selfVel = selfEntity?.velocity ?? { x: 0, y: 0, z: 0 };
  const yaw = Number(selfEntity?.yaw ?? 0);
  const now = opts.now ?? Date.now();
  const fwd = { x: -Math.sin(yaw), z: -Math.cos(yaw) };
  const right = { x: -fwd.z, z: fwd.x };
  const projNear = hasProjectileNearby(bot, selfPos);

  const enemies: Array<{ rec: LiveNvnEntity; entity: any; sortKey: number }> = [];
  const allies: Array<{ rec: LiveNvnEntity; entity: any; sortKey: number }> = [];

  const hostEnt = anyBot.players?.[opts.hostPlayer]?.entity ?? null;

  for (const ent of Object.values(anyBot.entities ?? {}) as any[]) {
    if (!ent || !ent.position) continue;
    if (selfEntity && ent.id === selfEntity.id) continue;

    const isHost = Boolean(
      (hostEnt && ent.id === hostEnt.id) ||
        (ent.type === 'player' && typeof ent.username === 'string' && ent.username === opts.hostPlayer),
    );
    const bareName = stripNamespace(ent.name ?? '');
    const isAllowedHostile =
      !isHost &&
      ent.type !== 'player' &&
      ent.kind !== 'player' &&
      !(typeof ent.username === 'string' && ent.username.length > 0) &&
      opts.allowedHostiles.has(bareName);

    if (!isHost && !isAllowedHostile) continue;

    const dx = ent.position.x - selfPos.x;
    const dy = ent.position.y - selfPos.y;
    const dz = ent.position.z - selfPos.z;
    const horizDist = Math.hypot(dx, dz);
    const dist3 = Math.hypot(dx, dy, dz);
    if (!isHost) {
      const anchorDist = Math.hypot(
        ent.position.x - opts.anchor.x,
        ent.position.y - opts.anchor.y,
        ent.position.z - opts.anchor.z,
      );
      if (anchorDist > opts.radius + 1 || dist3 > opts.radius + 4) continue;
    } else if (dist3 > 32) {
      continue;
    }

    const bearing = wrapPi(Math.atan2(-dx, -dz) - yaw);
    const vel = ent.velocity ?? { x: 0, y: 0, z: 0 };
    const isBowMob = bareName === 'skeleton' || bareName === 'stray' || bareName === 'pillager';
    const isCreeper = bareName === 'creeper';
    const creeperFuse = isCreeper && (ent.metadata?.[16] === 1 || horizDist < 3.0) ? 1 : 0;
    const bowDrawn = isBowMob && Boolean((ent.metadata?.[8] ?? 0) & 0x10) ? 1 : 0;
    const isHeavyBoss = bareName === 'piglin_brute' || bareName === 'ravager';
    const isArmedMob = bareName === 'vindicator' || bareName === 'wither_skeleton' || bareName === 'zombified_piglin';
    const entHeldName = stripNamespace(ent.heldItem?.name ?? ent.equipment?.[0]?.name ?? '');
    const entHeldTier = itemTier(entHeldName);
    const mobWeaponTier = Math.max(isHeavyBoss ? 4 : isArmedMob ? 3 : 0, entHeldTier);
    const entEquipment: any[] = Array.isArray(ent.equipment) ? ent.equipment : [];
    const entArmorTier = Math.max(0, ...entEquipment.slice(2, 6).map((item) => itemTier(item?.name ?? '')));
    const entOffhand = stripNamespace(entEquipment[1]?.name ?? '');
    const entHasShield = entOffhand.includes('shield') || entHeldName.includes('shield') ? 1 : 0;
    const rec: LiveNvnEntity = {
      id: typeof ent.id === 'number' ? ent.id : null,
      name: isHost ? opts.hostPlayer : `${bareName}_${ent.id}`,
      present: true,
      isPlayer: isHost,
      isAlly: isHost,
      isTarget: !isHost,
      kind: isHost ? 'player' : bareName,
      distance: horizDist,
      dx,
      dy,
      dz,
      vx: Number(vel.x ?? 0),
      vy: Number(vel.y ?? 0),
      vz: Number(vel.z ?? 0),
      height: Number(ent.height ?? 1.8),
      health: Number(ent.health ?? 20),
      bearing,
      visible: true,
      threat: isHost ? 0 : clamp(1 - horizDist / 16, 0, 1) + (creeperFuse ? 0.5 : 0),
      weaponTier: isHost ? (entHeldTier || 3) : mobWeaponTier,
      armorTier: entArmorTier,
      shield: entHasShield,
      bow: isBowMob || /bow|crossbow/.test(entHeldName) ? 1 : 0,
      potion: bareName === 'witch' ? 1 : 0,
      creeperFuse,
      bowDrawn,
      projectileNearby: isHost ? 0 : projNear,
      focusGroup: 0,
      aggroOnLearner: isHost ? 0 : 1,
      attackCooldown: 1,
    };
    const priorityBoost = opts.priorityTargetId != null && ent.id === opts.priorityTargetId ? -100 : 0;
    if (isHost) allies.push({ rec, entity: ent, sortKey: horizDist });
    else enemies.push({ rec, entity: ent, sortKey: horizDist + priorityBoost });
  }

  enemies.sort((a, b) => a.sortKey - b.sortKey);
  allies.sort((a, b) => a.sortKey - b.sortKey);
  const chosen = [...enemies, ...allies].slice(0, 7);
  const entities = chosen.map((c) => c.rec);
  const slotEntities = chosen.map((c) => c.entity);

  const selfEquipBase = computeSelfEquip(bot, opts.state.lastSwingAt, now);
  const raw = new Array<number>(40).fill(0);
  const curHealth = typeof anyBot.health === 'number' && Number.isFinite(anyBot.health) ? anyBot.health : 20;
  const stepDmg = opts.state.lastHealth != null ? Math.max(0, opts.state.lastHealth - curHealth) : 0;
  opts.state.lastHealth = curHealth;
  opts.state.recentDamage = stepDmg;

  raw[0] = clamp(curHealth / 20, 0, 1);
  const relX = (selfPos.x - opts.anchor.x) / Math.max(opts.radius, 1);
  const relZ = (selfPos.z - opts.anchor.z) / Math.max(opts.radius, 1);
  raw[5] = clamp(relX, -1, 1);
  raw[6] = clamp(relZ, -1, 1);
  const radial = Math.hypot(selfPos.x - opts.anchor.x, selfPos.z - opts.anchor.z);
  raw[7] = clamp((opts.radius - radial) / Math.max(opts.radius, 1), 0, 1);
  raw[8] = selfEntity?.onGround ? 1 : 0;
  raw[9] = clamp((Number(selfVel.x ?? 0) * fwd.x + Number(selfVel.z ?? 0) * fwd.z) / 0.6, -1, 1);
  raw[10] = clamp((Number(selfVel.x ?? 0) * right.x + Number(selfVel.z ?? 0) * right.z) / 0.6, -1, 1);
  raw[11] = clamp(Number(selfVel.y ?? 0) / 0.6, -1, 1);
  raw[12] = selfEquipBase[3]; // attack cooldown
  raw[18] = Number(selfPos.y ?? 64) / 100;
  raw[21] = 1;
  raw[23] = clamp(opts.remainingRatio ?? 0.9, 0, 1);
  raw[24] = clamp(stepDmg / 20, 0, 1);
  raw[33] = selfEntity?.onGround ? 1 : 0;
  raw[34] = anyBot.controlState?.sprint ? 1 : 0;
  const heldBare = stripNamespace(anyBot.heldItem?.name ?? '');
  raw[35] = heldBare.includes('sword') || heldBare.endsWith('_axe') ? 1 : 0;
  const shieldUp = opts.state.shieldRaised && selfEquipBase[0] > 0.5 ? 1 : 0;
  raw[36] = shieldUp;
  raw[37] = selfEquipBase[2];

  const primary = enemies[0];
  if (primary) {
    const t = primary.rec;
    raw[1] = clamp(t.health / 20, 0, 1);
    raw[2] = Math.min(1, t.distance / 12);
    raw[3] = t.bearing / Math.PI;
    raw[4] = Math.atan2(t.dy, Math.max(0.01, t.distance)) / (Math.PI / 2);
    raw[13] = Math.hypot(t.dx, t.dy, t.dz) <= 3.2 ? 1 : 0;
    raw[14] = 1;
    raw[15] = clamp((t.vx * fwd.x + t.vz * fwd.z) / 0.6, -1, 1);
    raw[16] = clamp((t.vx * right.x + t.vz * right.z) / 0.6, -1, 1);
    raw[17] = clamp(t.vy / 0.6, -1, 1);
    raw[19] = Number(primary.entity.position?.y ?? 64) / 100;
    raw[20] = Math.abs(t.bearing) < 0.22 ? 1 : 0;
    raw[22] = 1;
    raw[38] = t.height / 2;
    raw[39] = Math.abs(t.bearing) < 0.35 ? 1 : 0;
  }

  raw[29] = solidAt(bot, selfPos.x + fwd.x * 0.8, selfPos.y, selfPos.z + fwd.z * 0.8) ? 1 : 0;
  raw[30] = solidAt(bot, selfPos.x - right.x * 0.8, selfPos.y, selfPos.z - right.z * 0.8) ? 1 : 0;
  raw[31] = solidAt(bot, selfPos.x + right.x * 0.8, selfPos.y, selfPos.z + right.z * 0.8) ? 1 : 0;
  raw[32] = solidAt(bot, selfPos.x - fwd.x * 0.8, selfPos.y, selfPos.z - fwd.z * 0.8) ? 1 : 0;

  const selfEquip: number[] = [
    ...selfEquipBase,
    raw[29],
    raw[30],
    raw[31],
    raw[32],
    botHasEdibleFood(bot) ? 1 : 0,
    clamp(Number(anyBot.food ?? 20) / 20, 0, 1),
    shieldUp,
    raw[24],
  ];

  const terrainGrid = buildTerrainGrid(bot, selfPos, yaw, 11);

  return {
    payload: { raw, entities, selfYaw: yaw, selfEquip, terrainGrid },
    slotEntities,
  };
}

const WATER_BLOCK_SET = new Set(['water', 'flowing_water']);
const LETHAL_LIQUID_SET = new Set(['lava', 'flowing_lava', 'fire', 'soul_fire', 'magma_block']);

type CombatHazardKind = 'safe' | 'cliff' | 'liquid';

/**
 * Deterministic 10Hz Safe Action Shield for combat movement.
 * Probes 0.85..1.55 blocks along the requested horizontal displacement vector
 * and rejects steps into lava/fire, stepping from dry land into water, or
 * walking off a >= 3-block cliff drop.
 */
export function probeCombatDirectionHazard(
  bot: Bot,
  selfPos: { x: number; y: number; z: number },
  dirX: number,
  dirZ: number,
  opts: { inWaterSelf: boolean; hasFloorUnderSelf: boolean },
): CombatHazardKind {
  const len = Math.hypot(dirX, dirZ);
  if (len < 1e-4) return 'safe';
  const ux = dirX / len;
  const uz = dirZ / len;
  const baseY = Math.floor(selfPos.y + 0.05);
  for (const dist of [0.85, 1.55]) {
    const tx = Math.floor(selfPos.x + ux * dist);
    const tz = Math.floor(selfPos.z + uz * dist);
    const feet = blockNameAt(bot, tx, baseY, tz);
    const head = blockNameAt(bot, tx, baseY + 1, tz);
    const below1 = blockNameAt(bot, tx, baseY - 1, tz);
    const below2 = blockNameAt(bot, tx, baseY - 2, tz);
    if (LETHAL_LIQUID_SET.has(feet) || LETHAL_LIQUID_SET.has(head) || LETHAL_LIQUID_SET.has(below1)) {
      return 'liquid';
    }
    if (!opts.inWaterSelf) {
      if (
        WATER_BLOCK_SET.has(feet) ||
        WATER_BLOCK_SET.has(head) ||
        WATER_BLOCK_SET.has(below1) ||
        (!solidAt(bot, tx, baseY - 1, tz) && WATER_BLOCK_SET.has(below2))
      ) {
        return 'liquid';
      }
      if (
        opts.hasFloorUnderSelf &&
        !solidAt(bot, tx, baseY - 1, tz) &&
        !solidAt(bot, tx, baseY - 2, tz) &&
        !solidAt(bot, tx, baseY - 3, tz)
      ) {
        return 'cliff';
      }
    }
  }
  return 'safe';
}

/** Releases all movement keys and lowers the shield / stops eating; safe to call multiple times. */
export function clearNvnCombatControls(bot: Bot, state?: NvnCombatBodyState): void {
  const anyBot = bot as any;
  for (const ctrl of ['forward', 'back', 'left', 'right', 'jump', 'sprint', 'sneak']) {
    try {
      anyBot.setControlState?.(ctrl, false);
    } catch {
      // ignore
    }
  }
  if (!state || state.shieldRaised || state.eatingFood) {
    try {
      anyBot.deactivateItem?.();
    } catch {
      // ignore
    }
    if (state) {
      state.shieldRaised = false;
      state.eatingFood = false;
    }
  }
}

export interface AppliedActionOutcome {
  targetEntity: any | null;
  attackedEntityId: number | null;
}

/**
 * Applies one 8-head NvN action `[target, fwd, strafe, atk, shld, jmp, spr, use]`
 * to a live Mineflayer bot, including stateful shield handling and 1-block
 * wilderness step-up jump assistance.
 */
export async function applyNvnCombatAction(
  bot: Bot,
  action: readonly number[],
  built: BuiltLivePayload,
  state: NvnCombatBodyState,
  opts: { now?: number; onBeforeAttack?: (entityId: number) => void } = {},
): Promise<AppliedActionOutcome> {
  const anyBot = bot as any;
  const now = opts.now ?? Date.now();
  const [targetIdx = 0, fwd = 0, strafe = 0, atk = 0, shld = 0, jmp = 0, spr = 0, use = 0] = action;

  let targetIdx0 = -1;
  if (targetIdx >= 1 && targetIdx <= built.payload.entities.length) {
    const rec = built.payload.entities[targetIdx - 1];
    if (rec && !rec.isAlly) targetIdx0 = targetIdx - 1;
  }
  if (targetIdx0 < 0) {
    targetIdx0 = built.payload.entities.findIndex((e) => !e.isAlly);
  }
  const targetRec = targetIdx0 >= 0 ? built.payload.entities[targetIdx0] : null;
  const targetEntity = targetIdx0 >= 0 ? built.slotEntities[targetIdx0] : null;

  if (targetEntity?.position && typeof anyBot.lookAt === 'function') {
    const aimY = targetEntity.position.y + (Number(targetEntity.height ?? 1.8) * 0.72);
    const aimPoint =
      typeof targetEntity.position.offset === 'function'
        ? targetEntity.position.offset(0, Number(targetEntity.height ?? 1.8) * 0.72, 0)
        : { x: targetEntity.position.x, y: aimY, z: targetEntity.position.z };
    try {
      await Promise.resolve(anyBot.lookAt(aimPoint, true));
    } catch {
      // ignore transient look failure
    }
    state.lastTargetId = typeof targetEntity.id === 'number' ? targetEntity.id : null;
  }

  const hasShield = botHasShield(bot);
  const wantShield = shld === 1 && hasShield;
  if (wantShield && !state.shieldRaised) {
    if (state.eatingFood) {
      try {
        anyBot.deactivateItem?.();
      } catch {
        // ignore
      }
      state.eatingFood = false;
    }
    try {
      anyBot.activateItem?.(true);
      state.shieldRaised = true;
    } catch {
      // ignore
    }
  } else if (!wantShield && state.shieldRaised) {
    try {
      anyBot.deactivateItem?.();
    } catch {
      // ignore
    }
    state.shieldRaised = false;
  }

  // Stage 2: 8th action head `use` — toggle semantics (`0=keep, 1=start_eat, 2=cancel_eat`)
  // matching vanilla MC's 1.6s eating duration and `tools/nvn-bridge.mjs`.
  const foodLevel = Number(anyBot.food ?? 20);
  const offhandName = stripNamespace(anyBot.inventory?.slots?.[45]?.name ?? '');
  const offhandFood = EDIBLE_FOOD_SET.has(offhandName);
  const enemyTooClose = Boolean(targetRec && targetRec.distance <= 2.4);
  const meleeInterrupt = atk === 1 && Boolean(targetRec && targetRec.distance <= 3.4);
  const canEatNow = !wantShield && foodLevel < 20 && !enemyTooClose && !meleeInterrupt && botHasEdibleFood(bot);

  if (state.eatingFood) {
    if (use === 2 || !canEatNow) {
      try {
        anyBot.deactivateItem?.();
      } catch {
        // ignore
      }
      state.eatingFood = false;
      if (!offhandFood) {
        await equipBestMeleeWeaponIfAvailable(bot);
      }
    }
  } else if (use === 1 && canEatNow) {
    try {
      if (offhandFood) {
        anyBot.activateItem?.(true);
        state.eatingFood = true;
      } else {
        const foodItem = findEdibleFoodItem(bot);
        if (foodItem && typeof anyBot.equip === 'function') {
          await Promise.resolve(anyBot.equip(foodItem, 'hand'));
          anyBot.activateItem?.(false);
          state.eatingFood = true;
        }
      }
    } catch {
      // ignore transient eat failure
    }
  }

  // Safe Action Shield: inspect horizontal movement axes against cliffs (>=3 drop),
  // lava/fire, and stepping from dry land into water before applying controls.
  let safeFwd = fwd;
  let safeStrafe = strafe;
  let blockedByCliff = false;
  let inWaterSelf = Boolean(anyBot.entity?.isInWater);
  const selfPos = anyBot.entity?.position;
  if (selfPos && typeof anyBot.blockAt === 'function') {
    const baseY = Math.floor(selfPos.y + 0.05);
    const sx = Math.floor(selfPos.x);
    const sz = Math.floor(selfPos.z);
    if (!inWaterSelf) {
      inWaterSelf =
        WATER_BLOCK_SET.has(blockNameAt(bot, sx, baseY, sz)) ||
        WATER_BLOCK_SET.has(blockNameAt(bot, sx, baseY + 1, sz));
    }
    const hasFloorUnderSelf =
      solidAt(bot, sx, baseY - 1, sz) || solidAt(bot, sx, baseY - 2, sz);
    const yaw = Number(anyBot.entity?.yaw ?? built.payload.selfYaw ?? 0);
    const fwdX = -Math.sin(yaw);
    const fwdZ = -Math.cos(yaw);
    const rightX = -fwdZ;
    const rightZ = fwdX;
    const probeOpts = { inWaterSelf, hasFloorUnderSelf };

    if (safeFwd !== 0) {
      const fSign = safeFwd === 1 ? 1 : -1;
      const hazard = probeCombatDirectionHazard(bot, selfPos, fwdX * fSign, fwdZ * fSign, probeOpts);
      if (hazard !== 'safe') {
        safeFwd = 0;
        if (hazard === 'cliff') blockedByCliff = true;
      }
    }
    if (safeStrafe !== 0) {
      const sSign = safeStrafe === 2 ? 1 : -1;
      const hazard = probeCombatDirectionHazard(bot, selfPos, rightX * sSign, rightZ * sSign, probeOpts);
      if (hazard !== 'safe') {
        safeStrafe = 0;
        if (hazard === 'cliff') blockedByCliff = true;
      }
    }
    if (safeFwd !== 0 && safeStrafe !== 0) {
      const fSign = safeFwd === 1 ? 1 : -1;
      const sSign = safeStrafe === 2 ? 1 : -1;
      const hazard = probeCombatDirectionHazard(
        bot,
        selfPos,
        fwdX * fSign + rightX * sSign,
        fwdZ * fSign + rightZ * sSign,
        probeOpts,
      );
      if (hazard !== 'safe') {
        safeFwd = 0;
        if (hazard === 'cliff') blockedByCliff = true;
      }
    }
  }
  if (inWaterSelf && safeFwd === 2) {
    // Never backpedal blindly deeper into water during combat.
    safeFwd = 0;
  }

  // Wilderness terrain assist: jump over 1-block obstacles in any active movement
  // direction (forward/back/left/right) or when climbing toward an elevated target.
  const obstacleAhead = safeFwd === 1 && (built.payload.raw[29] ?? 0) > 0.5;
  const obstacleLeft = safeStrafe === 1 && (built.payload.raw[30] ?? 0) > 0.5;
  const obstacleRight = safeStrafe === 2 && (built.payload.raw[31] ?? 0) > 0.5;
  const obstacleBack = safeFwd === 2 && (built.payload.raw[32] ?? 0) > 0.5;
  const obstacleBlocked = obstacleAhead || obstacleLeft || obstacleRight || obstacleBack;
  const stepUpNeeded = Boolean(targetRec && targetRec.dy > 0.6 && targetRec.distance < 4.5 && safeFwd === 1);
  // Jumping near a cliff edge overrides Minecraft's sneak edge-lock, so disable jump when cliff-blocked.
  const wantJump = inWaterSelf || (!blockedByCliff && (jmp === 1 || obstacleBlocked || stepUpNeeded));

  anyBot.setControlState?.('forward', safeFwd === 1);
  anyBot.setControlState?.('back', safeFwd === 2);
  anyBot.setControlState?.('left', safeStrafe === 1);
  anyBot.setControlState?.('right', safeStrafe === 2);
  anyBot.setControlState?.('jump', wantJump);
  anyBot.setControlState?.('sneak', blockedByCliff);
  anyBot.setControlState?.('sprint', spr === 1 && safeFwd === 1 && !wantShield && !state.eatingFood && !blockedByCliff && !inWaterSelf);

  let attackedEntityId: number | null = null;
  const eyeToCenterDist = targetRec
    ? Math.hypot(targetRec.dx, targetRec.dy + targetRec.height * 0.5 - 1.62, targetRec.dz)
    : Infinity;
  const inMeleeReach = Boolean(
    targetRec &&
      ((targetRec.distance <= 3.6 && Math.abs(targetRec.dy) <= 1.8) || eyeToCenterDist <= 3.6),
  );
  const isFlyingMob = Boolean(
    targetRec &&
      (targetRec.kind === 'phantom' ||
        targetRec.kind === 'blaze' ||
        targetRec.kind === 'ghast' ||
        targetRec.kind === 'vex' ||
        targetRec.kind === 'breeze' ||
        targetRec.kind === 'ender_dragon'),
  );
  const wantAttack = atk === 1 || (isFlyingMob && eyeToCenterDist <= 3.6);
  if (wantAttack && targetEntity && targetRec && inMeleeReach) {
    const heldName = stripNamespace(anyBot.heldItem?.name ?? '');
    const cooldownMs = heldName.endsWith('_axe') ? 900 : 550;
    if (now - state.lastSwingAt >= cooldownMs) {
      if (state.shieldRaised) {
        try {
          anyBot.deactivateItem?.();
        } catch {
          // ignore
        }
        state.shieldRaised = false;
      }
      if (typeof anyBot.attack === 'function') {
        try {
          // Always verify we swing the best melee weapon (or bare hand if none),
          // guarding against torches or mid-combat item pickups into the active hotbar slot.
          if (!state.eatingFood) {
            await equipBestMeleeWeaponIfAvailable(bot);
          }
          if (typeof targetEntity.id === 'number') {
            opts.onBeforeAttack?.(targetEntity.id);
          }
          await Promise.resolve(anyBot.attack(targetEntity));
          state.lastSwingAt = now;
          attackedEntityId = typeof targetEntity.id === 'number' ? targetEntity.id : null;
        } catch {
          // ignore transient attack failure
        }
      }
    }
  }

  return { targetEntity, attackedEntityId };
}

function meleeWeaponScore(name: string): number {
  const bare = stripNamespace(name);
  if (!bare.endsWith('_sword') && !bare.endsWith('_axe')) return -1;
  const tier = itemTier(bare);
  const kindBonus = bare.endsWith('_sword') ? 2 : 1;
  return tier * 10 + kindBonus;
}

/** Equips the strongest sword/axe from inventory if it outranks the currently held item, or bare hand if none. */
export async function equipBestMeleeWeaponIfAvailable(bot: Bot): Promise<boolean> {
  const anyBot = bot as any;
  const inv = anyBot.inventory;
  if (!inv || typeof inv.items !== 'function' || typeof anyBot.equip !== 'function') return false;
  const heldName = stripNamespace(anyBot.heldItem?.name ?? '');
  const heldScore = meleeWeaponScore(heldName);
  let best: { item: any; name: string; score: number } | null = null;
  for (const item of inv.items() ?? []) {
    if (!item || typeof item.name !== 'string') continue;
    const score = meleeWeaponScore(item.name);
    if (score < 0) continue;
    if (!best || score > best.score) {
      best = { item, name: stripNamespace(item.name), score };
    }
  }
  if (!best) {
    if (heldScore >= 0) return true;
    // No sword/axe owned: switch to bare hand rather than swinging torches/blocks/pickaxes.
    if (anyBot.heldItem) {
      try {
        const slots = inv.slots;
        if (Array.isArray(slots) && slots.length >= 45 && typeof anyBot.setQuickBarSlot === 'function') {
          for (let i = 0; i < 9; i++) {
            if (slots[36 + i] == null) {
              anyBot.setQuickBarSlot(i);
              if (!anyBot.heldItem) return false;
              break;
            }
          }
        }
        if (anyBot.heldItem && typeof anyBot.unequip === 'function') {
          await Promise.resolve(anyBot.unequip('hand'));
        }
      } catch {
        // Best-effort bare-hand fallback.
      }
    }
    return false;
  }
  if (best.name === heldName || best.score <= heldScore) return true;
  try {
    await Promise.resolve(anyBot.equip(best.item, 'hand'));
    return stripNamespace(anyBot.heldItem?.name ?? '') === best.name;
  } catch {
    return false;
  }
}

/** Equips a shield to off-hand if the bot owns one and off-hand is empty. */
export async function equipOffhandShieldIfAvailable(bot: Bot): Promise<boolean> {
  const anyBot = bot as any;
  if (botHasShield(bot)) return true;
  const inv = anyBot.inventory;
  if (!inv || typeof inv.items !== 'function' || typeof anyBot.equip !== 'function') return false;
  const offhand = inv.slots?.[45];
  if (offhand) return false;
  const shield = (inv.items() ?? []).find((it: any) => it && stripNamespace(it.name ?? '') === 'shield');
  if (!shield) return false;
  try {
    await Promise.resolve(anyBot.equip(shield, 'off-hand'));
    return botHasShield(bot);
  } catch {
    return false;
  }
}

/**
 * Persistent auto-reconnecting TCP JSON-lines client for `nvn_live_policy_server.py`.
 */
export class NvnPolicyClient implements NvnPolicyPort {
  private readonly host: string;
  private readonly port: number;
  private readonly timeoutMs: number;
  private readonly defaultChaseGuard: boolean;
  private readonly reconnectBackoffMs: number;
  private socket: net.Socket | null = null;
  private buffer = '';
  private unavailableUntil = 0;
  private closed = false;
  private inflight: {
    resolve: (val: any) => void;
    reject: (err: Error) => void;
    timer: NodeJS.Timeout;
  } | null = null;

  constructor(opts: NvnPolicyClientOptions) {
    this.host = opts.host;
    this.port = opts.port;
    this.timeoutMs = opts.timeoutMs ?? 150;
    this.defaultChaseGuard = opts.chaseGuard ?? true;
    this.reconnectBackoffMs = opts.reconnectBackoffMs ?? 2000;
  }

  private destroySocket(markBackoff: boolean): void {
    if (this.inflight) {
      clearTimeout(this.inflight.timer);
      const pending = this.inflight;
      this.inflight = null;
      pending.reject(new Error('nvn policy socket reset'));
    }
    if (this.socket) {
      try {
        this.socket.destroy();
      } catch {
        // ignore
      }
      this.socket = null;
    }
    this.buffer = '';
    if (markBackoff) {
      this.unavailableUntil = Date.now() + this.reconnectBackoffMs;
    }
  }

  private async ensureConnected(): Promise<net.Socket> {
    if (this.closed) throw new Error('nvn policy client closed');
    if (this.socket && !this.socket.destroyed) return this.socket;
    if (Date.now() < this.unavailableUntil) {
      throw new Error('nvn policy client in reconnect backoff');
    }
    return new Promise<net.Socket>((resolve, reject) => {
      const sock = net.createConnection({ host: this.host, port: this.port });
      sock.setEncoding('utf8');
      const timer = setTimeout(() => {
        sock.destroy();
        this.unavailableUntil = Date.now() + this.reconnectBackoffMs;
        reject(new Error(`nvn policy connect timeout (${this.timeoutMs}ms)`));
      }, this.timeoutMs);
      timer.unref?.();

      sock.once('connect', () => {
        clearTimeout(timer);
        this.socket = sock;
        sock.on('data', (chunk: string) => {
          this.buffer += chunk;
          let idx: number;
          while ((idx = this.buffer.indexOf('\n')) >= 0) {
            const line = this.buffer.slice(0, idx).trim();
            this.buffer = this.buffer.slice(idx + 1);
            if (!line || !this.inflight) continue;
            const pending = this.inflight;
            this.inflight = null;
            clearTimeout(pending.timer);
            try {
              pending.resolve(JSON.parse(line));
            } catch (err) {
              pending.reject(err instanceof Error ? err : new Error(String(err)));
            }
          }
        });
        sock.on('error', () => this.destroySocket(true));
        sock.on('close', () => {
          if (this.socket === sock) this.destroySocket(true);
        });
        resolve(sock);
      });

      sock.once('error', (err) => {
        clearTimeout(timer);
        this.unavailableUntil = Date.now() + this.reconnectBackoffMs;
        reject(err);
      });
    });
  }

  private async request(payload: Record<string, unknown>): Promise<any> {
    if (this.inflight) {
      throw new Error('concurrent nvn policy request not supported');
    }
    const sock = await this.ensureConnected();
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.destroySocket(true);
        reject(new Error(`nvn policy request timeout (${this.timeoutMs}ms)`));
      }, this.timeoutMs);
      timer.unref?.();
      this.inflight = { resolve, reject, timer };
      try {
        sock.write(JSON.stringify(payload) + '\n');
      } catch (err) {
        this.destroySocket(true);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  async reset(botIds: string[]): Promise<boolean> {
    try {
      const resp = await this.request({ cmd: 'reset', bots: botIds });
      return Boolean(resp?.ok);
    } catch {
      return false;
    }
  }

  async act(
    botId: string,
    payload: LiveNvnBotPayload,
    opts?: { chaseGuard?: boolean },
  ): Promise<NvnPolicyActionResult | null> {
    try {
      const resp = await this.request({
        cmd: 'act',
        bots: { [botId]: payload },
        chaseGuard: opts?.chaseGuard ?? this.defaultChaseGuard,
      });
      if (!resp?.ok || !Array.isArray(resp.actions?.[botId])) return null;
      return {
        action: resp.actions[botId],
        roles: Array.isArray(resp.roles?.[botId]) ? resp.roles[botId] : undefined,
      };
    } catch {
      return null;
    }
  }

  close(): void {
    this.closed = true;
    this.destroySocket(false);
  }
}
