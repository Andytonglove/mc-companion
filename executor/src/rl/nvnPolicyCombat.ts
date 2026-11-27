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
  selfEquip: [number, number, number, number];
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
  lastSwingAt: number;
  lastTargetId: number | null;
}

export function createNvnCombatBodyState(): NvnCombatBodyState {
  return { shieldRaised: false, lastSwingAt: 0, lastTargetId: null };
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
      weaponTier: isHost ? 3 : (bareName === 'vindicator' || bareName === 'piglin_brute' ? 3 : 0),
      armorTier: 0,
      shield: 0,
      bow: isBowMob ? 1 : 0,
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

  const selfEquip = computeSelfEquip(bot, opts.state.lastSwingAt, now);
  const raw = new Array<number>(40).fill(0);
  raw[0] = clamp(Number(anyBot.health ?? 20) / 20, 0, 1);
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
  raw[12] = selfEquip[3]; // attack cooldown
  raw[18] = Number(selfPos.y ?? 64) / 100;
  raw[21] = 1;
  raw[23] = clamp(opts.remainingRatio ?? 0.9, 0, 1);
  raw[33] = selfEntity?.onGround ? 1 : 0;
  raw[34] = anyBot.controlState?.sprint ? 1 : 0;
  raw[35] = stripNamespace(anyBot.heldItem?.name ?? '').includes('sword') ? 1 : 0;
  raw[36] = opts.state.shieldRaised && selfEquip[0] > 0.5 ? 1 : 0;
  raw[37] = selfEquip[2];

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

  return {
    payload: { raw, entities, selfYaw: yaw, selfEquip },
    slotEntities,
  };
}

/** Releases all movement keys and lowers the shield; safe to call multiple times. */
export function clearNvnCombatControls(bot: Bot, state?: NvnCombatBodyState): void {
  const anyBot = bot as any;
  for (const ctrl of ['forward', 'back', 'left', 'right', 'jump', 'sprint']) {
    try {
      anyBot.setControlState?.(ctrl, false);
    } catch {
      // ignore
    }
  }
  if (!state || state.shieldRaised) {
    try {
      anyBot.deactivateItem?.();
    } catch {
      // ignore
    }
    if (state) state.shieldRaised = false;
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
  const [targetIdx = 0, fwd = 0, strafe = 0, atk = 0, shld = 0, jmp = 0, spr = 0] = action;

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

  // Wilderness terrain assist: jump over 1-block obstacles when advancing or climbing toward target.
  const obstacleAhead = fwd === 1 && (built.payload.raw[29] ?? 0) > 0.5;
  const stepUpNeeded = Boolean(targetRec && targetRec.dy > 0.6 && targetRec.distance < 4.5 && fwd === 1);
  const wantJump = jmp === 1 || obstacleAhead || stepUpNeeded;

  anyBot.setControlState?.('forward', fwd === 1);
  anyBot.setControlState?.('back', fwd === 2);
  anyBot.setControlState?.('left', strafe === 1);
  anyBot.setControlState?.('right', strafe === 2);
  anyBot.setControlState?.('jump', wantJump);
  anyBot.setControlState?.('sprint', spr === 1 && fwd === 1 && !wantShield);

  let attackedEntityId: number | null = null;
  if (atk === 1 && targetEntity && targetRec && targetRec.distance <= 3.6) {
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
