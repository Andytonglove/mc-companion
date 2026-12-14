/**
 * Zero-latency human-like companion presence behaviors (Stage 1).
 *
 * Every physical action is submitted as an interruptible `PRIORITY.Proactive`
 * (priority 4, origin `'proactive'`) task through the single-body scheduler:
 *  - strictly idle-only (never interrupts or queues behind active work);
 *  - 0ms preemptable by any Reflex (0), Player (1), Arbiter (2) or Plan (3) task;
 *  - brings immediate "alive teammate" feel:
 *      1. 0ms head-turn toward host when the host chats (eliminates frozen-bot feel);
 *      2. double-crouch reply when the host sneak-waves;
 *      3. step aside when standing inside the host's mining/building gaze line;
 *      4. opportunistic nearby item pickup when safe;
 *      5. auto-torch in dark spots while accompanying the host;
 *      6. assist on the hostile mob the host is actively fighting.
 */
import type { Bot } from 'mineflayer';
import { Vec3 } from 'vec3';
import {
  PRIORITY,
  type CompanionSignal,
  type SchedulerPort,
  type SkillContext,
  type SkillDefinition,
  type SkillRunResult,
} from '../core/types.js';
import type { HostTracker } from '../core/hostTracker.js';
import { sleepAbortable, tracked } from '../skills/abortable.js';
import { clearOwnedCraftingTable, getOwnedCraftingTable } from '../skills/craftingTable.js';
import { pathfinderGoals } from '../skills/miningSupport.js';
import {
  AUTO_TORCH_MIN_SPACING,
  hasNearbyUnoccupiedBed,
  isAreaAlreadyLit,
  isNightOrDusk,
  isOutdoorsOpenSky,
  readEffectiveLight,
} from '../skills/survival.js';
import { applyBodyLook, assessCombatEngagement, hasNearbyHostile, isHostileEntity } from './modes.js';

export const PRESENCE_SKILL_IDS = {
  lookHost: 'presence_look_host',
  sneakWave: 'presence_sneak_wave',
  stepAside: 'presence_step_aside',
  packCraftingTable: 'presence_pack_crafting_table',
} as const;

function hostEntityOf(bot: Bot, hostPlayer: string): any | null {
  return (bot as any).players?.[hostPlayer]?.entity ?? null;
}

function lookAnglesToward(from: { x: number; y: number; z: number }, to: { x: number; y: number; z: number }): {
  yaw: number;
  pitch: number;
} {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dz = to.z - from.z;
  const horiz = Math.hypot(dx, dz);
  const yaw = Math.atan2(-dx, -dz);
  const pitch = horiz > 1e-6 ? Math.atan2(dy, horiz) : 0;
  return { yaw, pitch };
}

function makeLookHostSkill(): SkillDefinition {
  return {
    id: PRESENCE_SKILL_IDS.lookHost,
    title: 'Look at host',
    description: 'Internal proactive skill: smoothly turn head to face the host player.',
    interruptible: true,
    maxRuntimeMs: 1200,
    cleanupMs: 500,
    preconditions(ctx: SkillContext) {
      const host = hostEntityOf(ctx.bot, ctx.hostPlayer);
      if (!host?.position) return { ok: false, reasons: ['host not visible'] };
      return { ok: true, reasons: [] };
    },
    async run(ctx: SkillContext, _params, signal): Promise<SkillRunResult> {
      const self = (ctx.bot as any).entity;
      const host = hostEntityOf(ctx.bot, ctx.hostPlayer);
      if (!self?.position || !host?.position) return { ok: false, reason: 'host unavailable', effectState: 'known' };
      if (signal.aborted) return { ok: false, reason: 'aborted', effectState: 'known' };
      const { yaw, pitch } = lookAnglesToward(
        { x: self.position.x, y: self.position.y + 1.62, z: self.position.z },
        { x: host.position.x, y: host.position.y + 1.55, z: host.position.z },
      );
      await applyBodyLook(ctx.bot, yaw, pitch, true);
      return { ok: true, effectState: 'known' };
    },
    cancel() {
      // Stateless head turn: nothing to release.
    },
  };
}

function makeSneakWaveSkill(): SkillDefinition {
  return {
    id: PRESENCE_SKILL_IDS.sneakWave,
    title: 'Sneak wave reply',
    description: 'Internal proactive skill: turn toward host and perform a friendly double crouch.',
    interruptible: true,
    maxRuntimeMs: 1800,
    cleanupMs: 500,
    preconditions(ctx: SkillContext) {
      const host = hostEntityOf(ctx.bot, ctx.hostPlayer);
      if (!host?.position) return { ok: false, reasons: ['host not visible'] };
      return { ok: true, reasons: [] };
    },
    async run(ctx: SkillContext, _params, signal): Promise<SkillRunResult> {
      const bot: any = ctx.bot;
      const self = bot.entity;
      const host = hostEntityOf(ctx.bot, ctx.hostPlayer);
      if (!self?.position || !host?.position) return { ok: false, reason: 'host unavailable', effectState: 'known' };
      try {
        const { yaw, pitch } = lookAnglesToward(
          { x: self.position.x, y: self.position.y + 1.62, z: self.position.z },
          { x: host.position.x, y: host.position.y + 1.55, z: host.position.z },
        );
        await applyBodyLook(ctx.bot, yaw, pitch, true);
        for (let i = 0; i < 2; i += 1) {
          if (signal.aborted) break;
          bot.setControlState?.('sneak', true);
          await sleepAbortable(160, signal);
          bot.setControlState?.('sneak', false);
          if (i === 0 && !signal.aborted) await sleepAbortable(140, signal);
        }
        return { ok: !signal.aborted, effectState: 'known' };
      } finally {
        try {
          bot.setControlState?.('sneak', false);
        } catch {
          // ignore
        }
      }
    },
    cancel(ctx: SkillContext) {
      try {
        (ctx.bot as any).setControlState?.('sneak', false);
      } catch {
        // ignore
      }
    },
  };
}

function makeStepAsideSkill(): SkillDefinition {
  return {
    id: PRESENCE_SKILL_IDS.stepAside,
    title: 'Step aside from host gaze',
    description: 'Internal proactive skill: sidestep briefly to stay out of the host mining/building line.',
    interruptible: true,
    maxRuntimeMs: 1200,
    cleanupMs: 500,
    preconditions(ctx: SkillContext) {
      const host = hostEntityOf(ctx.bot, ctx.hostPlayer);
      if (!host?.position) return { ok: false, reasons: ['host not visible'] };
      return { ok: true, reasons: [] };
    },
    async run(ctx: SkillContext, _params, signal): Promise<SkillRunResult> {
      const bot: any = ctx.bot;
      const self = bot.entity;
      const host = hostEntityOf(ctx.bot, ctx.hostPlayer);
      if (!self?.position || !host?.position) return { ok: false, reason: 'host unavailable', effectState: 'known' };
      try {
        // Turn toward host then strafe right briefly so we clear their crosshair.
        const { yaw, pitch } = lookAnglesToward(
          { x: self.position.x, y: self.position.y + 1.62, z: self.position.z },
          { x: host.position.x, y: host.position.y + 1.55, z: host.position.z },
        );
        await applyBodyLook(ctx.bot, yaw, pitch, true);
        bot.setControlState?.('right', true);
        bot.setControlState?.('back', true);
        await sleepAbortable(420, signal);
        return { ok: !signal.aborted, effectState: 'known' };
      } finally {
        try {
          bot.setControlState?.('right', false);
          bot.setControlState?.('back', false);
        } catch {
          // ignore
        }
      }
    },
    cancel(ctx: SkillContext) {
      try {
        (ctx.bot as any).setControlState?.('right', false);
        (ctx.bot as any).setControlState?.('back', false);
      } catch {
        // ignore
      }
    },
  };
}

function makePackCraftingTableSkill(): SkillDefinition {
  return {
    id: PRESENCE_SKILL_IDS.packCraftingTable,
    title: 'Pack owned crafting table',
    description: 'Internal proactive skill: dig and pick up a crafting table placed by the bot when finished.',
    interruptible: true,
    maxRuntimeMs: 12_000,
    cleanupMs: 500,
    preconditions(ctx: SkillContext) {
      const owned = getOwnedCraftingTable(ctx.bot);
      if (!owned) return { ok: false, reasons: ['no owned crafting table'] };
      return { ok: true, reasons: [] };
    },
    async run(ctx: SkillContext, _params, signal): Promise<SkillRunResult> {
      const bot: any = ctx.bot;
      const owned = getOwnedCraftingTable(ctx.bot);
      if (!owned) return { ok: true, effectState: 'known', data: { skipped: true } };
      const pos = new Vec3(owned.x, owned.y, owned.z);
      const readBlk = () => {
        try {
          return typeof bot.blockAt === 'function' ? bot.blockAt(pos) : null;
        } catch {
          return null;
        }
      };
      let block = readBlk();
      const nameOf = (b: any) =>
        typeof b?.name === 'string' ? b.name.replace(/^minecraft:/, '') : '';
      if (!block || nameOf(block) !== 'crafting_table') {
        clearOwnedCraftingTable(ctx.bot);
        return { ok: true, effectState: 'known', data: { alreadyGone: true } };
      }

      const selfPos = bot.entity?.position;
      if (selfPos) {
        const dist = Math.hypot(selfPos.x - (owned.x + 0.5), selfPos.y - owned.y, selfPos.z - (owned.z + 0.5));
        if (dist > 4) {
          const goals = pathfinderGoals();
          if (goals && typeof bot.pathfinder?.goto === 'function') {
            try {
              await tracked(
                ctx,
                'pack-table-goto',
                Promise.resolve(bot.pathfinder.goto(new goals.GoalNear(owned.x, owned.y, owned.z, 2))),
              );
            } catch {
              return { ok: false, reason: 'table_unreachable', effectState: 'known' };
            }
          }
        }
      }
      if (signal.aborted) return { ok: false, reason: 'aborted', effectState: 'known' };
      block = readBlk();
      if (!block || nameOf(block) !== 'crafting_table') {
        clearOwnedCraftingTable(ctx.bot);
        return { ok: true, effectState: 'known', data: { alreadyGone: true } };
      }

      // Equip best axe if available for faster digging.
      try {
        const items: any[] = bot.inventory?.items?.() ?? [];
        const axeOrder = ['diamond_axe', 'iron_axe', 'stone_axe', 'wooden_axe'];
        for (const axeName of axeOrder) {
          const axe = items.find((i) => typeof i?.name === 'string' && i.name.replace(/^minecraft:/, '') === axeName);
          if (axe && typeof bot.equip === 'function') {
            await tracked(ctx, 'pack-table-equip', Promise.resolve(bot.equip(axe, 'hand')));
            break;
          }
        }
      } catch {
        // Bare hand works fine on a crafting table too.
      }

      if (signal.aborted) return { ok: false, reason: 'aborted', effectState: 'known' };
      if (typeof bot.dig !== 'function') {
        clearOwnedCraftingTable(ctx.bot);
        return { ok: false, reason: 'dig_unavailable', effectState: 'known' };
      }
      try {
        await tracked(ctx, 'pack-table-dig', Promise.resolve(bot.dig(block)));
      } catch (err) {
        return {
          ok: false,
          reason: err instanceof Error ? err.message : String(err),
          effectState: 'unknown',
        };
      }
      clearOwnedCraftingTable(ctx.bot);

      // Step briefly onto the broken table spot so the dropped item is collected cleanly.
      try {
        const afterPos = bot.entity?.position;
        if (afterPos && !signal.aborted) {
          const yaw = Math.atan2(-(owned.x + 0.5 - afterPos.x), -(owned.z + 0.5 - afterPos.z));
          await applyBodyLook(ctx.bot, yaw, 0, true);
          bot.setControlState?.('forward', true);
          try {
            await sleepAbortable(450, signal);
          } finally {
            bot.setControlState?.('forward', false);
          }
        }
      } catch {
        // ignore pickup nudge errors
      }
      return { ok: true, effectState: 'known', data: { packed: { x: owned.x, y: owned.y, z: owned.z } } };
    },
    cancel(ctx: SkillContext) {
      const bot: any = ctx.bot;
      try {
        bot.stopDigging?.();
      } catch {
        // ignore
      }
      try {
        bot.pathfinder?.setGoal?.(null);
      } catch {
        // ignore
      }
      try {
        bot.setControlState?.('forward', false);
      } catch {
        // ignore
      }
    },
  };
}

export const PRESENCE_SKILLS: readonly SkillDefinition[] = [
  makeLookHostSkill(),
  makeSneakWaveSkill(),
  makeStepAsideSkill(),
  makePackCraftingTableSkill(),
];

export const PRESENCE_SKILLS_BY_ID: ReadonlyMap<string, SkillDefinition> = new Map(
  PRESENCE_SKILLS.map((skill) => [skill.id, skill]),
);

export interface CompanionPresenceOptions {
  bot: Bot;
  scheduler: SchedulerPort;
  hostTracker: HostTracker;
  hostPlayer: string;
  enabled?: boolean;
  autoTorch?: boolean;
  autoPickup?: boolean;
  assistCombat?: boolean;
  intervalMs?: number;
  now?: () => number;
  log?: (message: string, extra?: Record<string, unknown>) => void;
}

export class CompanionPresence {
  private readonly bot: Bot;
  private readonly scheduler: SchedulerPort;
  private readonly hostTracker: HostTracker;
  private readonly hostPlayer: string;
  private enabled: boolean;
  private autoTorch: boolean;
  private autoPickup: boolean;
  private assistCombat: boolean;
  private stayPut = false;
  private readonly intervalMs: number;
  private readonly now: () => number;
  private readonly log?: CompanionPresenceOptions['log'];

  private timer: ReturnType<typeof setInterval> | null = null;
  private started = false;
  private seq = 0;

  private lastLookTs = 0;
  private lastStepAsideTs = 0;
  private lastPickupTs = 0;
  private lastTorchTs = 0;
  private lastTorchPos: { x: number; y: number; z: number } | null = null;
  private lastPackTableTs = 0;
  private lastAssistCombatTs = 0;
  private lastSneakReplyTs = 0;
  private lastReturnHostTs = 0;
  private lastAutoSleepTs = 0;
  private idleSinceTs = 0;

  constructor(opts: CompanionPresenceOptions) {
    this.bot = opts.bot;
    this.scheduler = opts.scheduler;
    this.hostTracker = opts.hostTracker;
    this.hostPlayer = opts.hostPlayer;
    this.enabled = opts.enabled ?? true;
    this.autoTorch = opts.autoTorch ?? true;
    this.autoPickup = opts.autoPickup ?? true;
    this.assistCombat = opts.assistCombat ?? true;
    this.intervalMs = opts.intervalMs ?? 1000;
    this.now = opts.now ?? Date.now;
    this.log = opts.log;
  }

  start(): void {
    if (this.started) return;
    this.started = true;
    this.timer = setInterval(() => this.tick(), this.intervalMs);
    this.timer.unref?.();
  }

  stop(): void {
    if (!this.started) return;
    this.started = false;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  setAutoTorch(enabled: boolean): void {
    this.autoTorch = enabled;
  }

  setStayPut(stayPut: boolean): void {
    this.stayPut = stayPut;
  }

  isStayPut(): boolean {
    return this.stayPut;
  }

  /**
   * 0ms body-first acknowledgment when the host speaks in chat: turns head
   * toward the host while idle so the companion feels attentive during ~1s LLM replies.
   */
  onHostChat(): boolean {
    if (!this.enabled) return false;
    if (!this.isSchedulerIdle()) return false;
    this.lastLookTs = this.now();
    return this.submitProactive(PRESENCE_SKILL_IDS.lookHost, {}, 1000);
  }

  /** Immediate response hook wired from HostTracker signals (e.g. sneak-wave). */
  onSignal(signal: CompanionSignal): boolean {
    if (!this.enabled) return false;
    if (signal.kind === 'social_cue' && signal.code === 'host_sneak_wave') {
      const now = this.now();
      if (now - this.lastSneakReplyTs < 5000) return false;
      if (!this.isSchedulerIdle()) return false;
      this.lastSneakReplyTs = now;
      return this.submitProactive(PRESENCE_SKILL_IDS.sneakWave, {}, 1600);
    }
    return false;
  }

  /** Periodic low-priority micro-behavior evaluator (callable directly in tests). */
  tick(): boolean {
    if (!this.enabled) return false;
    // Never spam background follow/look/pickup tasks while the bot is peacefully sleeping in bed.
    if ((this.bot as any)?.isSleeping === true) return false;
    if (!this.isSchedulerIdle()) {
      this.idleSinceTs = 0;
      return false;
    }

    const now = this.now();
    if (this.idleSinceTs === 0) this.idleSinceTs = now;
    const botPos = (this.bot as any).entity?.position;
    if (!botPos) return false;

    const hostSnap = this.hostTracker.buildHostSnapshot({ x: botPos.x, y: botPos.y, z: botPos.z });
    if (!hostSnap?.present || !hostSnap.position) return false;
    const hostDist = hostSnap.distance ?? Infinity;

    // 1. Focus-fire assist: help finish the hostile mob the host is actively hitting
    //    (only if reachable & unobstructed on the same combat area).
    if (this.assistCombat && now - this.lastAssistCombatTs >= 6000 && ((this.bot as any).health ?? 20) > 8) {
      const targetId = hostSnap.recentCombatTargetId;
      if (typeof targetId === 'number') {
        const target = (this.bot as any).entities?.[targetId];
        if (target && target.isValid !== false && target.position && isHostileEntity(this.bot, target)) {
          const check = assessCombatEngagement(this.bot, target, {
            hostPlayer: this.hostPlayer,
            meleeRadius: 10,
            rangedRadius: 14,
            nowMs: now,
          });
          if (check.engage && typeof target.name === 'string' && target.name.length > 0) {
            this.lastAssistCombatTs = now;
            if (this.submitProactive('attack_mob', { target: target.name, count: 1, radius: 12 }, 10_000)) {
              return true;
            }
          }
        }
      }
    }

    // 1.5. Auto-sleep alongside host when host is sleeping/resting in a bed at dusk/night
    //      and another unoccupied bed is nearby (safe, idle, no nearby hostiles).
    if (
      hostSnap.sleeping === true &&
      !(this.bot as any).isSleeping &&
      isNightOrDusk(this.bot) === true &&
      hostDist <= 16 &&
      now - this.lastAutoSleepTs >= 15_000 &&
      !hasNearbyHostile(this.bot, 8) &&
      hasNearbyUnoccupiedBed(this.bot, 14)
    ) {
      this.lastAutoSleepTs = now;
      if (this.submitProactive('sleep', { maxDistance: 14 }, 15_000)) return true;
    }

    // 2. Step aside if blocking the host's crosshair while they mine or build.
    if (
      hostSnap.lookingAtBot &&
      hostDist <= 2.4 &&
      (hostSnap.activity === 'building' || hostSnap.activity === 'mining') &&
      now - this.lastStepAsideTs >= 4000
    ) {
      this.lastStepAsideTs = now;
      if (this.submitProactive(PRESENCE_SKILL_IDS.stepAside, {}, 1200)) return true;
    }

    // 2.5. Pack up the bot's own recently-placed crafting table once crafting finishes.
    const ownedTable = getOwnedCraftingTable(this.bot);
    if (ownedTable && now - ownedTable.placedAt >= 3000 && now - this.lastPackTableTs >= 6000) {
      const tableDist = Math.hypot(
        botPos.x - (ownedTable.x + 0.5),
        botPos.y - ownedTable.y,
        botPos.z - (ownedTable.z + 0.5),
      );
      if (tableDist > 16) {
        clearOwnedCraftingTable(this.bot);
      } else if (!hasNearbyHostile(this.bot, 8)) {
        this.lastPackTableTs = now;
        if (this.submitProactive(PRESENCE_SKILL_IDS.packCraftingTable, {}, 12_000)) return true;
      }
    }

    // 3. Auto-torch in genuinely dark areas when accompanying the host and no torch is nearby.
    if (
      this.autoTorch &&
      hostDist <= 10 &&
      now - this.lastTorchTs >= 20_000 &&
      !hasNearbyHostile(this.bot, 6) &&
      this.hasTorch()
    ) {
      const farFromLastTorch =
        !this.lastTorchPos ||
        Math.hypot(
          botPos.x - this.lastTorchPos.x,
          botPos.y - this.lastTorchPos.y,
          botPos.z - this.lastTorchPos.z,
        ) >= AUTO_TORCH_MIN_SPACING;
      if (
        farFromLastTorch &&
        !isOutdoorsOpenSky(this.bot, botPos) &&
        !isAreaAlreadyLit(this.bot, botPos, AUTO_TORCH_MIN_SPACING)
      ) {
        const eff = readEffectiveLight(this.bot, botPos);
        const level = eff.blockLight ?? eff.light;
        if (level !== null && level <= 6) {
          this.lastTorchTs = now;
          this.lastTorchPos = { x: botPos.x, y: botPos.y, z: botPos.z };
          if (this.submitProactive('place_torch', { skipIfLit: true }, 5000)) return true;
        }
      }
    }

    // 4. Opportunistic nearby item pickup when safe and close to the host.
    if (
      this.autoPickup &&
      hostDist <= 12 &&
      now - this.lastPickupTs >= 10_000 &&
      !hasNearbyHostile(this.bot, 8) &&
      this.hasNearbyDroppedItem(botPos, 4.5)
    ) {
      this.lastPickupTs = now;
      if (this.submitProactive('pickup_items', { maxDistance: 5 }, 5000)) return true;
    }

    // 5. Default idle accompaniment: stay smoothly near the player when idle
    //    unless the player explicitly asked the bot to stay put / stop following.
    if (
      !this.stayPut &&
      hostDist > 4.5 &&
      hostDist <= 48 &&
      now - this.idleSinceTs >= 1500 &&
      now - this.lastReturnHostTs >= 2500 &&
      !hasNearbyHostile(this.bot, 10)
    ) {
      this.lastReturnHostTs = now;
      if (this.submitProactive('go_to_host', { range: 3 }, 15_000)) return true;
    }

    // 6. Gentle eye-contact when idle near the host.
    if (hostDist <= 8 && (hostSnap.lookingAtBot || now - this.lastLookTs >= 12_000) && now - this.lastLookTs >= 6000) {
      this.lastLookTs = now;
      if (this.submitProactive(PRESENCE_SKILL_IDS.lookHost, {}, 1000)) return true;
    }

    return false;
  }

  private isSchedulerIdle(): boolean {
    try {
      const state = this.scheduler.state();
      return state.state === 'idle' && state.current === null && state.queueDepth === 0;
    } catch {
      return false;
    }
  }

  private hasTorch(): boolean {
    try {
      const items: any[] = (this.bot as any).inventory?.items?.() ?? [];
      return items.some((i) => i?.name === 'torch' && (i.count ?? 0) > 0);
    } catch {
      return false;
    }
  }

  private hasNearbyDroppedItem(botPos: { x: number; y: number; z: number }, radius: number): boolean {
    const entities: Record<string, any> = (this.bot as any).entities ?? {};
    for (const entity of Object.values(entities)) {
      if (!entity || entity.isValid === false || !entity.position) continue;
      if (entity.name !== 'item' && entity.type !== 'object') continue;
      const d = Math.hypot(entity.position.x - botPos.x, entity.position.y - botPos.y, entity.position.z - botPos.z);
      if (Number.isFinite(d) && d <= radius) return true;
    }
    return false;
  }

  private submitProactive(skillId: string, params: Record<string, unknown>, timeoutMs: number): boolean {
    const taskId = `proactive-${skillId}-${++this.seq}-${this.now()}`;
    const outcome = this.scheduler.submit({
      taskId,
      skillId,
      params,
      priority: PRIORITY.Proactive,
      origin: 'proactive',
      timeoutMs,
      sessionId: this.scheduler.sessionId(),
      intentRevision: this.scheduler.intentRevision(),
    });
    if (!outcome.accepted) {
      this.log?.('companion presence skipped', { skillId, reasons: outcome.reasons });
      return false;
    }
    return true;
  }
}
