/**
 * Internal RL episode skill (`rl_combat_episode`, not one of the public 13).
 *
 * The RL controller drives the body through a private request/response channel.
 * The skill is the scheduler task that owns the body: it applies look/controls/
 * shield/attack primitives, waits real physics ticks and releases the body on
 * finish, cancel or abort. The controller never acts on the body while another
 * task owns it.
 *
 * Channel handshake (documented because it is intentionally private):
 *  1. before submitting the task, the controller builds an `EpisodeChannel`
 *     and registers it by episodeId (`registerPendingEpisodeChannel`);
 *  2. the skill claims that pending channel inside `run`, publishes it in
 *     `ctx.shared` under `RL_CHANNEL_KEY` (so `cancel(ctx)` can reach it) and
 *     calls `markReady()`;
 *  3. both sides exchange typed `RlCommand`/`RlCommandResult` messages; the
 *     skill fulfils each command and the controller waits with a watchdog.
 *
 * Cancel/finish always clears control states, releases the shield and calls
 * `pvp.stop()` — leaving a PvP loop or a held shield behind is not acceptable.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import { tracked } from '../skills/abortable.js';

export const RL_EPISODE_SKILL_ID = 'rl_combat_episode';
/** Private shared-map slot used only by this skill and its cancel hook. */
export const RL_CHANNEL_KEY = 'rl:episode-channel:v1';

export const RL_CONTROL_COMMAND_TIMEOUT_MS = 5000;

export class RlChannelError extends Error {
  readonly code: 'RL_CHANNEL_TIMEOUT' | 'RL_CHANNEL_CLOSED' | 'RL_COMMAND_FAILED';

  constructor(code: RlChannelError['code'], message: string) {
    super(message);
    this.name = 'RlChannelError';
    this.code = code;
  }
}

export type RlCommand =
  | { id: number; kind: 'look'; yawDeltaDeg: number; pitchDeltaDeg: number }
  | {
      id: number;
      kind: 'controls';
      clear?: boolean;
      forward?: boolean;
      back?: boolean;
      left?: boolean;
      right?: boolean;
      jump?: boolean;
      sprint?: boolean;
    }
  | { id: number; kind: 'shield'; on: boolean }
  | { id: number; kind: 'use'; on: boolean }
  | { id: number; kind: 'equip'; item: string }
  | { id: number; kind: 'attack'; targetId: number }
  | { id: number; kind: 'waitTicks'; ticks: number; targetId?: number }
  | { id: number; kind: 'finish'; reason: string };

export type RlCommandInput =
  | Omit<Extract<RlCommand, { kind: 'look' }>, 'id'>
  | Omit<Extract<RlCommand, { kind: 'controls' }>, 'id'>
  | Omit<Extract<RlCommand, { kind: 'shield' }>, 'id'>
  | Omit<Extract<RlCommand, { kind: 'use' }>, 'id'>
  | Omit<Extract<RlCommand, { kind: 'equip' }>, 'id'>
  | Omit<Extract<RlCommand, { kind: 'attack' }>, 'id'>
  | Omit<Extract<RlCommand, { kind: 'waitTicks' }>, 'id'>
  | Omit<Extract<RlCommand, { kind: 'finish' }>, 'id'>;

export interface RlCommandResult {
  id: number;
  ok: boolean;
  error?: string;
  attackIssued?: boolean;
  controlTicks?: number;
  interruptedBy?: 'death' | 'target-dead' | 'abort';
  lookYaw?: number;
  lookPitch?: number;
}

interface PendingCommand {
  command: RlCommand;
  resolve: (result: RlCommandResult) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout | null;
}

const pendingChannels = new Map<string, EpisodeChannel>();

export function registerPendingEpisodeChannel(channel: EpisodeChannel): void {
  pendingChannels.set(channel.episodeId, channel);
}

export function discardPendingEpisodeChannel(episodeId: string): void {
  pendingChannels.delete(episodeId);
}

/** Claims the single pending channel (at most one body exists at a time). */
export function claimPendingEpisodeChannel(): EpisodeChannel | null {
  for (const [episodeId, channel] of pendingChannels) {
    pendingChannels.delete(episodeId);
    return channel;
  }
  return null;
}

export function pendingEpisodeChannelCount(): number {
  return pendingChannels.size;
}

/** Aim helper shared with `rl/controller.ts` (reset look before ownership). */
export async function aimBody(bot: Bot, yaw: number, pitch: number): Promise<boolean> {
  const anyBot = bot as any;
  if (typeof anyBot.look === 'function' && anyBot.look !== anyBot.lookAt) {
    // Real mineflayer: `look(yaw, pitch, false)` sends a non-force look packet.
    // Do NOT fall back to writing entity.yaw here: a local-only yaw would
    // desync the client from the server and make an illegal attack look legal.
    try {
      await anyBot.look(yaw, pitch, false);
      return true;
    } catch {
      return false;
    }
  }
  // Bodies that only expose `lookAt(point)` (or the test fake) cannot consume
  // angles; keep the observation finite and deterministic.
  if (anyBot.entity) {
    anyBot.entity.yaw = yaw;
    anyBot.entity.pitch = pitch;
    return true;
  }
  return false;
}

function clearControls(bot: Bot): void {
  try {
    (bot as any).clearControlStates?.();
  } catch {
    // ignore
  }
}

function releaseShield(bot: Bot): void {
  try {
    (bot as any).deactivateItem?.();
    (bot as any).deactivateItem?.(true);
  } catch {
    // ignore
  }
}

function stopPvp(bot: Bot): void {
  const pvp = (bot as any).pvp;
  try {
    if (typeof pvp?.forceStop === 'function') pvp.forceStop();
    else if (typeof pvp?.stop === 'function') pvp.stop();
  } catch {
    // ignore
  }
}

/** The full body release required on finish/cancel/abort. */
export function releaseRlBody(bot: Bot, ctx?: SkillContext): void {
  clearControls(bot);
  releaseShield(bot);
  try {
    (bot as any).deactivateItem?.();
  } catch {
    // ignore
  }
  stopPvp(bot);
  void ctx;
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && (err.name === 'AbortError' || err.name === 'AbortErr' || err.name === 'AbortError');
}

/**
 * Private controller<->skill channel. Public within the RL bridge; not part of
 * the planner bridge surface.
 */
export class EpisodeChannel {
  readonly episodeId: string;
  private readonly readyPromise: Promise<void>;
  private readyResolve: (() => void) | null = null;
  private readyMarked = false;
  private closed = false;
  private closeReason = '';
  private pending: PendingCommand[] = [];
  private waiting: ((pending: PendingCommand | null) => void) | null = null;
  private nextId = 1;
  private attachedSignal: AbortSignal | null = null;
  private attachedSignalHandler: (() => void) | null = null;

  constructor(episodeId: string) {
    this.episodeId = episodeId;
    this.readyPromise = new Promise<void>((resolve) => {
      this.readyResolve = resolve;
    });
  }

  markReady(): void {
    this.readyMarked = true;
    if (this.readyResolve) {
      this.readyResolve();
      this.readyResolve = null;
    }
  }

  /** True once the skill claimed the channel and started its loop. */
  isReady(): boolean {
    return this.readyMarked;
  }

  async waitReady(timeoutMs = RL_CONTROL_COMMAND_TIMEOUT_MS): Promise<void> {
    if (!this.readyResolve) return;
    let timer: NodeJS.Timeout | null = null;
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new RlChannelError('RL_CHANNEL_TIMEOUT', 'rl episode skill did not become ready')), timeoutMs);
      timer.unref?.();
    });
    try {
      await Promise.race([this.readyPromise, timeout]);
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  isClosed(): boolean {
    return this.closed;
  }

  /** Controller side: enqueue one command with a watchdog. */
  request(input: RlCommandInput, timeoutMs = RL_CONTROL_COMMAND_TIMEOUT_MS): Promise<RlCommandResult> {
    if (this.closed) {
      return Promise.reject(new RlChannelError('RL_CHANNEL_CLOSED', `rl episode channel closed (${this.closeReason})`));
    }
    const command = { ...input, id: this.nextId++ } as RlCommand;
    return new Promise<RlCommandResult>((resolve, reject) => {
      const entry: PendingCommand = {
        command,
        resolve: (result) => {
          if (entry.timer) clearTimeout(entry.timer);
          resolve(result);
        },
        reject: (err) => {
          if (entry.timer) clearTimeout(entry.timer);
          reject(err);
        },
        timer: null,
      };
      entry.timer = setTimeout(() => {
        entry.timer = null;
        const stillQueued = this.pending.indexOf(entry) >= 0;
        if (stillQueued) this.pending.splice(this.pending.indexOf(entry), 1);
        entry.reject(new RlChannelError('RL_CHANNEL_TIMEOUT', `rl command ${command.kind} timed out after ${timeoutMs}ms`));
        // A timed-out controller cannot trust later body actions: close the
        // channel so the episode is treated as a control failure.
        this.close('command-timeout');
      }, timeoutMs);
      entry.timer.unref?.();
      this.enqueue(entry);
    });
  }

  /** Skill side: run the command loop until finish/cancel/abort. */
  async runLoop(ctx: SkillContext, signal: AbortSignal): Promise<string> {
    this.attachSignal(signal);
    try {
      while (!this.closed && !signal.aborted) {
        const pending = await this.take();
        if (!pending) break;
        let result: RlCommandResult;
        try {
          result = await this.execute(ctx, pending.command, signal);
        } catch (err) {
          result = {
            id: pending.command.id,
            ok: false,
            error: err instanceof Error ? err.message : String(err),
          };
          if (isAbortError(err)) result.interruptedBy = 'abort';
        }
        pending.resolve(result);
        if (pending.command.kind === 'finish') {
          this.close('finished');
          break;
        }
      }
    } finally {
      this.detachSignal();
      this.close(this.closeReason || 'loop-exit');
      releaseRlBody(ctx.bot, ctx);
    }
    return this.closeReason || 'finished';
  }

  /** Releases queued/in-flight waiters and marks the channel closed. */
  shutdown(reason: string): void {
    this.close(reason);
  }

  private close(reason: string): void {
    if (this.closed) return;
    this.closed = true;
    this.closeReason = reason;
    const pending = this.pending;
    this.pending = [];
    for (const entry of pending) {
      entry.reject(new RlChannelError('RL_CHANNEL_CLOSED', `rl episode channel closed (${reason})`));
    }
    if (this.waiting) {
      const waiter = this.waiting;
      this.waiting = null;
      waiter(null);
    }
    // Unblock waitReady(); reset() additionally checks isReady()/isClosed().
    if (this.readyResolve) {
      this.readyResolve();
      this.readyResolve = null;
    }
  }

  private enqueue(entry: PendingCommand): void {
    if (this.closed) {
      entry.reject(new RlChannelError('RL_CHANNEL_CLOSED', `rl episode channel closed (${this.closeReason})`));
      return;
    }
    if (this.waiting) {
      const waiter = this.waiting;
      this.waiting = null;
      waiter(entry);
      return;
    }
    this.pending.push(entry);
  }

  private take(): Promise<PendingCommand | null> {
    if (this.closed) return Promise.resolve(null);
    const next = this.pending.shift();
    if (next) return Promise.resolve(next);
    return new Promise<PendingCommand | null>((resolve) => {
      this.waiting = resolve;
    }).then((pending) => {
      if (!pending) return null;
      if (this.closed) return null;
      return pending;
    });
  }

  private attachSignal(signal: AbortSignal): void {
    this.attachedSignal = signal;
    const handler = (): void => {
      this.close('aborted');
    };
    this.attachedSignalHandler = handler;
    if (signal.aborted) {
      handler();
      return;
    }
    signal.addEventListener('abort', handler, { once: true });
  }

  private detachSignal(): void {
    if (this.attachedSignal && this.attachedSignalHandler) {
      this.attachedSignal.removeEventListener('abort', this.attachedSignalHandler);
    }
    this.attachedSignal = null;
    this.attachedSignalHandler = null;
  }

  private async execute(ctx: SkillContext, command: RlCommand, signal: AbortSignal): Promise<RlCommandResult> {
    const bot: any = ctx.bot;
    switch (command.kind) {
      case 'look': {
        const currentYaw = typeof bot.entity?.yaw === 'number' && Number.isFinite(bot.entity.yaw) ? bot.entity.yaw : 0;
        const currentPitch = typeof bot.entity?.pitch === 'number' && Number.isFinite(bot.entity.pitch) ? bot.entity.pitch : 0;
        const yaw = currentYaw + (command.yawDeltaDeg * Math.PI) / 180;
        const pitch = clamp(currentPitch + (command.pitchDeltaDeg * Math.PI) / 180, -1.3, 1.3);
        const ok = await aimBody(ctx.bot, yaw, pitch);
        return { id: command.id, ok, lookYaw: yaw, lookPitch: pitch, ...(ok ? {} : { error: 'look_failed' }) };
      }
      case 'controls': {
        if (command.clear) {
          clearControls(ctx.bot);
        }
        if (command.forward !== undefined) bot.setControlState?.('forward', Boolean(command.forward));
        if (command.back !== undefined) bot.setControlState?.('back', Boolean(command.back));
        if (command.left !== undefined) bot.setControlState?.('left', Boolean(command.left));
        if (command.right !== undefined) bot.setControlState?.('right', Boolean(command.right));
        if (command.jump !== undefined) bot.setControlState?.('jump', Boolean(command.jump));
        if (command.sprint !== undefined) bot.setControlState?.('sprint', Boolean(command.sprint));
        return { id: command.id, ok: true };
      }
      case 'shield': {
        if (command.on) {
          await bot.activateItem?.(true);
        } else {
          await bot.deactivateItem?.(true);
        }
        return { id: command.id, ok: true };
      }
      case 'use': {
        if (command.on) {
          await bot.activateItem?.(false);
        } else {
          await bot.deactivateItem?.(false);
        }
        return { id: command.id, ok: true };
      }
      case 'equip': {
        const item = (bot.inventory?.items?.() ?? []).find(
          (candidate: any) => candidate?.name === command.item,
        );
        if (!item) return { id: command.id, ok: false, error: 'item_missing' };
        try {
          await bot.equip(item, 'hand');
          return { id: command.id, ok: true };
        } catch (err) {
          return { id: command.id, ok: false, error: `equip_failed:${(err as Error).message}` };
        }
      }
      case 'attack': {
        const target = bot.entities?.[command.targetId];
        if (!target) return { id: command.id, ok: true, attackIssued: false, error: 'target_missing' };
        await tracked(ctx, 'rl-attack', bot.attack(target));
        return { id: command.id, ok: true, attackIssued: true };
      }
      case 'waitTicks': {
        const wanted = Math.max(1, Math.floor(command.ticks));
        let waited = 0;
        let interruptedBy: RlCommandResult['interruptedBy'];
        while (waited < wanted) {
          if (signal.aborted) {
            interruptedBy = 'abort';
            break;
          }
          if (this.bodyDead(bot)) {
            interruptedBy = 'death';
            break;
          }
          if (command.targetId != null && !bot.entities?.[command.targetId]) {
            interruptedBy = 'target-dead';
            break;
          }
          try {
            const wait = bot.waitForTicks(1) as Promise<void>;
            await tracked(ctx, 'rl-waitTicks', wait);
          } catch (err) {
            if (isAbortError(err)) {
              interruptedBy = 'abort';
              break;
            }
            throw err;
          }
          waited += 1;
        }
        const result: RlCommandResult = { id: command.id, ok: true, controlTicks: waited };
        if (interruptedBy) result.interruptedBy = interruptedBy;
        return result;
      }
      case 'finish': {
        releaseRlBody(ctx.bot, ctx);
        return { id: command.id, ok: true };
      }
      default: {
        const never: never = command;
        return { id: (never as RlCommand).id, ok: false, error: 'unknown_command' };
      }
    }
  }

  private bodyDead(bot: any): boolean {
    if (typeof bot.health === 'number' && bot.health <= 0) return true;
    if (bot.isAlive === false) return true;
    return false;
  }
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Internal skill: owns the body for one RL episode. */
export const rlCombatEpisodeSkill: SkillDefinition<Record<string, never>> = {
  id: RL_EPISODE_SKILL_ID,
  title: 'RL combat episode (internal)',
  description:
    'Internal RL bridge skill: takes scheduler body ownership for one episode and applies controller commands. Not part of the public thirteen.',
  paramsSchema: {
    type: 'object',
    properties: {},
    additionalProperties: false,
  },
  interruptible: true,
  maxRuntimeMs: 120000,
  cleanupMs: 3000,
  preconditions: (): { ok: boolean; reasons: string[] } => ({ ok: true, reasons: [] }),
  async run(ctx, _params, signal): Promise<SkillRunResult> {
    const channel = claimPendingEpisodeChannel();
    if (!channel) return { ok: false, reason: 'no_pending_rl_episode_channel' };
    ctx.shared.set(RL_CHANNEL_KEY, channel);
    let reason = 'finished';
    try {
      channel.markReady();
      reason = await channel.runLoop(ctx, signal);
      return { ok: true, data: { episodeId: channel.episodeId, reason } };
    } catch (err) {
      return {
        ok: false,
        reason: err instanceof Error ? err.message : String(err),
        effectState: 'unknown',
        retrySafe: false,
      };
    } finally {
      if (ctx.shared.get(RL_CHANNEL_KEY) === channel) ctx.shared.delete(RL_CHANNEL_KEY);
      releaseRlBody(ctx.bot, ctx);
    }
  },
  cancel(ctx): void {
    const channel = ctx.shared.get(RL_CHANNEL_KEY);
    if (channel instanceof EpisodeChannel) channel.shutdown('cancelled');
    releaseRlBody(ctx.bot, ctx);
  },
};
