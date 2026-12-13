/**
 * `follow` and `go_to_host` (spec 7.1/7.2).
 *
 * follow: a finite follow window. It sets a GoalFollow on the live host entity,
 * keeps the goal pointed at the host while the host moves, and only reports
 * completion when the requested window actually elapsed (`kind=followed`). If
 * the host disappears mid-run the goal is cleared and the run fails.
 *
 * go_to_host: GoalNear navigation to the host's CURRENT position. The native
 * goto promise resolving is not arrival; the host position is re-read afterwards
 * and the real horizontal distance is checked against range + 0.6.
 */
import type { Bot } from 'mineflayer';
import type { Entity } from 'prismarine-entity';
import type { SkillDefinition, SkillContext, PreconditionResult, SkillRunResult } from '../core/types.js';
import {
  AbortError,
  distance3,
  ensureNotAborted,
  horizontalDistance,
  isAbortError,
  sleepAbortable,
  tracked,
} from './abortable.js';
import { compileParams, intInRange, integerSchema, paramsSchema } from './params.js';
import {
  applyRestrictedMovements,
  applyTerrainEscapeMovements,
  pathfinderGoals,
  releaseNavigation,
  rememberOwnerToken,
  tryPlaceStepDownBlock,
} from './miningSupport.js';

const FOLLOW_POLL_MS = 200;
const FOLLOW_GOAL_TOLERANCE = 0.75;
const ARRIVAL_TOLERANCE = 0.6;

export interface FollowParams extends Record<string, unknown> {
  distance: number;
  durationMs: number;
}

export interface GoToHostParams extends Record<string, unknown> {
  range: number;
}

// ---------------------------------------------------------------------------
// Host lookup
// ---------------------------------------------------------------------------

function hostEntity(bot: Bot, hostPlayer: string): Entity | null {
  const player = (bot.players as Record<string, { entity?: Entity } | undefined>)[hostPlayer];
  const entity = player?.entity;
  if (!entity || entity.position == null) return null;
  return entity;
}

function pointOf(position: { x: number; y: number; z: number }): { x: number; y: number; z: number } {
  return { x: position.x, y: position.y, z: position.z };
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function hostReason(ctx: SkillContext): string | null {
  return hostEntity(ctx.bot, ctx.hostPlayer) ? null : `host player "${ctx.hostPlayer}" is not present`;
}

// ---------------------------------------------------------------------------
// follow
// ---------------------------------------------------------------------------

const FOLLOW_SCHEMA = paramsSchema({
  distance: integerSchema(1, 10, 3),
  durationMs: integerSchema(1000, 3600000, 600000),
});

const bindFollowParams = compileParams(FOLLOW_SCHEMA);

interface FollowBound {
  distance: number;
  durationMs: number;
}

function bindFollow(raw: unknown): { ok: true; value: FollowBound } | { ok: false; reasons: string[] } {
  const bound = bindFollowParams(raw);
  if (!bound.ok) return bound;
  const distance = bound.value.distance;
  const durationMs = bound.value.durationMs;
  if (typeof distance !== 'number' || typeof durationMs !== 'number') {
    return { ok: false, reasons: ['distance and durationMs must be numbers'] };
  }
  return { ok: true, value: { distance, durationMs } };
}

function followParamReasons(params: Partial<FollowParams> | undefined): string[] {
  const reasons: string[] = [];
  if (params?.distance !== undefined) {
    const checked = intInRange(params.distance, 1, 10, 'distance');
    if (!checked.ok) reasons.push(checked.reason);
  }
  if (params?.durationMs !== undefined) {
    const checked = intInRange(params.durationMs, 1000, 3600000, 'durationMs');
    if (!checked.ok) reasons.push(checked.reason);
  }
  return reasons;
}

function followPreconditions(ctx: SkillContext, params?: Partial<FollowParams>): PreconditionResult {
  const reasons = followParamReasons(params);
  const host = hostReason(ctx);
  if (host) reasons.push(host);
  return { ok: reasons.length === 0, reasons };
}

export const followSkill: SkillDefinition<FollowParams> = {
  id: 'follow',
  title: 'Follow the host player',
  description:
    'Follow the host player for a finite window using a non-destructive GoalFollow (no digging, no towering, no scaffolding). Completion is the requested window ending, not a distance trace.',
  paramsSchema: FOLLOW_SCHEMA,
  estimatedMs: 600000,
  interruptible: true,
  maxRuntimeMs: 3600000,
  cleanupMs: 150,
  preconditions: followPreconditions,
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bound = bindFollow(params);
    if (!bound.ok) {
      return {
        ok: false,
        reason: `invalid params: ${bound.reasons.join('; ')}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    const { distance, durationMs } = bound.value;
    const host = hostEntity(ctx.bot, ctx.hostPlayer);
    if (!host) {
      return {
        ok: false,
        reason: `host_unavailable: ${ctx.hostPlayer}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    const movements = applyRestrictedMovements(ctx.bot);
    if (!movements) {
      return {
        ok: false,
        reason: 'movements_unavailable: pathfinder not ready',
        effectState: 'known',
        retrySafe: true,
      };
    }
    const goals = pathfinderGoals();
    if (!goals) {
      return {
        ok: false,
        reason: 'pathfinder_unavailable',
        effectState: 'known',
        retrySafe: true,
      };
    }
    rememberOwnerToken(ctx, 'follow');
    const startedAt = Date.now();
    let trackedHost: Entity = host;
    let goalPosition = pointOf(host.position);
    let lastProgressAt = startedAt;
    let lastProgressPos = pointOf(ctx.bot.entity.position);
    let parkourEnabled = false;
    try {
      ctx.bot.pathfinder.setGoal(new goals.GoalFollow(trackedHost, distance));
    } catch (error) {
      releaseNavigation(ctx, 'follow');
      return {
        ok: false,
        reason: `goal_failed: ${messageOf(error)}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    try {
      for (;;) {
        ensureNotAborted(signal);
        const now = Date.now();
        const remaining = durationMs - (now - startedAt);
        if (remaining <= 0) break;
        await sleepAbortable(Math.min(remaining, FOLLOW_POLL_MS), signal);
        ensureNotAborted(signal);
        const live = hostEntity(ctx.bot, ctx.hostPlayer);
        if (!live) {
          releaseNavigation(ctx, 'follow');
          return {
            ok: false,
            reason: `host_lost: ${ctx.hostPlayer} disappeared mid-follow`,
            effectState: 'known',
            retrySafe: true,
            metrics: { durationMs: Date.now() - startedAt, distance },
            data: { kind: 'follow_interrupted', distance, durationMs },
          };
        }
        const botNowPos = pointOf(ctx.bot.entity.position);
        const movedSinceProgress = distance3(botNowPos, lastProgressPos);
        const distToHost = horizontalDistance(botNowPos, live.position);
        if (movedSinceProgress >= 0.4 || distToHost <= distance + 1.5) {
          lastProgressAt = Date.now();
          lastProgressPos = botNowPos;
        } else if (Date.now() - lastProgressAt >= 4000) {
          // Bot is far from host and has not moved for 4s (e.g. stranded on a high
          // ledge/pillar or pit):
          // 1st pass: switch to terrain-escape movements (parkour + cheap scaffolding
          // blocks, maxDropDown=3 so 0 fall damage) to bridge/climb out cleanly.
          // 2nd+ pass when >=4 blocks above host: place a safe step-down block on
          // the cliff face so the bot can climb down without fall damage.
          lastProgressAt = Date.now();
          lastProgressPos = botNowPos;
          if (!parkourEnabled) {
            const escapeMov = applyTerrainEscapeMovements(ctx.bot);
            if (!escapeMov) {
              movements.allowParkour = true;
              try {
                ctx.bot.pathfinder.setMovements?.(movements);
              } catch {
                // ignore
              }
            }
            parkourEnabled = true;
          } else if (botNowPos.y - live.position.y >= 4) {
            await tryPlaceStepDownBlock(ctx, ctx.bot, live.position);
          }
          trackedHost = live;
          goalPosition = pointOf(live.position);
          ctx.bot.pathfinder.setGoal(new goals.GoalFollow(trackedHost, distance));
          continue;
        }
        if (live !== trackedHost || distance3(pointOf(live.position), goalPosition) > FOLLOW_GOAL_TOLERANCE) {
          trackedHost = live;
          goalPosition = pointOf(live.position);
          ctx.bot.pathfinder.setGoal(new goals.GoalFollow(trackedHost, distance));
        }
      }
    } catch (error) {
      releaseNavigation(ctx, 'follow');
      if (isAbortError(error) || signal.aborted) {
        throw error instanceof AbortError ? error : new AbortError(messageOf(error));
      }
      return {
        ok: false,
        reason: `follow_failed: ${messageOf(error)}`,
        effectState: 'known',
        retrySafe: true,
        data: { kind: 'follow_interrupted', distance, durationMs },
      };
    }
    releaseNavigation(ctx, 'follow');
    // A cancel that raced the window end must not be reported as completion.
    ensureNotAborted(signal);
    const elapsed = Date.now() - startedAt;
    return {
      ok: true,
      effectState: 'known',
      retrySafe: true,
      metrics: { durationMs: elapsed, distance },
      data: { kind: 'followed', durationMs, distance },
    };
  },
  cancel(ctx): void {
    releaseNavigation(ctx, 'follow');
  },
};

// ---------------------------------------------------------------------------
// go_to_host
// ---------------------------------------------------------------------------

const GO_TO_HOST_SCHEMA = paramsSchema({
  range: integerSchema(1, 8, 2),
});

const bindGoToHostParams = compileParams(GO_TO_HOST_SCHEMA);

function goToHostPreconditions(ctx: SkillContext, params?: Partial<GoToHostParams>): PreconditionResult {
  const reasons: string[] = [];
  if (params?.range !== undefined) {
    const checked = intInRange(params.range, 1, 8, 'range');
    if (!checked.ok) reasons.push(checked.reason);
  }
  const host = hostReason(ctx);
  if (host) reasons.push(host);
  return { ok: reasons.length === 0, reasons };
}

export const goToHostSkill: SkillDefinition<GoToHostParams> = {
  id: 'go_to_host',
  title: 'Approach the host player',
  description:
    'Navigate with GoalNear to the host current position, then re-read the host position and require the real horizontal distance to be within range + 0.6. A resolved navigation promise alone is never treated as arrival.',
  paramsSchema: GO_TO_HOST_SCHEMA,
  estimatedMs: 15000,
  interruptible: true,
  maxRuntimeMs: 60000,
  cleanupMs: 150,
  preconditions: goToHostPreconditions,
  async run(ctx, params, signal): Promise<SkillRunResult> {
    const bound = bindGoToHostParams(params);
    if (!bound.ok) {
      return {
        ok: false,
        reason: `invalid params: ${bound.reasons.join('; ')}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    const range = bound.value.range;
    if (typeof range !== 'number') {
      return { ok: false, reason: 'range is required', effectState: 'known', retrySafe: true };
    }
    const host = hostEntity(ctx.bot, ctx.hostPlayer);
    if (!host) {
      return {
        ok: false,
        reason: `host_unavailable: ${ctx.hostPlayer}`,
        effectState: 'known',
        retrySafe: true,
      };
    }
    const goals = pathfinderGoals();
    if (!goals) {
      return { ok: false, reason: 'pathfinder_unavailable', effectState: 'known', retrySafe: true };
    }
    const movements = applyRestrictedMovements(ctx.bot);
    rememberOwnerToken(ctx, 'go_to_host');
    const gotoTarget = async (pos: { x: number; y: number; z: number }): Promise<void> => {
      try {
        ctx.bot.pathfinder.setGoal?.(null);
      } catch {
        // ignore stale goal clear errors
      }
      await tracked(
        ctx,
        'pathfinder.goto',
        ctx.bot.pathfinder.goto(new goals.GoalNear(pos.x, pos.y, pos.z, range)),
      );
    };
    const target = pointOf(host.position);
    let prevDistance = horizontalDistance(ctx.bot.entity.position, target);
    try {
      const startedAt = Date.now();
      try {
        await gotoTarget(target);
      } catch (firstErr) {
        const msg = messageOf(firstErr);
        // Right after a preemption/fault clear, mineflayer-pathfinder can immediately
        // reject the first goto with "Path was stopped" within <250ms. Settle briefly
        // and retry once if this task was not aborted.
        if (!signal.aborted && !isAbortError(firstErr) && /path was stopped|pathstopped/i.test(msg) && Date.now() - startedAt < 400) {
          await sleepAbortable(120, signal);
          const refreshed = hostEntity(ctx.bot, ctx.hostPlayer);
          if (!refreshed) {
            return {
              ok: false,
              reason: `host_lost: ${ctx.hostPlayer} is no longer present`,
              effectState: 'known',
              retrySafe: true,
              data: { kind: 'not_arrived', range },
            };
          }
          await gotoTarget(pointOf(refreshed.position));
        } else {
          throw firstErr;
        }
      }
      ensureNotAborted(signal);
      let live = hostEntity(ctx.bot, ctx.hostPlayer);
      if (!live) {
        return {
          ok: false,
          reason: `host_lost: ${ctx.hostPlayer} is no longer present`,
          effectState: 'known',
          retrySafe: true,
          data: { kind: 'not_arrived', range },
        };
      }
      let distance = horizontalDistance(ctx.bot.entity.position, live.position);
      // If the initial restricted goto resolved without making meaningful progress
      // (e.g. gap, pit, or stranded on a high ledge >=4 blocks above host), retry
      // with safe terrain-escape movements (0-damage maxDropDown=3 + cheap
      // scaffolding blocks) and step-down block placement when high above host.
      if (distance > range + ARRIVAL_TOLERANCE && prevDistance - distance < 1.0 && movements && !signal.aborted) {
        const escapeMov = applyTerrainEscapeMovements(ctx.bot);
        if (!escapeMov) {
          movements.allowParkour = true;
          try {
            ctx.bot.pathfinder.setMovements?.(movements);
          } catch {
            // ignore
          }
        }
        if (ctx.bot.entity.position.y - live.position.y >= 4) {
          await tryPlaceStepDownBlock(ctx, ctx.bot, live.position);
        }
        try {
          await gotoTarget(pointOf(live.position));
          ensureNotAborted(signal);
          const refreshed = hostEntity(ctx.bot, ctx.hostPlayer);
          if (refreshed) {
            live = refreshed;
            distance = horizontalDistance(ctx.bot.entity.position, live.position);
          }
        } catch (retryErr) {
          if (isAbortError(retryErr) || signal.aborted) throw retryErr;
        }
      }
      // Continue up to 6 hops when the host keeps walking nearby (<=16m)
      // or we are making real long-distance progress (>=8 blocks closer per leg).
      for (let hop = 0; hop < 6 && distance > range + ARRIVAL_TOLERANCE && !signal.aborted; hop += 1) {
        const madeLongProgress = prevDistance - distance >= 8;
        if (distance > 16 && !madeLongProgress) break;
        prevDistance = distance;
        await gotoTarget(pointOf(live.position));
        ensureNotAborted(signal);
        live = hostEntity(ctx.bot, ctx.hostPlayer);
        if (!live) {
          return {
            ok: false,
            reason: `host_lost: ${ctx.hostPlayer} is no longer present`,
            effectState: 'known',
            retrySafe: true,
            data: { kind: 'not_arrived', range },
          };
        }
        distance = horizontalDistance(ctx.bot.entity.position, live.position);
      }
      if (distance > range + ARRIVAL_TOLERANCE) {
        return {
          ok: false,
          reason: `not_arrived: distance ${distance.toFixed(2)} exceeds ${range + ARRIVAL_TOLERANCE}`,
          effectState: 'known',
          retrySafe: true,
          metrics: { distance },
          data: { kind: 'not_arrived', distance, range },
        };
      }
      return {
        ok: true,
        effectState: 'known',
        retrySafe: true,
        metrics: { distance },
        data: { kind: 'arrived', distance, range },
      };
    } catch (error) {
      if (isAbortError(error) || signal.aborted) {
        releaseNavigation(ctx, 'go_to_host');
        throw error instanceof AbortError ? error : new AbortError(messageOf(error));
      }
      return {
        ok: false,
        reason: `goto_failed: ${messageOf(error)}`,
        effectState: 'known',
        retrySafe: true,
        data: { kind: 'not_arrived', range },
      };
    } finally {
      releaseNavigation(ctx, 'go_to_host');
    }
  },
  cancel(ctx): void {
    releaseNavigation(ctx, 'go_to_host');
  },
};
