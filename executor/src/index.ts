/**
 * Production wiring for the mc-companion executor (spec sections 3.2, 5.2,
 * 5.3, 5.4 and 13.2).
 *
 * This is the only module that imports the concrete `TaskScheduler`,
 * `PlanExecutor` and `CommandLog`; every other runtime module depends on the
 * `SchedulerPort` interface so it can be tested with a fake scheduler.
 *
 * Startup order: config (fail closed, all problems) -> mineflayer bot ->
 * plugins -> telemetry/metrics/self-flags -> ledger/commands -> scheduler ->
 * plans -> chat router -> reflex -> planner bridge. SIGINT/SIGTERM stops the
 * bridge and reflex engine, cancels work and quits the bot; boot or config
 * failure exits non-zero. Secrets are never logged.
 */
import { randomUUID } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import mineflayer from 'mineflayer';
import type { Bot } from 'mineflayer';
import { ConfigError, loadConfig, type ExecutorConfig } from './config.js';
import { loadPlugins } from './plugins.js';
import { buildObservation, ChatHistory } from './core/observation.js';
import {
  canHandleByExactFastRule,
  ChatRouter,
  isPlayerChatTranslate,
} from './core/chatRouter.js';
import { classifyIntent, type IntentRoute } from './core/intentJudge.js';
import { CommandLog, isClaimAuthoritativeForPlan } from './core/commands.js';
import { TaskLedger } from './core/ledger.js';
import { Metrics } from './core/metrics.js';
import { PlanExecutor, PlanLedger } from './core/plans.js';
import { TaskScheduler } from './core/scheduler.js';
import { TaskResumeController } from './core/taskResume.js';
import { SelfFlags } from './core/selfFlags.js';
import { Telemetry } from './core/telemetry.js';
import { DecisionTrace, compactObservationForTrace, outcomeFromTaskResult } from './core/decisionTrace.js';
import { HostTracker } from './core/hostTracker.js';
import {
  fastTaskFailureMessage,
  fastTaskSuccessMessage,
  faultBusyMessage,
  LanguageTracker,
} from './core/i18n.js';
import type { CurrentTaskSnapshot, SkillContext, SkillDefinition } from './core/types.js';
import { hasNearbyHostile, REFLEX_SKILLS_BY_ID, ReflexEngine } from './reflex/modes.js';
import { CompanionPresence, PRESENCE_SKILLS_BY_ID } from './reflex/companionPresence.js';
import { createPlannerBridge } from './bridge/plannerBridge.js';
import { NvnPolicyClient } from './rl/nvnPolicyCombat.js';
import { getSkill, SKILLS } from './skills/registry.js';
import { DEFAULT_MC_VERSION, getActiveMcVersion, setActiveMcVersion } from './skills/params.js';

type LogLevel = ExecutorConfig['logLevel'];
type LogFn = (message: string, extra?: Record<string, unknown>) => void;

const LEVEL_ORDER: Record<LogLevel, number> = { debug: 0, info: 1, warn: 2 };

function makeLogger(level: LogLevel): { log: LogFn; debug: LogFn; warn: LogFn } {
  const threshold = LEVEL_ORDER[level];
  const emit = (severity: LogLevel, message: string, extra?: Record<string, unknown>): void => {
    if (LEVEL_ORDER[severity] < threshold) return;
    console.log(JSON.stringify({ ts: new Date().toISOString(), level: severity, message, ...(extra ?? {}) }));
  };
  return {
    log: (message, extra) => emit('info', message, extra),
    debug: (message, extra) => emit('debug', message, extra),
    warn: (message, extra) => emit('warn', message, extra),
  };
}

function friendlyFastTaskFailureZh(skillId: string, reason?: string): string {
  const low = (reason ?? '').toLowerCase();
  if (low.includes('path was stopped') || low.includes('goto_failed') || low.includes('path_unreachable') || low.includes('took to long') || low.includes('took too long')) {
    return '哎呀刚才路有点卡没过去，你等我一下或者喊声「跟我来」~';
  }
  if (low.includes('not_arrived')) {
    return '你走得有点快我没追上，等我一下或者喊声「跟我来」~';
  }
  if (low.includes('no_visible_block')) {
    return '附近视野里没找到那种方块，咱们换个位置再试吧！';
  }
  if (low.includes('inventory_full')) {
    return '我背包满啦，得先清一下或者存进箱子！';
  }
  if (low.includes('partial')) {
    return '附近能采的差不多都采光啦，还差一点没凑齐。';
  }
  if (low.includes('host_unavailable') || low.includes('host_lost')) {
    return '我这边暂时看不到你的位置，等靠近点再喊我~';
  }
  return `刚才 ${skillId} 没顺利完成，咱们换个位置再试试？`;
}

/** Returns the list of plugin states currently holding the body (empty when idle). */
export function busyPluginReasons(bot: Bot): string[] {
  try {
    const anyBot = bot as any;
    const pathfinder = anyBot.pathfinder;
    if (!pathfinder) return ['pathfinder_missing'];
    const busy: string[] = [];
    if (pathfinder.isMoving?.() === true) busy.push('pathfinder.isMoving');
    if (pathfinder.isMining?.() === true) busy.push('pathfinder.isMining');
    if (pathfinder.isBuilding?.() === true) busy.push('pathfinder.isBuilding');
    if (pathfinder.goal != null) busy.push('pathfinder.goal');
    if (anyBot.targetDigBlock != null) busy.push('targetDigBlock');
    if (anyBot.pvp?.target != null) busy.push('pvp.target');
    if (anyBot.collectBlock?.collecting != null) busy.push('collectBlock.collecting');
    if ((anyBot.collectBlock?.targets?.length ?? 0) > 0) busy.push('collectBlock.targets');
    if (anyBot.collectBlock?.targets && anyBot.collectBlock.targets.empty === false) {
      if (!busy.includes('collectBlock.targets')) busy.push('collectBlock.targets');
    }
    return busy;
  } catch {
    return ['plugin_state_error'];
  }
}

/** True only when every plugin that can own the body reports itself idle. */
export function pluginsIdle(bot: Bot): boolean {
  return busyPluginReasons(bot).length === 0;
}

/**
 * Safely releases stale/leaked plugin state once the scheduler has verified
 * that zero active tasks, zero in-flight runs, and zero tracked native ops
 * remain.
 */
export function quiesceLeakedPlugins(bot: Bot): void {
  const anyBot = bot as any;
  try {
    anyBot.pathfinder?.setGoal?.(null);
  } catch {}
  try {
    anyBot.pathfinder?.stop?.();
  } catch {}
  try {
    anyBot.pvp?.stop?.();
  } catch {}
  try {
    anyBot.collectBlock?.targets?.clear?.();
  } catch {}
  try {
    if (anyBot.targetDigBlock != null) anyBot.stopDigging?.();
  } catch {}
  try {
    anyBot.clearControlStates?.();
  } catch {}
}

export interface ExecutorRuntime {
  bot: Bot;
  scheduler: TaskScheduler;
  chatRouter: ChatRouter;
  reflex: ReflexEngine;
  bridge: { close(): Promise<void>; url(): string };
  shutdown(signal: string): Promise<void>;
}

/** Wires the full executor. Exported so a test/dev entry point can reuse it. */
export async function startExecutor(config: ExecutorConfig = loadConfig()): Promise<ExecutorRuntime> {
  const { log, debug, warn } = makeLogger(config.logLevel);
  log('executor starting', {
    mc: {
      host: config.mc.host,
      port: config.mc.port,
      version: config.mc.version || 'auto',
      username: config.mc.username,
      auth: config.mc.auth,
    },
    hostPlayer: config.hostPlayer,
    bridge: config.bridge,
    forwardChat: config.forwardChat,
  });

  let shuttingDown = false;

  const bot = mineflayer.createBot({
    host: config.mc.host,
    port: config.mc.port,
    version: config.mc.version || undefined,
    username: config.mc.username,
    auth: config.mc.auth,
  });

  bot.on('error', (err: Error) => warn('bot error', { error: err.message }));
  bot.on('kicked', (reason: unknown) => warn('bot kicked', { reason: String(reason) }));
  bot.on('end', (reason: unknown) => {
    warn('bot connection ended', { reason: String(reason) });
    if (shuttingDown) return;
    // The body is gone and every component still points at the dead bot, so a
    // supervisor restarts the process instead of reusing this one.
    setTimeout(() => process.exit(75), 250);
  });

  await new Promise<void>((resolvePromise, rejectPromise) => {
    const timer = setTimeout(() => rejectPromise(new Error('bot spawn timed out after 30000ms')), 30000);
    timer.unref?.();
    bot.once('spawn', () => {
      clearTimeout(timer);
      resolvePromise();
    });
    bot.once('error', (err: Error) => {
      clearTimeout(timer);
      rejectPromise(err);
    });
    bot.once('end', () => {
      clearTimeout(timer);
      rejectPromise(new Error('bot connection ended before spawn'));
    });
  });
  const negotiatedVersion =
    typeof (bot as any).version === 'string' && (bot as any).version.trim().length > 0
      ? (bot as any).version.trim()
      : config.mc.version || DEFAULT_MC_VERSION;
  try {
    setActiveMcVersion(negotiatedVersion, (bot as any).registry ?? undefined);
  } catch (err) {
    warn('failed to switch active MC registry to negotiated version; keeping fallback', {
      negotiatedVersion,
      fallback: getActiveMcVersion(),
      error: err instanceof Error ? err.message : String(err),
    });
  }
  log('bot spawned', {
    username: bot.username,
    version: (bot as any).version,
    activeRegistryVersion: getActiveMcVersion(),
  });

  const pluginReport = await loadPlugins(bot, { log });
  log('plugin report', { ...pluginReport });

  const chatHistory = new ChatHistory();
  const langTracker = new LanguageTracker();
  const botReplyRing: Array<{ seq: number; ts: number; text: string; lang: string }> = [];
  let botReplySeq = 0;
  const MAX_BOT_REPLIES = 100;
  const rawBotChat = typeof bot.chat === 'function' ? bot.chat.bind(bot) : (_text: string) => {};
  const recordBotReply = (text: string): void => {
    const trimmed = typeof text === 'string' ? text.trim() : '';
    if (!trimmed || trimmed.startsWith('/')) return;
    botReplySeq += 1;
    botReplyRing.push({
      seq: botReplySeq,
      ts: Date.now(),
      text: trimmed,
      lang: langTracker.current(),
    });
    if (botReplyRing.length > MAX_BOT_REPLIES) {
      botReplyRing.splice(0, botReplyRing.length - MAX_BOT_REPLIES);
    }
  };
  (bot as any).chat = (message: string) => {
    recordBotReply(message);
    return rawBotChat(message);
  };
  const selfFlags = new SelfFlags();
  const metrics = new Metrics();
  let scheduler!: TaskScheduler;
  let companionPresence: CompanionPresence | null = null;

  const traceDisabled = process.env.MC_TRACE_DISABLE === '1';
  const traceDir = traceDisabled
    ? null
    : (process.env.MC_TRACE_DIR?.trim() || resolve(fileURLToPath(new URL('../../../var/traces', import.meta.url))));
  const decisionTrace = new DecisionTrace({
    dir: traceDir,
    enabled: !traceDisabled,
    log: (message, extra) => debug(message, extra),
  });

  const hostTracker = new HostTracker({
    bot,
    hostPlayer: config.hostPlayer,
    onSignal: (signal) => {
      companionPresence?.onSignal(signal);
      decisionTrace.record({
        kind: 'host_signal',
        sessionId: scheduler ? scheduler.sessionId() : 'booting',
        intentRevision: scheduler ? scheduler.intentRevision() : 0,
        trigger: `${signal.kind}:${signal.code}`,
        extra: { summary: signal.summary, ...(signal.data ?? {}) },
      });
    },
    log: (message, extra) => debug(message, extra),
  });

  const telemetry = new Telemetry({
    runId: `executor-${process.pid}-${randomUUID()}`,
    sessionId: () => {
      try {
        return scheduler ? scheduler.sessionId() : 'booting';
      } catch {
        return 'unknown';
      }
    },
    maxPerKind: 5000,
  });

  const observation = () =>
    buildObservation(bot, {
      hostPlayer: config.hostPlayer,
      entityRadius: 24,
      sessionId: () => {
        try {
          return scheduler ? scheduler.sessionId() : 'booting';
        } catch {
          return 'unknown';
        }
      },
      chat: chatHistory,
      hostTracker,
      currentTask: (): CurrentTaskSnapshot | null => {
        try {
          const current = scheduler.state().current;
          if (!current) return null;
          return {
            taskId: current.taskId,
            skillId: current.skillId,
            startedAt: current.startedAt,
            priority: current.priority,
            origin: current.origin,
          };
        } catch {
          return null;
        }
      },
      log: (message, extra) => debug(message, extra),
    });

  selfFlags.set('onFire', observation().bot.onFire);
  selfFlags.set('movementAllowed', true);

  const ledger = new TaskLedger();
  const commandLog = new CommandLog({
    capacity: 1000,
    sessionId: () => {
      try {
        return scheduler ? scheduler.sessionId() : 'booting';
      } catch {
        return 'unknown';
      }
    },
    intentRevision: () => {
      try {
        return scheduler ? scheduler.intentRevision() : 0;
      } catch {
        return 0;
      }
    },
  });

  // The registry lookup is authoritative for the public thirteen and the RL
  // skill; the internal reflex skills are appended so reflex tasks can take
  // body ownership. Passing plain `getSkill` alone would reject them.
  const nvnCombat = config.nvnPolicy ? new NvnPolicyClient(config.nvnPolicy) : null;
  if (config.nvnPolicy) {
    log('nvn policy combat enabled', {
      host: config.nvnPolicy.host,
      port: config.nvnPolicy.port,
      timeoutMs: config.nvnPolicy.timeoutMs,
      chaseGuard: config.nvnPolicy.chaseGuard,
    });
  }
  const skillLookup = (id: string): SkillDefinition<any> | undefined =>
    getSkill(id) ?? REFLEX_SKILLS_BY_ID.get(id) ?? PRESENCE_SKILLS_BY_ID.get(id);
  const bootSessionId = `s-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  scheduler = new TaskScheduler({
    bot,
    hostPlayer: config.hostPlayer,
    observation,
    telemetry,
    log: (message, extra) => log(message, extra),
    initialSessionId: bootSessionId,
    ledger,
    cleanupMs: 200,
    idleCheck: () => pluginsIdle(bot),
    busyReasons: () => busyPluginReasons(bot),
    quiescePlugins: () => quiesceLeakedPlugins(bot),
    skillLookup,
    nvnCombat,
  });

  const planLedger = new PlanLedger();
  const plans = new PlanExecutor({
    scheduler,
    ledger: planLedger,
    skillLookup: getSkill,
    claimLookup: (commandId: number) => {
      const record = commandLog.get(commandId);
      const ok = record != null && isClaimAuthoritativeForPlan(record) && record.status === 'claimed';
      return { ok, ...(record ? { kind: record.kind } : {}) };
    },
    log: (message, extra) => log(message, extra as Record<string, unknown> | undefined),
  });

  const skillContext = (): SkillContext => ({
    bot,
    hostPlayer: config.hostPlayer,
    shared: new Map<string, unknown>(),
    observation,
    ownership: scheduler.ownership,
    log: (message, extra) => log(message, extra),
    telemetry,
    track: <T>(promise: Promise<T>, label?: string): Promise<T> => scheduler.trackOperation(promise, label),
  });

  const taskResume = new TaskResumeController({
    scheduler,
    resumeDelayMs: 600,
    maxResumes: 3,
    isAreaSafe: () => !hasNearbyHostile(bot, 6),
    log: (message, extra) => log(message, extra),
  });
  taskResume.start();

  const chatRouter = new ChatRouter({
    hostPlayer: config.hostPlayer,
    forwardChat: config.forwardChat,
    scheduler,
    commands: commandLog,
    plans,
    telemetry,
    log: (message, extra) => log(message, extra),
    chatHistory,
    onFastTaskSubmitted: (info) => {
      companionPresence?.setStayPut(false);
      taskResume.notePlayerTask(info);
    },
    onHostIntentChanged: (reason) => {
      companionPresence?.setStayPut(reason === 'host-stop');
      taskResume.clear(reason);
    },
  });

  // Event markers must be observed before the reflex engine evaluates them.
  // ReflexEngine subscribes afterwards, so its listeners run second.
  const markerEvents = ['entityHurt', 'health', 'death', 'respawn', 'breath'] as const;
  for (const event of markerEvents) {
    bot.on(event, (...args: any[]) => {
      telemetry.mark('event:raw', {
        event,
        sessionId: (() => {
          try {
            return scheduler.sessionId();
          } catch {
            return 'unknown';
          }
        })(),
        args: args.length,
      });
    });
  }

  const reflex = new ReflexEngine({
    bot,
    scheduler,
    hostPlayer: config.hostPlayer,
    telemetry,
    log: (message, extra) => log(message, extra),
    movementAllowed: () => selfFlags.get('movementAllowed') !== false,
    combatDurationMs: 12_000,
  });

  const presenceDisabled = process.env.MC_COMPANION_PRESENCE === '0' || process.env.MC_DISABLE_REFLEX === '1';
  companionPresence = new CompanionPresence({
    bot,
    scheduler,
    hostTracker,
    hostPlayer: config.hostPlayer,
    enabled: !presenceDisabled,
    log: (message, extra) => debug(message, extra),
  });

  // New owner sessions on death/respawn/disconnect: old writes must be rejected
  // and actions must not be resumed automatically after a reconnect.
  bot.on('death', () => {
    try {
      // Snapshot death coordinates & carried items before respawn clears inventory
      // so WorldMemory v3 can track corpse recovery within the 5-min despawn window.
      try {
        const snap = observation();
        const pos = snap?.bot?.position;
        if (pos && Number.isFinite(pos.x) && Number.isFinite(pos.y) && Number.isFinite(pos.z)) {
          const itemMap = new Map<string, number>();
          for (const st of snap.inventory ?? []) {
            if (st?.name && st.count > 0) {
              itemMap.set(st.name, (itemMap.get(st.name) ?? 0) + st.count);
            }
          }
          for (const eqName of Object.values(snap.equipment ?? {})) {
            if (typeof eqName === 'string' && eqName.length > 0 && !itemMap.has(eqName)) {
              itemMap.set(eqName, 1);
            }
          }
          const items = Array.from(itemMap.entries())
            .map(([name, count]) => ({ name, count }))
            .sort((a, b) => b.count - a.count)
            .slice(0, 16);
          hostTracker.noteCoopMilestone(
            'bot_died',
            `Companion died at (${Math.round(pos.x)}, ${Math.round(pos.y)}, ${Math.round(pos.z)})`,
            {
              position: { x: pos.x, y: pos.y, z: pos.z },
              dimension: snap.bot.dimension ?? 'overworld',
              items,
              diedAt: Date.now() / 1000,
            },
          );
        }
      } catch {
        // Best-effort death snapshot; never block session rotation.
      }
      taskResume.clear('death');
      const sessionId = scheduler.beginSession('death');
      log('session rotated on death', { sessionId });
    } catch (err) {
      warn('session rotation failed', { error: err instanceof Error ? err.message : String(err) });
    }
  });
  bot.on('respawn', () => {
    try {
      taskResume.clear('respawn');
      const sessionId = scheduler.beginSession('respawn');
      log('session rotated on respawn', { sessionId });
      // After respawning, safely clear a previous STOP_TIMEOUT fault once all
      // in-flight native runs have settled so the companion does not stay deadlocked.
      if (scheduler.state().state === 'fault') {
        const cleared = scheduler.clearFault('auto-clear-on-respawn');
        log('respawn fault recovery attempt', { ok: cleared.ok, reasons: cleared.reasons });
      }
    } catch (err) {
      warn('session rotation failed', { error: err instanceof Error ? err.message : String(err) });
    }
  });

  // Give concise chat feedback for fast-path player tasks (handledByRule=true)
  // that bypass the planner (e.g. "砍4个木头", "过来"), so the player always knows
  // when a JEV/rule fast-path action finished or failed.
  scheduler.onTaskEnd((result) => {
    decisionTrace.record({
      kind: 'task_end',
      sessionId: scheduler.sessionId(),
      intentRevision: scheduler.intentRevision(),
      decision: {
        taskId: result.taskId,
        skillId: result.skillId,
        ...(result.planId ? { planId: result.planId } : {}),
      },
      outcome: outcomeFromTaskResult(result),
    });
    const WORLD_MEMORY_SKILLS = new Set(['sleep', 'chest', 'build_shelter', 'smelt', 'pickup_items']);
    if (result.status === 'success' && WORLD_MEMORY_SKILLS.has(result.skillId)) {
      const syncData: Record<string, unknown> = { ...(result.data ?? {}) };
      if (result.skillId === 'pickup_items' && !syncData.position) {
        const pos = (bot as any).entity?.position;
        if (pos && Number.isFinite(pos.x) && Number.isFinite(pos.y) && Number.isFinite(pos.z)) {
          syncData.position = { x: pos.x, y: pos.y, z: pos.z };
        }
      }
      hostTracker.noteCoopMilestone(
        'world_memory_sync',
        `${result.skillId} updated world memory`,
        { taskId: result.taskId, skillId: result.skillId, data: syncData },
      );
    }
    if (result.planId && result.status === 'success') {
      hostTracker.noteCoopMilestone(
        `task_${result.status}`,
        `${result.skillId} ${result.status}`,
        { taskId: result.taskId, skillId: result.skillId, status: result.status },
      );
    }
    const isChatOrResume = result.taskId.startsWith('chat-') || result.taskId.startsWith('resume-');
    const isProactiveHostReq = result.taskId.startsWith('pro-req-');
    if (!isChatOrResume && !isProactiveHostReq) return;
    if (result.skillId === 'follow') return; // continuous until stopped
    try {
      const lang = langTracker.current();
      if (isChatOrResume && result.status === 'success') {
        const okMsg = fastTaskSuccessMessage(result.skillId, lang, result.data, result.metrics);
        if (okMsg) bot.chat(okMsg);
      } else if (result.status === 'failed' || result.status === 'timeout') {
        bot.chat(fastTaskFailureMessage(result.skillId, result.reason, lang));
      }
    } catch {
      // ignore chat errors on shutdown/disconnect
    }
  });

  const intentJudge = config.intentJudge;
  const handlePlayerMessage = (
    username: string,
    message: string,
    source: 'chat' | 'voice' = 'chat',
  ): void => {
    const self = username === bot.username;
    if (!self && username === config.hostPlayer) {
      langTracker.observe(message);
      hostTracker.recordAction('chat', message.slice(0, 40));
      // 0ms body-first acknowledgment while idle so the bot looks attentively at the player.
      companionPresence?.onHostChat();
    }
    const route = (verdictRoute: IntentRoute | null): void => {
      try {
        // When the trusted host gives a fresh command while the scheduler is
        // faulted, attempt safe fault recovery first (only succeeds if the old
        // native action has truly settled and the body is idle).
        if (!self && username === config.hostPlayer && scheduler.state().state === 'fault') {
          const cleared = scheduler.clearFault('host-command-recovery');
          log('host chat fault recovery attempt', { ok: cleared.ok, reasons: cleared.reasons });
        }
        const routed = chatRouter.handle(username, message, { self, route: verdictRoute });
        if (!self && username === config.hostPlayer) {
          decisionTrace.record({
            kind: 'chat_route',
            sessionId: scheduler.sessionId(),
            intentRevision: scheduler.intentRevision(),
            text: message,
            router: verdictRoute ? 'jev' : routed.rule ?? 'planner',
            state: compactObservationForTrace(observation()),
            decision: {
              kind: routed.kind ?? null,
              rule: routed.rule ?? null,
              taskId: routed.taskId ?? null,
              commandId: routed.commandId ?? null,
              source,
            },
          });
        }
        if (
          !self &&
          username === config.hostPlayer &&
          routed.rule?.endsWith('-rejected') &&
          scheduler.state().state === 'fault'
        ) {
          try {
            bot.chat(faultBusyMessage(langTracker.current()));
          } catch {}
        }
      } catch (err) {
        warn('chat routing failed', { error: err instanceof Error ? err.message : String(err) });
      }
    };
    // Routing order: exact deterministic fast rule (stop / exact come / exact
    // follow / exact collect / pure read-only query) -> JEV -> LLM Planner.
    // Anything not matched by an exact rule goes through JEV first instead of
    // piling up brittle regex patterns.
    const isEmergencyStop = /^(停|stop)[!！。.\s]*$/i.test(message.trim());
    const bypassJudge = intentJudge?.routeAll
      ? isEmergencyStop
      : canHandleByExactFastRule(message);
    if (!intentJudge || self || username !== config.hostPlayer || bypassJudge) {
      route(null);
      return;
    }
    const startedAt = Date.now();
    void classifyIntent(message, {
      url: intentJudge.url,
      model: intentJudge.model,
      timeoutMs: intentJudge.timeoutMs,
      threshold: intentJudge.threshold,
    })
      .then((verdict) => {
        log('intent judge verdict', {
          text: message,
          source,
          route: verdict?.route ?? null,
          confidence: verdict ? Number(verdict.confidence.toFixed(3)) : null,
          latencyMs: Date.now() - startedAt,
        });
        route(verdict?.route ?? null);
      })
      .catch(() => route(null));
  };

  bot.on('chat', (username: string, message: string, ...rest: any[]) => {
    if (typeof username !== 'string' || typeof message !== 'string') return;
    const translate = typeof rest[0] === 'string' ? rest[0] : undefined;
    if (!isPlayerChatTranslate(translate, rest[1])) {
      // System/whisper chat is context, not a trusted command route.
      chatHistory.push(username, message);
      return;
    }
    handlePlayerMessage(username, message, 'chat');
  });

  const bridge = createPlannerBridge({
    host: config.bridge.host,
    port: config.bridge.port,
    scheduler,
    plans,
    commands: commandLog,
    observation,
    skills: () => [...SKILLS],
    say: async (text: string) => {
      try {
        bot.chat(text);
        return { ok: true };
      } catch (err) {
        return { ok: false, code: 'say_failed', reasons: [err instanceof Error ? err.message : String(err)] };
      }
    },
    voiceInput: ({ text, sender, echoToChat }) => {
      const effectiveSender = sender || config.hostPlayer;
      log('voice input received', { sender: effectiveSender, text });
      if (echoToChat) {
        try {
          rawBotChat(`[${effectiveSender} 🎤] ${text}`);
        } catch {
          // ignore chat errors on disconnect
        }
      }
      handlePlayerMessage(effectiveSender, text, 'voice');
      return {
        ok: true,
        sender: effectiveSender,
        text,
        lang: langTracker.current(),
      };
    },
    botReplies: (after, limit = 20) => {
      const replies = botReplyRing.filter((entry) => entry.seq > after).slice(0, limit);
      const nextCursor = replies.length > 0 ? replies[replies.length - 1]!.seq : Math.max(after, botReplySeq);
      return { replies, nextCursor };
    },
    metrics,
    telemetry,
    ledger: scheduler.results,
    faults: () => scheduler.state().faults,
    skillContext,
    hostPlayer: config.hostPlayer,
    signals: (after, limit) => hostTracker.signalsAfter(after, limit),
    log: (message, extra) => log(message, extra),
  });

  const bound = await bridge.listen();
  hostTracker.start();
  if (!presenceDisabled) {
    companionPresence.start();
  }
  // Test-only seam for isolated skill acceptance: reflexes legitimately preempt
  // close-range hostile combat at priority 0, which would make a deterministic
  // attack_mob plan report `preempted`. Production runs never set this.
  const reflexDisabled = process.env.MC_DISABLE_REFLEX === '1';
  if (reflexDisabled) {
    warn('reflex engine disabled by MC_DISABLE_REFLEX=1 (test-only seam)');
  } else {
    reflex.start();
  }
  log('executor listening', {
    url: bound.url,
    sessionId: scheduler.sessionId(),
    skills: SKILLS.length,
    reflex: !reflexDisabled,
    presence: !presenceDisabled,
  });

  // Safe background fault recovery: once a STOP_TIMEOUT's late native run has
  // genuinely settled and the body is confirmed idle, clear the fault so
  // selfPreservation and host commands are never permanently deadlocked.
  const faultRecoveryTimer = setInterval(() => {
    if (shuttingDown) return;
    if (scheduler.state().state !== 'fault') return;
    const cleared = scheduler.clearFault('auto-clear-once-settled');
    if (cleared.ok) {
      log('scheduler fault auto-recovered once body settled');
    }
  }, 1500);
  faultRecoveryTimer.unref?.();

  const shutdown = async (signal: string): Promise<void> => {
    if (shuttingDown) return;
    shuttingDown = true;
    clearInterval(faultRecoveryTimer);
    log('executor shutting down', { signal });
    taskResume.stop();
    companionPresence?.stop();
    hostTracker.stop();
    reflex.stop();
    try {
      await bridge.close();
    } catch (err) {
      warn('bridge close failed', { error: err instanceof Error ? err.message : String(err) });
    }
    try {
      scheduler.cancel({ reason: `shutdown:${signal}` });
    } catch (err) {
      warn('scheduler cancel failed', { error: err instanceof Error ? err.message : String(err) });
    }
    try {
      nvnCombat?.close();
    } catch {
      // ignore
    }
    try {
      bot.quit(signal);
    } catch {
      // ignore
    }
  };

  return { bot, scheduler, chatRouter, reflex, bridge, shutdown };
}

const modulePath = fileURLToPath(import.meta.url);
const invokedPath = process.argv[1] ? resolve(process.argv[1]) : '';
if (invokedPath === modulePath) {
  void (async () => {
    try {
      const runtime = await startExecutor();
      const stop = (signal: string): void => {
        void runtime.shutdown(signal).then(() => process.exit(0));
      };
      process.once('SIGINT', () => stop('SIGINT'));
      process.once('SIGTERM', () => stop('SIGTERM'));
    } catch (err) {
      if (err instanceof ConfigError) {
        console.error(JSON.stringify({ ts: new Date().toISOString(), level: 'error', message: 'configuration invalid', problems: err.problems }));
      } else {
        console.error(
          JSON.stringify({
            ts: new Date().toISOString(),
            level: 'error',
            message: 'executor failed to start',
            error: err instanceof Error ? err.message : String(err),
          }),
        );
      }
      process.exit(1);
    }
  })();
}
