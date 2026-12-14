/**
 * Trusted chat routing (AGENT_REPRODUCTION_SPEC.md section 5.3).
 *
 * Only a whole chat line from `HOST_PLAYER`, with `forwardChat` enabled, can
 * authorise body work. Every other speaker may be recorded as context but is
 * never written to the trusted command log.
 *
 * The route result distinguishes:
 *  - fast rule paths that submit a task directly (`stop`, `go_to_host`,
 *    `follow`, `collect_blocks`);
 *  - control sentences that must go to the planner (compound sentences are NOT
 *    truncated to a fast path; the whole sentence is logged);
 *  - read-only `query` commands that never bump the intent revision and never
 *    cancel the running task.
 *
 * Intent rules: host control commands and stops bump `intentRevision` before
 * the command is logged, so a plan accepted under the old intent cannot keep
 * running. A stop additionally cancels the plan and the current task via the
 * scheduler (`reason: 'host-stop'`), after the intent bump.
 */
import type {
  CancelOutcome,
  ChatLine,
  CommandKind,
  Priority,
  SchedulerPort,
  SubmitOutcome,
  TaskSubmission,
  TelemetrySink,
} from '../core/types.js';
import { PRIORITY } from '../core/types.js';
import { canonicalBlockName, stripNamespace } from '../skills/params.js';
import type { ChatHistory } from './observation.js';
import type { IntentRoute } from './intentJudge.js';

/** Structural slice of `core/commands.ts` (the real CommandLog satisfies it). */
export interface CommandSink {
  append(input: {
    kind: CommandKind;
    text: string;
    from: string;
    sessionId: string;
    intentRevision: number;
    handledByRule?: boolean;
  }): { id: number };
}

/** Structural slice of `core/plans.ts` needed to cancel a whole plan. */
export interface PlanCanceller {
  cancel(planId: string, reason?: string): { ok: boolean; reasons: string[] };
}

export interface ChatRouterDeps {
  hostPlayer: string;
  forwardChat: boolean;
  scheduler: SchedulerPort;
  commands: CommandSink;
  plans?: PlanCanceller;
  telemetry?: TelemetrySink;
  log?: (message: string, extra?: Record<string, unknown>) => void;
  chatHistory?: ChatHistory;
  now?: () => number;
  /** Notified whenever a host fast-path task is accepted by the scheduler. */
  onFastTaskSubmitted?: (info: {
    taskId: string;
    skillId: string;
    params: Record<string, unknown>;
    sessionId: string;
    intentRevision: number;
  }) => void;
  /** Notified whenever the host stops or starts a new non-fast control intent. */
  onHostIntentChanged?: (reason: string) => void;
}

/** Translations that mean "a player typed this line" (spec 5.3 trust boundary).
 *
 * 1.21.6 through mineflayer 4.39 passes the vanilla key "<%s> %s" as the
 * translate argument instead of "chat.type.text"; both forms must be accepted or
 * every real player message is mistaken for system chat and dropped.
 */
export const PLAYER_CHAT_TRANSLATES: ReadonlySet<string> = new Set([
  'chat.type.text',
  'chat.type.announcement',
  '<%s> %s',
]);

export function isPlayerChatTranslate(translate: unknown, jsonMsg?: unknown): boolean {
  const fromJson = (jsonMsg as { json?: { translate?: unknown } } | undefined)?.json?.translate;
  const value = typeof translate === 'string' ? translate : fromJson;
  if (typeof value !== 'string') return true;
  return PLAYER_CHAT_TRANSLATES.has(value);
}

export interface ChatRouteResult {
  handled: boolean;
  trusted: boolean;
  kind?: CommandKind;
  rule?: string;
  commandId?: number;
  taskId?: string;
  intentRevision?: number;
}

/** Whole-sentence stop words (after punctuation normalization). */
const STOP_WORDS = new Set([
  '停',
  '停下',
  '停一下',
  '停一停',
  '停止',
  '别跟了',
  '站住',
  '待命',
  '别乱跑',
  '不要乱跑',
  '别动',
  'stop',
  'stay',
  'halt',
  'wait',
  'freeze',
  'hold on',
  'stop following',
  'dont follow',
  "don't follow",
]);

const COME_PATTERNS = [
  /^过来$/,
  /^过来吧$/,
  /^过来一下$/,
  /^来一下$/,
  /^快点过来$/,
  /^回来$/,
  /^快回来$/,
  /^回来吧$/,
  /^到这来$/,
  /^到这边来$/,
  /^到这里来$/,
  /^到我这来$/,
  /^到我这边来$/,
  /^到我这里来$/,
  /^到我这儿来$/,
  /^来我这$/,
  /^来我这边$/,
  /^来我这里$/,
  /^到我身边来?$/,
  /^come$/i,
  /^come here$/i,
  /^come over$/i,
  /^come back$/i,
  /^come to me$/i,
  /^over here$/i,
];

/** Pure mode toggles and refusal acks stay read-only (`query`) so they never bump intent.
 *  Affirmative execution cues ("好/好的/行/去吧/ok/yes") route to `control` so that:
 *  - if a pending proposal exists, Coordinator executes it via coop shortcut;
 *  - if no pending proposal exists, Planner uses multi-turn conversation history to act on what the bot just offered. */
const COOP_ACK_PATTERNS = [
  /^(nope|nah|no|never mind|nevermind|no thanks|all good)$/i,
  /^(quiet|be quiet|quiet mode|silent mode|lively mode|chatty mode|talk again)$/i,
  /^(算了|算了吧|不用|不用了|先不用|先不用了|不需要|先别|先别去|别去|不了|不用管|我自己来)$/,
  /^(先?安静点|安静一下|先?别说话|少说点|少说话|闭嘴|别吵|听令模式|活泼点|恢复活泼|可以说话了|搭子模式|朋友模式)$/,
];

const FOLLOW_PATTERNS = [
  /^跟着我$/,
  /^跟着我走$/,
  /^跟随我$/,
  /^跟我$/,
  /^跟我来$/,
  /^跟我走$/,
  /^跟上我?$/,
  /^follow me$/i,
  /^follow$/i,
  /^come with me$/i,
  /^stay with me$/i,
];

const GREETING_PATTERNS = [
  /^(你好|您好|嗨|哈喽|早上好|早安|晚上好|晚安|在吗|在么|在不在|人呢|有人吗|hi|hello|hey|good morning|good night|yo|sup)(呀|啊|哦|哈)?$/i,
];

const STATUS_QUERY_PATTERN =
  /(状态|怎么样|血量|生命值|生命|饱食|饥饿|氧气|坐标|位置|在哪|在哪里|\bstatus\b|\bhealth\b|where are you|how are you)/i;
const INVENTORY_QUERY_PATTERN = /(背包|库存|物品|有什么|有多少|带着什么|\binventory\b|what do you have|\bitems?\b)/i;

/** Verbs that mean "do something to the body" (used to detect compound asks & polite requests). */
const ACTION_VERB_PATTERN =
  /(采集|采|挖掘|挖|收集|砍|撸|打掉|杀掉|攻击|战斗|合成|制作|打造|打一套|做一套|做|造|放置|放下|给|扔|丢|装备|穿上|跟随|跟着|过来|停止|停下|建造|盖|保护|吃|喝|种|收|烧|烤|取|拿|掏|起床|睡|查看|检查|补|凑|collect|mine|gather|chop|dig|craft|make|place|give|drop|equip|follow|come|stop|build|eat|attack|kill|smelt|cook|wake|open|grab|fetch|take|put|store)/gi;

/** Host questions are answered, not executed ("这些够做个工作台吗？", "do you have iron?"). */
const QUESTION_PATTERN =
  /(吗|呢|？|\?|什么|多少|哪[里儿个些]|够不够|够吗|能不能|可不可以|要不要|怎么|如何|建议|先做|该做|做什么好|^(?:what|where|how|why|who|when|which|do you|did you|have you|is there|are there)\b)/i;
const IMPERATIVE_PREFIX = /^(帮我|帮忙|请|麻烦|给我|去|把|能不能帮我|能不能给我|可以帮我|可以给我|能帮我|能给我|可不可以帮我|可不可以给我|please\s+|can you\s+|could you\s+|would you\s+)/i;
/** Polite request cues that turn a question-shaped sentence with an action verb into a control request
 *  (e.g. "炉子里有铁，能不能给我做一套铁装备?", "能够起床吗?该起床了"). */
const POLITE_ACTION_REQUEST_PATTERN =
  /(?:能不能|可不可以|可以不|能否|能够|帮我|帮忙|麻烦|给我|请|can you|could you|would you|please)/i;
/** Pure informational / feasibility questions that stay read-only even when they mention an action verb
 *  (e.g. "这些够做个工作台吗?", "做石剑还缺什么材料?", "铁胸甲怎么合成?"). */
const PURE_INFO_QUESTION_PATTERN =
  /(够不够|够做|够吗|能做什么|有什么|有多少|有几[个把块件]|在哪里|在哪|怎么做|怎么合|怎么搞|需要什么|缺什么|差什么|什么配方|what do you|how do you|how many|is there|do you have|are there|enough to)/i;

const COMPOUND_CONNECTOR_PATTERN = /(然后|接着|之后|并且|顺便|同时|再去|再帮|再给|然后再|and then|\bthen\b|\band\b)/i;

const ZH_DIGITS: Record<string, number> = {
  零: 0,
  一: 1,
  二: 2,
  两: 2,
  三: 3,
  四: 4,
  五: 5,
  六: 6,
  七: 7,
  八: 8,
  九: 9,
};

/** Chinese block/item synonyms used by the collect fast path. */
const BLOCK_SYNONYMS: Record<string, string> = {
  橡木原木: 'oak_log',
  橡木: 'oak_log',
  原木: 'oak_log',
  木头: 'oak_log',
  白桦原木: 'birch_log',
  白桦: 'birch_log',
  云杉原木: 'spruce_log',
  云杉: 'spruce_log',
  丛林原木: 'jungle_log',
  丛林: 'jungle_log',
  金合欢原木: 'acacia_log',
  金合欢: 'acacia_log',
  深色橡木原木: 'dark_oak_log',
  深色橡木: 'dark_oak_log',
  樱花原木: 'cherry_log',
  红树林原木: 'mangrove_log',
  竹块: 'bamboo_block',
  铁矿石: 'iron_ore',
  深层铁矿石: 'deepslate_iron_ore',
  煤矿石: 'coal_ore',
  煤炭: 'coal_ore',
  金矿石: 'gold_ore',
  铜矿石: 'copper_ore',
  钻石矿石: 'diamond_ore',
  钻石: 'diamond_ore',
  红石矿石: 'redstone_ore',
  青金石矿石: 'lapis_ore',
  绿宝石矿石: 'emerald_ore',
  下界石英矿石: 'nether_quartz_ore',
  远古残骸: 'ancient_debris',
  石头: 'stone',
  圆石: 'cobblestone',
  泥土: 'dirt',
  沙子: 'sand',
  草方块: 'grass_block',
  橡木木板: 'oak_planks',
  木板: 'oak_planks',
  小麦: 'wheat',
  甘蔗: 'sugar_cane',
  南瓜: 'pumpkin',
  西瓜: 'melon',
  黑曜石: 'obsidian',
  // English natural aliases for collect fast path
  wood: 'oak_log',
  log: 'oak_log',
  logs: 'oak_log',
  tree: 'oak_log',
  trees: 'oak_log',
  oak: 'oak_log',
  birch: 'birch_log',
  spruce: 'spruce_log',
  jungle: 'jungle_log',
  acacia: 'acacia_log',
  cherry: 'cherry_log',
  iron: 'iron_ore',
  coal: 'coal_ore',
  gold: 'gold_ore',
  copper: 'copper_ore',
  diamond: 'diamond_ore',
  diamonds: 'diamond_ore',
  lapis: 'lapis_ore',
  redstone: 'redstone_ore',
  emerald: 'emerald_ore',
  cobble: 'cobblestone',
  stones: 'stone',
  planks: 'oak_planks',
};

/** Strips trailing politeness/punctuation so whole-sentence rules are exact. */
function normalizeSentence(message: string): string {
  return message
    .trim()
    .replace(/[\s]+/g, ' ')
    .replace(/[!！。.,，~～?？、;；]+$/g, '')
    .trim();
}

export function parseChineseInteger(raw: string): number | null {
  const text = raw.trim();
  if (/^\d+$/.test(text)) {
    const value = Number(text);
    return Number.isSafeInteger(value) ? value : null;
  }
  if (!/^[零一二两三四五六七八九十百]+$/.test(text)) return null;
  let total = 0;
  let current = 0;
  for (const ch of text) {
    if (ch in ZH_DIGITS) {
      current = ZH_DIGITS[ch] ?? 0;
    } else if (ch === '十') {
      total += (current === 0 ? 1 : current) * 10;
      current = 0;
    } else if (ch === '百') {
      total += (current === 0 ? 1 : current) * 100;
      current = 0;
    } else {
      return null;
    }
  }
  return total + current;
}

function countActionVerbs(message: string): number {
  const matches = message.match(ACTION_VERB_PATTERN);
  return matches ? matches.length : 0;
}

function isCompoundSentence(message: string): boolean {
  const verbs = countActionVerbs(message);
  if (verbs < 2) return false;
  if (COMPOUND_CONNECTOR_PATTERN.test(message)) return true;
  // Two action verbs separated by punctuation is still a compound request.
  return /[，,；;]/.test(message);
}

interface CollectBinding {
  block: string;
  count: number;
}

const ZH_COLLECT_PATTERN =
  /^(?:请|帮我|帮忙|去|快点|给我|快)?\s*(?:采集|采|挖掘|挖|收集|砍|打)\s*([0-9]+|[零一二两三四五六七八九十百]+)?\s*个?\s*([\u4e00-\u9fa5]+)\s*$/;
const EN_COLLECT_PATTERN =
  /^(?:please\s+)?(?:collect|mine|gather|chop|dig)\s+(\d+)?\s*(?:some\s+)?([a-z0-9_]+(?:\s+[a-z0-9_]+)?)\s*$/i;

/** Binds a complete collect sentence to `{block, count}`; count defaults to 16. */
export function parseCollectSentence(message: string): CollectBinding | null {
  const text = normalizeSentence(message);
  const zh = ZH_COLLECT_PATTERN.exec(text);
  const en = zh ? null : EN_COLLECT_PATTERN.exec(text);
  const rawCount = zh ? zh[1] : en ? en[1] : undefined;
  const rawName = zh ? zh[2] : en ? en[2] : undefined;
  if (!rawName) return null;
  let count = 16; // chat shortcut default; the skill default is count=1.
  if (rawCount != null && rawCount.length > 0) {
    const parsed = parseChineseInteger(rawCount);
    if (parsed == null || parsed < 1 || parsed > 256) return null;
    count = parsed;
  }
  const normalizedEn = rawName.toLowerCase().replace(/\s+/g, '_');
  const singularEn = normalizedEn.endsWith('s') && normalizedEn.length > 3 ? normalizedEn.slice(0, -1) : normalizedEn;
  const synonym = BLOCK_SYNONYMS[rawName] ?? BLOCK_SYNONYMS[normalizedEn] ?? BLOCK_SYNONYMS[singularEn];
  const candidate = synonym ?? stripNamespace(normalizedEn);
  const block = canonicalBlockName(candidate) ?? canonicalBlockName(stripNamespace(singularEn));
  if (!block) return null;
  return { block, count };
}

/** Collect tasks use the documented chat defaults (count 16, radius 48). */
export const CHAT_COLLECT_RADIUS = 48;
export const CHAT_FOLLOW_DISTANCE = 3;

/** Natural-language stop phrasings ("先不要跟着我" / "stop following me" must stop, not chat). */
const STOP_PATTERN = /(不要|别|不用|别再)(跟着|跟了|跟我)|停止跟随|取消跟随|\b(?:stop|don't|dont)\s+following(?:\s+me)?\b/i;

/** Verbs that ask the bot to do something; such lines skip the routing judge. */
const DO_PATTERN =
  /(做|制作|合成|弄|搞|放|放置|给|扔|丢|装备|穿上|挖|砍|采|打|杀|建|造|跟随|跟着|过来|拿|collect|mine|gather|chop|dig|craft|place|give|drop|equip|follow|come|build|eat|attack|kill)/;

/**
 * True when the line is already unambiguous enough to skip the routing judge.
 *
 * Action-like lines go straight to the regex router (which forwards simple
 * actions to the planner and its single quick-action judge); questions and
 * small talk still ask the judge first.
 */
export function looksLikeActionCommand(message: unknown): boolean {
  const sentence = normalizeSentence(typeof message === 'string' ? message : '');
  if (!sentence) return false;
  const lowered = sentence.toLowerCase();
  if (isStopSentence(sentence)) return true;
  const isQuestion = QUESTION_PATTERN.test(lowered) && !IMPERATIVE_PREFIX.test(lowered);
  if (isQuestion) return false;
  return DO_PATTERN.test(sentence);
}

/** Read-only asks (greeting/status/inventory) need no judge: the regex is exact. */
export function looksLikeReadOnlyQuery(message: unknown): boolean {
  const sentence = normalizeSentence(typeof message === 'string' ? message : '');
  if (!sentence) return false;
  if (countActionVerbs(sentence) > 0) return false;
  const lowered = sentence.toLowerCase();
  return (
    GREETING_PATTERNS.some((re) => re.test(lowered)) ||
    COOP_ACK_PATTERNS.some((re) => re.test(lowered)) ||
    STATUS_QUERY_PATTERN.test(sentence) ||
    INVENTORY_QUERY_PATTERN.test(sentence)
  );
}

/**
 * True ONLY when a host line is completely and unambiguously handled by a
 * deterministic fast rule (stop, exact come/follow/collect, or pure read-only
 * greeting/status/inventory). Everything else should go through JEV first and
 * then fall back to the LLM planner/dialogue.
 */
export function canHandleByExactFastRule(message: unknown): boolean {
  const sentence = normalizeSentence(typeof message === 'string' ? message : '');
  if (!sentence) return false;
  if (isStopSentence(sentence)) return true;
  if (looksLikeReadOnlyQuery(sentence)) return true;
  const lowered = sentence.toLowerCase();
  const isQuestion = QUESTION_PATTERN.test(lowered) && !IMPERATIVE_PREFIX.test(lowered);
  if (isQuestion || isCompoundSentence(sentence)) return false;
  if (COME_PATTERNS.some((re) => re.test(lowered))) return true;
  if (FOLLOW_PATTERNS.some((re) => re.test(lowered))) return true;
  return parseCollectSentence(sentence) !== null;
}

/** True when a line asks the bot to stop (never waits for the judge). */
export function isStopSentence(message: unknown): boolean {
  const sentence = normalizeSentence(typeof message === 'string' ? message : '').toLowerCase();
  if (sentence.length === 0) return false;
  return STOP_WORDS.has(sentence) || STOP_PATTERN.test(sentence);
}

export class ChatRouter {
  private readonly deps: ChatRouterDeps;
  private taskSeq = 0;

  constructor(deps: ChatRouterDeps) {
    this.deps = deps;
  }

  handle(
    username: string,
    message: string,
    opts?: { self?: boolean; route?: IntentRoute | null },
  ): ChatRouteResult {
    const text = typeof message === 'string' ? message : '';
    const from = typeof username === 'string' ? username : '';

    // Every chat line may become context (including untrusted speakers), but
    // only the trusted host path below can write the command log.
    if (this.deps.chatHistory && text.trim().length > 0) {
      this.deps.chatHistory.push(from, text, this.now());
    }
    if (opts?.self) return { handled: false, trusted: false };
    if (!this.deps.forwardChat) return { handled: false, trusted: false };
    if (!from || from !== this.deps.hostPlayer) return { handled: false, trusted: false };

    const sentence = normalizeSentence(text);
    if (sentence.length === 0) return { handled: false, trusted: true };
    const lowered = sentence.toLowerCase();

    if (isStopSentence(sentence)) return this.routeStop(text, from, sentence);

    const route = opts?.route ?? null;
    if (route) {
      // The typed judge routed this line at the top layer; the regex router is
      // only the fallback when the judge is disabled, slow or unsure.
      switch (route) {
        case 'stop':
          return this.routeStop(text, from, sentence);
        case 'follow':
          return this.routeFastTask(
            text,
            from,
            'follow',
            { distance: CHAT_FOLLOW_DISTANCE },
            'judge:follow',
          );
        case 'come':
          return this.routeFastTask(text, from, 'go_to_host', { range: 2 }, 'judge:come');
        case 'collect': {
          const collect = parseCollectSentence(sentence);
          if (collect) {
            return this.routeFastTask(
              text,
              from,
              'collect_blocks',
              { block: collect.block, count: collect.count, radius: CHAT_COLLECT_RADIUS },
              'judge:collect',
            );
          }
          return this.routeControl(text, from, 'judge:collect-fallback');
        }
        case 'query':
        case 'chat':
          return this.routeQuery(text, from, `judge:${route}`);
        case 'control':
          return this.routeControl(text, from, 'judge:control');
      }
    }

    const hasAction = countActionVerbs(sentence) > 0;
    const isPoliteActionRequest =
      hasAction &&
      !PURE_INFO_QUESTION_PATTERN.test(lowered) &&
      (IMPERATIVE_PREFIX.test(lowered) || POLITE_ACTION_REQUEST_PATTERN.test(lowered));
    const isQuestion = QUESTION_PATTERN.test(lowered) && !isPoliteActionRequest;
    if (isQuestion) {
      // A question is read-only: answer it, never turn it into body work.
      return this.routeQuery(text, from, 'question');
    }
    const isGreeting = GREETING_PATTERNS.some((re) => re.test(lowered));
    const isCoopAck = COOP_ACK_PATTERNS.some((re) => re.test(lowered));
    const isStatusQuery = STATUS_QUERY_PATTERN.test(sentence);
    const isInventoryQuery = INVENTORY_QUERY_PATTERN.test(sentence);
    if (isCoopAck) {
      return this.routeQuery(text, from, 'coop_ack');
    }
    if (!hasAction && (isGreeting || isStatusQuery || isInventoryQuery)) {
      return this.routeQuery(text, from, isGreeting ? 'greeting' : isStatusQuery ? 'status' : 'inventory');
    }
    // A greeting/query that *also* contains an action verb is a control request
    // ("你好，帮我采点木头") and goes through the planner below.

    if (isCompoundSentence(sentence)) {
      // Never truncate a compound request to a single fast-path action.
      return this.routeControl(text, from, 'planner');
    }

    if (COME_PATTERNS.some((re) => re.test(lowered))) {
      return this.routeFastTask(text, from, 'go_to_host', { range: 2 }, 'go_to_host');
    }
    if (FOLLOW_PATTERNS.some((re) => re.test(lowered))) {
      return this.routeFastTask(text, from, 'follow', { distance: CHAT_FOLLOW_DISTANCE }, 'follow');
    }
    const collect = parseCollectSentence(sentence);
    if (collect) {
      return this.routeFastTask(
        text,
        from,
        'collect_blocks',
        { block: collect.block, count: collect.count, radius: CHAT_COLLECT_RADIUS },
        'collect_blocks',
      );
    }
    // Unrecognised trusted control sentence: bump intent first so the previous
    // plan cannot keep running, then let the planner interpret the whole text.
    return this.routeControl(text, from, 'planner');
  }

  private routeStop(text: string, from: string, sentence: string): ChatRouteResult {
    const revision = this.deps.scheduler.beginIntent('host-stop', 'stop');
    this.deps.onHostIntentChanged?.('host-stop');
    const sessionId = this.safeSessionId();
    let cancel: CancelOutcome | null = null;
    let planId: string | undefined;
    try {
      const state = this.deps.scheduler.state();
      planId = state?.current?.planId;
    } catch (err) {
      this.log('chat stop: scheduler state unreadable', { error: this.errorText(err) });
    }
    try {
      if (planId && this.deps.plans) {
        const planOutcome = this.deps.plans.cancel(planId, 'host-stop');
        if (!planOutcome.ok) this.log('chat stop: plan cancel rejected', { planId, reasons: planOutcome.reasons });
      }
      cancel = planId
        ? this.deps.scheduler.cancel({ planId, reason: 'host-stop', sessionId, intentRevision: revision })
        : this.deps.scheduler.cancel({ reason: 'host-stop', sessionId, intentRevision: revision });
    } catch (err) {
      this.log('chat stop: scheduler cancel failed', { error: this.errorText(err) });
    }
    const command = this.appendCommand('control', text, from, revision, true);
    this.deps.telemetry?.mark('chat:stop', {
      text: sentence,
      planId: planId ?? null,
      cancelled: cancel?.cancelled ?? [],
      intentRevision: revision,
    });
    if (cancel && !cancel.ok) this.log('chat stop: cancel not confirmed', { reasons: cancel.reasons, stale: cancel.stale });
    return {
      handled: true,
      trusted: true,
      kind: 'control',
      rule: 'stop',
      commandId: command?.id,
      intentRevision: revision,
    };
  }

  private routeQuery(text: string, from: string, rule: string): ChatRouteResult {
    // Queries are read-only: no intent bump, no cancellation, no task.
    // Not "handled by a rule": Node only records the query; the planner claims
    // it and produces the read-only reply.
    const command = this.appendCommand('query', text, from, this.safeIntentRevision(), false);
    this.deps.telemetry?.mark('chat:query', { rule });
    return { handled: true, trusted: true, kind: 'query', rule, commandId: command?.id };
  }

  private cancelActiveFollow(reason: string): void {
    try {
      const current = this.deps.scheduler.state()?.current;
      if (current && current.skillId === 'follow') {
        this.deps.scheduler.cancel({
          taskId: current.taskId,
          reason,
          sessionId: this.safeSessionId(),
          intentRevision: this.safeIntentRevision(),
        });
      }
    } catch {
      // Best-effort preemption of standing follow behavior.
    }
  }

  private cancelSupersededHostTask(reason: string): void {
    try {
      const current = this.deps.scheduler.state()?.current;
      // Preempt any non-reflex work (prior player/plan/arbiter/proactive task) so
      // a fresh host fast-path command (e.g. "过来") never stalls behind an old plan.
      if (current && current.priority >= PRIORITY.Player) {
        this.deps.scheduler.cancel({
          ...(current.planId ? { planId: current.planId } : { taskId: current.taskId }),
          reason,
          sessionId: this.safeSessionId(),
          intentRevision: this.safeIntentRevision(),
        });
      }
    } catch {
      // Best-effort preemption of superseded host/plan/proactive work.
    }
  }

  private routeControl(text: string, from: string, rule: string): ChatRouteResult {
    const revision = this.deps.scheduler.beginIntent('host-control', 'command');
    this.deps.onHostIntentChanged?.('host-control');
    this.cancelActiveFollow('host-control-preempts-follow');
    const command = this.appendCommand('control', text, from, revision, false);
    this.deps.telemetry?.mark('chat:control', { rule, intentRevision: revision });
    return {
      handled: true,
      trusted: true,
      kind: 'control',
      rule,
      commandId: command?.id,
      intentRevision: revision,
    };
  }

  private routeFastTask(
    text: string,
    from: string,
    skillId: string,
    params: Record<string, unknown>,
    rule: string,
  ): ChatRouteResult {
    const revision = this.deps.scheduler.beginIntent(`host-${skillId}`, 'command');
    this.deps.onHostIntentChanged?.(`host-${skillId}`);
    this.cancelSupersededHostTask(`host-${skillId}-preempts-prior`);
    const sessionId = this.safeSessionId();
    const taskId = `chat-${skillId}-${this.now()}-${++this.taskSeq}`;
    const submission: TaskSubmission = {
      taskId,
      skillId,
      params,
      priority: PRIORITY.Player,
      origin: 'player',
      sessionId,
      intentRevision: revision,
    };
    let outcome: SubmitOutcome;
    try {
      outcome = this.deps.scheduler.submit(submission);
    } catch (err) {
      this.log('chat fast path submit threw', { skillId, error: this.errorText(err) });
      outcome = { accepted: false, status: 'unavailable', reasons: [this.errorText(err)] };
    }
    const command = this.appendCommand('control', text, from, revision, true);
    if (!outcome.accepted) {
      this.deps.telemetry?.mark('chat:task-rejected', { skillId, reasons: outcome.reasons });
      this.log('chat fast path rejected', { skillId, reasons: outcome.reasons });
      return {
        handled: true,
        trusted: true,
        kind: 'control',
        rule: `${rule}-rejected`,
        commandId: command?.id,
        intentRevision: revision,
      };
    }
    this.deps.onFastTaskSubmitted?.({
      taskId,
      skillId,
      params: { ...params },
      sessionId,
      intentRevision: revision,
    });
    this.deps.telemetry?.mark('chat:task', { skillId, taskId, rule, priority: PRIORITY.Player });
    return {
      handled: true,
      trusted: true,
      kind: 'control',
      rule,
      commandId: command?.id,
      taskId,
      intentRevision: revision,
    };
  }

  private appendCommand(
    kind: CommandKind,
    text: string,
    from: string,
    intentRevision: number,
    handledByRule: boolean,
  ): { id: number } | null {
    try {
      return this.deps.commands.append({
        kind,
        text,
        from,
        sessionId: this.safeSessionId(),
        intentRevision,
        handledByRule,
      });
    } catch (err) {
      this.log('chat: command log append failed', { error: this.errorText(err) });
      return null;
    }
  }

  private safeSessionId(): string {
    try {
      return this.deps.scheduler.sessionId();
    } catch {
      return 'unknown';
    }
  }

  private safeIntentRevision(): number {
    try {
      return this.deps.scheduler.intentRevision();
    } catch {
      return 0;
    }
  }

  private now(): number {
    return this.deps.now ? this.deps.now() : Date.now();
  }

  private log(message: string, extra?: Record<string, unknown>): void {
    this.deps.log?.(message, extra);
  }

  private errorText(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
  }
}

/** Re-exported for tests/other modules that only need the line shape. */
export type { ChatLine };
