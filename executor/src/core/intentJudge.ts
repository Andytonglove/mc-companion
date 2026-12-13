/**
 * Top-level intent routing through the self-hosted typed judge (v1/systemone).
 *
 * The regex router stays as the deterministic fallback: the judge decides which
 * of the closed route set a trusted host message belongs to, and a low-confidence
 * or failed call simply returns ``null`` so the old rules run unchanged.
 */

export type IntentRoute =
  | 'stop'
  | 'follow'
  | 'come'
  | 'collect'
  | 'query'
  | 'control'
  | 'chat';

export interface IntentVerdict {
  route: IntentRoute;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface IntentJudgeOptions {
  url: string;
  model: string;
  timeoutMs: number;
  threshold: number;
  fetchImpl?: typeof fetch;
}

export const INTENT_ROUTES: readonly IntentRoute[] = [
  'stop',
  'follow',
  'come',
  'collect',
  'query',
  'control',
  'chat',
];

const CRITERIA: Record<IntentRoute, string> = {
  stop: '让 Bot 停下或别做某个动作：停、停下、站住、别跟了、别乱跑、待命、不要动',
  follow: '让 Bot 跟随主人：跟着我、跟我来、跟上我、follow me',
  come: '让 Bot 走到主人身边：过来、到我这儿、come here',
  collect: '采集或挖掘指定数量的方块：砍 2 棵树、挖 3 个石头、collect 5 oak_log',
  query:
    '询问事实、背包、配方或材料需求（不要求立刻动手）：看看背包、你有多少木头、做石剑还缺什么材料、够不够做工作台、你在哪',
  control:
    '要求 Bot 真正动手执行动作：帮我做/合成物品、放置、装备、给主人、扔掉、攻击、建造、以及包含动作的复合请求',
  chat: '闲聊、讲笑话、表达情绪或征询建议：讲个笑话、谢谢、你觉得呢、先做什么好、无聊',
};

function baseUrl(url: string): string {
  return url.replace(/\/+$/, '');
}

function readProbabilities(value: unknown): Record<string, number> {
  const out: Record<string, number> = {};
  if (!value || typeof value !== 'object') return out;
  for (const [key, raw] of Object.entries(value as Record<string, unknown>)) {
    const number = typeof raw === 'number' ? raw : Number(raw);
    if (Number.isFinite(number)) out[key] = number;
  }
  return out;
}

/** Ask the judge for a route; ``null`` means "fall back to the regex router". */
export async function classifyIntent(
  text: string,
  options: IntentJudgeOptions,
): Promise<IntentVerdict | null> {
  const sentence = typeof text === 'string' ? text.trim() : '';
  if (!sentence) return null;
  const fetchImpl = options.fetchImpl ?? fetch;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), Math.max(50, options.timeoutMs));
  try {
    const response = await fetchImpl(`${baseUrl(options.url)}/v1/systemone`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        state: sentence,
        model: options.model,
        questions: {
          route: {
            type: 'choice',
            instructions: '把主人这句话路由到唯一最合适的处理方式，只能选一个。',
            criteria: CRITERIA,
          },
        },
      }),
      signal: controller.signal,
    });
    if (!response.ok) return null;
    const body = (await response.json()) as {
      answers?: { route?: { choice?: string; confidence?: number; probabilities?: unknown } };
    };
    const answer = body.answers?.route;
    if (!answer) return null;
    const choice = answer.choice;
    if (typeof choice !== 'string' || !(INTENT_ROUTES as readonly string[]).includes(choice)) {
      return null;
    }
    const confidence = Number(answer.confidence ?? 0);
    if (!Number.isFinite(confidence) || confidence < options.threshold) return null;
    // `stop` swallows the message and cancels tasks; require higher confidence
    // and never route questions or container/action requests to `stop`.
    if (choice === 'stop') {
      if (confidence < Math.max(options.threshold, 0.8)) return null;
      if (/[？?]$/.test(sentence) || /(箱|储箱|拿|取|看|查|包|给|做|挖|砍)/.test(sentence)) {
        return null;
      }
    }
    return {
      route: choice as IntentRoute,
      confidence,
      probabilities: readProbabilities(answer.probabilities),
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}
