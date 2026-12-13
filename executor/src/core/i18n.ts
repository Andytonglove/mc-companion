/**
 * Lightweight bilingual i18n (`zh` / `en`) with automatic language tracking.
 *
 * Configured via `MC_LANG=auto|zh|en` (default `auto`). In `auto` mode, the
 * companion starts in `zh` for backward compatibility and automatically
 * switches to match the host player's latest chat language (`zh` on CJK
 * characters, `en` on ASCII English words).
 */

export type LangCode = 'zh' | 'en';
export type LangMode = 'auto' | 'zh' | 'en';

export function parseLangMode(raw?: string): LangMode {
  const norm = (raw ?? '').trim().toLowerCase();
  if (!norm || norm === 'auto') return 'auto';
  if (norm === 'en' || norm.startsWith('en-') || norm.startsWith('en_') || norm === 'english') return 'en';
  if (norm === 'zh' || norm.startsWith('zh-') || norm.startsWith('zh_') || norm === 'chinese') return 'zh';
  return 'auto';
}

export function detectMessageLang(text: string): LangCode | null {
  const s = typeof text === 'string' ? text.trim() : '';
  if (!s) return null;
  if (/[\u4e00-\u9fff]/.test(s)) return 'zh';
  if (/[a-zA-Z]{2,}/.test(s)) return 'en';
  return null;
}

export class LanguageTracker {
  private readonly mode: LangMode;
  private active: LangCode;

  constructor(mode: LangMode = parseLangMode(process.env.MC_LANG), defaultLang: LangCode = 'zh') {
    this.mode = mode;
    this.active = mode === 'auto' ? defaultLang : mode;
  }

  getMode(): LangMode {
    return this.mode;
  }

  current(): LangCode {
    return this.mode === 'auto' ? this.active : this.mode;
  }

  observe(text: string): LangCode {
    if (this.mode === 'auto') {
      const detected = detectMessageLang(text);
      if (detected) this.active = detected;
    }
    return this.current();
  }
}

export function fastTaskSuccessMessage(
  skillId: string,
  lang: LangCode,
  data?: Record<string, unknown>,
  metrics?: Record<string, number>,
): string | null {
  if (skillId === 'collect_blocks') {
    const got = Number(metrics?.collected ?? data?.collected ?? 0);
    const block = typeof data?.block === 'string' && data.block.length > 0 ? data.block : null;
    if (lang === 'en') {
      return block ? `Done: collected ${block} x${got}!` : `Done! Collected ${got}.`;
    }
    return `搞定啦：采集 ${block ?? '方块'} x${got}！`;
  }
  if (skillId === 'go_to_host') {
    return lang === 'en' ? "I'm here!" : '我过来啦！';
  }
  return null;
}

export function fastTaskFailureMessage(
  skillId: string,
  reason: string | undefined,
  lang: LangCode,
): string {
  const low = (reason ?? '').toLowerCase();
  if (
    low.includes('path was stopped') ||
    low.includes('goto_failed') ||
    low.includes('path_unreachable') ||
    low.includes('took to long') ||
    low.includes('took too long')
  ) {
    return lang === 'en'
      ? 'Got stuck on the terrain there — wait a sec or say "follow me"!'
      : '哎呀刚才路有点卡没过去，你等我一下或者喊声「跟我来」~';
  }
  if (low.includes('not_arrived')) {
    return lang === 'en'
      ? 'You moved a bit fast and I could not catch up — wait up or say "follow me"!'
      : '你走得有点快我没追上，等我一下或者喊声「跟我来」~';
  }
  if (low.includes('no_visible_block')) {
    return lang === 'en'
      ? "I can't see any of those blocks nearby — let's try another spot!"
      : '附近视野里没找到那种方块，咱们换个位置再试吧！';
  }
  if (low.includes('inventory_full')) {
    return lang === 'en'
      ? 'My inventory is full — I need to clear space or drop items in a chest!'
      : '我背包满啦，得先清一下或者存进箱子！';
  }
  if (low.includes('partial')) {
    return lang === 'en'
      ? 'Collected everything reachable nearby, still a few short.'
      : '附近能采的差不多都采光啦，还差一点没凑齐。';
  }
  if (low.includes('host_unavailable') || low.includes('host_lost')) {
    return lang === 'en'
      ? "I can't see where you are right now — come a bit closer and call me!"
      : '我这边暂时看不到你的位置，等靠近点再喊我~';
  }
  return lang === 'en'
    ? `Could not finish ${skillId} there — want to try from another spot?`
    : `刚才 ${skillId} 没顺利完成，咱们换个位置再试试？`;
}

export function faultBusyMessage(lang: LangCode): string {
  return lang === 'en'
    ? 'The previous action timed out and is still releasing — wait a second and say "stop" or try again.'
    : '刚才上一个动作超时卡住了，正在等底层释放，请稍等一秒再发「停」或重试。';
}
