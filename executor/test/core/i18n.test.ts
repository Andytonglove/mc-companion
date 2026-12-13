import assert from 'node:assert/strict';
import test from 'node:test';
import {
  LanguageTracker,
  detectMessageLang,
  fastTaskFailureMessage,
  fastTaskSuccessMessage,
  faultBusyMessage,
  parseLangMode,
} from '../../src/core/i18n.js';
import { parseCollectSentence } from '../../src/core/chatRouter.js';

test('i18n detects language and tracks auto/fixed modes cleanly', () => {
  assert.equal(parseLangMode(undefined), 'auto');
  assert.equal(parseLangMode('en-US'), 'en');
  assert.equal(parseLangMode('zh-CN'), 'zh');
  assert.equal(detectMessageLang('帮我挖点铁矿'), 'zh');
  assert.equal(detectMessageLang('mine 8 iron ore'), 'en');
  assert.equal(detectMessageLang('12345'), null);

  const autoTracker = new LanguageTracker('auto');
  assert.equal(autoTracker.current(), 'zh');
  assert.equal(autoTracker.observe('follow me'), 'en');
  assert.equal(autoTracker.observe('123'), 'en');
  assert.equal(autoTracker.observe('过来'), 'zh');

  const fixedEn = new LanguageTracker('en');
  assert.equal(fixedEn.current(), 'en');
  assert.equal(fixedEn.observe('帮我砍树'), 'en');
});

test('i18n renders bilingual fast-path success, failure and fault messages', () => {
  assert.equal(fastTaskSuccessMessage('go_to_host', 'en'), "I'm here!");
  assert.equal(fastTaskSuccessMessage('go_to_host', 'zh'), '我过来啦！');
  assert.match(fastTaskSuccessMessage('collect_blocks', 'en', { block: 'oak_log' }, { collected: 4 }) ?? '', /oak_log x4/);
  assert.match(fastTaskFailureMessage('go_to_host', 'not_arrived', 'en'), /follow me/i);
  assert.match(fastTaskFailureMessage('go_to_host', 'not_arrived', 'zh'), /跟我来/);
  assert.match(faultBusyMessage('en'), /timed out/i);
});

test('parseCollectSentence understands English natural synonyms and multi-word ore names', () => {
  assert.deepEqual(parseCollectSentence('chop 4 wood'), { block: 'oak_log', count: 4 });
  assert.deepEqual(parseCollectSentence('mine 8 iron ore'), { block: 'iron_ore', count: 8 });
  assert.deepEqual(parseCollectSentence('gather 12 coal'), { block: 'coal_ore', count: 12 });
  assert.deepEqual(parseCollectSentence('dig 6 oak logs'), { block: 'oak_log', count: 6 });
});
