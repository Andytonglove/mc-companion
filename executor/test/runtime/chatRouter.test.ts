import assert from 'node:assert/strict';
import test from 'node:test';
import { createFakeBot } from '../helpers/fakeBot.js';
import {
  canHandleByExactFastRule,
  ChatRouter,
  isPlayerChatTranslate,
  looksLikeActionCommand,
  looksLikeReadOnlyQuery,
} from '../../src/core/chatRouter.js';
import { ChatHistory } from '../../src/core/observation.js';
import type { SkillDefinition } from '../../src/core/types.js';
import { FakeCommandLog, FakeScheduler } from './fakes.js';

function setup(opts: { forwardChat?: boolean; autoRun?: boolean; skills?: readonly SkillDefinition<any>[] } = {}) {
  const harness = createFakeBot();
  const scheduler = new FakeScheduler({
    bot: harness.bot,
    hostPlayer: 'Owner',
    autoRun: opts.autoRun ?? false,
    ...(opts.skills ? { skills: opts.skills } : {}),
  });
  const commands = new FakeCommandLog();
  const chat = new ChatHistory();
  const router = new ChatRouter({
    hostPlayer: 'Owner',
    forwardChat: opts.forwardChat ?? true,
    scheduler,
    commands,
    chatHistory: chat,
    now: () => 1000,
  });
  return { harness, scheduler, commands, chat, router };
}

const hangingSkill: SkillDefinition<Record<string, unknown>> = {
  id: 'follow',
  title: 'fake follow',
  description: 'never resolves',
  interruptible: true,
  maxRuntimeMs: 10000,
  preconditions: () => ({ ok: true, reasons: [] }),
  async run() {
    await new Promise(() => undefined);
    return { ok: true };
  },
};

test('non-host speakers are never trusted commands, but stay in chat context', () => {
  const { router, commands, chat, scheduler } = setup();
  const intent = scheduler.intentRevision();
  const result = router.handle('Stranger', '停下');
  assert.equal(result.handled, false);
  assert.equal(result.trusted, false);
  assert.equal(commands.records.length, 0);
  assert.equal(scheduler.cancels.length, 0);
  assert.equal(scheduler.intentRevision(), intent);
  assert.deepEqual(chat.recent().map((line) => `${line.username}:${line.message}`), ['Stranger:停下']);
});

test('forwardChat disabled makes even the host untrusted', () => {
  const { router, commands } = setup({ forwardChat: false });
  const result = router.handle('Owner', '过来');
  assert.equal(result.trusted, false);
  assert.equal(result.handled, false);
  assert.equal(commands.records.length, 0);
});

test('a whole-sentence stop bumps intent first and cancels with host-stop', () => {
  const { router, scheduler, commands } = setup();
  const before = scheduler.intentRevision();
  const result = router.handle('Owner', '停一下！');
  assert.equal(result.handled, true);
  assert.equal(result.trusted, true);
  assert.equal(result.kind, 'control');
  assert.equal(result.rule, 'stop');
  assert.equal(result.intentRevision, before + 1);
  assert.equal(scheduler.intentRevision(), before + 1);
  assert.equal(scheduler.cancels.length, 1);
  const cancel = scheduler.cancels[0]!;
  assert.equal(cancel.reason, 'host-stop');
  assert.equal(cancel.intentRevision, before + 1);
  assert.equal(commands.records.length, 1);
  assert.equal(commands.records[0]!.kind, 'control');
  assert.equal(commands.records[0]!.handledByRule, true);
  assert.equal(commands.records[0]!.intentRevision, before + 1);
});

test('stop cancels the running plan by planId', async () => {
  const { router, scheduler } = setup({ autoRun: true, skills: [hangingSkill] });
  const submission = {
    taskId: 'plan-step-1',
    skillId: 'follow',
    params: {},
    priority: 3 as const,
    origin: 'plan' as const,
    planId: 'plan-7',
  };
  assert.equal(scheduler.submit(submission).accepted, true);
  const result = router.handle('Owner', '站住');
  assert.equal(result.rule, 'stop');
  assert.equal(scheduler.cancels.length, 1);
  assert.equal(scheduler.cancels[0]!.planId, 'plan-7');
  assert.equal(scheduler.cancels[0]!.reason, 'host-stop');
});

test('过来 and 到我这边来 submit go_to_host at Player priority', () => {
  for (const phrase of ['过来', '到我这边来', '到我这里来']) {
    const { router, scheduler, commands } = setup();
    const before = scheduler.intentRevision();
    const result = router.handle('Owner', phrase);
    assert.equal(result.rule, 'go_to_host');
    assert.equal(result.kind, 'control');
    assert.ok(result.taskId);
    const submission = scheduler.submissions.at(-1)!;
    assert.equal(submission.skillId, 'go_to_host');
    assert.equal(submission.priority, 1);
    assert.equal(submission.origin, 'player');
    assert.deepEqual(submission.params, { range: 2 });
    assert.equal(submission.intentRevision, before + 1);
    assert.equal(commands.records.at(-1)!.handledByRule, true);
  }
});

test('跟着我 submits follow with distance 3', () => {
  const { router, scheduler } = setup();
  const result = router.handle('Owner', '跟着我');
  assert.equal(result.rule, 'follow');
  const submission = scheduler.submissions.at(-1)!;
  assert.equal(submission.skillId, 'follow');
  assert.equal(submission.priority, 1);
  assert.deepEqual(submission.params, { distance: 3 });
});

test('Chinese collect binds 16 logs with the chat radius 48', () => {
  const { router, scheduler } = setup();
  const result = router.handle('Owner', '采十六个橡木原木');
  assert.equal(result.rule, 'collect_blocks');
  const submission = scheduler.submissions.at(-1)!;
  assert.equal(submission.skillId, 'collect_blocks');
  assert.deepEqual(submission.params, { block: 'oak_log', count: 16, radius: 48 });
  assert.equal(submission.priority, 1);
});

test('collect parses Arabic numbers, other blocks and the count default 16', () => {
  const { router, scheduler } = setup();
  router.handle('Owner', '挖 5 个铁矿石');
  assert.deepEqual(scheduler.submissions.at(-1)!.params, { block: 'iron_ore', count: 5, radius: 48 });
  router.handle('Owner', 'collect 8 oak_log');
  assert.deepEqual(scheduler.submissions.at(-1)!.params, { block: 'oak_log', count: 8, radius: 48 });
  router.handle('Owner', '采橡木原木');
  assert.deepEqual(scheduler.submissions.at(-1)!.params, { block: 'oak_log', count: 16, radius: 48 });
});

test('collect rejects out-of-range counts instead of truncating the sentence', () => {
  const { router, scheduler, commands } = setup();
  const intent = scheduler.intentRevision();
  const result = router.handle('Owner', '采300个橡木原木');
  assert.equal(result.rule, 'planner');
  assert.equal(result.kind, 'control');
  assert.equal(scheduler.submissions.length, 0);
  assert.equal(scheduler.intentRevision(), intent + 1);
  assert.equal(commands.records.at(-1)!.handledByRule, false);
});

test('compound actions go to the planner without a fast-path truncation', () => {
  const { router, scheduler, commands } = setup();
  const intent = scheduler.intentRevision();
  const result = router.handle('Owner', '采16个橡木原木然后给我');
  assert.equal(result.handled, true);
  assert.equal(result.kind, 'control');
  assert.equal(result.rule, 'planner');
  assert.equal(scheduler.submissions.length, 0, 'the collect shortcut must not fire');
  assert.equal(scheduler.cancels.length, 0);
  assert.equal(scheduler.intentRevision(), intent + 1);
  assert.equal(commands.records.length, 1);
  assert.equal(commands.records[0]!.text, '采16个橡木原木然后给我');
  assert.equal(commands.records[0]!.handledByRule, false);
});

test('read-only queries do not bump intent, cancel, or submit', () => {
  const { router, scheduler, commands } = setup();
  const intent = scheduler.intentRevision();
  for (const message of ['背包里有什么', '你的状态怎么样', '你好', '在吗', '在不在']) {
    const result = router.handle('Owner', message);
    assert.equal(result.handled, true);
    assert.equal(result.kind, 'query');
    assert.equal(result.intentRevision, undefined);
    assert.equal(result.taskId, undefined);
  }
  assert.equal(scheduler.intentRevision(), intent);
  assert.equal(scheduler.submissions.length, 0);
  assert.equal(scheduler.cancels.length, 0);
  assert.equal(commands.records.length, 5);
  assert.ok(commands.records.every((record) => record.kind === 'query'));
  // Queries are answered by the planner, so Node must not mark them handled.
  assert.ok(commands.records.every((record) => record.handledByRule === false));
});

test('unrecognised trusted control sentences bump intent and reach the planner', () => {
  const { router, scheduler, commands } = setup();
  const intent = scheduler.intentRevision();
  const result = router.handle('Owner', '去村子那边看看');
  assert.equal(result.rule, 'planner');
  assert.equal(result.intentRevision, intent + 1);
  assert.equal(scheduler.submissions.length, 0);
  assert.equal(commands.records.at(-1)!.kind, 'control');
  assert.equal(commands.records.at(-1)!.handledByRule, false);
});

test('own messages are ignored even when they carry the host name', () => {
  const { router, commands } = setup();
  const result = router.handle('Owner', '停下', { self: true });
  assert.equal(result.handled, false);
  assert.equal(result.trusted, false);
  assert.equal(commands.records.length, 0);
});

test('player chat translates include the 1.21.6 vanilla key', () => {
  assert.equal(isPlayerChatTranslate('chat.type.text'), true);
  assert.equal(isPlayerChatTranslate('<%s> %s'), true);
  assert.equal(isPlayerChatTranslate(undefined, { json: { translate: '<%s> %s' } }), true);
  assert.equal(isPlayerChatTranslate('multiplayer.player.joined'), false);
  assert.equal(isPlayerChatTranslate('commands.message.display.incoming'), false);
  assert.equal(isPlayerChatTranslate(undefined), true);
});

test('follow phrases include 跟我来/跟我走/跟上我', () => {
  const { router, scheduler } = setup();
  for (const message of ['跟我来', '跟我走', '跟上我']) {
    const result = router.handle('Owner', message);
    assert.equal(result.rule, 'follow');
    assert.equal(result.kind, 'control');
  }
  assert.equal(scheduler.submissions.filter((s) => s.skillId === 'follow').length, 3);
});

test('host questions are routed to the read-only chat path', () => {
  const { router, scheduler, commands } = setup();
  for (const message of ['这些够做个工作台吗', '先做什么好？', '我该做点什么']) {
    const result = router.handle('Owner', message);
    assert.equal(result.kind, 'query', message);
    assert.equal(result.taskId, undefined, message);
  }
  assert.equal(scheduler.submissions.length, 0);
  assert.equal(commands.records.at(-1)!.kind, 'query');
  // Imperatives (including 能不能帮我…) still go to the planner/body path.
  for (const message of ['做个工作台', '能不能帮我做个工作台']) {
    assert.equal(router.handle('Owner', message).kind, 'control', message);
  }
});

test('judge route hints drive the fast paths and fallback', () => {
  const { router, scheduler, commands } = setup();
  const follow = router.handle('Owner', '跟紧一点', { route: 'follow' });
  assert.equal(follow.rule, 'judge:follow');
  assert.equal(scheduler.submissions.at(-1)!.skillId, 'follow');

  const query = router.handle('Owner', '今天天气怎么样', { route: 'query' });
  assert.equal(query.kind, 'query');
  assert.equal(commands.records.at(-1)!.kind, 'query');

  const control = router.handle('Owner', '嗯帮我弄点东西', { route: 'control' });
  assert.equal(control.kind, 'control');

  const stop = router.handle('Owner', '停下来吧', { route: 'stop' });
  assert.equal(stop.rule, 'stop');
});

test('natural-language refusals to follow are stop commands', () => {
  const { router } = setup();
  for (const message of ['先不要跟着我', '别跟着我', '不用跟了']) {
    assert.equal(router.handle('Owner', message).rule, 'stop', message);
  }
});

test('action-like lines skip the routing judge, questions do not', () => {
  assert.equal(looksLikeActionCommand('做个木剑'), true);
  assert.equal(looksLikeActionCommand('把木剑丢地上'), true);
  assert.equal(looksLikeActionCommand('跟着我'), true);
  assert.equal(looksLikeActionCommand('采集 3 个石头'), true);
  assert.equal(looksLikeActionCommand('讲个笑话'), false);
  assert.equal(looksLikeActionCommand('先做什么好'), false);
  assert.equal(looksLikeActionCommand('这些够做个工作台吗'), false);
});


test('read-only asks skip the routing judge as well', () => {
  assert.equal(looksLikeReadOnlyQuery('看看背包'), true);
  assert.equal(looksLikeReadOnlyQuery('你在哪'), true);
  assert.equal(looksLikeReadOnlyQuery('在吗'), true);
  assert.equal(looksLikeReadOnlyQuery('做个木剑'), false);
  assert.equal(looksLikeReadOnlyQuery('讲个笑话'), false);
});

test('canHandleByExactFastRule only short-circuits exact rules; fuzzy/craft/questions go to JEV', () => {
  // Exact deterministic rules bypass JEV
  assert.equal(canHandleByExactFastRule('停'), true);
  assert.equal(canHandleByExactFastRule('跟我来'), true);
  assert.equal(canHandleByExactFastRule('过来'), true);
  assert.equal(canHandleByExactFastRule('砍4个木头'), true);
  assert.equal(canHandleByExactFastRule('看看背包'), true);
  // Everything else (craft, material questions, compound, chat) goes to JEV first
  assert.equal(canHandleByExactFastRule('帮我做个石剑'), false);
  assert.equal(canHandleByExactFastRule('做石剑还缺什么材料'), false);
  assert.equal(canHandleByExactFastRule('做石剑还缺什么材料？'), false);
  assert.equal(canHandleByExactFastRule('采16个橡木原木然后给我'), false);
  assert.equal(canHandleByExactFastRule('讲个笑话'), false);

  // Even without JEV, material questions without a question mark route to query (not control)
  const { router } = setup();
  assert.equal(router.handle('Owner', '做石剑还缺什么材料').kind, 'query');
  assert.equal(router.handle('Owner', '做铁镐需要什么').kind, 'query');
});

test('fast-path host command ("过来") immediately cancels an active prior P1 plan without touching P0 reflex', () => {
  const { router, scheduler } = setup();
  // 1. Prior P1 plan task running -> "过来" cancels it by planId
  (scheduler as any).running = {
    startedAt: 1,
    submission: {
      taskId: 'plan-old-s0',
      skillId: 'collect_blocks',
      priority: 1,
      origin: 'plan',
      planId: 'plan-old',
    },
  };
  const r1 = router.handle('Owner', '过来');
  assert.equal(r1.rule, 'go_to_host');
  assert.equal(scheduler.cancels.length, 1);
  assert.equal(scheduler.cancels[0]?.planId, 'plan-old');

  // 2. Active P0 reflex task -> "过来" must NOT cancel P0 reflex
  (scheduler as any).running = {
    startedAt: 2,
    submission: {
      taskId: 'reflex-1',
      skillId: 'reflex_self_defense',
      priority: 0,
      origin: 'reflex',
    },
  };
  router.handle('Owner', '过来');
  assert.equal(scheduler.cancels.length, 1, 'P0 reflex must not be cancelled by fast-path command');
});

test('chatRouter routes polite action requests to control while keeping pure questions read-only', () => {
  const { router } = setup();

  const req1 = router.handle('Owner', '能不能给我做一套铁装备?');
  assert.equal(req1.kind, 'control');

  const req2 = router.handle('Owner', '炉子里和箱子里都有铁锭，能不能给我做一套铁装备?');
  assert.equal(req2.kind, 'control');

  const req3 = router.handle('Owner', '来，老师哥，能够起床吗？该起床了');
  assert.equal(req3.kind, 'control');

  const req4 = router.handle('Owner', 'can you craft me an iron armor set?');
  assert.equal(req4.kind, 'control');

  const q1 = router.handle('Owner', '你包里有铁吗?');
  assert.equal(q1.kind, 'query');

  const q2 = router.handle('Owner', '这些够做个铁胸甲吗?');
  assert.equal(q2.kind, 'query');

  const q3 = router.handle('Owner', '铁胸甲怎么合成?');
  assert.equal(q3.kind, 'query');
});
