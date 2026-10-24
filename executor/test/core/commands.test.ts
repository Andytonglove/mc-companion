import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CommandLog, isClaimAuthoritativeForPlan } from '../../src/core/commands.js';

const ID = { sessionId: 's-1', intentRevision: 3 };

function append(log: CommandLog, overrides: Record<string, unknown> = {}) {
  return log.append({
    kind: 'control',
    text: 'mine',
    from: 'Owner',
    sessionId: ID.sessionId,
    intentRevision: ID.intentRevision,
    ...overrides,
  });
}

test('commands: append assigns increasing ids and page returns them in order', async () => {
  const log = new CommandLog();
  const first = append(log, { text: 'first' });
  const second = append(log, { text: 'second', kind: 'chat' });
  assert.equal(first.id, 1);
  assert.equal(second.id, 2);
  assert.equal(first.status, 'pending');

  const page = await log.page({ after: 0, waitMs: 0 });
  assert.deepEqual(page.commands.map((c) => c.id), [1, 2]);
  assert.equal(page.nextCursor, 2);
  assert.equal(page.gap, false);
  assert.equal(page.sessionId, ID.sessionId);
  assert.equal(page.intentRevision, ID.intentRevision);
  assert.equal(log.size(), 2);

  const later = await log.page({ after: 2, waitMs: 0 });
  assert.deepEqual(later.commands, []);
  assert.equal(later.nextCursor, 2);
});

test('commands: rolling capacity drops the oldest record and reports gap', async () => {
  const log = new CommandLog({ capacity: 2 });
  append(log, { text: 'one' });
  append(log, { text: 'two' });
  append(log, { text: 'three' });
  assert.equal(log.size(), 2);

  const page = await log.page({ after: 0, waitMs: 0 });
  assert.equal(page.gap, true);
  assert.deepEqual(page.commands.map((c) => c.id), [2, 3]);
  assert.equal(page.nextCursor, 3);

  // A consumer that already saw the dropped id does not get a false gap.
  const caughtUp = await log.page({ after: 1, waitMs: 0 });
  assert.equal(caughtUp.gap, false);
  assert.deepEqual(caughtUp.commands.map((c) => c.id), [2, 3]);
});

test('commands: pending filter hides finished commands but advances the cursor', async () => {
  const log = new CommandLog();
  const first = append(log, { text: 'one' });
  append(log, { text: 'two' });
  assert.equal(log.claim(first.id, { requestId: 'r1', ...ID }).ok, true);
  assert.equal(log.ack(first.id, { requestId: 'r1', ...ID, status: 'no_plan' }).ok, true);

  const pending = await log.page({ after: 0, waitMs: 0, pending: true });
  assert.deepEqual(pending.commands.map((c) => c.id), [2]);
  assert.equal(pending.nextCursor, 2);

  const all = await log.page({ after: 0, waitMs: 0, pending: false });
  assert.deepEqual(all.commands.map((c) => c.id), [1, 2]);
});

test('commands: long poll wakes when a command is appended', async () => {
  const log = new CommandLog();
  const startedAt = Date.now();
  const pendingPage = log.page({ after: 0, waitMs: 500 });
  setTimeout(() => append(log, { text: 'wake' }), 10);
  const page = await pendingPage;
  const elapsed = Date.now() - startedAt;
  assert.equal(page.commands.length, 1);
  assert.equal(page.commands[0]?.text, 'wake');
  assert.ok(elapsed >= 5, `resolved too early (${elapsed}ms)`);
  assert.ok(elapsed < 450, `did not wake before the timeout (${elapsed}ms)`);
});

test('commands: long poll resolves empty at the waitMs deadline', async () => {
  const log = new CommandLog();
  const startedAt = Date.now();
  const page = await log.page({ after: 0, waitMs: 15 });
  const elapsed = Date.now() - startedAt;
  assert.deepEqual(page.commands, []);
  assert.equal(page.nextCursor, 0);
  assert.equal(page.gap, false);
  assert.ok(elapsed >= 10, `returned before the deadline (${elapsed}ms)`);
});

test('commands: page validates after/waitMs strictly', async () => {
  const log = new CommandLog();
  await assert.rejects(() => log.page({ after: -1, waitMs: 0 }), TypeError);
  await assert.rejects(() => log.page({ after: 1.5, waitMs: 0 }), TypeError);
  await assert.rejects(() => log.page({ after: 0, waitMs: 1001 }), TypeError);
  await assert.rejects(() => log.page({ after: 0, waitMs: -1 }), TypeError);
  await assert.rejects(() => log.page({ after: 0, waitMs: 0.5 }), TypeError);
});

test('commands: claim is unique per requestId and replays the authoritative slot', () => {
  const log = new CommandLog();
  const record = append(log);
  const claim = log.claim(record.id, { requestId: 'r1', ...ID });
  assert.equal(claim.ok, true);
  assert.equal(claim.duplicate, false);
  assert.equal(claim.command?.status, 'claimed');
  assert.equal(claim.kind, 'control');

  const replay = log.claim(record.id, { requestId: 'r1', ...ID });
  assert.equal(replay.ok, true);
  assert.equal(replay.duplicate, true);
  assert.equal(replay.command?.requestId, 'r1');

  const conflict = log.claim(record.id, { requestId: 'r2', ...ID });
  assert.equal(conflict.ok, false);
  assert.equal(conflict.code, 'conflict');
  assert.deepEqual(conflict.reasons.length, 1);
});

test('commands: claim rejects unknown, stale and rule-handled commands', () => {
  const log = new CommandLog();
  assert.equal(log.claim(99, { requestId: 'r', ...ID }).code, 'unknown');

  const record = append(log);
  assert.equal(log.claim(record.id, { requestId: 'r', sessionId: 's-old', intentRevision: 3 }).code, 'stale');
  assert.equal(log.claim(record.id, { requestId: 'r', sessionId: 's-1', intentRevision: 2 }).code, 'stale');

  const ruleHandled = append(log, { handledByRule: true });
  assert.equal(ruleHandled.status, 'done');
  const claim = log.claim(ruleHandled.id, { requestId: 'r3', ...ID });
  assert.equal(claim.ok, false);
  assert.equal(claim.code, 'not_claimable');
});

test('commands: live identity getters make old claims stale', () => {
  const log = new CommandLog({ sessionId: () => 's-live', intentRevision: () => 9 });
  const record = append(log, { sessionId: 's-live', intentRevision: 3 });
  const stale = log.claim(record.id, { requestId: 'r', sessionId: 's-live', intentRevision: 3 });
  assert.equal(stale.ok, false);
  assert.equal(stale.code, 'stale');
});

test('commands: chat/query claims are flagged and never authoritative for plans', () => {
  const log = new CommandLog();
  const chat = append(log, { kind: 'chat', text: 'hello' });
  const query = append(log, { kind: 'query', text: 'inventory?' });
  const chatClaim = log.claim(chat.id, { requestId: 'c1', ...ID });
  const queryClaim = log.claim(query.id, { requestId: 'q1', ...ID });
  assert.equal(chatClaim.ok, true);
  assert.equal(chatClaim.kind, 'chat');
  assert.equal(queryClaim.ok, true);
  assert.equal(queryClaim.kind, 'query');
  assert.equal(isClaimAuthoritativeForPlan(chatClaim.command), false);
  assert.equal(isClaimAuthoritativeForPlan(queryClaim.command), false);
  assert.equal(isClaimAuthoritativeForPlan(null), false);

  const control = append(log);
  assert.equal(log.claim(control.id, { requestId: 'c2', ...ID }).ok, true);
  assert.equal(isClaimAuthoritativeForPlan(log.get(control.id)), true);
});

test('commands: ack is idempotent for the same content and conflicts otherwise', () => {
  const log = new CommandLog();
  const record = append(log);
  const unclaimed = log.ack(record.id, { requestId: 'r1', ...ID, status: 'no_plan' });
  assert.equal(unclaimed.ok, false);
  assert.equal(unclaimed.code, 'not_claimable');

  assert.equal(log.claim(record.id, { requestId: 'r1', ...ID }).ok, true);
  const ack = log.ack(record.id, { requestId: 'r1', ...ID, status: 'no_plan', detail: 'unsupported goal' });
  assert.equal(ack.ok, true);
  assert.equal(ack.duplicate, false);
  assert.equal(ack.command?.status, 'done');
  assert.equal(ack.command?.detail, 'unsupported goal');

  const replay = log.ack(record.id, { requestId: 'r1', ...ID, status: 'no_plan', detail: 'unsupported goal' });
  assert.equal(replay.ok, true);
  assert.equal(replay.duplicate, true);

  const conflict = log.ack(record.id, { requestId: 'r1', ...ID, status: 'failed' });
  assert.equal(conflict.ok, false);
  assert.equal(conflict.code, 'conflict');

  const wrongRequest = log.ack(record.id, { requestId: 'r2', ...ID, status: 'no_plan' });
  assert.equal(wrongRequest.ok, false);
  assert.equal(wrongRequest.code, 'conflict');
});

test('commands: ack status mapping and validation', () => {
  const log = new CommandLog();
  const first = append(log);
  assert.equal(log.claim(first.id, { requestId: 'a', ...ID }).ok, true);
  assert.equal(log.ack(first.id, { requestId: 'a', ...ID, status: 'failed', detail: 'bad plan' }).command?.status, 'failed');

  const second = append(log);
  assert.equal(log.claim(second.id, { requestId: 'b', ...ID }).ok, true);
  assert.equal(log.ack(second.id, { requestId: 'b', ...ID, status: 'done' }).command?.status, 'done');

  const third = append(log);
  assert.equal(log.claim(third.id, { requestId: 'c', ...ID }).ok, true);
  const tooLong = log.ack(third.id, { requestId: 'c', ...ID, status: 'done', detail: 'x'.repeat(1001) });
  assert.equal(tooLong.ok, false);
  assert.equal(tooLong.code, 'invalid');
  const badStatus = log.ack(third.id, { requestId: 'c', ...ID, status: 'bogus' as never });
  assert.equal(badStatus.ok, false);
  assert.equal(badStatus.code, 'invalid');
});

test('commands: markDone/markFailed are idempotent and block later claims', () => {
  const log = new CommandLog();
  const record = append(log);
  log.markDone(record.id, 'handled by rule');
  log.markFailed(record.id, 'should not overwrite');
  const stored = log.get(record.id);
  assert.equal(stored?.status, 'done');
  assert.equal(stored?.detail, 'handled by rule');
  assert.equal(log.claim(record.id, { requestId: 'x', ...ID }).code, 'not_claimable');
  log.markDone(999); // unknown id is a no-op
});

test('commands: append validates its input', () => {
  const log = new CommandLog();
  assert.throws(() => append(log, { kind: 'bogus' }), TypeError);
  assert.throws(() => append(log, { sessionId: '' }), TypeError);
  assert.throws(() => append(log, { intentRevision: -1 }), TypeError);
  assert.throws(() => append(log, { from: '' }), TypeError);
});

test('commands: noteIdentity updates the page identity without appending', async () => {
  const log = new CommandLog();
  log.noteIdentity('s-42', 7);
  const page = await log.page({ after: 0, waitMs: 0 });
  assert.equal(page.sessionId, 's-42');
  assert.equal(page.intentRevision, 7);
});
