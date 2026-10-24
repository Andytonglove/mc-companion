import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Telemetry } from '../../src/core/telemetry.js';

test('telemetry: events are stamped with runId and live session id', () => {
  let session = 's-1';
  const telemetry = new Telemetry({ runId: 'run-abc', sessionId: () => session });
  telemetry.mark('command:raw', { text: 'mine' });
  session = 's-2';
  telemetry.mark('task:end', { taskId: 't1' });

  const events = telemetry.events();
  assert.equal(events.length, 2);
  assert.equal(events[0]?.kind, 'command:raw');
  assert.equal(events[0]?.runId, 'run-abc');
  assert.equal(events[0]?.sessionId, 's-1');
  assert.equal(events[1]?.sessionId, 's-2');
  assert.ok((events[0]?.ts ?? 0) > 0);
  assert.deepEqual(telemetry.events('command:raw').map((e) => e.kind), ['command:raw']);
});

test('telemetry: per-kind cap drops details and records event:dropped', () => {
  const telemetry = new Telemetry({ runId: 'r', sessionId: () => 's', maxPerKind: 3 });
  for (let i = 0; i < 5; i += 1) telemetry.mark('noise', { i });
  assert.equal(telemetry.events('noise').length, 3);
  assert.equal(telemetry.counts().noise, 3);
  assert.equal(telemetry.dropped('noise'), 2);

  const dropped = telemetry.events('event:dropped');
  assert.equal(dropped.length, 2);
  assert.equal(dropped[0]?.data?.kind, 'noise');
  assert.equal(dropped[1]?.data?.dropped, 2);

  // The total view contains stored details plus drop notices.
  assert.equal(telemetry.events().length, 5);
});

test('telemetry: event:dropped never recurses when it is itself full', () => {
  const telemetry = new Telemetry({ runId: 'r', sessionId: () => 's', maxPerKind: 1 });
  telemetry.mark('a');
  telemetry.mark('a'); // stores the one allowed event:dropped notice
  telemetry.mark('a'); // event:dropped is full now: count the drop, do not recurse
  assert.equal(telemetry.events('event:dropped').length, 1);
  assert.equal(telemetry.dropped('event:dropped'), 1);
  assert.equal(telemetry.dropped('a'), 2);
  assert.equal(telemetry.dropped('b'), 0);
});

test('telemetry: a throwing session callback must not break marking', () => {
  const telemetry = new Telemetry({
    runId: 'r',
    sessionId: () => {
      throw new Error('no session');
    },
  });
  telemetry.mark('x');
  assert.equal(telemetry.events('x')[0]?.sessionId, '');
});

test('telemetry: events() returns copies and unknown kinds are empty', () => {
  const telemetry = new Telemetry({ runId: 'r', sessionId: () => 's' });
  telemetry.mark('x', { a: 1 });
  const first = telemetry.events('x');
  first.push({ kind: 'injected', ts: 0, runId: 'r', sessionId: 's' });
  assert.equal(telemetry.events('x').length, 1);
  assert.deepEqual(telemetry.events('missing'), []);
  assert.equal(telemetry.dropped('missing'), 0);
});
