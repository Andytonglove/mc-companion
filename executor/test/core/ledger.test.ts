import { test } from 'node:test';
import assert from 'node:assert/strict';
import { LedgerCapacityError, TaskLedger } from '../../src/core/ledger.js';
import type { TaskResult } from '../../src/core/types.js';

function result(taskId: string, status: TaskResult['status'] = 'success'): TaskResult {
  return { taskId, skillId: 'inventory', status, durationMs: 5, effectState: 'known' };
}

test('ledger: first terminal write wins', () => {
  const ledger = new TaskLedger();
  ledger.put(result('t1', 'success'));
  ledger.put({ ...result('t1', 'failed'), reason: 'late overwrite attempt' });
  const stored = ledger.get('t1');
  assert.equal(stored?.status, 'success');
  assert.equal(stored?.reason, undefined);
  assert.equal(ledger.size(), 1);
});

test('ledger: unknown ids return null / unknown', () => {
  const ledger = new TaskLedger();
  assert.equal(ledger.get('nope'), null);
  assert.equal(ledger.hasTerminal('nope'), false);
  assert.equal(ledger.identityKnown('nope'), false);
  assert.deepEqual(ledger.lookup('nope'), { state: 'unknown' });
});

test('ledger: body TTL expires but identity survives', () => {
  let now = 1_000;
  const ledger = new TaskLedger({ resultTtlMs: 1_000, now: () => now });
  ledger.put(result('t1'));
  assert.equal(ledger.get('t1')?.status, 'success');
  assert.equal(ledger.identityKnown('t1'), true);
  assert.deepEqual(ledger.lookup('t1').state, 'known');

  now += 1_001;
  assert.equal(ledger.get('t1'), null);
  assert.equal(ledger.hasTerminal('t1'), false);
  assert.equal(ledger.identityKnown('t1'), true);
  assert.deepEqual(ledger.lookup('t1'), { state: 'expired' });

  // A late duplicate terminal must not resurrect or overwrite a fresh body.
  ledger.put(result('t1', 'failed'));
  assert.equal(ledger.get('t1'), null);
  assert.equal(ledger.identityKnown('t1'), true);
});

test('ledger: capacity rejects new identities and never evicts old ones', () => {
  const ledger = new TaskLedger({ capacity: 2 });
  ledger.put(result('a'));
  ledger.put(result('b'));
  assert.equal(ledger.atCapacity(), true);
  assert.throws(() => ledger.put(result('c')), (err: unknown) => {
    assert.ok(err instanceof LedgerCapacityError);
    assert.equal((err as LedgerCapacityError).code, 'LEDGER_CAPACITY');
    return true;
  });
  // Existing identities stay readable and first-write-wins still applies.
  assert.equal(ledger.identityKnown('a'), true);
  assert.equal(ledger.identityKnown('b'), true);
  ledger.put({ ...result('a', 'failed') });
  assert.equal(ledger.get('a')?.status, 'success');
  assert.equal(ledger.size(), 2);
});

test('ledger: expiry cleanup is triggered by the next terminal write', () => {
  let now = 0;
  const ledger = new TaskLedger({ capacity: 3, resultTtlMs: 10, now: () => now });
  ledger.put(result('a'));
  ledger.put(result('b'));
  assert.equal(ledger.bodyCount(), 2);
  now = 100;
  ledger.put(result('c'));
  // Expired bodies were pruned while writing the new terminal; identities remain.
  assert.equal(ledger.bodyCount(), 1);
  assert.equal(ledger.size(), 3);
  assert.equal(ledger.identityKnown('a'), true);
  assert.equal(ledger.get('a'), null);
  assert.equal(ledger.get('c')?.status, 'success');
});

test('ledger: get/lookup return copies, not internal objects', () => {
  const ledger = new TaskLedger();
  ledger.put(result('t1'));
  const first = ledger.get('t1');
  assert.ok(first);
  first.status = 'failed';
  first.metrics = { tampered: 1 };
  assert.equal(ledger.get('t1')?.status, 'success');
  assert.equal(ledger.get('t1')?.metrics, undefined);
});

test('ledger: invalid results are rejected instead of stored', () => {
  const ledger = new TaskLedger();
  assert.throws(() => ledger.put({ skillId: 'x', status: 'success', durationMs: 1 } as unknown as TaskResult), TypeError);
  assert.equal(ledger.size(), 0);
});
