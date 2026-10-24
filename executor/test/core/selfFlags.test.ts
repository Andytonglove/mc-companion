import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SelfFlags } from '../../src/core/selfFlags.js';

test('selfFlags: true/false/null are kept distinct', () => {
  const flags = new SelfFlags();
  flags.set('onFire', null);
  flags.set('inWater', false);
  flags.set('lowOxygen', true);
  assert.equal(flags.get('onFire'), null);
  assert.equal(flags.has('onFire'), true);
  assert.equal(flags.get('inWater'), false);
  assert.equal(flags.get('lowOxygen'), true);
  assert.equal(flags.get('never-set'), null);
  assert.equal(flags.has('never-set'), false);
});

test('selfFlags: snapshot copies values and clear resets', () => {
  const flags = new SelfFlags();
  flags.set('a', true);
  flags.set('b', null);
  const snapshot = flags.snapshot();
  assert.deepEqual(snapshot, { a: true, b: null });
  snapshot.a = false;
  assert.equal(flags.get('a'), true);
  flags.clear();
  assert.deepEqual(flags.snapshot(), {});
  assert.equal(flags.has('a'), false);
});

test('selfFlags: set validates name and tri-state value', () => {
  const flags = new SelfFlags();
  assert.throws(() => flags.set('', true), TypeError);
  assert.throws(() => flags.set('x', 1 as unknown as boolean), TypeError);
  assert.throws(() => flags.set('x', 'true' as unknown as boolean), TypeError);
});
