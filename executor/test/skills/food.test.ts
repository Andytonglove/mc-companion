/**
 * food lookup / core eat tests (spec 5.2/7.1).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot } from '../helpers/fakeBot.js';
import { eatIfPossible, findFood } from '../../src/skills/food.js';
import { makeContext, runWithTimeout } from './skillCtx.js';

test('findFood: picks the best hunger value in the inventory', () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'apple', count: 3 },
      { name: 'bread', count: 2 },
      { name: 'cooked_beef', count: 1 },
    ],
  });
  const food = findFood(harness.bot);
  assert.ok(food, 'expected food to be found');
  assert.equal(food.name, 'cooked_beef');
});

test('findFood: breaks hunger ties by saturation and ignores non-food', () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'stone', count: 64 },
      { name: 'golden_carrot', count: 1 },
      { name: 'cooked_chicken', count: 1 },
    ],
  });
  const food = findFood(harness.bot);
  assert.ok(food);
  // golden_carrot and cooked_chicken both restore 6 hunger; golden_carrot has
  // more saturation (172.8 vs 86.4) in 1.21.6, so it wins the tie-break.
  assert.equal(food.name, 'golden_carrot');
});

test('findFood: returns null without food', () => {
  const harness = createFakeBot({ inventory: [{ name: 'stone', count: 5 }] });
  assert.equal(findFood(harness.bot), null);
  assert.equal(findFood(createFakeBot().bot), null);
});

test('eatIfPossible: no food is a quick, safe failure', async () => {
  const harness = createFakeBot({ food: 12, inventory: [{ name: 'stone', count: 5 }] });
  const context = makeContext(harness);
  const result = await runWithTimeout(eatIfPossible(context.ctx, context.signal), 1000, 'eat no food');
  assert.deepEqual(result, { ok: false, reason: 'no_food' });
  assert.equal(harness.calls.equip.length, 0);
  assert.equal(harness.calls.consume.length, 0);
});

test('eatIfPossible: equips, consumes and re-reads the food level', async () => {
  const harness = createFakeBot({ food: 14, inventory: [{ name: 'cooked_beef', count: 1 }] });
  const context = makeContext(harness);
  const result = await runWithTimeout(eatIfPossible(context.ctx, context.signal), 2000, 'eat');
  assert.equal(result.ok, true, result.reason ?? 'run failed');
  assert.equal(harness.calls.equip.length, 1);
  assert.equal(harness.calls.equip[0]?.name, 'cooked_beef');
  assert.equal(harness.calls.equip[0]?.destination, 'hand');
  assert.deepEqual(harness.calls.consume, ['cooked_beef']);
  assert.ok(harness.bot.food > 14, `food level should rise, got ${harness.bot.food}`);
  assert.equal(harness.countItem('cooked_beef'), 0);
  assert.ok(context.labels.includes('equip'));
  assert.ok(context.labels.includes('consume'));
});

test('eatIfPossible: refuses to eat at full hunger', async () => {
  const harness = createFakeBot({ food: 20, inventory: [{ name: 'apple', count: 2 }] });
  const context = makeContext(harness);
  const result = await runWithTimeout(eatIfPossible(context.ctx, context.signal), 1000, 'eat full');
  assert.deepEqual(result, { ok: false, reason: 'not_hungry' });
  assert.equal(harness.calls.consume.length, 0);
});

test('eatIfPossible: consume failure is reported not thrown', async () => {
  const harness = createFakeBot({ food: 10, inventory: [{ name: 'apple', count: 2 }] });
  harness.script.fail.consume = new Error('consume exploded');
  const context = makeContext(harness);
  const result = await runWithTimeout(eatIfPossible(context.ctx, context.signal), 2000, 'eat failure');
  assert.equal(result.ok, false);
  assert.match(result.reason ?? '', /consume_failed/);
  assert.equal(harness.bot.food, 10, 'a failed consume must not fake a hunger gain');
  assert.equal(harness.calls.consume.length, 0);
});

test('eatIfPossible: aborted before eating throws AbortError', async () => {
  const harness = createFakeBot({ food: 10, inventory: [{ name: 'apple', count: 1 }] });
  const context = makeContext(harness);
  context.controller.abort(new Error('stop'));
  await assert.rejects(
    runWithTimeout(eatIfPossible(context.ctx, context.signal), 1000, 'eat abort'),
    (error: unknown) => error instanceof Error && error.name === 'AbortError',
  );
  assert.equal(harness.calls.consume.length, 0);
});
