/**
 * give_item / drop_item: toss attribution, inventory proof and conservative
 * effect states (spec 7.3).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createFakeBot, registry, type FakeBotHarness } from '../helpers/fakeBot.js';
import type { SkillContext } from '../../src/core/types.js';
import { giveItemSkill, dropItemSkill } from '../../src/skills/items.js';

function makeCtx(bot: any, hostPlayer = 'Owner'): SkillContext {
  return {
    bot,
    hostPlayer,
    shared: new Map(),
    observation: () => ({}) as any,
    log: () => {},
    telemetry: { mark: () => {} },
    track: <T>(promise: Promise<T>): Promise<T> => promise,
  };
}

function hostEntity(harness: FakeBotHarness): any {
  return harness.bot.players.Owner.entity;
}

function itemEntitySpec(harness: FakeBotHarness, name: string, position: { x: number; y: number; z: number }): any {
  return harness.spawnEntity({
    name: 'item',
    type: 'object',
    position,
    metadata: [registry.itemsByName[name].id],
  });
}

/** Delivers every newly spawned item from the toss, optionally only the first. */
function deliverNewItems(
  harness: FakeBotHarness,
  options: { onlyFirst?: boolean; collector?: any; skip?: number } = {},
): void {
  let seen = 0;
  harness.emitter.on('entitySpawn', (entity: any) => {
    if (!entity || entity.name !== 'item') return;
    seen += 1;
    if (options.skip && seen <= options.skip) {
      setTimeout(() => harness.emitter.emit('entityGone', entity), 10);
      return;
    }
    if (options.onlyFirst && seen > 1) {
      setTimeout(() => harness.emitter.emit('entityGone', entity), 10);
      return;
    }
    const collector = options.collector ?? hostEntity(harness);
    setTimeout(() => {
      harness.emitter.emit('playerCollect', collector, entity);
      harness.emitter.emit('entityGone', entity);
      delete harness.bot.entities[entity.id];
    }, 10);
  });
}

test('give_item: full stack delivered when host collects the new entity', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 5 }] });
  deliverNewItems(harness);
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'oak_log' }, new AbortController().signal);
  assert.equal(result.ok, true);
  assert.equal(result.effectState, 'known');
  assert.equal(result.retrySafe, false);
  const data = result.data as any;
  assert.equal(data.kind, 'delivered');
  assert.equal(data.requestedCount, 1);
  assert.equal(data.droppedCount, 1);
  assert.equal(data.deliveredCount, 1);
  assert.equal(data.remainingCount, 0);
  assert.equal(data.recipient, 'Owner');
  assert.deepEqual(data.deliveredItems, [{ name: 'oak_log', count: 1 }]);
  assert.equal(harness.calls.toss.length, 1);
  assert.equal(harness.countItem('oak_log'), 4);
});

test('give_item: count=all binds the start-of-operation total', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 70 }] });
  deliverNewItems(harness);
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'oak_log', all: true }, new AbortController().signal);
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.all, true);
  assert.equal(data.requestedCount, 70);
  assert.equal(data.deliveredCount, 70);
  assert.equal(harness.calls.toss.length, 2);
  assert.equal(harness.countItem('oak_log'), 0);
});

test('give_item: old ground items never count as delivery', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 2 }] });
  const old = itemEntitySpec(harness, 'oak_log', { x: 10, y: 64, z: 10 });
  deliverNewItems(harness);
  // Pretend the host also collected the unrelated old entity.
  setTimeout(() => {
    harness.emitter.emit('playerCollect', hostEntity(harness), old);
    harness.emitter.emit('entityGone', old);
  }, 5);
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'oak_log' }, new AbortController().signal);
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.deliveredCount, 1);
  assert.equal(data.deliveredItems.length, 1);
});

test('give_item: partial host pickup reports remainingCount', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 70 }] });
  deliverNewItems(harness, { onlyFirst: true });
  const result = await giveItemSkill.run(
    makeCtx(harness.bot),
    { item: 'oak_log', count: 70 },
    new AbortController().signal,
  );
  assert.equal(result.ok, true);
  assert.equal(result.reason, 'partial_delivery');
  const data = result.data as any;
  assert.equal(data.droppedCount, 70);
  assert.equal(data.deliveredCount, 64);
  assert.equal(data.remainingCount, 6);
});

test('give_item: confirmed inventory decrease caps deliveredCount', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 3 }] });
  const toss = harness.bot.toss;
  harness.bot.toss = async (itemType: number, metadata: number | null, count?: number) => {
    // Spawn the entity and let the host collect it, but never decrease the
    // inventory: the delivery must stay uncounted.
    harness.spawnEntity({
      name: 'item',
      type: 'object',
      item: 'oak_log',
      position: { ...harness.bot.entity.position },
      metadata: [itemType],
    });
    void metadata;
    void count;
  };
  deliverNewItems(harness);
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'oak_log' }, new AbortController().signal);
  harness.bot.toss = toss;
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'delivery_unconfirmed');
  assert.equal(result.effectState, 'unknown');
  assert.equal(result.retrySafe, false);
  assert.equal((result.data as any).deliveredCount, 0);
});

test('give_item: count with all=true is rejected before any toss', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 2 }] });
  const result = await giveItemSkill.run(
    makeCtx(harness.bot),
    { item: 'oak_log', count: 1, all: true },
    new AbortController().signal,
  );
  assert.equal(result.ok, false);
  assert.match(String(result.reason), /count must be omitted/);
  assert.equal(harness.calls.toss.length, 0);
});

test('give_item: another player pickup is not delivery', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 2 }] });
  deliverNewItems(harness, { collector: { username: 'Thief', position: { x: 1, y: 64, z: 1 } } });
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'oak_log' }, new AbortController().signal);
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'delivery_unconfirmed');
  assert.equal((result.data as any).deliveredCount, 0);
});

test('give_item: native toss timeout leaves an unknown, non-retryable effect', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 2 }] });
  harness.script.fail.toss = new Error('toss timeout');
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'oak_log' }, new AbortController().signal);
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'toss_timeout');
  assert.equal(result.effectState, 'unknown');
  assert.equal(result.retrySafe, false);
  assert.equal((result.data as any).kind, 'delivered');
});

test('give_item: insufficient items fails before tossing', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 1 }] });
  const result = await giveItemSkill.run(
    makeCtx(harness.bot),
    { item: 'oak_log', count: 5 },
    new AbortController().signal,
  );
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'insufficient_items');
  assert.equal(harness.calls.toss.length, 0);
});

test('drop_item: toss settle + inventory decrease is enough; no host claim', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'apple', count: 4 }] });
  const result = await dropItemSkill.run(makeCtx(harness.bot), { item: 'apple', count: 3 }, new AbortController().signal);
  assert.equal(result.ok, true);
  const data = result.data as any;
  assert.equal(data.kind, 'dropped');
  assert.equal(data.droppedCount, 3);
  assert.equal(data.deliveredCount, 0);
  assert.equal(data.recipient, undefined);
  assert.equal(harness.countItem('apple'), 1);
  assert.equal(harness.calls.toss.length, 1);
});

test('drop_item: missing matching items fails without a toss', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'apple', count: 1 }] });
  const result = await dropItemSkill.run(makeCtx(harness.bot), { item: 'oak_log' }, new AbortController().signal);
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'no_items');
  assert.equal(harness.calls.toss.length, 0);
});

test('drop_item: toss timeout keeps effectState unknown', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'apple', count: 1 }] });
  harness.script.fail.toss = new Error('socket hang up');
  const result = await dropItemSkill.run(makeCtx(harness.bot), { item: 'apple' }, new AbortController().signal);
  assert.equal(result.ok, false);
  assert.equal(result.effectState, 'unknown');
  assert.equal(result.retrySafe, false);
});

test('give_item: item group selector matches logs and never planks', async () => {
  const harness = createFakeBot({
    inventory: [
      { name: 'oak_log', count: 2 },
      { name: 'oak_planks', count: 7 },
    ],
  });
  deliverNewItems(harness);
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'wood', all: true }, new AbortController().signal);
  assert.equal(result.ok, true);
  assert.equal((result.data as any).deliveredCount, 2);
  assert.equal(harness.countItem('oak_planks'), 7);
});

test('give_item: raw collect packet pickupItemCount counts without entityGone', async () => {
  const { EventEmitter } = await import('node:events');
  const harness = createFakeBot({ inventory: [{ name: 'oak_log', count: 3 }] });
  const client = new EventEmitter();
  (harness.bot as any)._client = client;
  harness.bot.players.Owner.entity.id = 555;
  harness.emitter.on('entitySpawn', (entity: any) => {
    if (!entity || entity.name !== 'item') return;
    setTimeout(() => {
      client.emit('collect', {
        collectedEntityId: entity.id,
        collectorEntityId: 555,
        pickupItemCount: 1,
      });
    }, 10);
  });
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'oak_log' }, new AbortController().signal);
  assert.equal(result.ok, true);
  assert.equal((result.data as any).deliveredCount, 1);
});

test('give_item: confirms delivery when MC 1.21.6 entitySpawn arrives before entityUpdate metadata', async () => {
  const harness = createFakeBot({ inventory: [{ name: 'iron_sword', count: 1 }] });
  const swordId = registry.itemsByName['iron_sword'].id;
  // Override bot.toss to mimic 1.21.6 split packets:
  // 1) entitySpawn with empty metadata -> 2) entityUpdate with metadata[8] slot -> 3) playerCollect + entityGone
  harness.bot.toss = async (itemType: number, _metadata: number | null, count = 1) => {
    harness.removeItem('iron_sword', count);
    const entity: any = {
      id: 9001,
      name: 'item',
      type: 'object',
      position: { ...harness.bot.entity.position },
      metadata: [],
    };
    harness.bot.entities[entity.id] = entity;
    harness.emitter.emit('entitySpawn', entity);
    setTimeout(() => {
      entity.metadata = [];
      entity.metadata[8] = { present: true, itemId: itemType || swordId, itemCount: count };
      harness.emitter.emit('entityUpdate', entity);
    }, 5);
    setTimeout(() => {
      harness.emitter.emit('playerCollect', hostEntity(harness), entity);
      harness.emitter.emit('entityGone', entity);
      delete harness.bot.entities[entity.id];
    }, 15);
  };
  const result = await giveItemSkill.run(makeCtx(harness.bot), { item: 'iron_sword' }, new AbortController().signal);
  assert.equal(result.ok, true);
  assert.equal((result.data as any).deliveredCount, 1);
});
