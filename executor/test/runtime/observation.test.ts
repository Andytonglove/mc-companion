import assert from 'node:assert/strict';
import test from 'node:test';
import { createFakeBot, type FakeBotHarness } from '../helpers/fakeBot.js';
import { buildObservation, ChatHistory } from '../../src/core/observation.js';

function observe(harness: FakeBotHarness, opts: Partial<Parameters<typeof buildObservation>[1]> = {}) {
  return buildObservation(harness.bot, {
    hostPlayer: 'Owner',
    sessionId: () => 'session-test',
    now: () => 1234,
    ...opts,
  });
}

test('observation reports the documented shape and metadata', () => {
  const harness = createFakeBot({ position: { x: 1, y: 70, z: 2 }, health: 18, food: 15, oxygen: 12 });
  harness.setInventory([{ name: 'oak_log', count: 5 }]);
  const observation = observe(harness, { entityRadius: 8, maxEntities: 4 });
  assert.equal(observation.ts, 1234);
  assert.equal(observation.sessionId, 'session-test');
  assert.equal(observation.bot.username, 'Companion');
  assert.deepEqual(observation.bot.position, { x: 1, y: 70, z: 2 });
  assert.equal(observation.bot.health, 18);
  assert.equal(observation.bot.food, 15);
  assert.equal(observation.bot.oxygen, 12);
  assert.equal(observation.bot.dimension, 'minecraft:overworld');
  assert.equal(observation.currentTask, null);
  assert.deepEqual(observation.chat, []);
});

test('inventory is one entry per stack: no cross-slot aggregation', () => {
  const harness = createFakeBot();
  harness.setInventory([{ name: 'oak_log', count: 70 }]);
  const observation = observe(harness);
  const logs = observation.inventory.filter((stack) => stack.name === 'oak_log');
  assert.equal(logs.length, 2, 'a 70-stack splits into 64 + 6 and stays as two entries');
  assert.deepEqual(
    logs.map((stack) => stack.count),
    [64, 6],
    'counts are sorted descending',
  );
});

test('equipment exposes the actual slot names', async () => {
  const harness = createFakeBot();
  harness.setInventory([
    { name: 'iron_sword', count: 1 },
    { name: 'shield', count: 1 },
    { name: 'iron_chestplate', count: 1 },
  ]);
  const sword = harness.bot.inventory.items().find((item: any) => item.name === 'iron_sword');
  const shield = harness.bot.inventory.items().find((item: any) => item.name === 'shield');
  const chest = harness.bot.inventory.items().find((item: any) => item.name === 'iron_chestplate');
  await harness.bot.equip(sword, 'hand');
  await harness.bot.equip(shield, 'off-hand');
  await harness.bot.equip(chest, 'torso');
  const observation = observe(harness);
  assert.equal(observation.equipment.hand, 'iron_sword');
  assert.equal(observation.equipment['off-hand'], 'shield');
  assert.equal(observation.equipment.torso, 'iron_chestplate');
  assert.equal(observation.equipment.head, null);
});

test('onFire is null when the entity flag is unreadable, never false', () => {
  const harness = createFakeBot();
  delete (harness.bot as any).entity.onFire;
  (harness.bot as any).entity.metadata = [];
  const logs: string[] = [];
  const observation = observe(harness, { log: (message) => logs.push(message) });
  assert.equal(observation.bot.onFire, null);
  assert.ok(logs.some((line) => line.includes('onFire')));

  // A readable metadata bit is honoured.
  (harness.bot as any).entity.metadata = [1];
  assert.equal(observe(harness).bot.onFire, true);
  (harness.bot as any).entity.metadata = [0];
  assert.equal(observe(harness).bot.onFire, false);
});

test('entities are categorized, radius filtered, sorted and capped', () => {
  const harness = createFakeBot({ position: { x: 0, y: 64, z: 0 } });
  const nearZombie = harness.spawnEntity({ name: 'zombie', type: 'mob', position: { x: 1, y: 64, z: 0 } });
  harness.spawnEntity({ name: 'cow', type: 'mob', position: { x: 3, y: 64, z: 0 } });
  harness.spawnEntity({ name: 'Player2', type: 'player', username: 'Player2', position: { x: 5, y: 64, z: 0 } });
  harness.spawnEntity({ name: 'creeper', type: 'mob', position: { x: 40, y: 64, z: 0 } });
  const observation = observe(harness, { entityRadius: 10, maxEntities: 2 });
  assert.equal(observation.entities.length, 2);
  assert.equal(observation.entities[0]?.id, nearZombie.id);
  assert.equal(observation.entities[0]?.category, 'hostile');
  assert.ok(observation.entities[0]!.distance < observation.entities[1]!.distance);
  const all = observe(harness, { entityRadius: 10, maxEntities: 10 }).entities;
  assert.deepEqual(all.map((entity) => entity.category).sort(), ['hostile', 'passive', 'player']);
});

test('currentTask, chat history and host presence are injected', () => {
  const harness = createFakeBot({ hostPosition: { x: 4, y: 64, z: 0 } });
  const chat = new ChatHistory(3);
  chat.push('Owner', 'hello');
  chat.push('Other', 'hi');
  const observation = observe(harness, {
    chat,
    currentTask: () => ({ taskId: 't1', skillId: 'follow', startedAt: 99, priority: 1, origin: 'player' }),
  });
  assert.deepEqual(observation.currentTask, {
    taskId: 't1',
    skillId: 'follow',
    startedAt: 99,
    priority: 1,
    origin: 'player',
  });
  assert.deepEqual(observation.chat.map((line) => `${line.username}:${line.message}`), ['Owner:hello', 'Other:hi']);
  assert.deepEqual(observation.host, {
    username: 'Owner',
    present: true,
    position: { x: 4, y: 64, z: 0 },
    distance: 4,
  });
});

test('ChatHistory is bounded and clears', () => {
  const chat = new ChatHistory(2);
  chat.push('a', '1');
  chat.push('b', '2');
  chat.push('c', '3');
  assert.deepEqual(chat.recent().map((line) => line.message), ['2', '3']);
  assert.deepEqual(chat.recent(1).map((line) => line.message), ['3']);
  assert.equal(chat.recent(10).length, 2);
  chat.clear();
  assert.equal(chat.size(), 0);
});

test('unreadable optional fields degrade with a log instead of throwing', () => {
  const harness = createFakeBot();
  (harness.bot as any).health = NaN;
  (harness.bot as any).food = undefined;
  const logs: string[] = [];
  const observation = observe(harness, { log: (message) => logs.push(message) });
  assert.equal(observation.bot.health, 0);
  assert.equal(observation.bot.food, 0);
  assert.ok(logs.length >= 2);
});
