import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { Vec3 } from 'vec3';
import { HostTracker } from '../../src/core/hostTracker.js';
import { TaskScheduler } from '../../src/core/scheduler.js';
import {
  CompanionPresence,
  PRESENCE_SKILLS_BY_ID,
  PRESENCE_SKILL_IDS,
} from '../../src/reflex/companionPresence.js';
import {
  clearOwnedCraftingTable,
  getOwnedCraftingTable,
  noteOwnedCraftingTable,
} from '../../src/skills/craftingTable.js';
import { PRIORITY, type Observation, type SkillDefinition } from '../../src/core/types.js';

function makePresenceHarness() {
  const emitter = new EventEmitter();
  const controls: Array<[string, boolean]> = [];
  const looks: Array<{ yaw: number; pitch: number; force?: boolean }> = [];
  let feetLight = 12;
  const hostEntity: any = {
    id: 2,
    username: 'Owner',
    type: 'player',
    position: new Vec3(0, 64, 0),
    yaw: 0,
    pitch: 0,
    crouching: false,
    equipment: [],
  };
  const items: any[] = [];
  const entities: Record<number, any> = {
    1: { id: 1, username: 'Companion', position: new Vec3(0, 64, -2) },
    2: hostEntity,
  };
  const bot: any = Object.assign(emitter, {
    username: 'Companion',
    entity: entities[1],
    health: 20,
    food: 18,
    time: { timeOfDay: 6000 },
    registry: { entitiesByName: { zombie: { type: 'hostile' } } },
    players: { Owner: { username: 'Owner', entity: hostEntity } },
    entities,
    inventory: { items: () => items, slots: [] },
    setControlState(name: string, state: boolean) {
      controls.push([name, state]);
    },
    async look(yaw: number, pitch: number, force?: boolean) {
      looks.push({ yaw, pitch, force });
    },
    blockAt(pos: Vec3) {
      if (!(pos instanceof Vec3)) throw new TypeError('Vec3 required');
      return { name: 'air', light: feetLight, position: pos };
    },
  });

  const dummySkill = (id: string): SkillDefinition => ({
    id,
    title: id,
    description: id,
    interruptible: true,
    maxRuntimeMs: 5000,
    preconditions: () => ({ ok: true, reasons: [] }),
    run: async () => ({ ok: true, effectState: 'known' }),
  });

  const extraSkills = new Map<string, SkillDefinition>([
    ['place_torch', dummySkill('place_torch')],
    ['pickup_items', dummySkill('pickup_items')],
    ['attack_mob', dummySkill('attack_mob')],
    ['go_to_host', dummySkill('go_to_host')],
    ['sleep', dummySkill('sleep')],
  ]);

  const obs = (): Observation => ({
    ts: Date.now(),
    sessionId: 's-1',
    bot: {
      username: 'Companion',
      position: { x: bot.entity.position.x, y: bot.entity.position.y, z: bot.entity.position.z },
      health: bot.health,
      food: bot.food,
      oxygen: 20,
      inWater: false,
      onFire: false,
      dimension: 'overworld',
    },
    inventory: [],
    equipment: { hand: null, 'off-hand': null, head: null, torso: null, legs: null, feet: null },
    entities: [],
    currentTask: null,
    chat: [],
    host: null,
  });

  const scheduler = new TaskScheduler({
    bot,
    hostPlayer: 'Owner',
    observation: obs,
    idleCheck: () => true,
    skillLookup: (id) => PRESENCE_SKILLS_BY_ID.get(id) ?? extraSkills.get(id),
  });

  return {
    bot,
    hostEntity,
    entities,
    items,
    controls,
    looks,
    scheduler,
    setLight: (v: number) => {
      feetLight = v;
    },
  };
}

test('CompanionPresence: 0ms look on host chat and double-crouch reply on sneak-wave', async () => {
  const h = makePresenceHarness();
  let clock = 50_000;
  const tracker = new HostTracker({ bot: h.bot, hostPlayer: 'Owner', now: () => clock });
  const presence = new CompanionPresence({
    bot: h.bot,
    scheduler: h.scheduler,
    hostTracker: tracker,
    hostPlayer: 'Owner',
    now: () => clock,
  });

  // 1. Host chats -> 0ms look submitted at P4 with force=true & safe cleanupMs
  assert.equal(presence.onHostChat(), true);
  await new Promise((r) => setTimeout(r, 30));
  assert.ok(h.looks.length >= 1, 'bot turned head toward host');
  assert.equal(h.looks[0]?.force, true, 'presence look must use force=true to avoid STOP_TIMEOUT on preemption');
  assert.ok((PRESENCE_SKILLS_BY_ID.get(PRESENCE_SKILL_IDS.lookHost)?.cleanupMs ?? 0) >= 500);

  // 2. Sneak wave signal -> double crouch
  clock += 10_000;
  const accepted = presence.onSignal({
    id: 1,
    ts: clock,
    kind: 'social_cue',
    code: 'host_sneak_wave',
    summary: 'sneak wave',
  });
  assert.equal(accepted, true);
  await new Promise((r) => setTimeout(r, 550));
  const sneakPresses = h.controls.filter(([name, state]) => name === 'sneak' && state === true);
  assert.equal(sneakPresses.length, 2, 'bot replied with two crouch pulses');
});

test('CompanionPresence: steps aside when blocking host building gaze, and auto-torches in dark', async () => {
  const h = makePresenceHarness();
  let clock = 100_000;
  const tracker = new HostTracker({ bot: h.bot, hostPlayer: 'Owner', now: () => clock });
  const presence = new CompanionPresence({
    bot: h.bot,
    scheduler: h.scheduler,
    hostTracker: tracker,
    hostPlayer: 'Owner',
    now: () => clock,
  });

  const ranSkills: string[] = [];
  h.scheduler.onTaskEnd((res) => ranSkills.push(res.skillId));

  // Host is building right in front of the bot (bot at z=-2, host at z=0 looking -Z)
  for (let i = 0; i < 4; i += 1) {
    tracker.recordAction('placed', 'cobblestone');
  }
  assert.equal(presence.tick(), true);
  await new Promise((r) => setTimeout(r, 480));
  assert.equal(ranSkills.includes(PRESENCE_SKILL_IDS.stepAside), true);

  // Now dark area with torches in inventory -> auto place_torch
  clock += 20_000;
  h.hostEntity.yaw = Math.PI; // looking away now
  h.items.push({ name: 'torch', count: 8 });
  h.setLight(4);
  assert.equal(presence.tick(), true);
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(ranSkills.includes('place_torch'), true);
});

test('CompanionPresence: assists host combat target at Priority 4 and skips when busy', async () => {
  const h = makePresenceHarness();
  let clock = 200_000;
  const tracker = new HostTracker({ bot: h.bot, hostPlayer: 'Owner', now: () => clock });
  tracker.start();
  const presence = new CompanionPresence({
    bot: h.bot,
    scheduler: h.scheduler,
    hostTracker: tracker,
    hostPlayer: 'Owner',
    now: () => clock,
  });
  const ran: Array<{ skillId: string; status: string }> = [];
  h.scheduler.onTaskEnd((res) => ran.push({ skillId: res.skillId, status: res.status }));

  try {
    const zombie = { id: 99, name: 'zombie', type: 'mob', position: new Vec3(1, 64, -2), isValid: true };
    h.entities[99] = zombie;
    h.bot.emit('entitySwingArm', h.hostEntity);
    h.bot.emit('entityHurt', zombie);

    assert.equal(presence.tick(), true);
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(ran.some((r) => r.skillId === 'attack_mob' && r.status === 'success'), true);

    // When a Player task is running, onHostChat and tick must do nothing
    let releaseBusy: (() => void) | null = null;
    const busyScheduler = new TaskScheduler({
      bot: h.bot,
      hostPlayer: 'Owner',
      observation: () => ({
        ts: clock,
        sessionId: 's-1',
        bot: { username: 'Companion', position: { x: 0, y: 64, z: -2 }, health: 20, food: 18, oxygen: 20, inWater: false, onFire: false, dimension: 'overworld' },
        inventory: [],
        equipment: { hand: null, 'off-hand': null, head: null, torso: null, legs: null, feet: null },
        entities: [],
        currentTask: null,
        chat: [],
        host: null,
      }),
      idleCheck: () => true,
      skillLookup: (id) =>
        id === 'busy'
          ? {
              id: 'busy',
              title: 'busy',
              description: 'busy',
              interruptible: true,
              maxRuntimeMs: 5000,
              preconditions: () => ({ ok: true, reasons: [] }),
              run: () => new Promise((resolve) => { releaseBusy = () => resolve({ ok: true, effectState: 'known' }); }),
            }
          : PRESENCE_SKILLS_BY_ID.get(id),
    });
    busyScheduler.submit({ taskId: 'p1', skillId: 'busy', params: {}, priority: PRIORITY.Player, origin: 'player' });
    const busyPresence = new CompanionPresence({
      bot: h.bot,
      scheduler: busyScheduler,
      hostTracker: tracker,
      hostPlayer: 'Owner',
      now: () => clock,
    });
    assert.equal(busyPresence.onHostChat(), false);
    assert.equal(busyPresence.tick(), false);
    (releaseBusy as (() => void) | null)?.();
    await new Promise((r) => setTimeout(r, 20));
  } finally {
    tracker.stop();
  }
});

test('CompanionPresence: returns near host when idle with nothing to do and >7 blocks away', async () => {
  const h = makePresenceHarness();
  let clock = 300_000;
  h.hostEntity.position = new Vec3(0, 64, 12); // 14 blocks away from bot at z=-2
  const tracker = new HostTracker({ bot: h.bot, hostPlayer: 'Owner', now: () => clock });
  const presence = new CompanionPresence({
    bot: h.bot,
    scheduler: h.scheduler,
    hostTracker: tracker,
    hostPlayer: 'Owner',
    now: () => clock,
  });
  const ran: string[] = [];
  h.scheduler.onTaskEnd((res) => ran.push(res.skillId));

  // First tick starts the idle timer; after 6s idle it walks back near the host
  assert.equal(presence.tick(), false);
  clock += 6500;
  assert.equal(presence.tick(), true);
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(ran.includes('go_to_host'), true);
});

test('CompanionPresence: skips auto-torch when a torch is already nearby and packs owned crafting table when idle', async () => {
  const h = makePresenceHarness();
  let clock = 400_000;
  const world = new Map<string, string>();
  world.set('2,64,-2', 'torch');
  world.set('1,64,-2', 'crafting_table');
  const dug: string[] = [];
  h.bot.blockAt = (pos: Vec3) => {
    const key = `${Math.floor(pos.x)},${Math.floor(pos.y)},${Math.floor(pos.z)}`;
    return { name: world.get(key) ?? 'air', light: 3, position: pos };
  };
  h.bot.dig = async (block: any) => {
    dug.push(block.name);
    world.delete(`${block.position.x},${block.position.y},${block.position.z}`);
  };

  const tracker = new HostTracker({ bot: h.bot, hostPlayer: 'Owner', now: () => clock });
  const presence = new CompanionPresence({
    bot: h.bot,
    scheduler: h.scheduler,
    hostTracker: tracker,
    hostPlayer: 'Owner',
    now: () => clock,
  });
  const ran: string[] = [];
  h.scheduler.onTaskEnd((res) => ran.push(res.skillId));

  // 1. Even with torches and low block.light, existing torch 2 blocks away blocks auto-torch
  h.items.push({ name: 'torch', count: 8 });
  presence.tick();
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(ran.includes('place_torch'), false, 'must not spam torches when one is already within 7 blocks');

  // 2. Owned crafting table placed >3s ago gets packed up automatically when idle & safe
  noteOwnedCraftingTable(h.bot, { x: 1, y: 64, z: -2 }, clock - 4000);
  assert.equal(presence.tick(), true);
  await new Promise((r) => setTimeout(r, 520));
  assert.equal(ran.includes(PRESENCE_SKILL_IDS.packCraftingTable), true);
  assert.deepEqual(dug, ['crafting_table']);
  assert.equal(getOwnedCraftingTable(h.bot), null);
  clearOwnedCraftingTable(h.bot);
});

test('CompanionPresence: auto-sleeps alongside host at night after host rests on a bed and an empty bed is nearby', async () => {
  const h = makePresenceHarness();
  let clock = 500_000;
  h.bot.time = { timeOfDay: 14000 }; // night
  h.hostEntity.position = new Vec3(0, 64, 0);
  const beds = new Map<string, { name: string; occupied: boolean }>([
    // Host's bed without occupied property set yet (tests stillness-at-bed fallback >= 2.5s)
    ['0,64,0', { name: 'white_bed', occupied: false }],
    ['2,64,0', { name: 'red_bed', occupied: false }],
  ]);
  h.bot.blockAt = (pos: Vec3) => {
    const key = `${Math.floor(pos.x)},${Math.floor(pos.y)},${Math.floor(pos.z)}`;
    const bed = beds.get(key);
    if (bed) {
      return {
        name: bed.name,
        light: 12,
        position: new Vec3(Math.floor(pos.x), Math.floor(pos.y), Math.floor(pos.z)),
        getProperties: () => ({ occupied: bed.occupied }),
      };
    }
    return { name: 'air', light: 12, position: pos };
  };

  const tracker = new HostTracker({ bot: h.bot, hostPlayer: 'Owner', now: () => clock });
  const presence = new CompanionPresence({
    bot: h.bot,
    scheduler: h.scheduler,
    hostTracker: tracker,
    hostPlayer: 'Owner',
    now: () => clock,
  });
  const ran: string[] = [];
  h.scheduler.onTaskEnd((res) => ran.push(res.skillId));

  try {
    // Host stands/lies on bed at t=0 -> not yet confirmed as sleeping until >= 2.5s
    tracker.sample();
    assert.equal(tracker.buildHostSnapshot(h.bot.entity.position)?.sleeping, false);
    presence.tick();
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(ran.includes('sleep'), false, 'must not auto-sleep before host rests >= 2.5s');

    // 3 seconds later, host hasn't moved from the bed -> sleeping confirmed & Bot auto-sleeps in empty red_bed
    clock += 3000;
    tracker.sample();
    assert.equal(tracker.buildHostSnapshot(h.bot.entity.position)?.sleeping, true);
    assert.equal(presence.tick(), true);
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(ran.includes('sleep'), true);

    // Direct occupied-bed detection confirms sleeping immediately even on a fresh tracker
    beds.set('0,64,0', { name: 'white_bed', occupied: true });
    const directTracker = new HostTracker({ bot: h.bot, hostPlayer: 'Owner', now: () => clock });
    try {
      directTracker.sample();
      assert.equal(directTracker.buildHostSnapshot(h.bot.entity.position)?.sleeping, true);
    } finally {
      directTracker.stop();
    }
  } finally {
    tracker.stop();
  }
});
