import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { Vec3 } from 'vec3';
import { HostTracker, computeHostGaze, dayPhaseFromTime } from '../../src/core/hostTracker.js';
import { buildObservation } from '../../src/core/observation.js';

function makeTrackerBot() {
  const emitter = new EventEmitter();
  const blocks = new Map<string, { name: string; light?: number }>();
  const hostEntity: any = {
    id: 2,
    username: 'Owner',
    type: 'player',
    position: new Vec3(0, 64, 0),
    yaw: 0, // faces -Z in mineflayer
    pitch: 0,
    heldItem: { name: 'stone_pickaxe' },
    equipment: [{ name: 'stone_pickaxe' }, { name: 'torch' }, null, null, { name: 'iron_chestplate' }, null],
    crouching: false,
    sprinting: false,
  };
  const bot: any = Object.assign(emitter, {
    username: 'Companion',
    entity: {
      id: 1,
      username: 'Companion',
      position: new Vec3(0, 64, -3),
      onFire: false,
      isInWater: false,
    },
    health: 20,
    food: 18,
    oxygenLevel: 20,
    game: { dimension: 'overworld' },
    time: { timeOfDay: 6000 },
    players: {
      Owner: { username: 'Owner', entity: hostEntity },
    },
    entities: {
      1: { id: 1, username: 'Companion', position: new Vec3(0, 64, -3) },
      2: hostEntity,
    },
    inventory: {
      items: () => [{ name: 'oak_log', count: 8 }],
      slots: [],
    },
    blockAt(pos: Vec3) {
      if (!(pos instanceof Vec3)) throw new TypeError('blockAt requires Vec3');
      const key = `${Math.floor(pos.x)},${Math.floor(pos.y)},${Math.floor(pos.z)}`;
      const entry = blocks.get(key) ?? { name: 'air', light: 12 };
      return { name: entry.name, light: entry.light ?? 12, position: new Vec3(Math.floor(pos.x), Math.floor(pos.y), Math.floor(pos.z)) };
    },
    setBlock(x: number, y: number, z: number, name: string, light = 12) {
      blocks.set(`${x},${y},${z}`, { name, light });
    },
  });
  return { bot, hostEntity };
}

test('dayPhaseFromTime classifies dawn, day, dusk and night', () => {
  assert.equal(dayPhaseFromTime(500), 'dawn');
  assert.equal(dayPhaseFromTime(6000), 'day');
  assert.equal(dayPhaseFromTime(12000), 'dusk');
  assert.equal(dayPhaseFromTime(15000), 'night');
  assert.equal(dayPhaseFromTime(23500), 'dawn');
  assert.equal(dayPhaseFromTime(undefined), 'unknown');
});

test('computeHostGaze detects lookingAtBot and raycasted block', () => {
  const { bot, hostEntity } = makeTrackerBot();
  // Host at (0, 64, 0) yaw=0 looks along -Z, where bot stands at (0, 64, -3)
  bot.setBlock(0, 65, -2, 'iron_ore');
  const gaze = computeHostGaze(bot, hostEntity, false);
  assert.equal(gaze.lookingAtBot, true);
  assert.equal(gaze.gazeTarget?.kind, 'block');
  assert.equal(gaze.gazeTarget?.name, 'iron_ore');
  assert.deepEqual(gaze.gazeTarget?.position, { x: 0, y: 65, z: -2 });
});

test('HostTracker aggregates 60s timeline, detects activity shift, sneak-wave, dusk and change-gated heartbeat', () => {
  const { bot, hostEntity } = makeTrackerBot();
  let clock = 100_000;
  const tracker = new HostTracker({
    bot,
    hostPlayer: 'Owner',
    now: () => clock,
    heartbeatMs: 45_000,
    signalCooldownMs: 1_000,
  });
  tracker.start();
  try {
    // 1. Digging 6 dirt + placing 2 stepping-stone dirt must stay `mining`, NOT `building`
    for (let i = 0; i < 6; i += 1) {
      clock += 500;
      bot.emit(
        'blockUpdate',
        { name: 'dirt', position: new Vec3(1 + i, 63, 0) },
        { name: 'air', position: new Vec3(1 + i, 63, 0) },
      );
    }
    for (let i = 0; i < 2; i += 1) {
      clock += 500;
      bot.emit(
        'blockUpdate',
        { name: 'air', position: new Vec3(1 + i, 64, 1) },
        { name: 'dirt', position: new Vec3(1 + i, 64, 1) },
      );
    }
    tracker.sample();
    assert.equal(
      buildObservation(bot, { hostPlayer: 'Owner', sessionId: () => 's-1', hostTracker: tracker, now: () => clock }).host
        ?.activity,
      'mining',
    );

    // Advance past 20s window, then place 4 cobblestone blocks -> shifts to building
    clock += 22_000;
    for (let i = 0; i < 4; i += 1) {
      clock += 1000;
      bot.emit(
        'blockUpdate',
        { name: 'air', position: new Vec3(1 + i, 64, 0) },
        { name: 'cobblestone', position: new Vec3(1 + i, 64, 0) },
      );
    }
    tracker.sample();
    const obs = buildObservation(bot, {
      hostPlayer: 'Owner',
      sessionId: () => 's-1',
      hostTracker: tracker,
      now: () => clock,
    });
    assert.equal(obs.host?.activity, 'building');
    assert.equal(obs.host?.heldItem, 'stone_pickaxe');
    assert.equal(obs.host?.armor?.torso, 'iron_chestplate');
    assert.equal(obs.host?.timeline?.some((line) => line.includes('放置 cobblestone x4')), true);
    assert.equal(obs.world?.dayPhase, 'day');

    let page = tracker.signalsAfter(0);
    assert.equal(page.signals.some((s) => s.kind === 'activity_shift' && s.code === 'activity_building'), true);

    // 2. Host double-sneaks near bot -> social_cue host_sneak_wave
    clock += 500;
    hostEntity.crouching = true;
    tracker.sample();
    clock += 300;
    hostEntity.crouching = false;
    tracker.sample();
    clock += 300;
    hostEntity.crouching = true;
    tracker.sample();
    hostEntity.crouching = false;
    page = tracker.signalsAfter(page.nextCursor);
    assert.equal(page.signals.some((s) => s.kind === 'social_cue' && s.code === 'host_sneak_wave'), true);

    // 3. Time transitions to dusk -> world_transition phase_dusk
    clock += 2000;
    bot.time.timeOfDay = 12000;
    tracker.sample();
    page = tracker.signalsAfter(page.nextCursor);
    assert.equal(page.signals.some((s) => s.kind === 'world_transition' && s.code === 'phase_dusk'), true);

    // 4. AFK period with zero changes -> heartbeat stays silent!
    clock += 50_000; // primes fingerprint at first heartbeat after earlier changes
    tracker.sample();
    page = tracker.signalsAfter(page.nextCursor);
    const cursorAfterChangeBeat = page.nextCursor;

    // Now truly static for another 50s -> NO change_heartbeat emitted
    clock += 50_000;
    tracker.sample();
    const staticPage = tracker.signalsAfter(cursorAfterChangeBeat);
    assert.equal(staticPage.signals.some((s) => s.kind === 'change_heartbeat'), false);

    // 5. Vanilla death system message for host -> coop_milestone host_died with last host coords
    hostEntity.position = { x: 88, y: 24, z: 192 };
    tracker.sample();
    const beforeDeathCursor = tracker.signalsAfter(0).nextCursor;
    bot.emit('message', {
      translate: 'death.attack.arrow',
      with: [{ text: 'Owner' }, { text: 'Skeleton' }],
      toString: () => 'Owner was shot by Skeleton',
    });
    const deathPage = tracker.signalsAfter(beforeDeathCursor);
    const deathSig = deathPage.signals.find((s) => s.kind === 'coop_milestone' && s.code === 'host_died');
    assert.ok(deathSig, 'host_died signal emitted on vanilla death message');
    assert.deepEqual((deathSig?.data as any)?.position, { x: 88, y: 24, z: 192 });
  } finally {
    tracker.stop();
  }
});
