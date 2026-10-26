import assert from 'node:assert/strict';
import test from 'node:test';
import { createFakeBot, Vec3, type FakeBotHarness } from '../helpers/fakeBot.js';
import {
  RlConflictError,
  RlEpisodeController,
  createLcg,
  lcgSpawn,
  type RlControllerDeps,
} from '../../src/rl/controller.js';
import { rlCombatEpisodeSkill } from '../../src/rl/episodeSkill.js';
import { FakeRcon, FakeScheduler } from '../runtime/fakes.js';

const TARGET_UUID = '123e4567-e89b-12d3-a456-426614174000';
const CLIENT = 'client-AAAAAAAA';

interface RlHarness {
  botHarness: FakeBotHarness;
  controller: RlEpisodeController;
  scheduler: FakeScheduler;
  rcon: FakeRcon;
  spawn: { x: number; z: number } | null;
  targetEntity: any;
  failEquipment: boolean;
  failHealth: boolean;
  duplicateTarget: boolean;
  close(): void;
}

function createHarness(options: Partial<Pick<RlHarness, 'failEquipment' | 'failHealth' | 'duplicateTarget'>> & {
  now?: () => number;
  maxEpisodeWallMs?: number;
} = {}): RlHarness {
  const botHarness = createFakeBot({
    username: 'RLFighter',
    hostPlayer: 'RLFighter',
    position: { x: 0.5, y: 80, z: 0.5 },
    health: 20,
    food: 20,
  });
  // Explicit respawn is required by the controller contract.
  let respawnCalls = 0;
  (botHarness.bot as any).respawn = async () => {
    respawnCalls += 1;
    botHarness.setHealth(20);
  };
  (botHarness.bot as any).respawnCalls = () => respawnCalls;

  const scheduler = new FakeScheduler({
    bot: botHarness.bot,
    hostPlayer: 'RLFighter',
    autoRun: true,
    skills: [rlCombatEpisodeSkill],
  });
  const rcon = new FakeRcon();
  const state: RlHarness = {
    botHarness,
    controller: null as unknown as RlEpisodeController,
    scheduler,
    rcon,
    spawn: null,
    targetEntity: null,
    failEquipment: options.failEquipment ?? false,
    failHealth: options.failHealth ?? false,
    duplicateTarget: options.duplicateTarget ?? false,
    close() {
      this.controller?.close();
    },
  };

  rcon.handler = (command: string): string => {
    if (command.startsWith('kill @e[tag=mc_rl_target]')) return 'Killed 1 entity';
    if (command.startsWith('kill @e[type=minecraft:item')) return 'Killed 0 entities';
    // Arena preparation (spec 10.1) runs once before the first episode.
    if (command.startsWith('gamerule ')) return 'set';
    if (command.startsWith('time set ')) return 'Set the time';
    if (command.startsWith('weather ')) return 'Set the weather';
    if (command.startsWith('difficulty ')) return 'Set difficulty';
    if (command.startsWith('setworldspawn ')) return 'Set the world spawn point';
    if (command.startsWith('forceload ')) return 'Added chunk';
    if (command.startsWith('fill ')) return 'Successfully filled 0 block(s)';
    if (command.startsWith('data merge entity ')) return 'Modified entity data';
    if (command.startsWith('execute if block')) return 'Test passed';
    if (command.startsWith('spawnpoint ')) return 'Set spawn point';
    if (command.startsWith('effect clear')) return '';
    if (command.startsWith('gamemode')) return 'Set gamemode';
    if (command.startsWith('tp ')) {
      const match = /^tp \S+ (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)/.exec(command);
      botHarness.bot.entity.position = match
        ? new Vec3(Number(match[1]), Number(match[2]), Number(match[3]))
        : new Vec3(0.5, 80, 0.5);
      return 'Teleported';
    }
    if (command.startsWith('effect give')) return 'Applied effect';
    if (command.startsWith('clear ')) {
      botHarness.setInventory([]);
      return 'Removed 0 items';
    }
    if (command.startsWith('give ')) {
      const match = /^give \S+ minecraft:(\S+) \d+$/.exec(command);
      if (match) botHarness.addItem(match[1] as string, 1);
      return 'Gave item';
    }
    if (command.startsWith('summon ')) {
      const match = /^summon minecraft:zombie ([\d.-]+) 80 ([\d.-]+)/.exec(command);
      assert.ok(match, `unexpected summon command: ${command}`);
      const spawn = { x: Number(match[1]), z: Number(match[2]) };
      state.spawn = spawn;
      state.targetEntity = botHarness.spawnEntity({
        name: 'zombie',
        type: 'mob',
        position: { x: spawn.x, y: 80, z: spawn.z },
        health: 20,
      });
      if (state.duplicateTarget) {
        botHarness.spawnEntity({
          name: 'zombie',
          type: 'mob',
          position: { x: spawn.x + 0.2, y: 80, z: spawn.z + 0.2 },
          health: 20,
        });
      }
      return 'Summoned new Zombie';
    }
    if (command.startsWith('item replace')) return 'Replaced a slot';
    if (command.startsWith('data get entity')) {
      if (command.endsWith('UUID')) return `RLFighter has the following entity data: "${TARGET_UUID}"`;
      if (command.endsWith('Pos')) {
        const spawn = state.spawn ?? { x: 0.5, z: 0.5 };
        return `RLFighter has the following entity data: [${spawn.x}d, 80.0d, ${spawn.z}d]`;
      }
      if (command.endsWith('equipment')) {
        if (state.failEquipment) return 'RLFighter has the following entity data: {}';
        return 'RLFighter has the following entity data: {mainhand: {id: "minecraft:iron_sword"}, offhand: {id: "minecraft:shield"}}';
      }
      if (command.endsWith('Health')) {
        if (state.failHealth) return 'No entity was found';
        return `RLFighter has the following entity data: ${state.targetEntity ? '20.0f' : '0.0f'}`;
      }
    }
    throw new Error(`unexpected RCON command: ${command}`);
  };

  const deps: RlControllerDeps = {
    bot: botHarness.bot,
    scheduler,
    rcon,
    playerName: 'RLFighter',
    now: options.now,
    maxEpisodeWallMs: options.maxEpisodeWallMs,
    log: () => undefined,
  };
  state.controller = new RlEpisodeController(deps);
  return state;
}

function placeTargetForAttack(harness: RlHarness): void {
  const target = harness.targetEntity;
  assert.ok(target);
  target.position = new Vec3(2.5, 80, 0.5);
  const yaw = Math.atan2(-(2.5 - 0.5), -(0.5 - 0.5));
  const pitchTarget = Math.atan2(0 + 0.55 * 1.95 - 1.62, 2);
  harness.botHarness.bot.entity.yaw = yaw;
  harness.botHarness.bot.entity.pitch = pitchTarget;
}

const neutral = [0, 0, 0, 0, 0, 0, 0, 0];
const attack = [0, 0, 0, 0, 1, 0, 0, 0];

test('LCG is deterministic and spawn geometry matches the spec formula', () => {
  const first = createLcg(42);
  const values = [first(), first(), first()];
  let state = 42 >>> 0;
  const expected: number[] = [];
  for (let i = 0; i < 3; i += 1) {
    state = (1664525 * state + 1013904223) >>> 0;
    expected.push(state / 2 ** 32);
  }
  assert.deepEqual(values, expected);

  const a = lcgSpawn(42);
  const b = lcgSpawn(42);
  assert.deepEqual(a, b);
  assert.notDeepEqual(lcgSpawn(42), lcgSpawn(43));
  const radius = Math.hypot(a.x - 0.5, a.z - 0.5);
  assert.ok(radius >= 2.49 && radius <= 4.01, `radius ${radius} outside [2.5, 4]`);
  assert.equal(a.y, 80);
  assert.equal(a.x, Math.round(a.x * 10000) / 10000);
  assert.equal(a.z, Math.round(a.z * 10000) / 10000);
});

test('reset confirms equipment, summons a tagged zombie and acquires body ownership', async () => {
  const harness = createHarness();
  try {
    const response = await harness.controller.reset({ seed: 42, stage: 'stationary', clientId: CLIENT });
    assert.equal(response.observation.length, 48);
    assert.ok(response.observation.every((value) => Number.isFinite(value) && value >= -1 && value <= 1));
    assert.match(response.info.episodeId, /^rl-\d+-42$/);
    assert.equal(response.info.stepId, 0);
    assert.equal(response.info.seed, 42);
    assert.equal(response.info.stage, 'stationary');
    assert.equal(response.info.featureNames.length, 48);
    assert.equal(response.info.reason, null);

    const spawn = lcgSpawn(42);
    assert.deepEqual(harness.spawn, { x: spawn.x, z: spawn.z });
    const summon = harness.rcon.commands.find((command) => command.startsWith('summon '))!;
    assert.ok(summon.includes('Tags:["mc_rl_target"]'));
    assert.ok(summon.includes('PersistenceRequired:1b'));
    assert.ok(summon.includes('Silent:1b'));
    assert.ok(summon.includes('NoAI:1b'));
    assert.ok(summon.includes('DeathLootTable:"minecraft:empty"'));

    assert.ok(harness.rcon.commands.some((command) => command.startsWith('kill @e[tag=mc_rl_target]')));
    assert.ok(harness.rcon.commands.some((command) => command.startsWith('tp RLFighter 0.5 80 0.5')));
    assert.ok(harness.rcon.commands.some((command) => command === 'clear RLFighter'));
    assert.ok(harness.rcon.commands.some((command) => command.includes('data get entity ' + TARGET_UUID + ' equipment')));
    assert.ok(harness.rcon.commands.some((command) => command.includes('data get entity ' + TARGET_UUID + ' Health')));

    const submission = harness.scheduler.submissions[0]!;
    assert.equal(submission.skillId, 'rl_combat_episode');
    assert.equal(submission.priority, 3);
    assert.equal(submission.origin, 'rl');

    // Player equipment was read back from the actual slots.
    assert.equal((harness.botHarness.bot as any).inventory.slots[45].name, 'shield');
    assert.equal((harness.botHarness.bot as any).heldItem.name, 'iron_sword');
    assert.equal(harness.controller.health().ownerActive, true);
  } finally {
    harness.close();
  }
});

test('pursuit freezes the target during setup and releases it before the episode', async () => {
  const harness = createHarness();
  try {
    const response = await harness.controller.reset({ seed: 7, stage: 'pursuit', clientId: CLIENT });
    const summon = harness.rcon.commands.find((command) => command.startsWith('summon '))!;
    assert.ok(summon.includes('NoAI:1b'), 'target is frozen while the kit/aim are confirmed');
    assert.ok(
      harness.rcon.commands.some((command) => command.startsWith('data merge entity ') && command.includes('{NoAI:0b}')),
      'pursuit AI is enabled before the first observation',
    );
    assert.equal(response.observation[29], 1, 'stagePursuit=1');
  } finally {
    harness.close();
  }
});

test('reset fails rather than returning a fake observation when equipment is unconfirmed', async () => {
  const harness = createHarness({ failEquipment: true });
  try {
    await assert.rejects(
      harness.controller.reset({ seed: 42, stage: 'stationary', clientId: CLIENT }),
      (err: unknown) => err instanceof RlConflictError && /equipment unconfirmed/i.test(err.message),
    );
    assert.equal(harness.scheduler.submissions.length, 0);
    // Documented gap: the HTTP owner stays held after a failed reset.
    assert.equal(harness.controller.health().ownerActive, true);
  } finally {
    harness.close();
  }
});

test('reset fails when the target health cannot be read and when the target is not unique', async () => {
  const badHealth = createHarness({ failHealth: true });
  try {
    await assert.rejects(
      badHealth.controller.reset({ seed: 3, stage: 'stationary', clientId: CLIENT }),
      /health unconfirmed/i,
    );
  } finally {
    badHealth.close();
  }
  const duplicated = createHarness({ duplicateTarget: true });
  try {
    await assert.rejects(
      duplicated.controller.reset({ seed: 3, stage: 'stationary', clientId: CLIENT }),
      /not unique/i,
    );
  } finally {
    duplicated.close();
  }
});

test('reset respawns explicitly only when the body is dead', async () => {
  const harness = createHarness();
  try {
    harness.botHarness.setHealth(0);
    await harness.controller.reset({ seed: 11, stage: 'stationary', clientId: CLIENT });
    assert.equal((harness.botHarness.bot as any).respawnCalls(), 1);
    const response = await harness.controller.reset({ seed: 12, stage: 'stationary', clientId: CLIENT });
    assert.equal((harness.botHarness.bot as any).respawnCalls(), 1, 'a healthy reset does not respawn');
    assert.equal(response.observation[0], 1);
  } finally {
    harness.close();
  }
});

test('a legal attack kills the target once and terminates with kill priority', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 42, stage: 'stationary', clientId: CLIENT });
    placeTargetForAttack(harness);
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: attack,
      clientId: CLIENT,
    });
    assert.equal(response.terminated, true);
    assert.equal(response.truncated, false);
    assert.equal(response.info.reason, 'kill');
    assert.equal(response.info.killConfirmed, true);
    assert.equal(response.info.death, false);
    assert.equal(response.reward, Number(response.reward));
    assert.equal(response.info.rewardComponents.kill, 5);
    assert.equal(response.info.rewardComponents.targetDamage, 5);
    assert.equal(response.observation[1], 0, 'target health latched to 0');
    assert.equal(response.observation[15], 0, 'targetPresent is 0 after the kill');
    assert.equal(response.observation[28], 1, 'attackIssued records the legal single attack');
    assert.equal(harness.botHarness.calls.attack.length, 1);
  } finally {
    harness.close();
  }
});

test('duplicate step replays without a second attack; conflicts are 409 and keep the episode alive', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 5, stage: 'stationary', clientId: CLIENT });
    placeTargetForAttack(harness);
    const first = await harness.controller.step({ episodeId: reset.info.episodeId, stepId: 1, action: attack, clientId: CLIENT });
    assert.equal(harness.botHarness.calls.attack.length, 1);
    const replay = await harness.controller.step({ episodeId: reset.info.episodeId, stepId: 1, action: attack, clientId: CLIENT });
    assert.deepEqual(replay, first);
    assert.equal(harness.botHarness.calls.attack.length, 1, 'the replay issued no new attack');
    // The kill terminated the episode, so a replay of the terminal step must not
    // append a second journal record.
    assert.equal(harness.controller.journalSize(), 1);
    await assert.rejects(
      harness.controller.step({ episodeId: reset.info.episodeId, stepId: 2, action: neutral, clientId: CLIENT }),
      (err: unknown) => err instanceof RlConflictError,
    );
    assert.equal(harness.controller.journalSize(), 1);
  } finally {
    harness.close();
  }
});

test('conflicting and out-of-order steps are 409 while the live episode continues', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 5, stage: 'stationary', clientId: CLIENT });
    await harness.controller.step({ episodeId: reset.info.episodeId, stepId: 1, action: neutral, clientId: CLIENT });
    await assert.rejects(
      harness.controller.step({ episodeId: reset.info.episodeId, stepId: 1, action: [1, 0, 0, 0, 0, 0, 0, 0], clientId: CLIENT }),
      (err: unknown) => err instanceof RlConflictError && /conflicting replay/i.test(err.message),
    );
    await assert.rejects(
      harness.controller.step({ episodeId: reset.info.episodeId, stepId: 3, action: neutral, clientId: CLIENT }),
      (err: unknown) => err instanceof RlConflictError && /out-of-order/i.test(err.message),
    );
    await assert.rejects(
      harness.controller.step({ episodeId: 'rl-stale', stepId: 2, action: neutral, clientId: CLIENT }),
      (err: unknown) => err instanceof RlConflictError && /stale episode/i.test(err.message),
    );
    const next = await harness.controller.step({ episodeId: reset.info.episodeId, stepId: 2, action: neutral, clientId: CLIENT });
    assert.equal(next.info.episodeId, reset.info.episodeId);
    assert.equal(next.info.stepId, 2);
    assert.equal(next.terminated, false);
  } finally {
    harness.close();
  }
});

test('another client cannot reset or stop the owned session', async () => {
  const harness = createHarness();
  try {
    await harness.controller.reset({ seed: 5, stage: 'stationary', clientId: CLIENT });
    await assert.rejects(
      harness.controller.reset({ seed: 6, stage: 'stationary', clientId: 'client-BBBBBBBB' }),
      (err: unknown) => err instanceof RlConflictError,
    );
    await assert.rejects(
      harness.controller.stop('client-BBBBBBBB'),
      (err: unknown) => err instanceof RlConflictError,
    );
    const stopped = await harness.controller.stop(CLIENT);
    assert.deepEqual(stopped, { stopped: true });
    assert.equal(harness.controller.health().ownerActive, false);
    // Stopping the bridge must never stop the servers.
    assert.ok(!harness.rcon.commands.some((command) => /^stop$/.test(command)));
  } finally {
    harness.close();
  }
});

test('fatal damage latches health 0 and terminates exactly once', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 9, stage: 'stationary', clientId: CLIENT });
    harness.botHarness.setHealth(0);
    harness.botHarness.emit('death');
    // Restoring the raw health must not resurrect the latched episode health.
    harness.botHarness.setHealth(20);
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.equal(response.terminated, true);
    assert.equal(response.truncated, false);
    assert.equal(response.info.reason, 'death');
    assert.equal(response.info.death, true);
    assert.equal(response.observation[0], 0);
    assert.equal(response.info.rewardComponents.deathOrArena, -5);
    assert.equal(harness.controller.journalSize(), 1);
    const replay = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.deepEqual(replay, response);
    assert.equal(harness.controller.journalSize(), 1);
  } finally {
    harness.close();
  }
});

test('leaving the arena terminates with out-of-arena, death flag false', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 9, stage: 'stationary', clientId: CLIENT });
    harness.botHarness.bot.entity.position = new Vec3(11, 80, 0.5);
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.equal(response.terminated, true);
    assert.equal(response.info.reason, 'out-of-arena');
    assert.equal(response.info.death, false);
    assert.equal(response.info.rewardComponents.deathOrArena, -5);
  } finally {
    harness.close();
  }
});

test('a lost target is truncated as target-lost-unconfirmed, not a kill or timeout', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 9, stage: 'stationary', clientId: CLIENT });
    harness.botHarness.removeEntity(harness.targetEntity.id);
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.equal(response.truncated, true);
    assert.equal(response.terminated, false);
    assert.equal(response.info.reason, 'target-lost-unconfirmed');
    assert.equal(response.info.killConfirmed, false);
  } finally {
    harness.close();
  }
});

test('a wall-clock overrun truncates with the timeout penalty', async () => {
  let clock = 1000;
  const harness = createHarness({ now: () => clock, maxEpisodeWallMs: 1 });
  try {
    const reset = await harness.controller.reset({ seed: 4, stage: 'stationary', clientId: CLIENT });
    clock += 50;
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.equal(response.truncated, true);
    assert.equal(response.terminated, false);
    assert.equal(response.info.reason, 'timeout');
    assert.equal(response.info.rewardComponents.timeout, -0.5);
    assert.equal(response.info.rewardComponents.timeCost, -0.01);
  } finally {
    harness.close();
  }
});

test('death during a control command terminates instead of faulting the env', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 13, stage: 'pursuit', clientId: CLIENT });
    const episode = (harness.controller as any).episode;
    const originalRequest = episode.channel.request.bind(episode.channel);
    let failedOnce = false;
    episode.channel.request = async (input: any, timeoutMs?: number) => {
      if (!failedOnce) {
        failedOnce = true;
        throw new Error('channel closed mid-command');
      }
      return originalRequest(input, timeoutMs);
    };
    harness.botHarness.setHealth(0);
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.equal(response.terminated, true);
    assert.equal(response.info.reason, 'death');
    assert.ok(response.reward < 0);
    assert.equal(response.info.selfHealth, 0);
  } finally {
    harness.close();
  }
});

test('an illegal attack is invalid and never calls bot.attack', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 9, stage: 'stationary', clientId: CLIENT });
    // The target is far away: distance/visibility/cooldown fail.
    harness.targetEntity.position = new Vec3(9, 80, 0.5);
    harness.botHarness.bot.entity.yaw = 0;
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: attack,
      clientId: CLIENT,
    });
    assert.equal(harness.botHarness.calls.attack.length, 0);
    assert.equal(response.info.invalidAttack, true);
    assert.equal(response.info.rewardComponents.invalidAttack, -0.03);
    assert.equal(response.observation[28], 0);
  } finally {
    harness.close();
  }
});

test('the shield state persists across steps and is switched explicitly', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 9, stage: 'stationary', clientId: CLIENT });
    const shielded = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: [0, 0, 0, 0, 0, 1, 0, 0],
      clientId: CLIENT,
    });
    assert.equal(shielded.observation[27], 1);
    assert.equal((harness.botHarness.bot as any).isActivating(true), true);
    const open = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 2,
      action: [0, 0, 0, 0, 0, 0, 0, 0],
      clientId: CLIENT,
    });
    assert.equal(open.observation[27], 0);
    assert.equal((harness.botHarness.bot as any).isActivating(true), false);
  } finally {
    harness.close();
  }
});

test('attackIssued carries over into the next reset observation (documented gap)', async () => {
  const harness = createHarness();
  try {
    const first = await harness.controller.reset({ seed: 42, stage: 'stationary', clientId: CLIENT });
    placeTargetForAttack(harness);
    await harness.controller.step({ episodeId: first.info.episodeId, stepId: 1, action: attack, clientId: CLIENT });
    const second = await harness.controller.reset({ seed: 42, stage: 'stationary', clientId: CLIENT });
    assert.equal(second.observation[28], 1, 'reset does not clear attackIssued');
    const neutralStep = await harness.controller.step({
      episodeId: second.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.equal(neutralStep.observation[28], 0, 'the next step clears it');
  } finally {
    harness.close();
  }
});

test('health reports the RL contract and readiness', async () => {
  const harness = createHarness();
  try {
    const health = harness.controller.health();
    assert.equal(health.protocolVersion, 'mc-rl-v2');
    assert.equal(health.observationSize, 48);
    assert.deepEqual(health.actionNvec, [3, 3, 5, 3, 2, 2, 2, 2]);
    assert.equal(health.actionTicks, 4);
    assert.equal(health.actionTickMode, 'hold-minimum-variable-step');
    assert.equal(health.featureNames.length, 48);
    assert.equal(health.ready, true);
    assert.equal(health.fullReady, false);
    assert.equal(health.ownerActive, false);
    assert.equal(health.isolated, true);
    await harness.controller.reset({ seed: 1, stage: 'stationary', clientId: CLIENT });
    assert.equal(harness.controller.health().fullReady, true);
    assert.equal(harness.controller.health().ownerActive, true);
  } finally {
    harness.close();
  }
});

test('reset stops the previous episode and releases its body', async () => {
  const harness = createHarness();
  try {
    await harness.controller.reset({ seed: 1, stage: 'stationary', clientId: CLIENT });
    const firstTaskId = harness.scheduler.submissions[0]!.taskId;
    await harness.controller.reset({ seed: 2, stage: 'stationary', clientId: CLIENT });
    assert.equal(harness.scheduler.submissions.length, 2);
    assert.ok(
      harness.scheduler.cancels.some((request) => request.taskId === firstTaskId),
      'the first episode task was cancelled',
    );
    assert.notEqual(harness.scheduler.submissions[1]!.taskId, firstTaskId);
  } finally {
    harness.close();
  }
});

test('unknown actions are rejected before touching the body', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 1, stage: 'stationary', clientId: CLIENT });
    await assert.rejects(
      harness.controller.step({ episodeId: reset.info.episodeId, stepId: 1, action: [9, 9, 9, 9, 9, 9], clientId: CLIENT }),
      /invalid action/i,
    );
    assert.equal(harness.scheduler.submissions.length, 1);
  } finally {
    harness.close();
  }
});

test('parseUuid accepts the 1.21.6 int-array form as well as the dashed form', async () => {
  const { parseUuid } = await import('../../src/rl/controller.js');
  assert.equal(
    parseUuid('Zombie has the following entity data: [I; 723619576, -873184567, -1796739271, -905544689]'),
    '2b218ef8-cbf4-42c9-94e7-ef39ca067c0f',
  );
  assert.equal(
    parseUuid('UUID: 123E4567-E89B-12D3-A456-426614174000'),
    '123e4567-e89b-12d3-a456-426614174000',
  );
  assert.equal(parseUuid('no uuid here'), null);
});

test('reset prepares the training arena exactly once (spec 10.1)', async () => {
  const harness = createHarness();
  try {
    await harness.controller.reset({ seed: 7, stage: 'stationary', clientId: CLIENT });
    const first = harness.rcon.commands.filter((c: string) => c.includes('fill -12 79 -12 12 79 12 minecraft:stone'));
    assert.equal(first.length, 1, 'arena platform is created on the first reset');
    const worldspawn = harness.rcon.commands.filter((c: string) => c.startsWith('setworldspawn 0 80 0'));
    assert.equal(worldspawn.length, 1);
    await harness.controller.reset({ seed: 8, stage: 'stationary', clientId: CLIENT });
    const again = harness.rcon.commands.filter((c: string) => c.includes('fill -12 79 -12 12 79 12 minecraft:stone'));
    assert.equal(again.length, 1, 'later resets do not rebuild the world snapshot');
  } finally {
    harness.close();
  }
});


test('navigate reset builds the seeded course and returns a 48-dim task observation', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 5, task: 'navigate', clientId: CLIENT });
    assert.equal(reset.observation.length, 48);
    assert.equal(reset.info.task, 'navigate');
    assert.equal(reset.info.reason, null);
    assert.ok(reset.info.goalDistance > 18, `goal should be ~19 blocks away, got ${reset.info.goalDistance}`);
    assert.equal(reset.observation[44], 1, 'taskNavigate is set');
    assert.ok(reset.observation[47] === 0, 'course progress starts at zero');
    assert.ok(harness.rcon.commands.some((c: string) => c.startsWith('fill -10 80 -4 10 82 -4')));
    assert.ok(!harness.rcon.commands.some((c: string) => c.startsWith('summon ')), 'navigation has no target');
    assert.ok(
      !harness.rcon.commands.some((c: string) => c.startsWith('give ')),
      'navigation does not equip the duel kit',
    );
  } finally {
    harness.close();
  }
});

test('navigate terrain probes read blocks through a real Vec3', async () => {
  const harness = createHarness();
  try {
    // Floor under the start and the whole straight corridor, plus a wall one
    // and a half blocks ahead of the body.
    harness.botHarness.fill('stone', { x: -11, y: 79, z: -1 }, { x: 8, y: 79, z: 2 });
    harness.botHarness.setBlock('stone', { x: -8, y: 80, z: 0 });
    const reset = await harness.controller.reset({ seed: 5, task: 'navigate', clientId: CLIENT });
    assert.equal(reset.observation[38], 0, 'solid floor ahead means no gap');
    assert.equal(reset.observation[40], 1, 'a wall ahead is detected');
    assert.equal(reset.observation[45], 1, 'on ground with a clear head means jump-ready');
  } finally {
    harness.close();
  }
});

test('navigate step terminates with success and a positive reward at the goal', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 11, task: 'navigate', clientId: CLIENT });
    // Teleport onto the goal pad, then step.
    harness.botHarness.bot.entity.position = new Vec3(9.5, 80, 0.5);
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.equal(response.terminated, true);
    assert.equal(response.info.reason, 'success');
    assert.equal(response.info.success, true);
    assert.ok(response.reward > 9, `success reward should dominate, got ${response.reward}`);
    assert.equal(response.info.goalDistance, 0);
    assert.equal(harness.controller.journalSize(), 1);
  } finally {
    harness.close();
  }
});

test('navigate step terminates when the body falls below the course', async () => {
  const harness = createHarness();
  try {
    const reset = await harness.controller.reset({ seed: 3, task: 'navigate', clientId: CLIENT });
    harness.botHarness.bot.entity.position = new Vec3(0.5, 78, 0.5);
    const response = await harness.controller.step({
      episodeId: reset.info.episodeId,
      stepId: 1,
      action: neutral,
      clientId: CLIENT,
    });
    assert.equal(response.terminated, true);
    assert.equal(response.info.reason, 'fell');
    assert.ok(response.reward < 0);
    assert.equal(harness.controller.journalEntries()[0]?.task, 'navigate');
  } finally {
    harness.close();
  }
});

test('switching from navigate back to duel rebuilds the common arena', async () => {
  const harness = createHarness();
  try {
    await harness.controller.reset({ seed: 5, task: 'navigate', clientId: CLIENT });
    const before = harness.rcon.commands.filter((c: string) => c.startsWith('gamerule doDaylightCycle')).length;
    const duel = await harness.controller.reset({ seed: 5, task: 'duel', stage: 'stationary', clientId: CLIENT });
    const after = harness.rcon.commands.filter((c: string) => c.startsWith('gamerule doDaylightCycle')).length;
    assert.equal(duel.info.task, 'duel');
    assert.equal(after, before + 1, 'switching tasks re-runs arena preparation');
    assert.ok(harness.rcon.commands.some((c: string) => c.startsWith('summon minecraft:zombie')));
  } finally {
    harness.close();
  }
});
