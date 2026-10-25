/**
 * End-to-end HTTP test with the real RlEpisodeController: mirrors the checks in
 * `tools/verify-rl-live.mjs` without a live Minecraft server.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { createFakeBot, Vec3, type FakeBotHarness } from '../helpers/fakeBot.js';
import { RlEpisodeController, type RlControllerDeps } from '../../src/rl/controller.js';
import { rlCombatEpisodeSkill } from '../../src/rl/episodeSkill.js';
import { createRlServer } from '../../src/rl/server.js';
import { FakeRcon, FakeScheduler } from '../runtime/fakes.js';

const TOKEN = 'http-token-secret';
const CLIENT_A = 'verify-a-12345678';
const CLIENT_B = 'verify-b-12345678';
const TARGET_UUID = '223e4567-e89b-12d3-a456-426614174000';

interface Arena {
  botHarness: FakeBotHarness;
  controller: RlEpisodeController;
  scheduler: FakeScheduler;
  rcon: FakeRcon;
  spawn: { x: number; z: number } | null;
  target: any;
  close(): void;
}

function createArena(): Arena {
  const botHarness = createFakeBot({
    username: 'RLFighter',
    hostPlayer: 'RLFighter',
    position: { x: 0.5, y: 80, z: 0.5 },
    health: 20,
  });
  (botHarness.bot as any).respawn = async () => botHarness.setHealth(20);
  const scheduler = new FakeScheduler({
    bot: botHarness.bot,
    hostPlayer: 'RLFighter',
    autoRun: true,
    skills: [rlCombatEpisodeSkill],
  });
  const rcon = new FakeRcon();
  const arena: Arena = {
    botHarness,
    scheduler,
    rcon,
    controller: null as unknown as RlEpisodeController,
    spawn: null,
    target: null,
    close() {
      arena.controller?.close();
    },
  };
  rcon.handler = (command: string): string => {
    // Arena preparation (spec 10.1) runs once before the first episode.
    if (command.startsWith('gamerule ')) return 'ok';
    if (command.startsWith('time set ')) return 'ok';
    if (command.startsWith('weather ')) return 'ok';
    if (command.startsWith('difficulty ')) return 'ok';
    if (command.startsWith('setworldspawn ')) return 'ok';
    if (command.startsWith('forceload ')) return 'ok';
    if (command.startsWith('fill ')) return 'ok';
    if (command.startsWith('spawnpoint ')) return 'ok';
    if (command.startsWith('execute if block')) return 'Test passed';
    if (command.startsWith('kill @e')) return 'Killed 0 entities';
    if (command.startsWith('effect ')) return 'ok';
    if (command.startsWith('gamemode')) return 'ok';
    if (command.startsWith('tp ')) {
      botHarness.bot.entity.position = new Vec3(0.5, 80, 0.5);
      return 'ok';
    }
    if (command.startsWith('clear ')) {
      botHarness.setInventory([]);
      return 'ok';
    }
    if (command.startsWith('give ')) {
      const match = /minecraft:(\S+) \d+/.exec(command);
      if (match) botHarness.addItem(match[1] as string, 1);
      return 'ok';
    }
    if (command.startsWith('summon ')) {
      const match = /([\d.-]+) 80 ([\d.-]+)/.exec(command);
      arena.spawn = { x: Number(match?.[1]), z: Number(match?.[2]) };
      arena.target = botHarness.spawnEntity({
        name: 'zombie',
        type: 'mob',
        position: { x: arena.spawn.x, y: 80, z: arena.spawn.z },
        health: 20,
      });
      return 'Summoned';
    }
    if (command.startsWith('item replace')) return 'ok';
    if (command.startsWith('data get entity')) {
      if (command.endsWith('UUID')) return `data: "${TARGET_UUID}"`;
      if (command.endsWith('Pos')) return `data: [${arena.spawn?.x}d, 80.0d, ${arena.spawn?.z}d]`;
      if (command.endsWith('equipment')) {
        return 'data: {mainhand: {id: "minecraft:iron_sword"}, offhand: {id: "minecraft:shield"}}';
      }
      if (command.endsWith('Health')) return `data: ${arena.target ? '20.0f' : '0.0f'}`;
    }
    throw new Error(`unexpected RCON: ${command}`);
  };
  const deps: RlControllerDeps = {
    bot: botHarness.bot,
    scheduler,
    rcon,
    playerName: 'RLFighter',
    log: () => undefined,
  };
  arena.controller = new RlEpisodeController(deps);
  return arena;
}

function auth(client?: string): Record<string, string> {
  return {
    'X-Training-Token': TOKEN,
    'content-type': 'application/json',
    ...(client ? { 'X-Training-Client': client } : {}),
  };
}

test('RL HTTP contract works end to end with the real controller', async () => {
  const arena = createArena();
  const server = createRlServer({ controller: arena.controller, token: TOKEN, port: 0 });
  const { url } = await server.listen();
  try {
    // -- auth -------------------------------------------------------------
    const noToken = await fetch(`${url}/health`);
    assert.equal(noToken.status, 401);

    const health = await fetch(`${url}/health`, { headers: auth() });
    assert.equal(health.status, 200);
    const healthBody = (await health.json()) as any;
    assert.equal(healthBody.protocolVersion, 'mc-rl-v2');
    assert.equal(healthBody.observationSize, 48);
    assert.equal(healthBody.ready, true);

    // -- reset + owner conflict ------------------------------------------
    const reset = await fetch(`${url}/reset`, {
      method: 'POST',
      headers: auth(CLIENT_A),
      body: JSON.stringify({ seed: 42, stage: 'stationary' }),
    });
    assert.equal(reset.status, 200);
    const resetBody = (await reset.json()) as any;
    assert.equal(resetBody.observation.length, 48);
    assert.ok(resetBody.observation.every((value: number) => Number.isFinite(value) && value >= -1 && value <= 1));
    assert.equal(resetBody.info.stepId, 0);
    const episodeId: string = resetBody.info.episodeId;

    const conflictOwner = await fetch(`${url}/reset`, {
      method: 'POST',
      headers: auth(CLIENT_B),
      body: JSON.stringify({ seed: 42, stage: 'stationary' }),
    });
    assert.equal(conflictOwner.status, 409);

    // -- step, duplicate, conflict, stale, continue ----------------------
    const step = (stepId: number, action: number[], episode = episodeId, client = CLIENT_A) =>
      fetch(`${url}/step`, {
        method: 'POST',
        headers: auth(client),
        body: JSON.stringify({ episodeId: episode, stepId, action }),
      });

    const first = await step(1, [0, 0, 0, 0, 0, 0, 0, 0]);
    assert.equal(first.status, 200);
    const firstText = JSON.stringify(await first.json());

    const duplicate = await step(1, [0, 0, 0, 0, 0, 0, 0, 0]);
    assert.equal(duplicate.status, 200);
    assert.equal(JSON.stringify(await duplicate.json()), firstText);

    const conflicting = await step(1, [1, 0, 0, 0, 0, 0, 0, 0]);
    assert.equal(conflicting.status, 409);
    const stale = await step(2, [0, 0, 0, 0, 0, 0, 0, 0], 'rl-stale-episode');
    assert.equal(stale.status, 409);

    const continueStep = await step(2, [0, 0, 0, 0, 0, 0, 0, 0]);
    assert.equal(continueStep.status, 200);
    const continueBody = (await continueStep.json()) as any;
    assert.equal(continueBody.info.episodeId, episodeId);
    assert.equal(continueBody.info.stepId, 2);

    // -- fatal damage: terminated once, replay identical -----------------
    arena.botHarness.setHealth(0);
    arena.botHarness.emit('death');
    const fatal = await step(3, [0, 0, 0, 0, 0, 0, 0, 0]);
    assert.equal(fatal.status, 200);
    const fatalBody = (await fatal.json()) as any;
    assert.equal(fatalBody.observation[0], 0);
    assert.equal(fatalBody.terminated, true);
    assert.equal(fatalBody.truncated, false);
    const fatalText = JSON.stringify(fatalBody);
    const fatalReplay = await step(3, [0, 0, 0, 0, 0, 0, 0, 0]);
    assert.equal(fatalReplay.status, 200);
    assert.equal(JSON.stringify(await fatalReplay.json()), fatalText);
    assert.equal(arena.controller.journalSize(), 1);

    // -- stop releases the HTTP owner but not the servers ----------------
    const stop = await fetch(`${url}/stop`, {
      method: 'POST',
      headers: auth(CLIENT_A),
      body: JSON.stringify({}),
    });
    assert.equal(stop.status, 200);
    assert.deepEqual(await stop.json(), { stopped: true });
    assert.equal(arena.controller.health().ownerActive, false);
    assert.ok(!arena.rcon.commands.some((command) => /^stop$/i.test(command)));
  } finally {
    await server.close();
    arena.close();
  }
});
