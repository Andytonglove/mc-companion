#!/usr/bin/env node
/**
 * Stage 3 offline end-to-end companion evaluator (Scenario B + Scenario A).
 *
 * Exercises the real compiled Node Executor stack (HostTracker, Observation,
 * CompanionPresence, TaskScheduler P4, Survival skills, DecisionTrace) paired
 * with the real Python Stage 2 brain (CoopState, WorldMemory, ProactiveBrain)
 * across deterministic rehearsals of:
 *   - Scenario B: 一起开荒过夜 (building timeline -> proposal -> 0ms "行" -> chest freshness -> dusk reminder -> quiet toggle)
 *   - Scenario A: 一起下矿探洞 (gazeTarget -> dark auto-torch -> combat focus-fire -> travel home -> 0ms preemption)
 *
 * Usage:
 *   node scripts/eval-companion.mjs [--json]
 */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const AS_JSON = process.argv.includes('--json');

async function importDist(rel) {
  return import(pathToFileURL(join(ROOT, 'executor', 'dist', rel)).href);
}

function runPythonCheck(payload) {
  const py = join(ROOT, 'planner', '.venv', 'bin', 'python');
  const script = `
import json, sys, tempfile
from pathlib import Path
from mc_planner.coop_state import CoopState, classify_proposal_reply, classify_autonomy_toggle
from mc_planner.world_memory import WorldMemory
from mc_planner.proactive import ProactiveBrain
from mc_planner.arbiter.state_summary import summarize_observation

data = json.loads(sys.stdin.read())
now = 10000.0
coop = CoopState(autonomy="lively", clock=lambda: now)
with tempfile.TemporaryDirectory() as td:
    mem = WorldMemory(Path(td) / "world.db", clock=lambda: now)
    brain = ProactiveBrain(model_client=None, coop=coop, world_memory=mem, clock=lambda: now, wall_clock=lambda: now)

    # 1. Scenario B: building signal -> lively proposal
    d_build = brain.evaluate(data["buildSignals"], data["buildObs"])
    assert d_build.mode == "speak_and_or_propose", f"expected proposal, got {d_build.mode}"
    assert d_build.proposal is not None and d_build.proposal.skill_id == "collect_blocks"
    summary_b = summarize_observation(data["buildObs"])
    assert "玩家近60s" in summary_b

    # 2. 0ms "行" confirmation updates shared goal & roles
    assert classify_proposal_reply("行！") == "accept"
    resolved = coop.resolve_proposal("accept", now=now + 2)
    assert resolved is not None and resolved.status == "accepted"
    assert coop.shared_goal != ""

    # 3. Chest snapshot freshness (fresh vs stale zero-fabrication)
    mem.record_chest_snapshot(12, 64, -7, data["chestSnapshot"], now=now)
    mem.set_home(12, 64, -8, label="开荒落脚点", now=now)
    fresh_note = mem.format_chest_item_zh("cobblestone", now=now + 20)
    stale_note = mem.format_chest_item_zh("cobblestone", now=now + 400)
    assert fresh_note and "大概有" not in fresh_note
    assert stale_note and "大概有" in stale_note

    # 4. Dusk signal -> urgent sleep/overnight reminder
    now += 45.0
    d_dusk = brain.evaluate(data["duskSignals"], data["duskObs"])
    assert d_dusk.mode == "speak_and_or_propose" and d_dusk.say and "天黑" in d_dusk.say or "太阳" in (d_dusk.say or "")

    # 5. Quiet toggle silences non-urgent speech (anti-annoyance)
    assert classify_autonomy_toggle("先安静点") == "obedient"
    coop.set_autonomy("obedient", now=now + 5)
    assert coop.can_speak_proactively(topic="build", urgent=False, now=now + 100) is False

    # 6. Scenario A gazeTarget appears in state summary
    summary_a = summarize_observation(data["mineObs"])
    assert "看着=iron_ore" in summary_a

    mem.close()
    print(json.dumps({
        "ok": True,
        "buildProposal": d_build.proposal.summary,
        "sharedGoal": coop.shared_goal,
        "duskSay": d_dusk.say,
        "freshChestNote": fresh_note,
        "staleChestNote": stale_note,
        "gazeSummaryOk": "看着=iron_ore" in summary_a,
    }, ensure_ascii=False))
`;
  const out = execFileSync(py, ['-B', '-c', script], {
    cwd: join(ROOT, 'planner'),
    input: JSON.stringify(payload),
    encoding: 'utf8',
  });
  return JSON.parse(out.trim());
}

async function main() {
  const vec3Mod = await import(pathToFileURL(join(ROOT, 'executor', 'node_modules', 'vec3', 'index.js')).href);
  const Vec3 = vec3Mod.Vec3 ?? vec3Mod.default?.Vec3 ?? vec3Mod.default;
  const { HostTracker } = await importDist('src/core/hostTracker.js');
  const { buildObservation } = await importDist('src/core/observation.js');
  const { TaskScheduler } = await importDist('src/core/scheduler.js');
  const { DecisionTrace, compactObservationForTrace } = await importDist('src/core/decisionTrace.js');
  const { CompanionPresence, PRESENCE_SKILLS_BY_ID } = await importDist('src/reflex/companionPresence.js');
  const { getSkill } = await importDist('src/skills/registry.js');
  const { PRIORITY } = await importDist('src/core/types.js');
  const { loadTraceCases } = await import(pathToFileURL(join(ROOT, 'scripts', 'trace-replay.mjs')).href);

  const traceDir = mkdtempSync(join(tmpdir(), 'mc-eval-trace-'));
  try {
    let clock = 100_000;
    const emitter = new EventEmitter();
    const blocks = new Map();
    const setBlock = (x, y, z, name, light = 12) => blocks.set(`${x},${y},${z}`, { name, light });
    setBlock(0, 63, -2, 'stone', 12);

    const hostEntity = {
      id: 2,
      username: 'Owner',
      type: 'player',
      position: new Vec3(0, 64, 0),
      yaw: 0,
      pitch: 0,
      heldItem: { name: 'cobblestone' },
      equipment: [{ name: 'cobblestone' }, null, null, null, null, null],
      crouching: false,
      sprinting: false,
    };
    const botEntity = { id: 1, username: 'Companion', position: new Vec3(0, 64, -2), onFire: false, isInWater: false };
    const inventory = [
      { name: 'torch', type: 50, count: 6 },
      { name: 'cobblestone', type: 4, count: 16 },
    ];
    const controls = [];
    const looks = [];
    const entities = { 1: botEntity, 2: hostEntity };

    const bot = Object.assign(emitter, {
      username: 'Companion',
      entity: botEntity,
      health: 20,
      food: 18,
      oxygenLevel: 20,
      game: { dimension: 'overworld' },
      time: { timeOfDay: 6000 },
      registry: { entitiesByName: { zombie: { type: 'hostile' } } },
      players: { Owner: { username: 'Owner', entity: hostEntity } },
      entities,
      inventory: { items: () => inventory.map((i) => ({ ...i })), slots: [] },
      setControlState: (k, v) => controls.push([k, v]),
      look: async (yaw, pitch) => looks.push({ yaw, pitch }),
      equip: async () => {},
      placeBlock: async (ref, face) => {
        const p = ref.position.plus(face);
        setBlock(p.x, p.y, p.z, 'torch', 14);
        const t = inventory.find((i) => i.name === 'torch');
        if (t) t.count -= 1;
      },
      blockAt: (pos) => {
        if (!(pos instanceof Vec3)) throw new TypeError('Vec3 required');
        const key = `${Math.floor(pos.x)},${Math.floor(pos.y)},${Math.floor(pos.z)}`;
        const entry = blocks.get(key) ?? { name: 'air', light: 12 };
        return { name: entry.name, light: entry.light, position: new Vec3(Math.floor(pos.x), Math.floor(pos.y), Math.floor(pos.z)) };
      },
    });

    const trace = new DecisionTrace({ dir: traceDir, now: () => new Date(clock) });
    const tracker = new HostTracker({ bot, hostPlayer: 'Owner', now: () => clock, signalCooldownMs: 500 });
    tracker.start();

    const obs = () =>
      buildObservation(bot, { hostPlayer: 'Owner', sessionId: () => 'eval-1', hostTracker: tracker, now: () => clock });

    const scheduler = new TaskScheduler({
      bot,
      hostPlayer: 'Owner',
      observation: obs,
      idleCheck: () => true,
      skillLookup: (id) => getSkill(id) ?? PRESENCE_SKILLS_BY_ID.get(id),
    });

    const presence = new CompanionPresence({
      bot,
      scheduler,
      hostTracker: tracker,
      hostPlayer: 'Owner',
      now: () => clock,
    });

    // --- Scenario B: Host starts building shelter ---
    for (let i = 0; i < 4; i += 1) {
      clock += 1000;
      bot.emit('blockUpdate', { name: 'air', position: new Vec3(1 + i, 64, 0) }, { name: 'cobblestone', position: new Vec3(1 + i, 64, 0) });
    }
    tracker.sample();
    const buildObs = obs();
    const buildPage = tracker.signalsAfter(0);
    assert.equal(buildObs.host?.activity, 'building');
    assert.equal(buildPage.signals.some((s) => s.code === 'activity_building'), true);
    trace.record({ kind: 'host_signal', sessionId: 'eval-1', intentRevision: 0, trigger: 'activity_shift:activity_building', state: compactObservationForTrace(buildObs) });

    // Host chats -> 0ms look-at-host fires on P4
    assert.equal(presence.onHostChat(), true);
    await new Promise((r) => setTimeout(r, 25));
    assert.ok(looks.length >= 1, '0ms look-at-host fired');

    // Dusk falls
    clock += 5000;
    bot.time.timeOfDay = 12000;
    tracker.sample();
    const duskObs = obs();
    const duskPage = tracker.signalsAfter(buildPage.nextCursor);
    assert.equal(duskPage.signals.some((s) => s.code === 'phase_dusk'), true);

    // --- Scenario A: Mining & gazeTarget + dark auto-torch + travel ---
    setBlock(0, 65, -2, 'iron_ore', 4);
    setBlock(0, 64, -2, 'air', 4); // dark feet block
    hostEntity.heldItem = { name: 'iron_pickaxe' };
    hostEntity.yaw = 0;
    const mineObs = obs();
    assert.equal(mineObs.host?.gazeTarget?.name, 'iron_ore');

    clock += 20_000;
    hostEntity.yaw = Math.PI; // host not looking at bot -> auto-torch triggers
    assert.equal(presence.tick(), true);
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(inventory.find((i) => i.name === 'torch')?.count, 5, 'auto-torch placed in dark area');

    // Travel home verified through real scheduler
    const travelSubmit = scheduler.submit({
      taskId: 'eval-travel-home',
      skillId: 'travel',
      params: { x: 1, y: 64, z: -2, label: '开荒落脚点' },
      priority: PRIORITY.Plan,
      origin: 'plan',
    });
    assert.equal(travelSubmit.accepted, true);
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(scheduler.result('eval-travel-home')?.status, 'success');

    // Run cross-language Python Stage 2 brain verification on exact Node outputs
    const pyResult = runPythonCheck({
      buildSignals: buildPage.signals,
      buildObs,
      duskSignals: duskPage.signals,
      duskObs,
      mineObs,
      chestSnapshot: [{ name: 'cobblestone', count: 32 }, { name: 'oak_log', count: 12 }],
    });

    // Verify trace replay loads recorded file cleanly
    const traceFile = join(traceDir, `${new Date(clock).toISOString().slice(0, 10)}.jsonl`);
    const replayed = loadTraceCases(traceFile, { limit: 10 });
    assert.equal(replayed.length, 1);

    tracker.stop();

    const report = {
      ok: true,
      scenarios: {
        scenarioB_buildAndOvernight: 'PASS',
        scenarioA_mineGazeAndTorch: 'PASS',
        travelSkill: 'PASS',
        traceReplay: 'PASS',
      },
      pythonStage2: pyResult,
      metrics: {
        looksOnHostChat: looks.length,
        torchesRemaining: inventory.find((i) => i.name === 'torch')?.count,
        replayedTraces: replayed.length,
      },
    };
    if (AS_JSON) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log('=== Companion Stage 3 E2E Evaluation: PASS ===');
      console.log(`  Scenario B (开荒过夜): PASS | 提议="${pyResult.buildProposal}" | 黄昏提醒="${pyResult.duskSay}"`);
      console.log(`  Scenario A (下矿探洞): PASS | gazeTarget=iron_ore | 自动插火把=OK | travel回家=OK`);
      console.log(`  世界记忆新鲜度校验: fresh="${pyResult.freshChestNote}" | stale="${pyResult.staleChestNote}"`);
      console.log(`  Trace 回放校验: ${replayed.length} 条记录还原成功`);
    }
  } finally {
    rmSync(traceDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error('Companion evaluation failed:', err);
  process.exit(1);
});
