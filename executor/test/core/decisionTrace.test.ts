import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DecisionTrace, compactObservationForTrace, outcomeFromTaskResult } from '../../src/core/decisionTrace.js';
import type { Observation } from '../../src/core/types.js';

function sampleObservation(): Observation {
  return {
    ts: 1_700_000_000_000,
    sessionId: 's-1',
    bot: {
      username: 'Companion',
      position: { x: 10.24, y: 64, z: -3.67 },
      health: 19.5,
      food: 18,
      oxygen: 20,
      inWater: false,
      onFire: false,
      dimension: 'overworld',
    },
    inventory: [
      { name: 'oak_log', count: 4 },
      { name: 'oak_log', count: 2 },
      { name: 'torch', count: 12 },
    ],
    equipment: { hand: 'stone_pickaxe', 'off-hand': null, head: null, torso: null, legs: null, feet: null },
    entities: [],
    currentTask: null,
    chat: [],
    host: {
      username: 'Player',
      present: true,
      position: { x: 12, y: 64, z: -3 },
      distance: 1.88,
      activity: 'building',
      timeline: ['t-15s placed cobblestone x6'],
    },
    world: {
      timeOfDay: 11800,
      dayPhase: 'dusk',
      lightLevel: 9,
      nearbyInteractables: ['crafting_table'],
    },
  };
}

test('DecisionTrace rotates daily JSONL files and summarizes observation', () => {
  const dir = mkdtempSync(join(tmpdir(), 'mc-trace-'));
  try {
    let currentDate = new Date('2026-12-05T10:00:00.000Z');
    const trace = new DecisionTrace({ dir, now: () => currentDate });

    trace.record({
      kind: 'chat_route',
      sessionId: 's-1',
      intentRevision: 2,
      text: '咱们建个落脚点吧',
      router: 'planner',
      state: compactObservationForTrace(sampleObservation()),
    });

    currentDate = new Date('2026-12-06T01:00:00.000Z');
    trace.record({
      kind: 'task_end',
      sessionId: 's-1',
      intentRevision: 2,
      decision: { skillId: 'place_torch' },
      outcome: outcomeFromTaskResult({
        taskId: 't-1',
        skillId: 'place_torch',
        status: 'success',
        effectState: 'known',
        durationMs: 420,
      }),
    });

    const day1 = readFileSync(join(dir, '2026-12-05.jsonl'), 'utf8').trim().split('\n');
    const day2 = readFileSync(join(dir, '2026-12-06.jsonl'), 'utf8').trim().split('\n');
    assert.equal(day1.length, 1);
    assert.equal(day2.length, 1);

    const parsed1 = JSON.parse(day1[0]!);
    assert.equal(parsed1.kind, 'chat_route');
    assert.deepEqual(parsed1.state.inventory, { oak_log: 6, torch: 12 });
    assert.equal(parsed1.state.dayPhase, 'dusk');
    assert.equal(parsed1.state.hostActivity, 'building');

    const parsed2 = JSON.parse(day2[0]!);
    assert.equal(parsed2.outcome.status, 'success');
    assert.equal(parsed2.outcome.durationMs, 420);
    assert.deepEqual(trace.stats(), { written: 2, dropped: 0, buffered: 2 });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('DecisionTrace disabled mode records nothing', () => {
  const trace = new DecisionTrace({ enabled: false });
  assert.equal(
    trace.record({
      kind: 'host_signal',
      sessionId: 's-1',
      intentRevision: 0,
      trigger: 'activity_shift',
    }),
    null,
  );
  assert.deepEqual(trace.stats(), { written: 0, dropped: 0, buffered: 0 });
});
