#!/usr/bin/env node
/**
 * Live acceptance for the deterministic skills against a real Minecraft 1.21.6
 * server and the running executor bridge.
 *
 * It is deliberately *bot-only*: scenarios are prepared with RCON on the local
 * dedicated server (give/fill/setblock/summon) and every action is requested
 * through the public HTTP bridge as a standalone atomic plan (no commandId, so
 * Plan priority 3). No human host is required and no formal-world data is
 * touched beyond the isolated test area around spawn.
 *
 * Evidence is written to validation/live-skill-acceptance.json: each plan's
 * authoritative record (statuses, metrics, data) plus RCON world checks.
 *
 * Prerequisites:
 *   node tools/setup-server.mjs --accept-eula && node tools/start-server.mjs
 *   executor running with BRIDGE_PORT=8766 and HOST_PLAYER set (may be absent)
 *
 * Usage:
 *   node scripts/live-acceptance.mjs [--base-url http://127.0.0.1:8766]
 *     [--rcon-properties .server/server.properties] [--out validation/live-skill-acceptance.json]
 *     [--skip-build] [--skip-combat] [--timeout-ms 300000]
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { rconCommand, readRconPasswordFromProperties } from '../tools/rcon.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};
const has = (name) => args.includes(name);

const BASE_URL = arg('--base-url', 'http://127.0.0.1:8766');
const RCON_PROPERTIES = resolve(ROOT, arg('--rcon-properties', '.server/server.properties'));
const OUT = resolve(ROOT, arg('--out', 'validation/live-skill-acceptance.json'));
const PLAN_TIMEOUT_MS = Number(arg('--timeout-ms', '300000'));
const SKIP_BUILD = has('--skip-build');
const ONLY_BUILD = has('--only-build');
const SKIP_COMBAT = has('--skip-combat');

const rconPassword = readRconPasswordFromProperties(RCON_PROPERTIES);
async function rcon(command) {
  const out = await rconCommand({
    host: '127.0.0.1',
    port: 25575,
    password: rconPassword,
    command,
  });
  return out;
}

async function http(method, path, body) {
  const res = await fetch(`${BASE_URL}${path}`, {
    method,
    headers: body === undefined ? {} : { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  let json;
  try {
    json = text.length > 0 ? JSON.parse(text) : null;
  } catch {
    json = { raw: text };
  }
  return { status: res.status, json };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const evidence = {
  generatedAt: new Date().toISOString(),
  baseUrl: BASE_URL,
  server: { version: null, seed: null },
  setup: [],
  scenarios: [],
  summary: { passed: 0, failed: 0, skipped: 0, ok: false },
};

function record(name, passed, details) {
  evidence.scenarios.push({ name, passed, at: new Date().toISOString(), ...details });
  if (passed) evidence.summary.passed += 1;
  else evidence.summary.failed += 1;
  console.log(`${passed ? 'PASS' : 'FAIL'} ${name}${details.reason ? ` — ${details.reason}` : ''}`);
}

let planSerial = 0;
async function runPlan(label, steps, verify) {
  const health = await http('GET', '/health');
  if (health.status !== 200) throw new Error(`health failed: ${health.status}`);
  const { sessionId, intentRevision } = health.json;
  const planId = `live-${Date.now()}-${++planSerial}`;
  const body = {
    schemaVersion: '1',
    sessionId,
    intentRevision,
    requestId: `req-${planId}`,
    planId,
    steps: steps.map((s, i) => ({ taskId: `${planId}-s${i}`, skillId: s.skillId, params: s.params ?? {} })),
  };
  const started = Date.now();
  const accepted = await http('POST', '/plans', body);
  if (accepted.status !== 202 && accepted.status !== 200) {
    record(label, false, { reason: `plan rejected ${accepted.status}: ${JSON.stringify(accepted.json).slice(0, 400)}`, steps });
    return { ok: false, record: accepted.json };
  }
  let recordJson = accepted.json;
  const deadline = Date.now() + PLAN_TIMEOUT_MS;
  for (;;) {
    const got = await http('GET', `/plans/${planId}`);
    recordJson = got.json;
    const status = recordJson?.status;
    if (status === 'done' || status === 'failed' || status === 'cancelled') break;
    if (Date.now() > deadline) {
      record(label, false, { reason: `timeout after ${PLAN_TIMEOUT_MS}ms (status=${status})`, plan: recordJson, steps, elapsedMs: Date.now() - started });
      return { ok: false, record: recordJson };
    }
    await sleep(400);
  }
  const elapsedMs = Date.now() - started;
  const allSuccess = recordJson.status === 'done' && (recordJson.steps ?? []).every((s) => s.status === 'success');
  let verified = { ok: true, details: {} };
  if (verify) {
    try {
      verified = await verify(recordJson);
    } catch (err) {
      verified = { ok: false, details: { error: String(err) } };
    }
  }
  const ok = allSuccess && verified.ok;
  record(label, ok, {
    reason: ok ? undefined : `plan=${recordJson.status} ${JSON.stringify((verified.details ?? {}).error ?? '')}`,
    planId,
    status: recordJson.status,
    elapsedMs,
    steps: (recordJson.steps ?? []).map((s) => ({ skillId: s.skillId, status: s.status, metrics: s.result?.metrics, data: s.result?.data, reason: s.result?.reason, effectState: s.result?.effectState })),
    verify: verified.details,
  });
  return { ok, record: recordJson };
}

async function blockAt(x, y, z) {
  const out = await rcon(`execute if block ${x} ${y} ${z} minecraft:air`);
  return out.includes('Test passed') ? 'air' : 'solid';
}

async function main() {
  const health = await http('GET', '/health');
  if (health.status !== 200) throw new Error(`bridge not reachable at ${BASE_URL}`);
  const skills = await http('GET', '/skills');
  const skillCount = skills.json?.count ?? skills.json?.skills?.length ?? 0;
  evidence.server.version = (await rcon('version')).slice(0, 80);
  evidence.server.seed = (await rcon('seed')).trim();

  console.log(`skill catalogue: ${skillCount}; server: ${evidence.server.version}`);
  record('bridge-and-catalogue', health.json.ok === true && skillCount === 13, {
    details: { health: health.json, skillCount },
  });

  // ---- scenario setup -----------------------------------------------------
  const setupCommands = [
    'gamerule keepInventory true',
    'gamerule doDaylightCycle false',
    'gamerule doWeatherCycle false',
    'gamerule naturalRegeneration true',
    'gamerule mobGriefing false',
    'difficulty normal',
    'time set 6000',
    'weather clear',
    'fill -18 68 -18 18 68 18 minecraft:grass_block',
    'fill -18 69 -18 18 76 18 minecraft:air',
    'fill -4 69 -4 -3 70 -4 minecraft:oak_log',
    // A raised ore column is visible from a distance; a block embedded flush
    // with the ground has its top face occluded at grazing angles.
    'setblock 4 69 4 minecraft:coal_ore',
    'setblock 4 70 4 minecraft:coal_ore',
    'setblock 5 69 4 minecraft:coal_ore',
    'clear Companion',
    'give Companion oak_log 16',
    'give Companion iron_pickaxe 1',
    'give Companion iron_sword 1',
    'tp Companion 0.5 69 0.5',
  ];
  for (const command of setupCommands) {
    const out = await rcon(command).catch((err) => `ERROR ${err.message}`);
    evidence.setup.push({ command, out: String(out).slice(0, 160) });
  }
  // Let the chunk/inventory updates from the RCON setup settle before the
  // first plan (large fills otherwise compete with the crafting window sync).
  await sleep(3000);
  const obs = await http('GET', '/observation');
  const pos = obs.json?.bot?.position ?? null;
  record('scenario-setup', pos !== null && Math.abs(pos.x - 0.5) < 3 && Math.abs(pos.z - 0.5) < 3, {
    details: { position: pos, health: obs.json?.bot?.health, inventory: obs.json?.inventory?.slice(0, 6) },
  });

  // ---- crafting chain -----------------------------------------------------
  if (!ONLY_BUILD) {
  await runPlan('craft-planks', [{ skillId: 'craft_item', params: { item: 'oak_planks', count: 8 } }], (plan) => {
    const data = plan.steps?.[0]?.result?.data ?? {};
    return { ok: data.kind === 'crafted' && (data.actualCount ?? 0) >= 8, details: { data } };
  });
  await runPlan('craft-table', [{ skillId: 'craft_item', params: { item: 'crafting_table', count: 1 } }], (plan) => {
    const data = plan.steps?.[0]?.result?.data ?? {};
    return { ok: data.kind === 'crafted', details: { data } };
  });
  await runPlan('place-table', [{ skillId: 'place_block', params: { block: 'crafting_table', near: 'bot', distance: 3 } }], async (plan) => {
    const data = plan.steps?.[0]?.result?.data ?? {};
    const p = data.position;
    const present = p ? (await blockAt(Math.round(p.x), Math.round(p.y), Math.round(p.z))) === 'solid' : false;
    return { ok: data.kind === 'placed' && present, details: { data, worldSolid: present } };
  });
  await runPlan('craft-sword', [{ skillId: 'craft_item', params: { item: 'wooden_sword', count: 1 } }], (plan) => {
    const data = plan.steps?.[0]?.result?.data ?? {};
    return { ok: data.kind === 'crafted' && (data.actualCount ?? 0) >= 1, details: { data } };
  });
  await runPlan('equip-sword', [{ skillId: 'equip_item', params: { item: 'wooden_sword', slot: 'hand' } }], async (plan) => {
    const data = plan.steps?.[0]?.result?.data ?? {};
    const obsAfter = await http('GET', '/observation');
    const hand = obsAfter.json?.equipment?.hand ?? null;
    return { ok: data.kind === 'equipped' && hand === 'wooden_sword', details: { data, hand } };
  });

  // ---- mining -------------------------------------------------------------
  await runPlan('equip-pickaxe', [{ skillId: 'equip_item', params: { item: 'iron_pickaxe', slot: 'hand' } }], async () => {
    const obsAfter = await http('GET', '/observation');
    return { ok: obsAfter.json?.equipment?.hand === 'iron_pickaxe', details: { hand: obsAfter.json?.equipment?.hand } };
  });
  await runPlan('mine-coal-ore', [{ skillId: 'mine_blocks', params: { block: 'coal_ore', count: 2, radius: 16 } }], async (plan) => {
    const data = plan.steps?.[0]?.result?.data ?? {};
    const remaining = [];
    for (const [x, y, z] of [[4, 69, 4], [4, 70, 4], [5, 69, 4]]) remaining.push(await blockAt(x, y, z));
    const changed = remaining.filter((b) => b === 'air').length;
    return { ok: data.kind === 'mined' && changed >= 1, details: { data, blocksNow: remaining } };
  });
  await runPlan('collect-logs', [{ skillId: 'collect_blocks', params: { block: 'oak_log', count: 2, radius: 32 } }], (plan) => {
    const data = plan.steps?.[0]?.result?.data ?? {};
    const metrics = plan.steps?.[0]?.result?.metrics ?? {};
    return { ok: (metrics.collected ?? 0) >= 2 || data.collected >= 2, details: { data, metrics } };
  });

  // ---- combat -------------------------------------------------------------
  if (!SKIP_COMBAT) {
    await rcon('summon zombie 12 69 0 {NoAI:1b,PersistenceRequired:1b}');
    await rcon('effect give Companion regeneration 10 2 true');
    await runPlan('attack-zombie', [{ skillId: 'equip_item', params: { item: 'iron_sword', slot: 'hand' } }, { skillId: 'attack_mob', params: { target: 'hostile', count: 1, radius: 16 } }], (plan) => {
      const data = plan.steps?.[1]?.result?.data ?? {};
      const killed = Array.isArray(data.killed) ? data.killed.length : 0;
      return { ok: data.kind === 'combat' && killed >= 1, details: { data, killed } };
    });
  } else {
    evidence.summary.skipped += 1;
    console.log('SKIP attack-zombie (--skip-combat)');
  }
  } // end !ONLY_BUILD

  // ---- building -----------------------------------------------------------
  if (!SKIP_BUILD) {
    await rcon('clear Companion');
    await rcon('give Companion oak_planks 80');
    // Keep the footprint area free of the previously placed table/logs.
    await rcon('fill -18 69 -18 18 76 18 minecraft:air');
    await rcon('fill -18 68 -18 18 68 18 minecraft:grass_block');
    await rcon('tp Companion 0.5 69 0.5');
    await sleep(1200);
    await runPlan('build-hut', [{ skillId: 'build_shelter', params: { blueprint: 'hut_5x5', material: 'oak_planks', near: 'bot', distance: 8 } }], async (plan) => {
      const data = plan.steps?.[0]?.result?.data ?? {};
      return { ok: data.kind === 'built' && data.complete === true, details: { data } };
    });
  } else {
    evidence.summary.skipped += 1;
    console.log('SKIP build-hut (--skip-build)');
  }

  evidence.summary.ok = evidence.summary.failed === 0;
  mkdirSync(dirname(OUT), { recursive: true });
  writeFileSync(OUT, `${JSON.stringify(evidence, null, 2)}\n`);
  console.log(`\n${evidence.summary.ok ? 'LIVE ACCEPTANCE PASSED' : 'LIVE ACCEPTANCE FAILED'}: ${evidence.summary.passed} passed, ${evidence.summary.failed} failed, ${evidence.summary.skipped} skipped`);
  console.log(`evidence: ${OUT}`);
  process.exitCode = evidence.summary.ok ? 0 : 1;
}

main().catch((err) => {
  console.error(`live-acceptance failed: ${err?.stack ?? err}`);
  process.exitCode = 1;
});
