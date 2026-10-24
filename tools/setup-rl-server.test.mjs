#!/usr/bin/env node
// Offline tests for tools/setup-rl-server.mjs — no network, no Minecraft, no Java needed.
//
//   node tools/setup-rl-server.test.mjs
//
// The layout is created through the same exported code path the CLI uses, with
// requireJar:false (the documented test seam) because the official 57 MB jar is
// not available offline. --check treats an unavailable jar as a warning and
// still verifies marker/properties/whitelist/ops/eula deterministically.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';

import {
  RL_ACCOUNT,
  RL_OFFLINE_UUID,
  createLayout,
  offlineUuid,
} from './setup-rl-server.mjs';
import { parseProperties } from './rcon.mjs';

const TOOLS_DIR = path.dirname(fileURLToPath(import.meta.url));
const SETUP_RL_CLI = path.join(TOOLS_DIR, 'setup-rl-server.mjs');
const FORMAL_TEMPLATE = path.join(TOOLS_DIR, 'server.properties.template');

function makeTemp(prefix = 'mc-rl-test-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function removeQuietly(target) {
  try {
    fs.rmSync(target, { recursive: true, force: true });
  } catch {
    // Best effort cleanup.
  }
}

function readProperties(rlDir) {
  return parseProperties(fs.readFileSync(path.join(rlDir, 'server.properties'), 'utf8'));
}

function runCli(args, { serverDir, rlDir }) {
  const env = {
    ...process.env,
    MC_SERVER_DIR: serverDir,
    MC_RL_SERVER_DIR: rlDir,
  };
  const result = spawnSync(process.execPath, [SETUP_RL_CLI, ...args], {
    encoding: 'utf8',
    env,
    timeout: 60000,
  });
  return {
    status: result.status,
    stdout: result.stdout ?? '',
    stderr: result.stderr ?? '',
    error: result.error,
  };
}

/** Independent MD5 construction (same algorithm as Java UUID.nameUUIDFromBytes). */
function independentOfflineUuid(name) {
  const digest = createHash('md5').update(Buffer.from(`OfflinePlayer:${name}`, 'utf8')).digest();
  digest[6] = (digest[6] & 0x0f) | 0x30;
  digest[8] = (digest[8] & 0x3f) | 0x80;
  const hex = digest.toString('hex');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

test('offline UUID equals the known Java value with version 3 and RFC 4122 variant', () => {
  // Known-correct Java UUID.nameUUIDFromBytes("OfflinePlayer:RLFighter").
  assert.equal(RL_OFFLINE_UUID, '2844c3df-a248-3df3-8235-0790538d8c24');
  assert.equal(offlineUuid(RL_ACCOUNT), RL_OFFLINE_UUID);
  assert.equal(offlineUuid('RLFighter'), independentOfflineUuid('RLFighter'));

  const hex = RL_OFFLINE_UUID.replaceAll('-', '');
  assert.equal(hex.length, 32);
  assert.match(hex, /^[0-9a-f]{32}$/);
  assert.equal(hex[12], '3', 'UUID version nibble must be 3');
  assert.ok(['8', '9', 'a', 'b'].includes(hex[16]), 'UUID variant must be RFC 4122');
});

test('managed layout uses independent RL ports, world and whitelist values', async (t) => {
  const base = makeTemp();
  const serverDir = path.join(base, 'server');
  const rlDir = path.join(base, 'server-rl');
  fs.mkdirSync(serverDir);
  t.after(() => removeQuietly(base));

  await createLayout({ serverDir, rlDir, requireJar: false, log: () => {} });

  const properties = readProperties(rlDir);
  assert.equal(properties['server-port'], '25567');
  assert.equal(properties['rcon.port'], '25576');
  assert.equal(properties['server-ip'], '127.0.0.1');
  assert.equal(properties['online-mode'], 'false');
  assert.equal(properties['white-list'], 'true');
  assert.equal(properties['enforce-whitelist'], 'true');
  assert.equal(properties['level-name'], 'rl-world');
  assert.equal(properties['level-seed'], '42');
  assert.equal(properties['level-type'], 'minecraft:flat');
  assert.equal(properties['generate-structures'], 'false');
  assert.match(properties['generator-settings'], /"minecraft:bedrock".*"minecraft:dirt".*"minecraft:grass_block"/);
  assert.equal(properties['difficulty'], 'normal');
  assert.equal(properties['gamemode'], 'survival');
  assert.equal(properties['view-distance'], '4');
  assert.equal(properties['simulation-distance'], '4');
  assert.equal(properties['max-players'], '2');
  assert.equal(properties['spawn-protection'], '0');
  assert.equal(properties['allow-nether'], 'false');
  assert.equal(properties['pvp'], 'false');
  assert.equal(typeof properties['rcon.password'], 'string');
  assert.ok(properties['rcon.password'].length >= 32, 'RCON password must be long random material');

  // The formal template genuinely uses different ports and no shared secret.
  const formal = parseProperties(fs.readFileSync(FORMAL_TEMPLATE, 'utf8'));
  assert.equal(formal['server-port'], '25566');
  assert.equal(formal['rcon.port'], '25575');
  assert.notEqual(formal['rcon.password'], properties['rcon.password']);

  assert.deepEqual(
    JSON.parse(fs.readFileSync(path.join(rlDir, 'whitelist.json'), 'utf8')),
    [{ uuid: RL_OFFLINE_UUID, name: RL_ACCOUNT }],
  );
  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(rlDir, 'ops.json'), 'utf8')), []);
  assert.match(fs.readFileSync(path.join(rlDir, 'eula.txt'), 'utf8'), /^eula=true$/m);

  const marker = JSON.parse(fs.readFileSync(path.join(rlDir, '.marker'), 'utf8'));
  assert.equal(marker.managedBy, 'tools/setup-rl-server.mjs');
  assert.equal(marker.kind, 'rl-server');
  assert.equal(marker.account, RL_ACCOUNT);
  assert.equal(marker.offlineUuid, RL_OFFLINE_UUID);
  assert.equal(marker.server.gamePort, 25567);
  assert.equal(marker.server.rconPort, 25576);
});

test('drifted managed configuration is refused and never overwritten', async (t) => {
  const base = makeTemp();
  const serverDir = path.join(base, 'server');
  const rlDir = path.join(base, 'server-rl');
  fs.mkdirSync(serverDir);
  t.after(() => removeQuietly(base));

  await createLayout({ serverDir, rlDir, requireJar: false, log: () => {} });
  const propertiesPath = path.join(rlDir, 'server.properties');
  const originalText = fs.readFileSync(propertiesPath, 'utf8');
  const originalPassword = readProperties(rlDir)['rcon.password'];
  const driftedText = originalText.replace('view-distance=4', 'view-distance=8');
  assert.notEqual(driftedText, originalText);
  fs.writeFileSync(propertiesPath, driftedText);

  const check = runCli(['--check'], { serverDir, rlDir });
  assert.equal(check.status, 1, `--check should fail on drift:\n${check.stdout}\n${check.stderr}`);
  assert.match(`${check.stdout}${check.stderr}`, /view-distance/);

  const setup = runCli([], { serverDir, rlDir });
  assert.equal(setup.status, 1, 'setup should refuse drift');
  assert.match(setup.stderr, /drift|refus/i);

  assert.equal(fs.readFileSync(propertiesPath, 'utf8'), driftedText, 'drifted file must stay untouched');
  assert.equal(readProperties(rlDir)['rcon.password'], originalPassword, 'password must not be regenerated');
  assert.ok(fs.existsSync(path.join(rlDir, 'server.properties')));
});

test('unknown non-empty target directory is refused without writing anything', async (t) => {
  const base = makeTemp();
  const serverDir = path.join(base, 'server');
  const rlDir = path.join(base, 'server-rl');
  fs.mkdirSync(serverDir);
  fs.mkdirSync(rlDir);
  const keepPath = path.join(rlDir, 'keep.txt');
  fs.writeFileSync(keepPath, 'do not touch');
  t.after(() => removeQuietly(base));

  const setup = runCli([], { serverDir, rlDir });
  assert.equal(setup.status, 1);
  assert.match(setup.stderr, /non-empty unmanaged|refusing to write/i);
  assert.equal(fs.readFileSync(keepPath, 'utf8'), 'do not touch');
  assert.equal(fs.existsSync(path.join(rlDir, '.marker')), false);
  assert.equal(fs.existsSync(path.join(rlDir, 'server.properties')), false);
});

test('--check is idempotent, non-mutating and keeps the password stable', async (t) => {
  const base = makeTemp();
  const serverDir = path.join(base, 'server');
  const rlDir = path.join(base, 'server-rl');
  fs.mkdirSync(serverDir);
  t.after(() => removeQuietly(base));

  await createLayout({ serverDir, rlDir, requireJar: false, log: () => {} });
  const propertiesPath = path.join(rlDir, 'server.properties');
  const beforeText = fs.readFileSync(propertiesPath, 'utf8');
  const beforePassword = readProperties(rlDir)['rcon.password'];

  const first = runCli(['--check'], { serverDir, rlDir });
  const second = runCli(['--check'], { serverDir, rlDir });
  assert.equal(first.status, 0, `first --check failed:\n${first.stdout}\n${first.stderr}`);
  assert.equal(second.status, 0, `second --check failed:\n${second.stdout}\n${second.stderr}`);
  assert.equal(first.stdout, second.stdout, '--check output must be deterministic');
  assert.match(first.stdout, /result: OK/);
  assert.equal(fs.readFileSync(propertiesPath, 'utf8'), beforeText, '--check must not mutate');
  assert.equal(readProperties(rlDir)['rcon.password'], beforePassword);
});

test('repeated layout creation preserves password, whitelist and marker createdAt', async (t) => {
  const base = makeTemp();
  const serverDir = path.join(base, 'server');
  const rlDir = path.join(base, 'server-rl');
  fs.mkdirSync(serverDir);
  t.after(() => removeQuietly(base));

  const first = await createLayout({ serverDir, rlDir, requireJar: false, log: () => {} });
  const firstPassword = readProperties(rlDir)['rcon.password'];
  const firstMarker = JSON.parse(fs.readFileSync(path.join(rlDir, '.marker'), 'utf8'));
  const firstWhitelist = fs.readFileSync(path.join(rlDir, 'whitelist.json'), 'utf8');

  const second = await createLayout({ serverDir, rlDir, requireJar: false, log: () => {} });
  const secondPassword = readProperties(rlDir)['rcon.password'];
  const secondMarker = JSON.parse(fs.readFileSync(path.join(rlDir, '.marker'), 'utf8'));

  assert.equal(firstPassword, secondPassword);
  assert.equal(firstMarker.createdAt, secondMarker.createdAt);
  assert.equal(fs.readFileSync(path.join(rlDir, 'whitelist.json'), 'utf8'), firstWhitelist);
  assert.equal(first.passwordCreated, true);
  assert.equal(second.passwordCreated, false);
  assert.equal(second.whitelistUuid, RL_OFFLINE_UUID);
});

test('a managed directory without a world can regenerate missing properties', async (t) => {
  const base = makeTemp();
  const serverDir = path.join(base, 'server');
  const rlDir = path.join(base, 'server-rl');
  fs.mkdirSync(serverDir);
  t.after(() => removeQuietly(base));

  await createLayout({ serverDir, rlDir, requireJar: false, log: () => {} });
  fs.unlinkSync(path.join(rlDir, 'server.properties'));

  const repaired = await createLayout({ serverDir, rlDir, requireJar: false, log: () => {} });
  assert.equal(repaired.passwordCreated, true);
  const properties = readProperties(rlDir);
  assert.equal(properties['server-port'], '25567');
  assert.ok(properties['rcon.password'].length >= 32);
});

test('a managed directory with an existing world but missing properties is refused', async (t) => {
  const base = makeTemp();
  const serverDir = path.join(base, 'server');
  const rlDir = path.join(base, 'server-rl');
  fs.mkdirSync(serverDir);
  t.after(() => removeQuietly(base));

  await createLayout({ serverDir, rlDir, requireJar: false, log: () => {} });
  const propertiesPath = path.join(rlDir, 'server.properties');
  fs.unlinkSync(propertiesPath);
  fs.mkdirSync(path.join(rlDir, 'rl-world'));
  fs.writeFileSync(path.join(rlDir, 'rl-world', 'level.dat'), 'fixture');

  await assert.rejects(
    createLayout({ serverDir, rlDir, requireJar: false, log: () => {} }),
    /world|properties/i,
  );
  assert.equal(fs.existsSync(propertiesPath), false, 'no new password may be invented next to a world');
});

test('a marker owned by another tool is refused', async (t) => {
  const base = makeTemp();
  const serverDir = path.join(base, 'server');
  const rlDir = path.join(base, 'server-rl');
  fs.mkdirSync(serverDir);
  fs.mkdirSync(rlDir);
  fs.writeFileSync(
    path.join(rlDir, '.marker'),
    `${JSON.stringify({ managedBy: 'tools/setup-server.mjs', kind: 'minecraft-server', version: 1 }, null, 2)}\n`,
  );
  t.after(() => removeQuietly(base));

  const setup = runCli([], { serverDir, rlDir });
  assert.equal(setup.status, 1);
  assert.match(setup.stderr, /refusing to manage|belongs to/i);
});
