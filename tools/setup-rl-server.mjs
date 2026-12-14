#!/usr/bin/env node
// Prepare the isolated RL training server directory (.server-rl).
//
// The RL server is a managed *copy* of the formal server jar with its own
// properties, world, password and whitelist:
//   * game port 25567, RCON 25576, loopback only, offline auth
//   * whitelist enforced for exactly one offline account: RLFighter
//   * ops empty, pvp on (self-play), nether off, view/simulation distance 4
//   * level-name=rl-world, level-seed=42, flat plains (bedrock/dirt/grass)
//   * independent random RCON password written only here
//   * offline UUID computed exactly like Java UUID.nameUUIDFromBytes:
//     MD5("OfflinePlayer:RLFighter"), version 3, RFC 4122 variant
//
// Refusal rules:
//   * an unknown, non-empty .server-rl directory is never written
//   * drifted managed config is refused (never overwrite world or password)
//   * setup requires the accepted formal server (.server) jar + EULA; the jar
//     SHA1/size is verified before and after copying
//
// For the offline unit tests only, createLayout({ requireJar: false }) skips the
// source jar/EULA preconditions; the CLI always requires them.
//
//   node tools/setup-rl-server.mjs --check
//   node tools/setup-rl-server.mjs

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { parseProperties, readRconPasswordFromProperties } from './rcon.mjs';
import {
  isEulaAccepted,
  resolveServerDir,
  REPO_ROOT,
  assertNodeVersion,
  findJava,
} from './start-server.mjs';
import {
  JAR_SHA1,
  JAR_SIZE,
  MARKER_NAME,
  readMarker,
  verifyJar,
} from './setup-server.mjs';

export const RL_MANAGED_BY = 'tools/setup-rl-server.mjs';
export const RL_MARKER_KIND = 'rl-server';
export const RL_ACCOUNT = 'RLFighter';
export const RL_GAME_PORT = 25567;
export const RL_RCON_PORT = 25576;
export const RL_LEVEL_NAME = 'rl-world';
export const RL_LEVEL_SEED = '42';
export const RL_OFFLINE_UUID = '2844c3df-a248-3df3-8235-0790538d8c24';

const RL_GENERATOR_SETTINGS = '{"layers":[{"block":"minecraft:bedrock","height":1},'
  + '{"block":"minecraft:dirt","height":2},'
  + '{"block":"minecraft:grass_block","height":1}],"biome":"minecraft:plains"}';

export const REQUIRED_RL_PROPERTIES = Object.freeze({
  'server-port': String(RL_GAME_PORT),
  'server-ip': '127.0.0.1',
  'online-mode': 'false',
  'white-list': 'true',
  'enforce-whitelist': 'true',
  'enable-rcon': 'true',
  'rcon.port': String(RL_RCON_PORT),
  'level-name': RL_LEVEL_NAME,
  'level-seed': RL_LEVEL_SEED,
  'level-type': 'minecraft:flat',
  'generator-settings': RL_GENERATOR_SETTINGS,
  'generate-structures': 'false',
  difficulty: 'normal',
  gamemode: 'survival',
  'view-distance': '4',
  'simulation-distance': '4',
  'max-players': '2',
  'spawn-protection': '0',
  'allow-nether': 'false',
  pvp: 'true',
});

export const RL_EULA_TEXT = [
  '#By changing the setting below to TRUE you are indicating your agreement to our EULA (https://aka.ms/MinecraftEULA).',
  '#Inherited from the accepted formal server EULA by tools/setup-rl-server.mjs.',
  'eula=true',
  '',
].join('\n');

/**
 * Java UUID.nameUUIDFromBytes(name.getBytes(UTF_8)):
 * MD5 digest, set version 3 and the RFC 4122 variant, then format as a UUID.
 */
export function offlineUuid(name) {
  const digest = crypto.createHash('md5').update(`OfflinePlayer:${name}`, 'utf8').digest();
  digest[6] = (digest[6] & 0x0f) | 0x30;
  digest[8] = (digest[8] & 0x3f) | 0x80;
  const hex = digest.toString('hex');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

if (offlineUuid(RL_ACCOUNT) !== RL_OFFLINE_UUID) {
  throw new Error('internal error: offline UUID constant does not match UUID.nameUUIDFromBytes');
}

/** Absolute RL server directory; MC_RL_SERVER_DIR exists so tooling can run in temp dirs. */
export function resolveRlDir({ env = process.env, repoRoot = REPO_ROOT } = {}) {
  const configured = env.MC_RL_SERVER_DIR;
  if (typeof configured === 'string' && configured.trim().length > 0) {
    return path.resolve(repoRoot, configured);
  }
  return path.join(repoRoot, '.server-rl');
}

export function rlPropertiesText(password) {
  return [
    '# Managed by tools/setup-rl-server.mjs — isolated RL training server.',
    '# Own ports, own password, own world; never shares the formal server world or RCON.',
    '# Regenerated only on first setup; drift is refused. Do not commit this file.',
    `server-port=${RL_GAME_PORT}`,
    'server-ip=127.0.0.1',
    'online-mode=false',
    'white-list=true',
    'enforce-whitelist=true',
    'enable-rcon=true',
    `rcon.port=${RL_RCON_PORT}`,
    `rcon.password=${password}`,
    `level-name=${RL_LEVEL_NAME}`,
    `level-seed=${RL_LEVEL_SEED}`,
    'level-type=minecraft\\:flat',
    'generator-settings={"layers":[{"block":"minecraft\\:bedrock","height":1},'
      + '{"block":"minecraft\\:dirt","height":2},'
      + '{"block":"minecraft\\:grass_block","height":1}],"biome":"minecraft\\:plains"}',
    'generate-structures=false',
    'difficulty=normal',
    'gamemode=survival',
    'view-distance=4',
    'simulation-distance=4',
    'max-players=2',
    'spawn-protection=0',
    'allow-nether=false',
    'pvp=true',
    '',
  ].join('\n');
}

function requiredProblems(parsed) {
  const problems = [];
  for (const [key, expected] of Object.entries(REQUIRED_RL_PROPERTIES)) {
    const actual = parsed[key];
    if (actual !== expected) {
      problems.push(`${key}: found ${JSON.stringify(actual ?? null)}, expected ${JSON.stringify(expected)}`);
    }
  }
  return problems;
}

function readJsonIfExists(filePath) {
  if (!fs.existsSync(filePath)) return undefined;
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch {
    return { invalid: true };
  }
}

function whitelistProblems(whitelistPath) {
  const whitelist = readJsonIfExists(whitelistPath);
  if (whitelist === undefined) return { problems: [], missing: true };
  if (whitelist && whitelist.invalid) return { problems: [`${whitelistPath} is not valid JSON`], missing: false };
  if (!Array.isArray(whitelist)) return { problems: [`${whitelistPath} must be a JSON array`], missing: false };
  if (whitelist.length !== 1) {
    return { problems: [`${whitelistPath} must contain exactly RLFighter (found ${whitelist.length} entries)`], missing: false };
  }
  const entry = whitelist[0] ?? {};
  if (String(entry.uuid ?? '').toLowerCase() !== RL_OFFLINE_UUID || entry.name !== RL_ACCOUNT) {
    return {
      problems: [`${whitelistPath} must contain RLFighter with offline UUID ${RL_OFFLINE_UUID}`],
      missing: false,
    };
  }
  return { problems: [], missing: false };
}

function opsProblems(opsPath) {
  const ops = readJsonIfExists(opsPath);
  if (ops === undefined) return { problems: [], missing: true };
  if (ops && ops.invalid) return { problems: [`${opsPath} is not valid JSON`], missing: false };
  if (!Array.isArray(ops)) return { problems: [`${opsPath} must be a JSON array`], missing: false };
  if (ops.length > 0) return { problems: [`${opsPath} must stay empty (RL account must not be op)`], missing: false };
  return { problems: [], missing: false };
}

function assertOwnMarker(marker, rlDir) {
  if (marker && !marker.invalid && marker.managedBy === RL_MANAGED_BY && marker.kind === RL_MARKER_KIND) {
    return;
  }
  throw new Error(
    `refusing to manage ${rlDir}: ${MARKER_NAME} belongs to `
    + `${marker?.managedBy ?? 'an unknown tool'}/${marker?.kind ?? 'unknown kind'}`,
  );
}

function preflightTarget(rlDir) {
  const state = {
    exists: fs.existsSync(rlDir),
    marker: null,
    properties: null,
    whitelist: null,
    ops: null,
    problems: [],
  };
  if (!state.exists) return state;

  const entries = fs.readdirSync(rlDir);
  state.marker = readMarker(rlDir);
  if (state.marker) {
    assertOwnMarker(state.marker, rlDir);
  } else if (entries.length > 0) {
    throw new Error(
      `refusing to write into non-empty unmanaged directory ${rlDir}: no ${MARKER_NAME} found. `
      + 'Move it away or choose another directory (MC_RL_SERVER_DIR).',
    );
  }

  const propertiesPath = path.join(rlDir, 'server.properties');
  if (fs.existsSync(propertiesPath)) {
    const parsed = parseProperties(fs.readFileSync(propertiesPath, 'utf8'));
    const password = parsed['rcon.password'];
    const problems = requiredProblems(parsed);
    if (typeof password !== 'string' || password.length === 0) {
      problems.push('rcon.password is missing; the existing password must be restored, never regenerated');
    }
    state.properties = { path: propertiesPath, parsed, password, problems };
    state.problems.push(...problems.map((problem) => `properties: ${problem}`));
  } else if (state.marker) {
    const worldDir = path.join(rlDir, RL_LEVEL_NAME);
    let hasWorld = false;
    try {
      hasWorld = fs.existsSync(worldDir) && fs.readdirSync(worldDir).length > 0;
    } catch {
      hasWorld = true;
    }
    if (hasWorld) {
      // Never invent a new password for a directory that already contains a
      // world: the existing RCON password may be gone from disk, so this needs
      // a deliberate human decision instead of silent regeneration.
      state.problems.push('managed directory is missing server.properties but contains a world; refusing to regenerate the password');
    }
  }

  const whitelist = whitelistProblems(path.join(rlDir, 'whitelist.json'));
  state.whitelist = whitelist;
  state.problems.push(...whitelist.problems);

  const ops = opsProblems(path.join(rlDir, 'ops.json'));
  state.ops = ops;
  state.problems.push(...ops.problems);

  if (state.problems.length > 0) {
    throw new Error(`refusing to continue with drifted configuration in ${rlDir}:\n  ${state.problems.join('\n  ')}`);
  }
  return state;
}

function writeRlMarker(rlDir, { createdAt, jar } = {}) {
  const marker = {
    managedBy: RL_MANAGED_BY,
    kind: RL_MARKER_KIND,
    version: 1,
    createdAt: createdAt ?? new Date().toISOString(),
    account: RL_ACCOUNT,
    offlineUuid: RL_OFFLINE_UUID,
    server: {
      host: '127.0.0.1',
      gamePort: RL_GAME_PORT,
      rconPort: RL_RCON_PORT,
      levelName: RL_LEVEL_NAME,
      levelSeed: RL_LEVEL_SEED,
    },
    sourceJar: jar ?? { sha1: JAR_SHA1, size: JAR_SIZE },
  };
  fs.writeFileSync(path.join(rlDir, MARKER_NAME), `${JSON.stringify(marker, null, 2)}\n`, { mode: 0o644 });
  return marker;
}

/**
 * Create/repair the managed RL layout.
 *
 * @param {object} options
 * @param {string} options.serverDir source formal server directory (needs accepted EULA + official jar)
 * @param {string} options.rlDir target RL directory
 * @param {boolean} [options.requireJar] verify + copy the official jar (default true)
 * @param {(message: string) => void} [options.log]
 */
export async function createLayout({
  serverDir = resolveServerDir(),
  rlDir = resolveRlDir(),
  requireJar = true,
  log = console.log,
} = {}) {
  // 1. Target state and drift are validated before touching anything or
  //    requiring the source jar, so drifted/unknown dirs fail deterministically.
  const state = preflightTarget(rlDir);

  // 2. Source preconditions (real setup only; tests use requireJar:false).
  let sourceJar = null;
  if (requireJar) {
    if (!fs.existsSync(serverDir)) {
      throw new Error(`source server directory not found: ${serverDir}\nRun first: node tools/setup-server.mjs --accept-eula`);
    }
    if (!isEulaAccepted(serverDir)) {
      throw new Error(`source .server EULA is not accepted (${path.join(serverDir, 'eula.txt')})\nRun first: node tools/setup-server.mjs --accept-eula`);
    }
    sourceJar = await verifyJar(path.join(serverDir, 'server.jar'));
    if (!sourceJar.ok) {
      throw new Error(
        `source jar ${path.join(serverDir, 'server.jar')} is missing or does not match the official `
        + `sha1 ${JAR_SHA1} / size ${JAR_SIZE}; run: node tools/setup-server.mjs --accept-eula`,
      );
    }
  }

  // Mark the directory as managed before any substantial write, so a failed
  // copy can be repaired instead of leaving a non-empty unmanaged directory.
  fs.mkdirSync(rlDir, { recursive: true });
  writeRlMarker(rlDir, {
    createdAt: state.marker?.createdAt,
    jar: sourceJar ? { sha1: sourceJar.sha1, size: sourceJar.size } : undefined,
  });

  // 3. server.properties: generate once, never overwrite the password/config.
  const propertiesPath = path.join(rlDir, 'server.properties');
  let password;
  let propertiesCreated = false;
  if (fs.existsSync(propertiesPath)) {
    password = readRconPasswordFromProperties(propertiesPath);
    if (process.platform !== 'win32') {
      try { fs.chmodSync(propertiesPath, 0o600); } catch {}
    }
  } else {
    password = crypto.randomBytes(24).toString('base64url');
    fs.writeFileSync(propertiesPath, rlPropertiesText(password), { mode: 0o600 });
    propertiesCreated = true;
    log(`setup-rl-server: generated ${propertiesPath}; RCON password stored there (value not printed)`);
  }

  // 4. EULA: inherit the operator's formal-server acceptance.
  const eulaPath = path.join(rlDir, 'eula.txt');
  if (!isEulaAccepted(rlDir)) {
    fs.writeFileSync(eulaPath, RL_EULA_TEXT, { mode: 0o644 });
    log('setup-rl-server: wrote eula.txt (inherited from the accepted formal server EULA)');
  }

  // 5. Copy the jar (never share worlds; the jar is a verified copy).
  let jarState = null;
  if (requireJar) {
    const targetJarPath = path.join(rlDir, 'server.jar');
    const current = fs.existsSync(targetJarPath) ? await verifyJar(targetJarPath) : { exists: false, ok: false };
    if (current.ok) {
      jarState = { copied: false, sha1: current.sha1, size: current.size };
      log('setup-rl-server: existing server.jar verified (sha1+size), copy skipped');
    } else {
      const sourceJarPath = path.join(serverDir, 'server.jar');
      fs.copyFileSync(sourceJarPath, targetJarPath);
      const copied = await verifyJar(targetJarPath);
      if (!copied.ok) {
        try {
          fs.unlinkSync(targetJarPath);
        } catch {
          // Already gone.
        }
        throw new Error('copied server.jar failed verification and was deleted');
      }
      jarState = { copied: true, sha1: copied.sha1, size: copied.size };
      log(`setup-rl-server: copied server.jar (sha1 ${copied.sha1}, ${copied.size} bytes) from ${sourceJarPath}`);
    }
  }

  // 6. Whitelist: exactly RLFighter with the Java offline UUID.
  const whitelistPath = path.join(rlDir, 'whitelist.json');
  if (!fs.existsSync(whitelistPath)) {
    fs.writeFileSync(
      whitelistPath,
      `${JSON.stringify([{ uuid: RL_OFFLINE_UUID, name: RL_ACCOUNT }], null, 2)}\n`,
      { mode: 0o644 },
    );
    log(`setup-rl-server: wrote whitelist.json (${RL_ACCOUNT} ${RL_OFFLINE_UUID})`);
  }

  // 7. Ops must stay empty; only write the file when absent.
  const opsPath = path.join(rlDir, 'ops.json');
  if (!fs.existsSync(opsPath)) {
    fs.writeFileSync(opsPath, '[]\n', { mode: 0o644 });
  }

  return {
    rlDir,
    propertiesPath,
    passwordCreated: propertiesCreated,
    whitelistUuid: RL_OFFLINE_UUID,
    jar: jarState,
  };
}

// ---------------------------------------------------------------------------
// --check
// ---------------------------------------------------------------------------

export async function checkRlServer({
  rlDir = resolveRlDir(),
  serverDir = resolveServerDir(),
  javaFinder = findJava,
} = {}) {
  const lines = ['setup-rl-server check'];
  const errors = [];
  const warnings = [];
  lines.push(`  target: ${rlDir}`);

  if (!fs.existsSync(rlDir)) {
    lines.push('  target: missing (not set up)');
    lines.push('  result: FAIL (missing target)');
    console.log(lines.join('\n'));
    return 1;
  }

  const marker = readMarker(rlDir);
  if (marker && !marker.invalid && marker.managedBy === RL_MANAGED_BY && marker.kind === RL_MARKER_KIND) {
    lines.push('  marker: ok (managed by tools/setup-rl-server.mjs)');
  } else {
    lines.push(`  marker: INVALID (managedBy=${marker?.managedBy ?? 'unknown'}, kind=${marker?.kind ?? 'unknown'})`);
    errors.push('marker');
  }

  const propertiesPath = path.join(rlDir, 'server.properties');
  if (!fs.existsSync(propertiesPath)) {
    lines.push('  properties: missing');
    errors.push('properties');
  } else {
    const parsed = parseProperties(fs.readFileSync(propertiesPath, 'utf8'));
    const problems = requiredProblems(parsed);
    const password = parsed['rcon.password'];
    if (typeof password !== 'string' || password.length === 0) {
      problems.push('rcon.password missing');
    }
    if (problems.length === 0) {
      lines.push(`  properties: ok (${REQUIRED_RL_PROPERTIES['server-ip']}:${RL_GAME_PORT}, rcon ${RL_RCON_PORT}; password stored, value hidden)`);
    } else {
      lines.push(`  properties: DRIFT (${problems.join('; ')})`);
      errors.push('properties');
    }
  }

  const whitelist = whitelistProblems(path.join(rlDir, 'whitelist.json'));
  if (whitelist.problems.length === 0 && !whitelist.missing) {
    lines.push(`  whitelist: ok (${RL_ACCOUNT} ${RL_OFFLINE_UUID})`);
  } else if (whitelist.missing) {
    lines.push('  whitelist: missing');
    errors.push('whitelist');
  } else {
    lines.push(`  whitelist: INVALID (${whitelist.problems.join('; ')})`);
    errors.push('whitelist');
  }

  const ops = opsProblems(path.join(rlDir, 'ops.json'));
  if (ops.problems.length === 0 && !ops.missing) {
    lines.push('  ops: ok (empty)');
  } else if (ops.missing) {
    lines.push('  ops: missing (will be created empty by setup)');
    warnings.push('ops-missing');
  } else {
    lines.push(`  ops: INVALID (${ops.problems.join('; ')})`);
    errors.push('ops');
  }

  if (isEulaAccepted(rlDir)) {
    lines.push('  eula: ok (accepted)');
  } else {
    lines.push('  eula: not accepted');
    errors.push('eula');
  }

  const targetJarPath = path.join(rlDir, 'server.jar');
  const sourceJarPath = path.join(serverDir, 'server.jar');
  const targetJar = await verifyJar(targetJarPath);
  if (targetJar.ok) {
    lines.push(`  jar: ok sha1=${targetJar.sha1} size=${targetJar.size}`);
  } else if (targetJar.exists) {
    lines.push(`  jar: MISMATCH sha1=${targetJar.sha1} size=${targetJar.size} (expected sha1=${JAR_SHA1} size=${JAR_SIZE})`);
    errors.push('jar');
  } else if (fs.existsSync(sourceJarPath)) {
    lines.push('  jar: missing from target while the source jar exists; re-run setup to copy it');
    errors.push('jar');
  } else {
    lines.push('  jar: absent and no source .server/server.jar to verify (hash check skipped)');
    warnings.push('jar-unverified');
  }

  try {
    const java = javaFinder();
    lines.push(`  java: ok ${java.path} (Java ${java.version})`);
  } catch (error) {
    lines.push(`  java: not available (${String(error.message).split('\n')[0]})`);
    warnings.push('java');
  }

  if (errors.length > 0) {
    lines.push(`  result: FAIL (${errors.join(', ')})`);
  } else if (warnings.length > 0) {
    lines.push(`  result: OK (${warnings.length} warning${warnings.length === 1 ? '' : 's'}: ${warnings.join(', ')})`);
  } else {
    lines.push('  result: OK');
  }
  console.log(lines.join('\n'));
  return errors.length > 0 ? 1 : 0;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function usage() {
  return [
    'Usage: node tools/setup-rl-server.mjs [--check]',
    '',
    '  --check   verify the managed .server-rl layout; never mutates',
    '',
    'Reads the verified jar and accepted EULA from .server, writes .server-rl with',
    'independent ports/password/world. Drift and unknown non-empty directories are',
    'refused; the RCON password value is never printed.',
    'Environment: MC_SERVER_DIR / MC_RL_SERVER_DIR override the directories.',
  ].join('\n');
}

function parseArgs(argv) {
  const options = { check: false, help: false };
  for (const arg of argv) {
    if (arg === '--check') options.check = true;
    else if (arg === '--help' || arg === '-h') options.help = true;
    else throw new Error(`unknown option ${arg} (see --help)`);
  }
  return options;
}

export async function setupRlServerMain(argv = process.argv.slice(2)) {
  assertNodeVersion(22);
  const options = parseArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }
  const serverDir = resolveServerDir();
  const rlDir = resolveRlDir();
  if (options.check) {
    return checkRlServer({ rlDir, serverDir });
  }
  const result = await createLayout({ serverDir, rlDir });
  console.log([
    'setup-rl-server: .server-rl ready',
    `  target: ${result.rlDir}`,
    `  offline uuid: ${result.whitelistUuid} (${RL_ACCOUNT})`,
    `  jar: ${result.jar ? `verified copy sha1 ${result.jar.sha1}` : 'not copied (requireJar=false)'}`,
    '  RCON password: stored in .server-rl/server.properties (value never printed)',
    '  next: node tools/start-rl-server.mjs',
  ].join('\n'));
  return 0;
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  setupRlServerMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`setup-rl-server: ${error.message}\n`);
    process.exitCode = 1;
  });
}
