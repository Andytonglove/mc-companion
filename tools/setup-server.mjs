#!/usr/bin/env node
// Prepare the formal Minecraft 1.21.6 dedicated server directory (.server).
//
// What this tool owns:
//   * .server/server.jar          official jar, verified by SHA1 + byte size
//   * .server/eula.txt            only after the operator passes --accept-eula
//   * .server/server.properties   rendered from tools/server.properties.template
//   * .server/.marker             managed-directory marker
//
// Safety rules:
//   * Node >= 22 is required.
//   * A non-empty .server directory without our marker is refused.
//   * Existing RCON passwords are never rewritten or printed (only the path is).
//   * Template drift is refused; --force may only re-render the template /
//     properties and is never used in normal steps.
//   * The server stays loopback-only (server-ip=127.0.0.1).
//
// Commands:
//   node tools/setup-server.mjs --check
//   node tools/setup-server.mjs --accept-eula
//
// Minecraft EULA: this tooling cannot accept the EULA for you. Read
// https://aka.ms/MinecraftEULA and pass --accept-eula only if you agree.

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import https from 'node:https';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { parseProperties } from './rcon.mjs';
import {
  assertNodeVersion,
  findJava,
  isEulaAccepted,
  resolveServerDir,
} from './start-server.mjs';

import {
  DEFAULT_MC_VERSION,
  PINNED_SERVER_RELEASES,
  RECOMMENDED_MC_VERSIONS,
  resolveServerRelease,
} from './mc-versions.mjs';

const DEFAULT_RELEASE = PINNED_SERVER_RELEASES[DEFAULT_MC_VERSION];
export const JAR_URL = DEFAULT_RELEASE.url;
export const JAR_SHA1 = DEFAULT_RELEASE.sha1;
export const JAR_SIZE = DEFAULT_RELEASE.size;
export const MANAGED_BY = 'tools/setup-server.mjs';
export const MARKER_KIND = 'minecraft-server';
export const MARKER_NAME = '.marker';
export const EULA_URL = 'https://aka.ms/MinecraftEULA';

const TOOLS_DIR = path.dirname(fileURLToPath(import.meta.url));
export const TEMPLATE_PATH = path.join(TOOLS_DIR, 'server.properties.template');

export const REQUIRED_PROPERTIES = Object.freeze({
  'server-port': '25566',
  'server-ip': '127.0.0.1',
  'online-mode': 'false',
  difficulty: 'normal',
  'level-name': 'world-p0-baseline',
  'level-seed': 'mc-companion-p0-1',
  'enable-rcon': 'true',
  'rcon.port': '25575',
});

const EULA_TEXT = [
  `#By changing the setting below to TRUE you are indicating your agreement to our EULA (${EULA_URL}).`,
  '#Written by tools/setup-server.mjs after the operator passed --accept-eula.',
  'eula=true',
  '',
].join('\n');

function log(message) {
  console.log(message);
}

// ---------------------------------------------------------------------------
// Template / properties
// ---------------------------------------------------------------------------

export function renderServerProperties(templateText, password) {
  if (!String(templateText).includes('${RCON_PASSWORD}')) {
    throw new Error('server.properties.template is missing the ${RCON_PASSWORD} placeholder');
  }
  return String(templateText).split('${RCON_PASSWORD}').join(password);
}

export function normalizePropertiesText(text) {
  return String(text)
    .replace(/\r\n?/g, '\n')
    .replace(/[ \t]+$/gm, '')
    .replace(/\n+$/, '\n');
}

/** Refuse to operate if the template no longer describes the required formal server. */
export function validateTemplate(templateText) {
  const rendered = renderServerProperties(templateText, 'template-placeholder-not-a-password');
  const parsed = parseProperties(rendered);
  const problems = [];
  for (const [key, expected] of Object.entries(REQUIRED_PROPERTIES)) {
    if (String(parsed[key] ?? '') !== expected) {
      problems.push(`${key}=${JSON.stringify(parsed[key] ?? null)} (required ${JSON.stringify(expected)})`);
    }
  }
  if (problems.length > 0) {
    throw new Error(`server.properties.template no longer matches the required formal server settings: ${problems.join('; ')}`);
  }
}

export function inspectServerConfig({ serverDir, templateText }) {
  const propertiesPath = path.join(serverDir, 'server.properties');
  if (!fs.existsSync(propertiesPath)) {
    return { status: 'missing', propertiesPath };
  }
  const actual = fs.readFileSync(propertiesPath, 'utf8');
  const parsed = parseProperties(actual);
  const password = parsed['rcon.password'];
  if (typeof password !== 'string' || password.length === 0) {
    return { status: 'no-password', propertiesPath, actual, parsed };
  }
  if (password.includes('${')) {
    // A copied, unrendered template would otherwise "match" itself: the
    // placeholder must never be accepted as a real RCON password.
    return { status: 'placeholder-password', propertiesPath, actual, parsed };
  }
  const expected = renderServerProperties(templateText, password);
  const drifted = normalizePropertiesText(actual) !== normalizePropertiesText(expected);
  return {
    status: drifted ? 'drifted' : 'ok',
    propertiesPath,
    actual,
    expected,
    parsed,
    password,
  };
}

function describeDrift(config) {
  const expectedParsed = parseProperties(config.expected);
  const keys = new Set([...Object.keys(config.parsed), ...Object.keys(expectedParsed)]);
  const details = [];
  for (const key of keys) {
    const actual = config.parsed[key];
    const expected = expectedParsed[key];
    if (actual === expected) continue;
    if (key === 'rcon.password') {
      details.push('rcon.password differs (value hidden)');
    } else {
      details.push(`${key}: found ${JSON.stringify(actual ?? null)}, template requires ${JSON.stringify(expected ?? null)}`);
    }
  }
  return details.length > 0 ? details.join('; ') : 'file text differs from the template rendering';
}

export function readMarker(serverDir) {
  const markerPath = path.join(serverDir, MARKER_NAME);
  if (!fs.existsSync(markerPath)) return null;
  try {
    return JSON.parse(fs.readFileSync(markerPath, 'utf8'));
  } catch {
    return { invalid: true };
  }
}

export function writeMarker(serverDir, { createdAt, release = DEFAULT_RELEASE } = {}) {
  const marker = {
    managedBy: MANAGED_BY,
    kind: MARKER_KIND,
    version: 1,
    mcVersion: release.version,
    createdAt: createdAt ?? new Date().toISOString(),
    server: {
      host: '127.0.0.1',
      port: 25566,
      rconPort: 25575,
      levelName: 'world-p0-baseline',
      levelSeed: 'mc-companion-p0-1',
    },
    jar: { sha1: release.sha1, size: release.size, javaMajor: release.javaMajor },
  };
  fs.writeFileSync(path.join(serverDir, MARKER_NAME), `${JSON.stringify(marker, null, 2)}\n`, { mode: 0o644 });
  return marker;
}

// ---------------------------------------------------------------------------
// Jar download / verification
// ---------------------------------------------------------------------------

export function sha1File(filePath) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha1');
    const stream = fs.createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolve(hash.digest('hex')));
  });
}

export async function verifyJar(filePath, { expectedSha1 = JAR_SHA1, expectedSize = JAR_SIZE } = {}) {
  try {
    const stat = fs.statSync(filePath);
    if (!stat.isFile()) return { exists: false, ok: false };
    const sha1 = await sha1File(filePath);
    return {
      exists: true,
      size: stat.size,
      sha1,
      matchesSize: stat.size === expectedSize,
      matchesSha1: sha1 === expectedSha1,
      ok: stat.size === expectedSize && sha1 === expectedSha1,
    };
  } catch (error) {
    if (error.code === 'ENOENT') return { exists: false, ok: false };
    throw error;
  }
}

/**
 * Download the official jar to destinationPath, hashing while streaming.
 * The file is deleted on any hash/size mismatch. Redirects are followed.
 */
export function downloadFile(urlString, destinationPath, {
  expectedSha1 = JAR_SHA1,
  expectedSize = JAR_SIZE,
  maxRedirects = 5,
  timeoutMs = 120000,
} = {}) {
  return new Promise((resolve, reject) => {
    const attempt = (currentUrl, redirectsLeft) => {
      let target;
      try {
        target = new URL(currentUrl);
      } catch {
        reject(new Error(`invalid download URL: ${currentUrl}`));
        return;
      }
      if (target.protocol !== 'https:') {
        reject(new Error(`refusing non-https download URL: ${currentUrl}`));
        return;
      }
      const request = https.get(target, {
        headers: { 'user-agent': 'mc-companion-setup/1.0', accept: 'application/octet-stream' },
        timeout: timeoutMs,
      }, (response) => {
        const status = response.statusCode ?? 0;
        if (status >= 300 && status < 400 && response.headers.location) {
          response.resume();
          if (redirectsLeft <= 0) {
            reject(new Error('too many redirects while downloading the server jar'));
            return;
          }
          attempt(new URL(response.headers.location, target).toString(), redirectsLeft - 1);
          return;
        }
        if (status !== 200) {
          response.resume();
          reject(new Error(`server jar download failed: HTTP ${status} ${response.statusMessage ?? ''}`.trim()));
          return;
        }

        const hash = crypto.createHash('sha1');
        const output = fs.createWriteStream(destinationPath, { mode: 0o644 });
        let bytes = 0;
        let settled = false;

        const fail = (error) => {
          if (settled) return;
          settled = true;
          output.destroy();
          try {
            fs.unlinkSync(destinationPath);
          } catch {
            // The partial file may already be gone.
          }
          reject(error);
        };

        response.on('data', (chunk) => {
          bytes += chunk.length;
          hash.update(chunk);
          if (!output.write(chunk)) response.pause();
        });
        output.on('drain', () => response.resume());
        response.on('error', fail);
        output.on('error', fail);
        response.on('end', () => {
          if (settled) return;
          output.end(() => {
            if (settled) return;
            const sha1 = hash.digest('hex');
            if (bytes !== expectedSize || sha1 !== expectedSha1) {
              fail(new Error(
                `downloaded jar failed verification: sha1=${sha1} size=${bytes} `
                + `(expected sha1=${expectedSha1} size=${expectedSize}); file deleted`,
              ));
              return;
            }
            settled = true;
            resolve({ sha1, size: bytes, path: destinationPath });
          });
        });
      });
      request.on('timeout', () => request.destroy(new Error('server jar download timed out')));
      request.on('error', (error) => reject(error));
    };
    attempt(urlString, maxRedirects);
  });
}

// ---------------------------------------------------------------------------
// --check
// ---------------------------------------------------------------------------

export async function checkServer({
  serverDir = resolveServerDir(),
  templateText,
  mcVersion,
  release: explicitRelease,
  javaFinder = findJava,
} = {}) {
  const marker = fs.existsSync(serverDir) ? readMarker(serverDir) : null;
  const targetVersion =
    mcVersion ?? explicitRelease?.version ?? marker?.mcVersion ?? process.env.MC_VERSION?.trim() ?? DEFAULT_MC_VERSION;
  const release = explicitRelease ?? (await resolveServerRelease(targetVersion));

  const lines = [`setup-server check (Minecraft ${release.version})`];
  const problems = [];
  lines.push(`  node: v${process.versions.node} (>=22 required: ok)`);
  lines.push(`  server dir: ${fs.existsSync(serverDir) ? serverDir : `${serverDir} (missing)`}`);

  if (marker && marker.managedBy === MANAGED_BY && marker.kind === MARKER_KIND) {
    lines.push(`  marker: ok (managed by tools/setup-server.mjs, mc=${marker.mcVersion ?? DEFAULT_MC_VERSION})`);
  } else if (marker) {
    lines.push(`  marker: FOREIGN (managedBy=${marker.managedBy ?? 'unknown'}, kind=${marker.kind ?? 'unknown'})`);
    problems.push('marker');
  } else if (fs.existsSync(serverDir)) {
    lines.push('  marker: missing');
    problems.push('marker');
  }

  const jarPath = path.join(serverDir, 'server.jar');
  const jar = await verifyJar(jarPath, { expectedSha1: release.sha1, expectedSize: release.size });
  if (jar.ok) {
    lines.push(`  jar: ok sha1=${jar.sha1} size=${jar.size}`);
  } else if (jar.exists) {
    lines.push(`  jar: MISMATCH sha1=${jar.sha1} size=${jar.size} (expected sha1=${release.sha1} size=${release.size})`);
    problems.push('jar');
  } else {
    lines.push(`  jar: missing (expected sha1=${release.sha1} size=${release.size})`);
    problems.push('jar');
  }

  if (isEulaAccepted(serverDir)) {
    lines.push('  eula: accepted');
  } else {
    lines.push(`  eula: not accepted (operator must accept ${EULA_URL}, then --accept-eula)`);
    problems.push('eula');
  }

  const config = inspectServerConfig({ serverDir, templateText });
  if (config.status === 'ok') {
    lines.push('  properties: ok (no template drift; RCON password stored, value hidden)');
  } else if (config.status === 'drifted') {
    lines.push(`  properties: DRIFT (${describeDrift(config)})`);
    problems.push('properties-drift');
  } else if (config.status === 'no-password') {
    lines.push('  properties: MISSING rcon.password (refusing to invent a replacement)');
    problems.push('properties-password');
  } else if (config.status === 'placeholder-password') {
    lines.push('  properties: PLACEHOLDER rcon.password (the unrendered template was copied; refusing)');
    problems.push('properties-placeholder');
  } else {
    lines.push('  properties: missing');
    problems.push('properties');
  }

  try {
    validateTemplate(templateText);
    lines.push('  template: ok (required formal values present)');
  } catch (error) {
    lines.push(`  template: INVALID (${error.message})`);
    problems.push('template');
  }

  try {
    const java = javaFinder({ minMajor: release.javaMajor, mcVersion: release.version });
    lines.push(`  java: ok ${java.path} (Java ${java.version}, ${java.source}; >=${release.javaMajor} required)`);
  } catch (error) {
    lines.push(`  java: FAIL ${String(error.message).split('\n')[0]}`);
    problems.push('java');
  }

  lines.push(problems.length > 0 ? `  result: FAIL (${problems.join(', ')})` : '  result: OK');
  console.log(lines.join('\n'));
  return problems.length > 0 ? 1 : 0;
}

// ---------------------------------------------------------------------------
// setup
// ---------------------------------------------------------------------------

function eulaRequiredMessage() {
  return [
    'Minecraft EULA acceptance is required before the formal server can be prepared.',
    `Read the EULA first: ${EULA_URL}`,
    'If you accept it, re-run with: node tools/setup-server.mjs --accept-eula',
    'No files were written.',
  ].join('\n');
}

export async function setupServer({
  serverDir = resolveServerDir(),
  acceptEula = false,
  force = false,
  templateText,
  mcVersion,
  release: explicitRelease,
} = {}) {
  validateTemplate(templateText);
  const targetVersion =
    mcVersion ?? explicitRelease?.version ?? process.env.MC_VERSION?.trim() ?? DEFAULT_MC_VERSION;
  const release = explicitRelease ?? (await resolveServerRelease(targetVersion));

  if (fs.existsSync(serverDir)) {
    const marker = readMarker(serverDir);
    if (marker) {
      if (!marker.invalid && marker.managedBy === MANAGED_BY && marker.kind === MARKER_KIND) {
        // Managed directory: continue below.
      } else {
        throw new Error(
          `refusing to manage ${serverDir}: ${MARKER_NAME} belongs to `
          + `${marker.managedBy ?? 'an unknown tool'}/${marker.kind ?? 'unknown kind'}`,
        );
      }
    } else {
      const entries = fs.readdirSync(serverDir);
      if (entries.length > 0) {
        throw new Error(
          `refusing to write into non-empty unmanaged directory ${serverDir}: no ${MARKER_NAME} found. `
          + 'Move the existing files away or choose another directory (MC_SERVER_DIR).',
        );
      }
    }
  }

  const eulaAlreadyAccepted = isEulaAccepted(serverDir);
  if (!eulaAlreadyAccepted && !acceptEula) {
    throw new Error(eulaRequiredMessage());
  }

  // Drift is checked before any download so refused setups do not mutate.
  const configBefore = fs.existsSync(serverDir)
    ? inspectServerConfig({ serverDir, templateText })
    : { status: 'missing' };
  if (configBefore.status === 'no-password') {
    throw new Error(
      `refusing to continue: ${configBefore.propertiesPath} exists but has no rcon.password. `
      + 'Restore the existing password or remove the file deliberately; the tool never invents a replacement here.',
    );
  }
  if (configBefore.status === 'placeholder-password') {
    throw new Error(
      `refusing to continue: ${configBefore.propertiesPath} contains the unrendered template placeholder `
      + '${RCON_PASSWORD} instead of a generated password. Remove the file and re-run setup to generate a real password.',
    );
  }
  if (configBefore.status === 'drifted') {
    if (!force) {
      throw new Error(
        `config drift detected in ${configBefore.propertiesPath}: ${describeDrift(configBefore)}. `
        + 'The tool refuses to overwrite it. Use --force only to re-render the template (the existing RCON password is preserved).',
      );
    }
    log(`setup-server: drift detected, re-rendering with --force (details: ${describeDrift(configBefore)})`);
  }

  // Mark the directory as managed before any substantial write, so a failed
  // download/copy can be retried instead of leaving a non-empty unmanaged dir.
  const previousMarker = fs.existsSync(serverDir) ? readMarker(serverDir) : null;
  fs.mkdirSync(serverDir, { recursive: true });
  writeMarker(serverDir, { createdAt: previousMarker?.createdAt, release });

  const eulaPath = path.join(serverDir, 'eula.txt');
  if (!isEulaAccepted(serverDir)) {
    fs.writeFileSync(eulaPath, EULA_TEXT, { mode: 0o644 });
    log('setup-server: wrote eula.txt (the operator accepted the Minecraft EULA via --accept-eula)');
  } else {
    log('setup-server: eula.txt already accepted');
  }

  const jarPath = path.join(serverDir, 'server.jar');

  let jar = await verifyJar(jarPath, { expectedSha1: release.sha1, expectedSize: release.size });
  if (jar.ok) {
    log(`setup-server: existing server.jar verified for Minecraft ${release.version} (sha1 ${jar.sha1}, ${jar.size} bytes); download skipped`);
  } else {
    if (jar.exists) {
      log(`setup-server: existing server.jar does not match official Minecraft ${release.version} jar (sha1 ${jar.sha1}, ${jar.size} bytes); downloading a replacement`);
    }
    log(`setup-server: downloading Minecraft ${release.version} from ${release.url}`);
    const temporaryPath = `${jarPath}.download`;
    try {
      await downloadFile(release.url, temporaryPath, {
        expectedSha1: release.sha1,
        expectedSize: release.size,
      });
      fs.renameSync(temporaryPath, jarPath);
    } catch (error) {
      try {
        fs.unlinkSync(temporaryPath);
      } catch {
        // Nothing to clean up.
      }
      throw error;
    }
    jar = await verifyJar(jarPath, { expectedSha1: release.sha1, expectedSize: release.size });
    if (!jar.ok) {
      try {
        fs.unlinkSync(jarPath);
      } catch {
        // Already gone.
      }
      throw new Error('downloaded server.jar failed post-write verification and was deleted');
    }
    log(`setup-server: downloaded server.jar verified (sha1 ${jar.sha1}, ${jar.size} bytes)`);
  }

  const propertiesPath = path.join(serverDir, 'server.properties');
  if (!fs.existsSync(propertiesPath)) {
    const password = crypto.randomBytes(24).toString('base64url');
    fs.writeFileSync(propertiesPath, renderServerProperties(templateText, password), { mode: 0o600 });
    log(`setup-server: generated server.properties; RCON password stored in ${propertiesPath} (value not printed)`);
  } else if (configBefore.status === 'drifted' && force) {
    fs.writeFileSync(propertiesPath, renderServerProperties(templateText, configBefore.password), { mode: 0o600 });
    log(`setup-server: re-rendered server.properties from the template; existing RCON password preserved in ${propertiesPath} (value not printed)`);
  } else {
    if (process.platform !== 'win32') {
      try { fs.chmodSync(propertiesPath, 0o600); } catch {}
    }
    log(`setup-server: existing server.properties kept (no drift); RCON password preserved in ${propertiesPath} (value not printed)`);
  }

  console.log([
    `setup-server: ${path.basename(serverDir)} ready (Minecraft ${release.version}, Java ${release.javaMajor}+)`,
    `  server dir: ${serverDir}`,
    `  jar: ${jarPath} (sha1 ${release.sha1}, ${release.size} bytes)`,
    `  eula: ${path.join(serverDir, 'eula.txt')}`,
    `  properties: ${propertiesPath}`,
    '  RCON password: stored in server.properties (value never printed)',
    '  next: node tools/start-server.mjs',
  ].join('\n'));
  return 0;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function usage() {
  return [
    'Usage: node tools/setup-server.mjs [--version <mc-version>] [--check] [--accept-eula] [--force]',
    '',
    `  --version <v>  target Minecraft version (default: MC_VERSION or ${DEFAULT_MC_VERSION};`,
    `                 recommended: ${RECOMMENDED_MC_VERSIONS.join(', ')})`,
    '  --check        verify jar/hash, eula, template drift, java; never mutates',
    '  --accept-eula  acknowledge the Minecraft EULA (https://aka.ms/MinecraftEULA)',
    '  --force        re-render server.properties from the template on drift',
    '                 (preserves the existing RCON password; never used normally)',
    '',
    'Environment: MC_SERVER_DIR overrides .server (e.g. .server-1.21.11 or .server-26.1);',
    '             MC_VERSION selects the target Minecraft version when --version is omitted.',
    'The RCON password is generated once, written only to server.properties,',
    'and never printed. The server remains loopback-only.',
  ].join('\n');
}

function parseArgs(argv) {
  const options = { check: false, acceptEula: false, force: false, help: false, version: undefined };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--check') options.check = true;
    else if (arg === '--accept-eula') options.acceptEula = true;
    else if (arg === '--force') options.force = true;
    else if (arg === '--help' || arg === '-h') options.help = true;
    else if (arg === '--version') {
      const next = argv[i + 1];
      if (!next || next.startsWith('-')) throw new Error('--version requires a Minecraft version (e.g. 1.21.11 or 26.1)');
      options.version = next.trim();
      i += 1;
    } else if (arg.startsWith('--version=')) {
      const val = arg.slice('--version='.length).trim();
      if (!val) throw new Error('--version requires a non-empty Minecraft version');
      options.version = val;
    } else throw new Error(`unknown option ${arg} (see --help)`);
  }
  return options;
}

export async function setupServerMain(argv = process.argv.slice(2)) {
  assertNodeVersion(22);
  const options = parseArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }
  if (!fs.existsSync(TEMPLATE_PATH)) {
    throw new Error(`missing template: ${TEMPLATE_PATH}`);
  }
  const templateText = fs.readFileSync(TEMPLATE_PATH, 'utf8');
  validateTemplate(templateText);

  if (options.check) {
    return checkServer({ serverDir: resolveServerDir(), templateText, mcVersion: options.version });
  }
  return setupServer({
    serverDir: resolveServerDir(),
    acceptEula: options.acceptEula,
    force: options.force,
    templateText,
    mcVersion: options.version,
  });
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  setupServerMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`setup-server: ${error.message}\n`);
    process.exitCode = 1;
  });
}
