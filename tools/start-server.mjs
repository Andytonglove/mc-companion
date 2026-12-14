#!/usr/bin/env node
// Launch the formal Minecraft 1.21.6 dedicated server (.server).
//
// Java selection:
//   MC_JAVA (explicit, always wins) > platform discovery (macOS Homebrew /
//   java_home, Linux JAVA_HOME/JVM dirs, Windows Program Files vendors) > PATH.
// Every candidate is executed with `-version` and its real major version is
// verified; Java < 21 is rejected loudly instead of silently launching with a
// stale runtime (this machine's /usr/bin/java is 18, which must not be used).
//
// This module also exports the shared Java discovery helpers used by
// setup-server.mjs, setup-rl-server.mjs and start-rl-server.mjs.
//
//   node tools/start-server.mjs --dry-run   # print the exact command only
//   node tools/start-server.mjs             # start the server (stdio inherited)

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { DEFAULT_MC_VERSION, requiredJavaMajorForVersion } from './mc-versions.mjs';
import { readEnvPath } from './platform.mjs';

export const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const REQUIRED_JAVA_MAJOR = 21;

/** Fail unless the running Node major is >= minMajor (ESM/tooling baseline is 22). */
export function assertNodeVersion(minMajor = 22) {
  const major = Number.parseInt(process.versions.node.split('.')[0] ?? '', 10);
  if (!Number.isInteger(major) || major < minMajor) {
    throw new Error(`Node ${minMajor}+ is required; current runtime is ${process.versions.node}`);
  }
  return major;
}

/** Parse the major Java version out of `java -version` output, or null. */
export function parseJavaMajor(versionOutput) {
  const match = /(?:java|openjdk) version "([^"]+)"/i.exec(String(versionOutput ?? ''));
  if (!match) return null;
  const parts = match[1].split(/[._+-]/);
  if (parts[0] === '1') return Number.parseInt(parts[1] ?? '', 10);
  return Number.parseInt(parts[0] ?? '', 10);
}

/** Execute `<java> -version` and report the real major version. */
export function probeJava(javaPath, { timeoutMs = 20000 } = {}) {
  const result = spawnSync(javaPath, ['-version'], {
    encoding: 'utf8',
    timeout: timeoutMs,
    windowsHide: true,
  });
  if (result.error) {
    return { ok: false, error: result.error.code ?? result.error.message, output: '' };
  }
  const output = `${result.stderr ?? ''}${result.stdout ?? ''}`.trim();
  const major = parseJavaMajor(output);
  const version = /version "([^"]+)"/i.exec(output)?.[1] ?? null;
  return { ok: major !== null, major, version, output };
}

function readDirIfAny(dir) {
  try {
    return fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return [];
  }
}

function javaHomeFromTool(spec) {
  const result = spawnSync('/usr/libexec/java_home', ['-v', spec], {
    encoding: 'utf8',
    timeout: 10000,
  });
  if (result.error || result.status !== 0) return null;
  const home = String(result.stdout ?? '').trim();
  return home.length > 0 ? home : null;
}

/** Ordered Java executable candidates for the current platform. */
export function candidateJavaPaths({
  platform = process.platform,
  env = process.env,
  repoRoot = REPO_ROOT,
  minMajor = REQUIRED_JAVA_MAJOR,
} = {}) {
  const candidates = [];
  const push = (candidatePath, source) => {
    if (typeof candidatePath === 'string' && candidatePath.length > 0) {
      candidates.push({ path: candidatePath, source });
    }
  };

  // Project-pinned local toolchains (ignored by git): .tools/jdk25, .tools/jdk21.
  const localJdks = minMajor >= 25 ? ['jdk25', 'jdk21'] : ['jdk21', 'jdk25'];
  for (const jdkDir of localJdks) {
    push(path.join(repoRoot, '.tools', jdkDir, 'Contents', 'Home', 'bin', 'java'), `project .tools/${jdkDir}`);
    push(path.join(repoRoot, '.tools', jdkDir, 'bin', 'java'), `project .tools/${jdkDir}`);
  }

  if (platform === 'darwin') {
    if (minMajor >= 25) {
      push('/opt/homebrew/opt/openjdk@25/bin/java', 'homebrew openjdk@25');
      push('/usr/local/opt/openjdk@25/bin/java', 'homebrew openjdk@25 (intel)');
      push('/opt/homebrew/opt/openjdk/bin/java', 'homebrew openjdk');
      push('/usr/local/opt/openjdk/bin/java', 'homebrew openjdk (intel)');
    } else {
      push('/opt/homebrew/opt/openjdk@21/bin/java', 'homebrew openjdk@21');
      push('/usr/local/opt/openjdk@21/bin/java', 'homebrew openjdk@21 (intel)');
      push('/opt/homebrew/opt/openjdk/bin/java', 'homebrew openjdk');
      push('/usr/local/opt/openjdk/bin/java', 'homebrew openjdk (intel)');
      push('/opt/homebrew/opt/openjdk@25/bin/java', 'homebrew openjdk@25');
      push('/usr/local/opt/openjdk@25/bin/java', 'homebrew openjdk@25 (intel)');
    }
    const specs = minMajor >= 25 ? ['25', '25+', '26+'] : ['21', '21+', '22+', '23+', '25+'];
    for (const spec of specs) {
      const home = javaHomeFromTool(spec);
      if (home) push(path.join(home, 'bin', 'java'), `/usr/libexec/java_home -v ${spec}`);
    }
    for (const entry of readDirIfAny('/Library/Java/JavaVirtualMachines')) {
      if (!entry.isDirectory()) continue;
      push(
        path.join('/Library/Java/JavaVirtualMachines', entry.name, 'Contents', 'Home', 'bin', 'java'),
        'system JVM',
      );
    }
    if (env.JAVA_HOME) push(path.join(env.JAVA_HOME, 'bin', 'java'), 'JAVA_HOME');
  } else if (platform === 'win32') {
    if (env.JAVA_HOME) push(path.join(env.JAVA_HOME, 'bin', 'java.exe'), 'JAVA_HOME');
    const bases = [
      env.PROGRAMFILES,
      env['PROGRAMFILES(X86)'],
      env.PROGRAMW6432,
      env.LOCALAPPDATA ? path.join(env.LOCALAPPDATA, 'Programs') : undefined,
    ].filter(Boolean);
    const vendors = [
      ...(minMajor >= 25
        ? [
            ['Java', 'jdk-25'],
            ['Eclipse Adoptium', 'jdk-25'],
            ['Microsoft', 'jdk-25'],
            ['Zulu', 'zulu-25'],
            ['BellSoft', 'LibericaJDK-25'],
            ['Amazon Corretto', 'jdk25'],
          ]
        : []),
      ['Java', 'jdk-21'],
      ['Java', 'jdk-22'],
      ['Java', 'jdk-23'],
      ['Java', 'jdk-24'],
      ['Java', 'jdk-25'],
      ['Eclipse Adoptium', 'jdk-21'],
      ['Eclipse Adoptium', 'jdk-22'],
      ['Eclipse Adoptium', 'jdk-23'],
      ['Eclipse Adoptium', 'jdk-24'],
      ['Eclipse Adoptium', 'jdk-25'],
      ['Microsoft', 'jdk-21'],
      ['Microsoft', 'jdk-22'],
      ['Microsoft', 'jdk-23'],
      ['Microsoft', 'jdk-24'],
      ['Microsoft', 'jdk-25'],
      ['Zulu', 'zulu-21'],
      ['Zulu', 'zulu-22'],
      ['Zulu', 'zulu-24'],
      ['Zulu', 'zulu-25'],
      ['BellSoft', 'LibericaJDK-21'],
      ['BellSoft', 'LibericaJDK-22'],
      ['BellSoft', 'LibericaJDK-25'],
      ['Amazon Corretto', 'jdk21'],
      ['Amazon Corretto', 'jdk22'],
      ['Amazon Corretto', 'jdk25'],
    ];
    for (const base of bases) {
      for (const [vendorDir, prefix] of vendors) {
        const root = path.join(base, vendorDir);
        for (const entry of readDirIfAny(root)) {
          if (!entry.isDirectory()) continue;
          if (!entry.name.toLowerCase().startsWith(prefix.toLowerCase())) continue;
          push(path.join(root, entry.name, 'bin', 'java.exe'), `Program Files/${vendorDir}`);
        }
      }
    }
  } else {
    // Linux and other POSIX platforms.
    if (env.JAVA_HOME) push(path.join(env.JAVA_HOME, 'bin', 'java'), 'JAVA_HOME');
    for (const jvmRoot of ['/usr/lib/jvm', '/usr/lib64/jvm', '/opt/java']) {
      for (const entry of readDirIfAny(jvmRoot)) {
        if (!entry.isDirectory()) continue;
        push(path.join(jvmRoot, entry.name, 'bin', 'java'), jvmRoot);
      }
    }
    push('/usr/bin/java', 'system');
  }

  // PATH is always the final fallback (Windows often uses mixed-case `Path`).
  const executable = platform === 'win32' ? 'java.exe' : 'java';
  const pathDelimiter = platform === 'win32' ? ';' : ':';
  for (const dir of readEnvPath(env).split(pathDelimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, executable);
    if (fs.existsSync(candidate)) push(candidate, 'PATH');
  }

  return candidates;
}

/**
 * Resolve a verified Java >= 21 executable.
 * Throws (never falls back silently) when only older runtimes exist.
 */
export function findJava({
  env = process.env,
  platform = process.platform,
  minMajor = REQUIRED_JAVA_MAJOR,
  mcVersion = env.MC_VERSION?.trim() || DEFAULT_MC_VERSION,
  repoRoot = REPO_ROOT,
} = {}) {
  if (env.MC_JAVA) {
    const info = probeJava(env.MC_JAVA);
    if (!info.ok) {
      throw new Error(`MC_JAVA is set to ${env.MC_JAVA} but it could not be executed (${info.error ?? 'no version output'})`);
    }
    if (!(info.major >= minMajor)) {
      throw new Error(
        `MC_JAVA is ${env.MC_JAVA} but reports Java ${info.major} (${info.version}); `
        + `Minecraft ${mcVersion} requires Java ${minMajor}+. Refusing to launch.`,
      );
    }
    return { path: env.MC_JAVA, major: info.major, version: info.version, source: 'MC_JAVA' };
  }

  const seen = new Set();
  const rejected = [];
  for (const candidate of candidateJavaPaths({ platform, env, repoRoot, minMajor })) {
    if (seen.has(candidate.path)) continue;
    seen.add(candidate.path);
    if (!fs.existsSync(candidate.path)) continue;
    const info = probeJava(candidate.path);
    if (!info.ok) {
      rejected.push(`${candidate.path} (${info.error ?? 'no usable version output'})`);
      continue;
    }
    if (info.major >= minMajor) {
      return { path: candidate.path, major: info.major, version: info.version, source: candidate.source };
    }
    rejected.push(`${candidate.path} (Java ${info.major})`);
  }

  const detail = rejected.length > 0 ? `\nCandidates found but rejected:\n  ${rejected.join('\n  ')}` : '';
  throw new Error(
    `No Java ${minMajor}+ runtime found. Install Java ${minMajor} (Temurin/Homebrew) `
    + `or set MC_JAVA to a Java ${minMajor}+ executable.${detail}`,
  );
}

/** Quote an argv array for display (POSIX style; Windows display only). */
export function formatCommand(argv) {
  return argv.map((arg) => {
    const value = String(arg);
    if (/^[A-Za-z0-9_@%+=:,./-]+$/.test(value)) return value;
    return `'${value.replaceAll("'", "'\\''")}'`;
  }).join(' ');
}

/** Absolute formal server directory; MC_SERVER_DIR exists so tooling can run in temp dirs. */
export function resolveServerDir({ env = process.env, repoRoot = REPO_ROOT } = {}) {
  const configured = env.MC_SERVER_DIR;
  if (typeof configured === 'string' && configured.trim().length > 0) {
    return path.resolve(repoRoot, configured);
  }
  return path.join(repoRoot, '.server');
}

/** Read .server/eula.txt and report whether eula=true. */
export function isEulaAccepted(serverDir) {
  try {
    const text = fs.readFileSync(path.join(serverDir, 'eula.txt'), 'utf8');
    return /^\s*eula\s*=\s*true\s*$/mi.test(text);
  } catch {
    return false;
  }
}

/**
 * Spawn a long-running child with inherited stdio and pass its exit code through.
 * SIGTERM is always forwarded. SIGINT is forwarded only when stdin is not a TTY:
 * on an interactive terminal Ctrl+C already reaches every process in the
 * foreground process group, and forwarding a second SIGINT could force-kill a
 * server that is saving its world during shutdown.
 */
export function runChild(argv, cwd, { stdin = 'inherit', env = process.env } = {}) {
  return new Promise((resolve) => {
    const [command, ...args] = argv;
    let settled = false;
    let child;
    const finish = (code) => {
      if (settled) return;
      settled = true;
      process.removeListener('SIGTERM', onSigterm);
      process.removeListener('SIGINT', onSigint);
      resolve(code);
    };
    const forward = (signal) => {
      if (!child || child.exitCode !== null || child.signalCode) return;
      try {
        child.kill(signal);
      } catch {
        // The child may already be gone; its exit handler owns the result.
      }
    };
    const onSigterm = () => forward('SIGTERM');
    const onSigint = () => {
      if (!process.stdin.isTTY) forward('SIGINT');
    };

    try {
      child = spawn(command, args, { cwd, stdio: [stdin, 'inherit', 'inherit'], env });
    } catch (error) {
      process.stderr.write(`start-server: failed to launch ${command}: ${error.message}\n`);
      finish(1);
      return;
    }

    process.on('SIGTERM', onSigterm);
    process.on('SIGINT', onSigint);

    child.on('error', (error) => {
      process.stderr.write(`start-server: failed to launch ${command}: ${error.message}\n`);
      finish(1);
    });
    child.on('exit', (code, signal) => {
      if (signal) {
        const signalNumber = os.constants.signals[signal] ?? 0;
        finish(128 + signalNumber);
        return;
      }
      finish(code ?? 1);
    });
  });
}

function usage() {
  return [
    'Usage: node tools/start-server.mjs [--dry-run]',
    '',
    'Spawns Java 21+ on .server/server.jar with -Xms1G -Xmx2G (cwd .server).',
    'Java: MC_JAVA if set, otherwise a verified Java 21+ lookup; Java < 21 fails.',
    'Environment: MC_SERVER_DIR overrides the server directory (tests/temp dirs).',
  ].join('\n');
}

function parseArgs(argv) {
  const options = { dryRun: false, help: false };
  for (const arg of argv) {
    if (arg === '--dry-run') options.dryRun = true;
    else if (arg === '--help' || arg === '-h') options.help = true;
    else throw new Error(`unknown option ${arg} (see --help)`);
  }
  return options;
}

function readServerMarker(serverDir) {
  try {
    return JSON.parse(fs.readFileSync(path.join(serverDir, '.marker'), 'utf8'));
  } catch {
    return null;
  }
}

export async function startServerMain(argv = process.argv.slice(2)) {
  assertNodeVersion(22);
  const options = parseArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }

  const serverDir = resolveServerDir();
  if (!fs.existsSync(serverDir)) {
    throw new Error(`server directory not found: ${serverDir}\nRun first: node tools/setup-server.mjs --accept-eula`);
  }
  const jarPath = path.join(serverDir, 'server.jar');
  if (!fs.existsSync(jarPath)) {
    throw new Error(`missing ${jarPath}\nRun first: node tools/setup-server.mjs --accept-eula`);
  }
  if (!isEulaAccepted(serverDir)) {
    throw new Error(
      `Minecraft EULA not accepted in ${path.join(serverDir, 'eula.txt')}\n`
      + 'The operator must accept the Minecraft EULA; run: node tools/setup-server.mjs --accept-eula',
    );
  }

  const marker = readServerMarker(serverDir);
  const mcVersion = marker?.mcVersion || process.env.MC_VERSION?.trim() || DEFAULT_MC_VERSION;
  const minMajor =
    Number.isInteger(marker?.jar?.javaMajor) && marker.jar.javaMajor > 0
      ? marker.jar.javaMajor
      : requiredJavaMajorForVersion(mcVersion);
  const java = findJava({ minMajor, mcVersion });
  const command = [java.path, '-Xms1G', '-Xmx2G', '-jar', 'server.jar', 'nogui'];

  if (options.dryRun) {
    console.log('dry-run: no process started');
    console.log(`  cwd: ${serverDir}`);
    console.log(`  mcVersion: ${mcVersion} (Java ${minMajor}+ required)`);
    console.log(`  java: ${java.path} (Java ${java.version}, ${java.source})`);
    console.log(`  command: ${formatCommand(command)}`);
    return 0;
  }

  console.log(`start-server: mc=${mcVersion} cwd=${serverDir} java=${java.path} (Java ${java.version}, ${java.source})`);
  return runChild(command, serverDir);
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  startServerMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`start-server: ${error.message}\n`);
    process.exitCode = 1;
  });
}
