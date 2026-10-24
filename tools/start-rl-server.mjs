#!/usr/bin/env node
// Launch the isolated RL training server (.server-rl).
//
// Java 21+ is required (verified; MC_JAVA wins). Heap is 512M..1536M, cwd is
// .server-rl. The RL server never shares the formal world or RCON; it uses
// 25567/25576 and its own password file.
//
//   node tools/start-rl-server.mjs --dry-run
//   node tools/start-rl-server.mjs

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import {
  assertNodeVersion,
  findJava,
  formatCommand,
  isEulaAccepted,
  runChild,
} from './start-server.mjs';
import { resolveRlDir } from './setup-rl-server.mjs';

function usage() {
  return [
    'Usage: node tools/start-rl-server.mjs [--dry-run]',
    '',
    'Spawns Java 21+ on .server-rl/server.jar with -Xms512M -Xmx1536M',
    '(cwd .server-rl, ports 25567/25576).',
    'Environment: MC_JAVA overrides the Java executable; MC_RL_SERVER_DIR',
    'overrides the server directory.',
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

export async function startRlServerMain(argv = process.argv.slice(2)) {
  assertNodeVersion(22);
  const options = parseArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }

  const rlDir = resolveRlDir();
  if (!fs.existsSync(rlDir)) {
    throw new Error(`RL server directory not found: ${rlDir}\nRun first: node tools/setup-rl-server.mjs`);
  }
  const jarPath = path.join(rlDir, 'server.jar');
  if (!fs.existsSync(jarPath)) {
    throw new Error(`missing ${jarPath}\nRun first: node tools/setup-rl-server.mjs`);
  }
  if (!isEulaAccepted(rlDir)) {
    throw new Error(
      `RL server EULA not accepted in ${path.join(rlDir, 'eula.txt')}\n`
      + 'Run first: node tools/setup-rl-server.mjs (it inherits the accepted .server EULA)',
    );
  }

  const java = findJava();
  const command = [java.path, '-Xms512M', '-Xmx1536M', '-jar', 'server.jar', 'nogui'];

  if (options.dryRun) {
    console.log('dry-run: no process started');
    console.log(`  cwd: ${rlDir}`);
    console.log(`  java: ${java.path} (Java ${java.version}, ${java.source})`);
    console.log(`  command: ${formatCommand(command)}`);
    return 0;
  }

  console.log(`start-rl-server: cwd=${rlDir} java=${java.path} (Java ${java.version}, ${java.source})`);
  return runChild(command, rlDir);
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  startRlServerMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`start-rl-server: ${error.message}\n`);
    process.exitCode = 1;
  });
}
