#!/usr/bin/env node
// Launch RL PPO training through the isolated RL virtual environment.
//
//   node tools/start-rl-training.mjs --run-dir rl/runs/ppo-random-new \
//     --total-timesteps 1024 --walltime-seconds 600 --checkpoint-freq 256 \
//     --ent-coef 0 --learning-rate 0.0003 --stage stationary
//
// The child is:
//   <repo>/rl/.venv/bin/python -B -m mc_rl.train --run-dir ... [flags]
// with cwd=<repo>, PYTHONUNBUFFERED=1, inherited stdio, forwarded signals and
// exit-code passthrough. --resume <model.zip> is the only way to reuse an
// existing run directory; fresh runs must point at a missing or empty dir so
// historical data is never overwritten.

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { assertNodeVersion, formatCommand, REPO_ROOT, runChild } from './start-server.mjs';

const STAGES = new Set(['stationary', 'pursuit']);
const TASKS = new Set(['duel', 'navigate', 'combat']);
const OPPONENTS = new Set(['zombie', 'skeleton', 'creeper', 'spider', 'mixed']);
const DEVICES = new Set(['cpu', 'cuda', 'mps', 'auto']);

function usage() {
  return [
    'Usage: node tools/start-rl-training.mjs --run-dir <dir> [options]',
    '',
    'Options:',
    '  --run-dir <dir>              fresh run directory (required)',
    '  --total-timesteps <n>        integer >= 1',
    '  --walltime-seconds <n>       integer >= 1',
    '  --checkpoint-freq <n>        integer >= 1',
    '  --learning-rate <x>          finite 0 < x <= 1',
    '  --ent-coef <x>               finite 0 <= x <= 1',
    '  --task <duel|navigate|combat>',
    '  --stage <stationary|pursuit>',
    '  --opponent <zombie|skeleton|creeper|spider|mixed>',
    '  --device <cpu|cuda|mps|auto>',
    '  --num-threads <n>            integer 1..256',
    '  --resume <model.zip>         resume from an existing model file',
    '  --seed <n>                   integer 0..2147483647',
    '  --critic-warmup-steps <n>    integer >= 0 (freeze actor, fit value on BC rollouts)',
    '  --critic-warmup-epochs <n>   integer >= 1',
    '  --target-kl <x>              finite > 0 (PPO early-stop KL)',
    '  --dry-run                    print the resolved command, start nothing',
    '',
    'Fresh runs refuse a non-empty run directory. History is never overwritten.',
  ].join('\n');
}

function fail(message) {
  throw new Error(message);
}

function parseInteger(name, raw, { min, max }) {
  const value = Number(raw);
  if (!Number.isSafeInteger(value) || value < min || value > max) {
    fail(`${name} must be an integer in ${min}..${max} (got ${JSON.stringify(raw)})`);
  }
  return value;
}

function parseFloatRange(name, raw, { minExclusive, min, max }) {
  const value = Number(raw);
  if (!Number.isFinite(value)) fail(`${name} must be a finite number (got ${JSON.stringify(raw)})`);
  if (minExclusive !== undefined && !(value > minExclusive)) fail(`${name} must be > ${minExclusive} (got ${raw})`);
  if (min !== undefined && !(value >= min)) fail(`${name} must be >= ${min} (got ${raw})`);
  if (!(value <= max)) fail(`${name} must be <= ${max} (got ${raw})`);
  return value;
}

const VALUE_FLAGS = new Map([
  ['--run-dir', 'runDir'],
  ['--total-timesteps', 'totalTimesteps'],
  ['--walltime-seconds', 'walltimeSeconds'],
  ['--checkpoint-freq', 'checkpointFreq'],
  ['--learning-rate', 'learningRate'],
  ['--ent-coef', 'entCoef'],
  ['--task', 'task'],
  ['--stage', 'stage'],
  ['--opponent', 'opponent'],
  ['--device', 'device'],
  ['--num-threads', 'numThreads'],
  ['--resume', 'resume'],
  ['--seed', 'seed'],
  ['--critic-warmup-steps', 'criticWarmupSteps'],
  ['--critic-warmup-epochs', 'criticWarmupEpochs'],
  ['--target-kl', 'targetKl'],
]);

export function parseTrainingArgs(argv) {
  const options = { dryRun: false, help: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--dry-run') { options.dryRun = true; continue; }
    if (arg === '--help' || arg === '-h') { options.help = true; continue; }
    const key = VALUE_FLAGS.get(arg);
    if (!key) fail(`unknown option ${arg} (see --help)`);
    const value = argv[i + 1];
    if (value === undefined) fail(`missing value for ${arg}`);
    options[key] = value;
    i += 1;
  }
  return options;
}

export function validateTrainingOptions(options) {
  if (!options.runDir || options.runDir.trim() === '') fail('--run-dir is required');

  const runDirResolved = path.resolve(REPO_ROOT, options.runDir);
  const validated = { runDir: options.runDir, runDirResolved };

  if (options.totalTimesteps !== undefined) {
    validated.totalTimesteps = parseInteger('--total-timesteps', options.totalTimesteps, { min: 1, max: 1_000_000_000 });
  }
  if (options.walltimeSeconds !== undefined) {
    validated.walltimeSeconds = parseInteger('--walltime-seconds', options.walltimeSeconds, { min: 1, max: 31_536_000 });
  }
  if (options.checkpointFreq !== undefined) {
    validated.checkpointFreq = parseInteger('--checkpoint-freq', options.checkpointFreq, { min: 1, max: 1_000_000_000 });
  }
  if (options.learningRate !== undefined) {
    validated.learningRate = parseFloatRange('--learning-rate', options.learningRate, { minExclusive: 0, max: 1 });
  }
  if (options.entCoef !== undefined) {
    validated.entCoef = parseFloatRange('--ent-coef', options.entCoef, { min: 0, max: 1 });
  }
  if (options.numThreads !== undefined) {
    validated.numThreads = parseInteger('--num-threads', options.numThreads, { min: 1, max: 256 });
  }
  if (options.seed !== undefined) {
    validated.seed = parseInteger('--seed', options.seed, { min: 0, max: 2_147_483_647 });
  }
  if (options.criticWarmupSteps !== undefined) {
    validated.criticWarmupSteps = parseInteger('--critic-warmup-steps', options.criticWarmupSteps, { min: 0, max: 1_000_000 });
  }
  if (options.criticWarmupEpochs !== undefined) {
    validated.criticWarmupEpochs = parseInteger('--critic-warmup-epochs', options.criticWarmupEpochs, { min: 1, max: 100_000 });
  }
  if (options.targetKl !== undefined) {
    validated.targetKl = parseFloatRange('--target-kl', options.targetKl, { minExclusive: 0, max: 10 });
  }
  if (options.task !== undefined) {
    if (!TASKS.has(options.task)) fail(`--task must be one of ${[...TASKS].join('|')} (got ${options.task})`);
    validated.task = options.task;
  }
  if (options.stage !== undefined) {
    if (!STAGES.has(options.stage)) fail(`--stage must be one of ${[...STAGES].join('|')} (got ${options.stage})`);
    validated.stage = options.stage;
  }
  if (options.opponent !== undefined) {
    if (!OPPONENTS.has(options.opponent)) fail(`--opponent must be one of ${[...OPPONENTS].join('|')} (got ${options.opponent})`);
    validated.opponent = options.opponent;
  }
  if (options.device !== undefined) {
    if (!DEVICES.has(options.device)) fail(`--device must be one of ${[...DEVICES].join('|')} (got ${options.device})`);
    validated.device = options.device;
  }

  if (options.resume !== undefined) {
    const resumePath = path.resolve(REPO_ROOT, options.resume);
    if (!fs.existsSync(resumePath) || !fs.statSync(resumePath).isFile()) {
      fail(`--resume model file not found: ${resumePath}`);
    }
    validated.resume = options.resume;
    validated.resumeResolved = resumePath;
  }

  if (fs.existsSync(runDirResolved)) {
    if (!fs.statSync(runDirResolved).isDirectory()) {
      fail(`--run-dir exists and is not a directory: ${runDirResolved}`);
    }
    const entries = fs.readdirSync(runDirResolved);
    if (entries.length > 0 && validated.resume === undefined) {
      fail(
        `run directory already exists and is not empty: ${runDirResolved}\n`
        + 'Fresh runs must use a new name; pass --resume only to continue an existing run.',
      );
    }
  }

  return validated;
}

export function buildTrainingCommand(options, { env = process.env } = {}) {
  const venvPython = process.platform === 'win32'
    ? path.join(REPO_ROOT, 'rl', '.venv', 'Scripts', 'python.exe')
    : path.join(REPO_ROOT, 'rl', '.venv', 'bin', 'python');
  if (!fs.existsSync(venvPython)) {
    fail(
      `RL virtual environment python not found: ${venvPython}\n`
      + 'Create it with: python -m venv rl/.venv (then install rl/requirements.txt)',
    );
  }
  const argv = [venvPython, '-B', '-m', 'mc_rl.train', '--run-dir', options.runDir];
  if (options.totalTimesteps !== undefined) argv.push('--total-timesteps', String(options.totalTimesteps));
  if (options.walltimeSeconds !== undefined) argv.push('--walltime-seconds', String(options.walltimeSeconds));
  if (options.checkpointFreq !== undefined) argv.push('--checkpoint-freq', String(options.checkpointFreq));
  if (options.learningRate !== undefined) argv.push('--learning-rate', String(options.learningRate));
  if (options.entCoef !== undefined) argv.push('--ent-coef', String(options.entCoef));
  if (options.task !== undefined) argv.push('--task', options.task);
  if (options.stage !== undefined) argv.push('--stage', options.stage);
  if (options.opponent !== undefined) argv.push('--opponent', options.opponent);
  if (options.device !== undefined) argv.push('--device', options.device);
  if (options.numThreads !== undefined) argv.push('--num-threads', String(options.numThreads));
  if (options.resume !== undefined) argv.push('--resume', options.resume);
  if (options.seed !== undefined) argv.push('--seed', String(options.seed));
  if (options.criticWarmupSteps !== undefined) argv.push('--critic-warmup-steps', String(options.criticWarmupSteps));
  if (options.criticWarmupEpochs !== undefined) argv.push('--critic-warmup-epochs', String(options.criticWarmupEpochs));
  if (options.targetKl !== undefined) argv.push('--target-kl', String(options.targetKl));
  return {
    argv,
    cwd: REPO_ROOT,
    env: { ...env, PYTHONUNBUFFERED: '1' },
  };
}

export async function startRlTrainingMain(argv = process.argv.slice(2), { env = process.env } = {}) {
  assertNodeVersion(22);
  const options = parseTrainingArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }
  const validated = validateTrainingOptions(options);
  const command = buildTrainingCommand(validated, { env });

  if (options.dryRun) {
    console.log('dry-run: no process started');
    console.log(`  cwd: ${command.cwd}`);
    console.log(`  env: PYTHONUNBUFFERED=1`);
    console.log(`  command: ${formatCommand(command.argv)}`);
    return 0;
  }

  console.log(`start-rl-training: run-dir=${validated.runDirResolved}`);
  return runChild(command.argv, command.cwd, { stdin: 'inherit', env: command.env });
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  startRlTrainingMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`start-rl-training: ${error.message}\n`);
    process.exitCode = 1;
  });
}
