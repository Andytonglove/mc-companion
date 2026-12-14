#!/usr/bin/env node
/**
 * Smoke runner for every regression suite in the repository.
 *
 * It executes each suite with the pinned interpreters, records exit codes,
 * durations and the test-count lines it can parse, and writes
 * `validation/verification-summary.json`. Any failing suite makes the runner
 * exit non-zero; nothing is retried and no expected count is hard-coded, so a
 * green run reflects what actually executed on this machine.
 *
 * Usage:
 *   node scripts/verify-all.mjs                 # everything
 *   node scripts/verify-all.mjs --only executor # one suite
 *   node scripts/verify-all.mjs --skip-slow     # skip rl (torch import) and build
 */
import { spawn, execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { npmCommand, venvPythonPath } from '../tools/platform.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const NPM = npmCommand();
const PLANNER_PY = venvPythonPath(join(ROOT, 'planner', '.venv'));
const JUDGE_PY = venvPythonPath(join(ROOT, 'judge', '.venv'));
const RL_PY = venvPythonPath(join(ROOT, 'rl', '.venv'));

const args = process.argv.slice(2);
const only = args.includes('--only') ? args[args.indexOf('--only') + 1] : null;
const skipSlow = args.includes('--skip-slow');

/** @type {{name:string, cwd:string, cmd:string, args:string[], env?:Record<string,string>, slow?:boolean}[]} */
const SUITES = [
  {
    name: 'executor:typecheck',
    cwd: join(ROOT, 'executor'),
    cmd: NPM,
    args: ['run', 'typecheck'],
  },
  {
    name: 'executor:build',
    cwd: join(ROOT, 'executor'),
    cmd: NPM,
    args: ['run', 'build'],
    slow: true,
  },
  {
    name: 'executor:tests',
    cwd: join(ROOT, 'executor'),
    cmd: NPM,
    args: ['run', 'build:test'],
  },
  {
    name: 'executor:node-test',
    cwd: join(ROOT, 'executor'),
    cmd: process.execPath,
    args: ['--test', 'dist/test/*/*.test.js'],
    slow: true,
  },
  {
    name: 'planner:pytest',
    cwd: join(ROOT, 'planner'),
    cmd: PLANNER_PY,
    args: ['-B', '-m', 'pytest', 'tests', '-q', '-p', 'no:cacheprovider'],
    slow: true,
  },
  ...(existsSync(JUDGE_PY)
    ? [
        {
          name: 'judge:pytest',
          cwd: join(ROOT, 'judge'),
          cmd: JUDGE_PY,
          args: ['-B', '-m', 'pytest', 'tests', '-q', '-p', 'no:cacheprovider'],
          slow: true,
        },
      ]
    : []),
  {
    name: 'cross-language:http-chain',
    cwd: ROOT,
    cmd: process.execPath,
    args: ['scripts/verify-cross-language.mjs'],
    slow: true,
  },
  {
    name: 'rl:unittest',
    cwd: join(ROOT, 'rl'),
    cmd: RL_PY,
    args: ['-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
    env: { MPLCONFIGDIR: join(ROOT, 'rl', 'runs', 'mpl-cache'), PYTHONUNBUFFERED: '1' },
    slow: true,
  },
  {
    name: 'rl:nvn-p0-pytest',
    cwd: join(ROOT, 'rl'),
    cmd: RL_PY,
    args: ['-B', '-m', 'pytest', 'tests/test_nvn_p0_fixes.py', '-q', '-p', 'no:cacheprovider'],
    env: { MPLCONFIGDIR: join(ROOT, 'rl', 'runs', 'mpl-cache'), PYTHONUNBUFFERED: '1' },
    slow: true,
  },
  {
    name: 'tools:nvn-rules.test',
    cwd: ROOT,
    cmd: process.execPath,
    args: ['--test', 'tools/nvn-rules.test.mjs'],
  },
  {
    name: 'tools:rcon.test',
    cwd: ROOT,
    cmd: process.execPath,
    args: ['--test', 'tools/rcon.test.mjs'],
  },
  {
    name: 'tools:platform.test',
    cwd: ROOT,
    cmd: process.execPath,
    args: ['--test', 'tools/platform.test.mjs'],
  },
  {
    name: 'tools:mc-versions.test',
    cwd: ROOT,
    cmd: process.execPath,
    args: ['--test', 'tools/mc-versions.test.mjs'],
  },
  {
    name: 'tools:setup-rl-server.test',
    cwd: ROOT,
    cmd: process.execPath,
    args: ['tools/setup-rl-server.test.mjs'],
  },
  {
    name: 'tools:start-planner-dsh.test',
    cwd: ROOT,
    cmd: process.execPath,
    args: ['tools/start-planner-dsh.test.mjs'],
  },
];

const COUNT_PATTERNS = [
  /# tests (\d+)/,
  /# pass (\d+)/,
  /# fail (\d+)/,
  /ℹ tests (\d+)/,
  /ℹ pass (\d+)/,
  /ℹ fail (\d+)/,
  /Ran (\d+) tests/,
  /(\d+) passed/,
  /(\d+) failed/,
  /(\d+) skipped/,
  /^OK \((\d+) tests?\)/m,
  /^FAILED \((.*)\)/m,
];

function run(suite) {
  return new Promise((resolveRun) => {
    const started = Date.now();
    const child = spawn(suite.cmd, suite.args, {
      cwd: suite.cwd,
      env: { ...process.env, PYTHONUTF8: '1', ...(suite.env ?? {}) },
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: process.platform === 'win32' && suite.cmd.toLowerCase().endsWith('.cmd'),
    });
    let out = '';
    let err = '';
    const cap = (chunk) => {
      if (out.length < 2_000_000) out += chunk.toString();
    };
    child.stdout.on('data', cap);
    child.stderr.on('data', (chunk) => {
      if (err.length < 2_000_000) err += chunk.toString();
    });
    child.on('close', (code, signal) => {
      const combined = `${out}\n${err}`;
      const counts = {};
      for (const pattern of COUNT_PATTERNS) {
        const m = combined.match(pattern);
        if (m) counts[pattern.source] = m[1] ?? m[0];
      }
      resolveRun({
        suite: suite.name,
        cwd: suite.cwd,
        cmd: [suite.cmd, ...suite.args].join(' '),
        exitCode: code ?? -1,
        signal: signal ?? null,
        durationMs: Date.now() - started,
        counts,
        outputTail: combined.trim().split('\n').slice(-40).join('\n'),
        ok: code === 0,
      });
    });
  });
}

function gitState() {
  try {
    const head = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim();
    const status = execFileSync('git', ['status', '--porcelain'], { cwd: ROOT, encoding: 'utf8' }).trim();
    return { head, dirty: status.length > 0 };
  } catch {
    return { head: 'unknown', dirty: null };
  }
}

const selected = SUITES.filter((s) => {
  if (only && !s.name.startsWith(`${only}:`)) return false;
  if (skipSlow && s.slow) return false;
  return true;
});

const results = [];
for (const suite of selected) {
  process.stderr.write(`\n=== ${suite.name} (${suite.cwd}) ===\n`);
  const result = await run(suite);
  results.push(result);
  const summary = Object.entries(result.counts).map(([k, v]) => `${k.replace(/[\\^$*+?.()|[\]{}]/g, '')}=${v}`).join(' ');
  process.stderr.write(`--- ${result.ok ? 'PASS' : 'FAIL'} exit=${result.exitCode} ${result.durationMs}ms ${summary}\n`);
  if (!result.ok) process.stderr.write(`${result.outputTail}\n`);
}

const failed = results.filter((r) => !r.ok);
const report = {
  generatedAt: new Date().toISOString(),
  node: process.version,
  platform: `${process.platform}/${process.arch}`,
  git: gitState(),
  suites: results.map(({ outputTail, ...rest }) => rest),
  failedSuites: failed.map((f) => f.suite),
  ok: failed.length === 0,
};

mkdirSync(join(ROOT, 'validation'), { recursive: true });
writeFileSync(join(ROOT, 'validation', 'verification-summary.json'), `${JSON.stringify(report, null, 2)}\n`);

process.stderr.write(
  `\n${failed.length === 0 ? 'ALL SUITES PASSED' : `FAILED: ${failed.map((f) => f.suite).join(', ')}`}\n` +
    `summary: validation/verification-summary.json\n`,
);
process.exitCode = failed.length === 0 ? 0 : 1;
