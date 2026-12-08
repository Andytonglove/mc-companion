#!/usr/bin/env node
/**
 * Offline replay / inspection tool for `var/traces/YYYY-MM-DD.jsonl`.
 *
 * Reads a trace JSONL file (or the latest file in `var/traces/`), filters by
 * kind/session/limit, and prints compact replay cases ready for offline tuning
 * of companion triggers, chat routing and proactive proposals.
 *
 * Usage:
 *   node scripts/trace-replay.mjs [path/to/YYYY-MM-DD.jsonl] [--kind chat_route] [--limit 20] [--json]
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DEFAULT_DIR = join(ROOT, 'var', 'traces');

function parseArgs(argv) {
  const opts = { file: null, kind: null, limit: 20, asJson: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--kind') opts.kind = argv[++i] ?? null;
    else if (arg === '--limit') opts.limit = Math.max(1, Number(argv[++i] ?? 20) || 20);
    else if (arg === '--json') opts.asJson = true;
    else if (!arg.startsWith('--') && !opts.file) opts.file = arg;
  }
  return opts;
}

function findLatestTraceFile(dir) {
  if (!existsSync(dir)) return null;
  const files = readdirSync(dir)
    .filter((name) => name.endsWith('.jsonl'))
    .sort();
  return files.length > 0 ? join(dir, files[files.length - 1]) : null;
}

export function loadTraceCases(filePath, { kind = null, limit = 20 } = {}) {
  const raw = readFileSync(filePath, 'utf8');
  const lines = raw.split(/\r?\n/).filter((line) => line.trim().length > 0);
  const cases = [];
  for (let idx = 0; idx < lines.length; idx += 1) {
    let record;
    try {
      record = JSON.parse(lines[idx]);
    } catch {
      continue;
    }
    if (kind && record.kind !== kind) continue;
    cases.push({
      line: idx + 1,
      ts: record.ts,
      kind: record.kind,
      sessionId: record.sessionId,
      intentRevision: record.intentRevision,
      trigger: record.trigger ?? record.router ?? null,
      text: record.text ?? null,
      state: record.state ?? null,
      decision: record.decision ?? null,
      outcome: record.outcome ?? null,
      feedback: record.feedback ?? null,
    });
  }
  return cases.slice(Math.max(0, cases.length - limit));
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  const target = opts.file ? resolve(opts.file) : findLatestTraceFile(DEFAULT_DIR);
  if (!target || !existsSync(target)) {
    console.error(`No trace file found (checked: ${target ?? DEFAULT_DIR})`);
    process.exit(1);
  }
  const cases = loadTraceCases(target, opts);
  if (opts.asJson) {
    console.log(JSON.stringify({ file: target, count: cases.length, cases }, null, 2));
    return;
  }
  console.log(`Trace file: ${target} (${cases.length} case(s))`);
  for (const c of cases) {
    const head = `[L${c.line}] ${c.ts} ${c.kind} (${c.sessionId}#${c.intentRevision})`;
    const body = [
      c.trigger ? `trigger=${c.trigger}` : '',
      c.text ? `text=${JSON.stringify(c.text)}` : '',
      c.state?.hostActivity ? `host=${c.state.hostActivity}` : '',
      c.state?.dayPhase ? `phase=${c.state.dayPhase}` : '',
      c.decision?.skillId ? `skill=${c.decision.skillId}` : '',
      c.outcome?.status ? `outcome=${c.outcome.status}` : '',
    ]
      .filter(Boolean)
      .join(' ');
    console.log(`  ${head} ${body}`);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
