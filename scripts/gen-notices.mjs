#!/usr/bin/env node
/**
 * Generates THIRD_PARTY_NOTICES.md from the installed dependency metadata.
 *
 * - Node packages: read from executor/node_modules (direct dependencies only,
 *   plus their license fields as installed).
 * - Python packages: read importlib.metadata from planner/.venv and rl/.venv.
 *
 * The project itself has no chosen LICENSE yet; this file only lists third-party
 * components and their declared licenses. Re-run after dependency changes:
 *   node scripts/gen-notices.mjs
 */
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const executorPkg = JSON.parse(readFileSync(join(ROOT, 'executor', 'package.json'), 'utf8'));

function nodeLicenses() {
  const names = Object.keys({ ...(executorPkg.dependencies ?? {}), ...(executorPkg.devDependencies ?? {}) }).sort();
  return names.map((name) => {
    const pkgPath = join(ROOT, 'executor', 'node_modules', name, 'package.json');
    if (!existsSync(pkgPath)) return { name, version: '?', license: 'not installed' };
    const meta = JSON.parse(readFileSync(pkgPath, 'utf8'));
    const license =
      typeof meta.license === 'string'
        ? meta.license
        : meta.license?.type
          ? meta.license.type
          : Array.isArray(meta.licenses)
            ? meta.licenses.map((l) => l.type).join(', ')
            : meta.license === undefined
              ? 'UNKNOWN'
              : JSON.stringify(meta.license);
    return { name, version: meta.version ?? '?', license };
  });
}

function pythonLicenses(venv) {
  const python = join(ROOT, venv, '.venv', 'bin', 'python');
  if (!existsSync(python)) return [];
  const script = `
import json, sys
from importlib import metadata
out = {}
for dist in metadata.distributions():
    name = dist.metadata.get("Name")
    if not name:
        continue
    lic = dist.metadata.get("License-Expression") or dist.metadata.get("License") or ""
    if not lic:
        classifiers = [c for c in (dist.metadata.get_all("Classifier") or []) if c.startswith("License ::")]
        lic = "; ".join(classifiers)
    if not lic:
        lic = "UNKNOWN"
    out[name] = {"version": dist.version, "license": lic.strip().splitlines()[0][:120]}
print(json.dumps(out, sort_keys=True))
`;
  const raw = execFileSync(python, ['-B', '-c', script], { encoding: 'utf8' });
  return Object.entries(JSON.parse(raw)).map(([name, info]) => ({
    name,
    version: info.version,
    license: info.license,
  }));
}

const node = nodeLicenses();
const planner = pythonLicenses('planner');
const rl = pythonLicenses('rl');

const table = (rows) =>
  ['| Package | Version | Declared license |', '|---|---|---|']
    .concat(rows.map((r) => `| ${r.name} | ${r.version} | ${r.license || 'UNKNOWN'} |`))
    .join('\n');

const merged = new Map();
for (const row of [...node, ...planner, ...rl]) {
  const key = row.name.toLowerCase();
  if (!merged.has(key)) merged.set(key, { ...row, ecosystems: new Set() });
  const entry = merged.get(key);
  entry.ecosystems.add(node.includes(row) ? 'node' : planner.includes(row) ? 'python-planner' : 'python-rl');
  if ((!entry.license || entry.license === 'UNKNOWN') && row.license) entry.license = row.license;
}
const allRows = [...merged.values()]
  .map((r) => ({ ...r, ecosystem: [...r.ecosystems].join('+') }))
  .sort((a, b) => a.name.localeCompare(b.name));

const BT = '`';
const fence = BT.repeat(3);
const content = [
  '# Third-party notices',
  '',
  'This repository does not yet declare a project license. Nothing here may be read',
  'as claiming the project itself is MIT (or any other license). The table below is',
  'generated from the dependency metadata actually installed on the build machine;',
  'it lists declared licenses, not legal advice. Re-generate with:',
  '',
  fence + 'bash',
  'node scripts/gen-notices.mjs',
  fence,
  '',
  '## Minecraft',
  '',
  'The Minecraft server JAR is downloaded from the official Mojang metadata endpoint',
  'and is **not** part of this repository. Running a server means accepting the',
  '[Minecraft EULA](https://aka.ms/MinecraftEULA). Worlds, account caches and',
  BT + 'server.jar' + BT + ' are never committed.',
  '',
  '## Bundled/installed components',
  '',
  table(allRows),
  '',
  '## Direct Node dependencies',
  '',
  table(node),
  '',
  '## Planner environment (planner/.venv)',
  '',
  planner.length > 0 ? table(planner) : '_not installed on this machine when generated_',
  '',
  '## RL environment (rl/.venv)',
  '',
  rl.length > 0 ? table(rl) : '_not installed on this machine when generated_',
  '',
  '## Notes',
  '',
  '- The Node lockfile pins exact versions (see ' + BT + 'executor/package.json' + BT + '); Python',
  '  locks are hash-pinned in ' + BT + 'planner/requirements*.lock.txt' + BT + ' and',
  '  ' + BT + 'rl/requirements-resolved-cpu.txt' + BT + '.',
  '- Trained artifacts (NPZ/ZIP/checkpoints), tokens, RCON passwords and worlds are',
  '  intentionally untracked; see ' + BT + '.gitignore' + BT + '.',
  '',
].join('\n');

writeFileSync(join(ROOT, 'THIRD_PARTY_NOTICES.md'), content);
console.log(
  `wrote THIRD_PARTY_NOTICES.md: ${node.length} node packages, ${planner.length} planner packages, ${rl.length} rl packages`,
);
