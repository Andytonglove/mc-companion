#!/usr/bin/env node
/**
 * Start the Phase 5 live NvN policy inference server for `executor/`.
 * Cross-platform (Windows, macOS, Linux).
 *
 * Defaults to the frozen 1818-d hazard-terrain-aware (`SpatialNavSkip`), 2.5D terrain &
 * food-sustain single-weight checkpoint `artifacts/nvn-solo-kite-v3/policy.pt` on `127.0.0.1:8940`.
 *
 * Env overrides:
 *   MC_NVN_POLICY_PATH  - path to .pt checkpoint (Solo-Kite-v3, Solo-Kite-v2, Equip-Kite-v1, or Shared-Role-v1)
 *   MC_NVN_POLICY_HOST  - bind host (default 127.0.0.1)
 *   MC_NVN_POLICY_PORT  - bind port (default 8940)
 */
import { spawn } from 'node:child_process';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { exitWithChildStatus, resolveVenvPython, terminateChild } from './platform.mjs';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const pythonBin = resolveVenvPython(join(ROOT, 'rl', '.venv'), { fallback: true });
const script = resolve(ROOT, 'scripts', 'nvn_live_policy_server.py');
const policyPath = resolve(ROOT, process.env.MC_NVN_POLICY_PATH ?? join('artifacts', 'nvn-solo-kite-v3', 'policy.pt'));
const host = process.env.MC_NVN_POLICY_HOST ?? '127.0.0.1';
const port = process.env.MC_NVN_POLICY_PORT ?? '8940';

const child = spawn(
  pythonBin,
  ['-B', script, '--policy', policyPath, '--host', host, '--port', String(port)],
  { cwd: ROOT, stdio: 'inherit', env: { ...process.env, PYTHONUTF8: '1' } },
);

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => terminateChild(child, sig));
}

child.on('exit', (code, signal) => exitWithChildStatus(code, signal));
