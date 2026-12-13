#!/usr/bin/env node
/**
 * Start the Phase 5 live NvN policy inference server for `executor/`.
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
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const venvPython = resolve(ROOT, 'rl/.venv/bin/python');
const pythonBin = existsSync(venvPython) ? venvPython : 'python3';
const script = resolve(ROOT, 'scripts/nvn_live_policy_server.py');
const policyPath = resolve(ROOT, process.env.MC_NVN_POLICY_PATH ?? 'artifacts/nvn-solo-kite-v3/policy.pt');
const host = process.env.MC_NVN_POLICY_HOST ?? '127.0.0.1';
const port = process.env.MC_NVN_POLICY_PORT ?? '8940';

const child = spawn(
  pythonBin,
  ['-B', script, '--policy', policyPath, '--host', host, '--port', String(port)],
  { cwd: ROOT, stdio: 'inherit' },
);

const forward = (sig) => {
  try { child.kill(sig); } catch {}
};
process.on('SIGINT', () => forward('SIGINT'));
process.on('SIGTERM', () => forward('SIGTERM'));

child.on('exit', (code) => {
  process.exit(code ?? 0);
});
