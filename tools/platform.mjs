/**
 * Cross-platform OS helpers for mc-companion Node.js launchers & test scripts
 * (Windows, macOS, and Linux).
 */
import { chmodSync, existsSync } from 'node:fs';
import { join } from 'node:path';

/**
 * Return the Python executable path inside a virtualenv directory.
 * Windows uses `Scripts/python.exe`; POSIX uses `bin/python`.
 */
export function venvPythonPath(venvDir, platform = process.platform) {
  return platform === 'win32'
    ? join(venvDir, 'Scripts', 'python.exe')
    : join(venvDir, 'bin', 'python');
}

/**
 * Resolve a virtualenv Python if present, otherwise return the OS default python command.
 */
export function resolveVenvPython(
  venvDir,
  { fallback = true, platform = process.platform, exists = existsSync } = {},
) {
  const candidate = venvPythonPath(venvDir, platform);
  if (exists(candidate)) return candidate;
  if (!fallback) return null;
  return platform === 'win32' ? 'python' : 'python3';
}

/**
 * Return the npm executable name for `child_process.spawn` on the current OS.
 */
export function npmCommand(platform = process.platform) {
  return platform === 'win32' ? 'npm.cmd' : 'npm';
}

/**
 * Terminate a child process safely across Windows and POSIX.
 */
export function terminateChild(child, signal = 'SIGTERM', platform = process.platform) {
  if (!child || child.killed) return;
  try {
    if (platform === 'win32') {
      child.kill();
    } else {
      child.kill(signal);
    }
  } catch {
    // Ignore already-exited race.
  }
}

/**
 * Exit the wrapper process mirroring the child's exit code/signal safely on Windows & POSIX.
 */
export function exitWithChildStatus(code, signal, platform = process.platform) {
  if (signal && platform !== 'win32') {
    process.kill(process.pid, signal);
    return;
  }
  process.exit(code ?? (signal ? 1 : 0));
}

/**
 * Apply POSIX file mode permissions only on non-Windows platforms.
 */
export function safeChmodSync(filePath, mode, platform = process.platform) {
  if (platform === 'win32') return;
  try {
    chmodSync(filePath, mode);
  } catch {
    // Best-effort on filesystems without POSIX mode bits.
  }
}

/**
 * Read the PATH environment variable case-insensitively (Windows often uses `Path`).
 */
export function readEnvPath(env = process.env) {
  if (typeof env.PATH === 'string' && env.PATH.length > 0) return env.PATH;
  if (typeof env.Path === 'string' && env.Path.length > 0) return env.Path;
  for (const [k, v] of Object.entries(env)) {
    if (k.toLowerCase() === 'path' && typeof v === 'string') return v;
  }
  return '';
}
