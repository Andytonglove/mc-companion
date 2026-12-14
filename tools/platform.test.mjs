import assert from 'node:assert/strict';
import { join } from 'node:path';
import { test } from 'node:test';
import {
  npmCommand,
  readEnvPath,
  resolveVenvPython,
  terminateChild,
  venvPythonPath,
} from './platform.mjs';

test('venvPythonPath resolves Scripts/python.exe on win32 and bin/python on POSIX', () => {
  assert.equal(venvPythonPath('/repo/planner/.venv', 'win32'), join('/repo/planner/.venv', 'Scripts', 'python.exe'));
  assert.equal(venvPythonPath('/repo/planner/.venv', 'darwin'), join('/repo/planner/.venv', 'bin', 'python'));
  assert.equal(venvPythonPath('/repo/planner/.venv', 'linux'), join('/repo/planner/.venv', 'bin', 'python'));
});

test('resolveVenvPython prefers existing venv and falls back per OS', () => {
  const hitWin = resolveVenvPython('/repo/rl/.venv', {
    platform: 'win32',
    exists: () => true,
  });
  assert.equal(hitWin, join('/repo/rl/.venv', 'Scripts', 'python.exe'));

  const missWin = resolveVenvPython('/repo/rl/.venv', {
    platform: 'win32',
    exists: () => false,
  });
  assert.equal(missWin, 'python');

  const missPosix = resolveVenvPython('/repo/rl/.venv', {
    platform: 'darwin',
    exists: () => false,
  });
  assert.equal(missPosix, 'python3');

  const strictNull = resolveVenvPython('/repo/rl/.venv', {
    platform: 'win32',
    fallback: false,
    exists: () => false,
  });
  assert.equal(strictNull, null);
});

test('npmCommand returns npm.cmd on win32 and npm on POSIX', () => {
  assert.equal(npmCommand('win32'), 'npm.cmd');
  assert.equal(npmCommand('darwin'), 'npm');
  assert.equal(npmCommand('linux'), 'npm');
});

test('readEnvPath handles Windows mixed-case Path env var', () => {
  assert.equal(readEnvPath({ Path: 'C:\\Windows;C:\\Java\\bin' }), 'C:\\Windows;C:\\Java\\bin');
  assert.equal(readEnvPath({ PATH: '/usr/local/bin:/usr/bin' }), '/usr/local/bin:/usr/bin');
  assert.equal(readEnvPath({}), '');
});

test('terminateChild omits POSIX signal arg on win32 and forwards signal on POSIX', () => {
  const calls = [];
  const fakeChild = {
    killed: false,
    kill(sig) {
      calls.push(sig ?? null);
    },
  };
  terminateChild(fakeChild, 'SIGTERM', 'win32');
  terminateChild(fakeChild, 'SIGTERM', 'darwin');
  assert.deepEqual(calls, [null, 'SIGTERM']);
});
