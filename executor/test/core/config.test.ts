import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ConfigError, configProblems, loadConfig } from '../../src/config.js';

test('config: defaults match spec 3.2', () => {
  const config = loadConfig({});
  assert.deepEqual(config, {
    mc: { host: '127.0.0.1', port: 55916, version: '', username: 'Companion', auth: 'offline' },
    hostPlayer: 'Player',
    bridge: { host: '127.0.0.1', port: 8765 },
    forwardChat: true,
    logLevel: 'info',
    intentJudge: null,
    nvnPolicy: null,
  });
});

test('config: explicit valid values are parsed', () => {
  const config = loadConfig({
    MC_HOST: '10.0.0.5',
    MC_PORT: '25566',
    MC_VERSION: '1.21.6',
    MC_USERNAME: 'BotOne',
    MC_AUTH: 'microsoft',
    HOST_PLAYER: 'Steve',
    BRIDGE_HOST: '0.0.0.0',
    BRIDGE_PORT: '8766',
    FORWARD_CHAT: 'false',
    LOG_LEVEL: 'debug',
  });
  assert.deepEqual(config, {
    mc: { host: '10.0.0.5', port: 25566, version: '1.21.6', username: 'BotOne', auth: 'microsoft' },
    hostPlayer: 'Steve',
    bridge: { host: '0.0.0.0', port: 8766 },
    forwardChat: false,
    logLevel: 'debug',
    intentJudge: null,
    nvnPolicy: null,
  });
});

test('config: invalid ports are rejected with the key name', () => {
  for (const value of ['abc', '0', '70000', '12.5', '-1', '55916abc', '']) {
    const problems = configProblems({ MC_PORT: value });
    assert.equal(problems.length, 1, `expected one problem for ${JSON.stringify(value)}`);
    assert.match(problems[0] ?? '', /MC_PORT/);
  }
  for (const value of ['65536', '1e4']) {
    assert.equal(configProblems({ BRIDGE_PORT: value }).length, 1, `bridge port ${value}`);
  }
});

test('config: port boundaries 1 and 65535 are accepted', () => {
  assert.equal(loadConfig({ MC_PORT: '1', BRIDGE_PORT: '65535' }).mc.port, 1);
  assert.equal(loadConfig({ BRIDGE_PORT: '65535' }).bridge.port, 65535);
});

test('config: closed enums reject unknown and wrong-case values', () => {
  for (const value of ['ONLINE', 'other', '']) {
    const problems = configProblems({ MC_AUTH: value });
    assert.ok(problems.some((p) => p.includes('MC_AUTH')), `auth ${JSON.stringify(value)}`);
  }
  assert.equal(configProblems({ MC_AUTH: 'OFFLINE' }).length, 1, 'enums are case-sensitive');
  for (const value of ['error', 'INFO', 'verbose']) {
    assert.ok(configProblems({ LOG_LEVEL: value }).some((p) => p.includes('LOG_LEVEL')));
  }
});

test('config: booleans accept 1/0/true/false/yes/no/on/off case-insensitively', () => {
  for (const [value, expected] of [
    ['1', true],
    ['0', false],
    ['true', true],
    ['FALSE', false],
    ['Yes', true],
    ['NO', false],
    ['oN', true],
    ['off', false],
  ] as const) {
    assert.equal(loadConfig({ FORWARD_CHAT: value }).forwardChat, expected, value);
  }
  for (const value of ['2', 'maybe', '', 'yesno']) {
    assert.equal(configProblems({ FORWARD_CHAT: value }).length, 1, `bad boolean ${JSON.stringify(value)}`);
  }
});

test('config: MC_VERSION may be blank (auto negotiation) but other blanks fail', () => {
  assert.equal(loadConfig({ MC_VERSION: '' }).mc.version, '');
  assert.equal(loadConfig({ MC_VERSION: '  ' }).mc.version, '');
  for (const key of ['MC_HOST', 'MC_USERNAME', 'HOST_PLAYER', 'BRIDGE_HOST']) {
    assert.ok(configProblems({ [key]: '   ' }).some((p) => p.includes(key)), key);
  }
});

test('config: every problem is collected and thrown once as ConfigError', () => {
  const env = {
    MC_PORT: 'oops',
    MC_AUTH: 'token',
    LOG_LEVEL: 'loud',
    FORWARD_CHAT: 'perhaps',
    BRIDGE_PORT: '0',
  };
  const problems = configProblems(env);
  assert.equal(problems.length, 5);
  let thrown: unknown;
  try {
    loadConfig(env);
  } catch (err) {
    thrown = err;
  }
  assert.ok(thrown instanceof ConfigError);
  const error = thrown as ConfigError;
  assert.deepEqual(error.problems, problems);
  assert.equal(error.problems.length, 5);
  for (const key of ['MC_PORT', 'MC_AUTH', 'LOG_LEVEL', 'FORWARD_CHAT', 'BRIDGE_PORT']) {
    assert.ok(error.message.includes(key), `message mentions ${key}`);
  }
});

test('config: configProblems is pure and does not mutate the environment', () => {
  const env = { MC_PORT: '3000' };
  assert.deepEqual(configProblems(env), []);
  assert.deepEqual(configProblems(env), []);
  assert.deepEqual(env, { MC_PORT: '3000' });
});

test('config: surrounding whitespace is trimmed, internal whitespace is rejected', () => {
  assert.deepEqual(configProblems({ MC_HOST: '127.0.0.1  ' }), []);
  assert.equal(loadConfig({ MC_AUTH: ' microsoft ' }).mc.auth, 'microsoft');
  assert.equal(configProblems({ BRIDGE_HOST: '127.0.0 .1' }).length, 1);
});
