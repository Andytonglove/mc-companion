#!/usr/bin/env node
// Offline tests for tools/start-planner-dsh.mjs — no network, no Python and no
// installed DSH app are required (the internal YAML subset parser is forced).
//
//   node tools/start-planner-dsh.test.mjs
//
// Fixtures live in tools/fixtures/ and are copied into per-test temp dirs.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  findProvider,
  loadProfileConfig,
  parseCredentialsText,
  parseYamlSubset,
  resolveApiKey,
  resolveProfileDir,
  validateProviderConfig,
  verifyModel,
} from './start-planner-dsh.mjs';

const TOOLS_DIR = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE_PROFILE = path.join(TOOLS_DIR, 'fixtures', 'dsh-profile');
const FIXTURE_CREDENTIALS = path.join(TOOLS_DIR, 'fixtures', 'dsh-home', '.credentials.yaml');
const PLANNER_CLI = path.join(TOOLS_DIR, 'start-planner-dsh.mjs');
const FAKE_STORE_KEY = 'sk-test-refs-store-not-a-real-key';

function makeTemp(prefix = 'mc-dsh-test-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function removeQuietly(target) {
  try {
    fs.rmSync(target, { recursive: true, force: true });
  } catch {
    // Best effort cleanup.
  }
}

function copyFixtureProfile(home) {
  const profileDir = path.join(home, 'profiles', 'desktop');
  fs.mkdirSync(profileDir, { recursive: true });
  fs.cpSync(FIXTURE_PROFILE, profileDir, { recursive: true });
  return profileDir;
}

function copyFixtureCredentials(home) {
  fs.mkdirSync(home, { recursive: true });
  const target = path.join(home, '.credentials.yaml');
  fs.copyFileSync(FIXTURE_CREDENTIALS, target);
  return target;
}

function baseProvider(overrides = {}) {
  return {
    api: 'openai-completions',
    baseURL: 'https://gateway.example.test/v1',
    apiKeyEnv: 'BMB_API_KEY',
    ...overrides,
  };
}

test('profile overlay shallow-merges cordis.patch.yml with the fallback parser', async (t) => {
  const home = makeTemp();
  const profileDir = copyFixtureProfile(home);
  t.after(() => removeQuietly(home));

  const loaded = await loadProfileConfig({ profileDir, appDir: null, forceFallbackYaml: true });
  assert.equal(loaded.parserName, 'fallback');
  assert.ok(loaded.warnings.some((warning) => /forced internal YAML subset parser/.test(warning)));

  const router = loaded.entries.find((entry) => entry.id === 'llm-router');
  assert.ok(router, 'base entry must survive the patch');
  assert.equal(router.config.retryPolicy.mode, 'normal', 'base-only config key must survive a shallow merge');
  const bmb = router.config.providers.bmb;
  assert.equal(bmb.baseURL, 'https://patched.example.test/v1', 'patch must win over the base provider config');
  assert.equal(bmb.displayName, 'BMB Gateway (patched)');
  assert.deepEqual(
    bmb.models.map((model) => model.id),
    ['deepseek-v4.1-flash', 'deepseek-v4.1-pro', 'deepseek-v4.1-max'],
  );

  assert.equal(loaded.entries.find((entry) => entry.id === 'locale').disabled, true);

  const shell = loaded.entries.find((entry) => entry.id === 'desktop-shell');
  assert.ok(shell, 'insert list entries must be added');
  assert.equal(shell.config.mode, 'compatibility');
  assert.equal(shell.config.windowsMaterial, 'off');
  assert.equal(shell.config.openBrowser, false, 'later id patch must shallow-merge into the inserted entry');

  const terminal = loaded.entries.find((entry) => entry.id === 'desktop-terminal');
  assert.equal(terminal.disabled, "!!js process.platform === 'linux'", '!!js must stay an opaque string in the subset parser');
  assert.equal(terminal.config.note, 'folded note line one line two', '>- block scalars must fold');

  const found = findProvider(loaded.entries, 'bmb');
  const validated = validateProviderConfig({
    provider: 'bmb',
    config: found.config,
    model: 'deepseek-v4.1-max',
    entry: found.entry,
  });
  assert.equal(validated.baseURL, 'https://patched.example.test/v1');
  assert.equal(validated.apiKeyEnv, 'BMB_API_KEY');
});

test('YAML subset parser handles empty flow docs and simple flow collections', () => {
  assert.deepEqual(parseYamlSubset('[]'), []);
  assert.deepEqual(parseYamlSubset('a: [1, 2]\nb: {x: y}\n'), { a: [1, 2], b: { x: 'y' } });
  assert.deepEqual(parseYamlSubset('# only comments\n\n'), null);
});

test('provider validation restricts protocol, remote https baseURL and translations', () => {
  const valid = validateProviderConfig({ provider: 'bmb', config: baseProvider(), model: 'm' });
  assert.equal(valid.baseURL, 'https://gateway.example.test/v1');

  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider({ api: 'anthropic-messages' }), model: 'm' }),
    /openai-completions/,
  );
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider({ baseURL: 'http://gateway.example.test/v1' }), model: 'm' }),
    /https/,
  );
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider({ baseURL: 'https://user:secret@gateway.example.test/v1' }), model: 'm' }),
    /userinfo/,
  );
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider({ baseURL: 'https://gateway.example.test/v1?tenant=1' }), model: 'm' }),
    /query/,
  );
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider({ baseURL: 'https://gateway.example.test/v1#frag' }), model: 'm' }),
    /fragment/,
  );
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider({ headers: { 'x-custom': '1' } }), model: 'm' }),
    /headers/,
  );
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider({ compat: { thinkingFormat: 'deepseek' } }), model: 'm' }),
    /compat|translation/,
  );
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider({ baseURL: 'https://127.0.0.1/v1' }), model: 'm' }),
    /remote host|loopback/,
  );
  assert.throws(
    () => validateProviderConfig({
      provider: 'bmb',
      config: baseProvider({ models: [{ id: 'registered-model' }] }),
      model: 'other-model',
    }),
    /not registered/,
  );
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: baseProvider(), model: undefined }),
    /missing --model/,
  );
});

test('apiKeyEnv reference precedence is environment > DSH version-1 refs store', (t) => {
  const home = makeTemp();
  const credentialsFile = copyFixtureCredentials(home);
  t.after(() => removeQuietly(home));

  const environment = resolveApiKey({ apiKeyEnv: 'BMB_API_KEY', env: { BMB_API_KEY: 'env-value' }, credentialsFile });
  assert.deepEqual(environment, { value: 'env-value', source: 'env' });

  const store = resolveApiKey({ apiKeyEnv: 'BMB_API_KEY', env: { BMB_API_KEY: '' }, credentialsFile });
  assert.equal(store.source, 'refs-store');
  assert.equal(store.value, FAKE_STORE_KEY);

  const whitespaceEnvironment = resolveApiKey({ apiKeyEnv: 'BMB_API_KEY', env: { BMB_API_KEY: '   ' }, credentialsFile });
  assert.equal(whitespaceEnvironment.source, 'refs-store');

  const missing = resolveApiKey({ apiKeyEnv: 'NOT_PRESENT', env: {}, credentialsFile });
  assert.equal(missing.source, 'missing');
  assert.equal(missing.value, undefined);

  assert.deepEqual(resolveApiKey({ apiKeyEnv: undefined, env: {}, credentialsFile }), { value: undefined, source: 'none' });

  assert.throws(() => parseCredentialsText('version: 2\nrefs:\n  BMB_API_KEY: x\n'), /version/);
  const refs = parseCredentialsText('version: 1\nrefs:\n  A: b\n');
  assert.deepEqual(refs, { A: 'b' });
});

test('missing provider error lists the available providers', async (t) => {
  const home = makeTemp();
  const profileDir = copyFixtureProfile(home);
  t.after(() => removeQuietly(home));

  const loaded = await loadProfileConfig({ profileDir, appDir: null, forceFallbackYaml: true });
  assert.throws(
    () => findProvider(loaded.entries, 'nope'),
    (error) => error.code === 'PROVIDER_NOT_FOUND' && /bmb/.test(error.message),
  );
});

test('a disabled provider entry is rejected', () => {
  const entries = [{
    id: 'router',
    disabled: true,
    config: {
      providers: {
        bmb: baseProvider(),
      },
    },
  }];
  const found = findProvider(entries, 'bmb');
  assert.throws(
    () => validateProviderConfig({ provider: 'bmb', config: found.config, model: 'm', entry: found.entry }),
    /disabled/,
  );
});

test('profile directory precedence is flag > DSH_PROFILE_DIR > DSH_HOME/profiles/desktop', (t) => {
  const base = makeTemp();
  t.after(() => removeQuietly(base));
  const dshHome = path.join(base, 'home');
  const flagDir = path.join(base, 'flag-profile');
  const envDir = path.join(base, 'env-profile');

  assert.equal(resolveProfileDir({ flag: flagDir, env: { DSH_PROFILE_DIR: envDir }, dshHome }), path.resolve(flagDir));
  assert.equal(resolveProfileDir({ env: { DSH_PROFILE_DIR: envDir }, dshHome }), path.resolve(envDir));
  assert.equal(resolveProfileDir({ env: {}, dshHome }), path.join(dshHome, 'profiles', 'desktop'));
});

test('--check resolves a fixture profile and refs-store key without Python or network', (t) => {
  const home = makeTemp();
  const profileDir = copyFixtureProfile(home);
  copyFixtureCredentials(home);
  t.after(() => removeQuietly(home));

  const env = {
    ...process.env,
    DSH_HOME: home,
    DSH_PROFILE_DIR: '',
    DSH_PROFILE: '',
    MC_DSH_APP_DIR: path.join(home, 'no-such-app'),
    BMB_API_KEY: '',
  };
  const result = spawnSync(
    process.execPath,
    [PLANNER_CLI, '--provider', 'bmb', '--model', 'deepseek-v4.1-max', '--check'],
    { encoding: 'utf8', env, timeout: 60000 },
  );
  const output = `${result.stdout ?? ''}\n${result.stderr ?? ''}`;
  assert.equal(result.status, 0, `--check failed:\n${output}`);
  assert.match(output, /provider: bmb/);
  assert.match(output, /baseURL: https:\/\/patched\.example\.test\/v1/);
  assert.match(output, /model: deepseek-v4\.1-max/);
  assert.match(output, /thinking: disabled/);
  assert.match(output, /apiKeyEnv: BMB_API_KEY \(refs-store; value hidden\)/);
  assert.equal(output.includes(FAKE_STORE_KEY), false, 'the key value must never be printed');
  assert.equal(fs.existsSync(path.join(profileDir, 'cordis.yml')), true);
});

test('verifyModel makes one plain chat-completion call with the key only in the header', async () => {
  const calls = [];
  const fetchImpl = async (url, options) => {
    calls.push({ url: String(url), options });
    return new Response(JSON.stringify({
      model: 'fake-model',
      choices: [{ message: { content: 'OK' }, finish_reason: 'stop' }],
    }), { status: 200, headers: { 'content-type': 'application/json' } });
  };
  const result = await verifyModel({
    baseURL: 'https://gateway.example.test/v1',
    model: 'fake-model',
    apiKey: 'sk-test-key-not-real',
    fetchImpl,
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, 'https://gateway.example.test/v1/chat/completions');
  assert.equal(calls[0].options.headers.authorization, 'Bearer sk-test-key-not-real');
  assert.equal(result.preview, 'OK');
  assert.equal(result.status, 200);
  assert.equal(result.finishReason, 'stop');

  const rejectingFetch = async () => new Response('{"error":"denied"}', {
    status: 401,
    statusText: 'Unauthorized',
    headers: { 'content-type': 'application/json' },
  });
  await assert.rejects(
    verifyModel({ baseURL: 'https://gateway.example.test/v1', model: 'fake-model', apiKey: 'k', fetchImpl: rejectingFetch }),
    /HTTP 401/,
  );
});

test('loadProfileConfig rejects a profile without cordis.yml', async (t) => {
  const home = makeTemp();
  t.after(() => removeQuietly(home));
  await assert.rejects(
    loadProfileConfig({ profileDir: home, appDir: null, forceFallbackYaml: true }),
    /cordis\.yml/,
  );
});
