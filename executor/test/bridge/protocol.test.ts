/**
 * Protocol-layer tests: shared schema cases (cases.json), pure validators and
 * the body-reading helpers. No scheduler or bot is involved.
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Readable } from 'node:stream';
import { test } from 'node:test';
import type { IncomingMessage } from 'node:http';
import {
  BodyError,
  MAX_BODY_BYTES,
  MAX_ID_LENGTH,
  SCHEMA_DIR,
  SCHEMA_VERSION,
  canonicalStringify,
  errorBody,
  json,
  jsonResponse,
  parseNonNegativeInt,
  readJsonBody,
  validateAckRequest,
  validateBindings,
  validateCancelRequest,
  validateClaimRequest,
  validatePlanRequest,
  validatePlanSemantics,
  validatePlanStatus,
  validateSayRequest,
  validateTaskRequest,
} from '../../src/bridge/protocol.js';

interface Case {
  name: string;
  check?: 'schema' | 'semantic' | 'both';
  payload: unknown;
}
interface CasesFile {
  planRequest: { valid: Case[]; invalid: Case[] };
  planStatus: { valid: Case[]; invalid: Case[] };
}

const cases = JSON.parse(
  readFileSync(`${SCHEMA_DIR}/cases.json`, 'utf8'),
) as unknown as CasesFile;

// Skill ids the semantic checks may accept in tests; the real bridge passes the
// injected catalogue instead.
const KNOWN_SKILLS = [
  'follow',
  'go_to_host',
  'collect_blocks',
  'pickup_items',
  'inventory',
  'give_item',
  'drop_item',
  'craft_item',
  'place_block',
  'attack_mob',
  'equip_item',
  'mine_blocks',
  'build_shelter',
];

test('protocol constants pin schemaVersion 1 and the 64 KiB body cap', () => {
  assert.equal(SCHEMA_VERSION, '1');
  assert.equal(MAX_BODY_BYTES, 65536);
  assert.equal(MAX_ID_LENGTH, 200);
  assert.ok(SCHEMA_DIR.endsWith('schemas/bridge/v1'));
});

test('plan request schema accepts every shared valid case', () => {
  assert.ok(cases.planRequest.valid.length >= 5);
  for (const entry of cases.planRequest.valid) {
    const result = validatePlanRequest(entry.payload);
    assert.ok(result.ok, `${entry.name}: ${result.ok ? '' : result.reasons.join('; ')}`);
  }
});

test('plan request schema rejects every shared schema-invalid case', () => {
  const schemaInvalid = cases.planRequest.invalid.filter(
    (entry) => entry.check === 'schema' || entry.check === 'both',
  );
  assert.ok(schemaInvalid.length >= 5);
  for (const entry of schemaInvalid) {
    const result = validatePlanRequest(entry.payload);
    assert.equal(result.ok, false, `${entry.name} should be rejected`);
    if (!result.ok) assert.ok(result.reasons.length > 0);
  }
});

test('plan step reason boundary: 200 characters is valid, 201 is rejected', () => {
  const build = (reason: string) => ({
    schemaVersion: '1',
    sessionId: 's',
    intentRevision: 1,
    requestId: 'r',
    planId: 'p',
    steps: [{ taskId: 'p-s0', skillId: 'inventory', params: {}, reason }],
  });
  assert.equal(validatePlanRequest(build('x'.repeat(200))).ok, true);
  assert.equal(validatePlanRequest(build('x'.repeat(201))).ok, false);
});

test('plan request schema rejects non-object bodies without throwing', () => {
  for (const body of [null, undefined, [], 42, 'x', true]) {
    assert.equal(validatePlanRequest(body).ok, false);
    assert.equal(validatePlanSemantics(body, { skills: KNOWN_SKILLS }).ok, false);
  }
});

test('semantic plan rules accept every shared valid case', () => {
  for (const entry of cases.planRequest.valid) {
    const result = validatePlanSemantics(entry.payload, { skills: KNOWN_SKILLS });
    assert.ok(result.ok, `${entry.name}: ${result.ok ? '' : result.reasons.join('; ')}`);
  }
});

test('semantic plan rules reject the shared semantic-invalid cases', () => {
  const semanticInvalid = cases.planRequest.invalid.filter(
    (entry) => entry.check === 'semantic' || entry.check === 'both',
  );
  assert.ok(semanticInvalid.length >= 3);
  // The bridge injects `compileParams(skill.paramsSchema)` here; the test uses a
  // minimal stand-in for the `collect_blocks` count rule shared by cases.json.
  const bindParams = (skillId: string, params: Record<string, unknown>) => {
    if (skillId === 'collect_blocks' && 'count' in params) {
      const count = params.count;
      if (typeof count !== 'number' || !Number.isInteger(count) || count < 1 || count > 256) {
        return { ok: false as const, reasons: ['count must be an integer 1..256'] };
      }
    }
    return { ok: true as const, value: params };
  };
  for (const entry of semanticInvalid) {
    const result = validatePlanSemantics(entry.payload, {
      skills: KNOWN_SKILLS,
      bindParams,
    });
    assert.equal(result.ok, false, `${entry.name} should be rejected semantically`);
  }
});

test('semantic plan rules enforce max four steps and unique taskIds', () => {
  const fiveSteps = {
    schemaVersion: '1',
    sessionId: 's',
    intentRevision: 1,
    requestId: 'r',
    planId: 'p',
    steps: Array.from({ length: 5 }, (_, index) => ({
      taskId: `p-s${index}`,
      skillId: 'inventory',
      params: {},
    })),
  };
  const five = validatePlanSemantics(fiveSteps, { skills: KNOWN_SKILLS });
  assert.equal(five.ok, false);
  if (!five.ok) assert.match(five.reasons.join(' '), /1\.\.4/);

  const duplicate = {
    ...fiveSteps,
    steps: [
      { taskId: 'same', skillId: 'inventory', params: {} },
      { taskId: 'same', skillId: 'inventory', params: {} },
    ],
  };
  const dup = validatePlanSemantics(duplicate, { skills: KNOWN_SKILLS });
  assert.equal(dup.ok, false);
  if (!dup.ok) assert.match(dup.reasons.join(' '), /is duplicated/);
});

test('semantic plan rules require explicit durationMs on non-last follow', () => {
  const base = {
    schemaVersion: '1',
    sessionId: 's',
    intentRevision: 0,
    requestId: 'r',
    planId: 'p',
  };
  const missing = validatePlanSemantics(
    {
      ...base,
      steps: [
        { taskId: 'p-s0', skillId: 'follow', params: { distance: 3 } },
        { taskId: 'p-s1', skillId: 'inventory', params: {} },
      ],
    },
    { skills: KNOWN_SKILLS },
  );
  assert.equal(missing.ok, false);
  if (!missing.ok) assert.match(missing.reasons.join(' '), /explicit durationMs/);

  const explicit = validatePlanSemantics(
    {
      ...base,
      steps: [
        { taskId: 'p-s0', skillId: 'follow', params: { distance: 3, durationMs: 1500 } },
        { taskId: 'p-s1', skillId: 'inventory', params: {} },
      ],
    },
    { skills: KNOWN_SKILLS },
  );
  assert.equal(explicit.ok, true);

  // Last-step follow may rely on the skill default.
  const last = validatePlanSemantics(
    {
      ...base,
      steps: [{ taskId: 'p-s0', skillId: 'follow', params: {} }],
    },
    { skills: KNOWN_SKILLS },
  );
  assert.equal(last.ok, true);
});

test('semantic plan rules reject unknown skills when a catalogue is supplied', () => {
  const result = validatePlanSemantics(
    {
      schemaVersion: '1',
      sessionId: 's',
      intentRevision: 0,
      requestId: 'r',
      planId: 'p',
      steps: [{ taskId: 'p-s0', skillId: 'teleport', params: {} }],
    },
    { skills: KNOWN_SKILLS },
  );
  assert.equal(result.ok, false);
  if (!result.ok) assert.match(result.reasons.join(' '), /not in the skill catalogue: teleport/);

  // Without a catalogue the same request is structurally valid.
  assert.equal(
    validatePlanSemantics({
      schemaVersion: '1',
      sessionId: 's',
      intentRevision: 0,
      requestId: 'r',
      planId: 'p',
      steps: [{ taskId: 'p-s0', skillId: 'teleport', params: {} }],
    }).ok,
    true,
  );
});

test('semantic expiry check is opt-in', () => {
  const payload = {
    schemaVersion: '1',
    sessionId: 's',
    intentRevision: 0,
    requestId: 'r',
    planId: 'p',
    expiresAt: 1000,
    steps: [{ taskId: 'p-s0', skillId: 'inventory', params: {} }],
  };
  assert.equal(validatePlanSemantics(payload, { skills: KNOWN_SKILLS, now: 2000 }).ok, true);
  const expired = validatePlanSemantics(payload, {
    skills: KNOWN_SKILLS,
    now: 2000,
    checkExpiry: true,
  });
  assert.equal(expired.ok, false);
  if (!expired.ok) assert.match(expired.reasons.join(' '), /expired/);
});

test('plan status schema accepts records and rejects malformed ones', () => {
  for (const entry of cases.planStatus.valid) {
    const result = validatePlanStatus(entry.payload);
    assert.ok(result.ok, `${entry.name}: ${result.ok ? '' : result.reasons.join('; ')}`);
  }
  for (const entry of cases.planStatus.invalid) {
    assert.equal(validatePlanStatus(entry.payload).ok, false, `${entry.name} should be rejected`);
  }
});

test('claim validator accepts a well-formed claim and rejects bad revisions', () => {
  const ok = validateClaimRequest({ sessionId: 's-1', intentRevision: 0, requestId: 'r-1' });
  assert.deepEqual(ok, {
    ok: true,
    value: { sessionId: 's-1', intentRevision: 0, requestId: 'r-1' },
  });
  for (const body of [
    { sessionId: 's', intentRevision: -1, requestId: 'r' },
    { sessionId: 's', intentRevision: 1.5, requestId: 'r' },
    { sessionId: '', intentRevision: 0, requestId: 'r' },
    { sessionId: 's', intentRevision: 0, requestId: 'x'.repeat(201) },
    { sessionId: 's', intentRevision: 0 },
    { sessionId: 's', intentRevision: 0, requestId: 'r', extra: 1 },
  ]) {
    assert.equal(validateClaimRequest(body).ok, false, JSON.stringify(body));
  }
});

test('ack validator closes the status vocabulary and caps detail', () => {
  const ok = validateAckRequest({
    sessionId: 's',
    intentRevision: 2,
    requestId: 'r',
    status: 'no_plan',
    detail: '目标当前不受支持',
  });
  assert.equal(ok.ok, true);
  for (const status of ['failed', 'done']) {
    assert.equal(
      validateAckRequest({ sessionId: 's', intentRevision: 2, requestId: 'r', status }).ok,
      true,
    );
  }
  for (const body of [
    { sessionId: 's', intentRevision: 2, requestId: 'r', status: 'unknown' },
    { sessionId: 's', intentRevision: 2, requestId: 'r', status: 'done', detail: 'x'.repeat(1001) },
    { sessionId: 's', intentRevision: 2, status: 'done' },
  ]) {
    assert.equal(validateAckRequest(body).ok, false, JSON.stringify(body));
  }
});

test('cancel validator requires at least one target and caps the reason', () => {
  assert.equal(validateCancelRequest({ planId: 'p' }).ok, true);
  assert.equal(validateCancelRequest({ taskId: 't' }).ok, true);
  assert.equal(validateCancelRequest({ planId: 'p', taskId: 't', reason: 'stop' }).ok, true);
  for (const body of [
    {},
    { reason: 'stop' },
    { planId: 'p', reason: 'x'.repeat(501) },
    { planId: 'p', sessionId: 's', intentRevision: -1 },
    { planId: 'p', extra: true },
  ]) {
    assert.equal(validateCancelRequest(body).ok, false, JSON.stringify(body));
  }
});

test('say validator trims text, rejects slashes, control chars and oversize text', () => {
  const trimmed = validateSayRequest({ text: '  hello host  ', messageId: 'msg-1' });
  assert.equal(trimmed.ok, true);
  if (trimmed.ok) {
    assert.equal(trimmed.value.text, 'hello host');
    assert.equal(trimmed.value.messageId, 'msg-1');
  }
  for (const text of [
    '/stop',
    '   /op me',
    'line\u0000break',
    'bell\u0007',
    'x'.repeat(201),
    '   ',
  ]) {
    const result = validateSayRequest({ text });
    assert.equal(result.ok, false, `should reject ${JSON.stringify(text)}`);
  }
  // A long margin that trims down to <= 200 characters is accepted.
  assert.equal(validateSayRequest({ text: `${'x'.repeat(200)}${' '.repeat(50)}` }).ok, true);
  assert.equal(validateSayRequest({ text: 'hi', messageId: 'x'.repeat(201) }).ok, false);
  assert.equal(validateSayRequest({ text: 'hi', unexpected: 1 }).ok, false);
});

test('bindings validator accepts skillId -> params and rejects malformed entries', () => {
  const ok = validateBindings({
    bindings: { inventory: {}, collect_blocks: { block: 'oak_log', count: 2 } },
  });
  assert.equal(ok.ok, true);
  if (ok.ok) {
    assert.deepEqual(ok.value.bindings.collect_blocks, { block: 'oak_log', count: 2 });
  }
  for (const body of [
    {},
    { bindings: [] },
    { bindings: { inventory: [] } },
    { bindings: { '': {} } },
    { bindings: { inventory: {} }, extra: true },
  ]) {
    assert.equal(validateBindings(body).ok, false, JSON.stringify(body));
  }
});

test('task validator forbids extra fields and bounds timeoutMs', () => {
  const ok = validateTaskRequest({ schemaVersion: '1', taskId: 't', skillId: 'inventory' });
  assert.equal(ok.ok, true);
  assert.equal(
    validateTaskRequest({
      schemaVersion: '1',
      taskId: 't',
      skillId: 'inventory',
      params: { a: 1 },
      timeoutMs: 3600000,
    }).ok,
    true,
  );
  for (const body of [
    { schemaVersion: '1', taskId: 't' },
    { schemaVersion: 1, taskId: 't', skillId: 'inventory' },
    { schemaVersion: '1', taskId: 't', skillId: 'inventory', timeoutMs: 0 },
    { schemaVersion: '1', taskId: 't', skillId: 'inventory', timeoutMs: 3600001 },
    { schemaVersion: '1', taskId: 't', skillId: 'inventory', priority: 1 },
    { schemaVersion: '1', taskId: 't', skillId: 'inventory', params: [] },
  ]) {
    assert.equal(validateTaskRequest(body).ok, false, JSON.stringify(body));
  }
});

test('canonicalStringify sorts keys recursively and keeps array order', () => {
  const left = canonicalStringify({ b: 1, a: { d: [3, { z: 1, y: 2 }], c: 'x' } });
  const right = canonicalStringify({ a: { c: 'x', d: [3, { y: 2, z: 1 }] }, b: 1 });
  assert.equal(left, right);
  assert.notEqual(canonicalStringify({ a: [1, 2] }), canonicalStringify({ a: [2, 1] }));
});

test('readJsonBody parses objects and distinguishes 400 from 413', async () => {
  const parse = async (text: string, limit = MAX_BODY_BYTES, allowEmpty = false): Promise<unknown> => {
    const req = Readable.from([Buffer.from(text, 'utf8')]) as unknown as IncomingMessage;
    return readJsonBody(req, limit, { allowEmpty });
  };

  assert.deepEqual(await parse('{"a":1}'), { a: 1 });

  await assert.rejects(
    () => parse('{not json'),
    (error: unknown) => error instanceof BodyError && error.status === 400,
  );
  // Arrays and scalars are valid JSON; the bridge's object-shape check is what
  // rejects them (tested against a live server), not this helper.
  assert.deepEqual(await parse('[]'), []);
  assert.deepEqual(await parse('42'), 42);

  const big = 'x'.repeat(MAX_BODY_BYTES + 10);
  await assert.rejects(
    () => parse(`"${big}"`),
    (error: unknown) => error instanceof BodyError && error.status === 413,
  );

  // Boundary: a body of exactly 65536 bytes is accepted, one byte more is 413.
  // `{"pad":"x"}` has 10 bytes of JSON overhead around the padding.
  const bodyOfSize = (size: number): string => JSON.stringify({ pad: 'x'.repeat(size - 10) });
  const exact = bodyOfSize(MAX_BODY_BYTES);
  assert.equal(Buffer.byteLength(exact, 'utf8'), MAX_BODY_BYTES);
  assert.deepEqual(await parse(exact), JSON.parse(exact));
  const oneMore = bodyOfSize(MAX_BODY_BYTES + 1);
  assert.equal(Buffer.byteLength(oneMore, 'utf8'), MAX_BODY_BYTES + 1);
  await assert.rejects(
    () => parse(oneMore),
    (error: unknown) => error instanceof BodyError && error.status === 413,
  );

  await assert.rejects(
    () => parse(''),
    (error: unknown) => error instanceof BodyError && error.status === 400,
  );
  assert.deepEqual(await parse('', MAX_BODY_BYTES, true), {});
});

test('parseNonNegativeInt rejects fractions, signs, exponents and unsafe values', () => {
  assert.equal(parseNonNegativeInt('0'), 0);
  assert.equal(parseNonNegativeInt('42'), 42);
  assert.equal(parseNonNegativeInt('007'), 7);
  for (const raw of ['-1', '1.5', '1e3', '+3', '', '  ', 'abc', '9007199254740993']) {
    assert.equal(parseNonNegativeInt(raw), null, raw);
  }
  assert.equal(parseNonNegativeInt(null), null);
});

test('json helpers produce screen-ready descriptors and uniform errors', () => {
  assert.deepEqual(json(202, { ok: true }), { status: 202, body: { ok: true } });
  assert.deepEqual(jsonResponse(404, { error: 'x' }), { status: 404, body: { error: 'x' } });
  assert.deepEqual(errorBody('invalid', ['bad']), {
    ok: false,
    schemaVersion: '1',
    code: 'invalid',
    reasons: ['bad'],
  });
});
