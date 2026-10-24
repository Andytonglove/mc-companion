/**
 * Planner HTTP bridge protocol v1: pure validation + tiny HTTP helpers.
 *
 * This module owns *only* schema/semantic validation and request/response
 * plumbing. It never touches the scheduler, the bot or the filesystem outside
 * of the shared `schemas/bridge/v1` directory, so it can be unit tested without
 * a live executor.
 *
 * Behaviour pinned by AGENT_REPRODUCTION_SPEC.md section 6:
 *  - `schemaVersion` is the string `"1"`;
 *  - request bodies are JSON objects, at most `MAX_BODY_BYTES` bytes;
 *  - invalid JSON / shape -> 400, oversized body -> 413, unknown route -> 404,
 *    uncaught failure -> 500 (see `plannerBridge.ts`);
 *  - an atomic plan carries 1..4 steps with unique `taskId`s and known skills;
 *  - a `follow` step that is not last must carry an explicit `durationMs`.
 *
 * Validators never throw on caller input: every function returns
 * `{ ok: true, value }` or `{ ok: false, reasons }`.
 */
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import type { IncomingMessage } from 'node:http';
import { fileURLToPath } from 'node:url';
import { Ajv2020 } from 'ajv/dist/2020.js';
import type { ErrorObject, ValidateFunction } from 'ajv';
import type { PlanStepRequest } from '../core/types.js';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

export const SCHEMA_VERSION = '1' as const;
/** Hard body cap for every JSON request (spec 6.1). */
export const MAX_BODY_BYTES = 65536;
/** Identifiers (`sessionId`, `requestId`, `planId`, `taskId`, `skillId`, ...). */
export const MAX_ID_LENGTH = 200;
/** Plan reason cap (schemas/bridge/v1/plan-request.schema.json). */
export const MAX_REASON_LENGTH = 200;
/** Ack detail cap (spec 6.2). */
export const MAX_ACK_DETAIL_LENGTH = 1000;
/** Cancel reason cap (spec 6.1). */
export const MAX_CANCEL_REASON_LENGTH = 500;
/** Say text cap after trimming (spec 6.5). */
export const MAX_SAY_TEXT_LENGTH = 200;
/** At most four steps may be accepted atomically (spec 4.1 / 6.2). */
export const MAX_PLAN_STEPS = 4;
/** Idempotency index cap for `/task` and `/say` (spec 6.3). */
export const MAX_IDEMPOTENCY_ENTRIES = 10000;

export type ValidationResult<T> = { ok: true; value: T } | { ok: false; reasons: string[] };

// ---------------------------------------------------------------------------
// Schema location: walk up from this module to the repo root.
// Works from `src/bridge` (tsx) and `dist/src/bridge` (compiled) alike.
// ---------------------------------------------------------------------------

function findSchemaDir(start: string): string {
  let dir = start;
  for (let i = 0; i < 12; i += 1) {
    const candidate = join(dir, 'schemas', 'bridge', 'v1');
    if (existsSync(join(candidate, 'plan-request.schema.json'))) return candidate;
    const parent = dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  throw new Error(`schemas/bridge/v1 not found above ${start}`);
}

/** Absolute path to `schemas/bridge/v1` (never resolved from CWD). */
export const SCHEMA_DIR = findSchemaDir(dirname(fileURLToPath(import.meta.url)));
/** Repository root that contains `schemas/`. */
export const REPO_ROOT = dirname(dirname(dirname(SCHEMA_DIR)));

function readSchema(name: string): Record<string, unknown> {
  const path = join(SCHEMA_DIR, name);
  const text = readFileSync(path, 'utf8');
  const parsed: unknown = JSON.parse(text);
  if (parsed == null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`schema ${name} is not a JSON object`);
  }
  return parsed as Record<string, unknown>;
}

// ---------------------------------------------------------------------------
// Ajv instance
// ---------------------------------------------------------------------------

/**
 * Ajv 2020 instance used by the protocol layer. Defaults stay disabled here:
 * binding defaults is an explicit step done by the bridge (`compileParams`) or
 * by `PlanExecutor`, never implicit inside validation.
 */
export function createAjv(): Ajv2020 {
  return new Ajv2020({
    allErrors: true,
    strict: false,
    useDefaults: false,
    allowUnionTypes: true,
  });
}

const ajv = createAjv();
const compiled = new Map<string, ValidateFunction>();

function compile(schema: Record<string, unknown>): ValidateFunction {
  const key = JSON.stringify(schema);
  const cached = compiled.get(key);
  if (cached) return cached;
  const validator = ajv.compile(schema);
  compiled.set(key, validator);
  return validator;
}

function formatErrors(errors: ErrorObject[] | null | undefined, limit = 8): string[] {
  if (!errors || errors.length === 0) return ['invalid request'];
  return errors.slice(0, limit).map((error) => {
    const where = error.instancePath === '' ? '(root)' : error.instancePath;
    const extra =
      (error.params as Record<string, unknown> | undefined)?.additionalProperty ??
      (error.params as Record<string, unknown> | undefined)?.missingProperty ??
      null;
    const message = error.message ?? 'invalid';
    return extra == null ? `${where} ${message}`.trim() : `${where} ${message} (${String(extra)})`;
  });
}

function runValidator<T>(
  validator: ValidateFunction,
  body: unknown,
  project?: (value: Record<string, unknown>) => ValidationResult<T>,
): ValidationResult<T> {
  if (body == null || typeof body !== 'object' || Array.isArray(body)) {
    return { ok: false, reasons: ['body must be a JSON object'] };
  }
  const record = body as Record<string, unknown>;
  let valid = false;
  try {
    valid = validator(body) as boolean;
  } catch (error) {
    return { ok: false, reasons: [`validation failed: ${error instanceof Error ? error.message : String(error)}`] };
  }
  if (!valid) return { ok: false, reasons: formatErrors(validator.errors) };
  if (project) return project(record);
  return { ok: true, value: record as T };
}

// ---------------------------------------------------------------------------
// Shared schemas
// ---------------------------------------------------------------------------

const PLAN_REQUEST_SCHEMA = readSchema('plan-request.schema.json');
const PLAN_STATUS_SCHEMA = readSchema('plan-status.schema.json');

const ID_SCHEMA: Record<string, unknown> = { type: 'string', minLength: 1, maxLength: MAX_ID_LENGTH };
const REVISION_SCHEMA: Record<string, unknown> = { type: 'integer', minimum: 0 };
const TIMEOUT_SCHEMA: Record<string, unknown> = {
  type: 'integer',
  minimum: 1,
  maximum: 3600000,
};

const TASK_REQUEST_SCHEMA: Record<string, unknown> = {
  type: 'object',
  additionalProperties: false,
  required: ['schemaVersion', 'taskId', 'skillId'],
  properties: {
    schemaVersion: { const: SCHEMA_VERSION },
    taskId: { ...ID_SCHEMA },
    skillId: { ...ID_SCHEMA },
    params: { type: 'object' },
    timeoutMs: { ...TIMEOUT_SCHEMA },
  },
};

const CLAIM_REQUEST_SCHEMA: Record<string, unknown> = {
  type: 'object',
  additionalProperties: false,
  required: ['sessionId', 'intentRevision', 'requestId'],
  properties: {
    sessionId: { ...ID_SCHEMA },
    intentRevision: { ...REVISION_SCHEMA },
    requestId: { ...ID_SCHEMA },
  },
};

const ACK_REQUEST_SCHEMA: Record<string, unknown> = {
  type: 'object',
  additionalProperties: false,
  required: ['sessionId', 'intentRevision', 'requestId', 'status'],
  properties: {
    sessionId: { ...ID_SCHEMA },
    intentRevision: { ...REVISION_SCHEMA },
    requestId: { ...ID_SCHEMA },
    status: { enum: ['no_plan', 'failed', 'done'] },
    detail: { type: 'string', maxLength: MAX_ACK_DETAIL_LENGTH },
  },
};

const CANCEL_REQUEST_SCHEMA: Record<string, unknown> = {
  type: 'object',
  additionalProperties: false,
  required: [],
  anyOf: [{ required: ['planId'] }, { required: ['taskId'] }],
  properties: {
    planId: { ...ID_SCHEMA },
    taskId: { ...ID_SCHEMA },
    reason: { type: 'string', maxLength: MAX_CANCEL_REASON_LENGTH },
    sessionId: { ...ID_SCHEMA },
    intentRevision: { ...REVISION_SCHEMA },
  },
};

const SAY_REQUEST_SCHEMA: Record<string, unknown> = {
  type: 'object',
  additionalProperties: false,
  required: ['text'],
  properties: {
    text: { type: 'string' },
    sessionId: { ...ID_SCHEMA },
    intentRevision: { ...REVISION_SCHEMA },
    messageId: { ...ID_SCHEMA },
  },
};

const BINDINGS_SCHEMA: Record<string, unknown> = {
  type: 'object',
  additionalProperties: false,
  required: ['bindings'],
  properties: {
    bindings: {
      type: 'object',
      propertyNames: { type: 'string', minLength: 1, maxLength: MAX_ID_LENGTH },
      additionalProperties: { type: 'object', additionalProperties: true },
    },
  },
};

// eslint-disable-next-line no-control-regex
const CONTROL_CHARACTERS = /[\u0000-\u001f\u007f]/;

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

export type PlanRequestStep = PlanStepRequest;

/** Raw atomic-plan submission (before defaults are bound). */
export interface PlanRequest {
  schemaVersion: '1';
  sessionId: string;
  intentRevision: number;
  commandId?: number;
  requestId: string;
  planId: string;
  expiresAt?: number;
  rootFailureId?: string;
  recoveryAttempt?: 1;
  steps: PlanRequestStep[];
}

export interface TaskRequestBody {
  schemaVersion: '1';
  taskId: string;
  skillId: string;
  params?: Record<string, unknown>;
  timeoutMs?: number;
}

export interface ClaimRequestBody {
  sessionId: string;
  intentRevision: number;
  requestId: string;
}

export interface AckRequestBody {
  sessionId: string;
  intentRevision: number;
  requestId: string;
  status: 'no_plan' | 'failed' | 'done';
  detail?: string;
}

export interface CancelRequestBody {
  planId?: string;
  taskId?: string;
  reason?: string;
  sessionId?: string;
  intentRevision?: number;
}

export interface SayRequestBody {
  text: string;
  sessionId?: string;
  intentRevision?: number;
  messageId?: string;
}

export interface BindingsRequestBody {
  bindings: Record<string, Record<string, unknown>>;
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

let planRequestValidator: ValidateFunction | null = null;
let planStatusValidator: ValidateFunction | null = null;

function planRequestFn(): ValidateFunction {
  planRequestValidator ??= compile(PLAN_REQUEST_SCHEMA);
  return planRequestValidator;
}

function planStatusFn(): ValidateFunction {
  planStatusValidator ??= compile(PLAN_STATUS_SCHEMA);
  return planStatusValidator;
}

/**
 * Validates the raw `POST /plans` body against
 * `schemas/bridge/v1/plan-request.schema.json` (structure only). Semantic rules
 * for skills/step shape live in {@link validatePlanSemantics} so the scheduler
 * layer can reuse the same messages.
 */
export function validatePlanRequest(body: unknown): ValidationResult<PlanRequest> {
  return runValidator<PlanRequest>(planRequestFn(), body, (record) => ({
    ok: true,
    value: record as unknown as PlanRequest,
  }));
}

/**
 * Validates the authoritative plan record shape
 * (`plan-status.schema.json`). Used by tests and by defensive bridge checks; the
 * bridge never rewrites a record produced by `PlanExecutor`.
 */
export function validatePlanStatus(body: unknown): ValidationResult<Record<string, unknown>> {
  return runValidator<Record<string, unknown>>(planStatusFn(), body);
}

export function validateTaskRequest(body: unknown): ValidationResult<TaskRequestBody> {
  return runValidator<TaskRequestBody>(compile(TASK_REQUEST_SCHEMA), body, (record) => ({
    ok: true,
    value: record as unknown as TaskRequestBody,
  }));
}

export function validateClaimRequest(body: unknown): ValidationResult<ClaimRequestBody> {
  return runValidator<ClaimRequestBody>(compile(CLAIM_REQUEST_SCHEMA), body, (record) => ({
    ok: true,
    value: record as unknown as ClaimRequestBody,
  }));
}

export function validateAckRequest(body: unknown): ValidationResult<AckRequestBody> {
  return runValidator<AckRequestBody>(compile(ACK_REQUEST_SCHEMA), body, (record) => ({
    ok: true,
    value: record as unknown as AckRequestBody,
  }));
}

export function validateCancelRequest(body: unknown): ValidationResult<CancelRequestBody> {
  return runValidator<CancelRequestBody>(compile(CANCEL_REQUEST_SCHEMA), body, (record) => ({
    ok: true,
    value: record as unknown as CancelRequestBody,
  }));
}

/**
 * `/say`: trimmed 1..200 characters, no control characters and never a
 * `/`-prefixed command. The returned `text` is already trimmed so callers cannot
 * accidentally send leading/trailing whitespace.
 */
export function validateSayRequest(body: unknown): ValidationResult<SayRequestBody> {
  return runValidator<SayRequestBody>(compile(SAY_REQUEST_SCHEMA), body, (record) => {
    const raw = record.text;
    if (typeof raw !== 'string') return { ok: false, reasons: ['text must be a string'] };
    const text = raw.trim();
    if (text.length < 1 || text.length > MAX_SAY_TEXT_LENGTH) {
      return {
        ok: false,
        reasons: [`text must be 1..${MAX_SAY_TEXT_LENGTH} characters after trimming`],
      };
    }
    if (CONTROL_CHARACTERS.test(text)) {
      return { ok: false, reasons: ['text must not contain control characters'] };
    }
    if (text.startsWith('/')) {
      return { ok: false, reasons: ['text must not look like a command (leading "/")'] };
    }
    const value: SayRequestBody = { text };
    if (record.sessionId != null) value.sessionId = record.sessionId as string;
    if (record.intentRevision != null) value.intentRevision = record.intentRevision as number;
    if (record.messageId != null) value.messageId = record.messageId as string;
    return { ok: true, value };
  });
}

/** `POST /candidates` body: `{ bindings: { skillId: params } }`. */
export function validateBindings(body: unknown): ValidationResult<BindingsRequestBody> {
  return runValidator<BindingsRequestBody>(compile(BINDINGS_SCHEMA), body, (record) => {
    const raw = record.bindings;
    if (raw == null || typeof raw !== 'object' || Array.isArray(raw)) {
      return { ok: false, reasons: ['bindings must be an object of skillId -> params'] };
    }
    const bindings: Record<string, Record<string, unknown>> = {};
    for (const [skillId, params] of Object.entries(raw as Record<string, unknown>)) {
      if (params == null || typeof params !== 'object' || Array.isArray(params)) {
        return { ok: false, reasons: [`bindings.${skillId} must be a JSON object`] };
      }
      bindings[skillId] = params as Record<string, unknown>;
    }
    return { ok: true, value: { bindings } };
  });
}

// ---------------------------------------------------------------------------
// Semantic plan rules (shared with the plan executor)
// ---------------------------------------------------------------------------

export type SkillLookup =
  | readonly (string | { id: string })[]
  | ((skillId: string) => boolean);

export interface PlanSemanticsOptions {
  /** Known skills (catalogue ids) or a predicate. Omitted -> skip this check. */
  skills?: SkillLookup;
  /**
   * Optional params binder (the bridge passes `compileParams(skill.paramsSchema)`).
   * Keeping it injected means this module never imports the skill registry while
   * the bridge still rejects params-schema violations before `PlanExecutor`.
   */
  bindParams?: (
    skillId: string,
    params: Record<string, unknown>,
  ) => { ok: true; value: Record<string, unknown> } | { ok: false; reasons: string[] };
  /** Clock used only when `checkExpiry` is true. */
  now?: number | (() => number);
  /** When true, an `expiresAt` in the past is a semantic error. */
  checkExpiry?: boolean;
}

function skillPredicate(lookup: SkillLookup | undefined): ((id: string) => boolean) | null {
  if (lookup == null) return null;
  if (typeof lookup === 'function') return lookup;
  const ids = new Set<string>();
  for (const entry of lookup) {
    if (typeof entry === 'string') ids.add(entry);
    else if (entry && typeof entry.id === 'string') ids.add(entry.id);
  }
  return (id: string) => ids.has(id);
}

function asNumber(value: number | (() => number) | undefined): number {
  if (typeof value === 'function') return value();
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  return Date.now();
}

/**
 * Semantic plan rules that both the bridge and `PlanExecutor` must enforce
 * (spec 6.2 / `schemas/bridge/v1/cases.json`):
 *
 *  1. 1..4 steps (the JSON schema already caps this; checked again so callers
 *     that skip schema validation fail the same way);
 *  2. `taskId`s are unique inside one plan;
 *  3. every `skillId` exists in the catalogue;
 *  4. a non-last `follow` step carries an explicit integer `durationMs`
 *     (defaults are not "explicit" — that is why the raw request is inspected);
 *  5. optionally, `expiresAt` is not already in the past.
 *
 * Never throws; the argument is `unknown` so a malformed body cannot escape as
 * an exception.
 */
export function validatePlanSemantics(
  body: unknown,
  opts: PlanSemanticsOptions = {},
): ValidationResult<PlanRequest> {
  if (body == null || typeof body !== 'object' || Array.isArray(body)) {
    return { ok: false, reasons: ['body must be a JSON object'] };
  }
  const request = body as Record<string, unknown>;
  const rawSteps = request.steps;
  if (!Array.isArray(rawSteps)) return { ok: false, reasons: ['steps must be an array'] };
  if (rawSteps.length < 1 || rawSteps.length > MAX_PLAN_STEPS) {
    return { ok: false, reasons: [`steps must contain 1..${MAX_PLAN_STEPS} entries`] };
  }

  const reasons: string[] = [];
  const seen = new Set<string>();
  const known = skillPredicate(opts.skills);

  for (let index = 0; index < rawSteps.length; index += 1) {
    const rawStep = rawSteps[index];
    if (rawStep == null || typeof rawStep !== 'object' || Array.isArray(rawStep)) {
      reasons.push(`steps[${index}] must be a JSON object`);
      continue;
    }
    const step = rawStep as Record<string, unknown>;
    const taskId = typeof step.taskId === 'string' ? step.taskId : '';
    const skillId = typeof step.skillId === 'string' ? step.skillId : '';
    if (!taskId) {
      reasons.push(`steps[${index}] must have a non-empty taskId`);
    } else if (seen.has(taskId)) {
      reasons.push(`steps[${index}].taskId is duplicated: ${taskId}`);
    } else {
      seen.add(taskId);
    }
    if (!skillId) {
      reasons.push(`steps[${index}] must have a non-empty skillId`);
    } else if (known && !known(skillId)) {
      reasons.push(`steps[${index}].skillId is not in the skill catalogue: ${skillId}`);
    }
    const params = step.params;
    if (params == null || typeof params !== 'object' || Array.isArray(params)) {
      reasons.push(`steps[${index}] params must be a JSON object`);
      continue;
    }
    const bound = params as Record<string, unknown>;
    if (opts.bindParams && skillId) {
      const checked = opts.bindParams(skillId, bound);
      if (!checked.ok) reasons.push(`steps[${index}].params ${checked.reasons.join('; ')}`);
    }
    const isLast = index === rawSteps.length - 1;
    if (!isLast && skillId === 'follow') {
      const durationMs = bound.durationMs;
      if (durationMs === undefined) {
        reasons.push(`steps[${index}]: a follow that is not last must carry an explicit durationMs`);
      } else if (
        typeof durationMs !== 'number' ||
        !Number.isInteger(durationMs) ||
        durationMs < 1000 ||
        durationMs > 3600000
      ) {
        reasons.push(`steps[${index}].params.durationMs must be an integer in 1000..3600000`);
      }
    }
  }

  if (opts.checkExpiry) {
    const expiresAt = request.expiresAt;
    if (typeof expiresAt === 'number' && Number.isFinite(expiresAt)) {
      const now = asNumber(opts.now);
      if (expiresAt < now) reasons.push(`plan expired at ${expiresAt}`);
    }
  }

  if (reasons.length > 0) return { ok: false, reasons };
  return { ok: true, value: request as unknown as PlanRequest };
}

// ---------------------------------------------------------------------------
// Canonicalisation (stable fingerprints for /task idempotency)
// ---------------------------------------------------------------------------

/**
 * JSON string with recursively sorted object keys. Arrays keep their order.
 * Used for `/task` duplicate fingerprints (skillId + bound params), matching the
 * recursive key-order normalisation required by spec 6.3.
 */
export function canonicalStringify(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value === 'number') return Number.isFinite(value) ? JSON.stringify(value) : 'null';
  if (typeof value === 'string' || typeof value === 'boolean') return JSON.stringify(value);
  if (Array.isArray(value)) {
    return `[${value.map((entry) => canonicalStringify(entry)).join(',')}]`;
  }
  if (value != null && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const keys = Object.keys(record).sort();
    const parts: string[] = [];
    for (const key of keys) {
      const entry = record[key];
      if (entry === undefined) continue;
      parts.push(`${JSON.stringify(key)}:${canonicalStringify(entry)}`);
    }
    return `{${parts.join(',')}}`;
  }
  return 'null';
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

/** Thrown by {@link readJsonBody}; `status` maps directly to the HTTP response. */
export class BodyError extends Error {
  readonly status: 400 | 413;
  readonly code: 'invalid' | 'too_large';

  constructor(status: 400 | 413, message: string) {
    super(message);
    this.name = 'BodyError';
    this.status = status;
    this.code = status === 413 ? 'too_large' : 'invalid';
  }
}

export interface ReadBodyOptions {
  /** Treat a zero-length body as `{}` (used by `POST /fault/clear`). */
  allowEmpty?: boolean;
  /** Hard cap for reading when the body already exceeded `limit` (bytes). */
  drainLimit?: number;
}

/**
 * Reads and parses one JSON request body.
 *
 * - empty body -> `{}` when `allowEmpty`, otherwise 400;
 * - invalid JSON -> {@link BodyError} 400;
 * - body larger than `limit` -> {@link BodyError} 413.
 *
 * The body is drained past the limit (up to `drainLimit`, default 16x) so the
 * client still receives a clean 413 instead of a connection reset; anything
 * larger is destroyed.
 */
export async function readJsonBody(
  req: IncomingMessage,
  limit: number = MAX_BODY_BYTES,
  opts: ReadBodyOptions = {},
): Promise<unknown> {
  const chunks: Buffer[] = [];
  const drainLimit = opts.drainLimit ?? limit * 16;
  let total = 0;
  let tooLarge = false;

  for await (const chunk of req) {
    const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk as Uint8Array);
    total += buffer.length;
    if (total > limit) {
      tooLarge = true;
      chunks.length = 0;
      if (total > drainLimit) {
        req.destroy();
        throw new BodyError(413, `request body exceeds ${limit} bytes`);
      }
      continue;
    }
    chunks.push(buffer);
  }

  if (tooLarge) throw new BodyError(413, `request body exceeds ${limit} bytes`);
  if (total === 0) {
    if (opts.allowEmpty) return {};
    throw new BodyError(400, 'request body is empty');
  }
  const text = Buffer.concat(chunks).toString('utf8');
  try {
    return JSON.parse(text) as unknown;
  } catch {
    throw new BodyError(400, 'request body is not valid JSON');
  }
}

/** `{ status, body }` descriptor used by the bridge and its tests. */
export interface JsonResponse {
  status: number;
  body: unknown;
}

/** Screen-friendly response descriptor (no HTTP objects involved). */
export function json(status: number, body: unknown): JsonResponse {
  return { status, body };
}

/** Alias kept for docs/INTERFACES.md compatibility. */
export const jsonResponse = json;

/** Uniform failure envelope: `{ok:false, schemaVersion, code, reasons}`. */
export function errorBody(
  code: string,
  reasons: string[],
): { ok: false; schemaVersion: typeof SCHEMA_VERSION; code: string; reasons: string[] } {
  return { ok: false, schemaVersion: SCHEMA_VERSION, code, reasons };
}

/**
 * Strict non-negative integer query parsing (`after=`, `waitMs=`). Returns
 * `null` for decimals, signs, exponents, empty strings and unsafe integers —
 * the bridge documents this protocol tightening versus the legacy executor.
 */
export function parseNonNegativeInt(raw: string | null | undefined): number | null {
  if (raw == null) return null;
  const text = raw.trim();
  if (!/^\d+$/.test(text)) return null;
  const value = Number(text);
  if (!Number.isSafeInteger(value) || value < 0) return null;
  return value;
}
