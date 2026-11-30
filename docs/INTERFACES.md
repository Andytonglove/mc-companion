# Executor interface map (rebuild)

This document pins the module boundaries and exact TypeScript surface that parallel
workstreams implement. Behaviour (state machine, protocol, verification rules) is
defined by `AGENT_REPRODUCTION_SPEC.md`; this file only fixes **names, signatures,
ownership and seams** so the pieces compile and integrate.

Build / verify:

```bash
cd executor
npm run typecheck                       # tsc -p tsconfig.json --noEmit
npm run build:test && node --test dist/test
```

Test layout: `test/**/*.test.ts` compiled to `dist/test/**/*.test.js`, run by the
built-in Node test runner. Import from source with the `.js` suffix
(`import { TaskScheduler } from '../../src/core/scheduler.js'`).

## 1. Ownership map (do not edit another workstream's files)

| Workstream | Owns |
|---|---|
| `exec-core` | `src/config.ts`, `src/core/{scheduler,ledger,commands,plans,telemetry,metrics,selfFlags}.ts`, `test/core/*.test.ts` |
| `exec-skills-a` | `src/skills/{params,abortable,follow,collect,inventory,food,miningSupport}.ts`, `test/skills/{follow,collect,inventory,food,miningSupport}.test.ts` |
| `exec-skills-b` | `src/skills/{items,crafting,craftingSupport,craftingTable,placement,combat,equipment,newgear,mining,building,blueprints}.ts`, `test/skills/{items,crafting,placement,combat,equipment,mining,building}.test.ts` |
| `exec-bridge` | `src/bridge/{protocol,plannerBridge}.ts`, `test/bridge/*.test.ts`, `test/fixtures/coordinatorServer.ts` |
| `exec-runtime` | `src/index.ts`, `src/plugins.ts`, `src/core/{observation,chatRouter}.ts`, `src/reflex/modes.ts`, `src/rl/{contract,controller,server,episodeSkill,rcon}.ts`, `test/runtime/*.test.ts`, `test/rl/*.test.ts` |
| integrator | `src/core/types.ts`, `src/skills/registry.ts`, `test/helpers/fakeBot.ts`, `schemas/`, `planner/`, `rl/`, `tools/`, docs |

Shared files (`types.ts`, `registry.ts`, `fakeBot.ts`) already exist. Ask the
integrator instead of rewriting them; additive changes only.

## 2. Non-negotiable semantics (short form)

- Exactly one body owner. Priority `Reflex=0, Player=1, Arbiter=2, Plan=3`
  (lower wins). Only the controller assigns priority.
- One terminal state per accepted task. Late `run`/`cancel` resolutions and
  native promises that settle after the terminal write must not overwrite it.
- `AbortSignal.aborted` is not proof the body stopped. Handover waits for the
  skill `run`, the skill `cancel`, every tracked native operation and plugin
  idleness (`cleanupMs` default 200). On timeout: task `timeout` +
  `effectState: 'unknown'`, queued tasks `unavailable`, scheduler enters `fault`.
- `beginSession` bumps `sessionId` and rejects old writes; it does **not** clear
  a fault. `beginIntent` bumps `intentRevision` only for host stop/control
  commands. `clearFault` succeeds only when nothing is running/handed over and
  plugins are idle.
- Effects that may have happened but cannot be confirmed are
  `effectState: 'unknown'` and `retrySafe: false`; the scheduler must not retry
  them.

## 3. Module contracts

### `config.ts`

```ts
export interface ExecutorConfig {
  mc: { host: string; port: number; version: string; username: string; auth: 'offline' | 'microsoft' };
  hostPlayer: string;
  bridge: { host: string; port: number };
  forwardChat: boolean;
  logLevel: 'debug' | 'info' | 'warn';
  intentJudge: {
    url: string;
    model: string;
    timeoutMs: number;
    threshold: number;
    routeAll: boolean;
  } | null;
  nvnPolicy: {
    host: string;
    port: number;
    timeoutMs: number;
    chaseGuard: boolean;
  } | null;
}
export class ConfigError extends Error { readonly problems: string[] }
export function configProblems(env?: NodeJS.ProcessEnv): string[];      // pure
export function loadConfig(env?: NodeJS.ProcessEnv): ExecutorConfig;   // throws ConfigError
```

Defaults: `MC_HOST=127.0.0.1`, `MC_PORT=55916`, `MC_VERSION=''` (auto),
`MC_USERNAME=Companion`, `MC_AUTH=offline`, `HOST_PLAYER=Player`,
`BRIDGE_HOST=127.0.0.1`, `BRIDGE_PORT=8765`, `FORWARD_CHAT=true`, `LOG_LEVEL=info`.
Optional JEV intent routing (`MC_INTENT_JUDGE_URL` unset ⇒ `null`):
`MC_INTENT_JUDGE_MODEL=intent-judge`, `MC_INTENT_JUDGE_TIMEOUT_MS=1500` (50..10000),
`MC_INTENT_JUDGE_THRESHOLD=0.45` (0..1), `MC_INTENT_JUDGE_ALL=false`.
Optional Phase 4 live NvN policy (`MC_NVN_POLICY_PORT` unset ⇒ `null`):
`MC_NVN_POLICY_HOST=127.0.0.1`, `MC_NVN_POLICY_TIMEOUT_MS=150` (20..5000),
`MC_NVN_CHASE_GUARD=true`.
Ports are integers 1..65535; enums are closed; booleans accept
`1/0, true/false, yes/no, on/off` case-insensitively. Collect **all** problems and
throw once — never silently fall back.

### `core/scheduler.ts`

```ts
export interface SchedulerDeps {
  bot: Bot;
  hostPlayer: string;
  observation: () => Observation;
  telemetry?: TelemetrySink;
  log?: (message: string, extra?: Record<string, unknown>) => void;
  now?: () => number;                       // monotonic ms
  ledger?: TaskLedger;
  cleanupMs?: number;                       // default 200
  idleCheck?: () => boolean | Promise<boolean>;
  skillLookup?: (id: string) => SkillDefinition<any> | undefined;
}
export class TaskScheduler implements SchedulerPort {
  constructor(deps: SchedulerDeps);
  readonly ownership: OwnershipView;
  trackOperation<T>(promise: Promise<T>, label?: string): Promise<T>;
  reserveTaskIds(ids: string[]): { ok: boolean; conflicts: string[] };
  isIdle(): Promise<boolean>;
  activeTaskId(): string | null;
  notePlanEnd(planId: string, status: PlanStatus): void;   // called by PlanExecutor
}
```

`submit` maps outcomes: unknown skill / failed preconditions / stale identity →
`unavailable` with reasons; a faulted scheduler rejects submissions; a lower
priority number preempts the running task (handover); equal priority queues FIFO.
The skill receives `SkillContext` whose `track` is bound to this scheduler and
whose `ownership` is the live token view. A skill that throws is `failed`; a
`StopTimeoutError` is `timeout` + `unknown` + fault. A skill resolving
`{ ok: false }` is `failed`; cancel/timeout wins over a late resolution.

The executor loop must: bind + validate identity → register → (after handover)
re-check world preconditions → run with the ownership token → write the single
terminal result → advance the queue. Submitting from a terminal callback must be
safe.

### `core/ledger.ts`

```ts
export class TaskLedger {
  constructor(opts?: { capacity?: number; resultTtlMs?: number });
  put(result: TaskResult): void;                 // first write wins
  get(taskId: string): TaskResult | null;        // null when body expired/unknown
  hasTerminal(taskId: string): boolean;
  identityKnown(taskId: string): boolean;        // survives body expiry
  lookup(taskId: string): { state: 'known' | 'expired' | 'unknown'; result?: TaskResult };
  size(): number;
}
```

Capacity 10000: when full, new work is rejected (503 at the bridge), identities
are never evicted to re-execute. Result body TTL 24h.

### `core/commands.ts`

```ts
export class CommandLog {
  constructor(opts?: { capacity?: number; now?: () => number });
  append(input: { kind: CommandKind; text: string; from: string; sessionId: string;
                  intentRevision: number; handledByRule?: boolean }): CommandRecord;
  page(opts: { after: number; waitMs: number; pending?: boolean }): Promise<CommandPage>;
  claim(commandId: number, req: { requestId: string; sessionId: string; intentRevision: number }):
    ClaimOutcome;
  ack(commandId: number, req: AckRequest): AckOutcome;
  markDone(commandId: number, detail?: string): void;
  markFailed(commandId: number, detail?: string): void;
  size(): number;
}
export interface ClaimOutcome { ok: boolean; duplicate: boolean; command?: CommandRecord;
  code?: 'unknown' | 'conflict' | 'stale' | 'not_claimable'; reasons: string[] }
export interface AckRequest { requestId: string; sessionId: string; intentRevision: number;
  status: 'no_plan' | 'failed' | 'done'; detail?: string }
export interface AckOutcome { ok: boolean; duplicate: boolean; command?: CommandRecord;
  code?: string; reasons: string[] }
```

Capacity 1000, rolling drop reports `gap`. Claim is unique per command: same
requestId replays the authoritative slot (`duplicate: true`), a different
requestId is a conflict; stale session/intent is rejected; `chat`/`query`
commands cannot authorise a plan (the claim may succeed but the plan layer
rejects `commandId` binding to non-control kind).

`page` resolves after `waitMs` (0..1000, integer) or when a new command arrives.

### `core/plans.ts`

```ts
export class PlanLedger {
  constructor(opts?: { capacity?: number });
  get(planId: string): PlanRecord | null;
  put(record: PlanRecord): void;
  update(planId: string, mutate: (r: PlanRecord) => void): PlanRecord | null;
  size(): number;
}
export class PlanExecutor {
  constructor(deps: { scheduler: TaskScheduler; ledger: PlanLedger;
                      now?: () => number; log?: (m: string, e?: object) => void });
  accept(body: unknown): PlanAcceptOutcome;      // atomic validate+bind+reserve+start
  get(planId: string): PlanRecord | null;
  cancel(planId: string, reason?: string): { ok: boolean; reasons: string[] };
}
export function canonicalFingerprint(value: unknown): string;  // recursive key sort
```

`accept` rules: validate the full request (schema + semantic rules in
`schemas/bridge/v1/cases.json`), reject >4 steps, duplicate taskIds, unknown
skills, non-last `follow` without explicit `durationMs`, invalid `timeoutMs`,
`rootFailureId`/`recoveryAttempt` pairing; bind params defaults through each
skill's `paramsSchema`; reserve every taskId before accepting; fingerprint the
whole raw request; check duplicates **before** stale/deadline checks (same
id+content → duplicate, different content → conflict 409); reject `expiresAt` in
the past; command-bound plans require a claimed `control` command and take
priority 1, standalone plans take priority 3. Accepted ⇒ `accepted`, run steps
sequentially; any non-success step ⇒ plan `failed`, remaining steps
`cancelled`/known/duration 0; all success ⇒ `done` (Python still verifies the
original goal). Steps re-check world preconditions at execution time.

### `core/telemetry.ts`, `core/metrics.ts`, `core/selfFlags.ts`

```ts
export class Telemetry implements TelemetrySink {
  constructor(opts: TelemetryOptions);           // from types.ts
  mark(kind: string, data?: Record<string, unknown>): void;
  events(kind?: string): TelemetryEvent[];
  counts(): Record<string, number>;
  dropped(kind: string): number;
}
export class Metrics {
  observe(name: string, value: number): void;
  increment(name: string, by?: number): void;
  snapshot(): Record<string, number>;
  percentile(name: string, p: number): number | null;   // nearest-rank
  reset(): void;
}
export class SelfFlags {
  set(name: string, value: boolean | null): void;       // null = unknown
  get(name: string): boolean | null;
  snapshot(): Record<string, boolean | null>;
  clear(): void;
}
```

Telemetry caps 5000 details per kind, then emits `event:dropped`. `Metrics`
counts failures/timeouts/missing-action samples in the success rate and never
drops slow samples from percentiles.

### `skills/*`

Each skill file exports one or two `SkillDefinition` constants with ids fixed by
`src/skills/registry.ts`:

| file | exports (skill id) |
|---|---|
| `follow.ts` | `followSkill` (`follow`), `goToHostSkill` (`go_to_host`) |
| `collect.ts` | `collectBlocksSkill` (`collect_blocks`), `pickupItemsSkill` (`pickup_items`) |
| `inventory.ts` | `inventorySkill` (`inventory`) |
| `items.ts` | `giveItemSkill` (`give_item`), `dropItemSkill` (`drop_item`) |
| `crafting.ts` | `craftItemSkill` (`craft_item`) |
| `placement.ts` | `placeBlockSkill` (`place_block`) |
| `combat.ts` | `attackMobSkill` (`attack_mob`) |
| `equipment.ts` | `equipItemSkill` (`equip_item`) |
| `mining.ts` | `mineBlocksSkill` (`mine_blocks`) |
| `building.ts` | `buildShelterSkill` (`build_shelter`) |

Shared helpers (fixed signatures):

```ts
// skills/params.ts  (owned by exec-skills-a; imported by everyone)
export const ITEM_SELECTOR: RegExp;                       // /^[a-z0-9_]{1,128}$/
export function isItemSelector(value: unknown): value is string;
export function stripNamespace(name: string): string;
export function canonicalBlockName(name: string): string | null;   // validated against 1.21.6
export const ITEM_GROUPS: { wood: string[]; planks: string[]; logs: string[]; swords: string[];
                            axes: string[]; pickaxes: string[]; hoes: string[]; shovels: string[] };
export function expandItemSelector(selector: string): string[];     // exact name or finite group
export function expectedDrops(blockName: string): { name: string; count: number }[];
export function compileParams(schema: Record<string, unknown>): (raw: unknown) =>
  { ok: true; value: Record<string, unknown> } | { ok: false; reasons: string[] };
export function bindDefaults(schema: Record<string, unknown>, raw: Record<string, unknown>): Record<string, unknown>;
export function intInRange(value: unknown, min: number, max: number, label: string):
  { ok: true; value: number } | { ok: false; reason: string };

// skills/abortable.ts
export class AbortError extends Error {}
export function ensureNotAborted(signal: AbortSignal): void;
export function sleepAbortable(ms: number, signal: AbortSignal): Promise<void>;
export function tracked<T>(ctx: SkillContext, label: string, promise: Promise<T>): Promise<T>;

// skills/inventory.ts
export function inventoryStacks(bot: Bot): { name: string; count: number; slot: number }[];
export function sumInventoryByName(bot: Bot): Map<string, number>;
export function countItems(bot: Bot, names: string[]): number;

// skills/miningSupport.ts (owned by exec-skills-a; mining.ts imports it)
export function harvestableWith(bot: Bot, blockName: string, itemName: string): boolean;
export function pickToolFor(bot: Bot, blockName: string): { name: string; slot: number } | null;
export function isGravityDanger(blockName: string): boolean;

// skills/blueprints.ts
export interface BlueprintBlock { x: number; y: number; z: number; kind: 'wall' | 'roof' }
export const HUT_5X5: { size: [number, number, number]; blocks: BlueprintBlock[];
  expected: { total: 68; roof: 25; base: 25; interiorAir: 27; doorway: 2; windows: 3 } };

// skills/food.ts
export function findFood(bot: Bot): Item | null;
export async function eatIfPossible(ctx: SkillContext, signal: AbortSignal):
  Promise<{ ok: boolean; reason?: string }>;
```

Skill rules (all skills): `interruptible: true`, declare `cancel`, Ajv 2020
`paramsSchema` with `additionalProperties: false` (copy params before applying
defaults), validate block/item names against the live registry, wrap every
native promise in `ctx.track?.(...)` (or `tracked`), and report completion only
from verified evidence (world change, inventory delta, actual equip slot,
same-entity `entityDead`). A skill that sent an irreversible packet but cannot
confirm it resolves `{ ok: false, effectState: 'unknown', retrySafe: false }`.

### `bridge/protocol.ts`

```ts
export const SCHEMA_VERSION = '1';
export const MAX_BODY_BYTES = 65536;
export function createAjv(): Ajv2020;
export interface ValidationError { code: 'invalid' | 'conflict' | 'too_large' | 'unsupported';
  reasons: string[] }
export function validatePlanRequest(body: unknown):
  { ok: true; value: PlanRequest } | { ok: false; reasons: string[] };
export function validateTaskRequest(body: unknown): ...;
export function validateClaimRequest(body: unknown): { ok: true; value: { sessionId: string;
  intentRevision: number; requestId: string } } | { ok: false; reasons: string[] };
export function validateAckRequest(body: unknown): ...;
export function validateCancelRequest(body: unknown): ...;
export function validateSayRequest(body: unknown): ...;
export function validateBindings(body: unknown): ...;
export function jsonResponse(status: number, payload: unknown): { status: number; body: unknown };
```

Schemas live in `schemas/bridge/v1/*.schema.json` and are loaded relative to the
repo root (`../../..` from `dist/src/bridge`), not CWD. The same cases file is
consumed by the Python tests.

### `bridge/plannerBridge.ts`

```ts
export interface BridgeDeps {
  host: string; port: number;
  scheduler: TaskScheduler;
  plans: PlanExecutor;
  commands: CommandLog;
  observation: () => Observation;
  skills: () => SkillDefinition<any>[];
  say: (text: string, messageId?: string) => Promise<{ ok: boolean; duplicate?: boolean;
    code?: string; reasons?: string[] }>;
  sessionId: () => string;
  faults: () => FaultInfo[];
  metrics?: Metrics;
  telemetry?: Telemetry;
  log?: (m: string, e?: object) => void;
}
export interface PlannerBridge {
  listen(): Promise<{ host: string; port: number; url: string }>;
  close(): Promise<void>;
  url(): string;
}
export function createPlannerBridge(deps: BridgeDeps): PlannerBridge;
```

Routes exactly as spec §6.1, with `schemaVersion: '1'`, body limit 65536,
400/413/404/500 mapping, capability handshake `['plans', 'command-claims']`,
`/health` exposing `faults` and `state` (callers must still inspect them),
`/skills?all=1` always lists thirteen skills plus `diagnoses`,
`GET/POST /candidates` binding params then running preconditions,
`/commands` long poll, claim/ack semantics from `CommandLog`, `/plans` atomic
accept + authoritative GET (unknown ⇒ `{status:'unknown', steps:[], revision:0}`
HTTP 200), `/task` compatibility endpoint (priority forced to 3, origin plan,
same-id replay returns stored result/in-flight/expired/unknown), `/tasks/:id`
(200 body / 202 in-flight / 410 expired / 404 unknown), `/events?after=`
(task_end + plan_end, gap flag), `/cancel` (planId first), `/fault/clear`
(200 or 409+reasons), `/say` (trimmed 1..200 chars, no leading `/`, no control
chars, optional stable messageId de-dupe; same id+text+binding replays, conflict
409). `/say` must never send a `/`-prefixed command.

`test/fixtures/coordinatorServer.ts`: builds a real scheduler + plan executor +
bridge over the fake bot with in-memory skills (inventory/follow/collect limited
to the fake), prints `{"baseUrl": "http://127.0.0.1:<port>"}` to stdout and also
writes it to the path given as argv[2] (used by the Python `test_http_chain`
via `MC_INTEGRATION_READY`), and exits cleanly on SIGTERM.

### `reflex/modes.ts`

```ts
export interface ReflexDeps { bot: Bot; scheduler: TaskScheduler; hostPlayer: string;
  telemetry?: TelemetrySink; log?: (m: string, e?: object) => void;
  now?: () => number; intervalMs?: number }
export class ReflexEngine {
  constructor(deps: ReflexDeps);
  start(): void;
  stop(): void;
  /** Called synchronously by the runtime before physics handlers; marks raw event time. */
  onEvent(name: string, payload?: unknown): void;
  evaluate(): void;
}
```

Reflex order/priority/cooldown/interruption per spec §5.4: selfPreservation 0/1000,
guardHost 1/1500 (entityHurt + 3s memory, attacker must be confirmed, may be a
player), unstuck 1/3000, selfDefense 2/1500, cowardice 3/4000, regroup 4/5000.
At most one reflex starts per evaluation; a reflex may only take over a lower
priority reflex. `selfPreservation`/`guardHost`/`selfDefense`/`cowardice` submit
with `interrupt: 'all'`; `unstuck`/`regroup` with `interrupt: 'at-or-below'`.
Reflexes run as tasks with `origin: 'reflex'`, `priority: 0` (submission priority
0 is reserved for reflex tasks).

### `src/index.ts`, `src/plugins.ts`, `src/core/observation.ts`, `src/core/chatRouter.ts`, `src/core/intentJudge.ts`

```ts
export interface PluginReport { armorListenersRemoved: number; autoEat: 'replacement';
  pvp: boolean; pathfinder: boolean; collectBlock: boolean; tool: boolean }
export function loadPlugins(bot: Bot, opts: { log: (m: string, e?: object) => void }): Promise<PluginReport>;

export class ChatHistory { constructor(limit?: number); push(username: string, message: string, ts?: number): void;
  recent(limit?: number): ChatLine[]; clear(): void }
export function buildObservation(bot: Bot, opts: { hostPlayer: string; sessionId: () => string;
  chat?: ChatHistory; currentTask?: () => CurrentTaskSnapshot | null; now?: () => number;
  entityRadius?: number; maxEntities?: number }): Observation;

export type IntentRoute = 'stop' | 'follow' | 'come' | 'collect' | 'query' | 'control' | 'chat';
export interface IntentVerdict { route: IntentRoute; confidence: number; probabilities: Record<string, number> }
export interface IntentJudgeOptions { url: string; model: string; timeoutMs: number; threshold: number; fetchImpl?: typeof fetch }
export const INTENT_ROUTES: readonly IntentRoute[];
export function classifyIntent(text: string, options: IntentJudgeOptions): Promise<IntentVerdict | null>;

export interface ChatRouterDeps { hostPlayer: string; forwardChat: boolean; scheduler: TaskScheduler;
  commands: CommandSink; plans?: PlanCanceller; telemetry?: TelemetrySink; log?: (m: string, e?: object) => void;
  chatHistory?: ChatHistory; now?: () => number }
export class ChatRouter {
  constructor(deps: ChatRouterDeps);
  handle(username: string, message: string, opts?: { self?: boolean; route?: IntentRoute | null }): ChatRouteResult;
}
export interface ChatRouteResult { handled: boolean; trusted: boolean; kind?: CommandKind;
  rule?: string; commandId?: number; taskId?: string; intentRevision?: number }
```

`index.ts` wires config → bot → plugins → telemetry/metrics → scheduler →
commands → plans → chat router (with optional JEV `classifyIntent` hybrid routing;
stop words stay 0ms synchronous) → reflex → bridge, logs a structured startup line
without secrets, handles SIGINT/SIGTERM by stopping the bridge/NvN policy client and
quitting the bot, and exits non-zero on config/boot failure.

`plugins.ts` loads pathfinder, collectblock, tool, pvp, armor-manager; it removes
only the `playerCollect` listeners that armor-manager added (preserving explicit
API use), and never loads auto-eat (core equip+consume is the replacement).

### `rl/*` (internal RL bridge)

```ts
// contract.ts
export const RL_PROTOCOL_VERSION = 'mc-rl-v2';
export const RL_OBSERVATION_SIZE = 48;
export const RL_FEATURE_NAMES: readonly string[];       // v1 order 0..31 + task extras 32..47
export const RL_ACTION_NVEC: readonly [3, 3, 5, 3, 2, 2, 2, 2];
export const RL_TASKS: readonly ['duel', 'navigate'];
export const RL_ACTION_TICKS = 4;
export const RL_ACTION_TICK_MODE = 'hold-minimum-variable-step';
export function validateAction(action: unknown): { ok: true; value: number[] } | { ok: false; reasons: string[] };

// rcon.ts  (minimal TS RCON client for the training server only)
export function rconCommand(opts: { host: string; port: number; password: string; command: string }):
  Promise<string>;

// controller.ts
export class RlEpisodeController {
  constructor(deps: { bot: Bot; scheduler: TaskScheduler; rcon: RconPort; log?: ...; now?: () => number });
  reset(req: { seed?: number; stage?: 'stationary' | 'pursuit'; task?: 'duel' | 'navigate'; clientId: string }):
    Promise<{ observation: number[]; info: RlInfo }>;
  step(req: { episodeId: string; stepId: number; action: number[]; clientId: string }):
    Promise<{ observation: number[]; reward: number; terminated: boolean; truncated: boolean; info: RlInfo }>;
  stop(clientId: string): Promise<{ stopped: true }>;
  health(): RlHealth;
}

// server.ts: `main()` + `createRlServer(deps)`; ROOT = resolve(dirname(import.meta.url), '../../../../')
// so it MUST be run from dist: node dist/src/rl/server.js. Auth: X-Training-Token on every
// route (constant-time), POSTs also X-Training-Client; protocolVersion mc-rl-v2;
// body limit 8192; owner conflict 409; unready 503.

// episodeSkill.ts
export const rlCombatEpisodeSkill: SkillDefinition<Record<string, never>>;  // id 'rl_combat_episode'
```

The RL bridge owns its own HTTP owner (client id) independently of body
ownership; the episode holds body ownership through the scheduler task
`rl_combat_episode` (priority 3, origin `rl`, maxRuntime 120s, cleanup 3000ms).
Only the most recent step is cached (same episodeId+stepId+action replays the
previous response without a new action). Owner conflicts and mutations while
another client owns the session are 409; a terminal episode does not release
HTTP ownership; `POST /stop` releases body and HTTP owner but not the servers.

### `rl/nvnPolicyCombat.ts` (Phase 4 live NvN inference adapter)

```ts
export interface LiveNvnEntity { id: number | null; name: string; present: boolean; isPlayer: boolean;
  isAlly: boolean; isTarget: boolean; kind: string; distance: number; dx: number; dy: number; dz: number;
  vx: number; vy: number; vz: number; height: number; health: number; bearing: number; visible: boolean;
  threat: number; weaponTier: number; armorTier: number; shield: number; bow: number; potion: number;
  creeperFuse: number; bowDrawn: number; projectileNearby: number; focusGroup: number;
  aggroOnLearner: number; attackCooldown: number }
export interface LiveNvnBotPayload { raw: number[]; entities: LiveNvnEntity[]; selfYaw: number;
  selfEquip: [number, number, number, number] }
export interface NvnPolicyActionResult { action: number[]; roles?: number[] }
export interface NvnPolicyPort { reset(botIds: string[]): Promise<boolean>;
  act(botId: string, payload: LiveNvnBotPayload, opts?: { chaseGuard?: boolean }): Promise<NvnPolicyActionResult | null>;
  close(): void }
export class NvnPolicyClient implements NvnPolicyPort { ... }
export function buildLiveNvnPayload(bot: Bot, opts: BuildPayloadOptions): BuiltLivePayload;
export function applyNvnCombatAction(bot: Bot, action: readonly number[], built: BuiltLivePayload,
  state: NvnCombatBodyState, opts?: { now?: number; onBeforeAttack?: (entityId: number) => void }): Promise<AppliedActionOutcome>;
export function clearNvnCombatControls(bot: Bot, state?: NvnCombatBodyState): void;
export function equipOffhandShieldIfAvailable(bot: Bot): Promise<boolean>;
```

When `MC_NVN_POLICY_PORT` is configured, `attack_mob` and reflexes (`guardHost` /
`selfDefense`) call `NvnPolicyClient` over persistent newline-delimited TCP JSON
(`{"cmd":"ping"|"reset"|"act", ...}`) hosted by `scripts/nvn_live_policy_server.py`.
On timeout or disconnect, `NvnPolicyClient` enters reconnect backoff and returns
`null` so combat immediately falls back to `mineflayer-pvp`.

### `judge/` (`v1/systemone` local typed-decision HTTP service)

`judge/src/mc_judge/server.py` exposes `GET /health` and `POST /v1/systemone`
(256 KiB body limit; malformed requests ⇒ `400`, backend failure ⇒ `5xx`).
It scores closed-set choice questions via single-forward option logits (`so1`
backend) or deterministic rules (`rule` backend), returning `choice`,
`confidence`, and normalized `probabilities` without free-text generation.

## 4. Cross-language seams

- `schemas/bridge/v1/*.schema.json` + `cases.json` are shared with the Python
  planner tests. Node and Python must agree on every case.
- Bridge protocol: spec §6. The Python coordinator talks only to these routes.
- JEV protocol: `v1/systemone` (`judge/` ↔ `executor/src/core/intentJudge.ts` and `planner/src/mc_planner/jev_client.py`).
- Live NvN policy TCP protocol: newline-delimited JSON (`scripts/nvn_live_policy_server.py` ↔ `executor/src/rl/nvnPolicyCombat.ts` and `tools/nvn-live-arena.mjs`).
- RL protocol: spec §10.6 + `docs/RL_TASKS.md` (`mc-rl-v2`), consumed by `rl/src/mc_rl/env.py`; NvN training bridge `tools/nvn-bridge.mjs` ↔ `rl/src/mc_rl/nvn_*_env.py`.
- Ports: formal MC 25566 / RCON 25575 / Bridge 8766; local JEV 8792 (or 8791);
  Phase 4 NvN policy 8940; single RL 25567/25576/8890; 4-shard NvN cluster
  25568..25598 / TCP 8930..8933. Code defaults in `config.ts` stay 55916/8765
  per spec §2.3 unless env is set explicitly.
