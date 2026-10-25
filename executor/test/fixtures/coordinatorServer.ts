/**
 * Coordinator fixture: the real scheduler + command log + plan executor + HTTP
 * bridge over the fake bot, with a tiny in-memory skill catalogue.
 *
 * Two consumers:
 *  - `test/bridge/*.test.ts` import `createCoordinatorFixture()` and drive it on
 *    an ephemeral port (no process side effects on import);
 *  - the Python cross-language test (spec 14.2) runs this file directly:
 *
 *        node dist/test/fixtures/coordinatorServer.js /path/to/http-ready.json
 *
 *    It prints exactly one JSON line `{"baseUrl":"http://127.0.0.1:<port>"}` on
 *    stdout (logs go to stderr), writes the same JSON to argv[2], and shuts down
 *    on SIGTERM/SIGINT or when an interactive/piped stdin ends.
 *
 * The three local skills (`inventory`, `collect_blocks`, `follow`) are NOT the
 * production thirteen: they are deliberately small so the HTTP chain can be
 * exercised without a Minecraft server. They still follow the real contract:
 * params schemas reject extra fields, params are validated against the 1.21.6
 * registry, completion is reported from verified evidence (world block removed,
 * inventory delta), and the follow step is abortable.
 */
import { Vec3 } from 'vec3';
import { mkdirSync, writeFileSync, realpathSync, fstatSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Bot } from 'mineflayer';
import type {
  EquipmentSlot,
  Observation,
  ObservedEntity,
  SkillContext,
  SkillDefinition,
} from '../../src/core/types.js';
import { TaskScheduler } from '../../src/core/scheduler.js';
import { TaskLedger } from '../../src/core/ledger.js';
import { CommandLog } from '../../src/core/commands.js';
import { PlanExecutor, PlanLedger } from '../../src/core/plans.js';
import { createPlannerBridge, type PlannerBridge } from '../../src/bridge/plannerBridge.js';
import { createFakeBot, dropFor, registry, type FakeBotHarness } from '../helpers/fakeBot.js';

export const HOST_PLAYER = 'Owner';
export const FIXTURE_BOT = 'Companion';

/** World blocks seeded for `collect_blocks`. */
const SEED_BLOCKS: { name: string; x: number; y: number; z: number }[] = [
  { name: 'oak_log', x: 2, y: 64, z: 0 },
  { name: 'oak_log', x: 3, y: 64, z: 0 },
  { name: 'oak_log', x: 4, y: 64, z: 0 },
  { name: 'oak_log', x: 2, y: 65, z: 0 },
  { name: 'stone', x: 0, y: 63, z: 2 },
];

const SEED_INVENTORY: { name: string; count: number }[] = [
  { name: 'oak_log', count: 1 },
  { name: 'oak_planks', count: 4 },
];

function log(message: string, extra?: object): void {
  // stdout is reserved for the single ready line.
  const suffix = extra == null ? '' : ` ${JSON.stringify(extra)}`;
  process.stderr.write(`[coordinator-fixture] ${message}${suffix}\n`);
}

function itemCount(bot: { inventory: { items(): { type: number; count: number }[] } }, name: string): number {
  const def = registry.itemsByName[name];
  if (!def) return 0;
  let total = 0;
  for (const stack of bot.inventory.items()) {
    if (stack.type === def.id) total += stack.count;
  }
  return total;
}

function nameOfItem(type: number): string | null {
  return registry.items[type]?.name ?? null;
}

// ---------------------------------------------------------------------------
// Local skills
// ---------------------------------------------------------------------------

function inventorySkill(): SkillDefinition<Record<string, never>> {
  return {
    id: 'inventory',
    title: 'Read inventory',
    description: 'Reports real inventory stacks (per stack, not aggregated).',
    paramsSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {},
    },
    estimatedMs: 5,
    interruptible: true,
    maxRuntimeMs: 5000,
    preconditions: () => ({ ok: true, reasons: [] }),
    run: async (ctx: SkillContext) => {
      const stacks: { name: string; count: number }[] = [];
      for (const stack of ctx.bot.inventory.items() as { type: number; count: number }[]) {
        const name = nameOfItem(stack.type);
        if (name != null) stacks.push({ name, count: stack.count });
      }
      const total = stacks.reduce((sum, stack) => sum + stack.count, 0);
      return {
        ok: true,
        effectState: 'known',
        metrics: { totalItems: total, distinctItems: stacks.length },
        data: { kind: 'inventory', stacks, items: stacks, totalCount: total },
      };
    },
  };
}

function collectBlocksSkill(): SkillDefinition<{ block: string; count: number; radius: number }> {
  return {
    id: 'collect_blocks',
    title: 'Collect blocks',
    description: 'Digs visible fake-world blocks and verifies the inventory delta.',
    paramsSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['block'],
      properties: {
        block: { type: 'string', pattern: '^[a-z0-9_]{1,128}$' },
        count: { type: 'integer', minimum: 1, maximum: 64, default: 2 },
        radius: { type: 'integer', minimum: 1, maximum: 128, default: 48 },
      },
    },
    estimatedMs: 50,
    interruptible: true,
    maxRuntimeMs: 60000,
    preconditions: (ctx: SkillContext, params) => {
      const block = params?.block;
      if (typeof block !== 'string' || block.length === 0) {
        return { ok: false, reasons: ['missing parameter: block'] };
      }
      if (registry.blocksByName[block] == null) {
        return { ok: false, reasons: [`unknown block: ${block}`] };
      }
      return { ok: true, reasons: [] };
    },
    run: async (ctx: SkillContext, params, signal) => {
      const { block, count, radius } = params;
      const def = registry.blocksByName[block];
      if (!def) return { ok: false, reason: `unknown block: ${block}` };
      const drop = dropFor(block);
      if (!drop) return { ok: false, reason: `block ${block} has no known drop` };
      let collected = 0;
      let attempts = 0;
      const maxAttempts = count * 3 + 3;
      while (collected < count && attempts < maxAttempts) {
        if (signal.aborted) {
          return {
            ok: false,
            reason: 'cancelled while collecting',
            effectState: 'known',
            metrics: { collected, requested: count },
          };
        }
        attempts += 1;
        const positions = ctx.bot.findBlocks({
          matching: def.id,
          maxDistance: radius,
          count: 8,
        }) as { x: number; y: number; z: number }[];
        const position = positions[0];
        if (position == null) break;
        const target = ctx.bot.blockAt(new Vec3(position.x, position.y, position.z));
        if (target == null) continue;
        const before = itemCount(ctx.bot, drop.name);
        try {
          const dig = ctx.bot.dig(target);
          await (ctx.track ? ctx.track(dig, 'dig') : dig);
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          return {
            ok: false,
            reason: `dig failed: ${message}`,
            effectState: 'unknown',
            retrySafe: false,
            metrics: { collected, requested: count },
          };
        }
        const gone = ctx.bot.blockAt(new Vec3(position.x, position.y, position.z)) == null;
        const after = itemCount(ctx.bot, drop.name);
        if (gone && after > before) collected += 1;
      }
      if (collected < count) {
        return {
          ok: false,
          reason: `collected only ${collected}/${count} ${drop.name}`,
          effectState: 'known',
          metrics: { collected, requested: count },
          data: { kind: 'collect', item: drop.name, requested: count, collected },
        };
      }
      return {
        ok: true,
        effectState: 'known',
        metrics: { collected, requested: count },
        data: { kind: 'collect', item: drop.name, requested: count, collected },
      };
    },
  };
}

function followSkill(): SkillDefinition<{ distance: number; durationMs: number }> {
  return {
    id: 'follow',
    title: 'Follow host',
    description: 'Keeps near the host for a bounded duration (abortable).',
    paramsSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        distance: { type: 'number', minimum: 1, maximum: 32, default: 3 },
        durationMs: { type: 'integer', minimum: 1000, maximum: 3600000, default: 600000 },
      },
    },
    estimatedMs: 1000,
    interruptible: true,
    maxRuntimeMs: 600000,
    preconditions: (ctx: SkillContext) => {
      const host = ctx.bot.players?.[HOST_PLAYER];
      if (host?.entity == null) return { ok: false, reasons: ['host not visible'] };
      return { ok: true, reasons: [] };
    },
    run: async (_ctx: SkillContext, params, signal) => {
      const durationMs = params.durationMs;
      await new Promise<void>((resolveWait, rejectWait) => {
        if (signal.aborted) {
          rejectWait(new Error('aborted before follow started'));
          return;
        }
        const timer = setTimeout(() => {
          signal.removeEventListener('abort', onAbort);
          resolveWait();
        }, durationMs);
        const onAbort = (): void => {
          clearTimeout(timer);
          rejectWait(new Error('follow cancelled'));
        };
        signal.addEventListener('abort', onAbort, { once: true });
      });
      return { ok: true, effectState: 'known', metrics: { durationMs }, data: { kind: 'followed', durationMs, distance: params.distance } };
    },
    cancel: () => {
      // The AbortSignal listener in `run` does the actual stopping.
    },
  };
}

export function fixtureSkills(): SkillDefinition<any>[] {
  return [inventorySkill(), collectBlocksSkill(), followSkill()];
}

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

const EQUIPMENT_SLOTS: Record<EquipmentSlot, number> = {
  hand: 0,
  'off-hand': 45,
  head: 5,
  torso: 6,
  legs: 7,
  feet: 8,
};

function equipmentSnapshot(harness: FakeBotHarness): Record<EquipmentSlot, string | null> {
  const equipment = (harness.bot.entity.equipment ?? []) as ({ type: number } | null)[];
  const slots = harness.bot.inventory.slots as ({ type: number } | null)[];
  const out = {} as Record<EquipmentSlot, string | null>;
  for (const [slot, index] of Object.entries(EQUIPMENT_SLOTS) as [EquipmentSlot, number][]) {
    const item = index === 45 ? slots[45] : equipment[index];
    out[slot] = item == null ? null : (nameOfItem(item.type) ?? String(item.type));
  }
  return out;
}

export function fixtureObservation(
  harness: FakeBotHarness,
  sessionId: string,
  hostPlayer: string,
  currentTask: Observation['currentTask'],
): Observation {
  const bot = harness.bot;
  const position = bot.entity.position as { x: number; y: number; z: number };
  const hostEntity = bot.players?.[hostPlayer]?.entity;
  const hostPosition = hostEntity?.position as { x: number; y: number; z: number } | undefined;
  const entities: ObservedEntity[] = Object.values(bot.entities ?? {}).map((entity: any) => ({
    id: entity.id as number,
    name: String(entity.name ?? entity.username ?? 'unknown'),
    type: String(entity.type ?? 'unknown'),
    category: entity.type === 'player' ? 'player' : 'unknown',
    position: {
      x: entity.position.x,
      y: entity.position.y,
      z: entity.position.z,
    },
    distance: Math.hypot(entity.position.x - position.x, entity.position.y - position.y, entity.position.z - position.z),
  }));
  const inventory = (bot.inventory.items() as { type: number; count: number }[])
    .map((stack) => ({ name: nameOfItem(stack.type) ?? String(stack.type), count: stack.count }))
    .sort((left, right) => right.count - left.count);
  return {
    ts: Date.now(),
    sessionId,
    bot: {
      username: String(bot.username ?? FIXTURE_BOT),
      position: { x: position.x, y: position.y, z: position.z },
      health: Number(bot.health ?? 20),
      food: Number(bot.food ?? 20),
      oxygen: Number(bot.oxygenLevel ?? 20),
      inWater: Boolean(bot.inWater),
      onFire: bot.onFire ?? null,
      dimension: String(bot.game?.dimension ?? 'minecraft:overworld'),
    },
    inventory,
    equipment: equipmentSnapshot(harness),
    entities,
    currentTask,
    chat: [],
    host:
      hostEntity != null && hostPosition != null
        ? {
            username: hostPlayer,
            present: true,
            position: { x: hostPosition.x, y: hostPosition.y, z: hostPosition.z },
            distance: Math.hypot(
              hostPosition.x - position.x,
              hostPosition.y - position.y,
              hostPosition.z - position.z,
            ),
          }
        : { username: hostPlayer, present: false },
  };
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

export interface CoordinatorFixtureOptions {
  /** Seed oak logs/stone into the fake world (default true). */
  seedWorld?: boolean;
  /** Seed the fake inventory (default true). */
  seedInventory?: boolean;
  /** Append the pending control command the Python chain claims (default true). */
  seedCommand?: boolean;
  /** Fake dig delay in milliseconds (default 5). */
  digMs?: number;
  /** Fake goto delay in milliseconds (default 5). */
  gotoMs?: number;
  /** Result-body TTL for the task ledger (default TaskLedger's 24h). */
  resultTtlMs?: number;
  /** Clock used by the task ledger only (for deterministic expiry tests). */
  ledgerNow?: () => number;
  /** Log sink (defaults to silent; the script entry point logs to stderr). */
  logger?: (message: string, extra?: object) => void;
}

export interface CoordinatorFixture {
  harness: FakeBotHarness;
  scheduler: TaskScheduler;
  ledger: TaskLedger;
  commands: CommandLog;
  planLedger: PlanLedger;
  plans: PlanExecutor;
  bridge: PlannerBridge;
  skills: SkillDefinition<any>[];
  hostPlayer: string;
  /** The seeded pending command id, when `seedCommand` was used. */
  seededCommandId: number | null;
  observation: () => Observation;
  /** The single line written to stdout / the ready file. */
  readyLine: (baseUrl: string) => Record<string, unknown>;
  stop(): Promise<void>;
}

/**
 * Builds the full in-memory stack. Nothing listens until `bridge.listen()`.
 */
export function createCoordinatorFixture(options: CoordinatorFixtureOptions = {}): CoordinatorFixture {
  const hostPlayer = HOST_PLAYER;
  const fixtureLog = options.logger ?? (() => {});
  const harness = createFakeBot({
    hostPlayer,
    script: {
      digMs: options.digMs ?? 5,
      gotoMs: options.gotoMs ?? 5,
      equipMs: 2,
      mutateWorld: true,
      produceDrops: true,
    },
  });

  if (options.seedWorld !== false) {
    for (const block of SEED_BLOCKS) harness.setBlock(block.name, { x: block.x, y: block.y, z: block.z });
  }
  if (options.seedInventory !== false) {
    harness.setInventory(SEED_INVENTORY.map((item) => ({ ...item })));
  }

  const skills = fixtureSkills();
  const byId = new Map(skills.map((skill) => [skill.id, skill]));
  const ledgerOptions: { resultTtlMs?: number; now?: () => number } = {};
  if (options.resultTtlMs != null) ledgerOptions.resultTtlMs = options.resultTtlMs;
  if (options.ledgerNow != null) ledgerOptions.now = options.ledgerNow;
  const ledger = new TaskLedger(ledgerOptions);
  let currentTask: Observation['currentTask'] = null;

  const observation = (): Observation =>
    fixtureObservation(harness, scheduler.sessionId(), hostPlayer, currentTask);

  const scheduler = new TaskScheduler({
    bot: harness.bot as Bot,
    hostPlayer,
    observation,
    ledger,
    skillLookup: (id: string) => byId.get(id),
    log: (message, extra) => fixtureLog(`scheduler: ${message}`, extra),
  });

  // Keep the observation's currentTask in sync with the scheduler.
  const refreshCurrentTask = (): void => {
    const state = scheduler.state();
    currentTask = state.current
      ? {
          taskId: state.current.taskId,
          skillId: state.current.skillId,
          startedAt: state.current.startedAt,
          priority: state.current.priority,
          origin: state.current.origin,
        }
      : null;
  };
  const unsubscribeTaskEnd = scheduler.onTaskEnd(() => refreshCurrentTask());
  const unsubscribePlanEnd = scheduler.onPlanEnd(() => refreshCurrentTask());

  const commands = new CommandLog({
    sessionId: () => scheduler.sessionId(),
    intentRevision: () => scheduler.intentRevision(),
  });

  const planLedger = new PlanLedger();
  const plans = new PlanExecutor({
    scheduler,
    ledger: planLedger,
    claimLookup: (commandId: number) => {
      const record = commands.get(commandId);
      if (record == null) return { ok: false };
      // A claim is authoritative only with a stored requestId.
      if (record.requestId == null) return { ok: false };
      return { ok: true, kind: record.kind };
    },
    skillLookup: (id: string) => byId.get(id),
    log: (message, extra) => fixtureLog(`plans: ${message}`, extra),
  });

  let seededCommandId: number | null = null;
  if (options.seedCommand !== false) {
    const command = commands.append({
      kind: 'control',
      text: '收集两块橡木原木，然后汇报背包数量',
      from: hostPlayer,
      sessionId: scheduler.sessionId(),
      intentRevision: scheduler.intentRevision(),
    });
    seededCommandId = command.id;
  }

  const skillContext = (): SkillContext => ({
    bot: harness.bot as Bot,
    hostPlayer,
    shared: new Map<string, unknown>(),
    observation,
    log: (message, extra) => fixtureLog(`skill: ${message}`, extra),
  });

  const bridge = createPlannerBridge({
    host: '127.0.0.1',
    port: 0,
    scheduler,
    plans,
    commands,
    observation,
    skills: () => skills,
    say: async (text: string, messageId?: string) => {
      void messageId;
      harness.bot.chat(text);
      return { ok: true };
    },
    ledger,
    skillContext,
    hostPlayer,
    log: (message, extra) => fixtureLog(`bridge: ${message}`, extra),
  });

  const stop = async (): Promise<void> => {
    unsubscribeTaskEnd();
    unsubscribePlanEnd();
    plans.dispose();
    await bridge.close();
  };

  return {
    harness,
    scheduler,
    ledger,
    commands,
    planLedger,
    plans,
    bridge,
    skills,
    hostPlayer,
    seededCommandId,
    observation,
    readyLine: (baseUrl: string) => ({ baseUrl }),
    stop,
  };
}

/** Builds the fixture and starts listening on an ephemeral port. */
export async function startCoordinatorFixture(
  options: CoordinatorFixtureOptions = {},
): Promise<CoordinatorFixture & { baseUrl: string }> {
  const fixture = createCoordinatorFixture(options);
  const { url } = await fixture.bridge.listen();
  return { ...fixture, baseUrl: url };
}

// ---------------------------------------------------------------------------
// Script entry point (only when executed directly)
// ---------------------------------------------------------------------------

function isMainModule(): boolean {
  const entry = process.argv[1];
  if (entry == null) return false;
  try {
    return realpathSync(entry) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}

/** True for an interactive TTY or a pipe/socket; /dev/null must not trigger an exit. */
function stdinCanSignalShutdown(): boolean {
  if (process.stdin.isTTY) return true;
  try {
    const stat = fstatSync(0);
    return stat.isFIFO() || stat.isSocket();
  } catch {
    return false;
  }
}

async function main(): Promise<void> {
  const readyPath = process.argv[2];
  const fixture = createCoordinatorFixture({ logger: log });
  const { url } = await fixture.bridge.listen();
  const ready = fixture.readyLine(url);

  if (readyPath != null && readyPath.length > 0) {
    mkdirSync(dirname(resolve(readyPath)), { recursive: true });
    writeFileSync(resolve(readyPath), `${JSON.stringify(ready)}\n`, 'utf8');
  }
  process.stdout.write(`${JSON.stringify(ready)}\n`);

  if (fixture.seededCommandId != null) {
    log(`seeded pending control command ${fixture.seededCommandId}`);
  }
  log(`listening on ${url} (session ${fixture.scheduler.sessionId()})`);

  let stopping = false;
  const shutdown = (signal: string): void => {
    if (stopping) return;
    stopping = true;
    log(`shutting down (${signal})`);
    void fixture
      .stop()
      .catch((error: unknown) => log(`shutdown error: ${String(error)}`))
      .finally(() => {
        process.exit(0);
      });
  };

  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('SIGINT', () => shutdown('SIGINT'));
  if (stdinCanSignalShutdown()) {
    process.stdin.resume();
    process.stdin.once('end', () => shutdown('stdin end'));
  }
}

if (isMainModule()) {
  main().catch((error: unknown) => {
    log(`fatal: ${error instanceof Error ? error.stack ?? error.message : String(error)}`);
    process.exit(1);
  });
}
