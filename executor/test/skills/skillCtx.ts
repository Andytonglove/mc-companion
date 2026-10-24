/**
 * Small shared harness for the skill tests in this folder.
 *
 * The fake bot provides the body; this helper provides a real `SkillContext`
 * whose `track` records the labels of every native promise handed to it, plus a
 * run-with-timeout guard so a broken skill fails a test instead of hanging it.
 */
import type { Bot } from 'mineflayer';
import type { EquipmentSlot, Observation, SkillContext } from '../../src/core/types.js';
import type { FakeBotHarness } from '../helpers/fakeBot.js';

const EMPTY_EQUIPMENT: Record<EquipmentSlot, string | null> = {
  hand: null,
  'off-hand': null,
  head: null,
  torso: null,
  legs: null,
  feet: null,
};

export interface TestContext {
  ctx: SkillContext;
  controller: AbortController;
  signal: AbortSignal;
  /** Native-operation labels passed to `ctx.track`, in call order. */
  labels: string[];
  logs: string[];
}

export function makeContext(harness: FakeBotHarness, options: { hostPlayer?: string } = {}): TestContext {
  const controller = new AbortController();
  const labels: string[] = [];
  const logs: string[] = [];
  const bot = harness.bot as unknown as Bot;
  const ctx: SkillContext = {
    bot,
    hostPlayer: options.hostPlayer ?? 'Owner',
    shared: new Map<string, unknown>(),
    observation(): Observation {
      return {
        ts: Date.now(),
        sessionId: 'test-session',
        bot: {
          username: String(harness.bot.username),
          position: {
            x: harness.bot.entity.position.x,
            y: harness.bot.entity.position.y,
            z: harness.bot.entity.position.z,
          },
          health: Number(harness.bot.health),
          food: Number(harness.bot.food),
          oxygen: Number(harness.bot.oxygenLevel ?? 20),
          inWater: Boolean(harness.bot.inWater),
          onFire: null,
          dimension: String(harness.bot.game?.dimension ?? 'minecraft:overworld'),
        },
        inventory: [],
        equipment: { ...EMPTY_EQUIPMENT },
        entities: [],
        currentTask: null,
        chat: [],
        host: null,
      };
    },
    log(message: string): void {
      logs.push(message);
    },
    telemetry: { mark(): void {} },
    track<T>(promise: Promise<T>, label?: string): Promise<T> {
      labels.push(label ?? 'native');
      return promise;
    },
  };
  return { ctx, controller, signal: controller.signal, labels, logs };
}

/** Fails the test instead of hanging when a skill never settles. */
export async function runWithTimeout<T>(work: Promise<T>, ms: number, label: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`timed out after ${ms}ms: ${label}`)), ms);
  });
  try {
    return await Promise.race([work, timeout]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

/** Awaits a microtask-sized pause; used to let a run start polling. */
export function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === 'AbortError';
}
