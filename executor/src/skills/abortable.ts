/**
 * Abort and native-operation helpers shared by the skills.
 *
 * `AbortSignal.aborted` never proves that the body stopped. Skills therefore
 * hand every native promise to `ctx.track` (the scheduler's raw-operation
 * registry) and only treat the operation as finished when that promise settles.
 * `Promise.race` is deliberately not offered as a way to end a native call.
 */
import type { SkillContext } from '../core/types.js';

export class AbortError extends Error {
  readonly code = 'ABORT_ERR';

  constructor(message = 'task aborted') {
    super(message);
    this.name = 'AbortError';
  }
}

export function isAbortError(err: unknown): boolean {
  return err instanceof AbortError || (err instanceof Error && err.name === 'AbortError');
}

export function ensureNotAborted(signal: AbortSignal): void {
  if (signal.aborted) throw new AbortError(describeAbort(signal));
}

function describeAbort(signal: AbortSignal): string {
  const reason: unknown = (signal as AbortSignal & { reason?: unknown }).reason;
  if (reason instanceof Error) return `task aborted: ${reason.message}`;
  if (typeof reason === 'string' && reason.length > 0) return `task aborted: ${reason}`;
  return 'task aborted';
}

/** Sleep that rejects as soon as the signal aborts. */
export function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0) {
    ensureNotAborted(signal);
    return Promise.resolve();
  }
  return new Promise<void>((resolve, reject) => {
    if (signal.aborted) {
      reject(new AbortError(describeAbort(signal)));
      return;
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(new AbortError(describeAbort(signal)));
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Registers a native body promise with the scheduler (when the context provides
 * one) so a handover waits for it. Returns the same promise, so the caller can
 * still await the real settlement.
 */
export function tracked<T>(ctx: SkillContext, label: string, promise: Promise<T>): Promise<T> {
  if (typeof ctx.track === 'function') return ctx.track(promise, label);
  return promise;
}

/** `bot.waitForTicks` waits for real physics ticks in production. */
export function waitTicks(ctx: SkillContext, bot: { waitForTicks(ticks: number): Promise<void> }, ticks: number): Promise<void> {
  return tracked(ctx, 'waitForTicks', bot.waitForTicks(ticks));
}

/**
 * Rejects with AbortError when the signal fires, but does not cancel the
 * underlying native call. Use only for waits whose native promise is tracked
 * separately.
 */
export function abortableWait<T>(promise: Promise<T>, signal: AbortSignal, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    if (signal.aborted) {
      reject(new AbortError(describeAbort(signal)));
      return;
    }
    const onAbort = (): void => {
      reject(new AbortError(`${describeAbort(signal)} (while ${label})`));
    };
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (err: unknown) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      },
    );
  });
}

/** Distance helper used by follow/go_to_host/regroup verification. */
export function horizontalDistance(a: { x: number; z: number }, b: { x: number; z: number }): number {
  return Math.hypot(a.x - b.x, a.z - b.z);
}

export function distance3(a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}
