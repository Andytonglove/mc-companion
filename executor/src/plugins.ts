/**
 * Plugin assembly (AGENT_REPRODUCTION_SPEC.md section 5.2).
 *
 * Loads pathfinder, collectblock, tool, pvp and armor-manager in that order.
 * armor-manager registers one autonomous `playerCollect` listener that equips
 * freshly collected armor; the rebuild keeps the explicit armor-manager API but
 * removes exactly the listeners the plugin added in this call, so callers that
 * installed their own `playerCollect` listeners keep them.
 *
 * auto-eat is deliberately **not** loaded: eating is implemented by the core
 * equip+consume path, which the scheduler can own and stop. The `ok` line for
 * auto-eat below means "replacement strategy is in place", it does not mean
 * the plugin was installed.
 *
 * No plugin option is configured and no periodic loop is started here. The
 * only global state is the plugins' own event handlers; pvp is always stopped
 * explicitly by the skills/reflexes that started it.
 */
import { createRequire } from 'node:module';
import type { Bot } from 'mineflayer';
import { getActiveRegistry } from './skills/params.js';

type PluginFn = (bot: any, options?: any) => void;

export interface PluginReport {
  armorListenersRemoved: number;
  autoEat: 'replacement';
  pvp: boolean;
  pathfinder: boolean;
  collectBlock: boolean;
  tool: boolean;
}

export interface PluginModules {
  pathfinder: PluginFn;
  collectBlock: PluginFn;
  tool: PluginFn;
  pvp: PluginFn;
  armorManager: PluginFn;
}

export interface LoadPluginsOptions {
  log: (message: string, extra?: Record<string, unknown>) => void;
  /** Test seam: replace the real modules with structurally identical stubs. */
  plugins?: Partial<PluginModules>;
}

const require = createRequire(import.meta.url);

function realModules(): PluginModules {
  const load = (name: string): PluginFn => {
    const mod = require(name) as any;
    if (typeof mod === 'function') return mod as PluginFn;
    // mineflayer plugins are commonly exported as { plugin }, { pathfinder }
    // or via a transpiled default export.
    for (const key of ['default', 'plugin', 'pathfinder', 'inject', 'armorManager'] as const) {
      if (typeof mod?.[key] === 'function') return mod[key] as PluginFn;
    }
    throw new Error(`plugin ${name} did not export a function`);
  };
  return {
    pathfinder: load('mineflayer-pathfinder'),
    collectBlock: load('mineflayer-collectblock'),
    tool: load('mineflayer-tool'),
    pvp: load('mineflayer-pvp'),
    armorManager: load('mineflayer-armor-manager'),
  };
}

interface ListenerHost {
  listeners(event: string): Function[];
  removeListener(event: string, listener: Function): unknown;
  loadPlugin?(plugin: PluginFn, options?: any): void;
}

function loadOne(bot: Bot, plugin: PluginFn, label: string): void {
  const host = bot as unknown as ListenerHost;
  try {
    if (typeof host.loadPlugin === 'function') {
      host.loadPlugin(plugin);
    } else {
      // Already-injected bots (and the test fake) accept direct injection.
      plugin(bot);
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    throw new Error(`failed to load plugin ${label}: ${message}`);
  }
}

/** Multiset difference: listeners present after but not (enough) before. */
function addedListeners(before: readonly Function[], after: readonly Function[]): Function[] {
  const remaining = new Map<Function, number>();
  for (const fn of before) remaining.set(fn, (remaining.get(fn) ?? 0) + 1);
  const added: Function[] = [];
  for (const fn of after) {
    const have = remaining.get(fn) ?? 0;
    if (have > 0) {
      remaining.set(fn, have - 1);
    } else {
      added.push(fn);
    }
  }
  return added;
}

const GROUND_SETTLE_POLL_MS = 25;
const GROUND_SETTLE_MAX_MS = 250;

export interface DiggingPatchReport {
  materialsPatched: number;
  blocksPatched: number;
  digWrapped: boolean;
}

function inferMineableMaterial(reg: any, def: any): string {
  const harvestTools = def?.harvestTools;
  const items = reg?.items;
  if (harvestTools && items) {
    for (const rawId of Object.keys(harvestTools)) {
      const name = String(items[rawId]?.name ?? '');
      if (name.endsWith('_axe')) return 'mineable/axe';
      if (name.endsWith('_shovel')) return 'mineable/shovel';
      if (name.endsWith('_hoe')) return 'mineable/hoe';
      if (name.endsWith('_pickaxe')) return 'mineable/pickaxe';
    }
  }
  return 'mineable/pickaxe';
}

/**
 * Repairs `minecraft-data` 1.21.x `incorrect_for_*` material corruption where
 * 93 pickaxe blocks (iron/lapis/copper/gold/diamond/redstone/emerald ores,
 * obsidian, ancient_debris, copper blocks, etc.) get `incorrect_for_wooden_tool`
 * as their `material`, which omits stone/iron/diamond/netherite pickaxes and
 * inflates Mineflayer's `digTime()` by 4x-9x (making the bot keep swinging for
 * seconds after the server's breaking crack animation already finished).
 */
export function patchDiggingMaterials(reg: any): { materialsPatched: number; blocksPatched: number } {
  if (!reg || typeof reg !== 'object') return { materialsPatched: 0, blocksPatched: 0 };
  const materials = reg.materials as Record<string, Record<string, number>> | undefined;
  const pickaxeMat = materials?.['mineable/pickaxe'];
  if (!materials || !pickaxeMat || typeof pickaxeMat !== 'object') {
    return { materialsPatched: 0, blocksPatched: 0 };
  }

  let materialsPatched = 0;
  let blocksPatched = 0;

  for (const matKey of Object.keys(materials)) {
    if (!matKey.startsWith('incorrect_for_')) continue;
    const entry = materials[matKey];
    if (!entry || typeof entry !== 'object') continue;
    const pickKeys = Object.keys(pickaxeMat);
    const alreadySynced =
      Object.keys(entry).length === pickKeys.length &&
      pickKeys.every((k) => entry[k] === pickaxeMat[k]);
    if (alreadySynced) continue;
    for (const k of Object.keys(entry)) delete entry[k];
    for (const [k, v] of Object.entries(pickaxeMat)) entry[k] = v;
    materialsPatched++;
  }

  const seen = new Set<any>();
  const patchBlockDef = (def: any): void => {
    if (!def || typeof def !== 'object' || seen.has(def)) return;
    seen.add(def);
    if (typeof def.material === 'string' && def.material.startsWith('incorrect_for_')) {
      const targetMat = inferMineableMaterial(reg, def);
      if (materials[targetMat]) {
        def.material = targetMat;
        blocksPatched++;
      }
    }
  };

  if (Array.isArray(reg.blocksArray)) {
    for (const def of reg.blocksArray) patchBlockDef(def);
  }
  if (reg.blocksByName && typeof reg.blocksByName === 'object') {
    for (const def of Object.values(reg.blocksByName)) patchBlockDef(def);
  }
  if (reg.blocksByStateId && typeof reg.blocksByStateId === 'object') {
    for (const def of Object.values(reg.blocksByStateId)) patchBlockDef(def);
  }

  return { materialsPatched, blocksPatched };
}

/**
 * Wraps `bot.dig` once so that if digging starts during the 1-3 tick airborne
 * window right after stepping/jumping off a ledge (`!onGround && !isInWater`),
 * the bot waits briefly (up to 250ms) to land before Mineflayer snapshots
 * `bot.digTime(block)` with a stale 5x airborne penalty.
 */
export function wrapDigForGroundSettle(
  bot: Bot,
  opts?: { pollMs?: number; maxWaitMs?: number },
): boolean {
  const anyBot = bot as any;
  if (typeof anyBot.dig !== 'function' || anyBot.__mcDigGroundWrapped) return false;
  const pollMs = Math.max(5, Math.floor(opts?.pollMs ?? GROUND_SETTLE_POLL_MS));
  const maxWaitMs = Math.max(pollMs, Math.floor(opts?.maxWaitMs ?? GROUND_SETTLE_MAX_MS));
  const origDig = anyBot.dig.bind(bot);
  anyBot.__mcDigGroundWrapped = true;
  anyBot.dig = async function digWithGroundSettle(
    block: unknown,
    forceLook?: unknown,
    digFace?: unknown,
  ): Promise<unknown> {
    const entity = anyBot.entity;
    if (entity && entity.onGround === false && !entity.isInWater) {
      const deadline = Date.now() + maxWaitMs;
      while (
        Date.now() < deadline &&
        anyBot.entity &&
        anyBot.entity.onGround === false &&
        !anyBot.entity.isInWater
      ) {
        const remaining = deadline - Date.now();
        if (remaining <= 0) break;
        await new Promise((resolve) => setTimeout(resolve, Math.min(pollMs, remaining)));
      }
    }
    return origDig(block, forceLook, digFace);
  };
  return true;
}

export function patchDiggingRegistryAndGroundSettle(
  bot: Bot,
  log?: (message: string, extra?: Record<string, unknown>) => void,
): DiggingPatchReport {
  const botReg = (bot as any).registry;
  const activeReg = getActiveRegistry();
  const r1 = patchDiggingMaterials(botReg);
  const r2 = activeReg && activeReg !== botReg ? patchDiggingMaterials(activeReg) : { materialsPatched: 0, blocksPatched: 0 };
  const materialsPatched = r1.materialsPatched + r2.materialsPatched;
  const blocksPatched = r1.blocksPatched + r2.blocksPatched;
  const digWrapped = wrapDigForGroundSettle(bot);
  if (log && (materialsPatched > 0 || blocksPatched > 0 || digWrapped)) {
    log('digging runtime patched', { materialsPatched, blocksPatched, digWrapped });
  }
  return { materialsPatched, blocksPatched, digWrapped };
}

/**
 * Wraps `bot.pathfinder.goto` once so a `noPath` (empty-path resolve) or
 * rejected `goto` never leaks its stale `stateGoal` onto `bot.pathfinder.goal`.
 * Clears ONLY when `bot.pathfinder.goal === goal` so a successor's newer goal
 * is never disturbed.
 */
export function wrapPathfinderGotoCleanup(bot: Bot): boolean {
  const pf = (bot as any)?.pathfinder;
  if (!pf || typeof pf.goto !== 'function' || pf.__mcGotoCleanupWrapped) return false;
  const origGoto = pf.goto.bind(pf);
  pf.__mcGotoCleanupWrapped = true;
  pf.goto = async function gotoWithGoalCleanup(goal: unknown): Promise<unknown> {
    try {
      return await origGoto(goal);
    } finally {
      if (goal != null && pf.goal === goal) {
        try {
          pf.setGoal?.(null);
        } catch {
          // ignore cleanup errors on disconnect
        }
      }
    }
  };
  return true;
}

export async function loadPlugins(bot: Bot, opts: LoadPluginsOptions): Promise<PluginReport> {
  if (!bot) throw new Error('loadPlugins requires a bot');
  const log = opts.log;
  const modules: PluginModules = { ...realModules(), ...(opts.plugins ?? {}) };

  // Patch digging materials & airborne ground-settle before plugins initialize
  // Movements / tool calculators from `bot.registry`.
  patchDiggingRegistryAndGroundSettle(bot, log);

  loadOne(bot, modules.pathfinder, 'mineflayer-pathfinder');
  wrapPathfinderGotoCleanup(bot);
  loadOne(bot, modules.collectBlock, 'mineflayer-collectblock');
  loadOne(bot, modules.tool, 'mineflayer-tool');
  loadOne(bot, modules.pvp, 'mineflayer-pvp');

  // Snapshot the armor-manager install so only its own listeners are removed.
  const host = bot as unknown as ListenerHost;
  const before = typeof host.listeners === 'function' ? host.listeners('playerCollect') : [];
  loadOne(bot, modules.armorManager, 'mineflayer-armor-manager');
  const after = typeof host.listeners === 'function' ? host.listeners('playerCollect') : [];
  const added = typeof host.removeListener === 'function' ? addedListeners(before, after) : [];
  for (const fn of added) host.removeListener('playerCollect', fn);

  log('plugins loaded', {
    pathfinder: true,
    collectBlock: true,
    tool: true,
    pvp: true,
    armorManager: true,
    armorListenersRemoved: added.length,
    playerCollectListenersBefore: before.length,
    playerCollectListenersAfter: after.length - added.length,
  });
  // This "ok" only states that the replacement exists; auto-eat is NOT loaded.
  log('auto-eat: ok (replacement ready: core equip+consume; auto-eat plugin not loaded)');

  return {
    armorListenersRemoved: added.length,
    autoEat: 'replacement',
    pvp: true,
    pathfinder: true,
    collectBlock: true,
    tool: true,
  };
}
