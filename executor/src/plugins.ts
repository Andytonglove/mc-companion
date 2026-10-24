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

export async function loadPlugins(bot: Bot, opts: LoadPluginsOptions): Promise<PluginReport> {
  if (!bot) throw new Error('loadPlugins requires a bot');
  const log = opts.log;
  const modules: PluginModules = { ...realModules(), ...(opts.plugins ?? {}) };

  loadOne(bot, modules.pathfinder, 'mineflayer-pathfinder');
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
