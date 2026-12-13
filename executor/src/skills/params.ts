/**
 * Shared parameter and registry helpers for the thirteen skills.
 *
 * Rules pinned by AGENT_REPRODUCTION_SPEC.md section 7.1:
 *  - item selectors are bare `[a-z0-9_]{1,128}` names, never namespaced;
 *  - `wood`/`logs` is the log group and must NOT match planks;
 *  - specific wood types stay exact; `planks` is the plank group;
 *  - block names must exist in the live 1.21.6 registry;
 *  - params schemas reject additional properties and defaults are applied to a
 *    copy, never to the caller's object.
 */
import { Ajv2020 } from 'ajv/dist/2020.js';
import type { ErrorObject, ValidateFunction } from 'ajv';
import minecraftData from 'minecraft-data';

export const DEFAULT_MC_VERSION = '1.21.6';
export const SUPPORTED_MC_VERSIONS = ['1.21.6', '1.21.8', '1.21.9', '1.21.11', '26.1'] as const;

export function resolveConfiguredMcVersion(raw?: string): string {
  const candidate = typeof raw === 'string' ? raw.trim() : '';
  if (!candidate) return DEFAULT_MC_VERSION;
  const loaded = minecraftData(candidate);
  if (!loaded) {
    throw new Error(
      `unsupported MC_VERSION ${JSON.stringify(candidate)} (examples: ${SUPPORTED_MC_VERSIONS.join(', ')})`,
    );
  }
  return candidate;
}

let activeVersion: string = (() => {
  const candidate = (process.env.MC_VERSION ?? '').trim();
  if (candidate && minecraftData(candidate)) return candidate;
  return DEFAULT_MC_VERSION;
})();

let activeRegistry: any = minecraftData(activeVersion) ?? minecraftData(DEFAULT_MC_VERSION);

export let MC_VERSION: string = activeVersion;

export function getActiveMcVersion(): string {
  return activeVersion;
}

export function getActiveRegistry(): any {
  return activeRegistry;
}

/**
 * Live proxy over the currently active `minecraft-data` registry so callers
 * importing `{ registry }` automatically reflect runtime version switches
 * (via `MC_VERSION` or server-negotiated `bot.version` on spawn).
 */
export const registry: any = new Proxy(
  {},
  {
    get(_target, prop) {
      return activeRegistry?.[prop as any];
    },
    set(_target, prop, value) {
      if (activeRegistry) activeRegistry[prop as any] = value;
      return true;
    },
    has(_target, prop) {
      return activeRegistry != null && prop in activeRegistry;
    },
    ownKeys() {
      return activeRegistry ? Reflect.ownKeys(activeRegistry) : [];
    },
    getOwnPropertyDescriptor(_target, prop) {
      return activeRegistry ? Reflect.getOwnPropertyDescriptor(activeRegistry, prop) : undefined;
    },
  },
);

export const ITEM_SELECTOR = /^[a-z0-9_]{1,128}$/;

export function isItemSelector(value: unknown): value is string {
  return typeof value === 'string' && ITEM_SELECTOR.test(value);
}

export function stripNamespace(name: string): string {
  return name.startsWith('minecraft:') ? name.slice('minecraft:'.length) : name;
}

/** Returns the bare block name when it exists in the active MC registry, else null. */
export function canonicalBlockName(name: unknown): string | null {
  if (typeof name !== 'string') return null;
  const bare = stripNamespace(name.trim());
  if (!ITEM_SELECTOR.test(bare)) return null;
  return activeRegistry.blocksByName[bare] ? bare : null;
}

/** Returns the bare item name when it exists in the active MC registry, else null. */
export function canonicalItemName(name: unknown): string | null {
  if (typeof name !== 'string') return null;
  const bare = stripNamespace(name.trim());
  if (!ITEM_SELECTOR.test(bare)) return null;
  return activeRegistry.itemsByName[bare] ? bare : null;
}

/** Wood types used by the finite recipe whitelist (spec 7.4). */
export const WOOD_TYPES = [
  'oak',
  'spruce',
  'birch',
  'jungle',
  'acacia',
  'dark_oak',
  'mangrove',
  'cherry',
  'pale_oak',
  'crimson',
  'warped',
  'bamboo',
] as const;

export type WoodType = (typeof WOOD_TYPES)[number];

const MATERIALS = ['wooden', 'stone', 'copper', 'iron', 'diamond'] as const;
const ARMOR_MATERIALS = ['leather', 'copper', 'golden', 'chainmail', 'iron', 'diamond', 'netherite'] as const;

function buildItemGroups(reg: any): Record<string, string[]> {
  const itemsByName = reg?.itemsByName ?? {};
  const toolGroup = (suffix: string): string[] =>
    MATERIALS.map((m) => `${m}_${suffix}`).filter((n) => itemsByName[n] != null);
  const logItems = WOOD_TYPES.flatMap((w) => [`${w}_log`, `${w}_wood`]).filter((n) => itemsByName[n] != null);
  const plankItems = WOOD_TYPES.map((w) => `${w}_planks`).filter((n) => itemsByName[n] != null);
  return {
    wood: logItems,
    logs: logItems,
    planks: plankItems,
    swords: toolGroup('sword'),
    pickaxes: toolGroup('pickaxe'),
    axes: toolGroup('axe'),
    shovels: toolGroup('shovel'),
    hoes: toolGroup('hoe'),
    armor: ARMOR_MATERIALS.flatMap((m) =>
      ['helmet', 'chestplate', 'leggings', 'boots'].map((p) => `${m}_${p}`),
    ).filter((n) => itemsByName[n] != null),
    food: Object.keys(reg?.foodsByName ?? {}),
  };
}

/**
 * Finite groups accepted by item selectors. `wood` and `logs` alias the log
 * group; planks are a separate group and never match a log request.
 */
export const ITEM_GROUPS: Record<string, string[]> = buildItemGroups(activeRegistry);

export const GROUP_NAMES: string[] = Object.keys(ITEM_GROUPS);

/**
 * Switches the active Minecraft version & registry (e.g. after Mineflayer
 * negotiates `bot.version` on spawn) and refreshes `ITEM_GROUPS` in place.
 */
export function setActiveMcVersion(
  version: string,
  liveRegistry?: any,
): { version: string; registry: any } {
  const trimmed = typeof version === 'string' ? version.trim() : '';
  const loaded = liveRegistry ?? (trimmed ? minecraftData(trimmed) : null);
  if (!loaded) {
    throw new Error(
      `unsupported Minecraft version ${JSON.stringify(version)} (examples: ${SUPPORTED_MC_VERSIONS.join(', ')})`,
    );
  }
  activeVersion = trimmed || DEFAULT_MC_VERSION;
  MC_VERSION = activeVersion;
  activeRegistry = loaded;
  const refreshed = buildItemGroups(activeRegistry);
  for (const key of Object.keys(ITEM_GROUPS)) {
    if (!(key in refreshed)) delete ITEM_GROUPS[key];
  }
  for (const [key, list] of Object.entries(refreshed)) {
    ITEM_GROUPS[key] = list;
  }
  GROUP_NAMES.length = 0;
  GROUP_NAMES.push(...Object.keys(ITEM_GROUPS));
  return { version: activeVersion, registry: activeRegistry };
}

/**
 * Expands a selector to concrete item names. Unknown names and unknown groups
 * expand to an empty list (the caller must reject, not silently substitute).
 */
export function expandItemSelector(selector: string): string[] {
  const bare = stripNamespace(selector);
  if (ITEM_GROUPS[bare]) return [...ITEM_GROUPS[bare]];
  if (registry.itemsByName[bare]) return [bare];
  return [];
}

/** True when the selector names a finite group rather than one concrete item. */
export function isItemGroup(selector: string): boolean {
  return Object.prototype.hasOwnProperty.call(ITEM_GROUPS, stripNamespace(selector));
}

export const MAX_STACK_DEFAULT = 64;

export function maxStackFor(itemName: string): number {
  const def = registry.itemsByName[stripNamespace(itemName)];
  return def?.stackSize ?? MAX_STACK_DEFAULT;
}

export interface DropExpectation {
  name: string;
  count: number;
}

/**
 * Expected vanilla drops for a block (no Silk Touch, no Fortune bonus). A
 * Fortune extra is an item increment only; block counts are not multiplied by
 * callers relying on this table.
 */
export function expectedDrops(blockName: string): DropExpectation[] {
  const bare = stripNamespace(blockName);
  const def = registry.blocksByName[bare];
  if (!def) return [];
  const drops: unknown[] | undefined = def.drops;
  if (!drops || drops.length === 0) return [];
  const out: DropExpectation[] = [];
  for (const entry of drops.slice(0, 4)) {
    let itemId: number | null = null;
    let count = 1;
    if (typeof entry === 'number') itemId = entry;
    else if (entry && typeof entry === 'object') {
      const dropAny = entry as { drop?: unknown; minCount?: unknown; maxCount?: unknown };
      if (typeof dropAny.drop === 'number') itemId = dropAny.drop;
      if (typeof dropAny.minCount === 'number') count = dropAny.minCount;
    }
    if (itemId == null) continue;
    const item = registry.items[itemId];
    if (!item) continue;
    out.push({ name: item.name, count });
  }
  return out;
}

export function blockHarvestTools(blockName: string): number[] {
  const def = registry.blocksByName[stripNamespace(blockName)];
  if (!def || !def.harvestTools) return [];
  return Object.keys(def.harvestTools).map((k) => Number(k));
}

export function canHarvestWith(blockName: string, itemName: string): boolean {
  const block = registry.blocksByName[stripNamespace(blockName)];
  const item = registry.itemsByName[stripNamespace(itemName)];
  if (!block || !item) return false;
  if (!block.harvestTools) return true;
  return block.harvestTools[item.id] === true;
}

export function blockHardness(blockName: string): number {
  return registry.blocksByName[stripNamespace(blockName)]?.hardness ?? -1;
}

export function isBlockRegistered(name: string): boolean {
  return registry.blocksByName[stripNamespace(name)] != null;
}

export function isItemRegistered(name: string): boolean {
  return registry.itemsByName[stripNamespace(name)] != null;
}

export function isHostileName(name: string): boolean {
  const def = registry.entitiesByName[stripNamespace(name)];
  return def?.type === 'hostile' || def?.category === 'Hostile mobs';
}

// ---------------------------------------------------------------------------
// Ajv helpers
// ---------------------------------------------------------------------------

const ajv = new Ajv2020({
  allErrors: true,
  useDefaults: true,
  strict: false,
  allowUnionTypes: true,
});

const compiled = new Map<string, ValidateFunction>();

function compile(schema: Record<string, unknown>): ValidateFunction {
  const cacheKey = JSON.stringify(schema);
  const cached = compiled.get(cacheKey);
  if (cached) return cached;
  const validator = ajv.compile(schema);
  compiled.set(cacheKey, validator);
  return validator;
}

function formatErrors(errors: ErrorObject[] | null | undefined): string[] {
  if (!errors) return ['invalid params'];
  return errors.slice(0, 8).map((e) => {
    const where = e.instancePath === '' ? '(root)' : e.instancePath;
    return `${where} ${e.message ?? 'invalid'}`.trim();
  });
}

/** Deep copy that preserves JSON value semantics (no class instances). */
export function cloneParams<T>(value: T): T {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.map((v) => cloneParams(v)) as unknown as T;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = cloneParams(v);
  return out as T;
}

/**
 * Validates raw params against a skill schema. Defaults are applied to a copy;
 * useDefaults inside Ajv mutates the object it is given, so callers always get
 * a fresh bound object.
 */
export function compileParams(
  schema: Record<string, unknown>,
): (raw: unknown) => { ok: true; value: Record<string, unknown> } | { ok: false; reasons: string[] } {
  const validator = compile(schema);
  return (raw: unknown) => {
    if (raw == null) raw = {};
    if (typeof raw !== 'object' || Array.isArray(raw)) {
      return { ok: false, reasons: ['params must be an object'] };
    }
    const copy = cloneParams(raw as Record<string, unknown>);
    if (!validator(copy)) return { ok: false, reasons: formatErrors(validator.errors) };
    return { ok: true, value: copy };
  };
}

/** Applies schema defaults to a copy of `raw` without requiring validity. */
export function bindDefaults(
  schema: Record<string, unknown>,
  raw: Record<string, unknown>,
): Record<string, unknown> {
  const copy = cloneParams(raw ?? {});
  try {
    compile(schema)(copy);
  } catch {
    // A schema that fails to compile must not crash the caller; the caller's
    // own validation reports the real problem.
  }
  return copy;
}

export function intInRange(
  value: unknown,
  min: number,
  max: number,
  label: string,
): { ok: true; value: number } | { ok: false; reason: string } {
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    return { ok: false, reason: `${label} must be an integer` };
  }
  if (value < min || value > max) {
    return { ok: false, reason: `${label} must be in ${min}..${max}` };
  }
  return { ok: true, value };
}

/**
 * Standard schema fragment for an integer parameter with a default. Skills use
 * it to keep their params schemas consistent.
 */
export function integerSchema(min: number, max: number, def?: number): Record<string, unknown> {
  const schema: Record<string, unknown> = { type: 'integer', minimum: min, maximum: max };
  if (def != null) schema.default = def;
  return schema;
}

export function paramsSchema(properties: Record<string, unknown>, required: string[] = []): Record<string, unknown> {
  return {
    type: 'object',
    additionalProperties: false,
    ...(required.length > 0 ? { required } : {}),
    properties,
  };
}
