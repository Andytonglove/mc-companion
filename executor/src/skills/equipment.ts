/**
 * `equip_item` — slot inference, best-armour choice and actual-slot
 * verification (spec 7.7).
 *
 * A resolved `bot.equip` promise is never treated as success: the skill reads
 * the actual slot back and compares type/name/metadata/enchant/damage.
 * Curse-of-binding items are not moved and unreadable enchant data is refused.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import { canonicalItemName, compileParams, paramsSchema, stripNamespace } from './params.js';
import { ensureNotAborted, sleepAbortable, tracked } from './abortable.js';

export type EquipSlot = 'hand' | 'off-hand' | 'head' | 'torso' | 'legs' | 'feet';

export interface EquipItemParams {
  item?: string;
  slot?: EquipSlot;
  mode?: 'best_armor';
}

const SLOTS: EquipSlot[] = ['hand', 'off-hand', 'head', 'torso', 'legs', 'feet'];
const ARMOR_SLOTS: EquipSlot[] = ['head', 'torso', 'legs', 'feet'];
const MATERIAL_ORDER = ['leather', 'golden', 'chainmail', 'iron', 'diamond', 'netherite'];
const BINDING_CURSE = 'binding_curse';

const EQUIP_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    item: { type: 'string', pattern: '^[a-z0-9_]{1,128}$' },
    slot: { type: 'string', enum: SLOTS },
    mode: { type: 'string', enum: ['best_armor'] },
  },
  oneOf: [
    { required: ['item'], not: { required: ['mode'] } },
    { required: ['mode'], not: { required: ['item'] } },
  ],
};

const bindEquipParams = compileParams(EQUIP_SCHEMA);

interface BoundEquip {
  item: string;
  slot: EquipSlot;
}

function armorSlotFor(name: string): EquipSlot | null {
  const bare = stripNamespace(name);
  for (const [suffix, slot] of [
    ['helmet', 'head'],
    ['chestplate', 'torso'],
    ['leggings', 'legs'],
    ['boots', 'feet'],
  ] as const) {
    if (bare.endsWith(`_${suffix}`)) return slot;
  }
  if (bare === 'turtle_helmet') return 'head';
  return null;
}

function inferSlot(name: string): EquipSlot {
  const armor = armorSlotFor(name);
  if (armor) return armor;
  const bare = stripNamespace(name);
  if (bare === 'shield' || bare === 'totem_of_undying') return 'off-hand';
  return 'hand';
}

function inventoryItems(bot: Bot): any[] {
  const inventory = (bot as any).inventory;
  if (!inventory || typeof inventory.items !== 'function') return [];
  try {
    return (inventory.items() ?? []).filter((item: any) => item && typeof item.name === 'string');
  } catch {
    return [];
  }
}

function findItemByName(bot: Bot, name: string): any | null {
  const bare = stripNamespace(name);
  for (const item of inventoryItems(bot)) {
    if (stripNamespace(item.name) === bare) return item;
  }
  return null;
}

function slotIndexForEquipment(slot: EquipSlot): number {
  switch (slot) {
    case 'hand':
      return 0;
    case 'off-hand':
      return 1;
    case 'head':
      return 5;
    case 'torso':
      return 6;
    case 'legs':
      return 7;
    case 'feet':
      return 8;
    default:
      return 0;
  }
}

/**
 * Reads the live slot. Mineflayer stores armour/off-hand in inventory window
 * slots 5..8/45; the fake harness also exposes armour through
 * `entity.equipment`, so both layouts are accepted without inventing data.
 */
export function readSlot(bot: Bot, slot: EquipSlot): any | null {
  const inventory = (bot as any).inventory;
  const slots = Array.isArray(inventory?.slots) ? inventory.slots : [];
  if (slot === 'hand') {
    const quickBar = typeof (bot as any).quickBarSlot === 'number' ? (bot as any).quickBarSlot : 0;
    const fromQuickBar = slots[36 + quickBar] ?? null;
    if (fromQuickBar) return fromQuickBar;
    return (bot as any).heldItem ?? null;
  }
  if (slot === 'off-hand') return slots[45] ?? null;
  const windowSlot = slot === 'head' ? 5 : slot === 'torso' ? 6 : slot === 'legs' ? 7 : 8;
  const fromInventory = slots[windowSlot] ?? null;
  if (fromInventory) return fromInventory;
  const equipment = (bot as any).entity?.equipment;
  if (!Array.isArray(equipment)) return null;
  // Vanilla entity equipment: [hand, offhand, feet, legs, torso, head].
  // The fake harness uses the window indices 5..8 for head..feet.
  const candidates =
    slot === 'head' ? [5] : slot === 'torso' ? [6, 4] : slot === 'legs' ? [7, 3] : [8, 2];
  for (const index of candidates) {
    if (equipment[index]) return equipment[index];
  }
  return null;
}

export function equipmentMap(bot: Bot): Record<EquipSlot, string | null> {
  const out = {} as Record<EquipSlot, string | null>;
  for (const slot of SLOTS) {
    const item = readSlot(bot, slot);
    out[slot] = item && typeof item.name === 'string' ? stripNamespace(item.name) : null;
  }
  return out;
}

interface EnchantRead {
  ok: boolean;
  names: string[];
  reason?: string;
}

function readEnchants(item: any): EnchantRead {
  if (!item) return { ok: true, names: [] };
  try {
    const enchants = item.enchants;
    if (!Array.isArray(enchants)) {
      if (item.nbt == null) return { ok: true, names: [] };
      return { ok: false, names: [], reason: 'unreadable_enchantments' };
    }
    const names: string[] = [];
    for (const enchant of enchants) {
      if (enchant && typeof enchant.name === 'string' && enchant.name.length > 0) {
        names.push(stripNamespace(enchant.name));
      } else if (enchant && typeof enchant.name !== 'string') {
        // A parseable entry with no name is not trustworthy.
        return { ok: false, names: [], reason: 'unreadable_enchantments' };
      }
    }
    return { ok: true, names };
  } catch {
    return { ok: false, names: [], reason: 'unreadable_enchantments' };
  }
}

function curseCheck(item: any): { ok: true } | { ok: false; reason: string } {
  const enchants = readEnchants(item);
  if (!enchants.ok) return { ok: false, reason: enchants.reason ?? 'unreadable_enchantments' };
  if (enchants.names.includes(BINDING_CURSE) || enchants.names.includes('curse_of_binding')) {
    return { ok: false, reason: 'curse_of_binding' };
  }
  return { ok: true };
}

function sameItem(actual: any, expected: any): boolean {
  if (!actual || !expected) return false;
  if (typeof actual.name !== 'string' || typeof expected.name !== 'string') return false;
  if (stripNamespace(actual.name) !== stripNamespace(expected.name)) return false;
  if (typeof actual.type === 'number' && typeof expected.type === 'number' && actual.type !== expected.type) {
    return false;
  }
  if (
    typeof actual.metadata === 'number' &&
    typeof expected.metadata === 'number' &&
    actual.metadata !== expected.metadata
  ) {
    return false;
  }
  const actualEnchants = readEnchants(actual);
  const expectedEnchants = readEnchants(expected);
  if (!actualEnchants.ok || !expectedEnchants.ok) return false;
  const normalize = (names: string[]): string => [...names].sort().join(',');
  if (normalize(actualEnchants.names) !== normalize(expectedEnchants.names)) return false;
  const actualDamage = (actual as any).durabilityUsed ?? (actual as any).damage;
  const expectedDamage = (expected as any).durabilityUsed ?? (expected as any).damage;
  if (typeof actualDamage === 'number' && typeof expectedDamage === 'number' && actualDamage !== expectedDamage) {
    return false;
  }
  return true;
}

function materialRank(name: string): number {
  const bare = stripNamespace(name);
  const prefix = MATERIAL_ORDER.find((material) => bare.startsWith(`${material}_`));
  return prefix ? MATERIAL_ORDER.indexOf(prefix) + 1 : 0;
}

function armorScore(name: string): number {
  if (stripNamespace(name) === 'turtle_helmet') return 3.5; // scored separately
  return materialRank(name);
}

function bestArmorInInventory(bot: Bot): Map<EquipSlot, any> {
  const best = new Map<EquipSlot, any>();
  for (const item of inventoryItems(bot)) {
    const slot = armorSlotFor(item.name);
    if (!slot) continue;
    const current = best.get(slot);
    if (!current || armorScore(item.name) > armorScore(current.name)) {
      best.set(slot, item);
    }
  }
  return best;
}

async function waitForSlot(
  bot: Bot,
  slot: EquipSlot,
  expected: any,
  signal: AbortSignal,
  timeoutMs = 1500,
): Promise<any | null> {
  const deadline = Date.now() + timeoutMs;
  let current = readSlot(bot, slot);
  while (!sameItem(current, expected) && Date.now() < deadline) {
    if (signal.aborted) break;
    try {
      await sleepAbortable(25, signal);
    } catch {
      break;
    }
    current = readSlot(bot, slot);
  }
  return current;
}

function slotItemName(slot: EquipSlot): string {
  return slot === 'off-hand' ? 'off-hand' : slot;
}

/** Mineflayer calls the off-hand destination `off-hand`. */
function destinationFor(slot: EquipSlot): string {
  return slot;
}

async function equipAndVerify(
  ctx: SkillContext,
  signal: AbortSignal,
  item: any,
  slot: EquipSlot,
): Promise<SkillRunResult> {
  const bot = ctx.bot;
  ensureNotAborted(signal);
  try {
    await tracked(ctx, 'equip', Promise.resolve((bot as any).equip(item, destinationFor(slot))));
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      reason: `equip_failed:${message}`,
      effectState: 'known',
      retrySafe: true,
      data: { kind: 'equipped', item: stripNamespace(item.name), slot, equipment: equipmentMap(bot) },
    };
  }
  const actual = await waitForSlot(bot, slot, item, signal);
  if (!sameItem(actual, item)) {
    return {
      ok: false,
      reason: 'equip_not_verified',
      effectState: 'unknown',
      retrySafe: false,
      data: {
        kind: 'equipped',
        item: stripNamespace(item.name),
        slot,
        actual: actual && typeof actual.name === 'string' ? stripNamespace(actual.name) : null,
        equipment: equipmentMap(bot),
      },
    };
  }
  return {
    ok: true,
    effectState: 'known',
    retrySafe: false,
    data: {
      kind: 'equipped',
      item: stripNamespace(item.name),
      slot,
      equipment: equipmentMap(bot),
    },
  };
}

function parseEquipParams(
  raw: unknown,
): { ok: true; mode: 'item'; item: string; slot: EquipSlot } | { ok: true; mode: 'best_armor' } | { ok: false; reasons: string[] } {
  const bound = bindEquipParams(raw ?? {});
  if (!bound.ok) return { ok: false, reasons: bound.reasons };
  const value = bound.value as { item?: unknown; slot?: unknown; mode?: unknown };
  if (value.mode === 'best_armor') {
    if (value.item !== undefined) return { ok: false, reasons: ['item and mode are mutually exclusive'] };
    if (value.slot !== undefined) return { ok: false, reasons: ['slot cannot be combined with mode'] };
    return { ok: true, mode: 'best_armor' };
  }
  if (typeof value.item !== 'string') return { ok: false, reasons: ['item or mode is required'] };
  const item = canonicalItemName(value.item);
  if (!item) return { ok: false, reasons: [`unknown item: ${value.item}`] };
  const providedSlot =
    typeof value.slot === 'string' && (SLOTS as readonly string[]).includes(value.slot)
      ? (value.slot as EquipSlot)
      : null;
  const armorSlot = armorSlotFor(item);
  const slot = providedSlot ?? inferSlot(item);
  if (armorSlot && slot !== armorSlot) {
    return { ok: false, reasons: [`${item} must be equipped in ${armorSlot}, not ${slot}`] };
  }
  if (!armorSlot && ARMOR_SLOTS.includes(slot)) {
    return { ok: false, reasons: [`${item} is not armour and cannot go in ${slot}`] };
  }
  return { ok: true, mode: 'item', item, slot };
}

export const equipItemSkill: SkillDefinition<EquipItemParams> = {
  id: 'equip_item',
  title: 'Equip item',
  description:
    'Equips one item (slot inferred when omitted) or the best armour pieces from the inventory. ' +
    'Curse-of-binding items are not moved and the actual slot is read back before success.',
  paramsSchema: EQUIP_SCHEMA,
  estimatedMs: 1500,
  interruptible: true,
  maxRuntimeMs: 30000,
  cleanupMs: 6000,
  preconditions(ctx: SkillContext, params?: Partial<EquipItemParams>) {
    const parsed = parseEquipParams(params ?? {});
    if (!parsed.ok) return { ok: false, reasons: parsed.reasons };
    if (parsed.mode === 'best_armor') {
      const best = bestArmorInInventory(ctx.bot);
      const equipped = equipmentMap(ctx.bot);
      const anyEquipped = ARMOR_SLOTS.some((slot) => equipped[slot] != null);
      if (best.size === 0 && !anyEquipped) {
        return { ok: false, reasons: ['no armour pieces in the inventory'] };
      }
      return { ok: true, reasons: [] };
    }
    const current = readSlot(ctx.bot, parsed.slot);
    if (current && typeof current.name === 'string' && stripNamespace(current.name) === parsed.item) {
      return { ok: true, reasons: [] };
    }
    const item = findItemByName(ctx.bot, parsed.item);
    if (!item) return { ok: false, reasons: [`${parsed.item} is not in the inventory`] };
    const curse = curseCheck(item);
    if (!curse.ok) return { ok: false, reasons: [curse.reason] };
    return { ok: true, reasons: [] };
  },
  async run(ctx: SkillContext, params: EquipItemParams, signal: AbortSignal): Promise<SkillRunResult> {
    const bot = ctx.bot;
    const parsed = parseEquipParams(params);
    if (!parsed.ok) {
      return {
        ok: false,
        reason: parsed.reasons.join('; '),
        effectState: 'known',
        retrySafe: true,
        data: { kind: 'equipped', item: null, slot: null, equipment: equipmentMap(bot) },
      };
    }
    ensureNotAborted(signal);

    if (parsed.mode === 'best_armor') {
      const best = bestArmorInInventory(bot);
      if (best.size === 0) {
        const equipped = equipmentMap(bot);
        if (ARMOR_SLOTS.every((slot) => equipped[slot] == null)) {
          return {
            ok: false,
            reason: 'no_armour_available',
            effectState: 'known',
            retrySafe: true,
            data: { kind: 'equipped', item: null, slot: null, equipment: equipped },
          };
        }
        return {
          ok: true,
          effectState: 'known',
          retrySafe: true,
          data: { kind: 'equipped', mode: 'best_armor', item: null, slot: null, equipment: equipped },
        };
      }
      let lastEquipped: { item: string; slot: EquipSlot } | null = null;
      let bestPiece: { name: string; slot: EquipSlot; score: number } | null = null;
      let changed = false;
      for (const slot of ARMOR_SLOTS) {
        const candidate = best.get(slot);
        const current = readSlot(bot, slot);
        for (const piece of [candidate, current]) {
          if (!piece || typeof piece.name !== 'string') continue;
          const score = armorScore(piece.name);
          if (!bestPiece || score > bestPiece.score) {
            bestPiece = { name: stripNamespace(piece.name), slot, score };
          }
        }
        if (!candidate) continue;
        const currentName = current && typeof current.name === 'string' ? stripNamespace(current.name) : null;
        const candidateName = stripNamespace(candidate.name);
        if (currentName === candidateName) continue;
        // Never downgrade an already-equipped piece: best_armor chooses the
        // best available from the inventory, not a replacement for its own sake.
        if (current && armorScore(candidateName) <= armorScore(currentName ?? '')) continue;
        if (current) {
          const existingCurse = curseCheck(current);
          if (!existingCurse.ok) {
            return {
              ok: false,
              reason: `${existingCurse.reason}:${slot}`,
              effectState: 'known',
              retrySafe: true,
              data: { kind: 'equipped', item: null, slot, equipment: equipmentMap(bot) },
            };
          }
        }
        const curse = curseCheck(candidate);
        if (!curse.ok) {
          return {
            ok: false,
            reason: `${curse.reason}:${slot}`,
            effectState: 'known',
            retrySafe: true,
            data: { kind: 'equipped', item: null, slot, equipment: equipmentMap(bot) },
          };
        }
        const result = await equipAndVerify(ctx, signal, candidate, slot);
        if (!result.ok) return result;
        changed = true;
        lastEquipped = { item: candidateName, slot };
      }
      const data = {
        kind: 'equipped',
        mode: 'best_armor',
        item: bestPiece?.name ?? lastEquipped?.item ?? null,
        slot: bestPiece?.slot ?? lastEquipped?.slot ?? null,
        equipment: equipmentMap(bot),
      };
      return { ok: true, effectState: 'known', retrySafe: !changed, data };
    }

    const target = parsed.mode === 'item' ? parsed : null;
    if (!target) {
      return {
        ok: false,
        reason: 'invalid_equip_params',
        effectState: 'known',
        retrySafe: true,
        data: { kind: 'equipped', item: null, slot: null, equipment: equipmentMap(bot) },
      };
    }
    const slot = target.slot;
    const current = readSlot(bot, slot);
    if (current && typeof current.name === 'string' && stripNamespace(current.name) === target.item) {
      return {
        ok: true,
        effectState: 'known',
        retrySafe: true,
        data: {
          kind: 'equipped',
          item: target.item,
          slot,
          equipment: equipmentMap(bot),
          alreadyEquipped: true,
        },
      };
    }
    const item = findItemByName(bot, target.item);
    if (!item) {
      return {
        ok: false,
        reason: `missing_item:${target.item}`,
        effectState: 'known',
        retrySafe: true,
        data: { kind: 'equipped', item: target.item, slot, equipment: equipmentMap(bot) },
      };
    }
    const candidateCurse = curseCheck(item);
    if (!candidateCurse.ok) {
      return {
        ok: false,
        reason: candidateCurse.reason,
        effectState: 'known',
        retrySafe: true,
        data: { kind: 'equipped', item: target.item, slot, equipment: equipmentMap(bot) },
      };
    }
    if (current) {
      const existingCurse = curseCheck(current);
      if (!existingCurse.ok) {
        return {
          ok: false,
          reason: `${existingCurse.reason}:${slotItemName(slot)}`,
          effectState: 'known',
          retrySafe: true,
          data: { kind: 'equipped', item: target.item, slot, equipment: equipmentMap(bot) },
        };
      }
    }
    return equipAndVerify(ctx, signal, item, slot);
  },
  cancel(ctx: SkillContext, _params: EquipItemParams, reason: string) {
    // A native equip must never be killed mid-flight; run() awaits it and the
    // scheduler waits for the tracked promise before the terminal write.
    ctx.log('equip_item_cancel_requested', { reason });
  },
};

/** Exported for tests: slot inference and armour scoring. */
export const __test = {
  inferSlot,
  armorSlotFor,
  armorScore,
  readEnchants,
  sameItem,
  slotIndexForEquipment,
};
