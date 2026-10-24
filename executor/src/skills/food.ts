/**
 * Food lookup and the core eat implementation used by reflexes (spec 5.1/7.1).
 *
 * auto-eat is deliberately not loaded (spec 5.2); eating is implemented with the
 * core equip + consume packets, both wrapped in `tracked`. The helper must stay
 * quick and safe when no food exists: it never throws for "no food", and every
 * confirmation comes from re-read state rather than the native promise alone.
 */
import type { Bot } from 'mineflayer';
import type { Item } from 'prismarine-item';
import type { SkillContext } from '../core/types.js';
import { AbortError, ensureNotAborted, isAbortError, tracked } from './abortable.js';
import { registry, stripNamespace } from './params.js';
import { countItems } from './inventory.js';

interface FoodDefinition {
  foodPoints?: number;
  saturation?: number;
}

function foodDefinition(itemName: string): FoodDefinition | null {
  const table = (registry as { foodsByName?: Record<string, FoodDefinition | undefined> }).foodsByName;
  if (!table) return null;
  return table[stripNamespace(itemName)] ?? null;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Best edible stack in the own inventory, by hunger points (saturation breaks
 * ties), or null when the bot carries no food. Never throws.
 */
export function findFood(bot: Bot): Item | null {
  let best: { item: Item; food: number; saturation: number } | null = null;
  let items: Item[] = [];
  try {
    items = bot.inventory.items();
  } catch {
    return null;
  }
  for (const item of Array.isArray(items) ? items : []) {
    if (!item) continue;
    const def = foodDefinition(item.name);
    if (!def || typeof def.foodPoints !== 'number' || def.foodPoints <= 0) continue;
    const saturation = typeof def.saturation === 'number' ? def.saturation : 0;
    if (
      !best ||
      def.foodPoints > best.food ||
      (def.foodPoints === best.food && saturation > best.saturation)
    ) {
      best = { item, food: def.foodPoints, saturation };
    }
  }
  return best?.item ?? null;
}

/**
 * Equip and consume the best available food. Returns `{ok:false}` (never
 * throws) for no food / not hungry / failed equip or consume; throws
 * {@link AbortError} only when the task is cancelled before an irreversible
 * consume packet could have been sent.
 */
export async function eatIfPossible(
  ctx: SkillContext,
  signal: AbortSignal,
): Promise<{ ok: boolean; reason?: string }> {
  ensureNotAborted(signal);
  const bot = ctx.bot;
  const beforeFood = typeof bot.food === 'number' ? bot.food : 0;
  if (beforeFood >= 20) return { ok: false, reason: 'not_hungry' };
  const food = findFood(bot);
  if (!food) return { ok: false, reason: 'no_food' };
  const name = stripNamespace(food.name);
  ensureNotAborted(signal);
  try {
    await tracked(ctx, 'equip', bot.equip(food, 'hand'));
  } catch (error) {
    if (isAbortError(error) || signal.aborted) {
      throw error instanceof AbortError ? error : new AbortError('aborted while equipping food');
    }
    return { ok: false, reason: `equip_failed: ${messageOf(error)}` };
  }
  ensureNotAborted(signal);
  const countAfterEquip = countItems(bot, [name]);
  try {
    await tracked(ctx, 'consume', bot.consume());
  } catch (error) {
    if (isAbortError(error) || signal.aborted) {
      // The consume packet may already have been sent; report the observed
      // state instead of pretending it did not happen.
      const afterFood = typeof bot.food === 'number' ? bot.food : beforeFood;
      if (afterFood > beforeFood) return { ok: true };
      throw error instanceof AbortError ? error : new AbortError('aborted while eating');
    }
    return { ok: false, reason: `consume_failed: ${messageOf(error)}` };
  }
  const afterFood = typeof bot.food === 'number' ? bot.food : beforeFood;
  const countAfter = countItems(bot, [name]);
  if (afterFood > beforeFood || countAfter < countAfterEquip) return { ok: true };
  return { ok: false, reason: 'not_confirmed: food level unchanged and no item consumed' };
}
