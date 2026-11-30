/**
 * `attack_mob` — bounded, owner-local PvP (spec 7.6).
 *
 * Targets are limited to the finite hostile whitelist, the search is anchored
 * at the start position and every exit stops mineflayer-pvp. A kill is only
 * counted when the same entity emits `entityDead` after this skill attacked it;
 * `entityGone`, another mob's death or an unrelated death never count.
 */
import type { Bot } from 'mineflayer';
import type { SkillContext, SkillDefinition, SkillRunResult } from '../core/types.js';
import {
  canonicalItemName,
  compileParams,
  integerSchema,
  paramsSchema,
  stripNamespace,
} from './params.js';
import { AbortError, ensureNotAborted, sleepAbortable, tracked } from './abortable.js';
import { canCraftWoodenGear, ensureWoodenGear } from './newgear.js';
import { pathfinderGoals, unequipMismatchedHand } from './miningSupport.js';
import {
  applyNvnCombatAction,
  buildLiveNvnPayload,
  clearNvnCombatControls,
  createNvnCombatBodyState,
  equipOffhandShieldIfAvailable,
} from '../rl/nvnPolicyCombat.js';

export interface AttackMobParams {
  target: string;
  count: number;
  radius: number;
  weapon?: string;
}

export const HOSTILE_WHITELIST = [
  'blaze',
  'bogged',
  'breeze',
  'cave_spider',
  'creeper',
  'drowned',
  'elder_guardian',
  'ender_dragon',
  'endermite',
  'evoker',
  'ghast',
  'guardian',
  'hoglin',
  'husk',
  'magma_cube',
  'phantom',
  'piglin_brute',
  'pillager',
  'ravager',
  'shulker',
  'silverfish',
  'skeleton',
  'slime',
  'spider',
  'stray',
  'vex',
  'vindicator',
  'warden',
  'witch',
  'wither',
  'wither_skeleton',
  'zoglin',
  'zombie',
  'zombie_villager',
] as const;

/** Passive livestock that may ONLY be hunted when explicitly named by the player. */
export const LIVESTOCK_WHITELIST = ['chicken', 'cow', 'pig', 'sheep', 'rabbit'] as const;

const HOSTILE = new Set<string>(HOSTILE_WHITELIST);
const LIVESTOCK = new Set<string>(LIVESTOCK_WHITELIST);
const MATERIAL_ORDER = ['netherite', 'diamond', 'iron', 'stone', 'golden', 'wooden'];

const ATTACK_SCHEMA = paramsSchema(
  {
    target: { type: 'string', enum: ['hostile', ...HOSTILE_WHITELIST, ...LIVESTOCK_WHITELIST], default: 'hostile' },
    count: integerSchema(1, 8, 1),
    radius: integerSchema(4, 32, 16),
    weapon: { type: 'string', pattern: '^[a-z0-9_]{1,128}$' },
  },
  [],
);

const bindAttackParams = compileParams(ATTACK_SCHEMA);

interface BoundAttack {
  target: string;
  count: number;
  radius: number;
  weapon: string | null;
}

interface WeaponHit {
  name: string;
  item: any;
  score: number;
}

function isWeaponName(name: string): boolean {
  const bare = stripNamespace(name);
  return bare.endsWith('_sword') || bare.endsWith('_axe');
}

function weaponScore(name: string): number {
  const bare = stripNamespace(name);
  const material = MATERIAL_ORDER.findIndex((candidate) => bare.startsWith(`${candidate}_`));
  const materialScore = material < 0 ? 0 : MATERIAL_ORDER.length - material;
  const kindBonus = bare.endsWith('_sword') ? 2 : 1;
  return materialScore * 10 + kindBonus;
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

function findWeapons(bot: Bot): WeaponHit[] {
  const out: WeaponHit[] = [];
  for (const item of inventoryItems(bot)) {
    const name = stripNamespace(item.name);
    if (!isWeaponName(name)) continue;
    out.push({ name, item, score: weaponScore(name) });
  }
  const held = (bot as any).heldItem;
  if (held && typeof held.name === 'string' && isWeaponName(held.name)) {
    const name = stripNamespace(held.name);
    if (!out.some((hit) => hit.name === name)) out.push({ name, item: held, score: weaponScore(name) });
  }
  return out.sort((a, b) => b.score - a.score);
}

function findWeaponByName(bot: Bot, name: string): WeaponHit | null {
  const bare = stripNamespace(name);
  const held = (bot as any).heldItem;
  if (held && typeof held.name === 'string' && stripNamespace(held.name) === bare) {
    return { name: bare, item: held, score: weaponScore(bare) };
  }
  for (const hit of findWeapons(bot)) {
    if (hit.name === bare) return hit;
  }
  return null;
}

function parseAttackParams(
  raw: unknown,
): { ok: true; value: BoundAttack } | { ok: false; reasons: string[] } {
  const bound = bindAttackParams(raw ?? {});
  if (!bound.ok) return { ok: false, reasons: bound.reasons };
  const target = typeof bound.value.target === 'string' ? bound.value.target : 'hostile';
  const targetName = stripNamespace(target);
  if (targetName !== 'hostile' && !HOSTILE.has(targetName) && !LIVESTOCK.has(targetName)) {
    return { ok: false, reasons: [`target is not in the hostile whitelist: ${targetName}`] };
  }
  const count = typeof bound.value.count === 'number' ? bound.value.count : 1;
  if (!Number.isInteger(count) || count < 1 || count > 8) {
    return { ok: false, reasons: ['count must be an integer in 1..8'] };
  }
  const radius = typeof bound.value.radius === 'number' ? bound.value.radius : 16;
  if (!Number.isInteger(radius) || radius < 4 || radius > 32) {
    return { ok: false, reasons: ['radius must be an integer in 4..32'] };
  }
  let weapon: string | null = null;
  if (bound.value.weapon !== undefined) {
    const canonical = canonicalItemName(bound.value.weapon);
    if (!canonical) return { ok: false, reasons: [`unknown weapon: ${String(bound.value.weapon)}`] };
    if (!isWeaponName(canonical)) return { ok: false, reasons: [`weapon must be a sword or axe: ${canonical}`] };
    weapon = canonical;
  }
  return { ok: true, value: { target: targetName, count, radius, weapon } };
}

function hostEntity(bot: Bot, hostPlayer: string): any | null {
  return (bot as any).players?.[hostPlayer]?.entity ?? null;
}

function distance3(a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

interface TargetCandidate {
  entity: any;
  id: number;
  name: string;
  distance: number;
}

function findTarget(
  bot: Bot,
  hostPlayer: string,
  allowed: Set<string>,
  anchor: { x: number; y: number; z: number },
  radius: number,
  excluded: Set<number>,
): TargetCandidate | null {
  const self = (bot as any).entity;
  const host = hostEntity(bot, hostPlayer);
  const entities = (bot as any).entities ?? {};
  const selfPos = self?.position ?? anchor;
  let best: TargetCandidate | null = null;
  for (const entity of Object.values(entities) as any[]) {
    if (!entity || typeof entity.id !== 'number') continue;
    if (self && entity.id === self.id) continue;
    if (host && typeof host.id === 'number' && entity.id === host.id) continue;
    if (excluded.has(entity.id)) continue;
    if (typeof entity.name !== 'string') continue;
    const name = stripNamespace(entity.name);
    if (!allowed.has(name)) continue;
    if (entity.type === 'player' || entity.kind === 'player') continue;
    if (typeof entity.username === 'string' && entity.username.length > 0) continue;
    if (host && entity === host) continue;
    if (!entity.position) continue;
    const anchorDistance = distance3(entity.position, anchor);
    if (anchorDistance > radius) continue;
    const botDistance = distance3(entity.position, selfPos);
    if (botDistance > radius + 4) continue;
    if (!best || botDistance < best.distance) {
      best = { entity, id: entity.id, name, distance: botDistance };
    }
  }
  return best;
}

async function stopPvp(ctx: SkillContext, bot: Bot, target: any): Promise<void> {
  try {
    const stop = (bot as any).pvp?.stop;
    if (typeof stop === 'function') {
      const result = stop.call((bot as any).pvp);
      if (result && typeof result.then === 'function') {
        await tracked(ctx, 'pvp.stop', Promise.resolve(result));
      }
    }
  } catch {
    // A stop failure keeps the body faulted; the caller still records no kill.
  }
  const deadline = Date.now() + 2000;
  while ((bot as any).pvp?.target != null && (bot as any).pvp.target === target && Date.now() < deadline) {
    try {
      await sleepAbortable(25, new AbortController().signal);
    } catch {
      break;
    }
  }
}

function parseWeaponForPreconditions(
  bot: Bot,
  weapon: string | null,
  targetName: string,
): { ok: boolean; reason?: string } {
  if (weapon) {
    const hit = findWeaponByName(bot, weapon);
    if (!hit) return { ok: false, reason: `weapon_missing:${weapon}` };
    return { ok: true };
  }
  if (findWeapons(bot).length > 0) return { ok: true };
  if (LIVESTOCK.has(targetName)) return { ok: true };
  const canCraft = canCraftWoodenGear(bot, 'sword');
  if (canCraft.ok) return { ok: true };
  return { ok: false, reason: `no_usable_weapon:${canCraft.reason ?? 'materials_missing'}` };
}

export const attackMobSkill: SkillDefinition<AttackMobParams> = {
  id: 'attack_mob',
  title: 'Attack mob',
  description:
    'Attacks only whitelisted hostile mobs inside an anchored radius, using the current owner PvP ' +
    'interface. A kill needs the same entity to emit entityDead after this skill attacked it.',
  paramsSchema: ATTACK_SCHEMA,
  estimatedMs: 30000,
  interruptible: true,
  maxRuntimeMs: 120000,
  cleanupMs: 6000,
  preconditions(ctx: SkillContext, params?: Partial<AttackMobParams>) {
    const parsed = parseAttackParams(params ?? {});
    if (!parsed.ok) return { ok: false, reasons: parsed.reasons };
    const bot = ctx.bot;
    const health = typeof (bot as any).health === 'number' ? (bot as any).health : 20;
    if (health <= 8) return { ok: false, reasons: [`health must be > 8 (is ${health})`] };
    if (typeof (bot as any).pvp?.stop !== 'function') {
      return { ok: false, reasons: ['pvp stop interface is not available'] };
    }
    const weapon = parseWeaponForPreconditions(bot, parsed.value.weapon, parsed.value.target);
    if (!weapon.ok) return { ok: false, reasons: [weapon.reason ?? 'no_usable_weapon'] };
    return { ok: true, reasons: [] };
  },
  async run(ctx: SkillContext, params: AttackMobParams, signal: AbortSignal): Promise<SkillRunResult> {
    const bot: any = ctx.bot;
    const parsed = parseAttackParams(params);
    const killed: Array<{ id: number; name: string }> = [];
    const emptyData = {
      kind: 'combat',
      target: parsed.ok ? parsed.value.target : null,
      requestedCount: parsed.ok ? parsed.value.count : null,
      killed,
      weapon: parsed.ok ? parsed.value.weapon : null,
    };
    if (!parsed.ok) {
      return { ok: false, reason: parsed.reasons.join('; '), effectState: 'known', retrySafe: true, data: emptyData };
    }
    const bound = parsed.value;
    ensureNotAborted(signal);
    if (typeof bot.health === 'number' && bot.health <= 8) {
      return { ok: false, reason: 'low_health', effectState: 'known', retrySafe: true, data: emptyData };
    }

    const isLivestockHunt = LIVESTOCK.has(bound.target);
    let weaponHit: WeaponHit | null = null;
    if (bound.weapon) {
      weaponHit = findWeaponByName(bot, bound.weapon);
      if (!weaponHit) {
        return { ok: false, reason: `weapon_missing:${bound.weapon}`, effectState: 'known', retrySafe: true, data: emptyData };
      }
    } else {
      weaponHit = findWeapons(bot)[0] ?? null;
      if (!weaponHit && !isLivestockHunt) {
        const crafted = await ensureWoodenGear(ctx, signal, 'sword', { allowTablePlacement: false });
        if (!crafted.ok) {
          return {
            ok: false,
            reason: crafted.reason ?? 'no_usable_weapon',
            effectState: 'known',
            retrySafe: true,
            data: emptyData,
          };
        }
        weaponHit = findWeaponByName(bot, crafted.item ?? 'wooden_sword');
      }
    }
    if (!weaponHit && !isLivestockHunt) {
      return { ok: false, reason: 'no_usable_weapon', effectState: 'known', retrySafe: true, data: emptyData };
    }
    if (weaponHit) {
      if (!(bot.heldItem && stripNamespace(bot.heldItem.name ?? '') === weaponHit.name)) {
        try {
          await tracked(ctx, 'equip', Promise.resolve(bot.equip(weaponHit.item, 'hand')));
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          return {
            ok: false,
            reason: `weapon_equip_failed:${message}`,
            effectState: 'known',
            retrySafe: true,
            data: { ...emptyData, weapon: weaponHit.name },
          };
        }
        const held = bot.heldItem;
        if (!held || stripNamespace(held.name ?? '') !== weaponHit.name) {
          return {
            ok: false,
            reason: 'weapon_equip_not_verified',
            effectState: 'known',
            retrySafe: true,
            data: { ...emptyData, weapon: weaponHit.name },
          };
        }
      }
    } else {
      // Bare-handed livestock hunt: switch off pickaxes/shovels/hoes so we do not waste tool durability.
      await unequipMismatchedHand(ctx, bot);
    }

    const anchorPosition = bot.entity?.position;
    if (!anchorPosition) {
      return { ok: false, reason: 'bot_position_unavailable', effectState: 'known', retrySafe: true, data: emptyData };
    }
    const anchor = { x: anchorPosition.x, y: anchorPosition.y, z: anchorPosition.z };
    // The PvP plugin owns its own Movements. Lock them down so the fight never
    // digs, towers up or scaffolds (spec 7.6).
    const pvpMovements = (bot as any).pvp?.movements;
    if (pvpMovements) {
      pvpMovements.canDig = false;
      pvpMovements.allow1by1towers = false;
      pvpMovements.allowParkour = false;
      if ('scafoldingBlocks' in pvpMovements) pvpMovements.scafoldingBlocks = [];
    }
    const allowed = bound.target === 'hostile' ? new Set(HOSTILE) : new Set([bound.target]);
    const totalDeadline = Date.now() + 120000;
    const attempted = new Set<number>();
    let effectState: 'known' | 'unknown' = 'known';
    let attacked = false;
    let reason: string | undefined;

    const nvnClient = ctx.nvnCombat ?? null;
    const nvnState = createNvnCombatBodyState();
    const botKey = String(bot.username ?? 'Companion');
    let nvnHealthy = false;
    let usedNvn = false;
    if (nvnClient && !isLivestockHunt) {
      await equipOffhandShieldIfAvailable(bot);
      nvnHealthy = await nvnClient.reset([botKey]);
      if (!nvnHealthy) {
        ctx.log('nvn combat policy unavailable on reset; falling back to mineflayer-pvp');
      }
    }

    try {
      while (killed.length < bound.count && Date.now() < totalDeadline) {
        if (signal.aborted) break;
        if (typeof bot.health === 'number' && bot.health <= 8) {
          reason = 'low_health';
          break;
        }
        const candidate = findTarget(bot, ctx.hostPlayer, allowed, anchor, bound.radius, attempted);
        if (!candidate) {
          reason = reason ?? (killed.length === 0 ? 'no_target' : 'partial_kills');
          break;
        }
        attempted.add(candidate.id);

        let fallbackToPvp = !nvnHealthy || !nvnClient;
        if (nvnHealthy && nvnClient) {
          const attackedIds = new Set<number>();
          const creditedIds = new Set<number>(killed.map((k) => k.id));
          let candidateDead = false;
          let candidateGone = false;
          const onNvnDead = (entity: any): void => {
            if (!entity || typeof entity.id !== 'number') return;
            if (!attackedIds.has(entity.id) || creditedIds.has(entity.id)) return;
            creditedIds.add(entity.id);
            const name = typeof entity.name === 'string' ? stripNamespace(entity.name) : candidate.name;
            killed.push({ id: entity.id, name });
            if (entity.id === candidate.id) candidateDead = true;
          };
          bot.on('entityDead', onNvnDead);
          const targetDeadline = Math.min(totalDeadline, Date.now() + 30000);
          try {
            while (!candidateDead && killed.length < bound.count && Date.now() < targetDeadline && Date.now() < totalDeadline) {
              if (signal.aborted) break;
              if (!bot.entities?.[candidate.id]) {
                candidateGone = true;
                break;
              }
              if (typeof bot.health === 'number' && bot.health <= 8) {
                reason = 'low_health';
                break;
              }
              const targetPosition = candidate.entity?.position;
              if (targetPosition && distance3(targetPosition, anchor) > bound.radius + 0.5) {
                reason = 'target_out_of_range';
                break;
              }
              const selfPosition = bot.entity?.position;
              if (selfPosition && distance3(selfPosition, anchor) > bound.radius + 4) {
                reason = 'bot_out_of_bounds';
                break;
              }
              const remainingRatio = Math.max(0, (targetDeadline - Date.now()) / 30000);
              const built = buildLiveNvnPayload(bot, {
                hostPlayer: ctx.hostPlayer,
                allowedHostiles: allowed,
                anchor,
                radius: bound.radius,
                state: nvnState,
                priorityTargetId: candidate.id,
                remainingRatio,
              });
              const res = await nvnClient.act(botKey, built.payload);
              if (!res) {
                nvnHealthy = false;
                fallbackToPvp = true;
                ctx.log('nvn combat policy error during fight; falling back to mineflayer-pvp');
                break;
              }
              usedNvn = true;
              const outcome = await applyNvnCombatAction(bot, res.action, built, nvnState, {
                onBeforeAttack: (id) => {
                  attacked = true;
                  attackedIds.add(id);
                },
              });
              if (outcome.attackedEntityId != null) {
                attacked = true;
                attackedIds.add(outcome.attackedEntityId);
              }
              if (candidateDead || killed.length >= bound.count) break;
              try {
                await sleepAbortable(100, signal);
              } catch {
                break;
              }
            }
          } finally {
            bot.removeListener('entityDead', onNvnDead);
            clearNvnCombatControls(bot, nvnState);
          }
          if (!fallbackToPvp) {
            if (candidateDead || killed.length >= bound.count) continue;
            if (candidateGone) {
              effectState = 'unknown';
              reason = reason ?? 'target_lost';
              continue;
            }
            if (reason === 'low_health' || signal.aborted) break;
            reason = reason ?? 'target_timeout';
            continue;
          }
          // If NvN dropped mid-fight and the candidate is still alive, seamlessly finish with mineflayer-pvp.
          if (signal.aborted || reason === 'low_health' || !bot.entities?.[candidate.id]) {
            if (reason === 'low_health' || signal.aborted) break;
            continue;
          }
        }

        let dead = false;
        let gone = false;
        const onDead = (entity: any): void => {
          if (entity && entity.id === candidate.id) dead = true;
        };
        bot.on('entityDead', onDead);
        const targetDeadline = Math.min(totalDeadline, Date.now() + 30000);
        try {
          attacked = true;
          await tracked(ctx, 'pvp.attack', Promise.resolve(bot.pvp.attack(candidate.entity)));
          while (!dead && Date.now() < targetDeadline && Date.now() < totalDeadline) {
            if (signal.aborted) break;
            if (!bot.entities?.[candidate.id]) {
              gone = true;
              break;
            }
            if (typeof bot.health === 'number' && bot.health <= 8) {
              reason = 'low_health';
              break;
            }
            const targetPosition = candidate.entity?.position;
            if (targetPosition && distance3(targetPosition, anchor) > bound.radius + 0.5) {
              reason = 'target_out_of_range';
              break;
            }
            const selfPosition = bot.entity?.position;
            if (selfPosition && distance3(selfPosition, anchor) > bound.radius + 4) {
              reason = 'bot_out_of_bounds';
              break;
            }
            try {
              await sleepAbortable(50, signal);
            } catch {
              break;
            }
          }
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          reason = `attack_failed:${message}`;
          break;
        } finally {
          bot.removeListener('entityDead', onDead);
          await stopPvp(ctx, bot, candidate.entity);
        }
        if (dead) {
          killed.push({ id: candidate.id, name: candidate.name });
          if (isLivestockHunt && !signal.aborted) {
            const deathPos = candidate.entity?.position;
            const goals = pathfinderGoals();
            if (deathPos && goals && typeof bot.pathfinder?.goto === 'function') {
              try {
                await tracked(
                  ctx,
                  'goto.loot',
                  Promise.race([
                    Promise.resolve(bot.pathfinder.goto(new goals.GoalNear(deathPos.x, deathPos.y, deathPos.z, 1))),
                    sleepAbortable(1500, signal),
                  ]),
                );
              } catch {
                // Best-effort meat/drop pickup after hunting livestock.
              }
            }
          }
          continue;
        }
        if (gone) {
          // It vanished after we attacked without a matching entityDead: the
          // kill cannot be claimed and the death effect stays unknown.
          effectState = 'unknown';
          reason = reason ?? 'target_lost';
          continue;
        }
        if (reason === 'low_health') break;
        reason = reason ?? 'target_timeout';
      }
    } finally {
      clearNvnCombatControls(bot, nvnState);
      await stopPvp(ctx, bot, bot.pvp?.target ?? null);
    }

    if (signal.aborted) throw new AbortError('combat aborted');

    const data: Record<string, unknown> = {
      kind: 'combat',
      target: bound.target,
      requestedCount: bound.count,
      killed,
      weapon: weaponHit?.name ?? 'bare_hand',
      effectState,
      ...(usedNvn ? { controller: 'nvn_policy' } : {}),
    };
    const ok = killed.length >= bound.count;
    if (ok) {
      return {
        ok: true,
        effectState,
        retrySafe: false,
        metrics: { killed: killed.length },
        data,
      };
    }
    return {
      ok: false,
      reason: reason ?? (killed.length > 0 ? 'partial_kills' : 'no_target'),
      effectState,
      retrySafe: !attacked,
      metrics: { killed: killed.length },
      data,
    };
  },
  async cancel(ctx: SkillContext, _params: AttackMobParams, reason: string) {
    const bot: any = ctx.bot;
    clearNvnCombatControls(bot);
    try {
      const stop = bot.pvp?.stop;
      if (typeof stop === 'function') {
        const result = stop.call(bot.pvp);
        if (result && typeof result.then === 'function') await tracked(ctx, 'pvp.stop', Promise.resolve(result));
      }
    } catch {
      // run() still stops pvp on its way out
    }
    ctx.log('attack_mob_cancel_requested', { reason });
  },
};

export const __test = { weaponScore, isWeaponName, findTarget, HOSTILE };
