/**
 * Skill catalogue. Exactly thirteen public skills plus one internal skill used
 * by the RL bridge to take body ownership.
 *
 * Every skill module exports a `SkillDefinition` with the id pinned here; the
 * HTTP catalogue (`GET /skills?all=1`) lists the public thirteen only.
 */
import type {
  SkillDefinition,
  SkillDiagnosis,
  SkillSummary,
  SkillContext,
} from '../core/types.js';
import { followSkill, goToHostSkill } from './follow.js';
import { collectBlocksSkill, pickupItemsSkill } from './collect.js';
import { inventorySkill } from './inventory.js';
import { giveItemSkill, dropItemSkill } from './items.js';
import { craftItemSkill } from './crafting.js';
import { placeBlockSkill } from './placement.js';
import { attackMobSkill } from './combat.js';
import { equipItemSkill } from './equipment.js';
import { mineBlocksSkill } from './mining.js';
import { buildShelterSkill } from './building.js';
import {
  chestSkill,
  placeTorchSkill,
  shareSupplySkill,
  sleepSkill,
  smeltSkill,
  travelSkill,
} from './survival.js';
import { rlCombatEpisodeSkill } from '../rl/episodeSkill.js';

/** The deterministic, host-facing skills in catalogue order. */
export const SKILLS: readonly SkillDefinition<any>[] = [
  followSkill,
  goToHostSkill,
  collectBlocksSkill,
  pickupItemsSkill,
  inventorySkill,
  giveItemSkill,
  dropItemSkill,
  craftItemSkill,
  placeBlockSkill,
  attackMobSkill,
  equipItemSkill,
  mineBlocksSkill,
  buildShelterSkill,
  placeTorchSkill,
  sleepSkill,
  chestSkill,
  smeltSkill,
  shareSupplySkill,
  travelSkill,
];

/** Internal skills are callable but never advertised to the planner. */
export const INTERNAL_SKILLS: readonly SkillDefinition<any>[] = [rlCombatEpisodeSkill];

export const PUBLIC_SKILL_IDS = [
  'follow',
  'go_to_host',
  'collect_blocks',
  'pickup_items',
  'inventory',
  'give_item',
  'drop_item',
  'craft_item',
  'place_block',
  'attack_mob',
  'equip_item',
  'mine_blocks',
  'build_shelter',
  'place_torch',
  'sleep',
  'chest',
  'smelt',
  'share_supply',
  'travel',
] as const;

export type PublicSkillId = (typeof PUBLIC_SKILL_IDS)[number];

const BY_ID = new Map<string, SkillDefinition<any>>();
for (const skill of [...SKILLS, ...INTERNAL_SKILLS]) {
  if (BY_ID.has(skill.id)) throw new Error(`duplicate skill id: ${skill.id}`);
  BY_ID.set(skill.id, skill);
}

export function getSkill(id: string): SkillDefinition<any> | undefined {
  return BY_ID.get(id);
}

export function listSkillIds(): string[] {
  return SKILLS.map((s) => s.id);
}

export function summaryOf(skill: SkillDefinition<any>): SkillSummary {
  const summary: SkillSummary = {
    id: skill.id,
    title: skill.title,
    description: skill.description,
    interruptible: skill.interruptible,
    maxRuntimeMs: skill.maxRuntimeMs,
  };
  if (skill.paramsSchema) summary.paramsSchema = skill.paramsSchema;
  if (skill.estimatedMs != null) summary.estimatedMs = skill.estimatedMs;
  if (skill.cleanupMs != null) summary.cleanupMs = skill.cleanupMs;
  return summary;
}

export function skillSummaries(): SkillSummary[] {
  return SKILLS.map(summaryOf);
}

/**
 * Runs `preconditions` for every catalogue skill. A missing parameter or a
 * missing material must NOT hide the skill from the catalogue (`all=1`), it
 * only explains why it is not executable right now.
 */
export function diagnoseAll(
  ctx: SkillContext,
  paramsById: Record<string, Record<string, unknown>> = {},
): SkillDiagnosis[] {
  return SKILLS.map((skill) => {
    const params = paramsById[skill.id];
    try {
      const result = skill.preconditions(ctx, params as any);
      return { skillId: skill.id, ok: result.ok, reasons: result.reasons };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return { skillId: skill.id, ok: false, reasons: [`precondition error: ${message}`] };
    }
  });
}
