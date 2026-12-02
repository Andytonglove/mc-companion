import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ATTACK_COOLDOWN_TICKS,
  ATTACK_RANGE,
  checkAttack,
  pitchErrorTo,
  wrapPi,
  yawErrorTo,
} from './combat-rules.mjs';

function aimAt(self, target, targetHeight = 1.8) {
  const dx = target.x - self.x;
  const dz = target.z - self.z;
  const dy = target.y - self.y;
  const yaw = Math.atan2(-dx, -dz);
  const pitch = Math.atan2(dy + 0.55 * Math.min(targetHeight, 1.8) - 1.62, Math.hypot(dx, dz));
  return { yaw, pitch };
}

const SELF = { x: 0, y: 0, z: 0 };
const TARGET = { x: 2, y: 0, z: 0 };
const AIM = aimAt(SELF, TARGET);

test('legal attack at range with correct aim', () => {
  const result = checkAttack({
    selfPos: SELF, targetPos: TARGET, yaw: AIM.yaw, pitch: AIM.pitch,
    tick: 100, lastAttackTick: 0, weaponName: 'iron_sword',
  });
  assert.equal(result.ok, true);
  assert.ok(result.distance <= ATTACK_RANGE);
});

test('range, yaw, pitch, cooldown and weapon errors are rejected', () => {
  const base = { selfPos: SELF, yaw: AIM.yaw, pitch: AIM.pitch, tick: 100, lastAttackTick: 0, weaponName: 'iron_sword' };
  assert.equal(checkAttack({ ...base, targetPos: { x: 3.3, y: 0, z: 0 } }).reason, 'out_of_range');
  assert.equal(checkAttack({ ...base, targetPos: TARGET, yaw: AIM.yaw + 0.3 }).reason, 'yaw_error');
  assert.equal(checkAttack({ ...base, targetPos: TARGET, pitch: AIM.pitch + 0.6 }).reason, 'pitch_error');
  assert.equal(checkAttack({ ...base, targetPos: TARGET, tick: ATTACK_COOLDOWN_TICKS - 1, lastAttackTick: 0 }).reason, 'cooldown');
  assert.equal(checkAttack({ ...base, targetPos: TARGET, weaponName: 'dirt' }).reason, 'no_weapon');
  assert.equal(checkAttack({ ...base, targetPos: TARGET, weaponName: 'wooden_sword' }).ok, true);
  assert.equal(checkAttack({ ...base, targetPos: TARGET, weaponName: 'stone_sword' }).ok, true);
  assert.equal(checkAttack({ ...base, targetPos: TARGET, weaponName: 'diamond_sword' }).ok, true);
  assert.equal(checkAttack({ ...base, targetPos: TARGET, weaponName: 'netherite_sword' }).ok, true);
  assert.equal(checkAttack({ ...base, targetPos: TARGET, weaponName: 'stone_axe' }).ok, true);
  assert.equal(checkAttack({ ...base, targetPos: TARGET, weaponName: null }).ok, true);
  assert.equal(checkAttack({ ...base, targetPos: TARGET, shielding: true }).reason, 'shielding');
  assert.equal(checkAttack({ ...base, targetPos: TARGET, targetIsAlly: true }).reason, 'ally_target');
  assert.equal(checkAttack({ ...base, targetPos: TARGET, allyInCone: true }).reason, 'ally_in_cone');
});

test('assist skips the angle checks but keeps range/cooldown', () => {
  const assisted = checkAttack({
    selfPos: SELF, targetPos: TARGET, yaw: AIM.yaw + 1.0, pitch: AIM.pitch,
    tick: 100, lastAttackTick: 0, weaponName: 'iron_sword', assist: true,
  });
  assert.equal(assisted.ok, true);
  const out = checkAttack({
    selfPos: SELF, targetPos: { x: 9, y: 0, z: 0 }, yaw: 0, pitch: 0,
    tick: 100, lastAttackTick: 0, weaponName: 'iron_sword', assist: true,
  });
  assert.equal(out.reason, 'out_of_range');
});

test('yaw/pitch helpers agree with the legality check', () => {
  assert.ok(Math.abs(yawErrorTo(SELF, TARGET, AIM.yaw)) < 1e-9);
  assert.ok(Math.abs(pitchErrorTo(SELF, TARGET, AIM.pitch)) < 1e-9);
  assert.ok(Math.abs(wrapPi(Math.PI + 0.1) - (-Math.PI + 0.1)) < 1e-9);
});
