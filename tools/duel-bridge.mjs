#!/usr/bin/env node
// Human-vs-scripted-B duel. B is a mineflayer bot; a human player joins the
// same server and is auto-equipped/teleported into the arena.
import fs from 'node:fs';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { rconCommand, readRconPasswordFromProperties } from './rcon.mjs';

const HOST = process.env.DUEL_HOST ?? '127.0.0.1';
const PORT = Number(process.env.DUEL_SERVER_PORT ?? 25568);
const RCON = { host: '127.0.0.1', port: Number(process.env.DUEL_RCON_PORT ?? 25577), password: readRconPasswordFromProperties('.server-rl2/server.properties') };
const B_NAME = process.env.DUEL_B_NAME ?? 'SelfPlayB0';
const B_X = Number(process.env.DUEL_B_X ?? 3);
const HUMAN_X = Number(process.env.DUEL_HUMAN_X ?? -3);
const Y = Number(process.env.DUEL_Y ?? 80);
const rcon = (cmd) => rconCommand({ ...RCON, command: cmd });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const CFG_PATH = process.env.DUEL_CFG ?? 'tools/duel-difficulty.json';
let cfg = { reactionMs: 350, attackCooldownMs: 1100, aimNoise: 0.12, sprint: false };
function loadCfg() { try { const j = JSON.parse(fs.readFileSync(CFG_PATH, 'utf8')); cfg = { ...cfg, ...j }; } catch {} }
loadCfg();

const bot = mineflayer.createBot({ host: HOST, port: PORT, version: '1.21.6', username: B_NAME, auth: 'offline', respawn: true });
bot.on('error', (e) => console.error('B error', e.message));
bot.on('kicked', (r) => console.error('B kicked', JSON.stringify(r)));
bot.on('death', async () => { console.log('B died; respawning in arena'); await sleep(1000); try { await rcon(`tp ${B_NAME} ${B_X} ${Y} 0`); await rcon(`effect give ${B_NAME} minecraft:instant_health 1 10 true`); } catch {} });

async function gearB() {
  try {
    await rcon(`gamemode survival ${B_NAME}`);
    await rcon(`clear ${B_NAME}`);
    await rcon(`give ${B_NAME} minecraft:iron_sword 1`);
    await rcon(`item replace entity ${B_NAME} weapon.offhand with minecraft:shield 1`);
    await rcon(`effect clear ${B_NAME}`);
    await rcon(`tp ${B_NAME} ${B_X} ${Y} 0`);
  } catch (e) { console.error('gearB', e.message); }
}
async function gearHuman(name) {
  try {
    await rcon(`gamemode survival ${name}`);
    await rcon(`clear ${name}`);
    await rcon(`give ${name} minecraft:iron_sword 1`);
    await rcon(`item replace entity ${name} weapon.offhand with minecraft:shield 1`);
    await rcon(`effect clear ${name}`);
    await rcon(`tp ${name} ${HUMAN_X} ${Y} 0`);
    await rcon(`effect give ${name} minecraft:instant_health 1 10 true`);
  } catch (e) { console.error('gearHuman', e.message); }
}

let human = null;
let lastAttackAt = 0;
let perceived = null;
let lastPerceiveAt = 0;
let humanReadyAt = 0;
function pickHuman() {
  for (const [name, p] of Object.entries(bot.players)) {
    if (name === B_NAME || name.startsWith('SelfPlay')) continue;
    if (p?.entity) return name;
  }
  return null;
}
bot.on('playerJoined', async (p) => {
  if (p.username !== B_NAME && !p.username.startsWith('SelfPlay')) {
    human = p.username;
    humanReadyAt = Date.now() + 3000;
    console.log('human joined:', human);
    await sleep(1500);
    await gearHuman(human);
    console.log('human equipped at arena; fight B');
  }
});
bot.on('spawn', async () => {
  console.log('B spawned; waiting for human');
  await sleep(3000);
  await gearB();
});

let lastCfgRead = 0;
setInterval(async () => {
  if (!bot.entity) return;
  const now = Date.now();
  if (now - lastCfgRead > 500) { lastCfgRead = now; loadCfg(); }
  human = human && bot.players[human]?.entity ? human : pickHuman();
  if (!human) return;
  const target = bot.players[human]?.entity;
  if (!target) return;
  if (Date.now() < humanReadyAt) { bot.setControlState('forward', false); bot.setControlState('sprint', false); return; }
  if (!perceived || now - lastPerceiveAt >= cfg.reactionMs) {
    perceived = target.position.clone();
    lastPerceiveAt = now;
  }
  const dist = bot.entity.position.distanceTo(target.position);
  const pdist = bot.entity.position.distanceTo(perceived);
  const n = cfg.aimNoise;
  const aim = perceived.offset((Math.random() * 2 - 1) * n, 1.6, (Math.random() * 2 - 1) * n);
  try { await bot.lookAt(aim, true); } catch {}
  bot.setControlState('forward', dist > 1.8);
  bot.setControlState('sprint', Boolean(cfg.sprint) && dist > 2.2);
  bot.setControlState('left', false);
  bot.setControlState('right', false);
  bot.setControlState('jump', false);
  if (pdist <= 2.8 && now - lastAttackAt > cfg.attackCooldownMs) {
    lastAttackAt = now;
    try { bot.attack(target); } catch {}
  }
}, 100);

process.on('SIGINT', () => { bot.quit(); process.exit(0); });
console.log(`duel bridge: B=${B_NAME}; cfg=${JSON.stringify(cfg)}; human joins ${HOST}:${PORT}`);
