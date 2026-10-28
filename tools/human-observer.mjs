#!/usr/bin/env node
// Record a human player fighting the tagged skeleton. Raw JSONL only: the
// converter later builds the 92-dim combat observation from these states.
import fs from 'node:fs';
import path from 'node:path';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { rconCommand, readRconPasswordFromProperties } from './rcon.mjs';

const HOST = '127.0.0.1';
const PORT = 25567;
const RCON_HOST = '127.0.0.1';
const RCON_PORT = 25576;
const password = readRconPasswordFromProperties('.server-rl/server.properties');
const outDir = path.join('rl', 'runs', 'human-raw');
fs.mkdirSync(outDir, { recursive: true });
const outPath = path.join(outDir, `session-${Date.now()}.jsonl`);
const out = fs.createWriteStream(outPath, { flags: 'a' });
const bot = mineflayer.createBot({
  host: HOST, port: PORT, version: '1.21.6', username: 'HumanObserver', auth: 'offline',
});
let playerName = null;
let lastTargetHealth = null;
let lastRespawnAt = 0;
function record(obj) { out.write(JSON.stringify({ t: Date.now(), ...obj }) + '\n'); }
bot.on('spawn', () => console.log('observer spawned; waiting for human player'));
bot.on('error', (err) => console.error('observer error', err.message));
bot.on('kicked', (reason) => console.error('observer kicked', reason));
bot.on('playerJoined', (player) => {
  if (!playerName && player.username !== 'HumanObserver' && !player.username.startsWith('RLFighter')) {
    playerName = player.username;
    console.log('recording player', playerName);
  }
});
bot.on('entitySwing', (entity) => {
  if (entity?.username && entity.username === playerName) {
    record({ type: 'swing', player: playerName });
  }
});
setInterval(async () => {
  if (!playerName) return;
  const player = bot.players[playerName];
  const entity = player?.entity;
  if (!entity) return;
  let targetHealth = null;
  let targetPos = null;
  try {
    const healthText = await rconCommand({ host: RCON_HOST, port: RCON_PORT, password, command: 'data get entity @e[tag=human_target,limit=1] Health' });
    const match = healthText.match(/has the following entity data: ([\d.]+)/);
    if (match) targetHealth = Number(match[1]);
    const posText = await rconCommand({ host: RCON_HOST, port: RCON_PORT, password, command: 'data get entity @e[tag=human_target,limit=1] Pos' });
    const posMatch = posText.match(/\[([-\d.E]+)d, ([-\d.E]+)d, ([-\d.E]+)d\]/);
    if (posMatch) targetPos = { x: Number(posMatch[1]), y: Number(posMatch[2]), z: Number(posMatch[3]) };
  } catch {}
  if ((targetHealth === null || targetHealth <= 0) && Date.now() - lastRespawnAt > 4000) {
    lastRespawnAt = Date.now();
    try {
      await rconCommand({ host: RCON_HOST, port: RCON_PORT, password, command: 'kill @e[type=minecraft:skeleton]' });
      await rconCommand({ host: RCON_HOST, port: RCON_PORT, password, command: 'summon minecraft:skeleton 0 80 7 {Tags:[\"human_target\"],PersistenceRequired:1b}' });
      await rconCommand({ host: RCON_HOST, port: RCON_PORT, password, command: 'item replace entity @e[tag=human_target,limit=1] weapon.mainhand with minecraft:bow' });
      record({ type: 'respawn_target' });
    } catch {}
  }
  if (targetHealth !== lastTargetHealth) {
    record({ type: 'target_health', health: targetHealth });
    lastTargetHealth = targetHealth;
  }
  record({
    type: 'state',
    player: playerName,
    x: entity.position.x, y: entity.position.y, z: entity.position.z,
    yaw: entity.yaw, pitch: entity.pitch,
    vx: entity.velocity?.x ?? 0, vy: entity.velocity?.y ?? 0, vz: entity.velocity?.z ?? 0,
    onGround: entity.onGround,
    health: player.health,
    food: player.food,
    targetHealth, targetPos,
  });
}, 100);
process.on('SIGINT', () => { out.end(); bot.end(); process.exit(0); });
console.log('recording to', outPath);
