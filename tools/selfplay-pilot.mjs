#!/usr/bin/env node
// Minimal two-bot PvP pilot: same server, both snn, fixed aggressive policy.
import fs from 'node:fs';
import mineflayer from '../executor/node_modules/mineflayer/index.js';
import { rconCommand, readRconPasswordFromProperties } from './rcon.mjs';

const HOST = '127.0.0.1';
const PORT = 25567;
const RCON = { host: '127.0.0.1', port: 25576, password: readRconPasswordFromProperties('.server-rl/server.properties') };
const outDir = 'rl/runs/selfplay-pilot';
fs.mkdirSync(outDir, { recursive: true });
const out = fs.createWriteStream(`${outDir}/episode-${Date.now()}.jsonl`, { flags: 'a' });
const log = (obj) => out.write(JSON.stringify({ t: Date.now(), ...obj }) + '\n');
const rcon = (command) => rconCommand({ ...RCON, command });

const bots = {};
for (const name of ['SelfPlayA', 'SelfPlayB']) {
  bots[name] = mineflayer.createBot({ host: HOST, port: PORT, version: '1.21.6', username: name, auth: 'offline', respawn: true });
  bots[name].on('error', (e) => console.error(name, 'error', e.message));
  bots[name].on('kicked', (r) => console.error(name, 'kicked', r));
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await sleep(5000);

async function prepare() {
  await rcon('gamemode survival SelfPlayA');
  await rcon('gamemode survival SelfPlayB');
  await rcon('clear SelfPlayA'); await rcon('clear SelfPlayB');
  await rcon('give SelfPlayA minecraft:iron_sword 1');
  await rcon('give SelfPlayB minecraft:iron_sword 1');
  await rcon('effect clear SelfPlayA'); await rcon('effect clear SelfPlayB');
  await rcon('effect give SelfPlayA minecraft:instant_health 1 10 true');
  await rcon('effect give SelfPlayB minecraft:instant_health 1 10 true');
  await rcon('tp SelfPlayA -3 80 0'); await rcon('tp SelfPlayB 3 80 0');
  await rcon('time set midnight');
}
await prepare();
await sleep(1000);

const names = ['SelfPlayA', 'SelfPlayB'];
let step = 0;
const timer = setInterval(async () => {
  step += 1;
  for (const [name, bot] of Object.entries(bots)) {
    const otherName = name === 'SelfPlayA' ? 'SelfPlayB' : 'SelfPlayA';
    const other = bots[otherName];
    const selfEntity = bot.entity;
    const otherEntity = bot.players?.[otherName]?.entity;
    if (!selfEntity || !otherEntity) continue;
    const dx = otherEntity.position.x - selfEntity.position.x;
    const dz = otherEntity.position.z - selfEntity.position.z;
    const distance = Math.hypot(dx, dz);
    try {
      await bot.lookAt(otherEntity.position.offset(0, 1.6, 0), true);
    } catch {}
    bot.setControlState('forward', distance > 1.8);
    bot.setControlState('sprint', distance > 2.2);
    if (distance <= 2.6 && bot.entity.position.distanceTo(otherEntity.position) <= 2.6) {
      try { bot.attack(otherEntity); } catch {}
    }
  }
  if (step % 2 === 0) {
    const health = {};
    for (const name of names) {
      try {
        const text = await rcon(`data get entity ${name} Health`);
        const m = text.match(/has the following entity data: ([\d.]+)/);
        health[name] = m ? Number(m[1]) : null;
      } catch { health[name] = null; }
    }
    log({ type: 'state', step, health, a: bots.SelfPlayA.entity?.position, b: bots.SelfPlayB.entity?.position });
    if (Object.values(health).some((h) => h !== null && h <= 0)) {
      console.log('kill', health); clearInterval(timer); out.end();
      process.exit(0);
    }
  }
  if (step >= 300) { console.log('timeout'); clearInterval(timer); out.end(); process.exit(0); }
}, 100);
