#!/usr/bin/env node
// Spawn N self-play arena bridges, restart on unexpected exit.
import { spawn } from 'node:child_process';
const N=Number(process.env.ARENA_COUNT ?? 4);
const basePort=Number(process.env.ARENA_BASE_TCP ?? 8899);
const serverPort=process.env.SP_SERVER_PORT ?? '25568';
const rconPort=process.env.SP_RCON_PORT ?? '25577';
const rconPasswordPath=process.env.SP_RCON_PASSWORD_PATH ?? '.server-rl2/server.properties';
const children=[];
function launch(i){
  const env={...process.env, SP_ARENA_ID:String(i), SP_ARENA_X:String(i*1000), SP_RESET_FUNCTION:`arena:reset${i}`, SP_SERVER_PORT:serverPort, SP_RCON_PORT:rconPort, SP_RCON_PASSWORD_PATH:rconPasswordPath, SP_TCP_PORT:String(basePort+i), SP_B_MODE:'full', SP_B_HEALTH:'20', SP_MAX_STEPS:'240', SP_REWARD_MODE:'knight', SP_B_REACTION_MS:'350', SP_B_ATTACK_COOLDOWN_MS:'1100', SP_B_AIM_NOISE:'0.12', SP_B_SPRINT:'0'};
  const p=spawn(process.execPath,['tools/selfplay-bridge.mjs'],{cwd:new URL('..',import.meta.url).pathname,env,stdio:['ignore','pipe','pipe']});
  p.stdout.on('data',d=>process.stdout.write(`[arena${i}] ${d}`));
  p.stderr.on('data',d=>process.stderr.write(`[arena${i}] ${d}`));
  p.on('exit',(code,sig)=>{console.error(`[arena${i}] exit ${code} ${sig}; restart in 2s`);setTimeout(()=>launch(i),2000);});
  children[i]=p;
}
for(let i=0;i<N;i++) launch(i);
const stop=()=>{for(const p of children) p?.kill('SIGTERM');process.exit(0)};
process.on('SIGINT',stop);process.on('SIGTERM',stop);
