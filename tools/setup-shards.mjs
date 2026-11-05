#!/usr/bin/env node
// Prepare 4 MC server shards for 16-arena RPPO.
// Stop all servers first; copies .server-rl2 -> .server-rl3/4/5 and rewrites ports.
import fs from 'node:fs';
import path from 'node:path';
const root=process.cwd();
const base=path.join(root,'.server-rl2');
const shards=[
  {dir:'.server-rl3',port:25578,rcon:25587},
  {dir:'.server-rl4',port:25588,rcon:25597},
  {dir:'.server-rl5',port:25598,rcon:25607},
];
if(!fs.existsSync(base)) throw new Error('missing .server-rl2');
for(const s of shards){
  const dst=path.join(root,s.dir);
  fs.rmSync(dst,{recursive:true,force:true});
  fs.cpSync(base,dst,{recursive:true});
  const prop=path.join(dst,'server.properties');
  let text=fs.readFileSync(prop,'utf8');
  text=text.replace(/^server-port=.*$/m,`server-port=${s.port}`).replace(/^rcon\.port=.*$/m,`rcon.port=${s.rcon}`);
  fs.writeFileSync(prop,text);
  console.log(`${s.dir}: ${s.port}/${s.rcon}`);
}
