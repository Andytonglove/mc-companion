#!/usr/bin/env node
// Supervisor for the executor:
//   - Restarts the executor (with backoff) if the bot connection drops while
//     the host player is online.
//   - When FOLLOW_HOST_PRESENCE is enabled (default: true whenever HOST_PLAYER
//     is set), polls Minecraft Server List Ping every 3s without logging the
//     bot in: Companion joins automatically when HOST_PLAYER logs in, and
//     gracefully logs out after HOST_OFFLINE_GRACE_MS (default 10s) when
//     HOST_PLAYER disconnects, preventing idle deaths while the player is away.
//
//   MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 HOST_PLAYER=you \
//     node tools/start-executor.mjs
import { spawn } from 'node:child_process';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { terminateChild } from './platform.mjs';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const ENTRY = join(ROOT, 'executor', 'dist', 'src', 'index.js');
const BACKOFF_MS = [5000, 10000, 20000, 40000, 60000];

const MC_HOST = process.env.MC_HOST ?? '127.0.0.1';
const MC_PORT = Number(process.env.MC_PORT ?? 25566);
const MC_VERSION = (process.env.MC_VERSION ?? '').trim();
const HOST_PLAYER = (process.env.HOST_PLAYER ?? '').trim();
const FOLLOW_ENV = (process.env.FOLLOW_HOST_PRESENCE ?? '').trim().toLowerCase();
const FOLLOW_HOST_PRESENCE =
  Boolean(HOST_PLAYER) && !['0', 'false', 'no', 'off'].includes(FOLLOW_ENV);
const POLL_MS = Math.max(1000, Number(process.env.HOST_PRESENCE_POLL_MS ?? 3000));
const OFFLINE_GRACE_MS = Math.max(1000, Number(process.env.HOST_OFFLINE_GRACE_MS ?? 10000));

let mcProtocol = null;
if (FOLLOW_HOST_PRESENCE) {
  try {
    const modPath = pathToFileURL(
      join(ROOT, 'executor', 'node_modules', 'minecraft-protocol', 'src', 'index.js'),
    ).href;
    const mod = await import(modPath);
    mcProtocol = mod.default ?? mod;
  } catch (err) {
    console.error(
      `[executor-supervisor] minecraft-protocol unavailable (${err?.message ?? err}); disabling FOLLOW_HOST_PRESENCE`,
    );
  }
}

let stopped = false;
let attempt = 0;
let child = null;
let restartTimer = null;
let stoppingForHostOffline = false;
let offlineSince = null;
let standbyLogged = false;
let pingInFlight = false;

function pingHostOnline() {
  if (!mcProtocol || typeof mcProtocol.ping !== 'function') return Promise.resolve(true);
  return new Promise((resolvePromise) => {
    let settled = false;
    const finish = (val) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolvePromise(val);
    };
    const timer = setTimeout(() => finish(null), 2500);
    timer.unref?.();
    try {
      mcProtocol.ping(
        { host: MC_HOST, port: MC_PORT, version: MC_VERSION || undefined },
        (err, res) => {
          if (err || !res) return finish(null);
          const sample = Array.isArray(res?.players?.sample) ? res.players.sample : [];
          const target = HOST_PLAYER.toLowerCase();
          const present = sample.some(
            (p) => typeof p?.name === 'string' && p.name.toLowerCase() === target,
          );
          finish(present);
        },
      );
    } catch {
      finish(null);
    }
  });
}

function clearRestartTimer() {
  if (restartTimer) {
    clearTimeout(restartTimer);
    restartTimer = null;
  }
}

function start() {
  if (stopped || child) return;
  clearRestartTimer();
  stoppingForHostOffline = false;
  standbyLogged = false;
  child = spawn(process.execPath, [ENTRY], {
    cwd: ROOT,
    stdio: 'inherit',
    env: process.env,
  });
  const spawnedChild = child;
  child.on('exit', (code, signal) => {
    if (child === spawnedChild) child = null;
    if (stopped) {
      process.exit(code ?? 0);
    }
    if (stoppingForHostOffline) {
      stoppingForHostOffline = false;
      attempt = 0;
      console.error(
        `[executor-supervisor] Companion logged out (host ${HOST_PLAYER} offline); standing by until host rejoins`,
      );
      standbyLogged = true;
      return;
    }
    const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];
    attempt += 1;
    console.error(
      `[executor-supervisor] exited code=${code} signal=${signal}; restarting in ${Math.round(delay / 1000)}s`,
    );
    restartTimer = setTimeout(async () => {
      restartTimer = null;
      if (stopped) return;
      if (FOLLOW_HOST_PRESENCE && mcProtocol) {
        const online = await pingHostOnline();
        if (online === false) {
          standbyLogged = true;
          console.error(
            `[executor-supervisor] host ${HOST_PLAYER} offline; skipping restart until host rejoins`,
          );
          return;
        }
      }
      start();
    }, delay);
  });
  // A successful spawn resets the backoff once the process stays up for a bit.
  setTimeout(() => {
    if (child === spawnedChild) attempt = 0;
  }, 30000).unref?.();
}

async function pollHostPresence() {
  if (stopped || pingInFlight || !FOLLOW_HOST_PRESENCE || !mcProtocol) return;
  pingInFlight = true;
  try {
    const online = await pingHostOnline();
    if (stopped || online === null) return;
    if (online) {
      if (offlineSince !== null) {
        console.error(`[executor-supervisor] host ${HOST_PLAYER} back online; keeping Companion connected`);
      }
      offlineSince = null;
      if (!child && !restartTimer) {
        console.error(`[executor-supervisor] host ${HOST_PLAYER} detected online -> starting Companion`);
        start();
      }
    } else {
      if (child && !stoppingForHostOffline) {
        const now = Date.now();
        if (offlineSince === null) {
          offlineSince = now;
          console.error(
            `[executor-supervisor] host ${HOST_PLAYER} offline; disconnecting Companion in ${Math.round(OFFLINE_GRACE_MS / 1000)}s if still away`,
          );
        } else if (now - offlineSince >= OFFLINE_GRACE_MS) {
          stoppingForHostOffline = true;
          offlineSince = null;
          clearRestartTimer();
          console.error(
            `[executor-supervisor] host ${HOST_PLAYER} offline > ${Math.round(OFFLINE_GRACE_MS / 1000)}s -> disconnecting Companion`,
          );
          terminateChild(child, 'SIGTERM');
        }
      } else if (!child && !standbyLogged) {
        standbyLogged = true;
        console.error(
          `[executor-supervisor] standby: waiting for host ${HOST_PLAYER} to join ${MC_HOST}:${MC_PORT}...`,
        );
      }
    }
  } finally {
    pingInFlight = false;
  }
}

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    stopped = true;
    clearRestartTimer();
    if (child) terminateChild(child, signal);
    else process.exit(0);
  });
}

if (FOLLOW_HOST_PRESENCE && mcProtocol) {
  console.error(
    `[executor-supervisor] FOLLOW_HOST_PRESENCE=true (host=${HOST_PLAYER}, poll=${POLL_MS}ms, grace=${OFFLINE_GRACE_MS}ms)`,
  );
  await pollHostPresence();
  setInterval(() => {
    void pollHostPresence();
  }, POLL_MS);
} else {
  start();
}
