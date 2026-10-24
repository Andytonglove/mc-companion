/**
 * Minimal live probe: connect to the configured Minecraft server, wait for
 * spawn, print a compact JSON snapshot and disconnect. Read-only.
 *
 * Usage:
 *   MC_HOST=127.0.0.1 MC_PORT=25566 MC_USERNAME=Companion MC_AUTH=offline \
 *   node dist/src/probe/observe.js
 *
 * It uses the same config loader as the executor so a probe cannot silently
 * connect with different credentials/ports than the bot.
 */
import { createBot } from 'mineflayer';
import { loadConfig, ConfigError } from '../config.js';

interface ProbeSnapshot {
  ok: boolean;
  username: string;
  version: string;
  position: { x: number; y: number; z: number } | null;
  health: number | null;
  food: number | null;
  dimension: string | null;
  inventory: { name: string; count: number }[];
  nearbyEntities: { id: number; name: string; distance: number }[];
  hostVisible: boolean;
  elapsedMs: number;
}

async function main(): Promise<void> {
  let config;
  try {
    config = loadConfig();
  } catch (err) {
    if (err instanceof ConfigError) {
      console.error(JSON.stringify({ ok: false, problems: err.problems }, null, 2));
      process.exitCode = 2;
      return;
    }
    throw err;
  }

  const started = Date.now();
  const options: Parameters<typeof createBot>[0] = {
    host: config.mc.host,
    port: config.mc.port,
    username: config.mc.username,
    auth: config.mc.auth === 'microsoft' ? 'microsoft' : 'offline',
  };
  if (config.mc.version) options.version = config.mc.version;

  const bot = createBot(options);
  const timeout = setTimeout(() => {
    console.error(JSON.stringify({ ok: false, reason: 'spawn timeout (20s)' }));
    bot.quit();
    process.exitCode = 3;
  }, 20_000);

  bot.once('spawn', () => {
    clearTimeout(timeout);
    // Wait a couple of ticks so the chunk/inventory state is populated.
    bot.waitForTicks(4).then(() => {
      const host = bot.players[config.hostPlayer];
      const snapshot: ProbeSnapshot = {
        ok: true,
        username: bot.username,
        version: bot.version,
        position: bot.entity?.position
          ? { x: bot.entity.position.x, y: bot.entity.position.y, z: bot.entity.position.z }
          : null,
        health: typeof bot.health === 'number' ? bot.health : null,
        food: typeof bot.food === 'number' ? bot.food : null,
        dimension: bot.game?.dimension ?? null,
        inventory: bot.inventory
          .items()
          .map((item) => ({ name: item.name, count: item.count }))
          .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name)),
        nearbyEntities: Object.values(bot.entities)
          .filter((entity) => entity.id !== bot.entity?.id && entity.position)
          .map((entity) => ({
            id: entity.id,
            name: entity.name ?? entity.type ?? 'unknown',
            distance: Number(
              entity.position.distanceTo(bot.entity.position).toFixed(2),
            ),
          }))
          .sort((a, b) => a.distance - b.distance)
          .slice(0, 10),
        hostVisible: Boolean(host?.entity),
        elapsedMs: Date.now() - started,
      };
      console.log(JSON.stringify(snapshot, null, 2));
      bot.quit();
    });
  });

  bot.on('error', (err) => {
    console.error(JSON.stringify({ ok: false, reason: String(err) }));
    process.exitCode = 4;
  });
  bot.on('kicked', (reason) => {
    console.error(JSON.stringify({ ok: false, reason: `kicked: ${String(reason)}` }));
    process.exitCode = 5;
  });
  bot.on('end', () => {
    clearTimeout(timeout);
  });
}

main().catch((err: unknown) => {
  console.error(JSON.stringify({ ok: false, reason: String(err) }));
  process.exitCode = 1;
});
