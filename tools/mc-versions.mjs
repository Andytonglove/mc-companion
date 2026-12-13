// Shared Minecraft version metadata & official Mojang release resolution.
//
// Default remains 1.21.6 (pinned offline with verified SHA1 + size so tests and
// offline `--check` stay deterministic). Any other official release supported
// by Mineflayer (e.g. 1.21.8, 1.21.9, 1.21.11, 26.1) is resolved on demand
// from Mojang's official HTTPS version manifest and verified by SHA1 + size.

import https from 'node:https';

export const DEFAULT_MC_VERSION = '1.21.6';
export const RECOMMENDED_MC_VERSIONS = Object.freeze([
  '1.21.6',
  '1.21.8',
  '1.21.9',
  '1.21.11',
  '26.1',
]);

export const VERSION_MANIFEST_URL = 'https://piston-meta.mojang.com/mc/game/version_manifest_v2.json';

export const PINNED_SERVER_RELEASES = Object.freeze({
  '1.21.6': Object.freeze({
    version: '1.21.6',
    url: 'https://piston-data.mojang.com/v1/objects/6e64dcabba3c01a7271b4fa6bd898483b794c59b/server.jar',
    sha1: '6e64dcabba3c01a7271b4fa6bd898483b794c59b',
    size: 57554576,
    javaMajor: 21,
  }),
});

/**
 * Infer minimum required Java major version for a Minecraft release string.
 *  - 26.x+   -> Java 25
 *  - 1.20.5+ / 1.21.x -> Java 21
 *  - 1.18..1.20.4     -> Java 17
 */
export function requiredJavaMajorForVersion(version) {
  const text = String(version ?? '').trim();
  if (!text) return 21;
  const parts = text.split('.').map((p) => Number.parseInt(p, 10));
  const major = parts[0];
  const minor = parts[1] ?? 0;
  const patch = parts[2] ?? 0;
  if (Number.isInteger(major) && major >= 26) return 25;
  if (major === 1 && (minor > 20 || (minor === 20 && patch >= 5))) return 21;
  if (major === 1 && minor >= 18) return 17;
  return 21;
}

export function fetchHttpsJson(urlString, { maxRedirects = 5, timeoutMs = 30000 } = {}) {
  return new Promise((resolve, reject) => {
    const attempt = (currentUrl, redirectsLeft) => {
      let target;
      try {
        target = new URL(currentUrl);
      } catch {
        reject(new Error(`invalid manifest URL: ${currentUrl}`));
        return;
      }
      if (target.protocol !== 'https:') {
        reject(new Error(`refusing non-https manifest URL: ${currentUrl}`));
        return;
      }
      const req = https.get(
        target,
        { headers: { 'user-agent': 'mc-companion-setup/1.0', accept: 'application/json' }, timeout: timeoutMs },
        (res) => {
          const status = res.statusCode ?? 0;
          if (status >= 300 && status < 400 && res.headers.location) {
            res.resume();
            if (redirectsLeft <= 0) {
              reject(new Error('too many redirects while fetching Mojang manifest'));
              return;
            }
            attempt(new URL(res.headers.location, target).toString(), redirectsLeft - 1);
            return;
          }
          if (status !== 200) {
            res.resume();
            reject(new Error(`manifest request failed: HTTP ${status} ${res.statusMessage ?? ''}`.trim()));
            return;
          }
          const chunks = [];
          res.on('data', (chunk) => chunks.push(chunk));
          res.on('error', reject);
          res.on('end', () => {
            try {
              resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')));
            } catch (err) {
              reject(new Error(`invalid JSON from ${currentUrl}: ${err.message}`));
            }
          });
        },
      );
      req.on('timeout', () => req.destroy(new Error(`manifest request timed out: ${currentUrl}`)));
      req.on('error', reject);
    };
    attempt(urlString, maxRedirects);
  });
}

/**
 * Resolve official Mojang server.jar metadata (`version`, `url`, `sha1`,
 * `size`, `javaMajor`) for `version`. Returns immediately for pinned versions.
 */
export async function resolveServerRelease(version, { fetchJson = fetchHttpsJson } = {}) {
  const targetVersion = String(version ?? '').trim() || DEFAULT_MC_VERSION;
  if (Object.prototype.hasOwnProperty.call(PINNED_SERVER_RELEASES, targetVersion)) {
    return { ...PINNED_SERVER_RELEASES[targetVersion] };
  }
  const manifest = await fetchJson(VERSION_MANIFEST_URL);
  const versions = Array.isArray(manifest?.versions) ? manifest.versions : [];
  const entry = versions.find((v) => v && v.id === targetVersion);
  if (!entry || typeof entry.url !== 'string') {
    throw new Error(
      `Minecraft version ${JSON.stringify(targetVersion)} not found in official Mojang manifest `
      + `(recommended: ${RECOMMENDED_MC_VERSIONS.join(', ')})`,
    );
  }
  const meta = await fetchJson(entry.url);
  const server = meta?.downloads?.server;
  if (!server || typeof server.url !== 'string' || typeof server.sha1 !== 'string' || !Number.isInteger(server.size)) {
    throw new Error(`official manifest for Minecraft ${targetVersion} does not provide a server.jar download`);
  }
  const javaMajor =
    Number.isInteger(meta?.javaVersion?.majorVersion) && meta.javaVersion.majorVersion > 0
      ? meta.javaVersion.majorVersion
      : requiredJavaMajorForVersion(targetVersion);
  return {
    version: targetVersion,
    url: server.url,
    sha1: server.sha1,
    size: server.size,
    javaMajor,
  };
}
