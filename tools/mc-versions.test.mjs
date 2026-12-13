import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_MC_VERSION,
  PINNED_SERVER_RELEASES,
  requiredJavaMajorForVersion,
  resolveServerRelease,
} from './mc-versions.mjs';

test('requiredJavaMajorForVersion maps 1.18..26.1 accurately', () => {
  assert.equal(requiredJavaMajorForVersion('1.20.4'), 17);
  assert.equal(requiredJavaMajorForVersion('1.20.6'), 21);
  assert.equal(requiredJavaMajorForVersion('1.21.6'), 21);
  assert.equal(requiredJavaMajorForVersion('1.21.11'), 21);
  assert.equal(requiredJavaMajorForVersion('26.1'), 25);
});

test('resolveServerRelease returns pinned 1.21.6 offline without network', async () => {
  let fetched = false;
  const rel = await resolveServerRelease(DEFAULT_MC_VERSION, {
    fetchJson: async () => {
      fetched = true;
      throw new Error('should not fetch for pinned release');
    },
  });
  assert.equal(fetched, false);
  assert.deepEqual(rel, PINNED_SERVER_RELEASES['1.21.6']);
});

test('resolveServerRelease resolves 26.1 from official Mojang manifest structure', async () => {
  const rel = await resolveServerRelease('26.1', {
    fetchJson: async (url) => {
      if (url.includes('version_manifest_v2.json')) {
        return {
          versions: [
            { id: '26.1', url: 'https://piston-meta.mojang.com/v1/packages/abc/26.1.json' },
          ],
        };
      }
      return {
        javaVersion: { majorVersion: 25 },
        downloads: {
          server: {
            url: 'https://piston-data.mojang.com/v1/objects/deadbeef/server.jar',
            sha1: 'deadbeef',
            size: 61234567,
          },
        },
      };
    },
  });
  assert.deepEqual(rel, {
    version: '26.1',
    url: 'https://piston-data.mojang.com/v1/objects/deadbeef/server.jar',
    sha1: 'deadbeef',
    size: 61234567,
    javaMajor: 25,
  });
});

test('resolveServerRelease rejects unknown Minecraft version', async () => {
  await assert.rejects(
    () =>
      resolveServerRelease('99.99', {
        fetchJson: async () => ({ versions: [] }),
      }),
    /not found in official Mojang manifest/,
  );
});
