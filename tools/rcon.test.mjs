import assert from 'node:assert/strict';
import net from 'node:net';
import test from 'node:test';
import { PACKET_TYPE, RconAuthError, RconClient, encodePacket } from './rcon.mjs';

function startFakeRconServer({ password = 'secret', replyToSentinel = true, dropAfterCommands = Infinity } = {}) {
  let connections = 0;
  let commandsHandled = 0;
  const sockets = new Set();

  const server = net.createServer((socket) => {
    connections += 1;
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    let buf = Buffer.alloc(0);
    socket.on('data', (chunk) => {
      buf = Buffer.concat([buf, chunk]);
      while (buf.length >= 4) {
        const len = buf.readInt32LE(0);
        if (buf.length < 4 + len) return;
        const pkt = buf.subarray(4, 4 + len);
        buf = buf.subarray(4 + len);
        const reqId = pkt.readInt32LE(0);
        const type = pkt.readInt32LE(4);
        let end = pkt.length;
        while (end > 8 && pkt[end - 1] === 0) end -= 1;
        const body = pkt.subarray(8, end).toString('utf8');

        if (type === PACKET_TYPE.AUTH) {
          if (body === password) {
            socket.write(encodePacket(reqId, PACKET_TYPE.COMMAND, ''));
          } else {
            socket.write(encodePacket(-1, PACKET_TYPE.COMMAND, ''));
          }
          continue;
        }
        if (type === PACKET_TYPE.COMMAND) {
          commandsHandled += 1;
          if (commandsHandled === dropAfterCommands) {
            socket.destroy();
            return;
          }
          socket.write(encodePacket(reqId, PACKET_TYPE.RESPONSE, `ok:${body}`));
          continue;
        }
        if (replyToSentinel) {
          socket.write(encodePacket(reqId, PACKET_TYPE.RESPONSE, `Unknown request ${type}`));
        }
      }
    });
  });

  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolve({
        port,
        get connections() { return connections; },
        get commandsHandled() { return commandsHandled; },
        close: () => new Promise((done) => {
          for (const s of sockets) s.destroy();
          server.close(done);
        }),
      });
    });
  });
}

test('RconClient reuses one TCP connection and resolves quickly via sentinel', async () => {
  const srv = await startFakeRconServer({ replyToSentinel: true });
  const client = new RconClient({ host: '127.0.0.1', port: srv.port, password: 'secret', quietMs: 200, useSentinel: true });
  try {
    const start = Date.now();
    const results = await Promise.all([
      client.send('cmd1'),
      client.send('cmd2'),
      client.send('cmd3'),
      client.send('cmd4'),
      client.send('cmd5'),
    ]);
    const elapsed = Date.now() - start;
    assert.deepEqual(results, ['ok:cmd1', 'ok:cmd2', 'ok:cmd3', 'ok:cmd4', 'ok:cmd5']);
    assert.equal(srv.connections, 1);
    assert.ok(elapsed < 150, `expected sentinel fast-path <150ms, got ${elapsed}ms`);
  } finally {
    client.close();
    await srv.close();
  }
});

test('RconClient default mode (no sentinel) reuses one socket and resolves cleanly', async () => {
  const srv = await startFakeRconServer({ replyToSentinel: false });
  const client = new RconClient({ host: '127.0.0.1', port: srv.port, password: 'secret', quietMs: 12 });
  try {
    const out1 = await client.send('ping');
    const out2 = await client.send('pong');
    assert.equal(out1, 'ok:ping');
    assert.equal(out2, 'ok:pong');
    assert.equal(srv.connections, 1);
  } finally {
    client.close();
    await srv.close();
  }
});

test('RconClient reconnects automatically if the server drops an idle socket', async () => {
  const srv = await startFakeRconServer({ dropAfterCommands: 2 });
  const client = new RconClient({ host: '127.0.0.1', port: srv.port, password: 'secret' });
  try {
    assert.equal(await client.send('first'), 'ok:first');
    // Second command hits dropAfterCommands=2 -> client transparently reconnects and retries once.
    assert.equal(await client.send('second'), 'ok:second');
    assert.equal(srv.connections, 2);
  } finally {
    client.close();
    await srv.close();
  }
});

test('RconClient rejects with RconAuthError on bad password', async () => {
  const srv = await startFakeRconServer({ password: 'right' });
  const client = new RconClient({ host: '127.0.0.1', port: srv.port, password: 'wrong' });
  try {
    await assert.rejects(() => client.send('list'), RconAuthError);
  } finally {
    client.close();
    await srv.close();
  }
});
