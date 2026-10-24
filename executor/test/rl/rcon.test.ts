import assert from 'node:assert/strict';
import net from 'node:net';
import test from 'node:test';
import {
  RCON_TYPE_AUTH,
  RCON_TYPE_AUTH_RESPONSE,
  RCON_TYPE_EXEC,
  RCON_TYPE_RESPONSE,
  RconError,
  RconPacketReader,
  encodeRconPacket,
  rconCommand,
  type RconPacket,
} from '../../src/rl/rcon.js';

interface FakeServer {
  port: number;
  connections: number;
  close: () => Promise<void>;
  received: RconPacket[];
}

type Handler = (packet: RconPacket, socket: net.Socket) => void;

async function startServer(handler: Handler): Promise<FakeServer> {
  const state: FakeServer = {
    port: 0,
    connections: 0,
    received: [],
    close: async () => undefined,
  };
  const server = net.createServer((socket) => {
    state.connections += 1;
    const reader = new RconPacketReader();
    socket.on('data', (chunk: Buffer) => {
      for (const packet of reader.push(chunk)) {
        state.received.push(packet);
        handler(packet, socket);
      }
    });
    socket.on('error', () => undefined);
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => resolve());
  });
  const address = server.address();
  state.port = typeof address === 'object' && address ? address.port : 0;
  state.close = () =>
    new Promise<void>((resolve) => {
      server.close(() => resolve());
    });
  return state;
}

const authOk = (packet: RconPacket, socket: net.Socket): void => {
  if (packet.type === RCON_TYPE_AUTH) {
    socket.write(encodeRconPacket(packet.id, RCON_TYPE_AUTH_RESPONSE, ''));
  }
};

test('rcon authenticates, runs a command and returns the payload', async () => {
  const server = await startServer((packet, socket) => {
    if (packet.type === RCON_TYPE_AUTH) {
      socket.write(encodeRconPacket(packet.id, RCON_TYPE_AUTH_RESPONSE, ''));
      return;
    }
    if (packet.type === RCON_TYPE_EXEC) {
      socket.write(encodeRconPacket(packet.id, RCON_TYPE_RESPONSE, 'There are 0 of a max of 20 players online'));
    }
  });
  try {
    const output = await rconCommand({
      host: '127.0.0.1',
      port: server.port,
      password: 'secret-password',
      command: 'list',
      quietWindowMs: 30,
    });
    assert.equal(output, 'There are 0 of a max of 20 players online');
    assert.equal(server.received[0]?.type, RCON_TYPE_AUTH);
    assert.equal(server.received[0]?.payload, 'secret-password');
    assert.equal(server.received[1]?.type, RCON_TYPE_EXEC);
    assert.equal(server.received[1]?.payload, 'list');
  } finally {
    await server.close();
  }
});

test('rcon concatenates multi-packet responses', async () => {
  const server = await startServer((packet, socket) => {
    if (packet.type === RCON_TYPE_AUTH) {
      socket.write(encodeRconPacket(packet.id, RCON_TYPE_AUTH_RESPONSE, ''));
      return;
    }
    socket.write(encodeRconPacket(packet.id, RCON_TYPE_RESPONSE, 'first '));
    socket.write(encodeRconPacket(packet.id, RCON_TYPE_RESPONSE, 'second'));
  });
  try {
    const output = await rconCommand({
      host: '127.0.0.1',
      port: server.port,
      password: 'pw',
      command: 'data get entity abc Health',
      quietWindowMs: 30,
    });
    assert.equal(output, 'first second');
  } finally {
    await server.close();
  }
});

test('rcon buffers responses split across TCP chunks', async () => {
  const server = await startServer((packet, socket) => {
    if (packet.type === RCON_TYPE_AUTH) {
      socket.write(encodeRconPacket(packet.id, RCON_TYPE_AUTH_RESPONSE, ''));
      return;
    }
    const response = encodeRconPacket(packet.id, RCON_TYPE_RESPONSE, 'split-payload');
    socket.write(response.subarray(0, 5));
    setTimeout(() => socket.write(response.subarray(5)), 10);
  });
  try {
    const output = await rconCommand({
      host: '127.0.0.1',
      port: server.port,
      password: 'pw',
      command: 'list',
      quietWindowMs: 40,
    });
    assert.equal(output, 'split-payload');
  } finally {
    await server.close();
  }
});

test('rcon reports auth failure without leaking the password', async () => {
  const password = 'do-not-leak-this-password';
  const server = await startServer((packet, socket) => {
    if (packet.type === RCON_TYPE_AUTH) {
      socket.write(encodeRconPacket(-1, RCON_TYPE_AUTH_RESPONSE, ''));
    }
  });
  try {
    await assert.rejects(
      rconCommand({ host: '127.0.0.1', port: server.port, password, command: 'list', quietWindowMs: 30 }),
      (err: unknown) => {
        assert.ok(err instanceof RconError);
        assert.equal(err.code, 'RCON_AUTH');
        assert.ok(!err.message.includes(password), 'the password must never appear in errors');
        return true;
      },
    );
  } finally {
    await server.close();
  }
});

test('rcon enforces the total timeout without leaking the password', async () => {
  const password = 'timeout-password';
  const server = await startServer(() => undefined); // never answers
  try {
    const startedAt = Date.now();
    await assert.rejects(
      rconCommand({ host: '127.0.0.1', port: server.port, password, command: 'list', timeoutMs: 150 }),
      (err: unknown) => {
        assert.ok(err instanceof RconError);
        assert.equal(err.code, 'RCON_TIMEOUT');
        assert.ok(!err.message.includes(password));
        return true;
      },
    );
    assert.ok(Date.now() - startedAt >= 100);
  } finally {
    await server.close();
  }
});

test('rcon opens a fresh connection for every command', async () => {
  const server = await startServer((packet, socket) => {
    if (packet.type === RCON_TYPE_AUTH) {
      socket.write(encodeRconPacket(packet.id, RCON_TYPE_AUTH_RESPONSE, ''));
      return;
    }
    socket.write(encodeRconPacket(packet.id, RCON_TYPE_RESPONSE, 'ok'));
  });
  try {
    for (let i = 0; i < 2; i += 1) {
      const output = await rconCommand({
        host: '127.0.0.1',
        port: server.port,
        password: 'pw',
        command: `list ${i}`,
        quietWindowMs: 20,
      });
      assert.equal(output, 'ok');
    }
    assert.equal(server.connections, 2);
  } finally {
    await server.close();
  }
});

test('packet encoding and the receive reader round-trip', () => {
  const packet = encodeRconPacket(7, RCON_TYPE_RESPONSE, 'hello');
  assert.equal(packet.readInt32LE(0), packet.length - 4);
  const reader = new RconPacketReader();
  const parsed = reader.push(packet);
  assert.deepEqual(parsed, [{ id: 7, type: RCON_TYPE_RESPONSE, payload: 'hello' }]);
  // Concatenated packets in one chunk.
  const two = Buffer.concat([encodeRconPacket(1, RCON_TYPE_RESPONSE, 'a'), encodeRconPacket(2, RCON_TYPE_RESPONSE, 'b')]);
  assert.deepEqual(reader.push(two), [
    { id: 1, type: RCON_TYPE_RESPONSE, payload: 'a' },
    { id: 2, type: RCON_TYPE_RESPONSE, payload: 'b' },
  ]);
});
