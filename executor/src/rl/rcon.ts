/**
 * Minimal Source RCON client (AGENT_REPRODUCTION_SPEC.md section 10.1).
 *
 * Only the controlled training server uses this helper; it is never exposed to
 * the LLM. Wire format: little-endian int32 length prefix, int32 request id,
 * int32 type, NUL-terminated ASCII/UTF-8 payload and a trailing NUL.
 *
 * Types: 3 = SERVERDATA_AUTH, 2 = SERVERDATA_EXECCOMMAND (and the auth
 * response type), 0 = SERVERDATA_RESPONSE_VALUE. Authentication failure is
 * signalled by a response id of -1.
 *
 * A fresh TCP connection (connect + authenticate) is created for every
 * command; that overhead keeps advancing game ticks and is one source of the
 * variable-step timing documented in section 10.4. Responses may span several
 * packets and are concatenated; the command ends when the peer has been quiet
 * for `quietWindowMs` (default 120 ms) or after a 5 s total timeout.
 *
 * The password is never logged and never included in error messages.
 */
import net from 'node:net';

export const RCON_TYPE_AUTH = 3;
export const RCON_TYPE_EXEC = 2;
export const RCON_TYPE_RESPONSE = 0;
export const RCON_TYPE_AUTH_RESPONSE = 2;

export const DEFAULT_RCON_TIMEOUT_MS = 5000;
export const DEFAULT_RCON_QUIET_WINDOW_MS = 120;

export interface RconCommandOptions {
  host: string;
  port: number;
  password: string;
  command: string;
  /** Total time budget for connect + auth + command. Default 5000 ms. */
  timeoutMs?: number;
  /** Silence that marks the end of a multi-packet response. Default 120 ms. */
  quietWindowMs?: number;
}

/** Injectable port used by the RL controller (faked in tests). */
export interface RconPort {
  command(opts: RconCommandOptions): Promise<string>;
}

export type RconErrorCode = 'RCON_TIMEOUT' | 'RCON_AUTH' | 'RCON_IO' | 'RCON_PROTOCOL';

export class RconError extends Error {
  readonly code: RconErrorCode;

  constructor(code: RconErrorCode, message: string) {
    super(message);
    this.name = 'RconError';
    this.code = code;
  }
}

export interface RconPacket {
  id: number;
  type: number;
  payload: string;
}

/** Encodes one RCON packet (length prefix + id + type + payload + 2 NULs). */
export function encodeRconPacket(id: number, type: number, payload: string): Buffer {
  const body = Buffer.from(payload, 'utf8');
  const length = 4 + 4 + body.length + 2;
  const packet = Buffer.allocUnsafe(4 + length);
  packet.writeInt32LE(length, 0);
  packet.writeInt32LE(id, 4);
  packet.writeInt32LE(type, 8);
  body.copy(packet, 12);
  packet.writeUInt8(0, 12 + body.length);
  packet.writeUInt8(0, 13 + body.length);
  return packet;
}

const MAX_PACKET_BYTES = 4 * 1024 * 1024;

/** Length-prefixed receive buffering; splits concatenated/partial packets. */
export class RconPacketReader {
  private buffer: Buffer = Buffer.alloc(0);

  push(chunk: Buffer): RconPacket[] {
    this.buffer = this.buffer.length === 0 ? chunk : Buffer.concat([this.buffer, chunk]);
    const packets: RconPacket[] = [];
    for (;;) {
      if (this.buffer.length < 4) break;
      const length = this.buffer.readInt32LE(0);
      if (length < 10 || length > MAX_PACKET_BYTES) {
        throw new RconError('RCON_PROTOCOL', `invalid rcon packet length: ${length}`);
      }
      if (this.buffer.length < 4 + length) break;
      const packet = this.buffer.subarray(0, 4 + length);
      this.buffer = this.buffer.subarray(4 + length);
      const id = packet.readInt32LE(4);
      const type = packet.readInt32LE(8);
      const payload = packet.subarray(12, 4 + length - 2).toString('utf8');
      packets.push({ id, type, payload });
    }
    return packets;
  }
}

function authFailure(): RconError {
  return new RconError('RCON_AUTH', 'rcon authentication failed');
}

/**
 * Runs one command over a fresh authenticated connection. Never logs or echoes
 * the password; callers must treat the returned text as untrusted server data.
 */
export function rconCommand(opts: RconCommandOptions): Promise<string> {
  const timeoutMs = opts.timeoutMs ?? DEFAULT_RCON_TIMEOUT_MS;
  const quietWindowMs = opts.quietWindowMs ?? DEFAULT_RCON_QUIET_WINDOW_MS;
  const authId = 1;
  const execId = 2;

  return new Promise<string>((resolve, reject) => {
    let settled = false;
    let authed = false;
    let receivedResponse = false;
    let response = '';
    let quietTimer: NodeJS.Timeout | null = null;

    const reader = new RconPacketReader();
    const socket = net.createConnection({ host: opts.host, port: opts.port });
    socket.setNoDelay(true);

    const clearTimers = (): void => {
      if (quietTimer) {
        clearTimeout(quietTimer);
        quietTimer = null;
      }
      clearTimeout(totalTimer);
    };

    const finish = (): void => {
      if (settled) return;
      settled = true;
      clearTimers();
      socket.destroy();
      resolve(response.replace(/\0+$/, ''));
    };

    const fail = (err: RconError): void => {
      if (settled) return;
      settled = true;
      clearTimers();
      socket.destroy();
      reject(err);
    };

    const totalTimer = setTimeout(() => {
      fail(new RconError('RCON_TIMEOUT', `rcon command timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    totalTimer.unref?.();

    const armQuietWindow = (): void => {
      if (quietTimer) clearTimeout(quietTimer);
      quietTimer = setTimeout(finish, quietWindowMs);
      quietTimer.unref?.();
    };

    socket.on('connect', () => {
      socket.write(encodeRconPacket(authId, RCON_TYPE_AUTH, opts.password));
    });

    socket.on('data', (chunk: Buffer) => {
      let packets: RconPacket[];
      try {
        packets = reader.push(chunk);
      } catch (err) {
        fail(err instanceof RconError ? err : new RconError('RCON_PROTOCOL', 'rcon packet parse failed'));
        return;
      }
      for (const packet of packets) {
        if (!authed) {
          if (packet.id === -1) {
            fail(authFailure());
            return;
          }
          if (packet.type === RCON_TYPE_AUTH_RESPONSE) {
            authed = true;
            socket.write(encodeRconPacket(execId, RCON_TYPE_EXEC, opts.command));
          } else if (packet.type === RCON_TYPE_RESPONSE) {
            // Some servers answer with a response-value packet during auth.
            continue;
          } else {
            fail(new RconError('RCON_PROTOCOL', `unexpected rcon packet type during auth: ${packet.type}`));
            return;
          }
          continue;
        }
        if (packet.type === RCON_TYPE_RESPONSE) {
          receivedResponse = true;
          response += packet.payload;
          armQuietWindow();
        }
      }
    });

    socket.on('error', (err: Error) => {
      fail(new RconError('RCON_IO', `rcon connection error: ${err.message}`));
    });

    socket.on('close', () => {
      if (settled) return;
      if (!authed) {
        fail(authFailure());
        return;
      }
      if (receivedResponse) {
        finish();
        return;
      }
      fail(new RconError('RCON_PROTOCOL', 'rcon connection closed before a response was received'));
    });
  });
}

/** Default injectable port for the RL controller. */
export const defaultRconPort: RconPort = {
  command: rconCommand,
};
