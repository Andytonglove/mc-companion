#!/usr/bin/env node
// Source RCON client for the mc-companion dedicated servers.
//
// Wire format (little-endian):
//   int32 length | int32 requestId | int32 type | payload (UTF-8) | NUL | NUL
//   length covers requestId + type + payload + the two trailing NUL bytes.
// Types: 3 = auth request, 2 = command request / auth response, 0 = response.
// A failed auth answers with requestId -1.
//
// This module is both a library (rconCommand) and a CLI:
//   node tools/rcon.mjs --password-file .server/server.properties "list"
//
// Password precedence: explicit `password` option > MC_RCON_PASSWORD > passwordFile.
// The password value is never logged or included in errors.
//
// The helper exists only for controlled dedicated-server administration. It is
// not exposed to the LLM and must not be pointed at a server you do not own.

import net from 'node:net';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

export const PACKET_TYPE = Object.freeze({
  RESPONSE: 0,
  COMMAND: 2,
  AUTH: 3,
});

const DEFAULT_HOST = '127.0.0.1';
const DEFAULT_PORT = 25575;
const DEFAULT_TIMEOUT_MS = 5000;
const DEFAULT_QUIET_MS = 120;
const MAX_PACKET_BYTES = 16 * 1024 * 1024;

export class RconError extends Error {
  constructor(message, code = 'RCON_ERROR') {
    super(message);
    this.name = 'RconError';
    this.code = code;
  }
}

export class RconAuthError extends RconError {
  constructor(message = 'RCON authentication failed (password rejected; value not logged)') {
    super(message, 'RCON_AUTH_FAILED');
    this.name = 'RconAuthError';
  }
}

export class RconTimeoutError extends RconError {
  constructor(message) {
    super(message, 'RCON_TIMEOUT');
    this.name = 'RconTimeoutError';
  }
}

/** Encode one RCON packet (without the outer TCP framing). */
export function encodePacket(requestId, type, payload) {
  const body = Buffer.from(String(payload ?? ''), 'utf8');
  const length = 4 + 4 + body.length + 2;
  const buffer = Buffer.alloc(4 + length);
  buffer.writeInt32LE(length, 0);
  buffer.writeInt32LE(requestId | 0, 4);
  buffer.writeInt32LE(type | 0, 8);
  body.copy(buffer, 12);
  buffer[12 + body.length] = 0;
  buffer[13 + body.length] = 0;
  return buffer;
}

/**
 * Parse the Java .properties subset used by server.properties.
 * Supports `key=value` / `key: value`, escaped separators (`\:`, `\=`),
 * `\\`, `\n`, `\t`, `\r`, `\uXXXX`, comments (#, !) and blank lines.
 * Line continuations are not implemented (not used by the managed files).
 */
export function parseProperties(text) {
  const result = {};
  const lines = String(text ?? '').replace(/\r\n?/g, '\n').split('\n');
  for (const raw of lines) {
    const line = raw.trim();
    if (line === '' || line.startsWith('#') || line.startsWith('!')) continue;
    let sep = -1;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (ch === '\\') { i += 1; continue; }
      if (ch === '=' || ch === ':') { sep = i; break; }
    }
    let key;
    let value;
    if (sep === -1) {
      key = line;
      value = '';
    } else {
      key = line.slice(0, sep).trim();
      value = line.slice(sep + 1).trim();
    }
    result[unescapeProperty(key)] = unescapeProperty(value);
  }
  return result;
}

function unescapeProperty(value) {
  let out = '';
  for (let i = 0; i < value.length; i += 1) {
    const ch = value[i];
    if (ch !== '\\') { out += ch; continue; }
    const next = value[i + 1];
    if (next === undefined) { out += '\\'; break; }
    i += 1;
    switch (next) {
      case 'n': out += '\n'; break;
      case 't': out += '\t'; break;
      case 'r': out += '\r'; break;
      case 'f': out += '\f'; break;
      case 'u': {
        const hex = value.slice(i + 1, i + 5);
        if (/^[0-9a-fA-F]{4}$/.test(hex)) {
          out += String.fromCharCode(parseInt(hex, 16));
          i += 4;
        } else {
          out += 'u';
        }
        break;
      }
      default: out += next;
    }
  }
  return out;
}

/**
 * Read the RCON password from a server.properties file.
 * Throws (without ever echoing the value) when the key is missing/empty.
 */
export function readRconPasswordFromProperties(filePath) {
  let text;
  try {
    text = fs.readFileSync(filePath, 'utf8');
  } catch (error) {
    throw new RconError(`cannot read RCON properties file ${filePath}: ${error.code ?? error.message}`, 'RCON_CONFIG');
  }
  const properties = parseProperties(text);
  const password = properties['rcon.password'];
  if (typeof password !== 'string' || password.length === 0) {
    throw new RconError(`no non-empty rcon.password key in ${filePath}`, 'RCON_CONFIG');
  }
  return password;
}

/**
 * Read a password file. The file may either be a server.properties file
 * (containing rcon.password) or a raw one-line password file.
 */
export function readPasswordFile(filePath) {
  let text;
  try {
    text = fs.readFileSync(filePath, 'utf8');
  } catch (error) {
    throw new RconError(`cannot read RCON password file ${filePath}: ${error.code ?? error.message}`, 'RCON_CONFIG');
  }
  if (/^[ \t]*rcon\.password[ \t]*[:=]/m.test(text)) {
    return readRconPasswordFromProperties(filePath);
  }
  if (/^[ \t]*[A-Za-z0-9_.-]+[ \t]*[:=]/m.test(text)) {
    throw new RconError(`password file ${filePath} looks like a properties file without rcon.password`, 'RCON_CONFIG');
  }
  const trimmed = text.trim();
  if (trimmed === '') {
    throw new RconError(`password file ${filePath} is empty`, 'RCON_CONFIG');
  }
  return trimmed;
}

/** Resolve the password with the documented precedence; never returns an empty value. */
export function resolveRconPassword({ password, passwordFile } = {}, env = process.env) {
  if (typeof password === 'string' && password.length > 0) return password;
  const envPassword = env.MC_RCON_PASSWORD;
  if (typeof envPassword === 'string' && envPassword.length > 0) return envPassword;
  if (typeof passwordFile === 'string' && passwordFile.length > 0) {
    return readPasswordFile(passwordFile);
  }
  throw new RconError(
    'no RCON password: pass { password } / { passwordFile } or set MC_RCON_PASSWORD',
    'RCON_NO_PASSWORD',
  );
}

function normalizePort(port) {
  const value = Number(port ?? DEFAULT_PORT);
  if (!Number.isInteger(value) || value < 1 || value > 65535) {
    throw new RconError(`invalid RCON port: ${String(port)}`, 'RCON_ARGUMENT');
  }
  return value;
}

/**
 * Execute one RCON command.
 *
 * @param {object} options
 * @param {string} [options.host] default 127.0.0.1
 * @param {number} [options.port] default 25575
 * @param {string} [options.password] explicit password (highest precedence)
 * @param {string} [options.passwordFile] server.properties or raw password file
 * @param {string} options.command command body (sent as one packet)
 * @param {number} [options.timeoutMs] total timeout, default 5000
 * @param {number} [options.quietMs] quiet window after the last response packet, default 120
 * @returns {Promise<string>} concatenated multi-packet response text
 */
export async function rconCommand(options = {}) {
  const host = options.host ?? DEFAULT_HOST;
  const port = normalizePort(options.port);
  const password = resolveRconPassword(options);
  const command = String(options.command ?? '');
  if (command.length === 0) {
    throw new RconError('empty RCON command', 'RCON_ARGUMENT');
  }
  const timeoutMs = Number.isFinite(options.timeoutMs) ? options.timeoutMs : DEFAULT_TIMEOUT_MS;
  const quietMs = Number.isFinite(options.quietMs) ? options.quietMs : DEFAULT_QUIET_MS;
  const AUTH_ID = 1;
  const COMMAND_ID = 2;

  return new Promise((resolve, reject) => {
    let socket;
    let settled = false;
    let phase = 'connecting';
    let buffer = Buffer.alloc(0);
    let quietTimer = null;
    let totalTimer = null;
    const chunks = [];

    const cleanup = (error, value) => {
      if (settled) return;
      settled = true;
      if (quietTimer) clearTimeout(quietTimer);
      if (totalTimer) clearTimeout(totalTimer);
      if (socket) socket.destroy();
      if (error) reject(error);
      else resolve(value);
    };

    totalTimer = setTimeout(() => {
      cleanup(new RconTimeoutError(`RCON timeout after ${timeoutMs}ms (host ${host}:${port})`));
    }, timeoutMs);

    try {
      socket = net.createConnection({ host, port });
    } catch (error) {
      cleanup(new RconError(`cannot open RCON connection to ${host}:${port}: ${error.code ?? error.message}`, 'RCON_CONNECT'));
      return;
    }
    socket.setNoDelay(true);

    socket.on('connect', () => {
      phase = 'auth';
      socket.write(encodePacket(AUTH_ID, PACKET_TYPE.AUTH, password));
    });

    socket.on('data', (data) => {
      if (settled) return;
      buffer = Buffer.concat([buffer, data]);
      while (buffer.length >= 4) {
        const length = buffer.readInt32LE(0);
        if (length < 10 || length > MAX_PACKET_BYTES) {
          cleanup(new RconError(`invalid RCON packet length ${length}`, 'RCON_PROTOCOL'));
          return;
        }
        if (buffer.length < 4 + length) return;
        const packet = buffer.subarray(4, 4 + length);
        buffer = buffer.subarray(4 + length);
        const requestId = packet.readInt32LE(0);
        const type = packet.readInt32LE(4);
        let end = packet.length;
        while (end > 8 && packet[end - 1] === 0) end -= 1;
        const text = packet.subarray(8, end).toString('utf8');

        if (phase === 'auth') {
          if (requestId === -1) {
            cleanup(new RconAuthError());
            return;
          }
          if (requestId !== AUTH_ID) continue;
          if (type !== PACKET_TYPE.COMMAND && type !== PACKET_TYPE.RESPONSE) continue;
          phase = 'command';
          socket.write(encodePacket(COMMAND_ID, PACKET_TYPE.COMMAND, command));
          continue;
        }

        if (phase === 'command') {
          if (requestId !== COMMAND_ID) continue;
          if (type !== PACKET_TYPE.RESPONSE) continue;
          chunks.push(text);
          if (quietTimer) clearTimeout(quietTimer);
          quietTimer = setTimeout(() => {
            cleanup(null, chunks.join(''));
          }, quietMs);
        }
      }
    });

    socket.on('error', (error) => {
      cleanup(new RconError(
        `RCON connection error (${host}:${port}): ${error.code ?? error.message}`,
        'RCON_CONNECT',
      ));
    });

    socket.on('close', () => {
      if (settled) return;
      if (phase === 'command' && chunks.length > 0) {
        cleanup(null, chunks.join(''));
        return;
      }
      cleanup(new RconError(`RCON connection to ${host}:${port} closed before a response`, 'RCON_CLOSED'));
    });
  });
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function usage() {
  return [
    'Usage: node tools/rcon.mjs [options] "command"',
    '',
    'Options:',
    '  --host <host>            default 127.0.0.1',
    '  --port <port>            default 25575',
    '  --password-file <path>   server.properties or raw password file',
    '  --password <value>       discouraged: exposes the secret in shell history',
    '  --timeout-ms <ms>        total timeout, default 5000',
    '  --quiet-ms <ms>          quiet window after last response, default 120',
    '  --help',
    '',
    'Precedence: --password > MC_RCON_PASSWORD > --password-file.',
    'The password is never printed. The helper is for the loopback dedicated',
    'servers only; it must not be handed to the LLM.',
  ].join('\n');
}

export function parseRconCliArgs(argv) {
  const options = { host: DEFAULT_HOST, port: DEFAULT_PORT, commandParts: [] };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const takeValue = () => {
      const next = argv[i + 1];
      if (next === undefined) throw new RconError(`missing value for ${arg}`, 'RCON_ARGUMENT');
      i += 1;
      return next;
    };
    if (arg === '--help' || arg === '-h') options.help = true;
    else if (arg === '--host') options.host = takeValue();
    else if (arg === '--port') options.port = Number(takeValue());
    else if (arg === '--password-file') options.passwordFile = takeValue();
    else if (arg === '--password') options.password = takeValue();
    else if (arg === '--timeout-ms') options.timeoutMs = Number(takeValue());
    else if (arg === '--quiet-ms') options.quietMs = Number(takeValue());
    else if (arg.startsWith('-')) throw new RconError(`unknown option ${arg}`, 'RCON_ARGUMENT');
    else options.commandParts.push(arg);
  }
  options.command = options.commandParts.join(' ');
  return options;
}

export async function rconMain(argv = process.argv.slice(2)) {
  const options = parseRconCliArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }
  if (!options.command) {
    throw new RconError('missing command (see --help)', 'RCON_ARGUMENT');
  }
  const response = await rconCommand({
    host: options.host,
    port: options.port,
    password: options.password,
    passwordFile: options.passwordFile,
    command: options.command,
    timeoutMs: options.timeoutMs,
    quietMs: options.quietMs,
  });
  if (response.length > 0) process.stdout.write(`${response}\n`);
  return 0;
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  rconMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`rcon: ${error.message}\n`);
    process.exitCode = 1;
  });
}
