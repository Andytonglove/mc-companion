#!/usr/bin/env node
// Start the Python planner using the LLM provider configured in a DSH desktop
// profile, without copying DSH configuration or API keys into this project.
//
//   node tools/start-planner-dsh.mjs --provider bmb --model deepseek-v4.1-flash
//   node tools/start-planner-dsh.mjs --provider bmb --model ... --check
//   node tools/start-planner-dsh.mjs --provider bmb --model ... --verify
//
// Behaviour:
//   * profile dir: --dsh-profile > DSH_PROFILE_DIR > DSH_HOME/profiles/desktop
//   * app dir: --dsh-app > MC_DSH_APP_DIR > LOCALAPPDATA/... > macOS ... > Linux ...
//   * reads cordis.yml, then shallow-merges cordis.patch.yml (loader patch list)
//   * YAML parser: loaded from the DSH app (js-yaml, else yaml) when available;
//     otherwise a deliberately small internal YAML subset parser is used.
//     The subset supports block mappings/sequences, flow []/{}, quoted and plain
//     scalars, `!!js <expr>` as an opaque string, comments and |/> block scalars.
//     Anchors, aliases, multi-document files, merge keys and complex tags are
//     NOT supported; when the app parser fails, the fallback is used and logged.
//   * provider must be api=openai-completions with a remote https baseURL and
//     no userinfo/query/fragment/custom headers/compat translation
//   * apiKeyEnv is a reference: non-empty environment value wins, otherwise the
//     DSH version-1 refs store (<DSH_HOME>/.credentials.yaml) is consulted
//   * only LLM_BASE_URL/LLM_MODEL/LLM_API_KEY/LLM_THINKING are injected into the
//     Python child's environment; the child still inherits process.env
//   * --check resolves everything but starts no Python; --verify performs one
//     real /chat/completions call and no game action
//   * thinking defaults to disabled (--thinking enabled|disabled)

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

import { assertNodeVersion, formatCommand, REPO_ROOT, runChild } from './start-server.mjs';

export const PROFILE_DIR_NAME = path.join('profiles', 'desktop');
export const DEFAULT_TIMEOUT_MS = 20000;

// ---------------------------------------------------------------------------
// Minimal YAML subset parser (fallback when the DSH app parser is unavailable)
// ---------------------------------------------------------------------------

function quoteAwareParseQuoted(text) {
  const quote = text[0];
  const body = text.slice(1, -1);
  if (quote === "'") return body.replaceAll("''", "'");
  let out = '';
  for (let i = 0; i < body.length; i += 1) {
    const char = body[i];
    if (char !== '\\') { out += char; continue; }
    const escape = body[i + 1];
    i += 1;
    const map = { n: '\n', t: '\t', r: '\r', '"': '"', '\\': '\\', '/': '/', b: '\b', f: '\f', '0': '\0' };
    if (escape === 'u') {
      out += String.fromCharCode(Number.parseInt(body.slice(i + 1, i + 5), 16));
      i += 4;
    } else {
      out += map[escape] ?? escape;
    }
  }
  return out;
}

function stripInlineComment(raw) {
  let quote = null;
  for (let i = 0; i < raw.length; i += 1) {
    const char = raw[i];
    if (quote) {
      if (quote === '"' && char === '\\') { i += 1; continue; }
      if (char === quote) quote = null;
      continue;
    }
    if (char === '"' || char === "'") { quote = char; continue; }
    if (char === '#' && (i === 0 || /\s/.test(raw[i - 1]))) return raw.slice(0, i);
  }
  return raw;
}

function parsePlainScalar(raw) {
  const value = String(raw ?? '');
  if (value === '') return null;
  if (value === '~' || value.toLowerCase() === 'null') return null;
  if (/^(true|false)$/i.test(value)) return value.toLowerCase() === 'true';
  if (/^-?(?:\d+|\d*\.\d+)(?:[eE][+-]?\d+)?$/.test(value)) return Number(value);
  if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
    return quoteAwareParseQuoted(value);
  }
  return value;
}

function splitKeyValue(content) {
  let quote = null;
  for (let i = 0; i < content.length; i += 1) {
    const char = content[i];
    if (quote) {
      if (quote === '"' && char === '\\') { i += 1; continue; }
      if (char === quote) quote = null;
      continue;
    }
    if (char === '"' || char === "'") { quote = char; continue; }
    if (char === ':' && (i === content.length - 1 || content[i + 1] === ' ' || content[i + 1] === '\t')) {
      let key = content.slice(0, i).trim();
      if ((key.startsWith('"') && key.endsWith('"')) || (key.startsWith("'") && key.endsWith("'"))) {
        key = quoteAwareParseQuoted(key);
      }
      return { key, rest: content.slice(i + 1) };
    }
  }
  return null;
}

function parseFlow(sourceText) {
  let pos = 0;
  const skip = () => {
    while (pos < sourceText.length && /\s/.test(sourceText[pos])) pos += 1;
  };
  const parseQuoted = () => {
    const quote = sourceText[pos];
    const start = pos;
    pos += 1;
    while (pos < sourceText.length) {
      const char = sourceText[pos];
      if (quote === '"' && char === '\\') { pos += 2; continue; }
      pos += 1;
      if (char === quote) {
        if (quote === "'" && sourceText[pos] === "'") { pos += 1; continue; }
        return quoteAwareParseQuoted(sourceText.slice(start, pos));
      }
    }
    throw new Error('yaml-subset: unterminated quoted string');
  };
  const parseValue = () => {
    skip();
    const char = sourceText[pos];
    if (char === '[') return parseArray();
    if (char === '{') return parseObject();
    if (char === '"' || char === "'") return parseQuoted();
    const start = pos;
    while (pos < sourceText.length && !',]}'.includes(sourceText[pos])) pos += 1;
    return parsePlainScalar(sourceText.slice(start, pos).trim());
  };
  const parseArray = () => {
    pos += 1;
    const out = [];
    skip();
    if (sourceText[pos] === ']') { pos += 1; return out; }
    while (pos < sourceText.length) {
      out.push(parseValue());
      skip();
      const char = sourceText[pos];
      if (char === ',') {
        pos += 1;
        skip();
        if (sourceText[pos] === ']') { pos += 1; return out; }
        continue;
      }
      if (char === ']') { pos += 1; return out; }
      throw new Error(`yaml-subset: expected "," or "]" near ${JSON.stringify(sourceText.slice(pos, pos + 20))}`);
    }
    throw new Error('yaml-subset: unterminated flow sequence');
  };
  const parseObject = () => {
    pos += 1;
    const out = {};
    skip();
    if (sourceText[pos] === '}') { pos += 1; return out; }
    while (pos < sourceText.length) {
      skip();
      let key;
      if (sourceText[pos] === '"' || sourceText[pos] === "'") {
        key = parseQuoted();
      } else {
        const start = pos;
        while (pos < sourceText.length && sourceText[pos] !== ':' && sourceText[pos] !== ',') pos += 1;
        key = sourceText.slice(start, pos).trim();
      }
      skip();
      if (sourceText[pos] !== ':') throw new Error('yaml-subset: expected ":" in flow mapping');
      pos += 1;
      out[key] = parseValue();
      skip();
      const char = sourceText[pos];
      if (char === ',') {
        pos += 1;
        skip();
        if (sourceText[pos] === '}') { pos += 1; return out; }
        continue;
      }
      if (char === '}') { pos += 1; return out; }
      throw new Error(`yaml-subset: expected "," or "}" near ${JSON.stringify(sourceText.slice(pos, pos + 20))}`);
    }
    throw new Error('yaml-subset: unterminated flow mapping');
  };
  const value = parseValue();
  skip();
  if (pos !== sourceText.length) {
    throw new Error(`yaml-subset: trailing content after flow value: ${JSON.stringify(sourceText.slice(pos))}`);
  }
  return value;
}

/**
 * Small YAML subset parser used only when no DSH app YAML parser is available.
 * Supported: block mappings/sequences, flow []/{}, quoted/plain scalars,
 * `!!js <expr>` (kept as an opaque string), comments, |/> block scalars.
 * Unsupported: anchors/aliases, merge keys, tags other than !!js, multi-doc.
 */
export function parseYamlSubset(text) {
  const source = String(text ?? '').replace(/\r\n?/g, '\n');
  const lines = source.split('\n');
  const isBlank = (line) => line.trim() === '' || line.trim().startsWith('#');
  const indentOf = (line) => line.length - line.trimStart().length;
  const fail = (index, message) => {
    throw new Error(`yaml-subset: line ${index + 1}: ${message}`);
  };
  const nextContent = (start) => {
    let index = start;
    while (index < lines.length && isBlank(lines[index])) index += 1;
    return index;
  };

  function parseBlockScalar(keyLineIndex, keyIndent, marker) {
    const style = marker[0];
    const strip = marker.includes('-');
    const keep = marker.includes('+');
    let index = keyLineIndex + 1;
    let minIndent = Infinity;
    const collected = [];
    while (index < lines.length) {
      const line = lines[index];
      if (line.trim() === '') { collected.push(null); index += 1; continue; }
      const indent = indentOf(line);
      if (indent <= keyIndent) break;
      minIndent = Math.min(minIndent, indent);
      collected.push({ line, indent });
      index += 1;
    }
    let contentLines = collected.map((entry) => (entry === null ? '' : entry.line.slice(Math.min(minIndent, entry.indent))));
    while (contentLines.length > 0 && contentLines[0] === '') contentLines.shift();
    let value;
    if (style === '|') {
      value = contentLines.join('\n');
    } else {
      let folded = '';
      let previousWasText = false;
      for (const line of contentLines) {
        if (line === '') { folded += '\n'; previousWasText = false; continue; }
        if (previousWasText) folded += ' ';
        folded += line.trim();
        previousWasText = true;
      }
      value = folded;
    }
    if (strip || !keep) value = value.replace(/\n+$/, '');
    if (!strip && !keep && value.trim() !== '') value += '\n';
    return [value, index];
  }

  function parseSequence(start, indent) {
    const out = [];
    let index = start;
    for (;;) {
      index = nextContent(index);
      if (index >= lines.length) break;
      const line = lines[index];
      const lineIndent = indentOf(line);
      if (lineIndent !== indent) {
        if (lineIndent < indent) break;
        fail(index, `unexpected indentation in sequence (expected ${indent})`);
      }
      const content = line.slice(indent);
      if (!(content === '-' || content.startsWith('- '))) break;
      const rest = content === '-' ? '' : content.slice(2).trim();
      if (rest === '') {
        const [value, next] = parseBlock(index + 1, indent + 1);
        out.push(value);
        index = next;
        continue;
      }
      if (splitKeyValue(rest)) {
        const [value, next] = parseMapping(index, indent + 2, rest);
        out.push(value);
        index = next;
        continue;
      }
      if (rest.startsWith('|') || rest.startsWith('>')) {
        const [value, next] = parseBlockScalar(index, indent, rest);
        out.push(value);
        index = next;
        continue;
      }
      out.push(parseFlowOrScalar(rest));
      index += 1;
    }
    return [out, index];
  }

  function parseMapping(start, indent, firstLine = null) {
    const out = {};
    let index = start;
    let pending = firstLine;
    for (;;) {
      let content;
      let lineIndex;
      if (pending !== null) {
        content = pending;
        lineIndex = start;
        pending = null;
        index = start + 1;
      } else {
        index = nextContent(index);
        if (index >= lines.length) break;
        const line = lines[index];
        const lineIndent = indentOf(line);
        if (lineIndent !== indent) {
          if (lineIndent < indent) break;
          fail(index, `unexpected indentation in mapping (expected ${indent})`);
        }
        content = line.slice(indent);
        lineIndex = index;
        index += 1;
      }
      if (content === '' || content.startsWith('#')) continue;
      if (content === '-' || content.startsWith('- ')) fail(lineIndex, 'sequence item where a mapping key was expected');
      const split = splitKeyValue(content);
      if (!split) fail(lineIndex, `expected "key: value" but found ${JSON.stringify(content)}`);
      const trimmed = stripInlineComment(split.rest).trim();
      let value;
      if (trimmed === '') {
        const nextIndex = nextContent(index);
        if (nextIndex < lines.length && indentOf(lines[nextIndex]) > indent) {
          const [nested, after] = parseBlock(nextIndex, indent + 1);
          value = nested;
          index = after;
        } else {
          value = null;
        }
      } else if (trimmed.startsWith('|') || trimmed.startsWith('>')) {
        const [blockValue, after] = parseBlockScalar(lineIndex, indent, trimmed);
        value = blockValue;
        index = after;
      } else {
        value = parseFlowOrScalar(trimmed);
      }
      out[split.key] = value;
    }
    return [out, index];
  }

  function parseFlowOrScalar(raw) {
    const trimmed = raw.trim();
    if (trimmed.startsWith('[') || trimmed.startsWith('{')) return parseFlow(trimmed);
    return parsePlainScalar(trimmed);
  }

  function parseBlock(start, minIndent) {
    const index = nextContent(start);
    if (index >= lines.length) return [null, index];
    const indent = indentOf(lines[index]);
    if (indent < minIndent) return [null, index];
    const content = lines[index].slice(indent).trim();
    if (content === '-' || content.startsWith('- ')) return parseSequence(index, indent);
    if (content.startsWith('[') || content.startsWith('{')) return [parseFlow(content), index + 1];
    return parseMapping(index, indent);
  }

  const first = nextContent(0);
  if (first >= lines.length) return null;
  const firstIndent = indentOf(lines[first]);
  const firstContent = lines[first].slice(firstIndent).trim();
  if (firstContent === '-' || firstContent.startsWith('- ')) return parseSequence(first, firstIndent)[0];
  if (firstContent.startsWith('[') || firstContent.startsWith('{')) return parseFlow(firstContent);
  if (!splitKeyValue(firstContent)) return parsePlainScalar(stripInlineComment(firstContent).trim());
  return parseMapping(first, firstIndent)[0];
}

// ---------------------------------------------------------------------------
// YAML loading (DSH app parser when available)
// ---------------------------------------------------------------------------

export async function loadYamlParser(appDir) {
  if (!appDir) return null;
  let requireFromApp;
  try {
    requireFromApp = createRequire(path.join(appDir, 'package.json'));
  } catch {
    return null;
  }
  try {
    const resolved = requireFromApp.resolve('js-yaml');
    const imported = await import(pathToFileURL(resolved).href);
    const jsYaml = imported.default ?? imported;
    if (typeof jsYaml.load === 'function' && typeof jsYaml.Type === 'function') {
      const jsTag = new jsYaml.Type('tag:yaml.org,2002:js', {
        kind: 'scalar',
        construct: (data) => String(data),
      });
      const schema = jsYaml.DEFAULT_SCHEMA.extend([jsTag]);
      return { name: 'js-yaml', load: (text) => jsYaml.load(text, { schema }) };
    }
  } catch {
    // Fall through to the next parser.
  }
  try {
    const resolved = requireFromApp.resolve('yaml');
    const imported = await import(pathToFileURL(resolved).href);
    const yaml = imported.default ?? imported;
    if (typeof yaml.parse === 'function') {
      return { name: 'yaml', load: (text) => yaml.parse(text) };
    }
  } catch {
    // No parser in the app.
  }
  return null;
}

// ---------------------------------------------------------------------------
// Profile merge / provider resolution
// ---------------------------------------------------------------------------

export function asEntries(document, label = 'profile document') {
  if (document === null || document === undefined) return [];
  if (!Array.isArray(document)) {
    throw new Error(`${label} must be a top-level YAML array of loader entries`);
  }
  return document.filter((entry) => entry && typeof entry === 'object' && !Array.isArray(entry));
}

/**
 * Apply a DSH loader patch list to a base entry list by id.
 * `insert` entries are appended; a later entry with the same id shallow-merges
 * over the existing one (entry config is merged one level deep).
 */
export function mergeCordisEntries(baseEntries, patchEntries) {
  const result = [];
  const byKey = new Map();
  const keyOf = (entry) => (typeof entry.id === 'string' ? entry.id : (typeof entry.name === 'string' ? entry.name : null));

  const add = (entry) => {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return;
    if (Array.isArray(entry.insert)) {
      for (const child of entry.insert) add(child);
      return;
    }
    const key = keyOf(entry);
    const copy = {
      ...entry,
      ...(entry.config && typeof entry.config === 'object' && !Array.isArray(entry.config)
        ? { config: { ...entry.config } }
        : {}),
    };
    if (key === null) {
      result.push(copy);
      return;
    }
    if (!byKey.has(key)) {
      byKey.set(key, copy);
      result.push(copy);
      return;
    }
    const existing = byKey.get(key);
    for (const [prop, value] of Object.entries(entry)) {
      if (prop === 'id') continue;
      if (prop === 'config' && value && typeof value === 'object' && !Array.isArray(value)) {
        existing.config = { ...(existing.config ?? {}), ...value };
      } else {
        existing[prop] = value;
      }
    }
  };

  for (const entry of baseEntries) add(entry);
  for (const entry of patchEntries) add(entry);
  return result;
}

export async function loadProfileConfig({
  profileDir,
  appDir = null,
  forceFallbackYaml = false,
  log = () => {},
} = {}) {
  const cordisPath = path.join(profileDir, 'cordis.yml');
  const patchPath = path.join(profileDir, 'cordis.patch.yml');
  if (!fs.existsSync(cordisPath)) {
    throw new Error(`DSH profile is missing cordis.yml: ${cordisPath}`);
  }
  const baseText = fs.readFileSync(cordisPath, 'utf8');
  const patchText = fs.existsSync(patchPath) ? fs.readFileSync(patchPath, 'utf8') : '';
  const warnings = [];

  let parser = null;
  if (forceFallbackYaml) {
    warnings.push('forced internal YAML subset parser (tests)');
  } else if (!appDir) {
    warnings.push('DSH app directory not found; using the internal YAML subset parser');
  } else {
    parser = await loadYamlParser(appDir);
    if (!parser) warnings.push(`no YAML parser found under ${appDir}; using the internal YAML subset parser`);
    else log(`start-planner-dsh: loaded YAML parser ${parser.name} from ${appDir}`);
  }

  let activeParser = parser;
  let parserName = activeParser ? activeParser.name : 'fallback';
  const parseDocument = (text, label) => {
    if (activeParser) {
      try {
        return activeParser.load(text);
      } catch (error) {
        warnings.push(`${activeParser.name} failed to parse ${label} (${error.message}); falling back to the internal subset parser`);
        activeParser = null;
        parserName = 'fallback';
      }
    }
    return parseYamlSubset(text);
  };

  const baseDocument = parseDocument(baseText, 'cordis.yml');
  const patchDocument = parseDocument(patchText, 'cordis.patch.yml');
  const entries = mergeCordisEntries(
    asEntries(baseDocument, 'cordis.yml'),
    asEntries(patchDocument, 'cordis.patch.yml'),
  );
  return { profileDir, cordisPath, patchPath, parserName, entries, warnings };
}

export function findProvider(entries, providerName) {
  if (typeof providerName !== 'string' || providerName.trim() === '') {
    throw new Error('missing --provider name');
  }
  const available = new Set();
  for (const entry of entries) {
    const config = entry.config ?? {};
    if (config.providers && typeof config.providers === 'object' && !Array.isArray(config.providers)) {
      for (const key of Object.keys(config.providers)) available.add(key);
    }
    if (typeof config.provider === 'string') available.add(config.provider);
    if (typeof entry.id === 'string') available.add(entry.id);
  }

  for (const entry of entries) {
    const config = entry.config ?? {};
    if (config.providers
      && typeof config.providers === 'object'
      && !Array.isArray(config.providers)
      && Object.prototype.hasOwnProperty.call(config.providers, providerName)) {
      return { entry, config: config.providers[providerName] ?? {}, via: 'providers' };
    }
  }
  for (const entry of entries) {
    const config = entry.config ?? {};
    // config.provider alone is ambiguous (e.g. agent-default-model names a
    // provider); only treat it as a route when the entry also carries route
    // fields. The canonical route shape is config.providers.<name> above.
    if (config.provider === providerName
      && (config.api || config.baseURL || config.apiKeyEnv || config.models)) {
      return { entry, config, via: 'provider' };
    }
    if (entry.id === providerName && (config.api || config.baseURL || config.apiKeyEnv || config.models)) {
      return { entry, config, via: 'entry-id' };
    }
  }

  const sorted = [...available].sort();
  const error = new Error(
    `provider "${providerName}" was not found in the DSH profile. `
    + `Available providers: ${sorted.join(', ') || '(none)'}`,
  );
  error.code = 'PROVIDER_NOT_FOUND';
  error.available = sorted;
  throw error;
}

export function isLoopbackHostname(hostname) {
  const host = String(hostname ?? '').toLowerCase().replace(/^\[/, '').replace(/\]$/, '');
  if (host === 'localhost' || host.endsWith('.localhost')) return true;
  if (host === '::1' || host === '::' || host === '0.0.0.0') return true;
  if (host.startsWith('127.')) return true;
  if (host.startsWith('::ffff:127.')) return true;
  return false;
}

export function validateProviderConfig({ provider, config, model, entry } = {}) {
  const problems = [];
  if (entry && entry.disabled === true) {
    problems.push('the plugin entry is disabled by the profile patch');
  }
  if (!config || typeof config !== 'object' || Array.isArray(config)) {
    problems.push('provider config is missing');
  } else {
    if (config.api !== 'openai-completions') {
      problems.push(`api must be "openai-completions" (got ${JSON.stringify(config.api ?? null)})`);
    }
    if (config.headers && typeof config.headers === 'object' && Object.keys(config.headers).length > 0) {
      problems.push('custom headers are not supported');
    }
    if (config.compat && typeof config.compat === 'object' && Object.keys(config.compat).length > 0) {
      problems.push('protocol translation (compat) is not supported');
    }
    const rawBase = typeof config.baseURL === 'string' ? config.baseURL.trim() : '';
    let url = null;
    if (rawBase === '') {
      problems.push('baseURL is required');
    } else {
      try {
        url = new URL(rawBase);
      } catch {
        problems.push(`baseURL is not a valid URL: ${JSON.stringify(rawBase)}`);
      }
    }
    if (url) {
      if (url.protocol !== 'https:') problems.push(`baseURL must be https (got ${url.protocol})`);
      if (url.username || url.password) problems.push('baseURL must not contain userinfo');
      if (url.search) problems.push('baseURL must not contain a query string');
      if (url.hash) problems.push('baseURL must not contain a fragment');
      if (!url.hostname) problems.push('baseURL must include a host');
      else if (isLoopbackHostname(url.hostname)) problems.push(`baseURL must be a remote host, not loopback (${url.hostname})`);
    }
    const models = Array.isArray(config.models) ? config.models : null;
    const ids = models
      ? models.map((item) => (typeof item === 'string' ? item : item?.id)).filter((id) => typeof id === 'string' && id.length > 0)
      : [];
    if (models && ids.length === 0) problems.push('provider models list is empty');
    if (model && ids.length > 0 && !ids.includes(model)) {
      problems.push(`model "${model}" is not registered (available: ${ids.join(', ')})`);
    }
    if (!model) problems.push('missing --model');
    if (problems.length > 0) {
      const error = new Error(`provider "${provider}" rejected: ${problems.join('; ')}`);
      error.code = 'PROVIDER_REJECTED';
      error.problems = problems;
      throw error;
    }
    return {
      provider,
      entryId: entry?.id ?? entry?.name ?? provider,
      baseURL: rawBase,
      apiKeyEnv: typeof config.apiKeyEnv === 'string' && config.apiKeyEnv.length > 0 ? config.apiKeyEnv : null,
      models: ids,
      model,
    };
  }
  const error = new Error(`provider "${provider}" rejected: ${problems.join('; ')}`);
  error.code = 'PROVIDER_REJECTED';
  error.problems = problems;
  throw error;
}

// ---------------------------------------------------------------------------
// Credentials (environment reference > DSH version-1 refs store)
// ---------------------------------------------------------------------------

export function parseCredentialsText(text) {
  const document = parseYamlSubset(text);
  if (!document || typeof document !== 'object' || Array.isArray(document)) {
    throw new Error('DSH credentials store must be a YAML mapping');
  }
  if (!(document.version === 1 || document.version === '1')) {
    throw new Error('unsupported DSH credentials store version (expected version: 1)');
  }
  const refs = document.refs ?? {};
  if (!refs || typeof refs !== 'object' || Array.isArray(refs)) {
    throw new Error('DSH credentials store "refs" must be a mapping');
  }
  return refs;
}

export function resolveApiKey({ apiKeyEnv, env = process.env, credentialsFile } = {}) {
  if (typeof apiKeyEnv !== 'string' || apiKeyEnv.length === 0) {
    return { value: undefined, source: 'none' };
  }
  const environmentValue = env[apiKeyEnv];
  if (typeof environmentValue === 'string' && environmentValue.trim().length > 0) {
    return { value: environmentValue, source: 'env' };
  }
  if (credentialsFile && fs.existsSync(credentialsFile)) {
    const refs = parseCredentialsText(fs.readFileSync(credentialsFile, 'utf8'));
    const stored = refs[apiKeyEnv];
    if (typeof stored === 'string' && stored.trim().length > 0) {
      return { value: stored, source: 'refs-store' };
    }
  }
  return { value: undefined, source: 'missing' };
}

export function resolveDshHome({ env = process.env } = {}) {
  const configured = env.DSH_HOME;
  if (typeof configured === 'string' && configured.trim().length > 0) {
    return path.resolve(configured);
  }
  return path.join(os.homedir(), '.dsh');
}

export function resolveProfileDir({ flag, env = process.env, dshHome = resolveDshHome({ env }) } = {}) {
  if (typeof flag === 'string' && flag.trim().length > 0) return path.resolve(flag);
  if (typeof env.DSH_PROFILE_DIR === 'string' && env.DSH_PROFILE_DIR.trim().length > 0) {
    return path.resolve(env.DSH_PROFILE_DIR);
  }
  return path.join(dshHome, PROFILE_DIR_NAME);
}

export function resolveAppDir({ flag, env = process.env, platform = process.platform, homedir = os.homedir() } = {}) {
  const candidates = [];
  if (typeof flag === 'string' && flag.trim().length > 0) {
    candidates.push({ path: path.resolve(flag), source: '--dsh-app' });
  }
  if (typeof env.MC_DSH_APP_DIR === 'string' && env.MC_DSH_APP_DIR.trim().length > 0) {
    candidates.push({ path: path.resolve(env.MC_DSH_APP_DIR), source: 'MC_DSH_APP_DIR' });
  }
  const localAppData = env.LOCALAPPDATA ?? path.join(homedir, 'AppData', 'Local');
  candidates.push({ path: path.join(localAppData, 'Programs', 'DSH Desktop', 'resources', 'app'), source: 'LOCALAPPDATA' });
  if (env.PROGRAMFILES) {
    candidates.push({ path: path.join(env.PROGRAMFILES, 'DSH Desktop', 'resources', 'app'), source: 'Program Files' });
  }
  candidates.push({ path: '/Applications/DSH Desktop.app/Contents/Resources/app', source: '/Applications' });
  candidates.push({ path: '/opt/DSH Desktop/resources/app', source: '/opt' });
  candidates.push({ path: '/usr/lib/dsh-desktop/resources/app', source: '/usr/lib' });
  candidates.push({ path: path.join(homedir, '.local', 'share', 'dsh-desktop', 'resources', 'app'), source: '~/.local/share' });
  return candidates.find((candidate) => fs.existsSync(candidate.path)) ?? null;
}

// ---------------------------------------------------------------------------
// Model verification (real call, no game action)
// ---------------------------------------------------------------------------

function truncate(value, maxLength) {
  const text = String(value ?? '');
  return text.length <= maxLength ? text : `${text.slice(0, maxLength)}…`;
}

export async function verifyModel({ baseURL, model, apiKey, timeoutMs = DEFAULT_TIMEOUT_MS, fetchImpl = globalThis.fetch } = {}) {
  if (typeof fetchImpl !== 'function') {
    throw new Error('global fetch is unavailable; Node 22+ is required');
  }
  const endpoint = `${String(baseURL).replace(/\/+$/, '')}/chat/completions`;
  const headers = { 'content-type': 'application/json', accept: 'application/json' };
  if (apiKey) headers.authorization = `Bearer ${apiKey}`;
  const requestBody = {
    model,
    messages: [{ role: 'user', content: 'Reply with exactly OK and nothing else.' }],
    max_tokens: 16,
    temperature: 0,
  };
  const startedAt = Date.now();
  const response = await fetchImpl(endpoint, {
    method: 'POST',
    headers,
    body: JSON.stringify(requestBody),
    signal: AbortSignal.timeout(timeoutMs),
  });
  const elapsedMs = Date.now() - startedAt;
  const text = await response.text();
  if (!response.ok) {
    throw new Error(`model verification failed: HTTP ${response.status} ${response.statusText} (${truncate(text, 300)})`);
  }
  let payload;
  try {
    payload = JSON.parse(text);
  } catch {
    throw new Error(`model verification returned non-JSON: ${truncate(text, 300)}`);
  }
  const choice = Array.isArray(payload?.choices) ? payload.choices[0] : undefined;
  if (!choice || typeof choice !== 'object') {
    throw new Error('model verification response has no choices[]');
  }
  const content = choice.message?.content;
  if (typeof content !== 'string' || content.trim() === '') {
    throw new Error('model verification response has empty message content');
  }
  return {
    endpoint,
    status: response.status,
    elapsedMs,
    model: payload.model ?? model,
    finishReason: choice.finish_reason ?? null,
    preview: truncate(content.trim().replace(/\s+/g, ' '), 200),
  };
}

// ---------------------------------------------------------------------------
// Planner child
// ---------------------------------------------------------------------------

export function plannerPythonPath(repoRoot = REPO_ROOT) {
  return process.platform === 'win32'
    ? path.join(repoRoot, 'planner', '.venv', 'Scripts', 'python.exe')
    : path.join(repoRoot, 'planner', '.venv', 'bin', 'python');
}

export function buildPlannerInvocation({
  repoRoot = REPO_ROOT,
  baseURL,
  model,
  apiKey = '',
  thinking = 'disabled',
  env = process.env,
} = {}) {
  const python = plannerPythonPath(repoRoot);
  if (!fs.existsSync(python)) {
    throw new Error(
      `planner virtual environment python not found: ${python}\n`
      + 'Create it with: python -m venv planner/.venv (then pip install -e planner with the dev lock)',
    );
  }
  const args = [python, '-B', '-m', 'mc_planner.daemon', '--base-url', baseURL];
  const childEnv = {
    ...env,
    LLM_BASE_URL: baseURL,
    LLM_MODEL: model,
    LLM_API_KEY: apiKey ?? '',
    LLM_THINKING: thinking,
  };
  return { argv: args, cwd: path.join(repoRoot, 'planner'), env: childEnv };
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function usage() {
  return [
    'Usage: node tools/start-planner-dsh.mjs --provider <name> --model <id> [options]',
    '',
    'Options:',
    '  --provider <name>        provider route key in the DSH profile (required)',
    '  --model <id>             model id (checked against the provider models list)',
    '  --dsh-profile <dir>      profile dir override',
    '  --dsh-app <dir>          DSH Desktop app dir override (YAML parser source)',
    '  --thinking <mode>        enabled|disabled (default disabled)',
    '  --check                  resolve provider/credentials, start nothing',
    '  --verify                 one real model call, no game action',
    '  --dry-run                resolve and print the planner command, start nothing',
    '',
    'Only LLM_BASE_URL/LLM_MODEL/LLM_API_KEY/LLM_THINKING are injected; dotenv in',
    'planner/ cannot override them because they are real process environment values.',
    'The API key value is never printed or written into the project.',
  ].join('\n');
}

export function parseArgs(argv) {
  const options = { thinking: 'disabled', check: false, verify: false, dryRun: false, help: false };
  const takeValue = (arg, index) => {
    const value = argv[index + 1];
    if (value === undefined) throw new Error(`missing value for ${arg}`);
    return value;
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--provider') { options.provider = takeValue(arg, i); i += 1; }
    else if (arg === '--model') { options.model = takeValue(arg, i); i += 1; }
    else if (arg === '--dsh-profile') { options.dshProfile = takeValue(arg, i); i += 1; }
    else if (arg === '--dsh-app') { options.dshApp = takeValue(arg, i); i += 1; }
    else if (arg === '--thinking') { options.thinking = takeValue(arg, i); i += 1; }
    else if (arg === '--check') options.check = true;
    else if (arg === '--verify') options.verify = true;
    else if (arg === '--dry-run') options.dryRun = true;
    else if (arg === '--help' || arg === '-h') options.help = true;
    else throw new Error(`unknown option ${arg} (see --help)`);
  }
  if (!options.help) {
    if (!options.provider) throw new Error('--provider is required');
    if (!options.model) throw new Error('--model is required');
    if (!['enabled', 'disabled'].includes(options.thinking)) {
      throw new Error(`--thinking must be enabled|disabled (got ${options.thinking})`);
    }
    if (options.check && options.verify) throw new Error('--check and --verify are mutually exclusive');
  }
  return options;
}

export async function startPlannerDshMain(argv = process.argv.slice(2), { env = process.env } = {}) {
  assertNodeVersion(22);
  const options = parseArgs(argv);
  if (options.help) {
    console.log(usage());
    return 0;
  }

  const dshHome = resolveDshHome({ env });
  const profileDir = resolveProfileDir({ flag: options.dshProfile, env, dshHome });
  if (!fs.existsSync(profileDir)) {
    throw new Error(`DSH profile directory not found: ${profileDir}`);
  }
  const appDir = resolveAppDir({ flag: options.dshApp, env });
  const loaded = await loadProfileConfig({
    profileDir,
    appDir: appDir?.path ?? null,
    log: (message) => process.stderr.write(`${message}\n`),
  });
  for (const warning of loaded.warnings) {
    process.stderr.write(`start-planner-dsh: warning: ${warning}\n`);
  }

  const found = findProvider(loaded.entries, options.provider);
  const provider = validateProviderConfig({
    provider: options.provider,
    config: found.config,
    model: options.model,
    entry: found.entry,
  });

  const credentialsFile = path.join(dshHome, '.credentials.yaml');
  let apiKey = '';
  let keySource = 'none';
  if (provider.apiKeyEnv) {
    const resolved = resolveApiKey({ apiKeyEnv: provider.apiKeyEnv, env, credentialsFile });
    if (resolved.source === 'missing') {
      throw new Error(
        `credential reference ${provider.apiKeyEnv} is declared by provider "${provider.provider}" `
        + `but is empty in both the environment and ${credentialsFile} (value not shown)`,
      );
    }
    apiKey = resolved.value;
    keySource = resolved.source;
  } else {
    process.stderr.write('start-planner-dsh: warning: provider declares no apiKeyEnv; starting without LLM_API_KEY (keyless endpoint)\n');
  }

  const summary = [
    'start-planner-dsh: resolved DSH provider',
    `  profile: ${profileDir}`,
    `  profile parser: ${loaded.parserName}`,
    `  provider: ${provider.provider} (entry ${provider.entryId})`,
    '  api: openai-completions',
    `  baseURL: ${provider.baseURL}`,
    `  model: ${provider.model}`,
    `  apiKeyEnv: ${provider.apiKeyEnv ?? '(none)'} (${keySource}; value hidden)`,
    `  thinking: ${options.thinking}`,
  ].join('\n');

  if (options.check) {
    console.log(summary);
    return 0;
  }

  const invocation = buildPlannerInvocation({
    baseURL: provider.baseURL,
    model: provider.model,
    apiKey,
    thinking: options.thinking,
    env,
  });

  if (options.verify) {
    console.log(summary);
    const verified = await verifyModel({
      baseURL: provider.baseURL,
      model: provider.model,
      apiKey,
    });
    console.log(JSON.stringify({ verify: verified }, null, 2));
    return 0;
  }

  if (options.dryRun) {
    console.log(summary);
    console.log('dry-run: no process started');
    console.log(`  cwd: ${invocation.cwd}`);
    console.log('  env: LLM_BASE_URL=<provider baseURL> LLM_MODEL=<provider model> LLM_API_KEY=<hidden> LLM_THINKING=' + options.thinking);
    console.log(`  command: ${formatCommand(invocation.argv)}`);
    return 0;
  }

  console.log(summary);
  console.log(`start-planner-dsh: cwd=${invocation.cwd} command=${formatCommand(invocation.argv)}`);
  return runChild(invocation.argv, invocation.cwd, { env: invocation.env });
}

const isMain = process.argv[1]
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isMain) {
  startPlannerDshMain().then((code) => {
    process.exitCode = code;
  }).catch((error) => {
    process.stderr.write(`start-planner-dsh: ${error.message}\n`);
    process.exitCode = 1;
  });
}
