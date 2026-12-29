/** Access by key. Every client has a key of its own, which can be revoked on the server.
 *
 *  A key travels in any of three ways: in the address (`/k/<key>/…`, so that an agent needs
 *  nothing but a link), in `Authorization: Bearer`, or in the cookie the browser gets after
 *  opening `/k/<key>` once. The server keeps only hashes. Grok's own endpoints keep the token
 *  of their own, and /health stays open. Contract: docs/MCP-Connect.md. */
import { fail } from '../../src/v2/domain/contracts.js';

export const ACCESS_KEYS_STORAGE = 'voicelist.access.v1';
const COOKIE = 'vl_key';
const COOKIE_AGE = 400 * 86_400;
/** How long a worker trusts an answer it already has: a revoked key stops within this. */
export const CACHE_MS = 30_000;
const SEEN_STEP_MS = 3_600_000;
const OWN_TOKEN = [/^\/api\/grok\/reply$/, /^\/api\/grok\/thread$/, /^\/api\/grok\/pages(\/|$)/];

export async function hashKey(key) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key));
  return [...new Uint8Array(digest)].map(byte => byte.toString(16).padStart(2, '0')).join('');
}

export function newKey() {
  const bytes = crypto.getRandomValues(new Uint8Array(24));
  return 'vl_' + btoa(String.fromCharCode(...bytes)).replace(/\+/g, '-').replace(/\//g, '_');
}

const view = ({ hash: _hash, ...record }) => record;

/** The list of keys, inside the document object. */
export class AccessKeys {
  constructor(storage, { seedHash = '', now = () => new Date() } = {}) { Object.assign(this, { storage, seedHash, now }); }

  async records() {
    const records = await this.storage.get(ACCESS_KEYS_STORAGE) || [];
    // The first key is given to the worker as a hash. A revoked one stays in the list, so it
    // does not come back; a new hash in the setting is how access is recovered.
    if (/^[0-9a-f]{64}$/.test(this.seedHash) && !records.some(record => record.hash === this.seedHash)) {
      records.push({ id: crypto.randomUUID().slice(0, 8), name: 'владелец', admin: true, hash: this.seedHash, createdAt: this.now().toISOString() });
      await this.storage.put(ACCESS_KEYS_STORAGE, records);
    }
    return records;
  }

  async check(hash) {
    const records = await this.records();
    const record = records.find(item => item.hash === hash && !item.revokedAt);
    if (!record) return null;
    const now = this.now();
    if (!record.lastSeenAt || now - Date.parse(record.lastSeenAt) > SEEN_STEP_MS) {
      record.lastSeenAt = now.toISOString();
      await this.storage.put(ACCESS_KEYS_STORAGE, records);
    }
    return view(record);
  }

  async list() { return (await this.records()).map(view); }

  async create({ name, admin = false } = {}) {
    const label = String(name ?? '').trim().slice(0, 100);
    if (!label) fail('INVALID_INPUT', 'Назовите клиента: name');
    const records = await this.records();
    const key = newKey();
    const record = { id: crypto.randomUUID().slice(0, 8), name: label, admin: admin === true, hash: await hashKey(key), createdAt: this.now().toISOString() };
    await this.storage.put(ACCESS_KEYS_STORAGE, [...records, record]);
    return { ...view(record), key };
  }

  async revoke(id) {
    const records = await this.records();
    const record = records.find(item => item.id === id);
    if (!record) fail('NOT_FOUND', 'Ключ не найден');
    if (record.admin && !record.revokedAt && !records.some(item => item !== record && item.admin && !item.revokedAt)) {
      fail('CONFLICT', 'Это последний ключ, которым можно управлять ключами. Сначала выпустите другой с admin.');
    }
    record.revokedAt ||= this.now().toISOString();
    await this.storage.put(ACCESS_KEYS_STORAGE, records);
    return view(record);
  }
}

export const accessRequired = (env) => env.ACCESS_KEYS === 'required';

export function keyFromRequest(request) {
  const url = new URL(request.url);
  const inPath = /^\/k\/([A-Za-z0-9_-]{20,100})(\/.*)?$/.exec(url.pathname);
  if (inPath) return { key: inPath[1], from: 'path', path: inPath[2] || '/' };
  const header = /^Bearer (vl_[A-Za-z0-9_-]{20,100})$/.exec(request.headers.get('Authorization') || '');
  if (header) return { key: header[1], from: 'header' };
  const cookie = new RegExp(`(?:^|;\\s*)${COOKIE}=([A-Za-z0-9_-]{20,100})`).exec(request.headers.get('Cookie') || '');
  return cookie ? { key: cookie[1], from: 'cookie' } : { key: '', from: '' };
}

const cookieFor = (key) => `${COOKIE}=${key}; Path=/; Max-Age=${COOKIE_AGE}; HttpOnly; Secure; SameSite=Lax`;

const refused = (pathname) => {
  const headers = { 'Cache-Control': 'no-store' };
  if (['/', '/index.html', '/list-manager.html', '/live-log', '/bench'].includes(pathname)) {
    return new Response('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>VoiceList</title><p style="font:16px sans-serif;margin:32px">Нужна секретная ссылка. Откройте VoiceList по ссылке с ключом.</p>',
      { status: 401, headers: { ...headers, 'Content-Type': 'text/html;charset=utf-8' } });
  }
  return Response.json({ error: 'Нужен действующий ключ доступа' }, { status: 401, headers: { ...headers, 'Access-Control-Allow-Origin': '*' } });
};

/** Answers either with `response` (refused, or the redirect that stores the cookie) or with
 *  the request to serve and the client it belongs to. `lookup` asks the list of keys. */
export function createGate({ now = () => Date.now() } = {}) {
  const seen = new Map();
  const gate = async (request, env, lookup) => {
    const url = new URL(request.url);
    if (!accessRequired(env)) return { request, client: null };
    if (url.pathname === '/health' || OWN_TOKEN.some(path => path.test(url.pathname))) return { request, client: null };
    // A preflight carries no credentials and gets nothing but the permission to ask.
    if (request.method === 'OPTIONS' && url.pathname.endsWith('/mcp')) {
      const target = new URL(url); target.pathname = '/mcp';
      return { request: new Request(target, request), client: null };
    }
    const { key, from, path } = keyFromRequest(request);
    if (!key) return { response: refused(url.pathname) };
    const hash = await hashKey(key);
    let known = seen.get(hash);
    if (!known || now() - known.at >= CACHE_MS) {
      known = { at: now(), client: await lookup(hash) };
      // Only keys that work are remembered: guesses must not fill the memory.
      if (known.client) seen.set(hash, known); else seen.delete(hash);
    }
    if (!known.client) return { response: refused(from === 'path' ? path : url.pathname) };
    if (from !== 'path') return { request, client: known.client };
    if (path === '/' && request.method === 'GET') {
      return { response: new Response(null, { status: 302, headers: { Location: '/', 'Set-Cookie': cookieFor(key), 'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer' } }) };
    }
    const target = new URL(url); target.pathname = path;
    return { request: new Request(target, request), client: known.client };
  };
  gate.forget = () => seen.clear();
  return gate;
}
