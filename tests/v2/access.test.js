import { describe, expect, it } from 'vitest';
import { AccessKeys, createGate, hashKey, newKey, CACHE_MS } from '../../worker/v2/access.js';

const storage = () => { const data = new Map(); return { get: async key => structuredClone(data.get(key)), put: async (key, value) => { data.set(key, structuredClone(value)); } }; };
const env = { ACCESS_KEYS: 'required' };
const owner = newKey();
const make = async () => {
  let time = 0;
  const keys = new AccessKeys(storage(), { seedHash: await hashKey(owner) });
  const gate = createGate({ now: () => time });
  const go = (path, init) => gate(new Request('https://list.example' + path, init), env, hash => keys.check(hash));
  return { keys, gate, go, later: () => { time += CACHE_MS; } };
};

describe('access by key', () => {
  it('refuses without a key and leaves health and Grok to themselves', async () => {
    const { go } = await make();
    for (const path of ['/', '/mcp', '/ws', '/api/v2/document', '/api/tasks/find', '/live-log', '/reset']) expect((await go(path)).response.status).toBe(401);
    expect((await go(`/k/${newKey()}/mcp`)).response.status).toBe(401);
    for (const path of ['/health', '/api/grok/reply', '/api/grok/thread']) expect((await go(path)).response).toBeUndefined();
    expect((await go('/api/grok/delegate', { method: 'POST' })).response.status).toBe(401);
  });
  it('takes the key from the link, the header or the cookie', async () => {
    const { go } = await make();
    const linked = await go(`/k/${owner}/api/tasks/find?filter=today`);
    expect(new URL(linked.request.url).pathname + new URL(linked.request.url).search).toBe('/api/tasks/find?filter=today');
    expect(linked.client).toMatchObject({ name: 'владелец', admin: true });
    expect((await go('/mcp', { headers: { Authorization: `Bearer ${owner}` } })).client.name).toBe('владелец');
    const opened = (await go(`/k/${owner}`)).response;
    expect(opened.status).toBe(302);
    expect(opened.headers.get('Set-Cookie')).toContain('HttpOnly; Secure');
    expect((await go('/', { headers: { Cookie: opened.headers.get('Set-Cookie').split(';')[0] } })).client.admin).toBe(true);
  });
  it('gives each client its own key and revokes it', async () => {
    const { keys, go, later } = await make();
    const agent = await keys.create({ name: 'Codex' });
    expect((await go(`/k/${agent.key}/mcp`)).client).toMatchObject({ name: 'Codex', admin: false });
    expect(JSON.stringify(await keys.list())).not.toContain(await hashKey(agent.key));
    await keys.revoke(agent.id);
    later();
    expect((await go(`/k/${agent.key}/mcp`)).response.status).toBe(401);
  });
  it('keeps one key able to manage keys, and a revoked first key stays revoked', async () => {
    const { keys, go } = await make();
    const first = (await keys.list())[0];
    await expect(keys.revoke(first.id)).rejects.toThrow('последний');
    await keys.create({ name: 'второй владелец', admin: true });
    await keys.revoke(first.id);
    expect((await go(`/k/${owner}/mcp`)).response.status).toBe(401);
  });
});
