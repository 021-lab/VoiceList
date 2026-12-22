/** HTTP face of «Задачи» Гейтвея and of the agent task server. docs/Gateway-Tasks.md. */
import { sameToken } from './grok.js';
import { readBoundedJson } from './model.js';
import { isAgentTaskId } from './agent-tasks.js';
import { DASHBOARD_PAGE } from './dashboard-page.js';

const json = (data, status = 200) => Response.json(data, { status, headers: { 'Cache-Control': 'no-store' } });
const text = (body, status = 200, extra = {}) => new Response(body, { status, headers: { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store', ...extra } });
const SPEC_CLIENT = /^\/api\/tasks(?:\/([a-z2-9]{12,32})(?:\/(messages|chat-answer))?)?$/;
const AGENT_PATH = /^\/t\/([^/]+)(?:\/([a-z_][a-z0-9_]{0,30}))?\/?$/;

export const isGatewayPath = (pathname) => pathname === '/dash' || pathname === '/dash/' || pathname.startsWith('/t/') || pathname.startsWith('/gw/v1/') || SPEC_CLIENT.test(pathname);

const publicHost = (env, url) => (env.GW_PUBLIC_HOST ? 'https://' + env.GW_PUBLIC_HOST.replace(/^https?:\/\//, '').replace(/\/$/, '') : url.origin);
const isAdmin = async (request, env) => Boolean(env.GW_ADMIN_KEY) && await sameToken(request.headers.get('X-Admin-Key') || '', env.GW_ADMIN_KEY);

/** Who calls. The Dashboard is a page of this origin, as the list itself is: the browser marks
 *  its requests same-origin. Anyone else brings a key the Gateway issued. */
async function client(request, env, stub) {
  if (await isAdmin(request, env)) return { name: 'gateway', rights: ['read', 'talk', 'write', 'delegate'] };
  const key = /^Bearer (.+)$/.exec(request.headers.get('Authorization') || '')?.[1] || request.headers.get('X-Admin-Key') || '';
  if (key) return await stub.gwCheckClient(key);
  if (request.headers.get('Sec-Fetch-Site') === 'same-origin') return { name: 'dashboard', rights: ['read', 'talk', 'write', 'delegate'] };
  return null;
}

export async function handleGateway(request, url, env, getStub) {
  const path = url.pathname;
  if (path === '/dash') return Response.redirect(url.origin + '/dash/', 301);
  if (path === '/dash/') return new Response(DASHBOARD_PAGE, { headers: { 'Content-Type': 'text/html;charset=utf-8', 'Cache-Control': 'no-store' } });
  const stub = await getStub();
  const host = publicHost(env, url);

  // An agent: the page, a tool, the answer. All GET; the link is the access.
  const agent = AGENT_PATH.exec(path);
  if (agent) {
    if (request.method !== 'GET') return text('ошибка: только GET', 405);
    const result = await stub.agentRequest({ id: agent[1], name: agent[2] || null, rawQuery: url.search.slice(1), host,
      userAgent: request.headers.get('User-Agent'), ip: request.headers.get('CF-Connecting-IP') });
    return text(result.body, result.status, result.status === 429 ? { 'Retry-After': (/(\d+) секунд/.exec(result.body) || [0, '60'])[1] } : {});
  }

  // A client of the agent task server, by the spec.
  const spec = SPEC_CLIENT.exec(path);
  if (spec) {
    const caller = await client(request, env, stub);
    if (!caller || !caller.rights.includes('delegate')) return json({ error: 'нужен X-Admin-Key' }, 403);
    const [, id, sub] = spec;
    if (!id && request.method === 'POST') { const created = await stub.agentCreate(await readBoundedJson(request, 64000), caller.name); if (created.status !== 201) return json(created.body, created.status); const read = await stub.agentRead(created.body.id, host); return json({ id: created.body.id, url: read.body.task.url, page: (await stub.agentRequest({ id: created.body.id, name: null, rawQuery: '', host, userAgent: 'client' })).body }, 201); }
    if (id && !sub && request.method === 'GET') { const read = await stub.agentRead(id, host); return json(read.body, read.status); }
    if (id && sub === 'messages' && request.method === 'POST') { const body = await readBoundedJson(request, 64000); const result = await stub.agentAddMessage(id, body?.text); return json(result.body, result.status); }
    if (id && sub === 'chat-answer' && request.method === 'POST') { const body = await readBoundedJson(request, 64000); const result = await stub.agentChatAnswer(id, body?.raw, { userAgent: request.headers.get('User-Agent'), ip: request.headers.get('CF-Connecting-IP') }); return text(result.body, result.status); }
    return json({ error: 'Метод не поддерживается' }, 405);
  }

  // Clients of the interface: issued and revoked by the Gateway alone.
  if (path === '/gw/v1/clients' || path.startsWith('/gw/v1/clients/')) {
    if (!env.GW_ADMIN_KEY) return json({ error: 'Ключ Гейтвея не настроен' }, 503);
    if (!await isAdmin(request, env)) return json({ error: 'нужен X-Admin-Key Гейтвея' }, 403);
    if (path === '/gw/v1/clients' && request.method === 'GET') return json({ clients: await stub.gwListClients() });
    if (path === '/gw/v1/clients' && request.method === 'POST') { const result = await stub.gwIssueClient(await readBoundedJson(request, 4000)); return json(result.body, result.status); }
    const name = decodeURIComponent(path.slice('/gw/v1/clients/'.length));
    if (name && request.method === 'DELETE') { const result = await stub.gwRevokeClient(name); return json(result.body, result.status); }
    return json({ error: 'Метод не поддерживается' }, 405);
  }

  const caller = await client(request, env, stub);
  if (!caller) return json({ error: 'Нет доступа: ключ клиента выдаёт Гейтвей' }, 401);
  const need = (right) => (caller.rights.includes(right) ? null : json({ error: `Нет права «${right}»` }, 403));
  if (path === '/gw/v1/focus' && request.method === 'GET') return need('read') || json(await stub.gwFocus(caller.name));
  if (path === '/gw/v1/focus' && request.method === 'PUT') { const denied = need('talk'); if (denied) return denied; const body = await readBoundedJson(request, 4000); const result = await stub.gwSetFocus(caller.name, body?.taskId || null); return json(result.body, result.status); }
  if (path === '/gw/v1/say' && request.method === 'POST') { const denied = need('talk'); if (denied) return denied; const result = await stub.gwSayFocused(await readBoundedJson(request, 16000), caller.name); return json(result.body, result.status); }
  const match = /^\/gw\/v1\/tasks(?:\/([A-Za-z0-9_-]{1,64})(?:\/(say|delegate))?)?$/.exec(path);
  if (!match) return json({ error: 'Not found' }, 404);
  const [, id, action] = match;
  if (!id && request.method === 'GET') return need('read') || json(await stub.gwListTasks(Object.fromEntries(url.searchParams)));
  if (!id && request.method === 'POST') { const denied = need('write'); if (denied) return denied; const result = await stub.gwCreateTask(await readBoundedJson(request, 16000), caller.name); return json(result.body, result.status); }
  if (id && !action && request.method === 'GET') { const denied = need('read'); if (denied) return denied; const result = await stub.gwTask(id, host); return json(result.body, result.status); }
  if (id && !action && request.method === 'PATCH') { const denied = need('write'); if (denied) return denied; const result = await stub.gwUpdateTask(id, await readBoundedJson(request, 16000), caller.name); return json(result.body, result.status); }
  if (id && action === 'say' && request.method === 'POST') { const denied = need('talk'); if (denied) return denied; const result = await stub.gwSay(id, await readBoundedJson(request, 16000), caller.name); return json(result.body, result.status); }
  if (id && action === 'delegate' && request.method === 'POST') { const denied = need('delegate'); if (denied) return denied; const result = await stub.gwDelegate(id, await readBoundedJson(request, 16000), caller.name, host); return json(result.body, result.status); }
  return json({ error: 'Метод не поддерживается' }, 405);
}

export { isAgentTaskId };
