import { getAgentByName } from 'agents';
import { LIST_MANAGER_HTML } from '../generated-html.js';
import { LIVE_LOG_PAGE } from './live-log-page.js';
import { BENCH_PAGE } from './bench-page.js';
import { ListDocumentDO } from './document-do.js';
import { handleOpenAIKeySetup, handleOpenAIKeyStatus } from '../openai-key-setup.js';
import { isMcpHostAllowed } from './mcp.js';
import { PROMPT_TARGETS } from '../../src/v2/domain/live-settings.js';
import { readBoundedJson } from './model.js';
import { bearer, readBoundedText, sameToken, REPLY_LIMIT_BYTES } from './grok.js';
import { servePagesHost, readPageBody, isPageId } from './grok-pages.js';
import { safeError, fail } from '../../src/v2/domain/contracts.js';
import { createGate } from './access.js';
export { ListDocumentDO };
const gate = createGate();
const json = (data,status=200) => Response.json(data,{status,headers:{'Cache-Control':'no-store'}});
/** Which object holds the document, and where it lives.
 *
 *  A Durable Object is created once and stays in the region it was created in; the hint is
 *  read only at creation. Moving the document therefore means a new object under a new name,
 *  which is why the name is configuration rather than a constant — flipping it back is the
 *  way back. */
const documentStub = (env) => getAgentByName(env.LIST_DOCUMENT, env.DOCUMENT_NAME || 'main',
  env.DO_LOCATION_HINT ? { locationHint: env.DO_LOCATION_HINT } : undefined);
const TASK_ROUTES = {
  'GET /api/tasks/find':'find', 'POST /api/tasks/show':'show', 'POST /api/tasks/comment':'comment',
  'GET /api/tasks/brief':'getBrief', 'POST /api/tasks/brief':'setBrief'
};
const missing = () => new Response('Not found',{status:404});
/** A held phrase is seconds of compressed speech; a few megabytes is minutes of it. */
async function readAudio(request, limit = 4_000_000) {
  if (Number(request.headers.get('Content-Length') || 0) > limit) fail('TOO_LARGE','Запись слишком длинная');
  const audio = await request.arrayBuffer();
  if (audio.byteLength > limit) fail('TOO_LARGE','Запись слишком длинная');
  if (!audio.byteLength) fail('INVALID_INPUT','Пустая запись');
  return audio;
}
export default {
  async fetch(incoming, env) {
    // The pages domain is a worker of its own: one page by id, or 404. Nothing below runs there.
    const page = await servePagesHost(incoming, env);
    if (page) return page;
    // Everything else is behind the client's key; a key in the address is taken out of it here.
    const access = await gate(incoming, env, async hash => (await documentStub(env)).checkAccess(hash));
    if (access.response) return access.response;
    const { request, client } = access;
    const url = new URL(request.url);
    if (url.pathname === '/health') return new Response('ok\n',{headers:{'Cache-Control':'no-store'}});
    // The on-device recognizer (public/asr, scripts/prepare-asr.mjs): behind the key like the rest.
    if (url.pathname.startsWith('/asr/') && request.method === 'GET' && env.ASSETS) {
      const found = await env.ASSETS.fetch(request);
      const headers = new Headers(found.headers);
      headers.set('Cache-Control', url.pathname.endsWith('.js') || !found.ok ? 'no-cache' : 'private, max-age=31536000, immutable');
      return new Response(found.body, { status: found.status, headers });
    }
    if (url.pathname === '/live-log') return new Response(LIVE_LOG_PAGE,{headers:{'Content-Type':'text/html;charset=utf-8','Cache-Control':'no-store'}});
    if (url.pathname === '/bench') return new Response(BENCH_PAGE,{headers:{'Content-Type':'text/html;charset=utf-8','Cache-Control':'no-store'}});
    if (['/','/index.html','/list-manager.html'].includes(url.pathname)) return new Response(LIST_MANAGER_HTML,{headers:{'Content-Type':'text/html;charset=utf-8','Cache-Control':'no-store'}});
    if (request.method !== 'GET' && request.method !== 'OPTIONS') {
      const origin = request.headers.get('Origin');
      if (origin && origin !== url.origin) return json({error:'Origin not allowed'},403);
      if (url.pathname.startsWith('/api/v2/') && !request.headers.get('Content-Type')?.includes('application/json')) return json({error:'JSON required'},415);
    }
    try {
      if (!['/ws','/mcp','/reset'].includes(url.pathname) && !url.pathname.startsWith('/api/')) return missing();
      if (url.pathname === '/mcp' && !isMcpHostAllowed(request,env)) return missing();
      const stub = await documentStub(env);
      // Keys are issued and revoked only with a key that is allowed to manage them.
      if (url.pathname === '/api/keys' || url.pathname.startsWith('/api/keys/')) {
        if (!client?.admin) return json({error:'Этим ключом нельзя управлять ключами'},403);
        const id = url.pathname.slice('/api/keys/'.length);
        let answer;
        if (request.method === 'GET' && !id) answer = await stub.accessApi('list');
        else if (request.method === 'POST' && !id) answer = await stub.accessApi('create', await readBoundedJson(request,2000));
        else if (request.method === 'DELETE' && id) answer = await stub.accessApi('revoke', id);
        else return missing();
        if (!answer.ok) return json({error:answer.error}, answer.error.code==='NOT_FOUND'?404:answer.error.code==='CONFLICT'?409:400);
        if (request.method === 'DELETE') gate.forget();
        const result = answer.result;
        // The links are shown once, with the key: the server keeps only its hash.
        if (result.key) result.links = {page:`${url.origin}/k/${result.key}`, mcp:`${url.origin}/k/${result.key}/mcp`, api:`${url.origin}/k/${result.key}/api/`};
        return json(result, request.method === 'POST' ? 201 : 200);
      }
      if (url.pathname === '/api/transcribe' && request.method === 'POST') return json(await stub.transcribe(await readAudio(request),request.headers.get('Content-Type')||'',url.searchParams.get('target')||null));
      if (url.pathname === '/api/v2/input' && request.method === 'POST') return json(await stub.submit(await readBoundedJson(request,64000)),202);
      if (url.pathname === '/api/v2/document' && request.method === 'GET') return json(await stub.getDocument(Object.fromEntries(url.searchParams)));
      if (url.pathname === '/api/v2/updates' && request.method === 'GET') return json(await stub.follow(Number(url.searchParams.get('cursor')||0),url.searchParams.get('clientKey')||'',(url.searchParams.get('screen')||'').slice(0,160)));
      if (url.pathname === '/api/v2/shown' && request.method === 'POST') return json(await stub.confirmShow(await readBoundedJson(request,1000)));
      if (url.pathname === '/ws') return stub.fetch(request);
      if (url.pathname === '/mcp') return stub.mcpRequest(request);
      if (url.pathname === '/api/live/key/status') return handleOpenAIKeyStatus({configured:await stub.isOpenAIKeyConfigured(),setupAvailable:!await stub.isOpenAIKeyConfigured()});
      if (url.pathname === '/api/live/key') return handleOpenAIKeySetup(request,{configureKey:key=>stub.configureOpenAIApiKey(key)});
      if (url.pathname === '/api/live/session') {
        if (request.method === 'POST') return json(await stub.startLiveSession(await readBoundedJson(request,200000)),201);
        if (request.method === 'GET') return json(await stub.liveSessionStatus());
      }
      if (url.pathname === '/api/live/session/stop' && request.method === 'POST') return json({stopped:await stub.stopLiveSession()});
      if (url.pathname === '/api/live/settings') {
        if (request.method === 'GET') return json(await stub.readLiveSettings());
        if (request.method === 'PUT') {
          const body = await readBoundedJson(request,32000);
          if (typeof body.backendModel === 'string') return json(await stub.setLiveBackendModel(body.backendModel));
          if (typeof body.geminiModel === 'string') return json(await stub.setGeminiModel(body.geminiModel));
          if (typeof body.correctionModel === 'string') return json(await stub.setCorrectionModel(body.correctionModel));
          if (typeof body.reasoningEffort === 'string') return json(await stub.setLiveReasoningEffort(body.reasoningEffort));
          if (!PROMPT_TARGETS.includes(body.target)) return json({error:'Unknown prompt target'},400);
          if (body.action === 'reset') return json(await stub.resetLivePrompt(body.target));
          if (body.action === 'restore') return json(await stub.restoreLivePrompt(body.target,String(body.at||'')));
          return json(await stub.writeLivePrompt(body.target,body));
        }
      }
      // Gemini Live: the browser holds the socket to Google, so what lives here is the key,
      // the session the token seals, the execution of every tool call, and the log.
      if (url.pathname === '/api/live/gemini/key/status') return json(await stub.geminiKeyStatus());
      if (url.pathname === '/api/live/gemini/key' && request.method === 'POST') {
        const body = await readBoundedJson(request,2048);
        // Pasted keys arrive with whitespace far more often than they arrive malformed.
        const apiKey = String(body.apiKey || '').trim();
        // AI Studio issues keys in two shapes: AIza… and AQ.… — the dot is part of the key.
        if (!/^[A-Za-z0-9._-]{20,200}$/.test(apiKey)) return json({error:'Ключ не похож на ключ Gemini API.'},400);
        const result = await stub.configureGeminiApiKey(apiKey);
        if (result.configured) return json(result);
        if (result.reason === 'already') return json({error:'Ключ Gemini уже настроен и работает.'},409);
        if (result.reason === 'env') return json({error:'Ключ Gemini задан секретом воркера; замените его там.'},409);
        return json({error:`Google отклонил ключ${result.status ? ` (${result.status})` : ''}: ${result.detail || 'нет подробностей'}`},400);
      }
      if (url.pathname === '/api/live/gemini/session') {
        if (request.method === 'POST') return json(await stub.startGeminiSession(),201);
        if (request.method === 'GET') return json(await stub.geminiSessionStatus());
      }
      if (url.pathname === '/api/live/gemini/session/stop' && request.method === 'POST') return json({stopped:await stub.stopGeminiSession()});
      if (url.pathname === '/api/live/gemini/tools' && request.method === 'POST') return json(await stub.runGeminiTools(await readBoundedJson(request,64000)));
      if (url.pathname === '/api/live/gemini/frames' && request.method === 'POST') { const body = await readBoundedJson(request,256000); return json(await stub.mirrorGeminiFrames(body.frames)); }
      if (url.pathname === '/api/live/settings/history' && request.method === 'GET') return json({history:await stub.livePromptHistory()});
      if (url.pathname === '/api/live/input' && request.method === 'GET') { const id=url.searchParams.get('response'); if(!id) return json({error:'response required'},400); return json(await stub.readBackendInput(id)); }
      // The log reads openly, by decision: it is the working record of what the framework
      // returned, and gating it behind a token got in the way of reading it.
      // Clearing is a POST, so the same-origin check above applies to it; reading is open.
      if (url.pathname === '/api/live/log/clear' && request.method === 'POST') return json(await stub.clearLiveLog());
      if (url.pathname === '/api/live/log/repair' && request.method === 'POST') return json(await stub.repairLiveLog());
      // Replays a written dialogue, so both halves are testable without a microphone:
      // layer=voice shows which task the voice layer picks and what it says aloud,
      // layer=backend drives one delegation. Runs the model only; no task is changed.
      if (url.pathname === '/api/live/simulate' && request.method === 'POST') {
        const body = await readBoundedJson(request,32000);
        const turns = Array.isArray(body.turns) ? body.turns : [{role:'user',text:String(body.text||'')}];
        if (!turns.length || !turns.every(turn => turn && typeof turn.text === 'string' && turn.text.trim())) return json({error:'turns required'},400);
        const dialogue = turns.map(turn => ({role:turn.role === 'assistant' ? 'assistant' : 'user', text:turn.text}));
        return json(body.layer === 'voice' ? await stub.simulateVoiceTurn(dialogue,{prompt:body.prompt === 'default' ? 'default' : 'current'}) : await stub.simulateDelegation(dialogue));
      }
      if (url.pathname.startsWith('/api/live/log') && request.method === 'GET') {
        if (url.pathname === '/api/live/log/sessions') return json(await stub.listLiveSessions(Number(url.searchParams.get('limit')||50)));
        if (url.pathname === '/api/live/log') return json(await stub.readLiveLog({sessionId:url.searchParams.get('session')||'',afterSeq:Number(url.searchParams.get('after')||0),limit:Number(url.searchParams.get('limit')||200)}));
      }
      // One addItem taken apart from inside the object.
      if (url.pathname === '/api/v2/profile') {
        const runs = [];
        for (let index = 0; index < 3; index++) runs.push(await stub.profileAddTask());
        return json({edge: request.cf?.colo || 'unknown', runs});
      }
      // The same measurements, taken inside the worker. Run from the client they include the
      // client's own network; run here they are edge-to-object and back, which is the part
      // moving the object was meant to change. Cleans up the tasks it creates.
      if (url.pathname === '/api/v2/bench') {
        const mark = 'bench-' + Date.now().toString(36);
        const phases = [];
        const took = async (name, run) => { const at = Date.now(); const value = await run(); phases.push({name, ms: Date.now() - at}); return value; };
        const call = (calls) => stub.runGeminiTools({toolCall:{functionCalls:calls}});
        // The parts of one tool call, so the cost can be attributed rather than guessed.
        await took('пустой вызов объекта', () => stub.liveSessionStatus());
        const snapshot = await took('снимок для рассылки', () => stub.benchSnapshot());
        await took('чтение фронтира', () => stub.getTaskFrontier());
        await took('вызов getFrontier целиком', () => call([{id:mark+'f',name:'getFrontier',args:{}}]));
        await took('чтение документа', () => stub.getDocument({}));
        const one = await took('одна задача', () => call([{id:mark+'1',name:'addItem',args:{title:mark+' 1'}}]));
        const two = await took('две задачи', () => call([{id:mark+'2',name:'addItem',args:{title:mark+' 2'}},{id:mark+'3',name:'addItem',args:{title:mark+' 3'}}]));
        const made = [...one.results, ...two.results].map(item => item.response?.target).filter(Boolean);
        await took('уборка', async () => { for (const id of made) await stub.applyTaskCommand({command:'deleteItem',actId:id,actType:'task',payload:{}}); });
        return json({edge: request.cf?.colo || 'unknown', object: env.DOCUMENT_NAME || 'main', snapshot, phases, created: made.length});
      }
      // How far the object is, measured inside the worker so the client's own network is not
      // part of the number. A Durable Object is pinned to one region; this is the only way to
      // see which side of the planet it ended up on.
      if (url.pathname === '/api/v2/where') {
        const colo = request.cf?.colo || 'unknown';
        const probes = (url.searchParams.get('names') || (env.DOCUMENT_NAME || 'main')).split(',').slice(0,6);
        const results = [];
        for (const entry of probes) {
          const [name, hint] = entry.split(':');
          const started = Date.now();
          try {
            const target = await getAgentByName(env.LIST_DOCUMENT, name, hint ? {locationHint:hint} : undefined);
            await target.liveSessionStatus();
            results.push({name, hint: hint || null, ms: Date.now() - started});
          } catch (error) { results.push({name, hint: hint || null, error: safeError(error).message}); }
        }
        return json({edge: colo, object: env.DOCUMENT_NAME || 'main', probes: results});
      }
      // Copies the document into another object, which is how it changes region. The source
      // is left untouched, so the move is undone by pointing DOCUMENT_NAME back.
      if (url.pathname === '/api/v2/relocate' && request.method === 'POST') {
        const body = await readBoundedJson(request,2048);
        const target = String(body.target || '').trim();
        const hint = String(body.locationHint || '').trim();
        if (!/^[a-z0-9][a-z0-9-]{0,40}$/.test(target)) return json({error:'Некорректное имя объекта'},400);
        if (target === (env.DOCUMENT_NAME || 'main')) return json({error:'Целевой объект совпадает с текущим'},400);
        const payload = await stub.exportEverything();
        const destination = await getAgentByName(env.LIST_DOCUMENT, target, hint ? {locationHint:hint} : undefined);
        const written = await destination.importEverything(payload);
        return json({from:env.DOCUMENT_NAME || 'main', target, locationHint:hint || null, exported:payload.counts, imported:written});
      }
      // Grok: our call goes out to the routine's webhook, its answer comes back here. The bot
      // sends no Origin, so the same-origin gate above lets it through; its token is the gate.
      if (url.pathname === '/api/grok/delegate' && request.method === 'POST') {
        const result = await stub.delegateToGrok(await readBoundedJson(request,32000), `${url.origin}/api/grok/reply`);
        return json(result.body, result.status);
      }
      if (url.pathname === '/api/grok/reply' && request.method === 'POST') {
        const token = bearer(request);
        const body = await readBoundedText(request, REPLY_LIMIT_BYTES);
        const result = await stub.receiveGrokReply({token, raw:body.text, tooLarge:body.tooLarge});
        return json(result.body, result.status);
      }
      if (url.pathname === '/api/grok/thread' && request.method === 'GET') {
        const result = await stub.readGrokThread({token:bearer(request), taskId:url.searchParams.get('taskId') || '', replyUrl:`${url.origin}/api/grok/reply`});
        return json(result.body, result.status);
      }
      // Pages: the token is checked here, before up to ten megabytes are read.
      if (url.pathname === '/api/grok/pages' || url.pathname.startsWith('/api/grok/pages/')) {
        if (!await sameToken(bearer(request), env.GROK_REPLY_TOKEN)) return json({error:'Неверный токен'},401);
        const id = url.pathname.slice('/api/grok/pages/'.length);
        if (request.method === 'DELETE' && id) { const result = await stub.removeGrokPage(id); return result.status === 204 ? new Response(null,{status:204}) : json(result.body, result.status); }
        if (!['POST','PUT'].includes(request.method) || (request.method === 'POST') === Boolean(id)) return missing();
        if (request.method === 'PUT' && !isPageId(id)) return json({error:'Страница не найдена'},404);
        const body = await readPageBody(request);
        if (body.tooLarge) return json({error:'Страница больше 10 МБ'},413);
        const result = request.method === 'POST'
          ? await stub.publishGrokPage({taskId:url.searchParams.get('taskId') || null, title:url.searchParams.get('title') || '', bytes:body.bytes})
          : await stub.replaceGrokPage(id, body.bytes);
        return json(result.body, result.status);
      }
      // Find a part of the tasks, show it on the open pages, comment a task, keep its brief.
      const task = TASK_ROUTES[`${request.method} ${url.pathname}`];
      if (task) {
        const args = request.method === 'GET' ? Object.fromEntries(url.searchParams) : await readBoundedJson(request,64000);
        if (typeof args.taskIds === 'string') args.taskIds = args.taskIds.split(',').filter(Boolean);
        delete args.source;
        const name = task === 'show' && args.brief ? 'showBrief' : task;
        const answer = await stub.taskApi(name, name === 'showBrief' ? {id:args.brief} : args);
        return answer.ok ? json(answer.result) : json({error:answer.error}, answer.error.code==='NOT_FOUND'?404:answer.error.code==='PROCESSING_FAILED'?500:400);
      }
      if (url.pathname === '/api/tasks/tree.json') return json({tasks:await stub.getTaskTree()});
      if (url.pathname === '/api/tasks/frontier.json') return json({frontier:await stub.getTaskFrontier()});
      if (url.pathname === '/api/tasks/tree.txt') return new Response(await stub.getTaskTitleTreeText(),{headers:{'Content-Type':'text/plain;charset=utf-8','Cache-Control':'no-store'}});
      if (url.pathname === '/api/tasks/item') { const id=url.searchParams.get('id');if(!id)return json({error:'id required'},400);const result=await stub.getTaskItem(id);return json(result,result.status==='found'?200:404); }
      if (url.pathname === '/reset' && request.method === 'POST' && env.TEST_RESET_TOKEN && request.headers.get('X-VoiceList-Test-Reset') === env.TEST_RESET_TOKEN) return json({state:await stub.reset()});
      return missing();
    } catch (error) { return json({error:safeError(error)},error.code==='NOT_FOUND'?404:error.code==='CONFLICT'?409:error.code?400:500); }
  }
};
