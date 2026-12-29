/** Gemini Live, in the browser-connects-directly shape.
 *
 *  The audio path does not pass through the worker: the browser opens the socket to Google
 *  itself. What stays here is everything that must not be the browser's to decide — the API
 *  key, the session's instructions and tool list (both sealed into the ephemeral token), the
 *  execution of every tool call, and the log.
 *
 *  A tool call reaches this host over the ordinary document channel, so a change made by
 *  voice travels the same path as one made by hand and lands in the same journal. */
import {
  GEMINI_MODEL, GEMINI_MODELS_URL, GEMINI_TOKENS_URL, buildTokenRequest, readToolCalls,
  isLoggableFrame, stripAudio
} from '../../src/v2/domain/gemini-live.js';
import { toTaskCommand } from '../../src/v2/domain/live-session.js';
import { fail, safeError } from '../../src/v2/domain/contracts.js';
import { readBrief } from '../../src/v2/domain/task-brief.js';

/** A client can report whatever it likes; the log takes frames in bounded batches so a
 *  chatty or hostile page cannot fill the database in one request. */
const MAX_FRAMES_PER_BATCH = 200;

/** How long an identical change is treated as the same change.
 *
 *  The model calls a tool and waits for the answer. A round trip to the phone and back takes
 *  a second or more, and when it takes too long the model calls again rather than waiting —
 *  the same two tasks arrived twice, two seconds apart, under fresh call ids. Call ids cannot
 *  catch that, so the guard is on what the call does. Long enough to cover a retry, short
 *  enough that asking for the same thing again on purpose still works. */
const REPEAT_WINDOW_MS = 30_000;

/** Case and spacing differ between a call and its retry — «Йены» then «йены» — so they are
 *  normalised away before comparing. */
function changeKey(name, args) {
  // What the model says it heard does not change what the call does, and a retry may word it
  // differently, so it is left out of the comparison.
  const normalised = Object.keys(args || {}).filter(key => key !== 'heard').sort().map(key => {
    const value = args[key];
    return `${key}=${typeof value === 'string' ? value.trim().toLowerCase() : JSON.stringify(value)}`;
  });
  return `${name}(${normalised.join(',')})`;
}

export class GeminiHost {
  constructor({ log, settings, services, apiKey, fetchImpl = (...args) => fetch(...args), tokensUrl = GEMINI_TOKENS_URL, modelsUrl = GEMINI_MODELS_URL, now = () => new Date() }) {
    this.log = log;
    this.settings = settings;
    this.services = services;
    this.apiKey = apiKey;
    this.fetchImpl = fetchImpl;
    this.tokensUrl = tokensUrl;
    this.modelsUrl = modelsUrl;
    this.now = now;
    this.session = null;
    this.recent = new Map();
    this.speech = null;
    this.utterance = null;
    this.turns = null;
  }

  get active() { return Boolean(this.session); }
  get sessionId() { return this.session?.id || ''; }

  /** Transcript fragments follow the cadence of speech, so one record per fragment buries the
   *  journal in syllables. They are assembled into a turn and closed when the other speaker
   *  starts, when a tool is called, or when the session ends. */
  hear(role, text) {
    const spoken = String(text || '').trim();
    if (!spoken) return;
    // The turn is held on the host rather than on the session: the object restarts without
    // the conversation ending, and speech heard after a restart still belongs in the journal.
    if (this.speech && this.speech.role !== role) this.closeTurn();
    this.speech ||= { role, text: '' };
    this.speech.text = `${this.speech.text} ${spoken}`.replace(/\s+/g, ' ').trim();
  }

  /** Closing a turn from a place that cannot wait for it: it is still written in order, and
   *  a failure to write it must not take the session down with it. */
  closeTurn() { this.flushSpeech().catch(error => this.record({ type: 'gm.speech.failed', error: safeError(error) }, 'out')); }

  /** Turns are written one after another. Which turn an answer answers is only known once the
   *  turn before it has been written, so the queue is what makes the link right. */
  flushSpeech() {
    const speech = this.speech;
    if (!speech) return this.turns || Promise.resolve();
    this.speech = null;
    const write = () => this.writeTurn(speech);
    this.turns = (this.turns || Promise.resolve()).then(write, write);
    return this.turns;
  }

  async writeTurn(speech) {
    const entry = await this.services.recordSpeech?.({
      role: speech.role, text: speech.text, source: 'gemini-live', sessionId: this.sessionId,
      answers: speech.role === 'assistant' ? this.utterance : null
    });
    // The change a turn causes is linked to the turn, so the journal shows the phrase and
    // what came of it as one action.
    if (entry?.requestId && speech.role === 'user') this.utterance = entry.requestId;
  }

  stamp() { return this.now().toISOString(); }

  record(event, direction = 'in', sessionId = this.sessionId) {
    try { this.log.append(event, { sessionId, direction, at: this.stamp() }); } catch { /* the log must never break the call */ }
  }

  /** Asks Google whether the key works, by the cheapest read there is.
   *
   *  Storing an unverified key is how a one-time setup becomes a one-way door: a typo gets
   *  saved, the app reports "configured", and nothing short of redeploying the object can
   *  take it back. So a key proves itself before it is kept, and a stored key that stops
   *  proving itself can be replaced. */
  async verifyKey(apiKey) {
    try {
      const reply = await this.fetchImpl(`${this.modelsUrl}?pageSize=1`, {
        headers: { 'x-goog-api-key': apiKey }
      });
      if (reply.ok) return { ok: true };
      const detail = (await reply.text()).slice(0, 300);
      return { ok: false, status: reply.status, detail };
    } catch (error) {
      return { ok: false, detail: safeError(error).message };
    }
  }

  /** Mints a token that already carries the model, the prompt and the tools. The browser
   *  receives a credential it cannot widen: it may open this session and no other. */
  async mintToken() {
    if (!this.apiKey) fail('MODEL_UNAVAILABLE', 'Ключ Gemini не настроен');
    const [prompt, model, items] = await Promise.all([
      this.settings.prompt('gemini'), this.settings.geminiModel(), this.services.readItems()
    ]);
    const request = buildTokenRequest({ items, prompt, model: model || GEMINI_MODEL, now: this.now });

    const sessionId = `gm_${this.now().getTime().toString(36)}`;
    this.session = { id: sessionId, startedAt: this.stamp() };
    this.record({ type: 'gm.token.requested', model: model || GEMINI_MODEL, tasks: items.length }, 'out', sessionId);

    let reply;
    try {
      reply = await this.fetchImpl(this.tokensUrl, {
        method: 'POST',
        headers: { 'x-goog-api-key': this.apiKey, 'Content-Type': 'application/json' },
        body: JSON.stringify(request)
      });
    } catch (error) {
      this.record({ type: 'gm.token.unreachable', error: safeError(error) }, 'in', sessionId);
      fail('MODEL_UNAVAILABLE', 'Не удалось получить токен Gemini');
    }

    const text = await reply.text();
    if (!reply.ok) {
      this.record({ type: 'gm.token.failed', status: reply.status, detail: text.slice(0, 1_000) }, 'in', sessionId);
      fail('MODEL_UNAVAILABLE', `Google отклонил запрос токена (${reply.status})`);
    }
    const payload = JSON.parse(text);
    // The token value is the resource name; nothing else in the reply is a credential.
    const token = payload?.name;
    if (!token) {
      this.record({ type: 'gm.token.failed', status: reply.status, detail: 'нет поля name' }, 'in', sessionId);
      fail('MODEL_UNAVAILABLE', 'Google вернул ответ без токена');
    }
    this.record({
      type: 'gm.session.started', model: model || GEMINI_MODEL,
      expireTime: request.expireTime, newSessionExpireTime: request.newSessionExpireTime,
      promptChars: request.bidiGenerateContentSetup.systemInstruction.parts[0].text.length,
      tools: request.bidiGenerateContentSetup.tools[0].functionDeclarations.map(tool => tool.name)
    }, 'in', sessionId);

    return { sessionId, token, model: model || GEMINI_MODEL, expireTime: request.expireTime };
  }

  /** Executes one tool call and returns what the page must send back as a functionResponse.
   *  The page relays; it does not decide. */
  async invoke(call, sessionId = this.sessionId, today = '') {
    if (!call?.name) fail('INVALID_INPUT', 'Пустой вызов инструмента');
    this.record({ type: 'gm.tool.call', name: call.name, arguments: call.arguments || {}, callId: call.id || '' }, 'in', sessionId);

    // A read changes nothing and its answer goes stale, so only changes are guarded.
    const key = ['getFrontier', 'getHistory', 'getBrief', 'showTasks', 'showBrief'].includes(call.name) ? null : changeKey(call.name, call.arguments);
    const seen = key ? this.recent.get(key) : null;
    if (seen && this.now().getTime() - seen.at < REPEAT_WINDOW_MS) {
      this.record({ type: 'gm.tool.repeat', name: call.name, callId: call.id || '', response: seen.response }, 'out', sessionId);
      return { id: call.id || '', name: call.name, response: seen.response };
    }

    let response;
    let screen;
    try {
      if (call.name === 'showTasks') {
        const shown = await this.services.showTasks(call.arguments || {}, today);
        screen = shown.screen;
        response = { status: 'shown', count: shown.count, note: 'Список уже на экране. Ничего не говори.' };
      } else if (call.name === 'showBrief') {
        screen = (await this.services.showBrief(call.arguments?.taskId)).screen;
        response = { status: 'shown', note: 'Бриф уже на экране. Ничего не говори.' };
      } else if (call.name === 'getBrief') {
        const { status: taskStatus, ...brief } = readBrief(await this.services.readItems(), call.arguments?.taskId);
        response = { status: 'ok', taskStatus, ...brief };
      } else if (call.name === 'getFrontier') {
        response = { status: 'ok', frontier: await this.services.readFrontier() };
      } else if (call.name === 'getHistory') {
        response = { status: 'ok', history: await this.services.readHistory() };
      } else {
        const command = toTaskCommand(call.name, call.arguments || {}, 'gemini-live');
        // The journal key is the call's own id, not a counter.
        //
        // A counter lives in memory, and the object restarts on every deploy and after
        // idleness: it went back to 1 and collided with entries already written under the
        // same client key, so the first calls after a restart came back as "request id
        // already used". A call id is unique by construction and makes a genuine retry of
        // the same call idempotent for free.
        const ack = await this.services.applyCommand(command, {
          clientKey: `gemini:${sessionId || 'session'}:${call.id || crypto.randomUUID()}`, seq: 1
        }, this.utterance);
        response = ack?.status === 'rejected'
          ? { status: 'rejected', reason: ack.reason || 'Операция отклонена' }
          : { status: 'applied', operation: command.command, target: ack?.newTarget || command.actId };
      }
    } catch (error) {
      response = { status: 'rejected', reason: safeError(error).message };
    }

    this.record({ type: 'gm.tool.result', name: call.name, callId: call.id || '', response }, 'out', sessionId);
    if (key && response.status === 'applied') {
      this.recent.set(key, { at: this.now().getTime(), response });
      for (const [older, entry] of this.recent) {
        if (this.now().getTime() - entry.at >= REPEAT_WINDOW_MS) this.recent.delete(older);
      }
    }
    return { id: call.id || '', name: call.name, response, ...(screen ? { screen } : {}) };
  }

  async invokeAll(frame, sessionId = this.sessionId, today = '') {
    const calls = readToolCalls(frame);
    if (calls.length) await this.flushSpeech();
    const results = [];
    for (const call of calls) results.push(await this.invoke(call, sessionId, today));
    return results;
  }

  /** Frames the page saw. They are a report, not a source of truth: the page could omit or
   *  invent one, and only what passed through invoke() actually changed a task. */
  mirror(frames, sessionId = this.sessionId) {
    const batch = Array.isArray(frames) ? frames.slice(0, MAX_FRAMES_PER_BATCH) : [];
    let kept = 0;
    for (const entry of batch) {
      const frame = entry?.frame ?? entry;
      // The page's own marker for "the turn ended here". It is not a frame from Google and
      // nothing is logged for it; it only closes the turn being assembled.
      if (frame?.vlTurnEnd) { this.closeTurn(); continue; }
      // How long the person waited for the screen, measured by the page.
      if (Number.isFinite(frame?.vlShowTiming?.ms)) {
        this.record({ type: 'gm.show.timing', ...frame.vlShowTiming }, 'in', sessionId);
        kept += 1;
        continue;
      }
      if (!isLoggableFrame(frame)) continue;
      // The page strips audio before sending; a client that did not is stripped here.
      this.record({ type: 'gm.frame', direction: entry?.direction || 'in', frame: stripAudio(frame) }, entry?.direction === 'out' ? 'out' : 'in', sessionId);
      this.hear('user', frame?.serverContent?.inputTranscription?.text);
      this.hear('assistant', frame?.serverContent?.outputTranscription?.text);
      kept += 1;
    }
    return { received: batch.length, kept };
  }

  async stop(reason = 'client') {
    await this.flushSpeech();
    if (!this.session) return false;
    this.record({ type: 'gm.session.stopped', reason }, 'out');
    this.session = null;
    this.utterance = null;
    return true;
  }
}
