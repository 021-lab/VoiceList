import { BrowserASR } from '../../asr-browser.js';
import { ServerASR, browserRecognitionBreaks } from '../../asr-server.js';
import { LocalASR } from '../../asr-local.js';
import { MockASR } from '../../asr-mock.js';
import { deadlineDaysLabel, deadlineFromToday } from '../../task-deadline.js';
import { GestureController } from './gesture-controller.js';
import { DragController } from './drag-controller.js';
import { clientStyles } from './styles.js';

const statuses = ['Open', 'Focus', 'Pause', 'Done', 'Archive', 'Info'];
// What a failed recognition means to the person holding the task. Browser recognition listens
// through the microphone and, in Chrome and Safari, sends the sound to the vendor's service.
const asrErrors = {
  denied: 'Нет доступа к микрофону — разрешите его в настройках сайта',
  microphone: 'Микрофон не отвечает — проверьте, что он подключён и не занят другим приложением',
  network: 'Распознавание не ответило — проверьте сеть',
  server: 'Сервер не распознал речь — попробуйте ещё раз',
  silence: 'Речь не расслышана — попробуйте ещё раз',
  timeout: 'Речь не расслышана — попробуйте ещё раз',
  aborted: 'Распознавание прервалось — попробуйте ещё раз'
};
const colors = { Open: '#007aff', Focus: '#ff9500', Pause: '#5856d6', Done: '#34c759', Archive: '#8e8e93', Info: '#0a84ff' };
const icon = (style, paths) => `<svg viewBox="0 0 24 24" width="24" height="24" ${style}>${paths.map((d) => `<path d="${d}"/>`).join('')}</svg>`;
const outlineIcon = (...paths) => icon('fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"', paths);
const editHint = 'Отпустите, чтобы исправить текст. Ещё ниже — отмена';
// Left swipe menus. Deadlines go warm to cold as the date moves away and use outline icons; tags are black and white with a hashtag.
const deadlineMenu = [
  [0, 'Сегодня', '#ff3b30', outlineIcon('M12 3c1 3 5 5 5 10a5 5 0 0 1-10 0c0-3 2-4 2-6 1 1 2 2 3 2 0-2-1-4 0-6z')],
  [1, 'Завтра', '#f5792a', outlineIcon('M4 12h14', 'M13 6l6 6-6 6')],
  [3, 'Три дня', '#d9a21b', outlineIcon('M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18z', 'M12 7v5l3 2')],
  [7, 'Неделя', '#2fa9b8', outlineIcon('M5 5h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z', 'M3 10h18', 'M8 3v4', 'M16 3v4')],
  [30, 'Месяц', '#3a6ff0', outlineIcon('M20 14A8 8 0 1 1 10 4a6 6 0 0 0 10 10z')]
];
const tagMenu = ['Важное', 'Срочно', 'Купить', 'Дом', 'Работа', 'Отложить'];
const grokTime = (at) => { const date = new Date(at); return Number.isNaN(date.getTime()) ? '' : date.toLocaleString('ru-RU', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }); };
// STALE_SENDING_MS in worker/v2/grok.js: after this the server marks a lost call stale.
const GROK_STALE_MS = 30_000;
const point = (event) => ({ x: event.clientX, y: event.clientY });
const walk = (node, fn) => { if (!node) return; fn(node); for (const child of node.children || []) walk(child, fn); };

/** The name of this browser for the server's «update this screen» flag. It has to outlive the
 *  page: a phone unloads a background tab, and what was sent meanwhile is still owed to it. */
function screenId(win) {
  try {
    const known = win.localStorage.getItem('voicelist.v02.screen');
    if (known) return known;
    const made = win.crypto.randomUUID();
    win.localStorage.setItem('voicelist.v02.screen', made);
    return made;
  } catch { return ''; }
}
/** How long a request for news may hang: a connection that slept with the phone never answers. */
const UPDATES_TIMEOUT_MS = 8000;

/** Browser boundary. Owns view/input state, never a mutable task projection. */
export class Client {
  constructor({ document: dom = globalThis.document, fetch: fetcher = globalThis.fetch?.bind(globalThis), storage = globalThis.sessionStorage, pollMs = 1200, idlePollMs = 15000, WebSocketCtor, asrFactory, view = 'list', voiceTailMs = 1000 } = {}) {
    this.dom = dom;
    this.win = dom.defaultView;
    this.fetch = fetcher;
    this.storage = storage;
    this.pollMs = pollMs;
    // Шаг опроса на время без сокета: после череды пустых ответов он растёт до idlePollMs и
    // сбрасывается, как только пользователь что-то сделал или вкладка снова видна.
    this.idlePollMs = idlePollMs;
    this.quietPolls = 0;
    this.WebSocketCtor = WebSocketCtor || this.win?.WebSocket;
    this.socket = null;
    this.socketAttempts = 0;
    this.socketRetryTimer = null;
    // Recognition keeps listening this long after release, so the last words are not cut off.
    this.voiceTailMs = voiceTailMs;
    // Safari and every browser on iPhone hear only the first phrase with the built-in recognizer.
    // There the page recognises speech itself (entry.js sets localEngine), so the text shows while
    // holding; until the model has loaded the held phrase is recorded and recognised on the server.
    this.asrFactory = asrFactory || ((target) => this.win.__voiceTest ? new MockASR(this.win.__voiceTest)
      : browserRecognitionBreaks(this.win.navigator?.userAgent) && this.localEngine?.ready ? new LocalASR({ engine: this.localEngine })
      : browserRecognitionBreaks(this.win.navigator?.userAgent) && ServerASR.supported(this.win) ? new ServerASR({ target: target?.taskId || null, fetchImpl: this.fetch })
      : new BrowserASR());
    this.clientKey = this.readStorage('voicelist.v02.client') || this.win.crypto.randomUUID();
    this.writeStorage('voicelist.v02.client', this.clientKey);
    this.seq = Number(this.readStorage('voicelist.v02.seq') || 0);
    this.screenId = screenId(this.win);
    this.viewContext = { view };
    this.nodes = new Map();
    this.backStack = [];
    this.pending = new Map();
    this.inFlight = new Set();
    try { for (const body of JSON.parse(this.readStorage('voicelist.v02.pending') || '[]')) this.pending.set(body.key.seq, body); } catch { /* ignore corrupt browser cache */ }
    this.collapsed = new Map();
    this.seenActions = new Set();
    this.outcomes = new Map();
    this.requests = new Map();
    this.cursor = 0;
    this.connected = false;
    this.navigationGeneration = 0;
    this.gesture = new GestureController({
      // A running live conversation keeps the microphone until a real hold takes it over.
      prepareVoice: (target) => { if (target.taskId && !this.realtime?.active) this.prepareVoice(target); },
      startVoice: (target, p) => this.startVoice(target, p), finishVoice: (target) => this.finishVoice(target),
      cancelVoice: () => this.cancelVoice(), editVoice: (target) => this.finishVoice(target, true),
      tap: (target) => this.tap(target), drag: (...args) => this.drag(...args), swipe: (...args) => this.swipe(...args)
    });
  }
  readStorage(key) { try { return this.storage?.getItem(key); } catch { return null; } }
  writeStorage(key, value) { try { this.storage?.setItem(key, value); } catch { /* unavailable storage is non-fatal */ } }
  $(id) { return this.dom.getElementById(id); }
  node(tag, props = {}, text) {
    const el = this.dom.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key === 'className') el.className = value;
      else if (key.startsWith('data-') || key.startsWith('aria-')) el.setAttribute(key, value);
      else el[key] = value;
    }
    if (text !== undefined) el.textContent = String(text);
    return el;
  }
  async request(path, options) {
    const response = await this.fetch(path, options);
    const data = await response.json();
    if (!response.ok) {
      const error = new Error(data.error?.message || data.error || `Ошибка ${response.status}`);
      error.status = response.status; error.data = data; throw error;
    }
    return data;
  }
  async connect() {
    if (this.connected) return;
    this.connected = true;
    this.mount();
    try { await this.loadDocument(); await this.flush(); this.connection(''); }
    catch (error) { this.connection('Нет соединения. Повторяем подключение…'); this.showToast(error.message); }
    this.openSocket();
    this.schedulePoll();
  }
  /** Сервер сам говорит, что документ сдвинулся.
   *
   *  Опрос спрашивал объект каждую секунду, чтобы почти всегда услышать «ничего нового»:
   *  открытая вкладка обходилась в тысячи обращений в час и выбирала дневной лимит объекта.
   *  Сокет молчит, пока ничего не произошло, и стоит одного подключения, поэтому при живом
   *  сокете опроса нет совсем. Две дыры, которые он раньше затыкал, закрыты по существу:
   *  сигнал, пришедший во время похода за обновлением, запоминается и повторяется, а
   *  подключившийся сокет первым делом догоняет пропущенное. Остаётся то, чего опрос всё
   *  равно не ловил быстро: молча умерший сокет — его находит close, повторное подключение
   *  и любая команда пользователя. */
  openSocket() {
    if (!this.WebSocketCtor || this.socket || !this.connected) return;
    clearTimeout(this.socketRetryTimer);
    const base = this.win?.location;
    if (!base) return;
    const url = `${base.protocol === 'https:' ? 'wss:' : 'ws:'}//${base.host}/ws?client=v2&clientKey=${encodeURIComponent(this.clientKey)}&screen=${encodeURIComponent(this.screenId)}`;
    let socket;
    try { socket = new this.WebSocketCtor(url); } catch { this.retrySocket(); return; }
    this.socket = socket;
    socket.addEventListener('message', (event) => {
      let message = null;
      try { message = JSON.parse(event.data); } catch { return; }
      if (message?.type === 'show') { void this.showPushed(message); return; }
      if (message?.type !== 'changed') return;
      // Своя же команда тоже приходит обратно: ответ появляется раньше, чем по таймеру.
      if (this.dom.visibilityState === 'hidden') { this.missedPush = true; return; }
      this.resume().then(() => this.schedulePoll());
    });
    // Пока сокета не было, документ мог уйти вперёд: первый шаг после подключения — догнать.
    socket.addEventListener('open', () => { this.socketAttempts = 0; this.resume().then(() => this.schedulePoll()); });
    const dropped = () => { if (this.socket === socket) { this.socket = null; this.schedulePoll(); this.retrySocket(); } };
    socket.addEventListener('close', dropped);
    socket.addEventListener('error', dropped);
  }
  retrySocket() {
    if (!this.connected || this.socketRetryTimer) return;
    this.socketAttempts = (this.socketAttempts || 0) + 1;
    const wait = Math.min(30000, 1000 * 2 ** Math.min(this.socketAttempts, 5));
    this.socketRetryTimer = setTimeout(() => { this.socketRetryTimer = null; this.openSocket(); }, wait);
  }
  closeSocket() {
    clearTimeout(this.socketRetryTimer); this.socketRetryTimer = null;
    const socket = this.socket;
    this.socket = null;
    try { socket?.close(); } catch { /* уже закрыт */ }
  }
  disconnect() {
    this.connected = false;
    clearTimeout(this.pollTimer);
    clearTimeout(this.grokStaleTimer);
    this.closeSocket();
    this.gesture.cancel();
    this.dragController?.cancel();
    this.realtime?.stop();
  }
  /** Один поход за обновлением в каждый момент времени.
   *
   *  Сигнал, пришедший пока предыдущий поход не вернулся, раньше просто терялся: его нечем
   *  было заметить, и страница ждала следующего. Теперь он запоминается и походом
   *  повторяется — на этом держится отказ от периодического опроса. */
  async resume(cursor = this.cursor) {
    if (this.polling) { this.signalWhileBusy = true; return; }
    this.polling = true;
    try {
      await this.flush();
      const update = await this.request(`/api/v2/updates?${new URLSearchParams({ cursor, clientKey: this.clientKey, screen: this.screenId })}`,
        { signal: globalThis.AbortSignal?.timeout?.(UPDATES_TIMEOUT_MS) });
      // A Grok thread lives beside the document, so its movement has a mark of its own.
      const changed = (update.nextCursor !== undefined && String(update.nextCursor) !== String(this.cursor))
        || (update.grok !== undefined && this.document && update.grok !== this.document.grok);
      for (const event of update.events || []) {
        if (event.requestId && ['result', 'outcome', 'action-result'].includes(event.type)) this.outcomes.set(event.requestId, event);
      }
      for (const action of update.actions || []) {
        const id = action.actionId || action.id;
        if (!this.seenActions.has(id)) { this.seenActions.add(id); this.showToast(action.label || action.text || 'Действие выполнено', id); }
      }
      for (const effect of update.uiEffects || []) await this.navigate(effect.view || 'list', effect);
      if (update.show) await this.showPushed(update.show);
      this.deferredRefresh ||= changed || update.reset || !this.document;
      if (this.deferredRefresh && this.gesture.state === 'idle' && !this.dragController?.active && !this.editorDirty && !this.transcriptEditor) { await this.loadDocument(); this.deferredRefresh = false; }
      this.cursor = update.nextCursor ?? this.cursor;
      const quiet = !changed && !update.reset && !(update.events || []).length && !(update.actions || []).length && !(update.uiEffects || []).length;
      this.quietPolls = quiet ? this.quietPolls + 1 : 0;
      this.connection('');
    } catch (error) {
      // A page whose key was never given or has been revoked is not «offline», and says so.
      this.connection(error?.status === 401 ? 'Нет доступа. Откройте VoiceList по секретной ссылке.' : 'Нет соединения. Команды будут отправлены при восстановлении связи.');
    }
    finally { this.polling = false; }
    if (this.signalWhileBusy) { this.signalWhileBusy = false; await this.resume(); }
  }
  socketOpen() { return this.socket?.readyState === 1; }
  /** Опрос — не канал обновлений, а запасной путь на время без сокета: первые ответы
   *  приходят часто, чтобы выполнение команды выглядело мгновенным, череда пустых замедляет
   *  шаг. Пока сокет открыт, страница не спрашивает объект вовсе. */
  pollDelay() { return this.quietPolls >= 5 ? Math.max(this.pollMs, this.idlePollMs) : this.pollMs; }
  schedulePoll() {
    clearTimeout(this.pollTimer);
    this.pollTimer = null;
    if (!this.connected || !this.pollMs) return;
    if (this.socketOpen()) return;
    if (this.dom.visibilityState === 'hidden') return;
    this.pollTimer = setTimeout(async () => { await this.resume(); this.schedulePoll(); }, this.pollDelay());
  }
  /** Пользователь что-то сделал: следующий ответ ждут сейчас, а не через паузу. */
  pollNow() { this.quietPolls = 0; this.schedulePoll(); }
  async waitForCompletion(requestId, timeoutMs = 30000) {
    const until = Date.now() + timeoutMs;
    while (Date.now() < until) {
      const body = this.requests.get(requestId);
      const receipt = body ? await this.request('/api/v2/input', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) : null;
      if (receipt?.status === 'completed') {
        this.requests.delete(requestId);
        if (receipt.error) throw new Error(receipt.error.message || receipt.error);
        await this.loadDocument();
        return { status: 'applied', newTarget: receipt.target || receipt.actions?.at(-1)?.target };
      }
      await this.resume();
      const result = this.outcomes.get(requestId);
      if (result) {
        if (['failed', 'rejected'].includes(result.status) || result.error) throw new Error(result.error?.message || result.error || 'Не удалось выполнить команду');
        return { status: 'applied', newTarget: result.newTarget || result.target };
      }
      await new Promise((resolve) => setTimeout(resolve, 350));
    }
    throw new Error('Выполнение команды ещё не подтверждено. Проверьте журнал.');
  }
  async loadDocument() {
    const generation = ++this.navigationGeneration;
    const query = new URLSearchParams({ ...this.viewContext, clientKey: this.clientKey });
    const document = await this.request(`/api/v2/document?${query}`);
    if (generation === this.navigationGeneration) this.render(document.document || document);
    return document;
  }
  context(target) {
    return { elementId: target?.id || target?.elementId || 'menu:list', view: this.viewContext.view, revision: this.document?.revision || 0,
      ...(this.viewContext.actionId ? { actionId: this.viewContext.actionId } : {}) };
  }
  async submit(input, { awaitingResult = false } = {}) {
    if (typeof input.text === 'string' && !input.text.trim()) return null;
    const body = { key: { clientKey: this.clientKey, seq: ++this.seq }, context: input.context || this.context(),
      ...(input.speech ? { speech: input.speech } : input.command ? { command: input.command } : { text: input.text.trim() }) };
    this.writeStorage('voicelist.v02.seq', String(this.seq));
    this.pending.set(body.key.seq, body);
    this.savePending();
    this.pollNow();
    return this.deliver(body, { awaitingResult });
  }
  savePending() { this.writeStorage('voicelist.v02.pending', JSON.stringify([...this.pending.values()])); }
  async deliver(body, { awaitingResult = false, retried = false } = {}) {
    // A resend from flush() while the first request is still out would be the same command
    // twice on the wire; the server dedupes it, but each copy costs a round trip.
    if (this.inFlight.has(body.key.seq)) return null;
    this.inFlight.add(body.key.seq);
    try {
      const receipt = await this.request('/api/v2/input', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      if (receipt.requestId) this.requests.set(receipt.requestId, body);
      this.pending.delete(body.key.seq); this.savePending();
      if (receipt.status === 'rejected' || receipt.error) throw Object.assign(new Error(receipt.error?.message || receipt.error || 'Команда отклонена'), { status: 400 });
      this.editorDirty = false;
      // A command still being worked on shows nothing new yet; whoever waits for its result
      // loads the document once it is there.
      if (!(awaitingResult && receipt.status === 'accepted')) await this.loadDocument();
      return receipt;
    } catch (error) {
      // Words spoken at a task are not lost because the list moved on under them: they are
      // sent again against the list as it is now, and so reach the task's log.
      if (error.status === 409 && !retried && body.text && body.context.elementId.startsWith('task:')) {
        await this.loadDocument();
        body.context = { ...body.context, revision: this.document.revision };
        this.inFlight.delete(body.key.seq);
        return this.deliver(body, { awaitingResult, retried: true });
      }
      if (error.status >= 400 && error.status < 500) { this.pending.delete(body.key.seq); this.savePending(); }
      this.showToast(error.message || 'Не удалось отправить. Повторим после подключения.');
      throw error;
    } finally { this.inFlight.delete(body.key.seq); }
  }
  async flush() { for (const body of this.pending.values()) await this.deliver(body); }
  handleInput(input) {
    return this.submit(input).catch(() => null);
  }
  async command(command, taskId = null, payload = {}, target = null) {
    try {
      const receipt = await this.submit({ context: this.context(target || (taskId ? { id: `task:${taskId}` } : null)), command: { command, actId: taskId, actType: taskId ? 'task' : 'list', payload } }, { awaitingResult: true });
      if (!receipt) return null;
      return receipt.status === 'accepted' ? await this.waitForCompletion(receipt.requestId) : receipt;
    } catch (error) { this.showToast(error.message); return null; }
  }
  async navigate(view, params = {}, remember = true) {
    if (remember) this.backStack.push({ context: { ...this.viewContext }, scroll: this.win.scrollY, logScroll: this.$('action-log-panel')?.scrollTop || 0 });
    this.editorDirty = false;
    this.viewContext = { ...params, view };
    delete this.viewContext.clientKey;
    await this.loadDocument();
    if (view === 'log') { const panel = this.$('action-log-panel'); panel.scrollTop = panel.scrollHeight; }
  }
  /** A «show» sent over the API or MCP: pushed while the page is open, or asked for when it
   *  becomes active. Not taken while the person is in the middle of something: the screen must
   *  not move under a finger or away from unsaved words. Confirmed only once drawn, so what
   *  was not taken stays flagged on the server. */
  async showPushed({ id, context }) {
    if (!context?.view || this.dom.visibilityState === 'hidden') return;
    if (this.gesture.state !== 'idle' || this.dragController?.active || this.editorDirty || this.transcriptEditor) return;
    // The socket and the request for news may both bring the same one.
    if (this.drawingShow === id) return;
    this.drawingShow = id;
    try {
      if (this.drawnShow !== id) {
        await this.navigate(context.view, context);
        this.win.scrollTo?.(0, 0);
        this.drawnShow = id;
      }
      await this.request('/api/v2/shown', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ screen: this.screenId, id }) });
    } catch { /* still flagged: the next visit to the page draws or confirms it */ }
    finally { this.drawingShow = null; }
  }
  /** The page became active: whatever happened while it slept is fetched now. The socket is
   *  opened anew, because one that slept may look open and be dead. */
  wake() {
    if (!this.connected || this.dom.visibilityState === 'hidden') return;
    // Several signals announce one return; one round is enough for them.
    if (Date.now() - (this.wokeAt || 0) < 500) return;
    this.wokeAt = Date.now();
    this.quietPolls = 0; this.missedPush = false;
    this.gesture.cancel();
    this.closeSocket();
    this.openSocket();
    void this.resume().then(() => this.schedulePoll());
  }
  /** A screen the server composed on request («покажи …»): drawn as it arrived. */
  show({ context, document }) {
    this.gesture.cancel(); this.dragController?.cancel();
    this.backStack.push({ context: { ...this.viewContext }, scroll: this.win.scrollY, logScroll: this.$('action-log-panel')?.scrollTop || 0 });
    this.editorDirty = false;
    this.viewContext = { ...context };
    this.navigationGeneration += 1;
    this.render(document);
    this.win.scrollTo?.(0, 0);
  }
  /** Screens that show tasks out of the tree, one flat row each. */
  isFlat() { return ['frontier', 'show'].includes(this.viewContext.view); }
  async close() {
    const back = this.backStack.pop() || { context: { view: 'list' }, scroll: 0 };
    await this.navigate(back.context.view, back.context, false);
    this.win.scrollTo?.(0, back.scroll);
    if (this.$('action-log-panel')) this.$('action-log-panel').scrollTop = back.logScroll || 0;
  }
  connection(text) { if (this.$('v02-connection')) { this.$('v02-connection').textContent = text; this.$('v02-connection').hidden = !text; } }
  mount() {
    if (this.mounted) return;
    this.mounted = true;
    const style = this.node('style', {}, clientStyles); this.dom.head.append(style);
    const root = this.$('app-root');
    this.dragController = new DragController({ container: this.$('list-container'), header: root.querySelector('header'), window: this.win,
      onDrop: (id, arranged) => { this.applyCollapse(); void this.command('reorderItems', id, { arranged }); }, onRestored: () => this.applyCollapse() });
    root.prepend(this.node('div', { id: 'v02-connection', className: 'v02-connection', role: 'status', hidden: true }));
    root.append(this.node('div', { id: 'v02-toast-stack', className: 'v02-toast-stack', 'aria-live': 'polite' }));
    root.append(this.node('div', { id: 'v02-transcript', className: 'v02-transcript', hidden: true, 'aria-live': 'polite' }));
    const search = this.node('form', { className: 'v02-search', id: 'v02-search' });
    const searchInput = this.node('input', { type: 'search', placeholder: 'Поиск задач', 'aria-label': 'Поиск задач' });
    search.append(searchInput, this.node('button', { className: 'v02-primary', type: 'submit' }, 'Найти'));
    search.onsubmit = (event) => { event.preventDefault(); void this.navigate('search', { query: searchInput.value }); };
    root.querySelector('header').after(search);
    const bind = (id, handler) => { if (this.$(id)) this.$(id).onclick = handler; };
    bind('frontier-tab-btn', () => this.navigate(this.viewContext.view === 'frontier' ? 'list' : 'frontier'));
    bind('view-toggle-btn', () => this.navigate(this.viewContext.view === 'log' ? 'list' : 'log'));
    bind('settings-btn', () => this.navigate('settings'));
    bind('settings-close', () => this.close());
    bind('add-btn', () => this.openAdd());
    bind('btn-cancel', () => this.$('modal-overlay').classList.remove('open'));
    bind('btn-confirm', () => this.saveAdd());
    bind('task-page-close', () => this.close());
    bind('task-page-save', () => this.saveTask());
    bind('task-page-add-child', async () => {
      const input = this.$('task-page-child-input'); if (!input.value.trim()) return;
      await this.command('addChild', this.editorNode?.props.taskId, { title: input.value.trim() }); input.value = '';
    });
    bind('undo-btn', () => this.command('undo'));
    bind('workflowy-import-btn', async () => {
      const status = this.$('workflowy-import-status'); status.textContent = 'Импорт…';
      const result = await this.command('importWorkflowy', null, { url: this.$('workflowy-url-input').value.trim() });
      status.textContent = result ? 'Импорт завершён' : 'Не удалось импортировать';
    });
    for (const id of ['input-title']) if (this.$(id)) this.$(id).onkeydown = (event) => { if (event.key === 'Enter') void this.saveAdd(); };
    for (const id of ['task-page-title', 'task-page-status']) if (this.$(id)) this.$(id).oninput = () => { this.editorDirty = true; };
    const menus = { 'frontier-tab-btn': 'frontier', 'settings-btn': 'settings', 'view-toggle-btn': 'log', 'add-btn': 'add', 'dialogues-tab-btn': 'dialogues' };
    for (const [id, menu] of Object.entries(menus)) if (this.$(id)) this.$(id).dataset.componentId = `menu:${menu}`;
    this.bindGestures(root);
    this.win.addEventListener('pagehide', () => this.disconnect());
    // Phones do not always say «visible» on return: a page restored from the back-forward
    // cache, or brought to the front, may only send these.
    this.win.addEventListener('pageshow', (event) => { if (event.persisted) { this.connected = true; this.wake(); } });
    this.win.addEventListener('focus', () => { if (!this.socketOpen()) this.wake(); });
    // A microphone permission prompt blurs the window. Cancelling the whole
    // gesture here would stop ASR immediately, so blur only aborts an active
    // drag. Page hiding still cancels every in-progress input safely.
    this.win.addEventListener('blur', () => {
      if (this.gesture.state === 'dragging') this.gesture.cancel();
      else this.dragController.cancel();
    });
    this.dom.addEventListener('visibilitychange', () => {
      if (this.dom.visibilityState === 'hidden') {
        this.gesture.cancel(); this.dragController.cancel(); clearTimeout(this.pollTimer); this.closeSocket(); return;
      }
      // Вкладку вернули: сразу и догоняем пропущенное, и снова слушаем сервер.
      this.wokeAt = 0;
      this.wake();
    });
    this.win.addEventListener('online', () => this.wake());
  }
  render(document) {
    if (document.schemaVersion !== 1 || !document.root) throw new Error('Неподдерживаемый документ интерфейса');
    if (!this.document) this.cursor = document.cursor ?? this.cursor;
    this.document = document;
    const renderKey = JSON.stringify([document.view, document.root]);
    if (renderKey === this.renderKey) return;
    this.renderKey = renderKey;
    const logPanel = this.$('action-log-panel');
    const keepLogAtEnd = this.$('app-root').dataset.viewMode === 'log' && logPanel.scrollTop + logPanel.clientHeight >= logPanel.scrollHeight - 3;
    const logScroll = logPanel.scrollTop;
    this.nodes.clear(); walk(document.root, (node) => this.nodes.set(node.id, node));
    const view = document.view?.view || document.view || this.viewContext.view;
    this.$('app-root').dataset.viewMode = view;
    this.$('app-root').style.setProperty('--v02-header-height', `${this.dom.querySelector('header').getBoundingClientRect().height}px`);
    const list = this.$('list-container'); list.replaceChildren();
    const log = this.$('action-log-list'); log.replaceChildren();
    this.$('action-log-panel').hidden = view !== 'log';
    this.$('list-container').hidden = !['list', 'frontier', 'search', 'show'].includes(view);
    if (!['dialogues'].includes(view)) this.$('app-root').dataset.dialoguesOpen = 'false';
    this.$('v02-search').hidden = !['list', 'frontier', 'search', 'show'].includes(view);
    this.$('settings-overlay').classList.toggle('open', view === 'settings');
    this.$('settings-overlay').setAttribute('aria-hidden', String(view !== 'settings'));
    this.$('task-page').classList.toggle('open', view === 'edit');
    this.$('task-page').setAttribute('aria-hidden', String(view !== 'edit'));
    this.$('v02-action-page')?.remove();
    this.$('frontier-tab-btn').classList.toggle('active', view === 'frontier');
    this.$('view-toggle-btn').textContent = view === 'log' ? 'Список' : 'Журнал';
    for (const child of document.root.children || []) this.renderComponent(child, list);
    if (!list.children.length && ['list', 'frontier', 'search', 'show'].includes(view)) list.append(this.node('div', { className: 'empty-state' }, ['search', 'show'].includes(view) ? 'Ничего не найдено.' : 'Пока нет задач. Нажмите +, чтобы добавить.'));
    this.applyCollapse();
    if (view === 'log') logPanel.scrollTop = keepLogAtEnd ? logPanel.scrollHeight : logScroll;
    if (view === 'dialogues') this.realtime?.openDialogues();
  }
  renderComponent(component, parent) {
    const p = component.props || {};
    switch (component.type) {
      case 'application': for (const child of component.children || []) this.renderComponent(child, parent); break;
      case 'task-list':
        if (p.caption) parent.append(this.node('div', { className: 'search-summary' }, p.caption));
        if (p.query) parent.append(this.node('div', { className: 'search-summary' }, `Поиск: ${p.query}`));
        if (p.focusHighlights?.length) parent.append(this.node('div', { className: 'frontier-focus-strip' }, `Фокус: ${p.focusHighlights.map(x => x.title).join(' · ')}`));
        for (const child of component.children || []) this.renderComponent(child, parent); break;
      case 'toolbar': this.$('undo-btn').disabled = p.canUndo === false; if (p.title) this.dom.querySelector('header h1').textContent = p.title; break;
      case 'task': parent.append(this.renderTask(component)); break;
      case 'action-list': for (const child of component.children || []) this.renderComponent(child, this.$('action-log-list')); break;
      case 'action': parent.append(this.renderAction(component)); break;
      case 'action-page': this.renderActionPage(component); break;
      case 'task-editor': this.renderEditor(component); break;
      case 'text': parent.append(this.node('div', { className: p.className === 'frontier-focus-strip' ? p.className : 'search-summary', 'data-component-id': component.id }, p.text || '')); break;
      case 'settings': case 'dialogues': break;
      default: parent.append(this.node('div', { className: 'v02-error' }, `Неизвестный компонент: ${component.type}`));
    }
  }
  renderTask(component) {
    const p = component.props;
    const wrap = this.node('div', { className: 'list-item-wrapper', 'data-id': p.taskId, 'data-act-id': p.taskId, 'data-act-type': 'task', 'data-level': p.level || 0, 'data-component-id': component.id });
    wrap.style.marginLeft = `${(p.level || 0) * 24}px`;
    const row = this.node('div', { className: 'list-item', 'data-act-id': p.taskId, 'data-act-type': 'task', tabIndex: 0 });
    const head = this.node('div', { className: 'item-head' });
    const copy = this.node('div', { className: 'item-copy' });
    const title = this.node('div', { className: 'item-title' });
    if (p.hasChildren) title.append(this.node('span', { className: 'chevron' }, this.isCollapsed(p.taskId) ? '▶' : '▼'));
    title.append(this.dom.createTextNode(p.title || ''));
    copy.append(title);
    if (p.tags?.length) { const tags = this.node('div', { className: 'item-tags' }); for (const tag of p.tags) tags.append(this.node('span', { className: 'item-tag' }, tag)); copy.append(tags); }
    const side = this.node('div', { className: 'item-side' });
    const badge = this.node('span', { className: 'status-badge' }, p.status || 'Open'); badge.style.setProperty('--badge-color', colors[p.status] || colors.Open);
    side.append(badge, this.node('div', { className: 'item-index' + (this.isFlat() ? ' item-deadline' : '') }, this.isFlat() ? deadlineDaysLabel(p.deadline) : p.index || ''));
    head.append(copy, side); row.append(head); wrap.append(row);
    if (p.grok) wrap.append(this.renderGrokSummary(p.taskId, p.grok));
    row.onkeydown = (event) => { if (event.key === 'Enter') void this.navigate('edit', { taskId: p.taskId }); };
    row.ondblclick = () => this.navigate('edit', { taskId: p.taskId });
    return wrap;
  }
  applyCollapse() {
    const hiddenAt = [];
    for (const wrap of this.$('list-container').querySelectorAll('.list-item-wrapper')) {
      const level = Number(wrap.dataset.level);
      while (hiddenAt.length && hiddenAt.at(-1) >= level) hiddenAt.pop();
      wrap.hidden = hiddenAt.length > 0;
      if (this.isCollapsed(wrap.dataset.id)) hiddenAt.push(level);
    }
  }
  /** The tree opens folded: every branch stays shut until it is opened on this page. */
  isCollapsed(taskId) { return this.collapsed.get(taskId) ?? true; }
  renderAction(component) {
    const p = component.props; const id = p.actionId || component.id.replace(/^action:/, '');
    this.seenActions.add(id);
    const row = this.node('div', { className: 'action-log-row', 'data-log-id': id, 'data-component-id': component.id, tabIndex: 0 });
    const origin = { 'gemini-live': 'Gemini', 'gpt-live': 'GPT-Live', schedule: 'Расписание', grok: 'Грок' }[p.source] || '';
    row.append(
      this.node('div', { className: 'action-log-label' }, p.heard || p.transcript || p.text || 'Реплика пользователя'),
      this.node('div', { className: 'action-log-status' }, p.status || ''),
      this.node('div', { className: 'action-log-meta' }, [origin, p.createdAt || ''].filter(Boolean).join(' · '))
    );
    // The recognised phrase can be nonsense while the model understood perfectly. Its own
    // words are shown under the row, which is what makes such a line readable at all.
    if (p.answer && p.answer !== p.label) row.append(this.node('div', { className: 'action-log-answer' }, p.answer));
    row.onclick = () => this.navigate('action', { actionId: id });
    row.onkeydown = (event) => { if (event.key === 'Enter') row.click(); };
    return row;
  }
  renderCommandCard(view, { onReveal, contextId } = {}) {
    const interactive = typeof onReveal === 'function';
    const card = this.node(interactive ? 'button' : 'div', {
      className: `v02-command-card${interactive ? ' v02-context-trigger' : ''}`,
      ...(interactive ? { type: 'button', 'aria-expanded': 'false', 'aria-controls': contextId } : {}),
      'data-command-type': view?.type || 'unknown'
    });
    const heading = this.node('span', { className: 'v02-command-heading' }, view?.actionLabel || 'Неизвестная команда');
    card.append(heading);
    if (view?.targetLabel) card.append(this.node('span', { className: 'v02-command-target' }, view.targetLabel));
    for (const field of view?.fields || []) {
      const row = this.node('span', { className: 'v02-command-field' });
      row.append(this.node('span', { className: 'v02-command-field-label' }, field.label), this.node('span', { className: 'v02-command-field-value' }, field.value));
      card.append(row);
    }
    if (interactive) card.onclick = onReveal;
    return card;
  }
  renderActionPage(component) {
    const p = component.props;
    const page = this.node('section', { id: 'v02-action-page', className: 'v02-action-page', 'data-component-id': component.id, 'aria-label': 'История действия' });
    const bar = this.node('div', { className: 'task-page-bar' });
    const close = this.node('button', { id: 'action-close', className: 'task-page-close' }, 'Закрыть'); close.onclick = () => this.close();
    const rollback = this.node('button', { id: 'action-rollback', className: 'task-page-save', disabled: p.canRollback === false }, p.rolledBack ? 'Откат выполнен' : 'Откатить');
    rollback.onclick = () => this.handleInput({ context: this.context(component), command: { command: 'rollbackAction', actId: p.actionId, actType: 'action', payload: { actionId: p.actionId } } });
    bar.append(close, rollback); page.append(bar);
    const body = this.node('div', { className: 'v02-action-body' });
    body.append(this.node('h2', {}, 'История действия'));
    for (const [recordIndex, record] of (p.records || []).entries()) {
      const block = this.node('section', { className: 'v02-journal-record', 'data-entry-id': record.id });
      if (record.kind === 'text') {
        block.append(this.node('small', { className: 'v02-record-marker' }, record.corrects ? 'Корректировка' : 'Исходная команда'));
        block.append(this.node('div', { className: 'v02-section-label' }, 'Команда пользователя'));
        block.append(this.node('div', { className: 'v02-message', 'data-role': 'user' }, record.userText || ''));

        const contextId = `v02-model-context-${recordIndex}`;
        const hasContext = record.modelContext != null;
        const disclosure = this.node('button', {
          className: 'v02-context-disclosure', type: 'button', 'aria-expanded': 'false', 'aria-controls': contextId,
          disabled: !hasContext
        });
        const disclosureLabel = this.node('span', {}, hasContext ? 'Контекст модели' : 'Контекст модели недоступен');
        const disclosureState = this.node('span', { className: 'v02-context-state', 'aria-hidden': 'true' }, hasContext ? 'Показать ›' : '');
        disclosure.append(disclosureLabel, disclosureState);
        const context = this.node('pre', { id: contextId, className: 'v02-model-context', hidden: true }, hasContext ? JSON.stringify(record.modelContext, null, 2) : '');
        const revealers = [];
        const toggleContext = () => {
          if (!hasContext) return;
          context.hidden = !context.hidden;
          const expanded = !context.hidden;
          disclosure.setAttribute('aria-expanded', String(expanded));
          disclosureState.textContent = expanded ? 'Скрыть ⌄' : 'Показать ›';
          for (const control of revealers) control.setAttribute('aria-expanded', String(expanded));
        };
        disclosure.onclick = toggleContext;
        block.append(disclosure, context);

        const output = this.node('div', { className: 'v02-model-output' });
        if (record.answer) {
          output.append(this.node('div', { className: 'v02-section-label' }, 'Ответ модели'));
          const answer = this.node('button', {
            className: 'v02-action-card v02-model-answer v02-context-trigger', type: 'button',
            'aria-expanded': 'false', 'aria-controls': contextId
          }, record.answer);
          answer.onclick = toggleContext; revealers.push(answer); output.append(answer);
        }
        if (record.commandViews?.length) {
          output.append(this.node('div', { className: 'v02-section-label' }, 'Действия модели'));
          const commands = this.node('div', { className: 'v02-command-list' });
          for (const view of record.commandViews) {
            const card = this.renderCommandCard(view, { onReveal: toggleContext, contextId });
            revealers.push(card); commands.append(card);
          }
          output.append(commands);
        }
        if (output.children.length) block.append(output);
      } else if (record.kind === 'speech') {
        // What was actually said. The voice model has already interpreted it, so there is no
        // model context to reveal here — the interpretation is the next record.
        block.append(this.node('small', { className: 'v02-record-marker' }, record.role === 'assistant' ? 'Ответ голосом' : 'Сказано голосом'));
        block.append(this.node('div', { className: 'v02-message', 'data-role': record.role || 'user' }, record.userText || record.answer || ''));
      } else {
        const byVoice = record.source && record.source !== 'ui';
        block.append(this.node('small', { className: 'v02-record-marker' },
          byVoice ? 'Действие голосового агента' : record.corrects ? 'Корректировка интерфейса' : 'Команда интерфейса'));
        // What the model says it heard, next to what it did with it.
        if (record.heard) {
          block.append(this.node('div', { className: 'v02-section-label' }, 'Модель услышала'));
          block.append(this.node('div', { className: 'v02-message', 'data-role': 'user' }, record.heard));
        }
        block.append(this.renderCommandCard(record.commandView));
      }
      body.append(block);
    }
    const form = this.node('form', { className: 'v02-correction-form' });
    const input = this.node('textarea', { id: 'action-correction-input', placeholder: 'Что нужно исправить?', 'aria-label': 'Корректировка действия' });
    input.oninput = () => { this.editorDirty = !!input.value; };
    form.append(input, this.node('button', { type: 'submit' }, 'Отправить'));
    form.onsubmit = async (event) => { event.preventDefault(); if (!input.value.trim()) return; await this.handleInput({ text: input.value, context: this.context(component) }); };
    body.append(form, this.node('small', {}, 'Или удерживайте элемент действия и говорите. Ответ появится текстом.'));
    page.append(body); this.$('app-root').append(page);
  }
  renderEditor(component) {
    this.editorNode = component; const p = component.props;
    this.$('task-page').dataset.componentId = component.id;
    this.$('task-page-title').value = p.title || '';
    this.$('task-page-status').value = p.status || 'Open';
    const link = this.$('task-page-parent'); link.hidden = !p.parent; link.textContent = p.parent?.title || '';
    link.onclick = (event) => { event.preventDefault(); void this.navigate('edit', { taskId: p.parent.id || p.parent.taskId }); };
    const children = this.$('task-page-subtasks'); children.replaceChildren();
    for (const child of p.subtasks || []) {
      const row = this.node('div', { className: 'task-page-subtask', 'data-id': child.id || child.taskId, 'data-component-id': `task:${child.id || child.taskId}` });
      row.append(this.node('span', {}, child.title), this.node('small', {}, child.status));
      row.onclick = () => this.navigate('edit', { taskId: child.id || child.taskId }); children.append(row);
    }
    this.renderBrief(p);
    this.renderTaskThread(p);
    this.renderGrok(p);
  }
  /** The brief of the task and the comments on it, above its thread. */
  renderBrief(p) {
    let section = this.$('task-page-brief');
    if (!section) {
      section = this.node('section', { id: 'task-page-brief', className: 'v02-brief' });
      section.append(this.node('h3', {}, 'Бриф'), this.node('div', { id: 'task-brief-text', className: 'v02-brief-text' }));
      const comments = this.node('section', { id: 'task-page-comments', className: 'v02-brief' });
      comments.append(this.node('h3', {}, 'Комментарии'), this.node('div', { id: 'task-comment-list', className: 'v02-task-log-list' }));
      this.$('task-page').querySelector('.task-page-body').append(section, comments);
    }
    const asked = this.viewContext.focus === 'brief';
    section.hidden = !p.taskId || !(p.brief || asked);
    const text = this.$('task-brief-text');
    text.replaceChildren(p.brief ? this.grokText(p.brief) : this.node('div', { className: 'v02-task-log-empty' }, 'Брифа пока нет.'));
    this.$('task-page-comments').hidden = !p.comments?.length;
    const list = this.$('task-comment-list'); list.replaceChildren();
    for (const comment of p.comments || []) {
      const row = this.node('div', { className: 'v02-comment' });
      row.append(this.node('div', { className: 'v02-task-log-time' }, grokTime(comment.at)), this.grokText(comment.text));
      list.append(row);
    }
    // Scrolled to once: a later redraw of the same card must not pull the page back.
    if (asked) { delete this.viewContext.focus; section.scrollIntoView?.({ block: 'start' }); }
  }
  /** What the person said holding this task, oldest first, like a thread. A tap opens the
   *  action, where what the model did with the phrase can be seen, corrected or rolled back.
   *  The rows are not components of their own, so a hold on one speaks about the task. */
  renderTaskThread(p) {
    let section = this.$('task-page-thread');
    if (!section) {
      section = this.node('section', { id: 'task-page-thread', className: 'v02-task-log' });
      section.append(this.node('h3', {}, 'Тред задачи'), this.node('div', { id: 'task-thread-list', className: 'v02-task-log-list' }));
      this.$('task-page').querySelector('.task-page-body').append(section);
    }
    section.hidden = !p.thread;
    const list = this.$('task-thread-list'); list.replaceChildren();
    if (!p.thread) return;
    if (!p.thread.entries.length) list.append(this.node('div', { className: 'v02-task-log-empty' }, 'Пока пусто. Удерживайте задачу и говорите.'));
    if (p.thread.total > p.thread.entries.length) list.append(this.node('div', { className: 'v02-task-log-empty' }, `Показаны последние ${p.thread.entries.length} из ${p.thread.total}`));
    for (const item of p.thread.entries) {
      const row = this.node('div', { className: 'v02-task-log-row', 'data-log-id': item.entryId, tabIndex: 0, role: 'button' });
      row.append(this.node('div', { className: 'v02-task-log-time' }, grokTime(item.at)), this.node('div', {}, item.text));
      row.onclick = () => this.navigate('action', { actionId: item.actionId });
      row.onkeydown = (event) => { if (event.key === 'Enter') row.click(); };
      list.append(row);
    }
  }
  /** Under a frontier task: the last word of its Grok thread. A tap opens the card on it. */
  renderGrokSummary(taskId, summary) {
    // The block belongs to its task: holding it speaks about that task, a tap opens the card.
    const block = this.node('div', { className: `v02-grok-summary v02-grok-${summary.kind}`, 'data-component-id': `task:${taskId}`, 'data-grok': taskId, role: 'button', tabIndex: 0 });
    block.append(this.node('div', { className: 'v02-grok-summary-text' }, summary.text), this.node('div', { className: 'v02-grok-time' }, grokTime(summary.at)));
    block.onkeydown = (event) => { if (event.key === 'Enter') void this.openGrok(taskId); };
    return block;
  }
  openGrok(taskId) { return this.navigate('edit', { taskId, focus: 'grok' }); }
  /** The Grok block of the task card. It is built once and kept: a reply redraws the thread,
   *  and the field keeps whatever is being typed into it. */
  renderGrok(p) {
    let section = this.$('task-page-grok');
    if (!section) {
      section = this.node('section', { id: 'task-page-grok', className: 'v02-grok' });
      const form = this.node('form', { className: 'v02-grok-form' });
      const input = this.node('textarea', { id: 'grok-input', placeholder: 'Что поручить Гроку?', 'aria-label': 'Поручение Гроку' });
      const send = this.node('button', { id: 'grok-send', type: 'submit', className: 'v02-primary' }, 'Делегировать Гроку');
      // A deep link into the bot's app: the task goes into its field, the person sends it.
      // Same window: a browser hands a grokbot:// link to the app from the page itself, while a
      // new tab opened for it is often left blank and the app never starts.
      const open = this.node('a', { id: 'grok-open', className: 'v02-grok-open' }, 'Открыть в Гроке');
      const actions = this.node('div', { className: 'v02-grok-actions' }); actions.append(open, send);
      form.append(input, actions);
      form.onsubmit = (event) => { event.preventDefault(); void this.delegateToGrok(); };
      section.append(this.node('h3', {}, 'Грок'), this.node('div', { id: 'grok-thread', className: 'v02-grok-thread' }),
        this.node('div', { id: 'grok-pages', className: 'v02-grok-pages' }), this.node('div', { id: 'grok-status', className: 'v02-grok-status' }), form);
      this.$('task-page').querySelector('.task-page-body').append(section);
    }
    const grok = p.grok;
    section.hidden = p.mode === 'add' || !p.taskId || !grok;
    if (section.hidden) return;
    if (section.dataset.taskId !== p.taskId) { this.$('grok-input').value = ''; section.dataset.taskId = p.taskId; }
    this.$('grok-status').textContent = grok.configured ? '' : 'Грок не подключён';
    this.$('grok-send').disabled = !grok.configured || Boolean(this.grokSending);
    const open = this.$('grok-open');
    if (grok.link) { open.href = grok.link; open.removeAttribute('aria-disabled'); } else { open.removeAttribute('href'); open.setAttribute('aria-disabled', 'true'); }
    const pages = this.$('grok-pages'); pages.replaceChildren();
    if (grok.pages?.length) {
      pages.append(this.node('div', { className: 'v02-section-label' }, 'Страницы Грока'));
      for (const page of grok.pages) {
        const item = this.node('div', { className: 'v02-grok-page', 'data-page-id': page.id });
        item.append(this.node('a', { href: page.url, target: '_blank', rel: 'noopener noreferrer' }, page.title), this.node('small', {}, ` · ${grokTime(page.updatedAt || page.createdAt)}`));
        pages.append(item);
      }
    }
    const thread = this.$('grok-thread'); thread.replaceChildren();
    const messages = grok.messages || [];
    const lastSpoken = messages.filter(message => message.role !== 'system').at(-1);
    for (const message of messages) {
      const row = this.node('div', { className: `v02-grok-message`, 'data-role': message.role, 'data-message-id': message.id });
      if (message.role === 'system') row.append(this.node('small', {}, message.text));
      else {
        row.append(this.node('div', { className: 'v02-grok-meta' }, `${message.role === 'grok' ? 'Грок' : 'Вы'} · ${grokTime(message.at)}`));
        row.append(this.grokText(message.text));
      }
      const stale = Boolean(message.stale);
      if (message.role === 'user' && (message.state === 'failed' || stale)) {
        const retry = this.node('button', { type: 'button', className: 'v02-grok-retry', disabled: !grok.configured }, 'Повторить');
        retry.onclick = () => this.delegateToGrok({ messageId: message.id, text: message.text });
        row.append(retry);
      }
      thread.append(row);
      if (message === lastSpoken && message.role === 'user' && message.state !== 'failed' && !stale) thread.append(this.node('div', { className: 'v02-grok-working' }, 'Грок работает…'));
    }
    // A call still out may be lost with a restart; the server says so once it is stale, and
    // only a fresh document can show that.
    clearTimeout(this.grokStaleTimer);
    if (messages.some(message => message.state === 'sending' && !message.stale)) this.grokStaleTimer = setTimeout(() => { if (this.viewContext.view === 'edit') void this.loadDocument(); }, GROK_STALE_MS + 1000);
    // Opened from the frontier: shown once, not on every reply that redraws the card.
    if (this.viewContext.focus === 'grok') { delete this.viewContext.focus; section.scrollIntoView?.({ block: 'start' }); }
  }
  /** Grok writes plain text. It is shown as text, with line breaks kept and links made
   *  clickable; nothing it sends is parsed as markup. */
  grokText(text) {
    const block = this.node('div', { className: 'v02-grok-text' });
    let at = 0;
    for (const match of String(text).matchAll(/https?:\/\/[^\s<>"']+/g)) {
      let url = match[0].replace(/[.,;:!?»]+$/u, '');
      // A closing bracket belongs to the link only when the link opened one (wiki/Mercury_(planet)).
      while (url.endsWith(')') && (url.match(/\(/g) || []).length < (url.match(/\)/g) || []).length) url = url.slice(0, -1).replace(/[.,;:!?»]+$/u, '');
      block.append(this.dom.createTextNode(text.slice(at, match.index)));
      block.append(this.node('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, url));
      at = match.index + url.length;
    }
    block.append(this.dom.createTextNode(text.slice(at)));
    return block;
  }
  async delegateToGrok(retry = null) {
    const taskId = this.editorNode?.props.taskId; const input = this.$('grok-input');
    const text = (retry?.text ?? input.value).trim();
    if (!taskId || !text || this.grokSending) return;
    this.grokSending = true; this.$('grok-send').disabled = true;
    try {
      await this.request('/api/grok/delegate', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ taskId, messageId: retry?.messageId || this.win.crypto.randomUUID(), text }) });
      if (!retry && this.$('task-page-grok').dataset.taskId === taskId) input.value = '';
    } catch (error) { this.showToast(error.message); }
    finally { this.grokSending = false; this.$('grok-send').disabled = !this.editorNode?.props.grok?.configured; }
    await this.loadDocument();
  }
  async saveTask() {
    const p = this.editorNode?.props; if (!p) return;
    const title = this.$('task-page-title').value.trim(); if (!title) return;
    const status = this.$('task-page-status').value;
    if (p.mode === 'add' || !p.taskId) { await this.command(p.parentId ? 'addChild' : 'addItem', p.parentId, { title, status }); return this.close(); }
    // Capture every draft before the first reply renders the page again.
    if (title !== p.title) await this.command('editItem', p.taskId, { title });
    if (status !== p.status) await this.command('setStatus', p.taskId, { status });
    this.showToast('Сохранено');
  }
  openAdd(parentId = null) {
    this.addParentId = parentId;
    this.$('input-title').value = '';
    this.$('modal-title').textContent = parentId ? 'Новая подзадача' : 'Новый элемент';
    this.$('modal-overlay').classList.add('open'); this.$('input-title').focus();
  }
  async saveAdd() {
    const title = this.$('input-title').value.trim(); if (!title) return;
    const result = await this.command(this.addParentId ? 'addChild' : 'addItem', this.addParentId, { title });
    if (result) this.$('modal-overlay').classList.remove('open');
  }
  showToast(message, actionId) {
    const button = this.node('button', { className: 'v02-toast', type: 'button' }, message);
    if (actionId) button.onclick = () => this.navigate('action', { actionId });
    this.$('v02-toast-stack')?.append(button); setTimeout(() => button.remove(), 2000);
  }
  bindGestures(root) {
    // Pointer preventDefault alone cannot stop native touch panning. Once the
    // hold has selected voice/drag, keep the touch stream; pre-hold moves still
    // use native scrolling and cancel the pending hold normally.
    root.addEventListener('touchmove', (event) => {
      if (['recording', 'editing', 'dragging', 'swiping', 'cancelled'].includes(this.gesture.state)) event.preventDefault();
    }, { passive: false });
    root.addEventListener('pointerdown', (event) => {
      // A new deliberate press must not be swallowed by the preceding gesture's click guard.
      this.suppressClickUntil = 0;
      if (event.button !== 0 || event.target.closest('input,textarea,select')) return;
      this.edgeStart = event.clientY <= 35 ? point(event) : null;
      if (this.edgeStart) return;
      const element = event.target.closest('[data-component-id]'); if (!element) return;
      const node = this.nodes.get(element.dataset.componentId);
      const taskId = node?.props.taskId || element.closest('[data-id]')?.dataset.id;
      this.pointerId = event.pointerId;
      this.gesture.begin(point(event), { id: element.dataset.componentId, element, node, taskId, draggable: !!taskId && this.viewContext.view === 'list' });
    });
    this.dom.addEventListener('pointermove', (event) => {
      if (this.edgeStart) return;
      if (this.gesture.state !== 'idle' && event.pointerId === this.pointerId) {
        const state = this.gesture.move(point(event));
        if (['recording', 'editing', 'dragging', 'swiping', 'cancelled'].includes(state)) event.preventDefault();
        if (state === 'editing') this.transcriptHint(editHint, 'editing');
        if (state === 'cancelled') this.transcriptHint('Ввод отменён', 'cancelled');
      }
    }, { passive: false });
    this.dom.addEventListener('pointerup', (event) => {
      if (this.edgeStart) { if (event.clientY - this.edgeStart.y > 50) void this.navigate('log'); this.edgeStart = null; return; }
      if (event.pointerId !== this.pointerId) return;
      const cancelled = this.gesture.state === 'cancelled';
      const suppress = this.gesture.state !== 'holding' && this.gesture.state !== 'idle';
      if (suppress) this.suppressClickUntil = Date.now() + 400;
      void this.gesture.end(point(event));
      if (cancelled) this.$('v02-transcript').hidden = true;
    });
    this.dom.addEventListener('pointercancel', () => { this.edgeStart = null; this.gesture.cancel(); });
    root.addEventListener('click', (event) => { if (Date.now() < (this.suppressClickUntil || 0)) { event.preventDefault(); event.stopImmediatePropagation(); } }, true);
    let logStart;
    const panel = this.$('action-log-panel');
    panel.addEventListener('pointerdown', (event) => { logStart = { y: event.clientY, bottom: panel.scrollTop + panel.clientHeight >= panel.scrollHeight - 3 }; });
    const finishLogSwipe = (y) => { if (this.viewContext.view === 'log' && logStart?.bottom && logStart.y - y > 65) { this.gesture.cancel(); this.suppressClickUntil = Date.now() + 400; void this.close(); } logStart = null; };
    panel.addEventListener('pointerup', (event) => finishLogSwipe(event.clientY));
    // Touch scrolling can cancel the pointer stream; the native touchend still closes at the boundary.
    panel.addEventListener('touchstart', (event) => { logStart = { y: event.touches[0].clientY, bottom: panel.scrollTop + panel.clientHeight >= panel.scrollHeight - 3 }; }, { passive: true });
    panel.addEventListener('touchend', (event) => { if (event.changedTouches[0]) finishLogSwipe(event.changedTouches[0].clientY); }, { passive: true });
  }
  tap(target) {
    if (!target.taskId || target.element.closest('#task-page')) return;
    if (target.element.dataset.grok) { void this.openGrok(target.element.dataset.grok); return; }
    if (this.isFlat() && target.node?.props.parent) {
      const existing = target.element.previousElementSibling;
      if (existing?.classList.contains('frontier-parent-wrapper')) { existing.remove(); target.element.style.marginLeft = '0px'; return; }
      const parent = target.node.props.parent;
      const contextRow = this.node('div', { className: 'list-item-wrapper frontier-parent-wrapper', 'data-id': `parent:${parent.id}` });
      const row = this.node('div', { className: 'list-item frontier-parent-item' }); row.append(this.node('div', { className: 'item-title' }, parent.title)); contextRow.append(row);
      contextRow.onclick = () => { if (parent.id !== '__root__') void this.navigate('edit', { taskId: parent.id }); };
      target.element.before(contextRow); target.element.style.marginLeft = '24px'; return;
    }
    if (target.node?.props.hasChildren) {
      this.collapsed.set(target.taskId, !this.isCollapsed(target.taskId));
      this.applyCollapse(); const chevron = target.element.querySelector('.chevron'); if (chevron) chevron.textContent = this.collapsed.get(target.taskId) ? '▶' : '▼';
    } else void this.navigate('edit', { taskId: target.taskId });
  }
  prepareVoice(target) {
    this.cancelVoice();
    // A voice still listening after release keeps its words but stops drawing the overlay.
    if (this.tailVoice?.live) { this.tailVoice.live = false; if (this.$('v02-transcript')) this.$('v02-transcript').hidden = true; }
    const voice = { target, text: '', final: '', error: false, ready: false, shown: false, live: true, asr: this.asrFactory(target) };
    this.voice = voice;
    voice.asr.start({
      onReady: () => { voice.ready = true; this.drawVoice(voice); },
      onInterim: (text) => { voice.text = text; this.drawVoice(voice); },
      onFinal: (text) => { voice.final = text; voice.text = text; this.drawVoice(voice); },
      onError: (code) => { voice.error = asrErrors[code] || asrErrors.aborted; this.drawVoice(voice); }
    });
    return voice;
  }
  drawVoice(voice) {
    const overlay = this.$('v02-transcript'); if (!overlay || !voice.shown || !voice.live) return;
    // «Говорите…» appears only when the browser reports that it really listens.
    if (!['editing', 'cancelled'].includes(overlay.dataset.state)) overlay.dataset.state = voice.ready ? 'recording' : 'starting';
    if (overlay.dataset.state === 'cancelled') return;
    const heard = voice.final && voice.text !== voice.final ? `${voice.final} ${voice.text}` : voice.text;
    const shown = heard || voice.error || (voice.ready ? 'Говорите…' : 'Включаю микрофон…');
    overlay.textContent = overlay.dataset.state === 'editing' ? `${shown}\n${editHint}` : shown;
    overlay.scrollTop = overlay.scrollHeight; // when there is no room above, the latest words show
  }
  startVoice(target, p) {
    this.realtime?.stop();
    const voice = this.voice?.target.element === target.element ? this.voice : this.prepareVoice(target);
    voice.shown = true;
    if (target.taskId) this.holdAgent?.prepare();
    target.element.classList.add('v02-voice-target');
    const overlay = this.$('v02-transcript'); overlay.hidden = false;
    // Its bottom stays above the finger, so a long transcript grows upwards and never under it.
    overlay.style.left = `${Math.max(8, Math.min(p.x - 140, this.win.innerWidth - 320))}px`;
    overlay.style.top = 'auto';
    overlay.style.bottom = `${this.win.innerHeight - p.y + 44}px`;
    overlay.style.maxHeight = `${Math.max(44, p.y - 52)}px`;
    this.drawVoice(voice);
    voice.asr.speak?.();
  }
  transcriptHint(text, state) {
    const el = this.$('v02-transcript'); if (!el) return;
    el.hidden = false; el.dataset.state = state;
    el.textContent = state === 'cancelled' ? text : `${this.voice?.text || ''}\n${text}`;
  }
  cancelVoice() {
    const voice = this.voice; this.voice = null;
    if (!voice) return;
    voice.live = false;
    if (voice.shown) this.holdAgent?.release({ cancelled: true });
    voice.target.element.classList.remove('v02-voice-target'); void (voice.asr.abort ? voice.asr.abort() : voice.asr.stop());
    if (voice.shown && this.$('v02-transcript')) this.$('v02-transcript').hidden = true;
  }
  async finishVoice(target, edit = false) {
    const voice = this.voice; if (!voice) return;
    // Opening and focusing the editor must stay in the pointer-release call
    // stack. Mobile browsers may refuse to show the keyboard after the first
    // await because the user activation has already expired.
    const initialDraft = (voice.final || voice.text).trim();
    const editor = edit ? this.editTranscript(initialDraft, target) : null;
    // Released: the next touch starts its own voice while this one hears the last words.
    this.voice = null; this.tailVoice = voice;
    if (this.voiceTailMs) await new Promise((resolve) => setTimeout(resolve, this.voiceTailMs));
    if (voice.asr.hasInterim?.() === false && voice.live && this.$('v02-transcript')) this.$('v02-transcript').textContent = 'Распознаю…';
    await voice.asr.stop();
    this.holdAgent?.release({ cancelled: !(voice.final || voice.text).trim() && !edit });
    const text = (voice.final || voice.text).trim();
    voice.target.element.classList.remove('v02-voice-target');
    if (voice.live && this.$('v02-transcript')) this.$('v02-transcript').hidden = true;
    voice.live = false;
    if (this.tailVoice === voice) this.tailVoice = null;
    if (edit) {
      // A final ASR result may arrive during stop(). Apply it only while the
      // user has not changed the draft that was shown on release.
      if (text && this.transcriptEditor === editor.overlay && editor.input.value === initialDraft) {
        editor.input.value = text;
        const end = editor.input.value.length;
        editor.input.setSelectionRange(end, end);
      }
      // Editing mode is also the text-input fallback. Keep its focused editor
      // open when recognition yields no text or reports an error.
      if (!text && voice.error) this.showToast(`Речь не отправлена. ${voice.error}.`);
      return;
    }
    // What was recognised is sent even if recognition failed after it: the words are the person's.
    if (!text) { if (voice.error) this.showToast(`Речь не отправлена. ${voice.error}.`); return; }
    await this.sendHeld(text, target);
  }
  /** A held phrase on a task goes where the words of the Gemini button go (entry.js sets
   *  holdAgent). What did not become a command stays in the task's thread. Anything else held
   *  (an action row, a menu) is handled as before. */
  async sendHeld(text, target) {
    if (!this.holdAgent || !target.taskId || target.id?.startsWith('action:')) { await this.handleInput({ text, context: this.context(target) }); return; }
    const title = target.node?.props.title || this.taskTitle(target.taskId);
    let result;
    try { result = await this.holdAgent.run(text, { taskId: target.taskId, title }); }
    catch (error) { this.showToast(`Gemini не выполнил: ${error.message}. Фраза в треде задачи.`); }
    if (result?.say) this.showToast(result.say);
    if (result?.recognized) { this.pollNow(); return; }
    await this.handleInput({ speech: { role: 'user', text, source: 'hold' }, context: { ...this.context(target), elementId: 'task:' + target.taskId } });
    if (this.viewContext.view === 'edit') await this.loadDocument();
  }
  taskTitle(taskId) { return [...this.nodes.values()].find((node) => node.props.taskId === taskId && node.props.title)?.props.title || ''; }
  editTranscript(text, target) {
    const overlay = this.node('div', { className: 'v02-edit-transcript', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Редактирование распознанного текста' });
    const box = this.node('section'); const input = this.node('textarea', { id: 'transcript-edit-input', value: text });
    const nav = this.node('nav'); const cancel = this.node('button', { className: 'btn btn-cancel' }, 'Отмена'); const send = this.node('button', { className: 'v02-primary' }, 'Отправить');
    const close = () => { overlay.remove(); this.transcriptEditor = null; };
    cancel.onclick = () => { close(); this.holdAgent?.release({ cancelled: true }); }; send.onclick = async () => { if (!input.value.trim()) return; const value = input.value.trim(); close(); await this.sendHeld(value, target); };
    nav.append(cancel, send); box.append(this.node('h2', {}, 'Исправить текст'), input, nav); overlay.append(box); this.$('app-root').append(overlay); this.transcriptEditor = overlay;
    try { input.focus({ preventScroll: true }); } catch { input.focus(); }
    const end = input.value.length;
    input.setSelectionRange(end, end);
    return { overlay, input, close };
  }
  drag(phase, target, p, delta) {
    const wrap = target.element.closest('.list-item-wrapper'); if (!wrap) return;
    if (this.viewContext.view === 'show') { if (phase === 'end') this.showToast('Порядок меняется в полном списке'); return; }
    if (phase === 'move') {
      if (!this.dragController.active) this.dragController.start(wrap, p, { x: p.x - delta.dx, y: p.y - delta.dy });
      else this.dragController.update(p);
      return;
    }
    if (phase === 'end') this.dragController.finish(p); else this.dragController.cancel();
  }
  swipe(phase, target, p, delta) {
    if (!target.taskId) return;
    if (phase === 'move') {
      // Rules: docs/Voice-Interface-v0.2-Specification.md, «Боковые меню свайпа». A menu opens 10% of
      // the screen width from the touch. Moving back within 20 degrees of horizontal closes it after 5%
      // from the farthest point and opens the opposite one after 20% more. A steeper move restarts the
      // count, so picking an item vertically never closes the menu; 8px of slack absorbs finger jitter.
      const width = this.win.innerWidth;
      const drift = (from, run) => Math.abs(p.y - from.y) > Math.max(8, run * Math.tan(Math.PI / 9));
      if (!this.swipeDir) {
        if (Math.abs(delta.dx) >= width * 0.1) { this.swipeDir = Math.sign(delta.dx); this.swipeOpen = true; this.swipeEdge = p; }
      } else if (this.swipeOpen) {
        const back = (this.swipeEdge.x - p.x) * this.swipeDir;
        if (back < 0 || drift(this.swipeEdge, back)) this.swipeEdge = p;
        else if (back >= width * 0.05) { this.swipeOpen = false; this.swipeEdge = p; }
      } else {
        const run = p.x - this.swipeEdge.x;
        if (drift(this.swipeEdge, Math.abs(run))) this.swipeEdge = p;
        else if (Math.abs(run) >= width * 0.2) { this.swipeDir = Math.sign(run); this.swipeOpen = true; this.swipeEdge = p; }
      }
      if (!this.swipeOpen) {
        this.$('swipe-band').classList.remove('visible');
        this.swipePanel?.classList.remove('visible'); this.swipePanel = null; this.swipeSelection = null;
        return;
      }
      // Left swipe: statuses on the right. Right swipe: deadlines (Frontier) or tags on the left.
      const panel = this.swipeDir < 0 ? this.$('drop-zone-panel') : this.$('tag-panel');
      if (this.swipePanel !== panel) {
        this.swipePanel?.classList.remove('visible'); this.swipePanel = panel; this.swipeSelection = null; panel.replaceChildren();
        const status = target.node?.props.status;
        const toggles = ['Done', status === 'Pause' ? 'Open' : 'Pause', status === 'Focus' ? 'Open' : 'Focus', status === 'Info' ? 'Open' : 'Info', 'Archive'];
        let actions = this.swipeDir < 0 ? [
          ...toggles.map((next) => [next, () => this.command('setStatus', target.taskId, { status: next }), colors[next]]),
          ['Edit', () => this.navigate('edit', { taskId: target.taskId }), '#007aff']
        ] : tagMenu.map((tag) => [tag, () => this.command('setTags', target.taskId, { tag }), '#1c1c1c', '#']);
        if (this.isFlat() && this.swipeDir > 0) actions = deadlineMenu.map(([days, label, color, svg]) => [label, () => this.command('setDeadline', target.taskId, { deadline: deadlineFromToday(days) }), color, svg]);
        const rowHeight = Math.min(72, (this.win.innerHeight - 80) / actions.length);
        for (const [label, run, color, mark] of actions) {
          const item = this.node('div', { className: 'panel-item' });
          if (mark) item.append(this.node('span', { className: 'panel-icon', innerHTML: mark }));
          item.append(this.node('span', { className: 'panel-label' }, label));
          item.style.background = color; item.style.height = `${rowHeight}px`; item.runAction = run; panel.append(item);
        }
        panel.classList.add('visible'); panel.style.top = `${Math.max(72, Math.min(p.y - 100, this.win.innerHeight - actions.length * rowHeight - 8))}px`;
      }
      const item = [...panel.children].find((child) => { const rect = child.getBoundingClientRect(); return p.y >= rect.top && p.y < rect.bottom; });
      for (const child of panel.children) child.classList.toggle('active', child === item);
      const band = this.$('swipe-band'); band.classList.toggle('visible', Boolean(item));
      if (item) {
        // Layout box, not getBoundingClientRect: the active item is still scaling up.
        const top = panel.getBoundingClientRect().top + panel.clientTop + item.offsetTop;
        Object.assign(band.style, { top: `${top}px`, height: `${item.offsetHeight}px`, background: item.style.background });
        this.swipeSelection = item;
      }
      return;
    }
    if (phase === 'end') this.swipeSelection?.runAction?.();
    this.$('swipe-band').classList.remove('visible');
    this.swipePanel?.classList.remove('visible'); this.swipePanel = null; this.swipeSelection = null; this.swipeDir = 0; this.swipeOpen = false;
  }
  /** Read-only bridge for the reused Realtime transport, not a client task store. */
  getTaskState() { return { snapshot: { items: [...this.nodes.values()].filter((node) => node.type === 'task').map((node) => ({ ...node.props, id: node.props.taskId })) } }; }
}
