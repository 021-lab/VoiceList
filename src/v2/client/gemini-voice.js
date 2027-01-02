/** Gemini Live in the browser: the page holds the socket, the worker holds everything else.
 *
 *  The page is deliberately thin. It does not know the prompt, the task table or the tool
 *  list — all three are sealed into the ephemeral token the worker mints — and it does not
 *  decide what a tool call does: it relays the call to the worker and sends back the answer
 *  it gets. What it owns is the microphone, the speaker and the socket.
 *
 *  Audio capture and playback come from Google's own Live API console (see vendor/). */
import { AudioRecorder } from './vendor/live-api-web-console/audio-recorder.js';
import { AudioStreamer } from './vendor/live-api-web-console/audio-streamer.js';
import { base64ToArrayBuffer } from './vendor/live-api-web-console/audio-context.js';
// The protocol module only: importing the session module would pull the server domain, and
// zod with it, into the page.
import { deadlineFromToday } from '../../task-deadline.js';
import {
  GEMINI_WS_URL, GEMINI_INPUT_SAMPLE_RATE, GEMINI_OUTPUT_SAMPLE_RATE,
  buildClientSetup, buildToolResponse, stripAudio, HOLD_MARK
} from '../domain/gemini-protocol.js';

/** Frames are mirrored to the log in batches: one request per frame would outnumber the
 *  conversation itself. */
const MIRROR_INTERVAL_MS = 2_000;
const MIRROR_LIMIT = 100;

/** The output context, made synchronously and kept.
 *
 *  The vendored helper probes autoplay with an Audio element and awaits it, which spends the
 *  user's gesture before the context exists — the one thing Safari will not forgive. Browsers
 *  also cap how many contexts a page may open, so it is created once and reused. */
const contexts = { input: null, output: null };
function openContext(which, sampleRate) {
  const Ctor = window.AudioContext || window.webkitAudioContext;
  if (!Ctor) throw new Error('Браузер не поддерживает Web Audio.');
  if (!contexts[which] || contexts[which].state === 'closed') {
    try {
      contexts[which] = new Ctor({ sampleRate });
    } catch (error) {
      throw new Error(`Браузер не открыл аудио на ${sampleRate} Гц: ${error?.message || 'отказ'}`);
    }
  }
  return contexts[which];
}

/** Asks for the microphone here rather than inside the recorder, so the browser's own reason
 *  survives. The two that actually happen are a refusal and an embedded web view: an in-app
 *  browser opened from a messenger usually has no microphone at all, and the page cannot tell
 *  the user that unless it looks. */
async function requestMicrophone() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Этот браузер не даёт странице микрофон. Откройте адрес в Safari или Chrome, а не внутри другого приложения.');
  }
  try {
    // Asking for bare `audio: true` leaves the phone's own loudspeaker in the recording:
    // the model's voice comes back into the microphone and lands in the same 16 kHz stream
    // as the user's. Recognition of a short Russian task name does not survive that.
    return await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
        sampleRate: GEMINI_INPUT_SAMPLE_RATE
      }
    });
  } catch (error) {
    const name = error?.name || '';
    if (name === 'NotAllowedError' || name === 'SecurityError') {
      throw new Error('Доступ к микрофону запрещён. Разрешите его для сайта, либо откройте адрес в Safari или Chrome, а не внутри другого приложения.');
    }
    if (name === 'NotFoundError' || name === 'OverconstrainedError') throw new Error('Микрофон не найден.');
    if (name === 'NotReadableError') throw new Error('Микрофон занят другим приложением.');
    throw new Error(`Микрофон недоступен: ${error?.message || name || 'причина неизвестна'}`);
  }
}

/** The user's own words, shown while the conversation runs.
 *
 *  Recognition is the weak link — a short task name comes back distorted — and the person
 *  cannot tell a misheard name from a misunderstood request unless they see what was heard.
 *  One toast per turn, rewritten in place: a toast per streamed fragment would flood the
 *  screen three words at a time. */
let transcriptNode = null;
let transcriptTimer = null;
function showHeard(text) {
  const stack = document.getElementById('v02-toast-stack');
  if (!stack || !text) return;
  if (!transcriptNode || !transcriptNode.isConnected) {
    transcriptNode = document.createElement('div');
    transcriptNode.className = 'v02-toast v02-heard';
    stack.append(transcriptNode);
  }
  transcriptNode.textContent = text;
  delete transcriptNode.dataset.pending;
  clearTimeout(transcriptTimer);
  transcriptTimer = setTimeout(hideHeard, 6_000);
}
/** Shown the moment the microphone hears something. The transcript itself only arrives once
 *  the model has closed the turn, which is a second or more later; without this the page
 *  looks like it is not listening. */
function showListening() {
  if (transcriptNode && transcriptNode.isConnected && !transcriptNode.dataset.pending) return;
  showHeard('Слушаю…');
  if (transcriptNode) transcriptNode.dataset.pending = 'true';
}

function hideHeard() {
  clearTimeout(transcriptTimer);
  transcriptNode?.remove();
  transcriptNode = null;
}

const audioPartsOf = (frame) =>
  (frame?.serverContent?.modelTurn?.parts || [])
    .map(part => part?.inlineData?.data)
    .filter(Boolean);

/** How long after the model stops sounding the microphone stays closed. Covers the last of
 *  the speaker's output reaching the microphone and the room's own echo of it. */
const SPEAKER_TAIL_MS = 500;

/** How long a turn with no new audio is still treated as the model speaking. The model sends
 *  its voice in bursts with gaps between them, and a gap is not the end of the turn; it is
 *  also the limit on how long a turn that never reports its end can hold the microphone. */
const TURN_GAP_MS = 2_000;

/** Whether the model's voice is still in the air.
 *
 *  The page plays the model through Web Audio, and the browser's echo canceller does not
 *  cover that path: on a speakerphone the model's own voice goes back into the microphone,
 *  Google transcribes it as the user, and the model answers itself. It is visible in the log
 *  — «Добавила задачи…» comes back as «добавить», the answer to that comes back as «Что», and
 *  from there the conversation talks to itself.
 *
 *  So the microphone is closed while the model speaks, the way a speakerphone does it. The
 *  streamer schedules its audio ahead on the output clock, and the end of the last scheduled
 *  buffer is when the voice actually stops.
 *
 *  The cost is that speaking over the model no longer interrupts it. Its turns are a few
 *  seconds long, and a conversation that answers itself is the worse trade. */
export function modelSpeaking(streamer, turn = {}, now = Date.now()) {
  const context = streamer?.context;
  if (context && streamer.scheduledTime > context.currentTime - SPEAKER_TAIL_MS / 1000) return true;
  // Between two bursts of one turn the queue is empty and the speaker is silent for a moment.
  // Opening the microphone there is how «Забронировать» came back as «Abono» and the model
  // started its sentence over.
  return Boolean(turn.active) && now - (turn.lastAudioAt || 0) < TURN_GAP_MS;
}

/** How long a held card waits for Gemini, and how long a session that asked something stays
 *  open for the answer. */
const HELD_TIMEOUT_MS = 15_000;
const HELD_OPEN_MS = 60_000;

/** What the model says when it means to say nothing («<no speech>{pause}»). */
const spokenText = (text) => String(text || '').replace(/<[^>]*>|\{[^}]*\}/g, '').replace(/\s+/g, ' ').trim();

export function createGeminiVoice({
  button, status, fetchImpl = (...args) => fetch(...args), WebSocketCtor = WebSocket, onTranscript = () => {}, onShow = () => {}
} = {}) {
  let session = null;
  /** The session of held cards: the same token, prompt and tools, fed text, with no microphone
   *  and no sound. Not used while a conversation is on — the text goes into that one. */
  let quiet = null;
  let heldQueue = Promise.resolve();

  const setStatus = (text, state = '') => {
    if (!status) return;
    status.textContent = text || '';
    status.hidden = !text;
    status.dataset.state = state;
  };

  async function post(path, body) {
    const response = await fetchImpl(path, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body ?? {})
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.error?.message || payload.error || `HTTP ${response.status}`);
    return payload;
  }

  /** Everything the page saw, reported for the log. It is a report and not a record: only
   *  what went through the worker actually changed anything. */
  function mirror(current) {
    if (!current.frames.length) return;
    const frames = current.frames.splice(0, MIRROR_LIMIT);
    post('/api/live/gemini/frames', { frames }).catch(() => {});
  }

  function remember(current, frame, direction) {
    current.frames.push({ direction, frame: stripAudio(frame) });
    if (current.frames.length >= MIRROR_LIMIT) mirror(current);
  }

  function send(current, message, { log = true } = {}) {
    if (current.socket?.readyState !== WebSocket.OPEN) return false;
    current.socket.send(JSON.stringify(message));
    if (log) remember(current, message, 'out');
    return true;
  }

  async function handleFrame(current, frame) {
    if (frame.setupComplete) {
      current.ready = true;
      clearTimeout(current.watchdog);
      if (current.quiet) current.opened?.();
      else setStatus('Слушаю', 'active');
      return;
    }
    const held = current.held;
    if (held) held.said += frame.serverContent?.outputTranscription?.text || '';

    // While the screen is the answer, whatever the model says is not played.
    const audio = current.muted ? [] : audioPartsOf(frame);
    if (audio.length) { current.turn.active = true; current.turn.lastAudioAt = Date.now(); }
    for (const chunk of audio) current.streamer.addPCM16(new Uint8Array(base64ToArrayBuffer(chunk)));

    const input = frame.serverContent?.inputTranscription?.text;
    const output = frame.serverContent?.outputTranscription?.text;
    if (input) {
      // Fragments of one turn belong to one line; the turn ends, the line starts over.
      current.heard = `${current.heard || ''} ${input}`.replace(/\s+/g, ' ').trim();
      showHeard(current.heard);
      onTranscript({ role: 'user', text: input });
    }
    if (output && !current.muted) onTranscript({ role: 'assistant', text: output });
    if (frame.serverContent?.turnComplete) {
      current.muted = false;
      current.turn.active = false;
      current.heard = '';
      // The end of a turn is the only place the page knows and the server does not: the
      // transcript frames carry no boundary. Without it a turn stays open in the worker and
      // is lost if the object restarts before something else closes it.
      remember(current, { vlTurnEnd: true }, 'in');
    }

    // The model stopped because the user spoke over it; what is already queued is stale.
    if (frame.serverContent?.interrupted) { current.muted = false; current.turn.active = false; current.streamer.stop(); }

    if (frame.toolCall) {
      // What the page has seen travels with the call, in one request: the server needs the
      // spoken turn on the bus before it applies the change, so the change can point at it.
      // A separate report would race the call and usually lose.
      const calls = frame.toolCall.functionCalls || [];
      const askedAt = Date.now();
      const spokeAt = current.spokeAt || askedAt;
      // Set before any await: the model's audio keeps arriving while the call is out.
      if (calls.length && calls.every(call => call.name === 'showTasks' || call.name === 'showBrief')) {
        current.muted = true;
        current.turn.active = false;
        if (modelSpeaking(current.streamer)) current.streamer.stop();
      }
      // A held phrase that is about to act goes on the bus first, as a heard one does.
      if (held && !held.recorded) {
        held.recorded = true;
        current.frames.push({ direction: 'in', frame: { serverContent: { inputTranscription: { text: held.text } } } });
      }
      const frames = current.frames.splice(0, MIRROR_LIMIT);
      const { results, screen } = await post('/api/live/gemini/tools', { ...frame, frames, today: deadlineFromToday(0) });
      if (screen) {
        onShow(screen);
        const shownAt = Date.now();
        // From the last sound of the person's voice, and the part of it the worker took.
        remember(current, { vlShowTiming: { ms: shownAt - spokeAt, workerMs: shownAt - askedAt, filter: screen.context?.filter || screen.context?.view } }, 'in');
      }
      if (held) {
        if (results.some(result => result.response?.status !== 'rejected')) held.done = true;
        if (results.some(result => result.response?.status === 'ok')) held.read = true;
      }
      send(current, buildToolResponse(results));
    }

    // The held turn is over once the model has closed it, whatever it did.
    if (held && frame.serverContent?.turnComplete && !frame.toolCall) {
      const said = spokenText(held.said);
      // Text is shown only for what needs reading: a question, or the answer to one.
      held.finish({ recognized: held.done, say: held.read || (!held.done && said.endsWith('?')) ? said : '' });
    }

    // The session is ending on the server's terms; say so rather than dying silently.
    if (frame.goAway) setStatus('Сессия истекает, начните заново', 'warn');
  }

  /** A promise that cannot hang forever. Two of the calls below are known to never settle
   *  when the browser decides audio is not allowed, and a hung promise looks exactly like a
   *  slow network from the outside. */
  const within = (promise, ms, message) => Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error(message)), ms))
  ]);

  /** A failure the page cannot show to itself: put it in the status line and in the server
   *  log, so it is readable without a browser console. */
  function report(current, message) {
    setStatus(message, 'error');
    try { post('/api/live/gemini/frames', { frames: [{ direction: 'out', frame: { clientError: message } }] }).catch(() => {}); } catch { /* nothing left to do */ }
    if (session === current) stop('error');
  }

  async function start() {
    if (session) return;
    closeQuiet();
    const current = { socket: null, recorder: null, streamer: null, frames: [], timer: null, watchdog: null, ready: false, heard: '', speaking: false, turn: { active: false, lastAudioAt: 0 } };
    session = current;

    try {
      // Audio first, and before any await on the network.
      //
      // Safari and iOS only let a page open an AudioContext or take the microphone while the
      // user's gesture is still in effect. Asking the worker for a token first spends that
      // gesture on a network round trip, and resume() then never settles — no error, no
      // sound, the status line stuck on "connecting" forever.
      // Both contexts are opened and started here, before anything that can take time.
      // Asking for the microphone shows a permission sheet, and after it the gesture is
      // spent: a context resumed later stays suspended, and loading a worklet into a
      // suspended context never finishes on iOS.
      setStatus('Готовлю звук…');
      const input = openContext('input', GEMINI_INPUT_SAMPLE_RATE);
      current.streamer = new AudioStreamer(openContext('output', GEMINI_OUTPUT_SAMPLE_RATE));
      await within(current.streamer.resume(), 5_000, 'Браузер не включил воспроизведение. Нажмите кнопку ещё раз.');
      await within(input.resume(), 5_000, 'Браузер не включил запись. Нажмите кнопку ещё раз.');

      setStatus('Микрофон…');
      const stream = await within(requestMicrophone(), 30_000, 'Браузер не ответил на запрос микрофона.');
      current.recorder = new AudioRecorder(GEMINI_INPUT_SAMPLE_RATE);
      // The meter fires every 25 ms; it is the only signal available before the model speaks.
      current.recorder.onVolume = (volume) => { if (volume > 0.02 && !modelSpeaking(current.streamer, current.turn)) { current.spokeAt = Date.now(); showListening(); } };
      current.recorder.onData = (data) => {
        // While the model is speaking the microphone hears the model, so nothing goes out.
        const speaking = modelSpeaking(current.streamer, current.turn);
        if (speaking !== current.speaking) {
          current.speaking = speaking;
          setStatus(speaking ? 'Отвечает' : 'Слушаю', 'active');
        }
        // While a card is held the words are meant for it, not for the conversation.
        if (speaking || current.paused) return;
        // Audio frames are the bulk of the traffic and say nothing a transcript does not.
        // Before the socket is open they are dropped: a second of lost silence costs nothing.
        send(current, { realtimeInput: { audio: { data, mimeType: `audio/pcm;rate=${GEMINI_INPUT_SAMPLE_RATE}` } } }, { log: false });
      };
      setStatus('Запускаю обработку…');
      await within(current.recorder.start(stream, input), 15_000,
        `Обработка звука не запустилась (контекст ${input.state}, ${Math.round(input.sampleRate)} Гц).`);

      setStatus('Открываю сессию…');
      const { token, model } = await post('/api/live/gemini/session');

      setStatus('Соединяюсь с Gemini…');
      current.socket = new WebSocketCtor(`${GEMINI_WS_URL}?access_token=${encodeURIComponent(token)}`);
      current.socket.addEventListener('open', () => send(current, buildClientSetup(model)));
      current.socket.addEventListener('message', async (event) => {
        const raw = typeof event.data === 'string' ? event.data : await event.data.text();
        let frame;
        try { frame = JSON.parse(raw); } catch { return; }
        // Words the model adds while muted were never heard, so they stay out of the journal.
        remember(current, current.muted && frame.serverContent ? { ...frame, serverContent: { ...frame.serverContent, outputTranscription: undefined } } : frame, 'in');
        try { await handleFrame(current, frame); }
        catch (error) { report(current, error.message || 'Ошибка обработки ответа'); }
      });
      // A socket that opens and then says nothing is the failure that used to be invisible.
      current.watchdog = setTimeout(() => {
        if (session === current && !current.ready) report(current, 'Gemini не ответил на настройку сессии.');
      }, 15_000);
      current.socket.addEventListener('close', (event) => {
        if (session !== current) return;
        if (current.ready) { stop('closed'); return; }
        report(current, `Gemini закрыл соединение до начала разговора (код ${event.code}${event.reason ? `: ${event.reason}` : ''}).`);
      });
      current.socket.addEventListener('error', () => {
        if (session === current && !current.ready) report(current, 'Не удалось соединиться с Gemini.');
      });

      current.timer = setInterval(() => mirror(current), MIRROR_INTERVAL_MS);
      if (button) button.dataset.active = 'true';
    } catch (error) {
      report(current, error.message || 'Не удалось начать разговор');
    }
  }

  function stop(reason = 'client') {
    const current = session;
    session = null;
    if (!current) return;
    clearInterval(current.timer);
    clearTimeout(current.watchdog);
    hideHeard();
    current.recorder?.stop();
    current.streamer?.stop();
    try { current.socket?.close(); } catch { /* already gone */ }
    mirror(current);
    post('/api/live/gemini/session/stop', { reason }).catch(() => {});
    if (button) delete button.dataset.active;
    // An error already put its own text in the status line; do not talk over it.
    if (reason !== 'error') setStatus(reason === 'client' ? '' : 'Разговор завершён');
  }

  button?.addEventListener('click', () => (session ? stop() : start()));

  function closeQuiet() {
    const current = quiet;
    quiet = null;
    if (!current) return;
    clearTimeout(current.idle);
    current.held?.fail(new Error('Сессия Gemini закрыта'));
    try { current.socket?.close(); } catch { /* already gone */ }
    mirror(current);
    post('/api/live/gemini/session/stop', { reason: 'held' }).catch(() => {});
  }

  function openQuiet() {
    if (quiet) { clearTimeout(quiet.idle); return quiet.opening; }
    const current = { quiet: true, socket: null, frames: [], turn: { active: false }, muted: true };
    quiet = current;
    current.opening = (async () => {
      const { token, model } = await post('/api/live/gemini/session');
      if (quiet !== current) throw new Error('Отменено');
      await new Promise((resolve, reject) => {
        current.opened = resolve;
        const failed = () => { reject(new Error('Gemini закрыл соединение')); current.held?.fail(new Error('Gemini закрыл соединение')); if (quiet === current) closeQuiet(); };
        current.socket = new WebSocketCtor(`${GEMINI_WS_URL}?access_token=${encodeURIComponent(token)}`);
        current.socket.addEventListener('open', () => send(current, buildClientSetup(model)));
        current.socket.addEventListener('close', failed);
        current.socket.addEventListener('error', failed);
        current.socket.addEventListener('message', async (event) => {
          const raw = typeof event.data === 'string' ? event.data : await event.data.text();
          let frame;
          try { frame = JSON.parse(raw); } catch { return; }
          current.muted = true; // nothing it says is ever played or journaled
          remember(current, frame.serverContent ? { ...frame, serverContent: { ...frame.serverContent, outputTranscription: undefined } } : frame, 'in');
          try { await handleFrame(current, frame); } catch (error) { current.held?.fail(error); }
        });
      });
    })();
    current.opening.catch(() => { if (quiet === current) closeQuiet(); });
    return current.opening;
  }

  /** One held phrase as one turn of the session. */
  async function turn(current, text, task) {
    const result = new Promise((resolve, reject) => {
      const done = (end) => { clearTimeout(timer); current.held = null; end(); };
      const timer = setTimeout(() => done(() => reject(new Error('Gemini не ответил'))), HELD_TIMEOUT_MS);
      current.held = { text, said: '', done: false, recorded: false, read: false,
        finish: (value) => done(() => resolve(value)), fail: (error) => done(() => reject(error)) };
    });
    current.muted = true;
    current.streamer?.stop();
    const message = `[${HOLD_MARK} «${task.title}», id ${task.taskId}] ${text}`;
    if (!send(current, { realtimeInput: { text: message } })) current.held.fail(new Error('Нет соединения с Gemini'));
    return result;
  }

  /** What was said holding a task, through the pipeline of the Gemini button. Answers whether
   *  a command came out of it; throws when Gemini could not be asked. */
  function run(text, task) {
    const next = heldQueue.then(async () => {
      if (session?.ready) return turn(session, text, task);
      await openQuiet();
      const current = quiet;
      let result;
      try { result = await turn(current, text, task); }
      catch (error) { if (quiet === current) closeQuiet(); throw error; }
      // A question keeps the session for its answer; otherwise the next hold gets a fresh table.
      if (quiet === current) {
        current.asked = result.say.endsWith('?');
        if (current.asked) keepOpen(current);
        else closeQuiet();
      }
      return result;
    });
    heldQueue = next.catch(() => {});
    return next;
  }

  function keepOpen(current) {
    clearTimeout(current.idle);
    current.idle = setTimeout(closeQuiet, HELD_OPEN_MS);
  }

  /** The hold has begun: the session opens while the person is still speaking. */
  function prepare() {
    if (session) session.paused = true;
    else openQuiet().catch(() => {});
  }

  /** The finger is up or the hold was dropped. */
  function release({ cancelled = false } = {}) {
    if (session) session.paused = false;
    else if (cancelled && quiet && !quiet.held) {
      if (quiet.asked) keepOpen(quiet); else closeQuiet();
    }
  }

  return { start, stop, run, prepare, release, get active() { return Boolean(session); } };
}
