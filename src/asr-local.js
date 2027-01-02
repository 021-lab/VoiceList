// On-device ASR in the page itself, for Safari and every browser on iPhone: the microphone is
// read through Web Audio and recognised in a worker, so the text shows while the finger is down.
// Same start/stop/abort shape as the other adapters.

'use strict';

import { openMicrophone, keepMicrophone } from './asr-server.js';
import { createResampler } from './asr-local/resample.js';

const BASE = '/asr/v1/';
const FINAL_TIMEOUT_MS = 4000;

const TAP = `registerProcessor('voicelist-tap', class extends AudioWorkletProcessor {
  constructor() { super(); this.buffer = new Float32Array(2048); this.filled = 0; }
  process(inputs) {
    const channel = inputs[0][0];
    if (channel) for (let i = 0; i < channel.length; i++) {
      this.buffer[this.filled++] = channel[i];
      if (this.filled === this.buffer.length) { this.port.postMessage(this.buffer.slice()); this.filled = 0; }
    }
    return true;
  }
});`;

/** The microphone as 16 kHz chunks. One audio graph serves every hold. */
class Microphone {
  constructor(win) { this.win = win; this.listeners = new Set(); }

  get running() { return this.context?.state === 'running'; }

  /** Safari lets audio start only from a finished touch, so this is called on those. */
  unlock() {
    const Context = this.win.AudioContext || this.win.webkitAudioContext;
    if (!Context) return;
    this.context ||= new Context();
    if (this.context.state !== 'running') void this.context.resume().catch(() => {});
    this.module ||= this.context.audioWorklet?.addModule(URL.createObjectURL(new Blob([TAP], { type: 'text/javascript' })))
      .then(() => true, () => { this.module = null; return false; });
  }

  async listen(listener) {
    const stream = await openMicrophone(this.win.navigator.mediaDevices);
    if (!await this.module) throw new Error('no audio worklet');
    if (this.stream !== stream) {
      this.source?.disconnect(); this.node?.disconnect();
      this.stream = stream;
      this.source = this.context.createMediaStreamSource(stream);
      this.node = new this.win.AudioWorkletNode(this.context, 'voicelist-tap');
      const resample = createResampler(this.context.sampleRate, 16000);
      this.node.port.onmessage = ({ data }) => { const samples = resample(data); for (const each of this.listeners) each(samples); };
      const mute = this.context.createGain(); mute.gain.value = 0; // the graph runs only when it ends somewhere
      this.source.connect(this.node).connect(mute).connect(this.context.destination);
    }
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); keepMicrophone(); };
  }
}

/** The loaded model: one worker for the page. */
class LocalEngine {
  constructor({ createWorker, microphone }) {
    Object.assign(this, { createWorker, microphone });
    this.state = 'idle';
    this.sessions = new Map();
    this.nextId = 0;
  }

  /** Worth using for the next hold: the model is loaded and the browser lets audio run. */
  get ready() { return this.state === 'ready' && this.microphone.running; }

  load(files, { onReady, onFailed } = {}) {
    if (this.state !== 'idle') return;
    this.state = 'loading';
    const fail = () => {
      if (this.state === 'failed') return;
      this.state = 'failed';
      for (const session of this.sessions.values()) session.failed();
      onFailed?.();
    };
    try { this.worker = this.createWorker(BASE + 'worker.js'); } catch { fail(); return; }
    this.worker.onerror = fail;
    this.worker.onmessage = ({ data }) => {
      if (data.type === 'ready') { this.state = 'ready'; onReady?.(data); return; }
      if (data.type === 'failed') { fail(); return; }
      const session = this.sessions.get(data.id);
      if (data.type === 'partial') session?.partial(data.text);
      if (data.type === 'final') session?.final(data.text);
    };
    this.worker.postMessage({ type: 'load', base: BASE, files });
  }

  post(message, transfer) { this.worker.postMessage(message, transfer); }
}

class LocalASR {
  constructor({ engine }) { this.engine = engine; this.text = ''; }

  start(handlers) {
    const { engine } = this;
    this.handlers = handlers;
    this.id = ++engine.nextId;
    engine.sessions.set(this.id, this);
    engine.post({ type: 'start', id: this.id });
    this.opening = engine.microphone.listen((samples) => {
      if (this.done) return;
      if (!this.heard) { this.heard = true; handlers.onReady?.(); }
      const copy = samples.slice();
      engine.post({ type: 'audio', id: this.id, samples: copy }, [copy.buffer]);
    }).catch((error) => {
      this.error = error?.name === 'NotAllowedError' ? 'denied' : 'microphone';
      handlers.onError(this.error);
      return null;
    });
    return true;
  }

  partial(text) { this.text = text; if (!this.cancelled && text) this.handlers.onInterim(text); }

  final(text) { this.text = text; this.settle?.(); }

  failed() { this.error = 'aborted'; this.handlers.onError('aborted'); this.settle?.(); }

  /** Cancelled holds (a tap, a scroll, a swipe) send nothing. */
  abort() { this.cancelled = true; return this.stop(); }

  async stop() {
    if (this.stopping) return this.stopping;
    return (this.stopping = this.close());
  }

  async close() {
    const release = await this.opening;
    release?.(); // the last chunk has been delivered: stop() comes a second after the finger
    this.done = true;
    const { engine } = this;
    if (this.cancelled || this.error === 'aborted') engine.post({ type: 'drop', id: this.id });
    else {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, FINAL_TIMEOUT_MS); // then the last partial text is used
        this.settle = () => { clearTimeout(timer); resolve(); };
        engine.post({ type: 'finish', id: this.id });
      });
    }
    engine.sessions.delete(this.id);
    if (this.cancelled) return;
    if (this.text) this.handlers.onFinal(this.text);
    else if (!this.error) this.handlers.onError('silence');
  }

  hasInterim() { return true; }
}

const supported = (win) => Boolean(win.Worker && win.WebAssembly && (win.AudioContext || win.webkitAudioContext) &&
  win.AudioWorkletNode && win.navigator?.mediaDevices?.getUserMedia);

/** Starts loading the model and watches for the touches that let audio run. */
function createLocalEngine(win, files, callbacks) {
  if (!supported(win) || !files) return null;
  const microphone = new Microphone(win);
  const unlock = () => microphone.unlock();
  for (const type of ['touchend', 'click']) win.document.addEventListener(type, unlock, { capture: true, passive: true });
  const engine = new LocalEngine({ createWorker: (url) => new win.Worker(url, { type: 'module' }), microphone });
  engine.load(files, callbacks);
  return engine;
}

export { LocalASR, LocalEngine, createLocalEngine };
