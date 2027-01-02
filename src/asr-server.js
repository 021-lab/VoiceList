// Server ASR adapter: records the held phrase and has the worker transcribe it.
// Same start/stop/hasInterim shape as BrowserASR. Used where browser recognition breaks:
// Safari (every browser on iPhone) hears the first phrase and then never returns words again.

'use strict';

const TYPES = ['audio/mp4', 'audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus'];
// The microphone stays open between holds, so recording starts on touch with no warm-up.
// It closes after a quiet spell or when the page is hidden.
const IDLE_MS = 120000;
let shared = null;
let watching = false;

/** WebKit outside Chromium: Safari on Mac and every browser on iPhone. */
const browserRecognitionBreaks = (userAgent = '') => /AppleWebKit/.test(userAgent) && !/Chrome\/|Chromium|Android/.test(userAgent);

function releaseMicrophone() {
  if (!shared) return;
  clearTimeout(shared.timer);
  for (const track of shared.stream.getTracks()) track.stop();
  shared = null;
}

async function openMicrophone(mediaDevices) {
  if (shared && shared.stream.getAudioTracks().some(track => track.readyState === 'live')) {
    clearTimeout(shared.timer);
    return shared.stream;
  }
  releaseMicrophone();
  const stream = await mediaDevices.getUserMedia({ audio: true });
  shared = { stream, timer: null };
  if (!watching) {
    watching = true;
    globalThis.document?.addEventListener?.('visibilitychange', () => { if (globalThis.document.visibilityState === 'hidden') releaseMicrophone(); });
  }
  return stream;
}

function keepMicrophone() {
  if (!shared) return;
  clearTimeout(shared.timer);
  shared.timer = setTimeout(releaseMicrophone, IDLE_MS);
}

class ServerASR {
  static supported(win = globalThis) {
    return Boolean(win.MediaRecorder && win.navigator?.mediaDevices?.getUserMedia);
  }

  constructor({ target = null, endpoint = '/api/transcribe', mediaDevices = globalThis.navigator?.mediaDevices,
    Recorder = globalThis.MediaRecorder, fetchImpl = (...args) => globalThis.fetch(...args) } = {}) {
    Object.assign(this, { target, endpoint, mediaDevices, Recorder, fetchImpl });
  }

  start(handlers) {
    this.handlers = handlers;
    this.chunks = [];
    this.opening = openMicrophone(this.mediaDevices).then((stream) => {
      if (this.cancelled) { keepMicrophone(); return false; }
      const mimeType = TYPES.find(type => this.Recorder.isTypeSupported?.(type)) || '';
      this.recorder = new this.Recorder(stream, mimeType ? { mimeType } : {});
      this.mimeType = (mimeType || this.recorder.mimeType || 'audio/mp4').split(';')[0];
      this.recorder.ondataavailable = (event) => { if (event.data?.size) this.chunks.push(event.data); };
      this.recorder.start();
      handlers.onReady?.();
      return true;
    }, (error) => {
      handlers.onError(error?.name === 'NotAllowedError' || error?.name === 'SecurityError' ? 'denied' : 'microphone');
      return false;
    });
    return true;
  }

  /** Cancelled holds (a tap, a scroll, a swipe) send nothing. */
  abort() {
    this.cancelled = true;
    return this.stop();
  }

  async stop() {
    if (!this.opening) return;
    const opened = await this.opening;
    this.opening = null;
    if (!opened) return;
    await new Promise((resolve) => {
      if (this.recorder.state === 'inactive') { resolve(); return; }
      this.recorder.onstop = resolve;
      this.recorder.stop();
    });
    keepMicrophone();
    if (this.cancelled) return;
    if (!this.chunks.length) { this.handlers.onError('silence'); return; }
    const audio = new Blob(this.chunks, { type: this.mimeType });
    const query = this.target ? `?target=${encodeURIComponent(this.target)}` : '';
    try {
      const response = await this.fetchImpl(this.endpoint + query, { method: 'POST', headers: { 'Content-Type': this.mimeType }, body: audio });
      if (!response.ok) { this.handlers.onError('server'); return; }
      const text = String((await response.json()).text || '').trim();
      if (text) this.handlers.onFinal(text); else this.handlers.onError('silence');
    } catch {
      this.handlers.onError('network');
    }
  }

  hasInterim() { return false; }
}

export { ServerASR, browserRecognitionBreaks, releaseMicrophone, openMicrophone, keepMicrophone };
