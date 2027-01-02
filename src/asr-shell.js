// On-device ASR through the SmileMe Shell bridge (shell.listener, contract v1): iOS recognises the
// speech on the phone and the page gets the text while the finger is still down.
// Same start/speak/stop/abort shape as the other adapters.

'use strict';

// One phone listener for the whole page: the newest hold owns it, and calls to it run in order.
let owner = null;
let startedByUs = false; // false when the person had the listener (👂) on themselves: leave it on
let queue = Promise.resolve();
const enqueue = (task) => (queue = queue.then(task, task));

const errorCode = (error) => (error?.code === 'denied_by_user' ? 'denied' : 'microphone');

class ShellASR {
  static supported(win = globalThis) {
    const shell = win.shell;
    return Boolean(shell?.contract >= 1 && shell.listener && shell.has?.('listener'));
  }

  constructor({ shell = globalThis.shell } = {}) {
    this.shell = shell;
    this.phrases = [];   // finished phrases: the phone closes one after a 1.2 s pause
    this.current = '';   // the phrase being said
    this.unsubscribe = [];
  }

  /** On touch nothing is opened: a tap or a scroll must not switch the phone listener on. */
  start(handlers) {
    this.handlers = handlers;
    return true;
  }

  /** The hold is confirmed. */
  speak() {
    if (this.listening || this.done) return;
    const previous = owner;
    owner = this;
    previous?.detach();
    this.listening = enqueue(async () => {
      // A hold still finishing its words must not leak them into this one: restart recognition.
      if (previous && startedByUs) { startedByUs = false; await this.shell.listener.stop(); }
      const state = await this.shell.listener.state();
      if (owner !== this) return;
      this.subscribe();
      if (!state?.on) { await this.shell.listener.start(); startedByUs = true; }
      if (!this.done) this.handlers.onReady?.();
    }).catch((error) => {
      this.failed = true;
      this.handlers.onError(errorCode(error));
    });
  }

  subscribe() {
    const on = (type, handler) => this.unsubscribe.push(this.shell.on(type, handler));
    on('listener.partial', (event) => { this.current = String(event?.data?.text || '').trim(); this.publish(); });
    on('listener.utterance', (event) => {
      const text = String(event?.data?.text || '').trim();
      if (text) this.phrases.push(text);
      this.current = '';
      this.publish();
    });
    // A call or music on the phone switches the listener off; what was heard is kept.
    on('listener.state', (event) => {
      if (event?.data?.on === false && event.data.reason !== 'context_changed') this.handlers.onError('aborted');
    });
  }

  get text() { return [...this.phrases, this.current].filter(Boolean).join(' '); }

  publish() { if (this.text) this.handlers.onInterim(this.text); }

  detach() {
    for (const off of this.unsubscribe.splice(0)) off?.();
  }

  /** Release: switches the listener off (if this hold switched it on) and hands over the text. */
  async stop() {
    if (this.done) return;
    this.done = true;
    if (!this.listening) return;
    await this.listening;
    this.detach();
    await enqueue(async () => {
      if (owner !== this) return;
      owner = null;
      if (startedByUs) { startedByUs = false; await this.shell.listener.stop(); }
    }).catch(() => {});
    if (this.cancelled) return;
    if (this.text) this.handlers.onFinal(this.text);
    else if (!this.failed) this.handlers.onError('silence');
  }

  /** Cancelled holds (scroll up into drag, pulling far down) send nothing. */
  abort() {
    this.cancelled = true;
    return this.stop();
  }

  hasInterim() { return true; }
}

export { ShellASR };
