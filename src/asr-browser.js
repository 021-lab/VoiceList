// Browser ASR adapter for INPUT_HANDLING_STANDARD.md.
// It exposes the same start/stop/hasInterim shape as MockASR.

'use strict';

// Speech recognition errors, by what the person can do about them.
const ERROR_CODES = {
  'not-allowed': 'denied', 'service-not-allowed': 'denied', 'audio-capture': 'microphone',
  network: 'network', 'no-speech': 'silence'
};

// Safari (every browser on iPhone) often returns no results at all in continuous mode,
// so there the recognizer listens phrase by phrase and restarts while the task is held.
const continuousWorks = (userAgent = '') => !(/AppleWebKit/.test(userAgent) && !/Chrome\/|Chromium|Android/.test(userAgent));

class BrowserASR {
  constructor({ recognitionFactory = null, finalTimeoutMs = 1500, continuous = continuousWorks(globalThis.navigator?.userAgent) } = {}) {
    this.recognitionFactory = recognitionFactory;
    this.finalTimeoutMs = finalTimeoutMs;
    this.continuous = continuous;
    this.finalText = '';
    this.interimText = '';
    this.started = false;
  }

  createRecognition() {
    if (this.recognitionFactory) return this.recognitionFactory();
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    return Recognition ? new Recognition() : null;
  }

  start(handlers) {
    this.handlers = handlers;
    const recognition = this.createRecognition();
    if (!recognition) {
      handlers.onError('denied');
      return false;
    }

    this.recognition = recognition;
    recognition.lang = 'ru-RU';
    recognition.continuous = this.continuous;
    recognition.interimResults = true;
    recognition.onresult = (event) => {
      let interim = '';
      for (let index = event.resultIndex; index < event.results.length; index += 1) {
        const text = event.results[index][0]?.transcript?.trim() || '';
        if (!text) continue;
        if (event.results[index].isFinal) {
          this.finalText = `${this.finalText} ${text}`.trim();
          handlers.onFinal(this.finalText);
        } else {
          interim = `${interim} ${text}`.trim();
        }
      }
      if (interim) {
        this.interimText = interim;
        handlers.onInterim(interim);
      }
    };
    // The indicator shows only once the microphone really listens: words before it are lost.
    let ready = false;
    recognition.onstart = recognition.onaudiostart = () => { if (!ready) { ready = true; handlers.onReady?.(); } };
    recognition.onerror = (event) => {
      // A pause between phrases ends a phrase-mode session; listening resumes on its end.
      if (!this.continuous && this.started && event.error === 'no-speech') return;
      this.failed = true;
      const code = ERROR_CODES[event.error] || 'aborted';
      handlers.onError(code);
    };
    recognition.onend = () => {
      if (this.continuous || !this.started || this.failed) return;
      try { recognition.start(); } catch { this.failed = true; }
    };

    try {
      recognition.start();
      this.started = true;
      return true;
    } catch {
      handlers.onError('denied');
      return false;
    }
  }

  stop() {
    if (!this.started) return Promise.resolve();
    this.started = false;

    return new Promise((resolve) => {
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve();
      };
      const timer = setTimeout(() => {
        if (!this.finalText) this.handlers.onError('timeout');
        finish();
      }, this.finalTimeoutMs);

      this.recognition.onend = finish;
      try {
        this.recognition.stop();
      } catch {
        finish();
      }
    });
  }

  hasInterim() { return true; }
}

export { BrowserASR, continuousWorks };
