import { expect, it } from 'vitest';
import { BrowserASR, continuousWorks } from '../../src/asr-browser.js';

it('сообщает причину ошибки распознавателя своим кодом', () => {
  const cases = { 'not-allowed': 'denied', 'service-not-allowed': 'denied', 'audio-capture': 'microphone', network: 'network', 'no-speech': 'silence', aborted: 'aborted' };
  for (const [error, code] of Object.entries(cases)) {
    const recognition = { start() {}, stop() {} };
    const seen = [];
    new BrowserASR({ recognitionFactory: () => recognition, continuous: true }).start({ onInterim() {}, onFinal() {}, onError: (c) => seen.push(c) });
    recognition.onerror({ error });
    expect(seen).toEqual([code]);
  }
});

it('в Safari слушает по фразе: перезапускается, пока задачу держат, и склеивает фразы', async () => {
  let starts = 0;
  const recognition = { start() { starts += 1; }, stop() { setTimeout(() => recognition.onend(), 0); } };
  const finals = []; const errors = [];
  const asr = new BrowserASR({ recognitionFactory: () => recognition, continuous: false });
  asr.start({ onInterim() {}, onFinal: (t) => finals.push(t), onError: (c) => errors.push(c) });
  expect(recognition.continuous).toBe(false);
  const final = (text) => recognition.onresult({ resultIndex: 0, results: [Object.assign([{ transcript: text }], { isFinal: true })] });
  final('купить');
  recognition.onend();
  recognition.onerror({ error: 'no-speech' });
  recognition.onend();
  final('молоко');
  expect(starts).toBe(3);
  expect(errors).toEqual([]);
  await asr.stop();
  expect(starts).toBe(3);
  expect(finals.at(-1)).toBe('купить молоко');
});

it('после настоящей ошибки не перезапускается', () => {
  let starts = 0;
  const recognition = { start() { starts += 1; }, stop() {} };
  new BrowserASR({ recognitionFactory: () => recognition, continuous: false }).start({ onInterim() {}, onFinal() {}, onError() {} });
  recognition.onerror({ error: 'not-allowed' });
  recognition.onend();
  expect(starts).toBe(1);
});

it('непрерывный режим только там, где он возвращает текст', () => {
  expect(continuousWorks('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1')).toBe(false);
  expect(continuousWorks('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0 Mobile/15E148 Safari/604.1')).toBe(false);
  expect(continuousWorks('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15')).toBe(false);
  expect(continuousWorks('Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36')).toBe(true);
  expect(continuousWorks('Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36')).toBe(true);
});

it('сообщает о готовности один раз, когда браузер реально начал слушать', () => {
  const recognition = { start() {}, stop() {} };
  let ready = 0;
  new BrowserASR({ recognitionFactory: () => recognition, continuous: false }).start({ onReady: () => { ready += 1; }, onInterim() {}, onFinal() {}, onError() {} });
  expect(ready).toBe(0);
  recognition.onstart(); recognition.onaudiostart(); recognition.onend(); recognition.onstart();
  expect(ready).toBe(1);
});
