import { afterEach, expect, it, vi } from 'vitest';
import { ServerASR, browserRecognitionBreaks, releaseMicrophone } from '../../src/asr-server.js';

class Recorder {
  static isTypeSupported(type) { return type === 'audio/mp4'; }
  constructor() { this.state = 'inactive'; }
  start() { this.state = 'recording'; }
  stop() { this.state = 'inactive'; this.ondataavailable({ data: new Blob(['sound'], { type: 'audio/mp4' }) }); this.onstop(); }
}
function setup(reply = { text: 'купить молоко' }) {
  const track = { readyState: 'live', stop: vi.fn(() => { track.readyState = 'ended'; }) };
  const mediaDevices = { getUserMedia: vi.fn(async () => ({ getTracks: () => [track], getAudioTracks: () => [track] })) };
  const fetchImpl = vi.fn(async () => ({ ok: true, json: async () => reply }));
  const asr = () => new ServerASR({ target: 't1', mediaDevices, Recorder, fetchImpl });
  return { track, mediaDevices, fetchImpl, asr };
}
const handlers = () => ({ onReady: vi.fn(), onInterim: vi.fn(), onFinal: vi.fn(), onError: vi.fn() });
afterEach(() => releaseMicrophone());

it('записывает удержание, распознаёт на сервере и держит микрофон открытым для следующего', async () => {
  const { mediaDevices, fetchImpl, track, asr } = setup();
  for (let hold = 0; hold < 3; hold += 1) {
    const h = handlers(); const one = asr();
    one.start(h); await one.opening;
    expect(h.onReady).toHaveBeenCalledOnce();
    await one.stop();
    expect(h.onFinal).toHaveBeenCalledWith('купить молоко');
    expect(h.onError).not.toHaveBeenCalled();
  }
  expect(mediaDevices.getUserMedia).toHaveBeenCalledOnce();
  expect(fetchImpl).toHaveBeenCalledTimes(3);
  expect(fetchImpl.mock.calls[0][0]).toBe('/api/transcribe?target=t1');
  expect(fetchImpl.mock.calls[0][1].headers['Content-Type']).toBe('audio/mp4');
  expect(track.stop).not.toHaveBeenCalled();
});

it('отменённое касание ничего не отправляет', async () => {
  const { fetchImpl, asr } = setup();
  const h = handlers(); const one = asr();
  one.start(h); await one.abort();
  expect(fetchImpl).not.toHaveBeenCalled(); expect(h.onError).not.toHaveBeenCalled();
});

it('пустой ответ сервера — «не расслышано», запрет микрофона — «нет доступа»', async () => {
  const silent = setup({ text: '' }); const h = handlers(); const one = silent.asr();
  one.start(h); await one.stop(); expect(h.onError).toHaveBeenCalledWith('silence');
  releaseMicrophone();
  const denied = new ServerASR({ mediaDevices: { getUserMedia: async () => { throw Object.assign(new Error('no'), { name: 'NotAllowedError' }); } }, Recorder });
  const d = handlers(); denied.start(d); await denied.stop(); expect(d.onError).toHaveBeenCalledWith('denied');
});

it('серверное распознавание включается только там, где ломается браузерное', () => {
  expect(browserRecognitionBreaks('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1')).toBe(true);
  expect(browserRecognitionBreaks('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0 Mobile/15E148 Safari/604.1')).toBe(true);
  expect(browserRecognitionBreaks('Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36')).toBe(false);
  expect(browserRecognitionBreaks('Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36')).toBe(false);
});
