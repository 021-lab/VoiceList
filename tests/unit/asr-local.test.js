import { describe, expect, it } from 'vitest';
import { LocalASR, LocalEngine } from '../../src/asr-local.js';
import { createResampler } from '../../src/asr-local/resample.js';
import { Fbank } from '../../src/asr-local/fbank.js';

const tick = () => new Promise(resolve => setTimeout(resolve, 0));

function setup() {
  const posted = [];
  let feed;
  const released = [];
  const microphone = { running: true, listen: async (listener) => { feed = listener; return () => released.push(true); } };
  const worker = { postMessage: (message) => posted.push(message) };
  const engine = new LocalEngine({ createWorker: () => worker, microphone });
  const heard = { interim: [], final: [], errors: [] };
  const handlers = { onInterim: t => heard.interim.push(t), onFinal: t => heard.final.push(t), onError: c => heard.errors.push(c) };
  engine.load({ wasm: 'x' });
  const reply = (data) => worker.onmessage({ data });
  const hold = () => { const asr = new LocalASR({ engine }); asr.start(handlers); return asr; };
  return { engine, posted, heard, reply, hold, released, say: () => feed(new Float32Array(160)) };
}

describe('LocalASR', () => {
  it('is used only once the model is loaded', () => {
    const { engine, reply } = setup();
    expect(engine.ready).toBe(false);
    reply({ type: 'ready' });
    expect(engine.ready).toBe(true);
    reply({ type: 'failed' });
    expect(engine.ready).toBe(false);
  });

  it('shows the text while holding and hands it over on release', async () => {
    const { posted, heard, reply, hold, say, released } = setup();
    reply({ type: 'ready' });
    const asr = hold(); await tick(); say();
    reply({ type: 'partial', id: 1, text: 'купить' });
    expect(heard.interim).toEqual(['купить']);
    const stopped = asr.stop(); await tick();
    expect(posted.map(m => m.type)).toEqual(['load', 'start', 'audio', 'finish']);
    reply({ type: 'final', id: 1, text: 'купить молоко' });
    await stopped;
    expect(heard.final).toEqual(['купить молоко']);
    expect(released).toEqual([true]);
  });

  it('sends nothing after a cancelled hold', async () => {
    const { posted, heard, reply, hold } = setup();
    reply({ type: 'ready' });
    await hold().abort();
    expect(posted.at(-1).type).toBe('drop');
    expect(heard.final).toEqual([]);
    expect(heard.errors).toEqual([]);
  });
});

describe('audio preparation', () => {
  it('resamples 48 kHz chunks to 16 kHz without losing the tone', () => {
    const resample = createResampler(48000, 16000);
    const out = [];
    for (let chunk = 0; chunk < 24; chunk++) out.push(...resample(Float32Array.from({ length: 2048 }, (_, i) => Math.sin((2 * Math.PI * 440 * (chunk * 2048 + i)) / 48000))));
    expect(Math.abs(out.length - 16384)).toBeLessThan(40);
    for (let i = 100; i < 200; i++) expect(out[i]).toBeCloseTo(Math.sin((2 * Math.PI * 440 * i) / 16000), 1);
  });

  it('makes the same frames however the audio is cut', () => {
    const audio = Float32Array.from({ length: 8000 }, (_, i) => Math.sin(i / 7) * 0.3);
    const whole = new Fbank().accept(audio, true);
    const bits = new Fbank();
    const pieces = [];
    for (let at = 0; at < audio.length; at += 341) pieces.push(...bits.accept(audio.subarray(at, at + 341)));
    pieces.push(...bits.accept([], true));
    expect(whole).toHaveLength(50);
    expect(pieces).toEqual(whole);
  });
});
