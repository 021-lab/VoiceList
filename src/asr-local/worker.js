// The model runs here, off the page's thread, so the transcript never stalls the card under
// the finger. Model files are downloaded once and kept in the browser's cache.

import * as ort from 'onnxruntime-web/wasm';
import { Recognizer } from './recognizer.js';

const CACHE = 'voicelist-asr-v1';
const streams = new Map();
let recognizer = null;
let queue = Promise.resolve();
let downloaded = false;

async function file(url) {
  const cache = await globalThis.caches?.open(CACHE).catch(() => null);
  const kept = await cache?.match(url);
  if (kept) return kept.arrayBuffer();
  const response = await fetch(url, { credentials: 'same-origin' });
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  downloaded = true;
  await cache?.put(url, response.clone()).catch(() => {}); // no room: works without the cache
  return response.arrayBuffer();
}

async function load({ base, files }) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = await file(base + files.wasm);
  const session = async (name) => ort.InferenceSession.create(new Uint8Array(await file(base + name)));
  // One at a time: a phone has little memory to spare while a model is being built.
  const encoder = await session(files.encoder);
  const decoder = await session(files.decoder);
  const joiner = await session(files.joiner);
  recognizer = new Recognizer(ort, { encoder, decoder, joiner }, new TextDecoder().decode(await file(base + files.tokens)));
  self.postMessage({ type: 'ready', downloaded });
}

async function handle(message) {
  const { type, id } = message;
  if (type === 'load') return load(message);
  if (type === 'start') return streams.set(id, { stream: recognizer.createStream(), text: '' });
  const entry = streams.get(id);
  if (!entry) return;
  if (type === 'drop') return streams.delete(id);
  if (type === 'audio') {
    await entry.stream.accept(message.samples);
    if (entry.stream.text !== entry.text) { entry.text = entry.stream.text; self.postMessage({ type: 'partial', id, text: entry.text }); }
  }
  if (type === 'finish') {
    const text = await entry.stream.finish();
    streams.delete(id);
    self.postMessage({ type: 'final', id, text });
  }
}

self.onmessage = ({ data }) => {
  queue = queue.then(() => handle(data)).catch((error) => self.postMessage({ type: 'failed', id: data.id, message: String(error?.message || error) }));
};
