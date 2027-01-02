// Streaming Zipformer2 transducer on onnxruntime, greedy search. The model is
// vosk-model-small-streaming-ru as exported for sherpa-onnx; no server is involved.

'use strict';

import { Fbank, BINS } from './fbank.js';

const WINDOW = 77;   // frames the encoder reads (model metadata T)
const STEP = 64;     // frames it moves by (decode_chunk_len)
const BLANK = 0;
const UNKNOWN = 2;

class Recognizer {
  constructor(ort, { encoder, decoder, joiner }, tokens) {
    Object.assign(this, { ort, encoder, decoder, joiner });
    this.tokens = [];
    for (const line of tokens.split('\n')) {
      const [token, id] = line.split(' ');
      if (id !== undefined) this.tokens[Number(id)] = token;
    }
  }

  createStream() { return new Stream(this); }

  zeros() {
    const states = {};
    for (const { name, type, shape } of this.encoder.inputMetadata) {
      if (name === 'x') continue;
      const dims = shape.map(size => (typeof size === 'number' ? size : 1));
      const length = dims.reduce((a, b) => a * b, 1);
      const data = type === 'int64' ? new BigInt64Array(length) : new Float32Array(length);
      states[name] = new this.ort.Tensor(type, data, dims);
    }
    return states;
  }

  async decode(context) {
    const y = new this.ort.Tensor('int64', BigInt64Array.from(context.slice(-2), BigInt), [1, 2]);
    return (await this.decoder.run({ y })).decoder_out;
  }
}

class Stream {
  constructor(recognizer) {
    this.recognizer = recognizer;
    this.fbank = new Fbank();
    this.frames = [];
    this.context = [-1, BLANK];
    this.ids = [];
    this.states = null;
    this.decoderOut = null;
  }

  get text() {
    return this.ids.map(id => this.recognizer.tokens[id]).join('').replace(/▁/g, ' ').trim();
  }

  /** Feeds 16 kHz samples and decodes every full window. */
  async accept(samples) {
    this.frames.push(...this.fbank.accept(samples));
    await this.run();
  }

  /** Release: the model looks ahead, so silence is added to get the last words out. */
  async finish() {
    this.frames.push(...this.fbank.accept(new Float32Array(16000 * 0.8), true));
    await this.run();
    return this.text;
  }

  async run() {
    const { recognizer } = this;
    const { Tensor } = recognizer.ort;
    while (this.frames.length >= WINDOW) {
      const x = new Float32Array(WINDOW * BINS);
      for (let i = 0; i < WINDOW; i++) x.set(this.frames[i], i * BINS);
      this.states ||= recognizer.zeros();
      const output = await recognizer.encoder.run({ x: new Tensor('float32', x, [1, WINDOW, BINS]), ...this.states });
      for (const name of Object.keys(this.states)) this.states[name] = output[`new_${name}`];
      this.frames.splice(0, STEP);
      const [, count, size] = output.encoder_out.dims;
      this.decoderOut ||= await recognizer.decode(this.context);
      for (let t = 0; t < count; t++) {
        const slice = new Tensor('float32', output.encoder_out.data.slice(t * size, (t + 1) * size), [1, size]);
        const { logit } = await recognizer.joiner.run({ encoder_out: slice, decoder_out: this.decoderOut });
        let best = 0;
        for (let i = 1; i < logit.data.length; i++) if (logit.data[i] > logit.data[best]) best = i;
        if (best === BLANK || best === UNKNOWN) continue;
        this.ids.push(best);
        this.context.push(best);
        this.decoderOut = await recognizer.decode(this.context);
      }
    }
  }
}

export { Recognizer };
