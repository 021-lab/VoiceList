// Streaming resampler (windowed sinc): the phone records at 44.1 or 48 kHz, the model wants 16.

'use strict';

function createResampler(from, to) {
  const step = from / to;
  const cutoff = Math.min(1, to / from) * 0.92;
  const half = Math.ceil(12 / cutoff);
  let buffer = new Float32Array(half);
  let at = half; // position of the next output sample in the buffer
  return (chunk) => {
    const joined = new Float32Array(buffer.length + chunk.length);
    joined.set(buffer); joined.set(chunk, buffer.length);
    const out = [];
    while (at + half < joined.length) {
      let sum = 0, weight = 0;
      for (let i = Math.ceil(at - half); i <= at + half; i++) {
        const x = i - at;
        const w = (x ? Math.sin(Math.PI * cutoff * x) / (Math.PI * cutoff * x) : 1) * (0.5 + 0.5 * Math.cos((Math.PI * x) / half));
        sum += joined[i] * w; weight += w;
      }
      out.push(sum / weight);
      at += step;
    }
    const drop = Math.max(0, Math.floor(at - half));
    buffer = joined.slice(drop);
    at -= drop;
    return Float32Array.from(out);
  };
}

export { createResampler };
