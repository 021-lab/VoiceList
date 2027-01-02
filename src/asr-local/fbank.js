// Streaming log-mel filterbank as Kaldi computes it (what the model was trained on): 16 kHz
// samples in [-1, 1], 25 ms povey window every 10 ms, snip_edges=false, 80 bins, 20–7600 Hz.

'use strict';

const LENGTH = 400;
const SHIFT = 160;
const FFT = 512;
const BINS = 80;
const FLOOR = 1.1920929e-7;

const WINDOW = Float64Array.from({ length: LENGTH }, (_, i) => (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (LENGTH - 1))) ** 0.85);

const mel = (hz) => 1127 * Math.log(1 + hz / 700);

const FILTERS = (() => {
  const low = mel(20), step = (mel(7600) - low) / (BINS + 1);
  return Array.from({ length: BINS }, (_, bin) => {
    const left = low + bin * step, centre = left + step, right = centre + step;
    const weights = [];
    let first = -1;
    for (let k = 0; k < FFT / 2; k++) {
      const m = mel((k * 16000) / FFT);
      if (m <= left || m >= right) continue;
      if (first < 0) first = k;
      weights.push(m <= centre ? (m - left) / step : (right - m) / step);
    }
    return { first, weights };
  });
})();

function fft(re, im) {
  for (let i = 1, j = 0; i < FFT; i++) {
    let bit = FFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let size = 2; size <= FFT; size <<= 1) {
    const angle = (-2 * Math.PI) / size;
    for (let start = 0; start < FFT; start += size) {
      for (let k = 0; k < size / 2; k++) {
        const cos = Math.cos(angle * k), sin = Math.sin(angle * k);
        const a = start + k, b = a + size / 2;
        const r = re[b] * cos - im[b] * sin, i = re[b] * sin + im[b] * cos;
        re[b] = re[a] - r; im[b] = im[a] - i; re[a] += r; im[a] += i;
      }
    }
  }
}

function frameFeatures(samples, start, out) {
  const re = new Float64Array(FFT), im = new Float64Array(FFT);
  const n = samples.length;
  for (let i = 0; i < LENGTH; i++) {
    let at = start + i; // the edges are mirrored
    while (at < 0 || at >= n) at = at < 0 ? -at - 1 : 2 * n - 1 - at;
    re[i] = samples[at];
  }
  let mean = 0;
  for (let i = 0; i < LENGTH; i++) mean += re[i];
  mean /= LENGTH;
  for (let i = 0; i < LENGTH; i++) re[i] -= mean;
  for (let i = LENGTH - 1; i > 0; i--) re[i] -= 0.97 * re[i - 1];
  re[0] -= 0.97 * re[0];
  for (let i = 0; i < LENGTH; i++) re[i] *= WINDOW[i];
  fft(re, im);
  for (let bin = 0; bin < BINS; bin++) {
    const { first, weights } = FILTERS[bin];
    let energy = 0;
    for (let i = 0; i < weights.length; i++) energy += weights[i] * (re[first + i] ** 2 + im[first + i] ** 2);
    out[bin] = Math.log(Math.max(energy, FLOOR));
  }
}

class Fbank {
  constructor() {
    this.samples = [];   // tail of the audio that later frames still need
    this.offset = 0;     // absolute index of samples[0]
    this.total = 0;
    this.count = 0;      // frames made so far
  }

  /** Takes more audio, returns the new frames. `end` also makes the frames that mirror the edge. */
  accept(chunk, end = false) {
    for (const value of chunk) this.samples.push(value);
    this.total += chunk.length;
    const frames = [];
    const ready = () => {
      const start = this.count * SHIFT + SHIFT / 2 - LENGTH / 2;
      return end ? this.count < Math.floor((this.total + SHIFT / 2) / SHIFT) : start + LENGTH <= this.total;
    };
    while (ready()) {
      const start = this.count * SHIFT + SHIFT / 2 - LENGTH / 2;
      const frame = new Float32Array(BINS);
      frameFeatures(this.samples, start - this.offset, frame);
      frames.push(frame);
      this.count += 1;
    }
    const keep = Math.max(0, this.count * SHIFT + SHIFT / 2 - LENGTH / 2);
    if (keep > this.offset) { this.samples.splice(0, keep - this.offset); this.offset = keep; }
    return frames;
  }
}

export { Fbank, BINS };
