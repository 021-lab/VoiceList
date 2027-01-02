/** vosk-model-small-streaming-ru (Alpha Cephei), as exported for sherpa-onnx. */
export const MODEL = {
  url: 'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-small-ru-vosk-int8-2025-08-16',
  revision: '31fa603e4f31279c6e1f7600fed13dc4312663ab',
  files: {
    'encoder.int8.onnx': 'e0db705e94ec35d803b1df4f40cda23d064e1142977c80ab288430b109777a9d',
    'decoder.onnx': '89b3088a9e20e1ef7f2e85ce1a3478afe6a9c4ac57369cabcc4beb8e95328ea0',
    'joiner.int8.onnx': 'b55784b071ab7512eab4c7c44e4f5478284ef33c83562cc6a249b972515a31e5',
    'tokens.txt': '93bbbc0bae6b78c0bbb743d4aa9fded3bb5ff3aac5f0200e3a769a5a05e0fdf6'
  }
};
/** What the page asks the worker to load. The wasm is named after the runtime that reads it. */
export const FILES = { wasm: 'ort-1.31.1.wasm', encoder: 'encoder.int8.onnx', decoder: 'decoder.onnx', joiner: 'joiner.int8.onnx', tokens: 'tokens.txt' };
