/** Puts the on-device recognizer into public/asr/v1: the model (downloaded once, checked by
 *  hash, never committed), the onnxruntime wasm and the bundled worker. */
import { build } from 'esbuild';
import { copyFile, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MODEL, FILES } from './lib/asr-model.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const cache = path.join(root, '.asr-cache', MODEL.revision);
const out = path.join(root, 'public/asr/v1');
await mkdir(cache, { recursive: true });
await rm(out, { recursive: true, force: true });
await mkdir(out, { recursive: true });

const sha256 = (data) => createHash('sha256').update(data).digest('hex');
for (const [name, hash] of Object.entries(MODEL.files)) {
  const kept = path.join(cache, name);
  let data = await readFile(kept).catch(() => null);
  if (!data || sha256(data) !== hash) {
    const response = await fetch(`${MODEL.url}/resolve/${MODEL.revision}/${name}`);
    if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
    data = Buffer.from(await response.arrayBuffer());
    if (sha256(data) !== hash) throw new Error(`${name}: unexpected content`);
    await writeFile(kept, data);
  }
  await copyFile(kept, path.join(out, name));
}
await copyFile(path.join(root, 'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm'), path.join(out, FILES.wasm));
await build({ entryPoints: [path.join(root, 'src/asr-local/worker.js')], bundle: true, format: 'esm', minify: true,
  target: 'safari15', outfile: path.join(out, 'worker.js'), logLevel: 'warning' });
