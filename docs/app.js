/**
 * BS-Roformer-SW 6-stem browser separator.
 *
 * Glue between the UI and the four building blocks:
 *   - model-cache.js  → fetch model from HF, cache in OPFS
 *   - audio-io.js     → decode upload, encode WAV downloads
 *   - pipeline.js     → run the separation pipeline
 *   - stft-worker.js  → STFT / iSTFT off the main thread
 *
 * Optional URL params (defaults are the validated production settings):
 *   ?overlap=0.25   crossfade fraction between chunks (0..0.5)
 *   ?workers=2      number of worker threads for STFT/iSTFT
 *   ?ep=webgpu,wasm execution providers, in priority order
 */

import { getModelBytes, listCachedKeys } from './model-cache.js';
import { decodeAudio, encodeWAV16 } from './audio-io.js';
import { separateStems, STEM_NAMES } from './pipeline.js';

const HF_REPO = 'https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx/resolve/main';
const MODEL_VARIANTS = {
  fp16: {
    label: 'fp16 weights (336 MB, default)',
    key: 'bs_roformer_sw_6stem_fp16.onnx',
    url: `${HF_REPO}/bs_roformer_sw_6stem_fp16.onnx`,
  },
  fp32: {
    label: 'fp32 weights (669 MB, full precision)',
    key: 'bs_roformer_sw_6stem_fp32.onnx',
    url: `${HF_REPO}/bs_roformer_sw_6stem_fp32.onnx`,
  },
};

// ---------- DOM ----------
const logEl = document.getElementById('log');
const downloadsEl = document.getElementById('downloads');
const audioFileInput = document.getElementById('audioFile');
const runFullBtn = document.getElementById('runFull');
const modelSelect = document.getElementById('modelChoice');
const progressEl = document.getElementById('progress');

function log(line, cls) {
  const stamp = new Date().toISOString().slice(11, 23);
  const span = document.createElement('span');
  if (cls) span.className = cls;
  span.textContent = `[${stamp}] ${line}\n`;
  logEl.appendChild(span);
  logEl.scrollTop = logEl.scrollHeight;
}

function setProgress(text, fraction) {
  if (!progressEl) return;
  if (text == null) { progressEl.hidden = true; return; }
  progressEl.hidden = false;
  const bar = progressEl.querySelector('.bar');
  const label = progressEl.querySelector('.label');
  if (bar) bar.style.width = `${Math.round((fraction ?? 0) * 100)}%`;
  if (label) label.textContent = text;
}

const fmtMB = bytes => `${(bytes / 1024 / 1024).toFixed(1)} MB`;

// ---------- Model picker + cache ----------
async function refreshModelChoices() {
  const cached = new Set(await listCachedKeys().catch(() => []));
  modelSelect.innerHTML = '';
  for (const [id, v] of Object.entries(MODEL_VARIANTS)) {
    const opt = document.createElement('option');
    opt.value = id;
    opt.textContent = `${v.label}${cached.has(v.key) ? ' — cached' : ''}`;
    modelSelect.appendChild(opt);
  }
}

async function loadModelBytes(variantId) {
  const v = MODEL_VARIANTS[variantId];
  log(`loading model: ${v.key}`);
  const bytes = await getModelBytes({
    url: v.url,
    key: v.key,
    onProgress: ({ phase, loaded, total, etaSec }) => {
      if (phase === 'ready') {
        setProgress(`${v.key}: cached (${fmtMB(loaded)})`, 1);
      } else {
        const frac = total ? loaded / total : 0;
        const eta = etaSec ? `, eta ${etaSec.toFixed(0)} s` : '';
        const totalStr = total ? ` / ${fmtMB(total)}` : '';
        setProgress(`downloading ${v.key}: ${fmtMB(loaded)}${totalStr}${eta}`, frac);
      }
    },
  });
  log(`  model bytes: ${fmtMB(bytes.byteLength)}`, 'ok');
  return bytes;
}

// ---------- ONNX session per model variant ----------
const _sessionByKey = new Map();
async function getSessionFor(variantId) {
  const key = MODEL_VARIANTS[variantId].key;
  if (_sessionByKey.has(key)) return _sessionByKey.get(key);

  ort.env.wasm.wasmPaths =
    'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.0-dev.20251116-b39e144322/dist/';
  ort.env.wasm.numThreads = navigator.hardwareConcurrency || 4;
  ort.env.logLevel = 'warning';

  const bytes = await loadModelBytes(variantId);
  const eps = (new URLSearchParams(location.search).get('ep') || 'webgpu,wasm').split(',');
  log(`creating ONNX session (EP: ${eps.join('+')})…`);
  const t0 = performance.now();
  // `graphOptimizationLevel: 'disabled'` is ~8 % faster on WebGPU for this
  // graph (see project notes); the build pipeline already produces a layout
  // the EP likes, ORT's optimiser only re-tangles it.
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: eps,
    graphOptimizationLevel: 'disabled',
  });
  log(`  session ready in ${(performance.now() - t0).toFixed(0)} ms`, 'ok');
  _sessionByKey.set(key, session);
  await refreshModelChoices();
  return session;
}

// ---------- Main flow ----------
async function runFullPipeline(file) {
  const variantId = modelSelect.value;
  setProgress(null);

  log(`--- ${file.name} (${fmtMB(file.size)}) ---`);
  log('decoding audio…');
  const tDec = performance.now();
  const audio = await decodeAudio(file);
  log(`  decoded ${audio.left.length} samples (${(audio.left.length/44100).toFixed(2)} s) ` +
      `in ${(performance.now() - tDec).toFixed(0)} ms`);

  const session = await getSessionFor(variantId);
  const params = new URLSearchParams(location.search);
  const overlapFrac = Math.max(0, Math.min(0.5, parseFloat(params.get('overlap') || '0.25')));
  const numWorkers = Math.max(1, parseInt(params.get('workers') || '2'));

  const tWall = performance.now();
  const stems = await separateStems({
    audio,
    session,
    overlapFrac,
    numWorkers,
    onProgress: ({ segment, totalSegments, inferMs, etaSec }) => {
      if (segment % 4 === 0 || segment === totalSegments) {
        log(`  seg ${segment}/${totalSegments}: infer ${inferMs.toFixed(0)} ms (eta ${etaSec.toFixed(0)} s)`);
      }
      setProgress(
        `separating: segment ${segment}/${totalSegments} (eta ${etaSec.toFixed(0)} s)`,
        segment / totalSegments,
      );
    },
  });
  const wallMs = performance.now() - tWall;
  const audioSec = audio.left.length / 44100;
  log(`pipeline complete in ${(wallMs/1000).toFixed(1)} s for ${audioSec.toFixed(1)} s audio ` +
      `(${(audioSec * 1000 / wallMs).toFixed(2)}× realtime)`, 'ok');
  setProgress(null);

  downloadsEl.innerHTML = '';
  for (const name of STEM_NAMES) {
    const blob = encodeWAV16(stems[name], 44100);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${file.name.replace(/\.[^.]+$/, '')}_${name}.wav`;
    a.textContent = `${name} (${fmtMB(blob.size)})`;
    a.style.marginRight = '0.6rem';
    downloadsEl.appendChild(a);
  }
}

// ---------- Wiring ----------
audioFileInput.addEventListener('change', () => {
  runFullBtn.disabled = !audioFileInput.files?.length;
});
runFullBtn.addEventListener('click', async () => {
  runFullBtn.disabled = true;
  try { await runFullPipeline(audioFileInput.files[0]); }
  catch (e) { log(`error: ${e.message}\n${e.stack}`, 'err'); }
  finally { runFullBtn.disabled = false; }
});

await refreshModelChoices();
log('ready — pick a model, pick an audio file, click "Separate stems".');
