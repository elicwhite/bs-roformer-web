# bs-roformer-web

Run the [BS-Roformer-SW 6-stem source-separation model][model] entirely in the
browser via [ONNX Runtime Web][ort] with WebGPU. Drop an audio file in, get
six separated stems (bass / drums / other / vocals / guitar / piano) out.

End-to-end on an M-series Mac (Yellowcard, 159 s of audio): **~63 s wall time
= 2.5× realtime**. Drum-stem correlation 0.992 vs the original PyTorch
pipeline, SI-SDR 18.35 dB.

[model]: https://huggingface.co/jarredou/BS-ROFO-SW-Fixed
[ort]:   https://onnxruntime.ai/docs/get-started/with-javascript/web.html

## Run the page

```sh
cd docs
python server.py 8765
# open http://localhost:8765/
```

The page downloads the model from [Hugging Face][hf] on first use and caches
it in OPFS, so a refresh is instant. Two variants:

- `bs_roformer_sw_6stem_fp16.onnx` (336 MB, default)
- `bs_roformer_sw_6stem_fp32.onnx` (669 MB, full precision)

[hf]: https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx

The static server (`docs/server.py`) sets the COOP/COEP headers required for
`SharedArrayBuffer` + multi-thread WASM. Any other static host works too,
but without those headers ORT-Web falls back to single-threaded WASM for
the small ops the WebGPU EP doesn't handle (~5–10 % slower end-to-end; the
GPU work is unaffected).

### Hosting on GitHub Pages

This repo is laid out so GitHub Pages can serve `docs/` directly: in the
repo's Settings → Pages, set the source to "Deploy from a branch", branch
`main`, folder `/docs`. No build step. GitHub Pages doesn't set COOP/COEP
so you'll get the single-threaded WASM fallback noted above.

## Build the model from the original checkpoint

Skip this if you just want to run the demo — the prebuilt model on Hugging
Face is what `docs/` fetches.

You need:

- The [BS-Roformer-SW 6-stem checkpoint][model] (`.ckpt` + `.yaml`).
- A checkout of [ZFTurbo/Music-Source-Separation-Training][msst] so the
  `BSRoformer` PyTorch class is importable.
- A Python env with `torch`, `onnx`, `onnxruntime>=1.20`, `einops`,
  `rotary-embedding-torch`, `beartype`, `omegaconf`, `librosa`, `soundfile`.

[msst]: https://github.com/ZFTurbo/Music-Source-Separation-Training

Then, from the `python/` directory (`MSST_ROOT` points at the MSST checkout):

```sh
export MSST_ROOT=/path/to/Music-Source-Separation-Training

# 1. PyTorch -> ONNX (4 s @ 44.1 kHz chunks, weights fp32).
python export_onnx.py \
  --ckpt /path/to/BS-Rofo-SW-Fixed.ckpt \
  --yaml /path/to/BS-Rofo-SW-Fixed.yaml \
  --out ../artifacts/raw.onnx

# 2. Rewrite axis=-1 → explicit positive (WebGPU EP miscomputes negatives).
python normalize_axes.py --in-path ../artifacts/raw.onnx --out-path ../artifacts/pos.onnx

# 3. Rewrite 62-way Split/Concat → ≤7-way trees. Chrome's WebGPU caps a
#    shader at 8 storage buffers; the band-split / mask-concat exceed it.
python webgpu_friendly.py --in-path ../artifacts/pos.onnx --out-path ../artifacts/wgpu.onnx

# 4. Quant weights fp16 (Cast → fp32 nodes preserve compute precision on CPU).
python fp16_weights.py --in-path ../artifacts/wgpu.onnx \
  --out-path ../docs/model/bs_roformer_sw_6stem_fp16.onnx

# 5. Sanity check: ORT-CPU output matches the PyTorch reference (< 1e-3 diff).
python validate_onnx.py --onnx ../docs/model/bs_roformer_sw_6stem_fp16.onnx \
  --reference ../artifacts/reference.npz
```

`compare_stems.py` compares a browser-generated WAV to a reference WAV
(correlation, RMS diff, SI-SDR) — useful for end-to-end audio quality checks.

## How it works

The original PyTorch `BSRoformer` bakes `torch.stft` / `torch.istft` into
`forward()`. For browser deployment we strip those out (they run in JS) so
the ONNX graph only handles the heavy bits: band split → 12 axial
transformer layers → 6 mask estimators → mask multiply.

Two rewrite passes are needed for the WebGPU EP to produce correct output:

1. **Negative axes** on `Concat`/`Split` silently produced wrong outputs in
   our ORT-Web build. `normalize_axes.py` rewrites them to explicit positive
   values.
2. **Wide `Split`/`Concat`** — BS-Roformer's BandSplit has a 62-way Split,
   and each of 6 MaskEstimators has a 62-way Concat. Chrome's WebGPU caps
   `maxStorageBuffersPerShaderStage = 8`, so 63-buffer shaders silently
   fail to compile and the EP returns zeros. `webgpu_friendly.py` replaces
   the 62-way Split with per-band Slice ops and the 62-way Concat with a
   tree of ≤7-way Concats.

`fp16_weights.py` then halves the on-disk size by storing
Conv/MatMul/Gemm weights as fp16 with an explicit `Cast(fp16 → fp32)` after
each one (the demucs-next trick). ORT folds the Cast on CPU/WASM so compute
stays fp32; WebGPU uses fp16 accumulators internally regardless of the
Cast, which is why the WebGPU output differs from CPU by ~4.5e-4 (within
the perceptible threshold for audio).

The browser pipeline (`docs/pipeline.js`) keeps the GPU busy by pipelining
the JS STFT/iSTFT in a Web Worker behind each chunk's GPU run. STFT for
chunk N+1 and iSTFT for chunk N-1 happen during chunk N's GPU inference.
With 2 workers handling the 6 stems, the worker side never blocks the GPU.

## Layout

```
python/
  wrapper.py             ONNX-exportable wrapper around BSRoformer
  export_onnx.py         1. trace → ONNX
  normalize_axes.py      2. axis=-1 → positive
  webgpu_friendly.py     3. wide Split/Concat → narrow trees
  fp16_weights.py        4. fp16 weight quant
  validate_onnx.py       ORT-CPU output vs PyTorch reference
  compare_stems.py       browser WAV vs reference WAV (correlation, SI-SDR)
docs/
  index.html             page
  app.js                 DOM wiring + model picker + download progress
  model-cache.js         OPFS-backed model download with streaming progress
  audio-io.js            decode mp3/wav/flac/m4a; encode WAV
  pipeline.js            segment loop + worker pool + crossfade overlap-add
  stft-worker.js         STFT (pre) + batched iSTFT (post) for all 6 stems
  fft-radix2.js          radix-2 complex FFT with cached twiddles
  server.py              static server with COOP/COEP headers
```

## License

MIT. See `LICENSE`. Built on `lucidrains/BS-RoFormer` (MIT) and
`ZFTurbo/Music-Source-Separation-Training` (MIT). The published checkpoint
was rehosted on Hugging Face without a stated license — the rehoster has
confirmed they were not involved in training. We treat the lineage as MIT
in line with the architecture and inference-framework code.
