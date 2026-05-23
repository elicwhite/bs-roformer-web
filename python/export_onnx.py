"""
Export BS-Roformer-SW (6-stem) to ONNX.

The traced graph takes (spec_real, spec_imag) directly — STFT/iSTFT happen
in JS in the browser. Trace at a fixed chunk size (samples / hop_length + 1
STFT frames) since the rotary embedding caches by sequence length and
dynamic time axes can't survive the trace.

This is step 1 of the build pipeline. See python/README.md for the full
chain (export -> normalize_axes -> webgpu_friendly -> fp16_weights ->
validate_onnx). Run from the python/ directory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from wrapper import (
    BSRoformerONNXWrapper,
    build_model_from_yaml,
    compute_stft_for_input,
    istft_from_spec,
)

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ckpt",
        required=True,
        help="Path to BS-Rofo-SW-Fixed.ckpt (see "
        "https://huggingface.co/jarredou/BS-ROFO-SW-Fixed).",
    )
    p.add_argument(
        "--yaml",
        required=True,
        help="Path to BS-Rofo-SW-Fixed.yaml (model config).",
    )
    p.add_argument(
        "--out",
        default=str(Path(__file__).parent.parent / "artifacts" / "bs_roformer_sw_6stem.onnx"),
    )
    p.add_argument(
        "--samples",
        type=int,
        default=176400,
        help="Audio chunk samples. Production = 176400 (4 s @ 44.1 kHz, T=345). "
        "Larger T raises per-chunk GPU cost as O(T²) attention.",
    )
    p.add_argument("--opset", type=int, default=17)
    p.add_argument(
        "--save-reference",
        default=str(Path(__file__).parent.parent / "artifacts" / "reference.npz"),
        help="Save (input_audio, spec, expected output spec, reconstructed audio) "
        "so the browser parity tests and python/validate_onnx.py can verify the export.",
    )
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.ckpt}")
    model = build_model_from_yaml(Path(args.yaml), Path(args.ckpt))
    wrapper = BSRoformerONNXWrapper(model).eval()

    torch.manual_seed(0)
    audio = torch.randn(1, 2, args.samples) * 0.01
    spec_r, spec_i = compute_stft_for_input(audio)
    print(f"Tracing at spec shape {tuple(spec_r.shape)}")

    print(f"Exporting to {out_path}…")
    t0 = time.time()
    torch.onnx.export(
        wrapper,
        (spec_r, spec_i),
        str(out_path),
        input_names=["spec_real", "spec_imag"],
        output_names=["out_spec_real", "out_spec_imag"],
        dynamic_axes=None,
        opset_version=args.opset,
        # Constant folding fuses the per-band Transposes into their MatMul
        # weights, leaving bare initializers that fp16_weights.py can find.
        # We have memory headroom at T=345; at T=1151 this OOM-kills the
        # legacy TorchScript tracer.
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"  exported in {time.time() - t0:.1f} s ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")

    # Embed metadata for downstream consumers.
    import onnx
    m = onnx.load(str(out_path))
    meta = {
        "sample_rate": 44100,
        "audio_channels": 2,
        "num_stems": int(wrapper.num_stems),
        "stems": ["bass", "drums", "other", "vocals", "guitar", "piano"],
        "chunk_samples": int(args.samples),
        "n_fft": 2048,
        "hop_length": 512,
        "win_length": 2048,
        "stft_freq_bins": int(spec_r.shape[2]),
        "stft_time_frames": int(spec_r.shape[3]),
        "opset": int(args.opset),
    }
    for k, v in meta.items():
        prop = m.metadata_props.add()
        prop.key = k
        prop.value = v if isinstance(v, str) else json.dumps(v)
    onnx.save(m, str(out_path))

    # Save a deterministic reference for parity validation.
    print("Computing reference output for parity validation…")
    with torch.no_grad():
        ref_r, ref_i = wrapper(spec_r, spec_i)
        ref_audio = istft_from_spec(ref_r, ref_i, length=args.samples)
    ref_path = Path(args.save_reference)
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        ref_path,
        input_audio=audio.numpy(),
        spec_real=spec_r.numpy(),
        spec_imag=spec_i.numpy(),
        out_spec_real=ref_r.numpy(),
        out_spec_imag=ref_i.numpy(),
        ref_audio=ref_audio.numpy(),
        samples=np.int64(args.samples),
    )
    print(f"Saved reference to {ref_path}")


if __name__ == "__main__":
    main()
