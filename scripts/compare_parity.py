"""Compare an MLX checkpoint with a captured Hugging Face oracle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from crisperwhisper_mlx import CrisperWhisperMLX


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    ref = reference.astype(np.float64).ravel()
    got = candidate.astype(np.float64).ravel()
    difference = np.abs(ref - got)
    worst = int(difference.argmax()) if difference.size else 0
    denom = float(np.linalg.norm(ref) * np.linalg.norm(got))
    return {
        "shape_equal": reference.shape == candidate.shape,
        "max_abs": float(difference.max(initial=0.0)),
        "mean_abs": float(difference.mean()),
        "p99_abs": float(np.percentile(difference, 99)),
        "p999_abs": float(np.percentile(difference, 99.9)),
        "worst_index": [int(index) for index in np.unravel_index(worst, reference.shape)],
        "worst_reference": float(ref[worst]),
        "worst_candidate": float(got[worst]),
        "cosine": float(np.dot(ref, got) / denom) if denom else 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--content-seconds", type=float)
    args = parser.parse_args()

    oracle = np.load(args.oracle)
    wrapper = CrisperWhisperMLX(args.model)
    mel = mx.array(oracle["input_features"].transpose(0, 2, 1)).astype(mx.float16)
    encoder = wrapper.model.encoder(mel)
    logits, _, _ = wrapper.model.decoder(mx.array(oracle["prompt_ids"])[None], encoder)
    mx.eval(encoder, logits)
    encoder_np = np.asarray(encoder).astype(np.float32)
    logits_np = np.asarray(logits).astype(np.float32)
    report = {
        "encoder": metrics(oracle["encoder"], encoder_np),
        "logits": metrics(oracle["logits"], logits_np),
        "next_token_equal": int(oracle["logits"][0, -1].argmax())
        == int(logits_np[0, -1].argmax()),
        "source_next_token": int(oracle["logits"][0, -1].argmax()),
        "mlx_next_token": int(logits_np[0, -1].argmax()),
    }
    if args.content_seconds is not None:
        frames = min(oracle["encoder"].shape[1], round(args.content_seconds * 50))
        report["encoder_content_region"] = metrics(
            oracle["encoder"][:, :frames],
            encoder_np[:, :frames],
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
