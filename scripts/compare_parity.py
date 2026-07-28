"""Compare an MLX checkpoint with a captured Hugging Face oracle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from crisperwhisper_mlx import CrisperWhisperMLX
from crisperwhisper_mlx.provenance import (
    REQUIRED_METADATA_FILES,
    UPSTREAM_ARTIFACT_SHA256,
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    UPSTREAM_WEIGHT_SHA256,
    sha256_file,
)

LICENSE_WARNING = (
    "WARNING: parity reports contain Nyra-licensed Output-derived evidence and "
    "must stay private; do not commit or publish them."
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _validate_artifact_manifest(value: object, label: str) -> None:
    if value != UPSTREAM_ARTIFACT_SHA256:
        raise ValueError(f"{label} artifact manifest does not match pinned upstream")


def validate_converted_metadata(model_path: Path, manifest: dict) -> None:
    _validate_artifact_manifest(
        manifest.get("source_artifact_sha256"), "converted source"
    )
    actual = {
        name: sha256_file(model_path / name)
        for name in REQUIRED_METADATA_FILES
        if (model_path / name).is_file()
    }
    expected = {
        name: UPSTREAM_ARTIFACT_SHA256[name] for name in REQUIRED_METADATA_FILES
    }
    if actual != expected:
        raise ValueError("converted metadata does not match pinned upstream")


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    if reference.shape != candidate.shape:
        return {
            "shape_equal": False,
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
            "max_abs": None,
            "mean_abs": None,
            "p99_abs": None,
            "p999_abs": None,
            "worst_index": None,
            "worst_reference": None,
            "worst_candidate": None,
            "cosine": None,
        }
    ref = reference.astype(np.float64).ravel()
    got = candidate.astype(np.float64).ravel()
    difference = np.abs(ref - got)
    worst = int(difference.argmax()) if difference.size else 0
    denom = float(np.linalg.norm(ref) * np.linalg.norm(got))
    return {
        "shape_equal": True,
        "max_abs": float(difference.max(initial=0.0)),
        "mean_abs": float(difference.mean()),
        "p99_abs": float(np.percentile(difference, 99)),
        "p999_abs": float(np.percentile(difference, 99.9)),
        "worst_index": [
            int(index) for index in np.unravel_index(worst, reference.shape)
        ],
        "worst_reference": float(ref[worst]),
        "worst_candidate": float(got[worst]),
        "cosine": float(np.dot(ref, got) / denom) if denom else 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--content-seconds", type=float)
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    oracle_path = args.oracle.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not model_path.is_dir():
        parser.error("--model must be a local converted checkpoint directory")
    if not oracle_path.is_file():
        parser.error("--oracle must be an existing local NPZ")
    if output_path.is_relative_to(REPOSITORY_ROOT):
        parser.error("--output must be outside the repository")
    manifest_path = model_path / "WEIGHT_MAP.json"
    converted_path = model_path / "model.safetensors"
    if not manifest_path.is_file() or not converted_path.is_file():
        parser.error("--model must contain WEIGHT_MAP.json and model.safetensors")
    manifest = json.loads(manifest_path.read_text())
    expected = {
        "source_repo": UPSTREAM_REPO,
        "source_revision": UPSTREAM_REVISION,
        "source_sha256": UPSTREAM_WEIGHT_SHA256,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            parser.error(f"converted manifest has unexpected {key}")
    if manifest.get("output_sha256") != sha256_file(converted_path):
        parser.error("converted model checksum does not match WEIGHT_MAP.json")
    try:
        validate_converted_metadata(model_path, manifest)
    except ValueError as error:
        parser.error(str(error))
    print(LICENSE_WARNING, file=sys.stderr)

    oracle = np.load(oracle_path, allow_pickle=False)
    for key, value in expected.items():
        if key not in oracle or str(oracle[key].item()) != value:
            parser.error(f"oracle has unexpected or missing {key}")
    try:
        oracle_artifacts = json.loads(str(oracle["source_artifact_sha256"].item()))
        _validate_artifact_manifest(oracle_artifacts, "oracle source")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(f"oracle has invalid source artifact manifest: {error}")
    wrapper = CrisperWhisperMLX(model_path)
    mel = mx.array(oracle["input_features"].transpose(0, 2, 1)).astype(mx.float16)
    encoder = wrapper.model.encoder(mel)
    logits, _, _ = wrapper.model.decoder(mx.array(oracle["prompt_ids"])[None], encoder)
    mx.eval(encoder, logits)
    encoder_np = np.asarray(encoder).astype(np.float32)
    logits_np = np.asarray(logits).astype(np.float32)
    report = {
        "provenance": {
            **expected,
            "source_artifact_sha256": UPSTREAM_ARTIFACT_SHA256,
            "converted_sha256": manifest["output_sha256"],
        },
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
