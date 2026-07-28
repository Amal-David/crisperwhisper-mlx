"""Deterministic Hugging Face Whisper-to-MLX weight conversion."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx

from .provenance import (
    REQUIRED_METADATA_FILES,
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    sha256_file,
    validate_upstream_snapshot,
)


def remap_key(key: str) -> tuple[str | None, str]:
    if key == "model.encoder.embed_positions.weight":
        return None, "generated deterministic sinusoidal encoder positions"
    if key == "proj_out.weight":
        return None, "output projection is tied to decoder token embeddings"
    if key.startswith("encoder_blank_head."):
        return (
            None,
            "training-only head unused by the released inference and alignment paths",
        )

    target = key.removeprefix("model.")
    replacements = (
        (".layers", ".blocks"),
        (".self_attn", ".attn"),
        (".self_attn_layer_norm", ".attn_ln"),
        (".attn_layer_norm", ".attn_ln"),
        (".encoder_attn.", ".cross_attn."),
        (".encoder_attn_layer_norm", ".cross_attn_ln"),
        (".final_layer_norm", ".mlp_ln"),
        (".q_proj", ".query"),
        (".k_proj", ".key"),
        (".v_proj", ".value"),
        (".out_proj", ".out"),
        (".fc1", ".mlp1"),
        (".fc2", ".mlp2"),
        ("embed_positions.weight", "positional_embedding"),
        ("decoder.embed_tokens", "decoder.token_embedding"),
        ("encoder.layer_norm", "encoder.ln_post"),
        ("decoder.layer_norm", "decoder.ln"),
    )
    for source, destination in replacements:
        target = target.replace(source, destination)
    return target, "renamed"


def convert(source: Path, output: Path, dtype: str = "float16") -> dict:
    source = source.resolve()
    output = output.resolve()
    weight_path = source / "model.safetensors"
    if not weight_path.is_file():
        raise FileNotFoundError(f"missing {weight_path}")
    if dtype not in {"float16", "float32", "bfloat16"}:
        raise ValueError("dtype must be float16, float32, or bfloat16")
    if output == source:
        raise ValueError("output must not overwrite the source checkpoint")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty")

    source_artifact_sha256 = validate_upstream_snapshot(source)
    source_sha256 = source_artifact_sha256["model.safetensors"]
    notice_path = Path(__file__).with_name("NOTICE")
    if not notice_path.is_file():
        raise FileNotFoundError(
            f"packaged distribution notice is missing: {notice_path}"
        )

    output.mkdir(parents=True, exist_ok=True)

    source_weights = mx.load(str(weight_path))
    target_weights: dict[str, mx.array] = {}
    entries: list[dict] = []
    target_dtype = getattr(mx, dtype)

    for source_key in sorted(source_weights):
        value = source_weights[source_key]
        target_key, reason = remap_key(source_key)
        entry = {
            "source": source_key,
            "source_shape": list(value.shape),
            "action": "ignore" if target_key is None else "map",
            "target": target_key,
            "reason": reason,
        }
        if target_key is not None:
            if source_key.endswith(("conv1.weight", "conv2.weight")):
                value = value.swapaxes(1, 2)
                entry["transform"] = "transpose(0,2,1)"
            if mx.issubdtype(value.dtype, mx.floating):
                value = value.astype(target_dtype)
            if target_key in target_weights:
                raise ValueError(f"duplicate target key: {target_key}")
            target_weights[target_key] = value
            entry["target_shape"] = list(value.shape)
        entries.append(entry)

    converted_path = output / "model.safetensors"
    weights_metadata: dict[str, str] = {
        "format": "mlx",
        "source_repo": UPSTREAM_REPO,
        "source_revision": UPSTREAM_REVISION,
        "source_sha256": source_sha256,
        "source_artifact_sha256": json.dumps(
            source_artifact_sha256, sort_keys=True, separators=(",", ":")
        ),
        "dtype": dtype,
    }
    mx.save_safetensors(str(converted_path), target_weights, metadata=weights_metadata)
    for name in REQUIRED_METADATA_FILES:
        shutil.copy2(source / name, output / name)
    shutil.copy2(notice_path, output / "NOTICE")

    manifest = {
        "schema_version": 1,
        "source_repo": UPSTREAM_REPO,
        "source_revision": UPSTREAM_REVISION,
        "source_sha256": source_sha256,
        "source_artifact_sha256": source_artifact_sha256,
        "source_weight_filename": "model.safetensors",
        "output_sha256": sha256_file(converted_path),
        "notice_sha256": sha256_file(output / "NOTICE"),
        "required_metadata_files": list(REQUIRED_METADATA_FILES),
        "dtype": dtype,
        "source_tensor_count": len(source_weights),
        "target_tensor_count": len(target_weights),
        "all_source_tensors_explained": len(entries) == len(source_weights),
        "entries": entries,
    }
    (output / "WEIGHT_MAP.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Downloaded upstream HF snapshot")
    parser.add_argument("output", type=Path, help="Output MLX model directory")
    parser.add_argument(
        "--dtype", default="float16", choices=("float16", "float32", "bfloat16")
    )
    args = parser.parse_args()
    manifest = convert(args.source, args.output, args.dtype)
    print(
        json.dumps(
            {key: manifest[key] for key in manifest if key != "entries"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
