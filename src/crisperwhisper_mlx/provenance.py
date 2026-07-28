"""Pinned upstream provenance shared by conversion and parity tools."""

from __future__ import annotations

import hashlib
from pathlib import Path

UPSTREAM_REPO = "nyralabs/CrisperWhisper2.0_small"
UPSTREAM_REVISION = "dbb990d5817659bfe2033835fb6e696ee18ebca0"
REQUIRED_METADATA_FILES = (
    "added_tokens.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "normalizer.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "LICENSE.md",
)
UPSTREAM_ARTIFACT_SHA256: dict[str, str] = {
    "model.safetensors": "9da67d3597cb8344568535bff5c0ae72be697a728480275ef58a104bc2dfdf77",
    "added_tokens.json": "54e87fd086baa530e05082c11feacf9df5439453c5fae279611f3099ec844dc5",
    "config.json": "58cdd5607712143b7c6ed474380627732ab4eadb6dbcf60a85c9b32cba625de2",
    "generation_config.json": "f1003e27072800e0d7c764a03159c17c07b3448102e24463eb099b3e4899b048",
    "merges.txt": "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6",
    "normalizer.json": "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd",
    "preprocessor_config.json": "994838f1fa6462c8b9b3c90edada831f11f3dd8b4664634e18f4694d005c9dbf",
    "special_tokens_map.json": "e67ae3a0aaa99abcd9f187138e12db1f65c16a14761c50ef10eef2c174a7a691",
    "tokenizer.json": "567da8c8a5b7df02555deecfcb3a7f6acd315844dc5e2fde883fe7ced8467317",
    "tokenizer_config.json": "5fa089926c8c2535c622d09a5992fb57c63cbc3514e18cf40bc535bee2a23827",
    "vocab.json": "8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9",
    "LICENSE.md": "42f43bf4dc72ef422f91f6ca143f4514e21a68b353940d99091c1addcd0aee79",
}
UPSTREAM_WEIGHT_SHA256 = UPSTREAM_ARTIFACT_SHA256["model.safetensors"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_upstream_snapshot(path: Path) -> dict[str, str]:
    """Validate every artifact in a local copy of the pinned upstream snapshot."""
    missing = [name for name in UPSTREAM_ARTIFACT_SHA256 if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "source checkpoint is incomplete; missing required files: "
            + ", ".join(missing)
        )

    actual = {name: sha256_file(path / name) for name in UPSTREAM_ARTIFACT_SHA256}
    mismatched = [
        name
        for name, expected in UPSTREAM_ARTIFACT_SHA256.items()
        if actual[name] != expected
    ]
    if mismatched:
        details = ", ".join(
            f"{name} (expected {UPSTREAM_ARTIFACT_SHA256[name]}, got {actual[name]})"
            for name in mismatched
        )
        raise ValueError(
            "source checkpoint does not match the pinned upstream revision: " + details
        )
    return actual


__all__ = [
    "REQUIRED_METADATA_FILES",
    "UPSTREAM_ARTIFACT_SHA256",
    "UPSTREAM_REPO",
    "UPSTREAM_REVISION",
    "UPSTREAM_WEIGHT_SHA256",
    "sha256_file",
    "validate_upstream_snapshot",
]
