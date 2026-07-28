import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

import crisperwhisper_mlx.convert as convert_module
import crisperwhisper_mlx.provenance as provenance_module
from crisperwhisper_mlx.convert import (
    REQUIRED_METADATA_FILES,
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    convert,
    remap_key,
    sha256_file,
)
from crisperwhisper_mlx.provenance import (
    UPSTREAM_ARTIFACT_SHA256,
    validate_upstream_snapshot,
)


def safetensors_metadata(path: Path) -> object:
    with path.open("rb") as handle:
        header_length = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_length))
    return header.get("__metadata__")


def write_fixture_snapshot(source: Path, monkeypatch) -> dict[str, str]:
    source.mkdir()
    save_file(
        {
            "model.decoder.embed_tokens.weight": np.arange(6, dtype=np.float32).reshape(
                2, 3
            )
        },
        source / "model.safetensors",
    )
    for name in REQUIRED_METADATA_FILES:
        (source / name).write_text(
            '{"model_type":"whisper"}\n' if name == "config.json" else "fixture\n"
        )
    hashes = {
        name: sha256_file(source / name)
        for name in ("model.safetensors", *REQUIRED_METADATA_FILES)
    }
    monkeypatch.setattr(provenance_module, "UPSTREAM_ARTIFACT_SHA256", hashes)
    return hashes


def test_attention_weight_mapping() -> None:
    target, reason = remap_key("model.decoder.layers.3.encoder_attn.q_proj.weight")
    assert target == "decoder.blocks.3.cross_attn.query.weight"
    assert reason == "renamed"


def test_convolution_mapping() -> None:
    target, _ = remap_key("model.encoder.conv1.weight")
    assert target == "encoder.conv1.weight"


def test_every_ignored_tensor_has_an_explicit_reason() -> None:
    for key in (
        "model.encoder.embed_positions.weight",
        "proj_out.weight",
        "encoder_blank_head.weight",
        "encoder_blank_head.bias",
    ):
        target, reason = remap_key(key)
        assert target is None
        assert reason


def test_converted_weights_have_deterministic_string_provenance_metadata(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "source"
    source_artifact_sha256 = write_fixture_snapshot(source, monkeypatch)
    source_weights = source / "model.safetensors"

    first_output = tmp_path / "first"
    second_output = tmp_path / "second"
    first_manifest = convert(source, first_output, dtype="float32")
    second_manifest = convert(source, second_output, dtype="float32")

    first_weights = first_output / "model.safetensors"
    second_weights = second_output / "model.safetensors"
    metadata = safetensors_metadata(first_weights)

    assert isinstance(metadata, dict)
    assert metadata
    assert all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in metadata.items()
    )
    assert metadata == {
        "format": "mlx",
        "source_repo": UPSTREAM_REPO,
        "source_revision": UPSTREAM_REVISION,
        "source_sha256": sha256_file(source_weights),
        "source_artifact_sha256": json.dumps(
            source_artifact_sha256, sort_keys=True, separators=(",", ":")
        ),
        "dtype": "float32",
    }
    assert first_weights.read_bytes() == second_weights.read_bytes()
    assert first_manifest == second_manifest
    assert first_manifest["source_artifact_sha256"] == source_artifact_sha256
    assert {path.name for path in first_output.iterdir()} == {
        "model.safetensors",
        "WEIGHT_MAP.json",
        "NOTICE",
        *REQUIRED_METADATA_FILES,
    }
    assert (first_output / "NOTICE").read_text() == (
        Path(__file__).parents[1] / "NOTICE"
    ).read_text()


def test_converter_rejects_unpinned_source_before_loading_mlx(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    save_file({"weight": np.ones((1,), dtype=np.float32)}, source / "model.safetensors")
    for name in REQUIRED_METADATA_FILES:
        (source / name).write_text("untrusted fixture\n")
    monkeypatch.setattr(
        convert_module.mx,
        "load",
        lambda *_args, **_kwargs: pytest.fail("untrusted weights reached MLX"),
    )

    with pytest.raises(
        ValueError,
        match="does not match the pinned upstream revision: model.safetensors",
    ):
        convert(source, tmp_path / "output")


def test_converter_rejects_incomplete_pinned_snapshot_before_loading_mlx(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    weight_path = source / "model.safetensors"
    save_file({"weight": np.ones((1,), dtype=np.float32)}, weight_path)
    expected = dict(UPSTREAM_ARTIFACT_SHA256)
    expected["model.safetensors"] = sha256_file(weight_path)
    monkeypatch.setattr(provenance_module, "UPSTREAM_ARTIFACT_SHA256", expected)
    monkeypatch.setattr(
        convert_module.mx,
        "load",
        lambda *_args, **_kwargs: pytest.fail("incomplete snapshot reached MLX"),
    )

    with pytest.raises(FileNotFoundError, match="missing required files"):
        convert(source, tmp_path / "output")


def test_converter_rejects_mutated_metadata_before_loading_mlx(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source"
    write_fixture_snapshot(source, monkeypatch)
    (source / "tokenizer.json").write_text("mutated\n")
    monkeypatch.setattr(
        convert_module.mx,
        "load",
        lambda *_args, **_kwargs: pytest.fail("mutated metadata reached MLX"),
    )

    with pytest.raises(ValueError, match="tokenizer.json"):
        convert(source, tmp_path / "output")


def test_upstream_manifest_covers_weight_and_every_required_metadata_file() -> None:
    assert set(UPSTREAM_ARTIFACT_SHA256) == {
        "model.safetensors",
        *REQUIRED_METADATA_FILES,
    }
    assert all(len(digest) == 64 for digest in UPSTREAM_ARTIFACT_SHA256.values())


def test_validate_upstream_snapshot_returns_all_actual_hashes(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source"
    expected = write_fixture_snapshot(source, monkeypatch)

    assert validate_upstream_snapshot(source) == expected
