from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMPARE = _load("compare_feature_reports_test", "scripts/compare_feature_reports.py")
SOURCE = _load("capture_source_features_test", "scripts/capture_source_features.py")
MLX = _load("run_mlx_feature_evals_test", "scripts/run_mlx_feature_evals.py")
PROVENANCE = sys.modules["crisperwhisper_mlx.provenance"]
PARITY = _load("compare_parity_test", "scripts/compare_parity.py")


def test_normalization_and_token_error_are_punctuation_and_case_stable() -> None:
    assert COMPARE.normalize_text("  Héllo—WORLD! It’s 2.0. ") == "héllo world it's 2 0"
    assert COMPARE.normalize_text("नमस्ते दुनिया") == "नमस्ते दुनिया"
    assert COMPARE.token_error_rate(["one", "two"], ["one", "too"]) == 0.5
    assert COMPARE.token_error_rate([], []) == 0.0


def test_report_digest_validation_rejects_non_ascii_hex() -> None:
    COMPARE._require_sha256("a" * 64, "digest")
    with pytest.raises(ValueError, match="invalid digest"):
        COMPARE._require_sha256(" " + "a" * 62 + " ", "digest")


def test_word_alignment_and_boundary_deltas_use_matching_words_only() -> None:
    source = [
        {"word": "hello", "start": 0.0, "end": 0.4},
        {"word": "there", "start": 0.5, "end": 0.9},
    ]
    candidate = [
        {"word": "Hello!", "start": 0.1, "end": 0.5},
        {"word": "extra", "start": 0.5, "end": 0.6},
        {"word": "there", "start": 0.7, "end": 1.2},
    ]
    assert COMPARE.align_words(source, candidate) == [(0, 0), (1, 2)]
    deltas = COMPARE.aligned_boundary_deltas(source, candidate)
    assert deltas["aligned_word_count"] == 2
    assert deltas["median_seconds"] == pytest.approx(0.15)
    assert deltas["p95_seconds"] == pytest.approx(0.3)
    assert deltas["max_seconds"] == pytest.approx(0.3)


def test_monotonicity_reports_regressions_and_missing_timings() -> None:
    result = COMPARE.timing_monotonicity(
        [
            {"word": "a", "start": 0.1, "end": 0.4},
            {"word": "b", "start": None, "end": None},
            {"word": "c", "start": 0.0, "end": 0.3},
        ]
    )
    assert result == {
        "monotonic": False,
        "violation_count": 2,
        "missing_timing_count": 1,
    }


def test_seam_diagnostics_count_duplicate_and_missing_runs_without_text() -> None:
    result = COMPARE.seam_diagnostics(
        [{"text": "one two three"}, {"text": "two three four"}],
        reference_tokens=["one", "two", "three", "four", "five", "six"],
        candidate_tokens=["one", "two", "three", "four"],
    )
    assert result == {
        "seam_count": 1,
        "duplicate_seam_count": 1,
        "max_duplicate_run": 2,
        "missing_run_count": 1,
        "max_missing_run": 2,
    }


def _provenance(report_type: str) -> dict:
    provenance = {
        "source_repo": COMPARE.UPSTREAM_REPO,
        "source_revision": COMPARE.UPSTREAM_REVISION,
        "source_weight_sha256": COMPARE.UPSTREAM_WEIGHT_SHA256,
        "source_artifact_sha256": dict(COMPARE.UPSTREAM_ARTIFACT_SHA256),
    }
    if report_type == "mlx_features":
        provenance.update(
            {
                "copied_metadata_sha256": {
                    name: COMPARE.UPSTREAM_ARTIFACT_SHA256[name]
                    for name in COMPARE.REQUIRED_METADATA_FILES
                },
                "converted_sha256": "a" * 64,
                "weight_map_sha256": "b" * 64,
            }
        )
    return provenance


def _case(case_id: str, text: str, repair: bool) -> dict:
    options = {
        "language": "en",
        "max_new_tokens": 256,
        "hallucination_mitigation": repair,
        "word_timestamps": True,
    }
    if case_id == "verbatimize":
        options.update(
            {
                "conditioned_transcript_provided": True,
                "conditioned_transcript_sha256": "c" * 64,
            }
        )
    else:
        options.update(
            {
                "mode": "verbatim",
                "longform_strategy": "continuation",
                "chunk_duration": 30.0,
                "stride": 26.0,
                "context_words": 12,
                "drop_words": 2,
                "timestamp_aware_drop": True,
                "temperature_fallback": False,
            }
        )
        if case_id == "hotword":
            options["hotwords"] = ["CrisperWhisper"]
    return {
        "case_id": case_id,
        "feature": case_id,
        "audio_sha256": f"fixture-audio-{case_id}-sha256",
        "options": options,
        "result": {
            "text": text,
            "words": [{"word": text, "start": 0.0, "end": 0.5}],
            "chunks": [],
        },
    }


def _report(report_type: str, text: str, *, repair: bool = False) -> dict:
    return {
        "schema_version": 2,
        "report_type": report_type,
        "license_notice": COMPARE.LICENSE_WARNING,
        "provenance": _provenance(report_type),
        "runner": {"model": "unrelated-human-readable-label"},
        "cases": [
            _case(case_id, text, repair)
            for case_id in ("short", "continuation", "hotword", "verbatimize")
        ],
    }


def test_comparison_json_schema_has_detailed_cases_and_aggregate() -> None:
    report = COMPARE.build_comparison(
        _report("source_features", "Hello"), _report("mlx_features", "hello!")
    )
    assert report["schema_version"] == 2
    assert report["report_type"] == "feature_comparison"
    assert report["aggregate"]["compared_case_count"] == 4
    assert report["aggregate"]["configuration_validated"] is True
    assert report["cases"][0]["normalized_token_error_rate"] == 0.0
    json.dumps(report)


def test_comparison_rejects_mismatched_decode_policies() -> None:
    with pytest.raises(ValueError, match="hallucination_mitigation"):
        COMPARE.build_comparison(
            _report("source_features", "Hello", repair=False),
            _report("mlx_features", "Hello", repair=True),
        )


def test_unrelated_model_label_cannot_substitute_for_pinned_provenance() -> None:
    source = _report("source_features", "Hello")
    mlx = _report("mlx_features", "Hello")
    source["provenance"]["source_repo"] = "unrelated/model"

    with pytest.raises(ValueError, match="source_repo"):
        COMPARE.build_comparison(source, mlx)


@pytest.mark.parametrize("report_type", ["source_features", "mlx_features"])
def test_comparison_rejects_missing_provenance(report_type: str) -> None:
    source = _report("source_features", "Hello")
    mlx = _report("mlx_features", "Hello")
    (source if report_type == "source_features" else mlx).pop("provenance")

    with pytest.raises(TypeError, match="missing provenance"):
        COMPARE.build_comparison(source, mlx)


@pytest.mark.parametrize("report_name", ["source", "mlx"])
@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unexpected"])
def test_comparison_rejects_incomplete_or_duplicate_case_sets(
    report_name: str, mutation: str
) -> None:
    source = _report("source_features", "Hello")
    mlx = _report("mlx_features", "Hello")
    target = source if report_name == "source" else mlx
    if mutation == "missing":
        target["cases"].pop()
        match = "incomplete case set"
    elif mutation == "duplicate":
        target["cases"].append(dict(target["cases"][0]))
        match = "duplicate case_id"
    else:
        target["cases"][-1]["case_id"] = "surprise"
        target["cases"][-1]["feature"] = "surprise"
        match = "incomplete case set"

    with pytest.raises(ValueError, match=match):
        COMPARE.build_comparison(source, mlx)


def test_tensor_metrics_report_shape_mismatch_without_subtracting() -> None:
    result = PARITY.metrics(np.zeros((2, 3)), np.zeros((2, 4)))
    assert result["shape_equal"] is False
    assert result["reference_shape"] == [2, 3]
    assert result["candidate_shape"] == [2, 4]
    assert result["max_abs"] is None


def test_source_oracle_is_local_offline_and_provenance_checked() -> None:
    source = (ROOT / "scripts/capture_source_oracle.py").read_text()
    assert "local_files_only=True" in source
    assert "validate_upstream_snapshot(model_path)" in source
    assert "source_revision=np.asarray(UPSTREAM_REVISION)" in source
    assert "source_artifact_sha256=np.asarray" in source
    assert "--output must be outside the repository" in source


def test_source_feature_runner_forces_offline_environment() -> None:
    previous_hub = os.environ.pop("HF_HUB_OFFLINE", None)
    previous_transformers = os.environ.pop("TRANSFORMERS_OFFLINE", None)
    try:
        with SOURCE._offline_environment():
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        assert "HF_HUB_OFFLINE" not in os.environ
        assert "TRANSFORMERS_OFFLINE" not in os.environ
    finally:
        if previous_hub is not None:
            os.environ["HF_HUB_OFFLINE"] = previous_hub
        if previous_transformers is not None:
            os.environ["TRANSFORMERS_OFFLINE"] = previous_transformers


def test_source_feature_runner_rejects_remote_model_ids(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture")
    parser = SOURCE._parser()
    args = parser.parse_args(
        [
            "--model",
            "unrelated/model",
            "--short-audio",
            str(audio),
            "--continuation-audio",
            str(audio),
            "--hotword",
            "CrisperWhisper",
            "--verbatimize-transcript",
            "fixture",
            "--output",
            str(tmp_path / "report.json"),
        ]
    )

    with pytest.raises(SystemExit):
        SOURCE._validate_args(args, parser)


def test_mlx_feature_runner_rejects_model_file(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture")
    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"weights")
    parser = MLX._parser()
    args = parser.parse_args(
        [
            "--model",
            str(model_file),
            "--short-audio",
            str(audio),
            "--continuation-audio",
            str(audio),
            "--hotword",
            "CrisperWhisper",
            "--verbatimize-transcript",
            "fixture",
            "--output",
            str(tmp_path / "report.json"),
        ]
    )

    with pytest.raises(SystemExit):
        MLX._validate_args(args, parser)


def test_mlx_checkpoint_validation_rejects_tampered_copied_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    converted = model / "model.safetensors"
    converted.write_bytes(b"converted")
    artifact_hashes = {"model.safetensors": "source-weight"}
    for name in PROVENANCE.REQUIRED_METADATA_FILES:
        path = model / name
        path.write_text(f"pinned {name}")
        artifact_hashes[name] = PROVENANCE.sha256_file(path)
    monkeypatch.setattr(PROVENANCE, "UPSTREAM_ARTIFACT_SHA256", artifact_hashes)
    monkeypatch.setattr(PROVENANCE, "UPSTREAM_WEIGHT_SHA256", "source-weight")
    manifest = {
        "source_repo": PROVENANCE.UPSTREAM_REPO,
        "source_revision": PROVENANCE.UPSTREAM_REVISION,
        "source_sha256": "source-weight",
        "source_artifact_sha256": artifact_hashes,
        "output_sha256": PROVENANCE.sha256_file(converted),
    }
    (model / "WEIGHT_MAP.json").write_text(json.dumps(manifest))

    assert MLX._validate_converted_checkpoint(model)["converted_sha256"] == (
        PROVENANCE.sha256_file(converted)
    )
    (model / PROVENANCE.REQUIRED_METADATA_FILES[0]).write_text("tampered")
    with pytest.raises(ValueError, match="metadata checksum mismatch"):
        MLX._validate_converted_checkpoint(model)


@pytest.mark.parametrize("module", [SOURCE, MLX, COMPARE])
def test_every_script_carries_required_private_output_warning(module) -> None:
    assert "Nyra-licensed Outputs" in module.LICENSE_WARNING
    assert "private" in module.LICENSE_WARNING


def test_comparison_stdout_is_aggregate_only(tmp_path: Path, capsys) -> None:
    source = tmp_path / "source.json"
    mlx = tmp_path / "mlx.json"
    output = tmp_path / "comparison.json"
    source.write_text(json.dumps(_report("source_features", "secret source words")))
    mlx.write_text(json.dumps(_report("mlx_features", "secret candidate words")))

    COMPARE.main(["--source", str(source), "--mlx", str(mlx), "--output", str(output)])

    captured = capsys.readouterr()
    assert "secret" not in captured.out
    assert "compared_case_count" in captured.out
    assert "Nyra-licensed Outputs" in captured.err
    assert json.loads(output.read_text())["cases"][0]["case_id"] == "short"


@pytest.mark.parametrize("module", [SOURCE, MLX, COMPARE])
def test_output_path_is_required(module) -> None:
    actions = {action.dest: action for action in module._parser()._actions}
    assert actions["output"].required is True
