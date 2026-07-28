"""Compare private source and MLX feature reports without printing transcripts."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import unicodedata
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from typing import Any

from crisperwhisper_mlx.provenance import (
    REQUIRED_METADATA_FILES,
    UPSTREAM_ARTIFACT_SHA256,
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    UPSTREAM_WEIGHT_SHA256,
)

LICENSE_WARNING = (
    "WARNING: feature reports contain Nyra-licensed Outputs and must stay private; "
    "do not commit or publish them."
)
SCHEMA_VERSION = 2
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CASE_IDS = ("short", "continuation", "hotword", "verbatimize")
COMMON_OPTION_KEYS = (
    "language",
    "max_new_tokens",
    "hallucination_mitigation",
    "word_timestamps",
)
TRANSCRIPTION_OPTION_KEYS = (
    "mode",
    "longform_strategy",
    "chunk_duration",
    "stride",
    "context_words",
    "drop_words",
    "timestamp_aware_drop",
    "temperature_fallback",
)


def normalize_text(text: str) -> str:
    """Return a punctuation-insensitive, Unicode-stable comparison string."""

    normalized = unicodedata.normalize("NFKC", text).casefold()
    characters: list[str] = []
    for character in normalized:
        category = unicodedata.category(character)
        if character.isalnum() or character in {"'", "’"}:
            characters.append("'" if character == "’" else character)
        elif category.startswith(("P", "S", "Z")) or character.isspace():
            characters.append(" ")
    return " ".join("".join(characters).split())


def normalized_tokens(text: str) -> list[str]:
    return normalize_text(text).split()


def _edit_distance(reference: Sequence[str], candidate: Sequence[str]) -> int:
    previous = list(range(len(candidate) + 1))
    for row, reference_token in enumerate(reference, start=1):
        current = [row]
        for column, candidate_token in enumerate(candidate, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (reference_token != candidate_token),
                )
            )
        previous = current
    return previous[-1]


def token_error_rate(reference: Sequence[str], candidate: Sequence[str]) -> float:
    if not reference:
        return 0.0 if not candidate else 1.0
    return _edit_distance(reference, candidate) / len(reference)


def align_words(
    reference_words: Sequence[dict[str, Any]],
    candidate_words: Sequence[dict[str, Any]],
) -> list[tuple[int, int]]:
    """Align exact normalized words in deterministic SequenceMatcher blocks."""

    reference = [normalize_text(str(word.get("word", ""))) for word in reference_words]
    candidate = [normalize_text(str(word.get("word", ""))) for word in candidate_words]
    matcher = SequenceMatcher(a=reference, b=candidate, autojunk=False)
    return [
        (block.a + offset, block.b + offset)
        for block in matcher.get_matching_blocks()
        for offset in range(block.size)
    ]


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, math.ceil(percentile * len(ordered)) - 1)
    return float(ordered[rank])


def aligned_boundary_deltas(
    reference_words: Sequence[dict[str, Any]],
    candidate_words: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    deltas: list[float] = []
    aligned = 0
    for reference_index, candidate_index in align_words(
        reference_words, candidate_words
    ):
        reference = reference_words[reference_index]
        candidate = candidate_words[candidate_index]
        pair: list[float] = []
        for key in ("start", "end"):
            left = reference.get(key)
            right = candidate.get(key)
            if left is not None and right is not None:
                pair.append(abs(float(left) - float(right)))
        if pair:
            aligned += 1
            deltas.extend(pair)
    return {
        "aligned_word_count": aligned,
        "boundary_count": len(deltas),
        "median_seconds": statistics.median(deltas) if deltas else None,
        "p95_seconds": _percentile(deltas, 0.95),
        "max_seconds": max(deltas, default=None),
    }


def timing_monotonicity(words: Sequence[dict[str, Any]]) -> dict[str, Any]:
    violations = 0
    missing = 0
    previous_start: float | None = None
    previous_end: float | None = None
    for word in words:
        start = word.get("start")
        end = word.get("end")
        if start is None or end is None:
            missing += 1
            continue
        start_value = float(start)
        end_value = float(end)
        if start_value > end_value:
            violations += 1
        if previous_start is not None and start_value < previous_start:
            violations += 1
        if previous_end is not None and end_value < previous_end:
            violations += 1
        previous_start = start_value
        previous_end = end_value
    return {
        "monotonic": violations == 0,
        "violation_count": violations,
        "missing_timing_count": missing,
    }


def _chunk_tokens(chunk: dict[str, Any]) -> list[str]:
    return normalized_tokens(str(chunk.get("text", "")))


def seam_diagnostics(
    chunks: Sequence[dict[str, Any]],
    *,
    reference_tokens: Sequence[str] = (),
    candidate_tokens: Sequence[str] = (),
    maximum_run: int = 12,
) -> dict[str, Any]:
    """Describe overlap duplication and candidate omissions without raw text."""

    duplicate_lengths: list[int] = []
    for left, right in pairwise(chunks):
        left_tokens = _chunk_tokens(left)
        right_tokens = _chunk_tokens(right)
        maximum = min(maximum_run, len(left_tokens), len(right_tokens))
        duplicate_lengths.append(
            max(
                (
                    length
                    for length in range(1, maximum + 1)
                    if left_tokens[-length:] == right_tokens[:length]
                ),
                default=0,
            )
        )

    missing_lengths: list[int] = []
    if reference_tokens or candidate_tokens:
        matcher = SequenceMatcher(
            a=list(reference_tokens), b=list(candidate_tokens), autojunk=False
        )
        missing_lengths = [
            reference_end - reference_start
            for tag, reference_start, reference_end, _, _ in matcher.get_opcodes()
            if tag in {"delete", "replace"} and reference_end > reference_start
        ]
    return {
        "seam_count": max(0, len(chunks) - 1),
        "duplicate_seam_count": sum(length > 0 for length in duplicate_lengths),
        "max_duplicate_run": max(duplicate_lengths, default=0),
        "missing_run_count": len(missing_lengths),
        "max_missing_run": max(missing_lengths, default=0),
    }


def compare_case(source: dict[str, Any], mlx: dict[str, Any]) -> dict[str, Any]:
    source_result = source.get("result", {})
    mlx_result = mlx.get("result", {})
    source_text = str(source_result.get("text", ""))
    mlx_text = str(mlx_result.get("text", ""))
    source_tokens = normalized_tokens(source_text)
    mlx_tokens = normalized_tokens(mlx_text)
    source_words = list(source_result.get("words") or [])
    mlx_words = list(mlx_result.get("words") or [])
    return {
        "case_id": source.get("case_id"),
        "feature": source.get("feature"),
        "exact_text": source_text == mlx_text,
        "normalized_token_error_rate": token_error_rate(source_tokens, mlx_tokens),
        "normalized_sequence_similarity": SequenceMatcher(
            a=source_tokens, b=mlx_tokens, autojunk=False
        ).ratio(),
        "word_sequence_identity": [
            normalize_text(str(word.get("word", ""))) for word in source_words
        ]
        == [normalize_text(str(word.get("word", ""))) for word in mlx_words],
        "source_monotonicity": timing_monotonicity(source_words),
        "mlx_monotonicity": timing_monotonicity(mlx_words),
        "seams": seam_diagnostics(
            list(mlx_result.get("chunks") or []),
            reference_tokens=source_tokens,
            candidate_tokens=mlx_tokens,
        ),
        "aligned_boundaries": aligned_boundary_deltas(source_words, mlx_words),
    }


def validate_case_contract(source: dict[str, Any], mlx: dict[str, Any]) -> None:
    """Reject comparisons whose fixtures or decode policies are not matched."""

    case_id = str(source.get("case_id"))
    if case_id != str(mlx.get("case_id")) or source.get("feature") != mlx.get(
        "feature"
    ):
        raise ValueError("source and MLX cases have mismatched identities")
    source_audio = source.get("audio_sha256")
    mlx_audio = mlx.get("audio_sha256")
    if not source_audio or source_audio != mlx_audio:
        raise ValueError(f"case {case_id!r} does not use the same audio bytes")

    source_options = source.get("options")
    mlx_options = mlx.get("options")
    if not isinstance(source_options, dict) or not isinstance(mlx_options, dict):
        raise TypeError(f"case {case_id!r} is missing structured options")
    keys = list(COMMON_OPTION_KEYS)
    if source.get("feature") == "verbatimize":
        keys.extend(
            ("conditioned_transcript_provided", "conditioned_transcript_sha256")
        )
    else:
        keys.extend(TRANSCRIPTION_OPTION_KEYS)
        if source.get("feature") == "hotword":
            keys.append("hotwords")
    for key in keys:
        if key not in source_options or key not in mlx_options:
            raise ValueError(f"case {case_id!r} is missing comparable option {key!r}")
        if source_options[key] != mlx_options[key]:
            raise ValueError(
                f"case {case_id!r} has mismatched option {key!r}: "
                f"source={source_options[key]!r}, mlx={mlx_options[key]!r}"
            )


def _case_map(report: dict[str, Any], report_name: str) -> dict[str, dict[str, Any]]:
    cases = report.get("cases")
    if not isinstance(cases, list):
        raise TypeError(f"{report_name} report is missing a cases list")
    result: dict[str, dict[str, Any]] = {}
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("case_id"), str):
            raise TypeError(f"{report_name} report has a case without a string case_id")
        case_id = case["case_id"]
        if case_id in result:
            raise ValueError(f"{report_name} report has duplicate case_id {case_id!r}")
        if case.get("feature") != case_id:
            raise ValueError(
                f"{report_name} case {case_id!r} has unexpected feature identity"
            )
        result[case_id] = case
    actual = set(result)
    expected = set(EXPECTED_CASE_IDS)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"{report_name} report has incomplete case set; "
            f"missing={missing}, unexpected={unexpected}"
        )
    return result


def _require_sha256(value: Any, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"MLX report has invalid {field}")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"MLX report has invalid {field}") from error


def _validate_provenance(
    source_report: dict[str, Any], mlx_report: dict[str, Any]
) -> None:
    expected = {
        "source_repo": UPSTREAM_REPO,
        "source_revision": UPSTREAM_REVISION,
        "source_weight_sha256": UPSTREAM_WEIGHT_SHA256,
        "source_artifact_sha256": UPSTREAM_ARTIFACT_SHA256,
    }
    for report_name, report in (("source", source_report), ("MLX", mlx_report)):
        provenance = report.get("provenance")
        if not isinstance(provenance, dict):
            raise TypeError(f"{report_name} report is missing provenance")
        for key, value in expected.items():
            if provenance.get(key) != value:
                raise ValueError(
                    f"{report_name} report has unexpected or missing provenance {key}"
                )

    mlx_provenance = mlx_report["provenance"]
    expected_metadata = {
        name: UPSTREAM_ARTIFACT_SHA256[name] for name in REQUIRED_METADATA_FILES
    }
    if mlx_provenance.get("copied_metadata_sha256") != expected_metadata:
        raise ValueError(
            "MLX report has incomplete or incorrect copied metadata hashes"
        )
    _require_sha256(mlx_provenance.get("converted_sha256"), "converted_sha256")
    _require_sha256(mlx_provenance.get("weight_map_sha256"), "weight_map_sha256")


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def build_comparison(
    source_report: dict[str, Any], mlx_report: dict[str, Any]
) -> dict[str, Any]:
    if source_report.get("report_type") != "source_features":
        raise ValueError("expected a source_features report")
    if mlx_report.get("report_type") != "mlx_features":
        raise ValueError("expected an mlx_features report")
    if source_report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"expected source schema_version {SCHEMA_VERSION}")
    if mlx_report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"expected MLX schema_version {SCHEMA_VERSION}")
    _validate_provenance(source_report, mlx_report)
    source_cases = _case_map(source_report, "source")
    mlx_cases = _case_map(mlx_report, "MLX")
    for case_id in EXPECTED_CASE_IDS:
        validate_case_contract(source_cases[case_id], mlx_cases[case_id])
    cases = [
        compare_case(source_cases[case_id], mlx_cases[case_id])
        for case_id in EXPECTED_CASE_IDS
    ]
    aggregate = {
        "compared_case_count": len(cases),
        "missing_source_case_count": 0,
        "missing_mlx_case_count": 0,
        "configuration_validated": True,
        "exact_text_case_count": sum(case["exact_text"] for case in cases),
        "word_sequence_identity_case_count": sum(
            case["word_sequence_identity"] for case in cases
        ),
        "mean_normalized_token_error_rate": _mean(
            case["normalized_token_error_rate"] for case in cases
        ),
        "mean_normalized_sequence_similarity": _mean(
            case["normalized_sequence_similarity"] for case in cases
        ),
        "mlx_nonmonotonic_case_count": sum(
            not case["mlx_monotonicity"]["monotonic"] for case in cases
        ),
        "duplicate_seam_count": sum(
            case["seams"]["duplicate_seam_count"] for case in cases
        ),
        "missing_run_count": sum(case["seams"]["missing_run_count"] for case in cases),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "report_type": "feature_comparison",
        "license_notice": LICENSE_WARNING,
        "aggregate": aggregate,
        "unmatched_cases": {
            "missing_source": [],
            "missing_mlx": [],
        },
        "cases": cases,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mlx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.output.expanduser().resolve().is_relative_to(REPOSITORY_ROOT):
        _parser().error("--output must be outside the repository")
    print(LICENSE_WARNING, file=sys.stderr)
    source = json.loads(args.source.read_text())
    mlx = json.loads(args.mlx.read_text())
    report = build_comparison(source, mlx)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    main()
