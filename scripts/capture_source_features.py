"""Capture a private four-case report with upstream CrisperWhisper Transformers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from crisperwhisper_mlx.provenance import (
    UPSTREAM_ARTIFACT_SHA256,
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    UPSTREAM_WEIGHT_SHA256,
    sha256_file,
    validate_upstream_snapshot,
)

LICENSE_WARNING = (
    "WARNING: feature reports contain Nyra-licensed Outputs and must stay private; "
    "do not commit or publish them."
)
SCHEMA_VERSION = 2
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if not 1 <= parsed <= 512:
        raise argparse.ArgumentTypeError("value must be between 1 and 512")
    return parsed


def _existing_audio(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"audio file does not exist: {path}")
    return path.resolve()


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "__dict__"):
        return {
            key: _jsonable(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return value


@contextmanager
def _offline_environment() -> Iterator[None]:
    """Force every source-model load and decode to stay offline."""

    previous = {
        name: os.environ.get(name)
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    }
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_case(
    case_id: str,
    feature: str,
    audio: Path,
    operation: Callable[[], Any],
    options: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = operation()
    wall_seconds = time.perf_counter() - started
    payload = _jsonable(result)
    duration = float(payload.get("duration", payload.get("duration_seconds", 0.0)))
    processing = float(payload.get("processing_time", wall_seconds))
    return {
        "case_id": case_id,
        "feature": feature,
        "audio": str(audio),
        "audio_sha256": sha256_file(audio),
        "options": _jsonable(options),
        "result": {
            "text": str(payload.get("text", "")),
            "tokens": list(payload.get("tokens") or []),
            "words": list(payload.get("words") or []),
            "chunks": list(payload.get("chunks") or []),
            "warnings": [str(item.message) for item in caught],
            "duration_seconds": duration,
            "processing_seconds": processing,
            "wall_seconds": wall_seconds,
            "rtf": processing / duration if duration > 0 else None,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--short-audio", type=_existing_audio, required=True)
    parser.add_argument("--continuation-audio", type=_existing_audio, required=True)
    parser.add_argument("--hotword-audio", type=_existing_audio)
    parser.add_argument("--verbatimize-audio", type=_existing_audio)
    parser.add_argument("--hotword", action="append", required=True)
    parser.add_argument("--verbatimize-transcript", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("verbatim", "intended"), default="verbatim")
    parser.add_argument("--language", default="en")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument(
        "--word-timestamps", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--repair", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--max-new-tokens", type=_positive_int, default=256)
    parser.add_argument("--chunk-duration", type=float, default=30.0)
    parser.add_argument("--stride", type=float, default=26.0)
    parser.add_argument("--context-words", type=int, default=12)
    parser.add_argument("--drop-words", type=int, default=2)
    parser.add_argument(
        "--timestamp-aware-drop", action=argparse.BooleanOptionalAction, default=True
    )
    return parser


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    model_path = Path(args.model).expanduser()
    if not model_path.is_dir():
        parser.error("--model must be a local pinned checkpoint directory")
    if not args.verbatimize_transcript.strip():
        parser.error("--verbatimize-transcript cannot be empty")
    if not 0 < args.stride <= args.chunk_duration <= 30:
        parser.error("require 0 < --stride <= --chunk-duration <= 30")
    if not 0 <= args.context_words <= 128 or not 0 <= args.drop_words <= 32:
        parser.error("context words and drop words exceed bounded limits")
    if args.output.expanduser().resolve().is_relative_to(REPOSITORY_ROOT):
        parser.error("--output must be outside the repository")


def _device(requested: str) -> tuple[str, str]:
    import torch

    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable; use --device cpu")
    return requested, "float16" if requested == "mps" else "float32"


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    _validate_args(args, parser)
    print(LICENSE_WARNING, file=sys.stderr)

    device, compute_type = _device(args.device)
    model_path = Path(args.model).expanduser().resolve()
    try:
        artifact_sha256 = validate_upstream_snapshot(model_path)
    except (FileNotFoundError, ValueError) as error:
        parser.error(f"--model is not the pinned upstream snapshot: {error}")
    if artifact_sha256 != UPSTREAM_ARTIFACT_SHA256:
        parser.error("--model artifact manifest does not match the pinned snapshot")

    with _offline_environment():
        from crisperwhisper import CrisperWhisperModel

        model = CrisperWhisperModel(
            str(model_path),
            backend="transformers",
            device=device,
            compute_type=compute_type,
        )
        hotword_audio = args.hotword_audio or args.short_audio
        verbatimize_audio = args.verbatimize_audio or args.short_audio
        common = {
            "language": args.language,
            "word_timestamps": args.word_timestamps,
            "hallucination_mitigation": args.repair,
            "max_new_tokens": args.max_new_tokens,
        }
        transcribe_options = {
            **common,
            "mode": args.mode,
            "longform_strategy": "continuation",
            "chunk_duration": args.chunk_duration,
            "stride": args.stride,
            "context_words": args.context_words,
            "drop_words": args.drop_words,
            "timestamp_aware_drop": args.timestamp_aware_drop,
            "temperature_fallback": False,
        }
        cases = [
            _run_case(
                "short",
                "short",
                args.short_audio,
                lambda: model.transcribe(str(args.short_audio), **transcribe_options),
                transcribe_options,
            ),
            _run_case(
                "continuation",
                "continuation",
                args.continuation_audio,
                lambda: model.transcribe(
                    str(args.continuation_audio), **transcribe_options
                ),
                transcribe_options,
            ),
            _run_case(
                "hotword",
                "hotword",
                hotword_audio,
                lambda: model.transcribe(
                    str(hotword_audio), hotwords=args.hotword, **transcribe_options
                ),
                {**transcribe_options, "hotwords": args.hotword},
            ),
            _run_case(
                "verbatimize",
                "verbatimize",
                verbatimize_audio,
                lambda: model.verbatimize(
                    str(verbatimize_audio), args.verbatimize_transcript, **common
                ),
                {
                    **common,
                    "conditioned_transcript_provided": True,
                    "conditioned_transcript_sha256": hashlib.sha256(
                        args.verbatimize_transcript.encode()
                    ).hexdigest(),
                },
            ),
        ]
    report = {
        "schema_version": SCHEMA_VERSION,
        "report_type": "source_features",
        "license_notice": LICENSE_WARNING,
        "provenance": {
            "source_repo": UPSTREAM_REPO,
            "source_revision": UPSTREAM_REVISION,
            "source_weight_sha256": UPSTREAM_WEIGHT_SHA256,
            "source_artifact_sha256": artifact_sha256,
        },
        "runner": {
            "model": str(model_path),
            "backend": "transformers",
            "device": device,
            "compute_type": compute_type,
            "repair_default_disabled_for_known_ct2_import_defect": not args.repair,
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"case_count": len(cases), "report_type": report["report_type"]}))


if __name__ == "__main__":
    main()
