"""Run a bounded four-case feature evaluation through the local MLX facade."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from crisperwhisper_mlx.provenance import (
    sha256_file,
    validate_converted_checkpoint,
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


def _speculative_k(value: str) -> int | str:
    if value == "auto":
        return value
    return _positive_int(value)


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
    return value


def _memory_functions() -> tuple[Callable[[], None] | None, Callable[[], int] | None]:
    try:
        import mlx.core as mx
    except ImportError:
        return None, None
    reset = getattr(mx, "reset_peak_memory", None)
    get = getattr(mx, "get_peak_memory", None)
    return reset if callable(reset) else None, get if callable(get) else None


def _run_case(
    case_id: str,
    feature: str,
    audio: Path,
    operation: Callable[[], Any],
    options: dict[str, Any],
) -> dict[str, Any]:
    reset_peak, get_peak = _memory_functions()
    if reset_peak is not None:
        reset_peak()
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = operation()
    wall_seconds = time.perf_counter() - started
    payload = _jsonable(result)
    duration = float(payload.get("duration", 0.0))
    processing = float(payload.get("processing_time", wall_seconds))
    peak_memory = int(get_peak()) if get_peak is not None else None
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
            "peak_mlx_memory_bytes": peak_memory,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--draft-model")
    parser.add_argument("--draft-revision")
    parser.add_argument("--short-audio", type=_existing_audio, required=True)
    parser.add_argument("--continuation-audio", type=_existing_audio, required=True)
    parser.add_argument("--hotword-audio", type=_existing_audio)
    parser.add_argument("--verbatimize-audio", type=_existing_audio)
    parser.add_argument("--hotword", action="append", required=True)
    parser.add_argument("--verbatimize-transcript", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("verbatim", "intended"), default="verbatim")
    parser.add_argument("--language", default="en")
    parser.add_argument(
        "--word-timestamps", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--repair", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--speculative", action="store_true")
    parser.add_argument("--speculative-k", type=_speculative_k, default="auto")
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
        parser.error("--model must be a local converted MLX checkpoint")
    if args.draft_model and not Path(args.draft_model).expanduser().is_dir():
        parser.error("--draft-model must be a local converted MLX checkpoint")
    if not 0 < args.stride <= args.chunk_duration <= 30:
        parser.error("require 0 < --stride <= --chunk-duration <= 30")
    if not 0 <= args.context_words <= 128 or not 0 <= args.drop_words <= 32:
        parser.error("context words and drop words exceed bounded limits")
    if args.draft_model and not args.speculative:
        parser.error("--draft-model requires --speculative")
    if not args.verbatimize_transcript.strip():
        parser.error("--verbatimize-transcript cannot be empty")
    if args.output.expanduser().resolve().is_relative_to(REPOSITORY_ROOT):
        parser.error("--output must be outside the repository")


def _validate_converted_checkpoint(model_path: Path) -> dict[str, Any]:
    return validate_converted_checkpoint(model_path)


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    _validate_args(args, parser)
    print(LICENSE_WARNING, file=sys.stderr)

    from crisperwhisper_mlx import CrisperWhisperMLX

    model_path = Path(args.model).expanduser().resolve()
    try:
        provenance = _validate_converted_checkpoint(model_path)
        draft_provenance = (
            _validate_converted_checkpoint(
                Path(args.draft_model).expanduser().resolve()
            )
            if args.draft_model
            else None
        )
    except ValueError as error:
        parser.error(str(error))
    model = CrisperWhisperMLX(
        model_path,
        revision=args.revision,
        draft_model=(
            Path(args.draft_model).expanduser().resolve() if args.draft_model else None
        ),
        draft_revision=args.draft_revision,
    )
    hotword_audio = args.hotword_audio or args.short_audio
    verbatimize_audio = args.verbatimize_audio or args.short_audio
    common = {
        "language": args.language,
        "max_new_tokens": args.max_new_tokens,
        "hallucination_mitigation": args.repair,
        "word_timestamps": args.word_timestamps,
    }
    transcript_options = {
        **common,
        "mode": args.mode,
        "chunk_duration": args.chunk_duration,
        "stride": args.stride,
        "context_words": args.context_words,
        "drop_words": args.drop_words,
        "timestamp_aware_drop": args.timestamp_aware_drop,
        "temperature_fallback": False,
        "longform_strategy": "continuation",
        "speculative_decoding": "strict" if args.speculative else False,
        "speculative_k": args.speculative_k,
    }
    cases = [
        _run_case(
            "short",
            "short",
            args.short_audio,
            lambda: model.transcribe(args.short_audio, **transcript_options),
            transcript_options,
        ),
        _run_case(
            "continuation",
            "continuation",
            args.continuation_audio,
            lambda: model.transcribe(args.continuation_audio, **transcript_options),
            transcript_options,
        ),
        _run_case(
            "hotword",
            "hotword",
            hotword_audio,
            lambda: model.transcribe(
                hotword_audio, hotwords=args.hotword, **transcript_options
            ),
            {**transcript_options, "hotwords": args.hotword},
        ),
        _run_case(
            "verbatimize",
            "verbatimize",
            verbatimize_audio,
            lambda: model.verbatimize(
                verbatimize_audio, args.verbatimize_transcript, **common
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
        "report_type": "mlx_features",
        "license_notice": LICENSE_WARNING,
        "provenance": provenance,
        "runner": {
            "model": str(model_path),
            "draft_model": (
                str(Path(args.draft_model).expanduser().resolve())
                if args.draft_model
                else None
            ),
            "draft_provenance": draft_provenance,
            "strict_speculative": args.speculative,
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"case_count": len(cases), "report_type": report["report_type"]}))


if __name__ == "__main__":
    main()
