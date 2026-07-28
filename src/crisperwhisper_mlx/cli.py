"""Command-line interface for the public MLX facade."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict


def _alignment_head(value: str) -> tuple[int, int]:
    try:
        layer, head = value.split(":", 1)
        result = (int(layer), int(head))
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("alignment heads use LAYER:HEAD") from error
    if result[0] < 0 or result[1] < 0:
        raise argparse.ArgumentTypeError("alignment head indices must be non-negative")
    return result


def _speculative_k(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "speculative K must be 'auto' or a positive integer"
        ) from error
    if parsed < 1:
        raise argparse.ArgumentTypeError(
            "speculative K must be 'auto' or a positive integer"
        )
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe or Verbatimize audio with CrisperWhisper on MLX"
    )
    parser.add_argument("audio")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--draft-model")
    parser.add_argument("--draft-revision")
    parser.add_argument("--mode", choices=("verbatim", "intended"), default="verbatim")
    parser.add_argument("--verbatimize", metavar="TRANSCRIPT")
    parser.add_argument("--language", default="en")
    parser.add_argument("--hotword", action="append", default=[])
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--chunk-duration", type=float, default=30.0)
    parser.add_argument("--stride", type=float, default=26.0)
    parser.add_argument("--context-words", type=int, default=12)
    parser.add_argument("--drop-words", type=int, default=2)
    parser.add_argument(
        "--no-timestamp-aware-drop", dest="timestamp_aware_drop", action="store_false"
    )
    parser.add_argument("--word-timestamps", action="store_true")
    parser.add_argument("--alignment-head", action="append", type=_alignment_head)
    parser.add_argument("--suppress-token", action="append", type=int)
    parser.add_argument("--speculative", action="store_true")
    parser.add_argument("--speculative-k", type=_speculative_k, default="auto")
    parser.add_argument(
        "--no-hallucination-mitigation",
        dest="hallucination_mitigation",
        action="store_false",
    )
    parser.add_argument("--early-eot-recovery", action="store_true")
    parser.add_argument(
        "--no-early-eot-recovery", dest="early_eot_recovery", action="store_false"
    )
    parser.set_defaults(early_eot_recovery=True)
    parser.add_argument(
        "--longform-strategy", choices=("continuation",), default="continuation"
    )
    parser.add_argument("--sr", type=int, default=16_000)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    # Delay the MLX import so --help and pure CLI tests do not require Metal.
    from .model import CrisperWhisperMLX

    model = CrisperWhisperMLX(
        args.model,
        revision=args.revision,
        draft_model=args.draft_model,
        draft_revision=args.draft_revision,
        alignment_heads=args.alignment_head,
    )
    common = {
        "language": args.language,
        "max_new_tokens": args.max_new_tokens,
        "hallucination_mitigation": args.hallucination_mitigation,
        "word_timestamps": args.word_timestamps,
        "alignment_heads": args.alignment_head,
        "suppress_tokens": args.suppress_token,
        "sr": args.sr,
    }
    if args.verbatimize is not None:
        result = model.verbatimize(args.audio, args.verbatimize, **common)
    else:
        result = model.transcribe(
            args.audio,
            mode=args.mode,
            hotwords=args.hotword,
            chunk_duration=args.chunk_duration,
            stride=args.stride,
            context_words=args.context_words,
            drop_words=args.drop_words,
            timestamp_aware_drop=args.timestamp_aware_drop,
            speculative_decoding=args.speculative,
            speculative_k=args.speculative_k,
            early_eot_recovery=args.early_eot_recovery,
            longform_strategy=args.longform_strategy,
            **common,
        )
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
