from __future__ import annotations

import argparse
import json

from .model import CrisperWhisperMLX


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe up to 30 seconds with CrisperWhisper on MLX")
    parser.add_argument("audio")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--mode", choices=("verbatim", "intended"), default="verbatim")
    parser.add_argument("--language", default="en")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    model = CrisperWhisperMLX(args.model, revision=args.revision)
    result = model.transcribe(
        args.audio,
        mode=args.mode,
        language=args.language,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

