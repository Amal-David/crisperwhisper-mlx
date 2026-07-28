"""CrisperWhisper 2.0 inference on Apple Silicon with MLX."""

from __future__ import annotations

from typing import Any

from .longform import EarlyEotConfig, LongformConfig
from .result import ChunkResult, TranscriptionResult, WordTimestamp

__all__ = [
    "ChunkResult",
    "CrisperWhisperMLX",
    "CrisperWhisperModel",
    "EarlyEotConfig",
    "LongformConfig",
    "TranscriptionResult",
    "WordTimestamp",
]
__version__ = "0.2.0"


def __getattr__(name: str) -> Any:
    if name in {"CrisperWhisperMLX", "CrisperWhisperModel"}:
        from .model import CrisperWhisperMLX

        return CrisperWhisperMLX
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
