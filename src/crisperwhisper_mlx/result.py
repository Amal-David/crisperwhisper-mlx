"""Transcription result dataclasses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WordTimestamp:
    """A single word with its start/end timestamps in seconds.

    Public results normally contain float timings. ``None`` permits internal
    alignment paths to retain a word that could not be placed on the audio
    timeline without inventing a timestamp.
    """

    word: str
    start: float | None
    end: float | None


@dataclass
class ChunkResult:
    """Per-chunk detail for longform transcription."""

    chunk_idx: int
    start_sec: float
    end_sec: float
    text: str
    context: str | None = None
    is_last: bool = False

    # Stitching metadata (for LCS strategies)
    stitch_lcs_length: int | None = None
    stitch_lcs_words: str | None = None


@dataclass
class TranscriptionResult:
    """Result of a CrisperWhisper transcription."""

    text: str
    language: str
    mode: str
    duration: float
    processing_time: float
    chunks: list[ChunkResult] | None = None
    words: list[WordTimestamp] | None = None
    tokens: list[int] | None = None
