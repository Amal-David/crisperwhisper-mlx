from __future__ import annotations

from dataclasses import MISSING, fields

from crisperwhisper_mlx.result import (
    ChunkResult,
    TranscriptionResult,
    WordTimestamp,
)


def test_word_timestamp_preserves_unplaceable_alignment_entries() -> None:
    placed = WordTimestamp(word="hello", start=1.25, end=1.7)
    unplaceable = WordTimestamp(word="[noise]", start=None, end=None)

    assert [field.name for field in fields(WordTimestamp)] == ["word", "start", "end"]
    assert (placed.word, placed.start, placed.end) == ("hello", 1.25, 1.7)
    assert (unplaceable.word, unplaceable.start, unplaceable.end) == (
        "[noise]",
        None,
        None,
    )


def test_chunk_result_matches_upstream_fields_and_defaults() -> None:
    chunk = ChunkResult(
        chunk_idx=2,
        start_sec=30.0,
        end_sec=60.0,
        text="second chunk",
    )

    assert [field.name for field in fields(ChunkResult)] == [
        "chunk_idx",
        "start_sec",
        "end_sec",
        "text",
        "context",
        "is_last",
        "stitch_lcs_length",
        "stitch_lcs_words",
    ]
    assert chunk.context is None
    assert chunk.is_last is False
    assert chunk.stitch_lcs_length is None
    assert chunk.stitch_lcs_words is None


def test_transcription_result_separates_audio_duration_from_processing_time() -> None:
    result = TranscriptionResult(
        text="hello world",
        language="en",
        mode="verbatim",
        duration=12.5,
        processing_time=0.75,
    )

    assert result.duration == 12.5
    assert result.processing_time == 0.75
    assert result.duration != result.processing_time
    assert result.chunks is None
    assert result.words is None
    assert result.tokens is None


def test_transcription_result_keeps_optional_mlx_token_ids() -> None:
    words = [WordTimestamp("hello", 0.1, 0.4)]
    chunks = [ChunkResult(0, 0.0, 1.0, "hello", is_last=True)]
    result = TranscriptionResult(
        text="hello",
        language="en",
        mode="intended",
        duration=1.0,
        processing_time=0.2,
        chunks=chunks,
        words=words,
        tokens=[101, 202],
    )

    assert result.chunks is chunks
    assert result.words is words
    assert result.tokens == [101, 202]


def test_transcription_result_source_fields_remain_required() -> None:
    result_fields = {field.name: field for field in fields(TranscriptionResult)}

    assert list(result_fields) == [
        "text",
        "language",
        "mode",
        "duration",
        "processing_time",
        "chunks",
        "words",
        "tokens",
    ]
    for name in ("text", "language", "mode", "duration", "processing_time"):
        assert result_fields[name].default is MISSING
        assert result_fields[name].default_factory is MISSING

    for name in ("chunks", "words", "tokens"):
        assert result_fields[name].default is None
