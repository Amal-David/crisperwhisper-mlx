"""Pure continuation-style longform transcription helpers.

This module intentionally contains no decoder or MLX coupling.  It preserves
the source CrisperWhisper chunk geometry and continuation seam rules so a
backend can use the same behavior around its own per-chunk decode operation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .result import WordTimestamp

SAMPLE_RATE = 16_000


def _positive_finite(value: float, *, field_name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field_name} must be a positive finite number")


def _non_negative_finite(value: float, *, field_name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative finite number")


def _integer(value: int, *, field_name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{field_name} must be a {qualifier} integer")


@dataclass(frozen=True)
class EarlyEotConfig:
    """Source defaults for guarded early-EOT recovery.

    Recovery itself belongs to the decoder backend; keeping the validated
    values here lets longform callers carry a source-compatible configuration
    without coupling these helpers to a model implementation.
    """

    enabled: bool = True
    stop_prob_threshold: float = 0.7
    confident_prob: float = 0.9
    tail_min_final: float = 2.0
    tail_min_nonfinal: float = 4.0

    def __post_init__(self) -> None:
        if not 0.0 < self.stop_prob_threshold <= 1.0:
            raise ValueError("stop_prob_threshold must be in (0, 1]")
        if not 0.0 < self.confident_prob <= 1.0:
            raise ValueError("confident_prob must be in (0, 1]")
        if self.confident_prob < self.stop_prob_threshold:
            raise ValueError(
                "confident_prob must be greater than or equal to stop_prob_threshold"
            )
        _non_negative_finite(self.tail_min_final, field_name="tail_min_final")
        _non_negative_finite(self.tail_min_nonfinal, field_name="tail_min_nonfinal")


@dataclass(frozen=True)
class LongformConfig:
    """Configuration for source-faithful continuation chunking.

    The default 30-second window advances by 26 seconds, leaving four seconds
    of overlap.  Twelve confirmed words are supplied to the next chunk and at
    most two overlap words are withheld from each non-final chunk.
    """

    chunk_duration: float = 30.0
    stride: float = 26.0
    context_words: int = 12
    drop_words: int = 2
    max_new_tokens: int = 256
    timestamp_aware_drop: bool = True
    temperature_fallback: bool = True
    early_eot: EarlyEotConfig = field(default_factory=EarlyEotConfig)

    def __post_init__(self) -> None:
        _positive_finite(self.chunk_duration, field_name="chunk_duration")
        if self.chunk_duration > 30.0:
            raise ValueError("chunk_duration must be at most 30 seconds")
        if self.chunk_samples < 1:
            raise ValueError("chunk_duration must span at least one sample")
        _positive_finite(self.stride, field_name="stride")
        if self.stride > self.chunk_duration:
            raise ValueError("stride must not exceed chunk_duration")
        if self.stride_samples < 1:
            raise ValueError("stride must span at least one sample")
        _integer(self.context_words, field_name="context_words", minimum=0)
        _integer(self.drop_words, field_name="drop_words", minimum=0)
        _integer(self.max_new_tokens, field_name="max_new_tokens", minimum=1)
        if not isinstance(self.early_eot, EarlyEotConfig):
            raise TypeError("early_eot must be an EarlyEotConfig")

    @property
    def chunk_samples(self) -> int:
        """Encoder window size using the source's truncating conversion."""

        return int(self.chunk_duration * SAMPLE_RATE)

    @property
    def stride_samples(self) -> int:
        """Window advance using the source's truncating conversion."""

        return int(self.stride * SAMPLE_RATE)

    @property
    def overlap(self) -> float:
        return self.chunk_duration - self.stride


@dataclass(frozen=True)
class ChunkSlice:
    """One deterministic half-open audio slice, expressed in samples."""

    index: int
    start_sample: int
    end_sample: int
    is_last: bool
    start_sec: float
    end_sec: float

    @property
    def duration_samples(self) -> int:
        return self.end_sample - self.start_sample


def is_longform(total_samples: int, config: LongformConfig | None = None) -> bool:
    """Return whether audio exceeds one encoder window.

    Source behavior activates longform only when duration is strictly greater
    than the configured window; exactly 30 seconds remains short-form.
    """

    _integer(total_samples, field_name="total_samples", minimum=0)
    active_config = config or LongformConfig()
    return total_samples > active_config.chunk_samples


def chunk_slices(
    total_samples: int,
    config: LongformConfig | None = None,
) -> list[ChunkSlice]:
    """Plan overlapping, half-open slices using the source's exact loop.

    A non-empty plan is returned even for empty audio, matching ``make_chunks``
    in the source package.  Each next window starts exactly one stride later;
    the loop stops only when a window reaches the end of the input.
    """

    _integer(total_samples, field_name="total_samples", minimum=0)
    active_config = config or LongformConfig()
    chunk_samples = active_config.chunk_samples
    stride_samples = active_config.stride_samples

    if total_samples <= chunk_samples:
        return [
            ChunkSlice(
                index=0,
                start_sample=0,
                end_sample=total_samples,
                is_last=True,
                start_sec=0.0,
                end_sec=round(total_samples / SAMPLE_RATE, 2),
            )
        ]

    bounds: list[tuple[int, int]] = []
    start = 0
    while start < total_samples:
        end = min(start + chunk_samples, total_samples)
        bounds.append((start, end))
        if end >= total_samples:
            break
        start += stride_samples

    slices: list[ChunkSlice] = []
    for index, (start, end) in enumerate(bounds):
        start_sec = index * active_config.stride
        slices.append(
            ChunkSlice(
                index=index,
                start_sample=start,
                end_sample=end,
                is_last=index == len(bounds) - 1,
                start_sec=round(start_sec, 2),
                end_sec=round(
                    start_sec + (end - start) / SAMPLE_RATE,
                    2,
                ),
            )
        )
    return slices


def make_chunks(
    audio: np.ndarray,
    config: LongformConfig | None = None,
) -> list[np.ndarray]:
    """Return source-faithful 16 kHz chunk views of mono audio."""

    waveform = np.asarray(audio)
    if waveform.ndim != 1:
        raise ValueError("audio must be mono")
    return [
        waveform[chunk.start_sample : chunk.end_sample]
        for chunk in chunk_slices(len(waveform), config)
    ]


def fixed_drop_index(word_count: int, *, drop_words: int, is_last: bool) -> int:
    """Return the confirmed prefix length for untimed single-mode decoding.

    The executed source path keeps a short non-final result intact when it has
    no more than ``drop_words`` words; otherwise it drops exactly that many.
    This differs from the timed path's no-placeable-timestamps fallback, which
    uses ``max(word_count - drop_words, 0)`` and can therefore keep zero words.
    """

    _integer(word_count, field_name="word_count", minimum=0)
    _integer(drop_words, field_name="drop_words", minimum=0)
    if is_last or word_count <= drop_words:
        return word_count
    return word_count - drop_words


def overlap_drop_index(
    word_timestamps: Sequence[WordTimestamp],
    *,
    stride_sec: float,
    drop_words: int,
    timestamp_aware_drop: bool,
    is_last: bool,
) -> int:
    """Return the confirmed prefix length for a timed chunk.

    On a final chunk all words are kept.  Without usable timestamps this falls
    back to fixed-count dropping.  With timestamps, only trailing words whose
    start lies in the next window (``start >= stride_sec``) are eligible, with
    ``drop_words`` remaining a cap rather than a target.
    """

    _non_negative_finite(stride_sec, field_name="stride_sec")
    _integer(drop_words, field_name="drop_words", minimum=0)
    word_count = len(word_timestamps)
    if is_last:
        return word_count

    # Preserve the timed source path exactly.  Its fixed-count branch differs
    # from the untimed single-mode decode for outputs no longer than the drop.
    legacy = max(word_count - drop_words, 0)
    if not timestamp_aware_drop:
        return legacy

    if not any(timestamp.start is not None for timestamp in word_timestamps):
        return legacy

    first_overlap = word_count
    for index, timestamp in enumerate(word_timestamps):
        if timestamp.start is not None and float(timestamp.start) >= stride_sec:
            first_overlap = index
            break
    return max(legacy, first_overlap)


def select_confirmed_words(
    words: Sequence[str],
    *,
    config: LongformConfig | None = None,
    is_last: bool,
    word_timestamps: Sequence[WordTimestamp] | None = None,
) -> tuple[str, ...]:
    """Select the confirmed word prefix to append to the transcript."""

    active_config = config or LongformConfig()
    if word_timestamps is not None and len(word_timestamps) != len(words):
        raise ValueError("word_timestamps must be 1-to-1 with words")

    if word_timestamps is not None:
        keep = overlap_drop_index(
            word_timestamps,
            stride_sec=active_config.stride,
            drop_words=active_config.drop_words,
            timestamp_aware_drop=active_config.timestamp_aware_drop,
            is_last=is_last,
        )
    else:
        keep = fixed_drop_index(
            len(words), drop_words=active_config.drop_words, is_last=is_last
        )
    return tuple(words[:keep])


def select_context_words(
    confirmed_words: Sequence[str],
    context_words: int = 12,
) -> tuple[str, ...]:
    """Return only the last confirmed words used by the next prompt."""

    _integer(context_words, field_name="context_words", minimum=0)
    if context_words == 0:
        return ()
    return tuple(confirmed_words[-context_words:])


def context_text(
    confirmed_words: Sequence[str],
    context_words: int = 12,
) -> str | None:
    """Build the plain continuation text placed inside ``<ctx>`` markers."""

    selected = select_context_words(confirmed_words, context_words)
    return " ".join(selected) if selected else None


def offset_word_timestamps(
    words: Sequence[WordTimestamp],
    offset_seconds: float,
) -> list[WordTimestamp]:
    """Lift placeable chunk-local timings into global audio coordinates.

    Unplaceable placeholders are omitted, matching the source result path, and
    global times are rounded to three decimals.
    """

    _non_negative_finite(offset_seconds, field_name="offset_seconds")
    return [
        WordTimestamp(
            word=timestamp.word,
            start=round(float(timestamp.start) + offset_seconds, 3),
            end=round(float(timestamp.end) + offset_seconds, 3),
        )
        for timestamp in words
        if timestamp.start is not None and timestamp.end is not None
    ]


def monotonize_word_timestamps(
    words: Sequence[WordTimestamp],
) -> list[WordTimestamp]:
    """Return a copy whose seams never move backward in time.

    When a word starts before its predecessor ends, its start is clamped to the
    prior end and its own end is extended to at least that point.  This is the
    source seam rule, expressed non-mutatively for safe composition.
    """

    result = list(words)
    for index, timestamp in enumerate(result):
        if timestamp.start is None or timestamp.end is None:
            raise ValueError("monotonization requires placeable word timestamps")
        if index == 0:
            continue
        previous_end = result[index - 1].end
        assert previous_end is not None
        if timestamp.start < previous_end:
            result[index] = WordTimestamp(
                word=timestamp.word,
                start=previous_end,
                end=max(previous_end, timestamp.end),
            )
    return result
