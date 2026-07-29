"""NumPy word alignment for CrisperWhisper cross-attention.

The model-specific work of selecting alignment heads and averaging their
post-softmax attention happens in the decoder.  This module consumes that
backend-neutral ``[generated_tokens, encoder_frames]`` matrix and aligns the
decoded token pieces without importing MLX, Torch, or CTranslate2.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Literal

import numpy as np

from .result import WordTimestamp

FRAME_DURATION_S = 0.02
SPACE_TOKEN_ID = 220


_PROMPT_TAG_PREFIXES = ("[verbatim_", "[intended_")
_PROMPT_MARKERS = {
    "<ctx>",
    "<ectx>",
    "<htx>",
    "<ehtx>",
    "<vtx>",
    "<evtx>",
    "<sot>",
    "<eot>",
}


def _is_special_token(piece: str) -> bool:
    return (
        (piece.startswith("<|") and piece.endswith("|>"))
        or piece.startswith(_PROMPT_TAG_PREFIXES)
        or piece in _PROMPT_MARKERS
    )


def _is_space_token(token_id: int, piece: str) -> bool:
    return int(token_id) == SPACE_TOKEN_ID or piece == " "


def group_tokens_into_words(
    token_ids: Sequence[int], token_pieces: Sequence[str]
) -> tuple[list[list[int]], list[str]]:
    """Group decoded token pieces into words.

    Returned indices refer to rows in the original generated-token attention
    matrix.  CrisperWhisper's explicit token 220 is a boundary and is omitted
    from both neighboring groups.
    """

    if len(token_ids) != len(token_pieces):
        raise ValueError("token_ids and token_pieces must have the same length")

    word_token_indices: list[list[int]] = []
    word_texts: list[str] = []
    current_indices: list[int] = []
    current_text = ""

    def flush() -> None:
        nonlocal current_indices, current_text
        text = current_text.strip()
        if current_indices and text:
            word_token_indices.append(current_indices)
            word_texts.append(text)
        current_indices = []
        current_text = ""

    for index, (token_id, piece) in enumerate(
        zip(token_ids, token_pieces, strict=True)
    ):
        if not isinstance(piece, str):
            raise TypeError("decoded token pieces must be strings")
        if _is_special_token(piece) or _is_space_token(token_id, piece):
            flush()
            continue
        if piece.startswith(" ") and current_text:
            flush()
        current_indices.append(index)
        current_text += piece

    flush()
    return word_token_indices, word_texts


def token_logp_from_attention(
    attention: np.ndarray, *, sharpen: float = 5.0, eps: float = 1e-8
) -> np.ndarray:
    """Normalize and sharpen post-softmax attention over encoder frames."""

    array = np.asarray(attention)
    if array.ndim != 2:
        raise ValueError("attention must have shape [tokens, encoder_frames]")
    if array.shape[1] == 0:
        raise ValueError("attention must contain at least one encoder frame")
    if not np.isfinite(array).all():
        raise ValueError("attention must contain only finite values")
    if sharpen <= 0:
        raise ValueError("sharpen must be greater than zero")
    if eps <= 0:
        raise ValueError("eps must be greater than zero")

    sharpened = np.maximum(array.astype(np.float64, copy=True), 0.0)
    if sharpen != 1.0:
        sharpened = np.power(sharpened, sharpen)
    row_sums = np.clip(sharpened.sum(axis=1, keepdims=True), eps, None)
    probabilities = sharpened / row_sums
    return np.log(probabilities + eps).astype(np.float32)


def _resample_1d(values: np.ndarray, target_length: int) -> np.ndarray:
    if target_length < 0:
        raise ValueError("target_length must not be negative")
    if target_length == 0:
        return np.empty((0,), dtype=np.float32)
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == target_length:
        return values
    if values.size <= 1:
        fill = float(values[0]) if values.size else 0.0
        return np.full((target_length,), fill, dtype=np.float32)
    source = np.linspace(0.0, 1.0, num=values.size, dtype=np.float32)
    target = np.linspace(0.0, 1.0, num=target_length, dtype=np.float32)
    return np.interp(target, source, values).astype(np.float32)


def _mel_energy(
    mel: np.ndarray, target_frames: int, mel_time_axis: int | None
) -> np.ndarray:
    array = np.asarray(mel)
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError("batched mel input must have a singleton batch dimension")
        array = array[0]
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError("mel must have shape [mels, frames] or [frames, mels]")
    if not np.isfinite(array).all():
        raise ValueError("mel must contain only finite values")

    if mel_time_axis is None:
        expected = target_frames * 2
        distances = [abs(array.shape[axis] - expected) for axis in (0, 1)]
        # Prefer the source layout [mels, frames] when inference is ambiguous.
        time_axis = 1 if distances[1] <= distances[0] else 0
    else:
        time_axis = int(mel_time_axis) % 2
    frequency_axis = 1 - time_axis
    return array.astype(np.float32).mean(axis=frequency_axis)


def blank_logp_from_mel_energy(
    mel: np.ndarray,
    target_frames: int,
    *,
    audio_frames: int | None = None,
    mel_time_axis: int | None = None,
    gamma: float = 3.0,
    penalty: float = 3.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Estimate per-frame blank likelihood from inverse normalized mel energy."""

    if target_frames <= 0:
        raise ValueError("target_frames must be greater than zero")
    if gamma <= 0:
        raise ValueError("gamma must be greater than zero")
    energy = _mel_energy(mel, target_frames, mel_time_axis)
    if audio_frames is not None:
        # Whisper mel frames are 10 ms while encoder frames are 20 ms.
        energy = energy[: min(energy.size, max(1, int(audio_frames) * 2))]

    low = float(np.percentile(energy, 10))
    high = float(np.percentile(energy, 90))
    normalized = np.clip((energy - low) / max(1e-6, high - low), 0.0, 1.0)
    normalized = _resample_1d(normalized, target_frames)
    blank_probability = np.clip(1.0 - normalized, 1e-4, 1.0 - 1e-4)
    if gamma != 1.0:
        blank_probability = np.clip(blank_probability**gamma, 1e-4, 1.0)
    return (np.log(blank_probability + eps) - penalty).astype(np.float32)


def blank_logp_from_space_attention(
    attention: np.ndarray,
    gen_ids: Sequence[int],
    *,
    sharpen: float = 5.0,
    eps: float = 1e-8,
) -> np.ndarray | None:
    """Use explicit-space attention as a pause signal when it is available."""

    space_rows = [
        index for index, token in enumerate(gen_ids) if int(token) == SPACE_TOKEN_ID
    ]
    if not space_rows:
        return None
    rows = np.exp(
        token_logp_from_attention(attention[space_rows], sharpen=sharpen, eps=eps)
    )
    blank = rows.max(axis=0)
    peak = float(blank.max())
    if peak > 0:
        blank = blank / peak
    return np.log(np.clip(blank, 1e-4, 1.0 - 1e-4) + eps).astype(np.float32)


def viterbi_align_tokens_with_blanks(
    token_logp: np.ndarray,
    blank_logp: np.ndarray,
    *,
    frame_duration: float = FRAME_DURATION_S,
) -> list[tuple[float | None, float | None]]:
    """Align alternating ``blank, token, blank`` states over time."""

    token_logp = np.asarray(token_logp, dtype=np.float32)
    blank_logp = np.asarray(blank_logp, dtype=np.float32)
    if token_logp.ndim != 2:
        raise ValueError("token_logp must have shape [tokens, frames]")
    token_count, frame_count = token_logp.shape
    if blank_logp.shape != (frame_count,):
        raise ValueError("blank_logp length must match the token frame count")
    if frame_duration <= 0:
        raise ValueError("frame_duration must be greater than zero")
    if token_count == 0 or frame_count == 0:
        return []

    state_count = 2 * token_count + 1
    negative_infinity = np.float32(-1e9)
    emissions = np.empty((state_count, frame_count), dtype=np.float32)
    emissions[0::2] = blank_logp[np.newaxis]
    emissions[1::2] = token_logp

    scores = np.full((state_count, frame_count), negative_infinity, dtype=np.float32)
    back = np.zeros((state_count, frame_count), dtype=np.int8)
    scores[0, 0] = emissions[0, 0]
    advance = np.full((state_count,), negative_infinity, dtype=np.float32)
    for frame in range(1, frame_count):
        previous = scores[:, frame - 1]
        advance[1:] = previous[:-1]
        take_advance = advance > previous
        scores[:, frame] = (
            np.where(take_advance, advance, previous) + emissions[:, frame]
        )
        back[:, frame] = take_advance

    # Prefer the furthest state on an exact score tie.
    end_state = int(
        np.argmax(
            scores[:, -1] + np.arange(state_count, dtype=np.float32) * np.float32(1e-4)
        )
    )
    states = np.empty((frame_count,), dtype=np.int32)
    state = end_state
    for frame in range(frame_count - 1, -1, -1):
        states[frame] = state
        if frame and back[state, frame]:
            state -= 1

    timings: list[tuple[float | None, float | None]] = []
    for token_index in range(token_count):
        frames = np.flatnonzero(states == 2 * token_index + 1)
        if frames.size == 0:
            timings.append((None, None))
        else:
            timings.append(
                (float(frames[0]) * frame_duration, float(frames[-1]) * frame_duration)
            )
    return timings


def viterbi_align_words_with_blanks(
    token_logp: np.ndarray,
    blank_logp: np.ndarray,
    word_token_indices: Sequence[Sequence[int]],
    *,
    frame_duration: float = FRAME_DURATION_S,
) -> list[tuple[float | None, float | None]]:
    """Collapse token emissions per word, then run blank-state Viterbi."""

    token_logp = np.asarray(token_logp, dtype=np.float32)
    if token_logp.ndim != 2:
        raise ValueError("token_logp must have shape [tokens, frames]")
    token_count, frame_count = token_logp.shape
    if not word_token_indices:
        return []
    word_logp = np.full((len(word_token_indices), frame_count), -1e9, dtype=np.float32)
    for word_index, indices in enumerate(word_token_indices):
        valid = [int(index) for index in indices if 0 <= int(index) < token_count]
        if valid:
            word_logp[word_index] = np.logaddexp.reduce(token_logp[valid], axis=0)
    return viterbi_align_tokens_with_blanks(
        word_logp, blank_logp, frame_duration=frame_duration
    )


def split_interword_gaps(
    words: Iterable[WordTimestamp], *, max_gap_s: float = 0.1
) -> list[WordTimestamp]:
    """Move both sides of each short inter-word gap to its midpoint."""

    result = list(words)
    if max_gap_s <= 0:
        return result
    for index in range(len(result) - 1):
        left, right = result[index], result[index + 1]
        if left.end is None or right.start is None:
            continue
        gap = right.start - left.end
        if 0.0 < gap <= max_gap_s:
            midpoint = left.end + gap / 2.0
            result[index] = WordTimestamp(left.word, left.start, float(midpoint))
            result[index + 1] = WordTimestamp(right.word, float(midpoint), right.end)
    return result


def extract_word_timings(
    gen_ids: Sequence[int],
    attention: np.ndarray,
    mel: np.ndarray,
    decode_token: Callable[[int], str],
    audio_duration_s: float | None,
    *,
    sharpen: float = 5.0,
    frame_duration: float = FRAME_DURATION_S,
    blank_source: Literal["mel", "space", "auto"] = "mel",
    blank_gamma: float = 3.0,
    blank_penalty: float = 3.0,
    clip_to_audio: bool = False,
    split_gap_max_s: float = 0.1,
    keep_unplaceable: bool = False,
    mel_time_axis: int | None = None,
) -> list[WordTimestamp]:
    """Extract source-relative word timings from generated cross-attention.

    ``decode_token`` must decode one token without suppressing special tokens;
    for a Hugging Face tokenizer this is typically
    ``lambda token: tokenizer.decode([token], skip_special_tokens=False)``.
    """

    token_ids = [int(token) for token in gen_ids]
    attention = np.asarray(attention)
    if attention.ndim != 2:
        raise ValueError("attention must have shape [tokens, encoder_frames]")
    if attention.shape[0] != len(token_ids):
        raise ValueError(
            "attention rows must be one-to-one with generated token ids "
            f"({attention.shape[0]} rows for {len(token_ids)} ids)"
        )
    if not token_ids:
        return []
    if attention.shape[1] == 0:
        raise ValueError("attention must contain at least one encoder frame")
    if clip_to_audio and audio_duration_s is None:
        raise ValueError("audio_duration_s is required when clip_to_audio=True")
    if audio_duration_s is not None and audio_duration_s < 0:
        raise ValueError("audio_duration_s must not be negative")
    if blank_source not in {"mel", "space", "auto"}:
        raise ValueError("blank_source must be 'mel', 'space', or 'auto'")

    pieces = [decode_token(token) for token in token_ids]
    word_indices, word_texts = group_tokens_into_words(token_ids, pieces)
    if not word_indices:
        return []

    total_frames = attention.shape[1]
    if clip_to_audio:
        assert audio_duration_s is not None
        actual_frames = min(
            total_frames,
            max(1, round(audio_duration_s / frame_duration)),
        )
        mel_audio_frames: int | None = actual_frames
    else:
        actual_frames = total_frames
        mel_audio_frames = None
    selected_attention = attention[:, :actual_frames].astype(np.float32)
    token_logp = token_logp_from_attention(selected_attention, sharpen=sharpen)

    blank_logp: np.ndarray | None = None
    if blank_source in {"space", "auto"}:
        blank_logp = blank_logp_from_space_attention(
            selected_attention, token_ids, sharpen=sharpen
        )
    if blank_logp is None:
        blank_logp = blank_logp_from_mel_energy(
            mel,
            actual_frames,
            audio_frames=mel_audio_frames,
            mel_time_axis=mel_time_axis,
            gamma=blank_gamma,
            penalty=blank_penalty,
        )

    raw_timings = viterbi_align_words_with_blanks(
        token_logp,
        blank_logp,
        word_indices,
        frame_duration=frame_duration,
    )
    placed: list[WordTimestamp] = []
    placed_indices: list[int] = []
    for index, (word, (start, end)) in enumerate(
        zip(word_texts, raw_timings, strict=True)
    ):
        if start is None or end is None:
            continue
        if clip_to_audio and audio_duration_s is not None:
            start = min(max(0.0, start), audio_duration_s)
            end = min(max(start, end), audio_duration_s)
        placed.append(WordTimestamp(word, float(start), float(end)))
        placed_indices.append(index)

    placed = split_interword_gaps(placed, max_gap_s=split_gap_max_s)
    if not keep_unplaceable:
        return placed

    complete = [WordTimestamp(word, None, None) for word in word_texts]
    for index, word in zip(placed_indices, placed, strict=True):
        complete[index] = word
    return complete
