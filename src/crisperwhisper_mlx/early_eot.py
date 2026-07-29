"""Backend-neutral recovery for a context-conditioned early EOT.

The policy mirrors CrisperWhisper's guarded continuation decode while leaving
all model work to callbacks.  Energy and word placement decide whether enough
speech remains to justify scoring the original stop.  A low-confidence stop is
then forced forward by at least one token and accepted only when the longer
decode reaches a confident EOT.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from crisperwhisper_mlx.longform import EarlyEotConfig

MEL_FRAME_SECONDS = 0.01

EotProbability = Callable[[], float | None]
ForcedContinuation = Callable[[int], tuple[Sequence[int], float | None]]


def _mel_time_axis(values: np.ndarray, explicit_axis: int | None) -> int:
    """Resolve the time axis of a two-dimensional mel spectrogram."""

    if explicit_axis is not None:
        if explicit_axis not in (0, 1):
            raise ValueError("mel_time_axis must be 0 or 1")
        return explicit_axis

    # Whisper normally has 80/128 mel bins and about 3,000 time frames.  For
    # shorter chunks the time dimension is still ordinarily the larger one.
    near_window = [axis for axis, size in enumerate(values.shape) if size >= 1_500]
    if near_window:
        return min(near_window, key=lambda axis: abs(values.shape[axis] - 3_000))
    return int(values.shape[1] > values.shape[0])


def _speech_active_after(
    mel: Any,
    start_seconds: float,
    *,
    time_axis: int | None = None,
) -> float:
    """Estimate speech-active seconds after a chunk-local time.

    This is the source implementation's percentile energy gate: a frame is
    active when its mean log-mel energy is 20 percent of the way from the 10th
    to the 95th percentile.  Both ``[mels, frames]`` and batched
    ``[1, mels, frames]`` inputs are accepted, as are MLX-Audio's transposed
    ``[frames, mels]`` forms.  ``time_axis`` removes ambiguity for unusual
    shapes; otherwise the dimension closest to a full 3,000-frame Whisper
    window is preferred, falling back to the larger dimension.
    """

    if mel is None:
        return 0.0
    values = np.asarray(mel)
    if values.ndim == 3:
        values = values[0]
    if values.size == 0 or values.ndim != 2:
        return 0.0

    resolved_time_axis = _mel_time_axis(values, time_axis)
    feature_axis = 1 - resolved_time_axis
    energy = values.mean(axis=feature_axis).astype(np.float32)
    floor = float(np.percentile(energy, 10))
    peak = float(np.percentile(energy, 95))
    if peak - floor < 1e-3:
        return 0.0

    threshold = floor + 0.2 * (peak - floor)
    first_frame = max(int(start_seconds / MEL_FRAME_SECONDS), 0)
    if first_frame >= energy.shape[0]:
        return 0.0
    return float(np.sum(energy[first_frame:] > threshold)) * MEL_FRAME_SECONDS


def _word_end(word: Any) -> float | None:
    if isinstance(word, dict):
        end = word.get("end")
    elif isinstance(word, (int, float, np.number)):
        end = word
    else:
        end = getattr(word, "end", None)
    return None if end is None else float(end)


def _last_word_end(word_timings: Sequence[Any]) -> float | None:
    ends = [end for word in word_timings if (end := _word_end(word)) is not None]
    return max(ends) if ends else None


def _content_length(tokens: Sequence[int], eot_token_id: int | None) -> int:
    length = len(tokens)
    while length and eot_token_id is not None and tokens[length - 1] == eot_token_id:
        length -= 1
    return length


def recover_early_eot(
    original_tokens: Sequence[int],
    mel: Any,
    *,
    word_timings: Sequence[Any],
    is_last: bool,
    eot_token_id: int | None,
    eot_probability: EotProbability,
    force_continuation: ForcedContinuation,
    mel_time_axis: int | None = None,
    config: EarlyEotConfig | None = None,
) -> Sequence[int]:
    """Return a confidently recovered continuation or ``original_tokens``.

    ``eot_probability`` scores the original stop and is called only after the
    cheap speech-tail gate passes.  ``force_continuation`` receives the minimum
    number of generated tokens required before EOT may be emitted; it returns
    tokens without a trailing EOT plus the EOT probability at their eventual
    stop.  Callers can capture prompts, features, and backend-specific options
    in either callback.

    Every rejected recovery returns the exact original object.  An accepted
    recovery is a new list, with ``eot_token_id`` appended when one is known.
    """

    policy = EarlyEotConfig() if config is None else config
    if not policy.enabled:
        return original_tokens

    last_end = _last_word_end(word_timings)
    if last_end is None:
        return original_tokens

    minimum_tail = policy.tail_min_final if is_last else policy.tail_min_nonfinal
    if _speech_active_after(mel, last_end, time_axis=mel_time_axis) < minimum_tail:
        return original_tokens

    stop_probability = eot_probability()
    if stop_probability is None or stop_probability >= policy.stop_prob_threshold:
        return original_tokens

    content_length = _content_length(original_tokens, eot_token_id)
    continued_tokens, eventual_probability = force_continuation(content_length + 1)
    if (
        eventual_probability is None
        or eventual_probability < policy.confident_prob
        or len(continued_tokens) <= content_length
    ):
        return original_tokens

    recovered = list(continued_tokens)
    if eot_token_id is not None:
        recovered.append(eot_token_id)
    return recovered


__all__ = ["EarlyEotConfig", "recover_early_eot"]
