from dataclasses import dataclass

import numpy as np
import pytest

from crisperwhisper_mlx.early_eot import EarlyEotConfig, recover_early_eot

EOT = 99


@dataclass
class WordTiming:
    end: float | None


def speech_then_silence() -> np.ndarray:
    mel = np.zeros((80, 1_000), dtype=np.float32)
    mel[:, 400:900] = 1.0
    return mel


def recover(
    original: list[int],
    *,
    mel: np.ndarray | None = None,
    word_timings: list[WordTiming] | None = None,
    is_last: bool = False,
    stop_probability: float | None = 0.69,
    continued: tuple[list[int], float | None] = ([10, 11, 12], 0.9),
    calls: list[tuple[str, int | None]] | None = None,
    mel_time_axis: int | None = None,
    config: EarlyEotConfig | None = None,
):
    observed = [] if calls is None else calls

    def score() -> float | None:
        observed.append(("score", None))
        return stop_probability

    def force(min_new_tokens: int) -> tuple[list[int], float | None]:
        observed.append(("force", min_new_tokens))
        return continued

    return recover_early_eot(
        original,
        speech_then_silence() if mel is None else mel,
        word_timings=[WordTiming(4.0)] if word_timings is None else word_timings,
        is_last=is_last,
        eot_token_id=EOT,
        eot_probability=score,
        force_continuation=force,
        mel_time_axis=mel_time_axis,
        config=config,
    )


def test_config_preserves_source_defaults() -> None:
    assert EarlyEotConfig() == EarlyEotConfig(
        enabled=True,
        stop_prob_threshold=0.7,
        confident_prob=0.9,
        tail_min_final=2.0,
        tail_min_nonfinal=4.0,
    )


def test_disabled_policy_returns_exact_original_without_callbacks() -> None:
    original = [10, 11, EOT]
    calls: list[tuple[str, int | None]] = []

    result = recover(
        original,
        calls=calls,
        config=EarlyEotConfig(enabled=False),
    )

    assert result is original
    assert calls == []


def test_missing_placeable_word_returns_exact_original_without_callbacks() -> None:
    original = [10, 11, EOT]
    calls: list[tuple[str, int | None]] = []

    result = recover(original, word_timings=[WordTiming(None)], calls=calls)

    assert result is original
    assert calls == []


@pytest.mark.parametrize(
    ("is_last", "active_start", "should_attempt"),
    [
        (False, 600, False),  # three active seconds: below non-final 4 s floor
        (True, 600, True),  # the same tail exceeds the final 2 s floor
    ],
)
def test_tail_gate_uses_four_second_nonfinal_and_two_second_final_defaults(
    is_last: bool, active_start: int, should_attempt: bool
) -> None:
    original = [10, 11, EOT]
    calls: list[tuple[str, int | None]] = []
    mel = np.zeros((80, 1_000), dtype=np.float32)
    mel[:, active_start:900] = 1.0

    result = recover(original, mel=mel, is_last=is_last, calls=calls)

    assert (calls != []) is should_attempt
    if not should_attempt:
        assert result is original


@pytest.mark.parametrize("is_last", [False, True])
@pytest.mark.parametrize("active_start", [600, 400])
def test_tail_gate_is_identical_for_source_and_mlx_mel_orientation(
    is_last: bool, active_start: int
) -> None:
    source_mel = np.zeros((80, 1_000), dtype=np.float32)
    source_mel[:, active_start:900] = 1.0
    source_calls: list[tuple[str, int | None]] = []
    mlx_calls: list[tuple[str, int | None]] = []

    source_result = recover(
        [10, 11, EOT],
        mel=source_mel,
        is_last=is_last,
        calls=source_calls,
    )
    mlx_result = recover(
        [10, 11, EOT],
        mel=source_mel.T,
        is_last=is_last,
        calls=mlx_calls,
    )

    assert source_calls == mlx_calls
    assert source_result == mlx_result


def test_explicit_time_axis_supports_ambiguous_mel_shape() -> None:
    source_mel = speech_then_silence()

    source_result = recover([10, 11, EOT], mel=source_mel, mel_time_axis=1)
    mlx_result = recover([10, 11, EOT], mel=source_mel.T, mel_time_axis=0)

    assert source_result == mlx_result == [10, 11, 12, EOT]


def test_invalid_explicit_time_axis_fails_loudly() -> None:
    with pytest.raises(ValueError, match="mel_time_axis must be 0 or 1"):
        recover([10, 11, EOT], mel_time_axis=2)


def test_original_eot_must_be_strictly_below_point_seven() -> None:
    original = [10, 11, EOT]
    calls: list[tuple[str, int | None]] = []

    result = recover(original, stop_probability=0.7, calls=calls)

    assert result is original
    assert calls == [("score", None)]


@pytest.mark.parametrize("stop_probability", [None, 0.95])
def test_unscoreable_or_confident_original_stop_reverts_exactly(
    stop_probability: float | None,
) -> None:
    original = [10, 11, EOT]

    result = recover(original, stop_probability=stop_probability)

    assert result is original


def test_forced_decode_must_make_progress() -> None:
    original = [10, 11, EOT]
    calls: list[tuple[str, int | None]] = []

    result = recover(
        original,
        continued=([20, 21], 0.99),
        calls=calls,
    )

    assert result is original
    assert calls == [("score", None), ("force", 3)]


@pytest.mark.parametrize("eventual_probability", [None, 0.899])
def test_forced_decode_requires_point_nine_eventual_eot_confidence(
    eventual_probability: float | None,
) -> None:
    original = [10, 11, EOT]

    result = recover(
        original,
        continued=([10, 11, 12], eventual_probability),
    )

    assert result is original


def test_success_accepts_boundary_confidence_and_appends_eot() -> None:
    original = [10, 11, EOT]
    calls: list[tuple[str, int | None]] = []

    result = recover(original, calls=calls)

    assert result == [10, 11, 12, EOT]
    assert result is not original
    assert original == [10, 11, EOT]
    assert calls == [("score", None), ("force", 3)]
