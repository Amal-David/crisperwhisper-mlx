import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

# Load the two pure modules without executing the MLX-backed package __init__.
# ``word_timing`` still imports the canonical result DTO through its normal
# package-relative import; only the package shell is supplied here.
_PACKAGE_ROOT = Path(__file__).parents[1] / "src" / "crisperwhisper_mlx"
if "crisperwhisper_mlx" not in sys.modules:
    _PACKAGE = ModuleType("crisperwhisper_mlx")
    _PACKAGE.__path__ = [str(_PACKAGE_ROOT)]
    sys.modules[_PACKAGE.__name__] = _PACKAGE

_RESULT_SPEC = spec_from_file_location(
    "crisperwhisper_mlx.result", _PACKAGE_ROOT / "result.py"
)
assert _RESULT_SPEC is not None and _RESULT_SPEC.loader is not None
_RESULT_MODULE = module_from_spec(_RESULT_SPEC)
sys.modules[_RESULT_SPEC.name] = _RESULT_MODULE
_RESULT_SPEC.loader.exec_module(_RESULT_MODULE)

_WORD_TIMING_SPEC = spec_from_file_location(
    "crisperwhisper_mlx.word_timing", _PACKAGE_ROOT / "word_timing.py"
)
assert _WORD_TIMING_SPEC is not None and _WORD_TIMING_SPEC.loader is not None
_WORD_TIMING_MODULE = module_from_spec(_WORD_TIMING_SPEC)
sys.modules[_WORD_TIMING_SPEC.name] = _WORD_TIMING_MODULE
_WORD_TIMING_SPEC.loader.exec_module(_WORD_TIMING_MODULE)

WordTimestamp = _RESULT_MODULE.WordTimestamp
extract_word_timings = _WORD_TIMING_MODULE.extract_word_timings
group_tokens_into_words = _WORD_TIMING_MODULE.group_tokens_into_words
split_interword_gaps = _WORD_TIMING_MODULE.split_interword_gaps
token_logp_from_attention = _WORD_TIMING_MODULE.token_logp_from_attention


def _decoder(pieces: dict[int, str]):
    return pieces.__getitem__


def test_alignment_uses_the_shared_result_word_timestamp() -> None:
    assert _WORD_TIMING_MODULE.WordTimestamp is WordTimestamp


def test_attention_rows_must_match_generated_tokens() -> None:
    with pytest.raises(ValueError, match="one-to-one"):
        extract_word_timings(
            [10, 11],
            np.ones((1, 5), dtype=np.float32),
            np.zeros((80, 10), dtype=np.float32),
            _decoder({10: "hello", 11: "world"}),
            0.1,
        )

    with pytest.raises(ValueError, match=r"\[tokens, encoder_frames\]"):
        extract_word_timings(
            [10],
            np.ones((1, 2, 3), dtype=np.float32),
            np.zeros((80, 10), dtype=np.float32),
            _decoder({10: "hello"}),
            0.1,
        )


def test_attention_is_sharpened_and_renormalized_per_token() -> None:
    logp = token_logp_from_attention(
        np.asarray([[0.25, 0.75], [2.0, 2.0]], dtype=np.float32), sharpen=2.0
    )
    probabilities = np.exp(logp)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    assert probabilities[0, 1] > 0.89


def test_token_220_is_a_word_boundary_not_a_word_token() -> None:
    indices, words = group_tokens_into_words(
        [10, 11, 220, 12, 13], ["crisp", "er", " ", "whis", "per"]
    )
    assert indices == [[0, 1], [3, 4]]
    assert words == ["crisper", "whisper"]


def test_extract_word_timings_are_monotonic_and_clipped_to_audio() -> None:
    gen_ids = [10, 220, 11]
    attention = np.full((3, 12), 1e-4, dtype=np.float32)
    attention[0, 1:4] = [0.2, 0.7, 0.1]
    attention[1, 4:6] = [0.6, 0.4]
    attention[2, 7:10] = [0.2, 0.7, 0.1]
    energy = np.zeros((24,), dtype=np.float32)
    energy[2:8] = 1.0
    energy[14:20] = 1.0
    mel = np.repeat(energy[np.newaxis, :], 80, axis=0)

    words = extract_word_timings(
        gen_ids,
        attention,
        mel,
        _decoder({10: "hello", 220: " ", 11: "world"}),
        0.18,
        clip_to_audio=True,
        blank_gamma=1.0,
        blank_penalty=0.0,
    )

    assert [word.word for word in words] == ["hello", "world"]
    assert all(word.start is not None and word.end is not None for word in words)
    assert all(0.0 <= word.start <= word.end <= 0.18 for word in words)
    assert words[0].end <= words[1].start


def test_short_interword_gap_is_split_at_midpoint() -> None:
    words = split_interword_gaps(
        [
            WordTimestamp("one", 0.0, 0.10),
            WordTimestamp("two", 0.16, 0.25),
            WordTimestamp("three", 0.50, 0.60),
        ],
        max_gap_s=0.1,
    )
    assert words[0].end == pytest.approx(0.13)
    assert words[1].start == pytest.approx(0.13)
    assert words[1].end == pytest.approx(0.25)
    assert words[2].start == pytest.approx(0.50)


def test_keep_unplaceable_preserves_one_to_one_word_semantics() -> None:
    gen_ids = [10, 220, 11, 220, 12]
    attention = np.ones((5, 2), dtype=np.float32)
    mel = np.zeros((80, 4), dtype=np.float32)
    decode = _decoder({10: "one", 220: " ", 11: "two", 12: "three"})

    placed_only = extract_word_timings(
        gen_ids,
        attention,
        mel,
        decode,
        0.04,
        split_gap_max_s=0.0,
    )
    with_placeholders = extract_word_timings(
        gen_ids,
        attention,
        mel,
        decode,
        0.04,
        split_gap_max_s=0.0,
        keep_unplaceable=True,
    )

    assert len(placed_only) < 3
    assert [word.word for word in with_placeholders] == ["one", "two", "three"]
    assert (
        sum(word.start is None and word.end is None for word in with_placeholders) >= 1
    )
    assert [word for word in with_placeholders if word.start is not None] == placed_only
