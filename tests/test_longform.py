import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

# Keep these pure modules testable without importing the package's MLX graph,
# which requires a usable Metal runtime during module initialization.
_PACKAGE_DIR = Path(__file__).parents[1] / "src" / "crisperwhisper_mlx"
_PACKAGE = sys.modules.get("crisperwhisper_mlx")
if _PACKAGE is None:
    _PACKAGE = ModuleType("crisperwhisper_mlx")
    _PACKAGE.__path__ = [str(_PACKAGE_DIR)]
    sys.modules["crisperwhisper_mlx"] = _PACKAGE


def _load_pure_module(module_name: str):
    path = _PACKAGE_DIR / f"{module_name}.py"
    spec = spec_from_file_location(f"crisperwhisper_mlx.{module_name}", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_RESULT_MODULE = _load_pure_module("result")
_LONGFORM_MODULE = _load_pure_module("longform")

SAMPLE_RATE = _LONGFORM_MODULE.SAMPLE_RATE
LongformConfig = _LONGFORM_MODULE.LongformConfig
WordTimestamp = _RESULT_MODULE.WordTimestamp
chunk_slices = _LONGFORM_MODULE.chunk_slices
context_text = _LONGFORM_MODULE.context_text
is_longform = _LONGFORM_MODULE.is_longform
make_chunks = _LONGFORM_MODULE.make_chunks
monotonize_word_timestamps = _LONGFORM_MODULE.monotonize_word_timestamps
offset_word_timestamps = _LONGFORM_MODULE.offset_word_timestamps
overlap_drop_index = _LONGFORM_MODULE.overlap_drop_index
select_confirmed_words = _LONGFORM_MODULE.select_confirmed_words
select_context_words = _LONGFORM_MODULE.select_context_words


def test_default_config_matches_source_and_rejects_invalid_geometry():
    config = LongformConfig()

    assert config.chunk_duration == 30.0
    assert config.stride == 26.0
    assert config.context_words == 12
    assert config.drop_words == 2
    assert config.max_new_tokens == 256
    assert config.timestamp_aware_drop is True
    assert config.temperature_fallback is True

    with pytest.raises(ValueError, match="at most 30"):
        LongformConfig(chunk_duration=30.1)
    with pytest.raises(ValueError, match="must not exceed"):
        LongformConfig(chunk_duration=20.0, stride=21.0)
    with pytest.raises(ValueError, match="non-negative integer"):
        LongformConfig(context_words=-1)


def test_61_second_audio_uses_30_second_windows_and_26_second_stride():
    audio = np.zeros(61 * SAMPLE_RATE, dtype=np.float32)

    slices = chunk_slices(len(audio))
    chunks = make_chunks(audio)

    assert [(item.start_sample, item.end_sample) for item in slices] == [
        (0, 30 * SAMPLE_RATE),
        (26 * SAMPLE_RATE, 56 * SAMPLE_RATE),
        (52 * SAMPLE_RATE, 61 * SAMPLE_RATE),
    ]
    assert [len(chunk) for chunk in chunks] == [
        30 * SAMPLE_RATE,
        30 * SAMPLE_RATE,
        9 * SAMPLE_RATE,
    ]
    assert [item.is_last for item in slices] == [False, False, True]
    assert [(item.start_sec, item.end_sec) for item in slices] == [
        (0.0, 30.0),
        (26.0, 56.0),
        (52.0, 61.0),
    ]


def test_longform_activation_and_overlap_only_tail_boundaries():
    assert is_longform(30 * SAMPLE_RATE) is False
    assert is_longform(30 * SAMPLE_RATE + 1) is True
    assert len(chunk_slices(30 * SAMPLE_RATE)) == 1
    assert len(chunk_slices(30 * SAMPLE_RATE + 1)) == 2
    assert len(chunk_slices(56 * SAMPLE_RATE)) == 2

    slices = chunk_slices(56 * SAMPLE_RATE + 1)
    assert [(item.start_sample, item.end_sample) for item in slices] == [
        (0, 30 * SAMPLE_RATE),
        (26 * SAMPLE_RATE, 56 * SAMPLE_RATE),
        (52 * SAMPLE_RATE, 56 * SAMPLE_RATE + 1),
    ]


def test_nonfinal_fixed_drop_but_final_chunk_keeps_every_word():
    words = ["one", "two", "three", "four"]
    fixed_config = LongformConfig(timestamp_aware_drop=False, drop_words=2)

    assert select_confirmed_words(words, config=fixed_config, is_last=False) == (
        "one",
        "two",
    )
    assert select_confirmed_words(words, config=fixed_config, is_last=True) == tuple(
        words
    )

    # The source's untimed single-mode path avoids erasing short outputs.
    short_words = ["one", "two"]
    assert select_confirmed_words(
        short_words, config=fixed_config, is_last=False
    ) == tuple(short_words)


def test_timestamp_aware_drop_only_withholds_words_recovered_by_overlap():
    words = ["one", "two", "three", "four"]
    timings = [
        WordTimestamp("one", 1.0, 1.2),
        WordTimestamp("two", 25.8, 26.0),
        WordTimestamp("three", 26.0, 26.2),
        WordTimestamp("four", 27.0, 27.2),
    ]

    assert (
        overlap_drop_index(
            timings,
            stride_sec=26.0,
            drop_words=2,
            timestamp_aware_drop=True,
            is_last=False,
        )
        == 2
    )
    assert select_confirmed_words(
        words,
        word_timestamps=timings,
        is_last=False,
    ) == ("one", "two")

    before_overlap = [
        WordTimestamp(word, float(index), float(index) + 0.2)
        for index, word in enumerate(words)
    ]
    assert overlap_drop_index(
        before_overlap,
        stride_sec=26.0,
        drop_words=2,
        timestamp_aware_drop=True,
        is_last=False,
    ) == len(words)


def test_timestamp_drop_falls_back_when_no_words_are_placeable():
    timings = [
        WordTimestamp("one", None, None),
        WordTimestamp("two", None, None),
        WordTimestamp("three", None, None),
    ]

    assert (
        overlap_drop_index(
            timings,
            stride_sec=26.0,
            drop_words=2,
            timestamp_aware_drop=True,
            is_last=False,
        )
        == 1
    )
    assert (
        overlap_drop_index(
            timings,
            stride_sec=26.0,
            drop_words=2,
            timestamp_aware_drop=True,
            is_last=True,
        )
        == 3
    )

    # The timed path deliberately retains its own executed fallback formula;
    # unlike untimed single-mode decoding, it can drop a short output entirely.
    short_timings = timings[:2]
    assert (
        overlap_drop_index(
            short_timings,
            stride_sec=26.0,
            drop_words=2,
            timestamp_aware_drop=True,
            is_last=False,
        )
        == 0
    )


def test_context_uses_only_last_12_confirmed_words():
    confirmed = [f"word-{index}" for index in range(20)]

    assert select_context_words(confirmed) == tuple(confirmed[-12:])
    assert context_text(confirmed) == " ".join(confirmed[-12:])
    assert context_text([]) is None


def test_global_offset_rounding_and_monotonic_seam_clamping():
    local = [
        WordTimestamp("tail", 0.1236, 0.4564),
        WordTimestamp("unplaced", None, None),
    ]
    assert offset_word_timestamps(local, 26.0) == [
        WordTimestamp("tail", 26.124, 26.456)
    ]

    words = [
        WordTimestamp("first", 25.8, 26.2),
        WordTimestamp("seam", 26.0, 26.1),
        WordTimestamp("next", 26.3, 26.5),
    ]
    monotonic = monotonize_word_timestamps(words)

    assert monotonic == [
        WordTimestamp("first", 25.8, 26.2),
        WordTimestamp("seam", 26.2, 26.2),
        WordTimestamp("next", 26.3, 26.5),
    ]
    assert words[1].start == 26.0
