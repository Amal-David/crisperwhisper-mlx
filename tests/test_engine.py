from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

MODULE_PATH = Path(__file__).parents[1] / "src" / "crisperwhisper_mlx" / "engine.py"
SPEC = importlib.util.spec_from_file_location(
    "crisperwhisper_mlx_engine_test", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

DecodeOutput = MODULE.DecodeOutput
EncodedAudio = MODULE.EncodedAudio
MLXWhisperEngine = MODULE.MLXWhisperEngine
attention_row_from_cross_qk = MODULE.attention_row_from_cross_qk


def _qk(query_count: int, *, offset: float = 0.0) -> list[mx.array]:
    layers = []
    for layer in range(2):
        values = np.empty((1, 2, query_count, 3), dtype=np.float32)
        for head in range(2):
            for query in range(query_count):
                base = offset + layer * 10 + head * 3 + query
                values[0, head, query] = [base, base + 1, base + 2]
        layers.append(mx.array(values))
    return layers


def _logits(token: int, vocab_size: int = 10, runner_up: int | None = None) -> mx.array:
    values = np.full((1, 1, vocab_size), -20.0, dtype=np.float32)
    values[0, 0, token] = 20.0
    if runner_up is not None:
        values[0, 0, runner_up] = 10.0
    return mx.array(values)


class ScriptedDecoder:
    def __init__(self, predictions: list[tuple[int, int | None]]) -> None:
        self.predictions = predictions
        self.calls: list[tuple[list[int], bool]] = []

    def __call__(self, tokens, _features, kv_cache=None):
        ids = np.asarray(tokens).reshape(-1).tolist()
        self.calls.append((ids, kv_cache is not None))
        token, runner_up = self.predictions[len(self.calls) - 1]
        return (
            _logits(token, runner_up=runner_up),
            object(),
            _qk(len(ids), offset=len(self.calls)),
        )


def _engine(decoder, *, heads=((0, 0), (1, 1)), suppress=(), begin_suppress=()):
    model = SimpleNamespace(
        decoder=decoder,
        dims=SimpleNamespace(n_vocab=10, n_text_ctx=32, n_mels=80),
    )
    tokenizer = SimpleNamespace(eos_token_id=9)
    return MLXWhisperEngine(
        model,
        tokenizer,
        {"vocab_size": 10, "eos_token_id": 9, "decoder_start_token_id": 1},
        {
            "suppress_tokens": list(suppress),
            "begin_suppress_tokens": list(begin_suppress),
            "lang_to_id": {"<|en|>": 2},
            "task_to_id": {"transcribe": 3},
            "no_timestamps_token_id": 4,
        },
        alignment_heads=heads,
    )


def _encoded() -> EncodedAudio:
    return EncodedAudio(
        waveform=np.zeros(4, dtype=np.float32),
        mel=mx.zeros((4, 2)),
        features=mx.zeros((1, 3, 4)),
        audio_duration=0.25,
    )


def _softmax(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    values = np.exp(array - array.max())
    return values / values.sum()


def test_attention_row_uses_float32_post_softmax_then_averages_selected_heads() -> None:
    qk = _qk(2)
    row = attention_row_from_cross_qk(qk, [(0, 0), (1, 1)], query_index=1)

    expected = (_softmax([1, 2, 3]) + _softmax([14, 15, 16])) / 2
    np.testing.assert_allclose(row, expected, rtol=1e-6, atol=1e-7)
    assert row.dtype == np.float32


def test_greedy_attention_rows_follow_the_queries_that_predict_emitted_tokens() -> None:
    decoder = ScriptedDecoder([(5, None), (6, None), (9, None)])
    output = _engine(decoder).decode(
        _encoded(),
        [1, 2],
        max_new_tokens=8,
        capture_attention=True,
    )

    assert output.tokens == [5, 6]
    assert output.ended_on_eos
    assert output.attention is not None
    assert output.attention.shape == (2, 3)
    assert output.stop_eot_probability == pytest.approx(1.0)
    # Prefill's final query predicts token 5; the first single-token query
    # predicts token 6.  EOS is not emitted and therefore gets no row.
    np.testing.assert_allclose(output.attention[0], _softmax([2, 3, 4]), rtol=1e-6)
    np.testing.assert_allclose(output.attention[1], _softmax([2, 3, 4]), rtol=1e-6)
    assert decoder.calls == [([1, 2], False), ([5], True), ([6], True)]


def test_redecode_bans_only_the_first_continuation_token() -> None:
    decoder = ScriptedDecoder([(7, 6), (7, None), (9, None)])
    output = _engine(decoder).decode_from_prefix(
        _encoded(),
        [1, 2, 5],
        remaining=4,
        banned_first=[7],
    )

    assert output.tokens == [6, 7]
    assert output.ended_on_eos
    assert decoder.calls == [([1, 2, 5], False), ([6], True), ([7], True)]


def test_generation_config_begin_suppression_is_first_step_only() -> None:
    decoder = ScriptedDecoder([(9, 6), (9, None)])
    output = _engine(decoder, begin_suppress=(9,)).decode(
        _encoded(),
        [1, 2],
        max_new_tokens=3,
    )

    assert output.tokens == [6]
    assert output.ended_on_eos
    assert output.stop_eot_probability == pytest.approx(1.0)
    assert decoder.calls == [([1, 2], False), ([6], True)]


def test_min_new_tokens_temporarily_masks_eot_then_restores_normal_stop() -> None:
    decoder = ScriptedDecoder([(9, 6), (9, None)])
    output = _engine(decoder).decode(
        _encoded(),
        [1, 2],
        max_new_tokens=3,
        min_new_tokens=1,
    )

    assert output.tokens == [6]
    assert output.ended_on_eos
    assert output.stop_eot_probability == pytest.approx(1.0)
    assert decoder.calls == [([1, 2], False), ([6], True)]


def test_decode_computes_eot_softmax_only_when_eos_is_selected(monkeypatch) -> None:
    original_softmax = MODULE.mx.softmax
    calls = 0

    def tracked_softmax(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_softmax(*args, **kwargs)

    monkeypatch.setattr(MODULE.mx, "softmax", tracked_softmax)
    output = _engine(ScriptedDecoder([(5, None), (6, None), (9, None)])).decode(
        _encoded(),
        [1, 2],
        max_new_tokens=8,
    )

    assert output.tokens == [5, 6]
    assert output.ended_on_eos
    assert calls == 1


class TeacherDecoder:
    def __init__(self) -> None:
        self.calls: list[list[int]] = []

    def __call__(self, tokens, _features, kv_cache=None):
        assert kv_cache is None
        ids = np.asarray(tokens).reshape(-1).tolist()
        self.calls.append(ids)
        return _logits(0), None, _qk(len(ids))


def test_teacher_attention_uses_prompt_last_then_each_previous_generated_query() -> (
    None
):
    decoder = TeacherDecoder()
    attention = _engine(decoder, heads=((0, 0),)).attention_for_tokens(
        _encoded(),
        prompt=[1, 2],
        generated=[5, 6, 7],
    )

    assert decoder.calls == [[1, 2, 5, 6]]
    assert attention.shape == (3, 3)
    for row in attention:
        np.testing.assert_allclose(row, _softmax([0, 1, 2]), rtol=1e-6)


def test_eot_probability_teacher_forces_the_repaired_prefix() -> None:
    decoder = TeacherDecoder()
    engine = _engine(decoder)

    probability = engine.eot_probability(
        _encoded(),
        prompt=[1, 2],
        generated=[5, 6, engine.eos_token_id],
    )

    assert decoder.calls == [[1, 2, 5, 6]]
    assert probability == pytest.approx(float(_softmax([20.0] + [-20.0] * 9)[9]))
    assert (
        engine.eot_probability(
            _encoded(),
            prompt=[1, 2],
            generated=[5, 6],
            suppress_tokens=[engine.eos_token_id],
        )
        == 0.0
    )


def test_decode_output_rejects_attention_token_mismatch() -> None:
    with pytest.raises(ValueError, match="one-to-one"):
        DecodeOutput(tokens=[1, 2], attention=np.zeros((1, 3), dtype=np.float32))


def test_decoder_prefix_is_source_compatible() -> None:
    assert _engine(ScriptedDecoder([])).decoder_prefix("en") == [1, 2, 3, 4]
