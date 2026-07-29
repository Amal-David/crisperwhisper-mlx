from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import crisperwhisper_mlx.model as model_module
from crisperwhisper_mlx.model import CrisperWhisperMLX


def decode_output(tokens, attention=None, *, stop_eot_probability=0.2):
    return SimpleNamespace(
        tokens=list(tokens),
        attention=attention,
        ended_on_eos=False,
        stop_eot_probability=stop_eot_probability,
    )


class FakeTokenizer:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        self.prompts.append(text)
        return [50 + len(self.prompts)]

    def decode(self, tokens, *, skip_special_tokens: bool) -> str:
        pieces = {4: "one", 5: " two", 6: " three", 7: " four"}
        return "".join(pieces.get(int(token), "") for token in tokens)


class FakeEngine:
    eos_token_id = 9

    def __init__(self, outputs: list[list[int]]) -> None:
        self.outputs = list(outputs)
        self.model = SimpleNamespace(dims=SimpleNamespace(n_text_ctx=1024))
        self.decode_calls: list[tuple[list[int], dict]] = []
        self.attention_calls: list[list[int]] = []
        self.eot_probability_calls: list[list[int]] = []

    def decoder_prefix(self, language: str) -> list[int]:
        assert language == "en"
        return [1, 2, 3, 4]

    def encode_waveform(self, waveform) -> SimpleNamespace:
        values = np.asarray(waveform, dtype=np.float32)
        return SimpleNamespace(
            waveform=values,
            mel=np.zeros((80, 10), dtype=np.float32),
            features=np.zeros((1, 10, 4), dtype=np.float32),
            audio_duration=len(values) / 16_000,
        )

    def decode(self, encoded, prompt, max_new_tokens, **kwargs):
        self.decode_calls.append((list(prompt), dict(kwargs)))
        tokens = self.outputs.pop(0)
        attention = None
        if kwargs.get("capture_attention"):
            attention = np.full((len(tokens), 10), 0.1, dtype=np.float32)
        return decode_output(tokens, attention)

    def decode_from_prefix(self, *args, **kwargs):
        return decode_output([])

    def attention_for_tokens(self, encoded, prompt, tokens) -> np.ndarray:
        self.attention_calls.append(list(tokens))
        return np.full((len(tokens), 10), 0.1, dtype=np.float32)

    def eot_probability(self, encoded, prompt, tokens, **kwargs) -> float:
        self.eot_probability_calls.append(list(tokens))
        return 0.2


def facade(outputs: list[list[int]]) -> CrisperWhisperMLX:
    value = CrisperWhisperMLX.__new__(CrisperWhisperMLX)
    value.model_path = Path("nyrahealth/crisperwhisper-small")
    value.model = SimpleNamespace()
    value.tokenizer = FakeTokenizer()
    value.config = {}
    value.generation_config = {}
    value.engine = FakeEngine(outputs)
    value._engine_type = FakeEngine
    value.draft_engine = None
    value.draft_model = None
    value.draft_model_path = None
    value.draft_tokenizer = None
    value._draft_remapper = None
    return value


def test_short_and_strictly_over_30_seconds_route_differently() -> None:
    short = facade([[4, 5]])
    short_result = short.transcribe(
        np.zeros(30 * 16_000, dtype=np.float32),
        hallucination_mitigation=False,
    )
    assert short_result.chunks is None
    assert short_result.duration == 30.0
    assert short_result.processing_time >= 0

    long = facade([[4, 5, 6, 7], [6, 7]])
    long_result = long.transcribe(
        np.zeros(31 * 16_000, dtype=np.float32),
        timestamp_aware_drop=False,
        early_eot_recovery=False,
        hallucination_mitigation=False,
    )
    assert long_result.text == "one two three four"
    assert long_result.chunks is not None
    assert [chunk.context for chunk in long_result.chunks] == [None, "one two"]
    assert [chunk.text for chunk in long_result.chunks] == ["one two", "three four"]


def test_hotwords_warn_on_small_checkpoint_and_follow_context_in_prompt() -> None:
    value = facade([[4]])
    with pytest.warns(UserWarning, match="non-Pro"):
        value.transcribe(
            np.zeros(10, dtype=np.float32),
            hotwords=["Nyra"],
            hallucination_mitigation=False,
        )
    prompt = value.tokenizer.prompts[0]
    assert "<htx> Nyra <ehtx>" in prompt


def test_hotword_pro_detection_does_not_match_unrelated_path_text() -> None:
    value = facade([[4]])
    value.model_path = Path("project/crisperwhisper-small")
    with pytest.warns(UserWarning, match="non-Pro"):
        value.transcribe(
            np.zeros(10, dtype=np.float32),
            hotwords=["Nyra"],
            hallucination_mitigation=False,
        )


def test_hotwords_do_not_warn_for_pro_checkpoint() -> None:
    value = facade([[4]])
    value.model_path = Path("nyrahealth/CrisperWhisper2.0_pro")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value.transcribe(
            np.zeros(10, dtype=np.float32),
            hotwords=["Nyra"],
            hallucination_mitigation=False,
        )
    assert not [item for item in caught if "non-Pro" in str(item.message)]


def test_file_inputs_reject_a_caller_sample_rate_other_than_16khz() -> None:
    value = facade([[4]])

    with pytest.raises(ValueError, match="sr must be 16000 for file inputs"):
        value._waveform(Path("audio.wav"), 8_000)


def test_no_draft_speculative_path_is_exact_target_greedy() -> None:
    value = facade([[4], [5], []])
    result = value.transcribe(
        np.zeros(10, dtype=np.float32),
        speculative_decoding=True,
        hallucination_mitigation=False,
    )
    assert result.tokens == [4, 5]
    assert result.text == "one two"
    assert value.engine.decode_calls[0][1]["begin_suppress_tokens"] is None
    assert value.engine.decode_calls[1][1]["begin_suppress_tokens"] == ()


def test_adaptive_speculative_k_persists_across_chunks_and_resets_per_audio(
    monkeypatch,
) -> None:
    value = facade([])
    observations: list[tuple[int, int]] = []

    def fake_speculative_decode(prompt, **kwargs):
        controller = kwargs["controller"]
        observations.append((id(controller), controller.current))
        controller.update(True)
        return [4]

    monkeypatch.setattr(model_module, "speculative_decode", fake_speculative_decode)
    value.transcribe(
        np.zeros(31 * 16_000, dtype=np.float32),
        speculative_decoding=True,
        timestamp_aware_drop=False,
        early_eot_recovery=False,
        hallucination_mitigation=False,
    )
    value.transcribe(
        np.zeros(10, dtype=np.float32),
        speculative_decoding=True,
        hallucination_mitigation=False,
    )

    assert observations[0][0] == observations[1][0]
    assert [current for _, current in observations[:2]] == [8, 10]
    assert observations[2][0] != observations[0][0]
    assert observations[2][1] == 8


def test_repair_token_change_recovers_teacher_attention(monkeypatch) -> None:
    value = facade([[4, 4]])
    outcome = SimpleNamespace(tokens=[4, 5], changed=True)
    monkeypatch.setattr(
        model_module, "repair_token_repetitions", lambda *a, **k: outcome
    )

    encoded = value.engine.encode_waveform(np.zeros(10, dtype=np.float32))
    output = value._decode_tokens(
        value.engine,
        encoded,
        [1, 2],
        max_new_tokens=8,
        suppress_tokens=None,
        capture_attention=True,
        speculative_decoding=False,
        speculative_k="auto",
        hallucination_mitigation=True,
    )
    assert output.tokens == [4, 5]
    assert output.attention is not None and output.attention.shape[0] == 2
    assert value.engine.attention_calls == [[4, 5]]


def test_word_timing_rejects_attention_row_mismatch() -> None:
    value = facade([])
    encoded = value.engine.encode_waveform(np.zeros(10, dtype=np.float32))
    with pytest.raises(ValueError, match="one-to-one"):
        value._words(
            encoded,
            decode_output([4, 5], np.ones((1, 10), dtype=np.float32)),
            keep_unplaceable=False,
        )


def test_word_timing_keeps_full_padded_window(monkeypatch) -> None:
    value = facade([])
    encoded = value.engine.encode_waveform(np.zeros(10, dtype=np.float32))
    seen = {}

    def fake_extract(*args, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(model_module, "extract_word_timings", fake_extract)
    value._words(
        encoded,
        decode_output([4], np.ones((1, 10), dtype=np.float32)),
        keep_unplaceable=True,
    )
    assert seen["clip_to_audio"] is False
    assert seen["keep_unplaceable"] is True


def test_ndarray_sr_uses_soxr_hq(monkeypatch) -> None:
    value = facade([])
    calls = []

    class FakeSoxr:
        @staticmethod
        def resample(samples, source_rate, target_rate, *, quality):
            calls.append((source_rate, target_rate, quality))
            return np.zeros(4, dtype=np.float32)

    monkeypatch.setitem(__import__("sys").modules, "soxr", FakeSoxr)
    waveform = value._waveform(np.zeros(8, dtype=np.float32), 32_000)
    assert waveform.shape == (4,)
    assert calls == [(32_000, 16_000, "HQ")]


def test_longform_early_eot_forces_redecode_and_strips_eot(monkeypatch) -> None:
    value = facade([[4], [4, 5], [6]])
    recover_calls = []

    def fake_words(encoded, output, *, keep_unplaceable):
        return [
            model_module.WordTimestamp(
                value.tokenizer.decode([token], skip_special_tokens=True), 0.0, 0.1
            )
            for token in output.tokens
        ]

    def fake_recover(original, mel, **kwargs):
        recover_calls.append(list(original))
        assert kwargs["eot_probability"]() == 0.2
        if len(recover_calls) == 1:
            forced, probability = kwargs["force_continuation"](2)
            assert forced == [4, 5]
            assert probability == 0.2
            return [*forced, kwargs["eot_token_id"]]
        return original

    monkeypatch.setattr(value, "_words", fake_words)
    monkeypatch.setattr(model_module, "recover_early_eot", fake_recover)
    result = value.transcribe(
        np.zeros(31 * 16_000, dtype=np.float32),
        hallucination_mitigation=False,
    )
    assert recover_calls == [[4], [6]]
    assert result.tokens == [4, 5, 6]
    assert 9 not in result.tokens
    assert value.engine.decode_calls[1][1]["min_new_tokens"] == 2
    assert value.engine.eot_probability_calls == [[4], [6]]


def test_longform_early_eot_rescores_repaired_tokens(monkeypatch) -> None:
    value = facade([[4, 4], [6]])

    def fake_repair(engine, encoded, prompt, tokens, **kwargs):
        return ([4, 5], True) if tokens == [4, 4] else (list(tokens), False)

    def fake_words(encoded, output, *, keep_unplaceable):
        return [model_module.WordTimestamp("word", 0.0, 0.1) for _ in output.tokens]

    def fake_recover(original, mel, **kwargs):
        kwargs["eot_probability"]()
        return original

    monkeypatch.setattr(value, "_repair_tokens", fake_repair)
    monkeypatch.setattr(value, "_words", fake_words)
    monkeypatch.setattr(model_module, "recover_early_eot", fake_recover)
    value.transcribe(np.zeros(31 * 16_000, dtype=np.float32))

    assert value.engine.eot_probability_calls[0] == [4, 5]


def test_verbatimize_uses_vtx_prompt_and_source_mode() -> None:
    value = facade([[4, 5]])
    result = value.verbatimize(
        np.zeros(10, dtype=np.float32),
        "the intended transcript",
        hallucination_mitigation=False,
    )
    assert result.mode == "verbatimize"
    assert "<vtx> the intended transcript <evtx>" in value.tokenizer.prompts[0]
