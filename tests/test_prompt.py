from __future__ import annotations

import sys
from collections.abc import Sequence
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

# Load this pure module without executing crisperwhisper_mlx.__init__, which
# imports the MLX model graph and requires a usable Metal runtime at collection
# time. Prompt construction must remain testable without model dependencies.
_PROMPT_PATH = Path(__file__).parents[1] / "src" / "crisperwhisper_mlx" / "prompt.py"
_SPEC = spec_from_file_location("crisperwhisper_mlx.prompt", _PROMPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_PROMPT_MODULE = module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _PROMPT_MODULE
_SPEC.loader.exec_module(_PROMPT_MODULE)

build_transcription_prompt = _PROMPT_MODULE.build_transcription_prompt
build_verbatimize_prompt = _PROMPT_MODULE.build_verbatimize_prompt
validate_no_reserved_markers = _PROMPT_MODULE.validate_no_reserved_markers


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def encode(self, text: str, *, add_special_tokens: bool) -> Sequence[int]:
        self.calls.append((text, add_special_tokens))
        # Stable sentinels make it easy to prove that the decoder prefix is
        # appended after, rather than tokenized with, the control prompt.
        return [7000, len(text)]


def test_transcription_prompt_matches_training_order_and_keeps_hotword_text() -> None:
    tokenizer = FakeTokenizer()
    decoder_prefix = (50258, 50259, 50359, 50363)

    prompt = build_transcription_prompt(
        tokenizer,
        decoder_prefix,
        mode="verbatim",
        context="the previous phrase",
        hotwords=["  Nyra Health  ", " ", "C++", "C++"],
    )

    assert tokenizer.calls == [
        (
            (
                "[verbatim_1][verbatim_2][verbatim_3][verbatim_4][verbatim_5]"
                " <ctx> the previous phrase <ectx>"
                " <htx>   Nyra Health   C++ C++ <ehtx>"
            ),
            False,
        )
    ]
    assert prompt == [7000, len(tokenizer.calls[0][0]), *decoder_prefix]
    assert prompt[-len(decoder_prefix) :] == list(decoder_prefix)


def test_intended_prompt_without_optional_controls_has_exact_five_tags() -> None:
    tokenizer = FakeTokenizer()

    prompt = build_transcription_prompt(
        tokenizer,
        [1, 2, 3, 4],
        mode="intended",
        context="",
        hotwords=["", "\t"],
    )

    assert tokenizer.calls == [
        (
            "[intended_1][intended_2][intended_3][intended_4][intended_5]",
            False,
        )
    ]
    assert prompt == [7000, 60, 1, 2, 3, 4]


def test_unknown_mode_is_rejected_before_tokenization() -> None:
    tokenizer = FakeTokenizer()

    with pytest.raises(
        ValueError,
        match=r"Unknown mode: 'summary'.*'verbatim' or 'intended'",
    ):
        build_transcription_prompt(tokenizer, [1, 2, 3, 4], mode="summary")  # type: ignore[arg-type]

    assert tokenizer.calls == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("context", "safe <ehtx> injected"),
        ("hotword", "name <ctx> injected"),
        ("transcript", "clean [verbatim_5] injected"),
    ],
)
def test_public_safe_default_rejects_reserved_marker_injection(
    field: str,
    value: str,
) -> None:
    tokenizer = FakeTokenizer()

    with pytest.raises(ValueError, match="reserved prompt marker"):
        if field == "context":
            build_transcription_prompt(tokenizer, [1, 2, 3, 4], context=value)
        elif field == "hotword":
            build_transcription_prompt(tokenizer, [1, 2, 3, 4], hotwords=[value])
        else:
            build_verbatimize_prompt(tokenizer, [1, 2, 3, 4], value)

    assert tokenizer.calls == []


def test_reserved_marker_validation_can_be_explicitly_bypassed_for_oracle_use() -> None:
    tokenizer = FakeTokenizer()

    build_transcription_prompt(
        tokenizer,
        [1, 2, 3, 4],
        context="literal <ctx> marker",
        allow_reserved_markers=True,
    )

    assert "<ctx> literal <ctx> marker <ectx>" in tokenizer.calls[0][0]


def test_verbatimize_uses_verbatim_tags_stripped_transcript_and_prefix_last() -> None:
    tokenizer = FakeTokenizer()
    decoder_prefix = [91, 92, 93, 94]

    prompt = build_verbatimize_prompt(
        tokenizer,
        decoder_prefix,
        "  This is the intended transcript.  ",
    )

    assert tokenizer.calls == [
        (
            (
                "[verbatim_1][verbatim_2][verbatim_3][verbatim_4][verbatim_5]"
                " <vtx> This is the intended transcript. <evtx>"
            ),
            False,
        )
    ]
    assert prompt == [7000, len(tokenizer.calls[0][0]), *decoder_prefix]


def test_marker_validator_accepts_ordinary_brackets_and_angle_brackets() -> None:
    validate_no_reserved_markers("[speaker 1] 2 < 3 and 5 > 4")
