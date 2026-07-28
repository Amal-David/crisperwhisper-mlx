from __future__ import annotations

import json
import sys
from types import ModuleType

import pytest

from crisperwhisper_mlx import cli
from crisperwhisper_mlx.result import ChunkResult, TranscriptionResult, WordTimestamp


def test_cli_serializes_nested_dataclasses_and_routes_verbatimize(
    monkeypatch, capsys
) -> None:
    calls: list[tuple[str, str]] = []

    class FakeModel:
        def __init__(self, model, **kwargs) -> None:
            assert model == "converted"

        def verbatimize(self, audio, transcript, **kwargs) -> TranscriptionResult:
            calls.append((audio, transcript))
            return TranscriptionResult(
                text="hello",
                language="en",
                mode="verbatimize",
                duration=1.0,
                processing_time=0.2,
                chunks=[ChunkResult(0, 0.0, 1.0, "hello", is_last=True)],
                words=[WordTimestamp("hello", 0.0, 0.5)],
                tokens=[7],
            )

    fake_module = ModuleType("crisperwhisper_mlx.model")
    fake_module.CrisperWhisperMLX = FakeModel
    monkeypatch.setitem(sys.modules, "crisperwhisper_mlx.model", fake_module)

    cli.main(["clip.wav", "--model", "converted", "--verbatimize", "intended"])
    payload = json.loads(capsys.readouterr().out)
    assert calls == [("clip.wav", "intended")]
    assert payload["mode"] == "verbatimize"
    assert payload["chunks"][0]["is_last"] is True
    assert payload["words"][0] == {"word": "hello", "start": 0.0, "end": 0.5}


@pytest.mark.parametrize("value", ["0", "-1", "not-an-integer"])
def test_cli_rejects_invalid_speculative_k_before_loading_model(value) -> None:
    with pytest.raises(SystemExit):
        cli.main(
            [
                "clip.wav",
                "--model",
                "converted",
                "--speculative-k",
                value,
            ]
        )
