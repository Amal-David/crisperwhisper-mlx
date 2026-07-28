"""Short-form CrisperWhisper 2.0 inference using an MLX Whisper graph."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_audio.stt import load
from mlx_audio.stt.models.whisper.audio import (
    N_FRAMES,
    N_SAMPLES,
    log_mel_spectrogram,
    pad_or_trim,
)
from mlx_audio.stt.utils import load_audio

Mode = Literal["verbatim", "intended"]


@dataclass(frozen=True)
class WordTimestamp:
    word: str
    start: float
    end: float


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    mode: Mode
    language: str
    tokens: list[int]
    words: list[WordTimestamp] | None
    duration_seconds: float


def _strip_prompt_artifacts(text: str) -> str:
    text = re.sub(r"\[(?:verbatim|intended)_\d+\]", "", text)
    text = re.sub(r"<(?:h|v|c)tx>.*?<e(?:h|v|c)tx>", "", text, flags=re.DOTALL)
    return " ".join(text.split()).strip()


class CrisperWhisperMLX:
    """MLX decoder for converted CrisperWhisper 2.0 weights.

    The first release intentionally supports audio up to 30 seconds. Longform,
    speculative decoding, hotwords, and calibrated word alignment remain gated
    until they have source-relative parity evidence.
    """

    def __init__(self, model: str | Path, *, revision: str | None = None, strict: bool = True):
        model_path = Path(model)
        if not model_path.exists():
            model_path = Path(snapshot_download(repo_id=str(model), revision=revision))
        self.model_path = model_path
        self.model = load(model_path, strict=strict)
        if getattr(self.model, "_processor", None) is None:
            raise RuntimeError("the converted model must include its Hugging Face tokenizer and processor files")
        self.tokenizer = self.model._processor.tokenizer
        self.config = json.loads((model_path / "config.json").read_text())
        self.generation_config = json.loads((model_path / "generation_config.json").read_text())
        heads = self.generation_config.get("alignment_heads")
        if heads:
            self.model.set_alignment_heads(np.asarray(heads, dtype=np.int32))

    def _decoder_prefix(self, language: str) -> list[int]:
        lang_to_id = self.generation_config.get("lang_to_id", {})
        language_id = lang_to_id.get(f"<|{language}|>")
        if language_id is None:
            raise ValueError(f"unsupported or unknown language code: {language}")
        transcribe = self.generation_config.get("task_to_id", {}).get("transcribe", 50359)
        no_timestamps = self.generation_config.get("no_timestamps_token_id", 50363)
        return [
            int(self.config["decoder_start_token_id"]),
            int(language_id),
            int(transcribe),
            int(no_timestamps),
        ]

    def _prompt(self, mode: Mode, language: str) -> list[int]:
        if mode not in ("verbatim", "intended"):
            raise ValueError("mode must be 'verbatim' or 'intended'")
        tags = "".join(f"[{mode}_{index}]" for index in range(1, 6))
        return self.tokenizer.encode(tags, add_special_tokens=False) + self._decoder_prefix(language)

    def _decode(self, audio_features: mx.array, prompt: list[int], max_new_tokens: int) -> list[int]:
        eot = int(self.config["eos_token_id"])
        suppress = [int(token) for token in self.generation_config.get("suppress_tokens", []) if int(token) >= 0]
        mask = mx.zeros((int(self.config["vocab_size"]),), dtype=mx.float32)
        if suppress:
            mask[mx.array(suppress, dtype=mx.int32)] = -mx.inf

        tokens = mx.array([prompt], dtype=mx.int32)
        logits, cache, _ = self.model.decoder(tokens, audio_features)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            scores = logits[0, -1].astype(mx.float32) + mask
            token = int(mx.argmax(scores).item())
            if token == eot:
                break
            generated.append(token)
            step = mx.array([[token]], dtype=mx.int32)
            logits, cache, _ = self.model.decoder(step, audio_features, kv_cache=cache)
        return generated

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        *,
        mode: Mode = "verbatim",
        language: str = "en",
        max_new_tokens: int = 256,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        if word_timestamps:
            raise NotImplementedError("word timestamps are held until CrisperWhisper alignment parity passes")
        waveform = load_audio(str(audio)) if isinstance(audio, (str, Path)) else np.asarray(audio, dtype=np.float32)
        if waveform.ndim != 1:
            raise ValueError("audio must be mono")
        if len(waveform) > 30 * 16_000:
            raise ValueError("v0.1 supports at most 30 seconds; longform parity is not yet established")

        started = time.perf_counter()
        # Match Whisper's short-window frontend: add a full window of waveform
        # silence before taking the first 30 seconds of mel frames. Padding the
        # already-normalized mel with numeric zeros changes the silence floor
        # and can drop words at the beginning/end of short clips.
        mel = log_mel_spectrogram(
            waveform,
            n_mels=self.model.dims.n_mels,
            padding=N_SAMPLES,
        )
        mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
        audio_features = self.model.encoder(mel[None])
        tokens = self._decode(audio_features, self._prompt(mode, language), max_new_tokens)
        mx.eval(audio_features)
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return TranscriptionResult(
            text=_strip_prompt_artifacts(text),
            mode=mode,
            language=language,
            tokens=tokens,
            words=None,
            duration_seconds=time.perf_counter() - started,
        )
