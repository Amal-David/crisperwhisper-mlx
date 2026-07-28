"""Public CrisperWhisper 2.0 MLX inference facade."""

from __future__ import annotations

import json
import re
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .early_eot import recover_early_eot
from .hallucination import repair_token_repetitions
from .longform import (
    EarlyEotConfig,
    LongformConfig,
    chunk_slices,
    context_text,
    monotonize_word_timestamps,
    offset_word_timestamps,
    select_confirmed_words,
)
from .prompt import build_transcription_prompt, build_verbatimize_prompt
from .result import ChunkResult, TranscriptionResult, WordTimestamp
from .speculative import (
    AdaptiveK,
    TokenRemapper,
    resolve_k_policy,
    speculative_decode,
)
from .word_timing import extract_word_timings

Mode = Literal["verbatim", "intended"]
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class _FacadeDecodeOutput:
    tokens: list[int]
    attention: np.ndarray | None = None
    ended_on_eos: bool = False
    stop_eot_probability: float | None = None

    def __post_init__(self) -> None:
        if self.attention is not None and self.attention.shape[0] != len(self.tokens):
            raise ValueError("attention rows must be one-to-one with generated tokens")


def _strip_prompt_artifacts(text: str) -> str:
    text = re.sub(r"\[(?:verbatim|intended)_\d+\]", "", text)
    text = re.sub(r"<(?:h|v|c)tx>.*?<e(?:h|v|c)tx>", "", text, flags=re.DOTALL)
    return " ".join(text.split()).strip()


def _read_json(path: Path, filename: str) -> dict[str, Any]:
    return json.loads((path / filename).read_text(encoding="utf-8"))


class CrisperWhisperMLX:
    """CrisperWhisper transcription, continuation, and Verbatimize on MLX.

    Speculative decoding is disabled unless explicitly requested.  Its public
    implementation is strict target-greedy verification; without a configured
    draft model it is intentionally identical to ordinary target decoding.
    """

    def __init__(
        self,
        model: str | Path,
        *,
        revision: str | None = None,
        strict: bool = True,
        draft_model: str | Path | None = None,
        draft_revision: str | None = None,
        alignment_heads: Sequence[Sequence[int]] | None = None,
    ) -> None:
        self.model_path, self.model = self._load_model(
            model, revision=revision, strict=strict
        )
        processor = getattr(self.model, "_processor", None)
        if processor is None:
            raise RuntimeError(
                "the converted model must include its Hugging Face tokenizer and processor files"
            )
        self.tokenizer = processor.tokenizer
        self.config = _read_json(self.model_path, "config.json")
        self.generation_config = _read_json(self.model_path, "generation_config.json")
        configured_heads = alignment_heads
        if configured_heads is None:
            configured_heads = self.generation_config.get("alignment_heads")
        from .engine import MLXWhisperEngine

        self._engine_type = MLXWhisperEngine
        self.engine = self._engine_type(
            self.model,
            self.tokenizer,
            self.config,
            self.generation_config,
            alignment_heads=configured_heads,
        )

        self.draft_model_path: Path | None = None
        self.draft_model: Any | None = None
        self.draft_engine: MLXWhisperEngine | None = None
        self.draft_tokenizer: Any | None = None
        self._draft_remapper: TokenRemapper | None = None
        # Absence of a draft must never trigger discovery or a download.
        if draft_model is not None:
            draft_path, draft_graph = self._load_model(
                draft_model, revision=draft_revision, strict=strict
            )
            draft_processor = getattr(draft_graph, "_processor", None)
            if draft_processor is None:
                raise RuntimeError(
                    "the draft model must include its tokenizer and processor files"
                )
            draft_tokenizer = draft_processor.tokenizer
            draft_config = _read_json(draft_path, "config.json")
            draft_generation = _read_json(draft_path, "generation_config.json")
            self.draft_model_path = draft_path
            self.draft_model = draft_graph
            self.draft_tokenizer = draft_tokenizer
            self.draft_engine = self._engine_type(
                draft_graph, draft_tokenizer, draft_config, draft_generation
            )
            self._draft_remapper = TokenRemapper(self.tokenizer, draft_tokenizer)

    @staticmethod
    def _load_model(
        model: str | Path, *, revision: str | None, strict: bool
    ) -> tuple[Path, Any]:
        from huggingface_hub import snapshot_download
        from mlx_audio.stt import load

        model_path = Path(model)
        if not model_path.exists():
            model_path = Path(snapshot_download(repo_id=str(model), revision=revision))
        return model_path, load(model_path, strict=strict)

    def _active_engine(self, alignment_heads: Sequence[Sequence[int]] | None) -> Any:
        if alignment_heads is None:
            return self.engine
        return self._engine_type(
            self.model,
            self.tokenizer,
            self.config,
            self.generation_config,
            alignment_heads=alignment_heads,
        )

    @staticmethod
    def _resample(samples: np.ndarray, source_rate: int) -> np.ndarray:
        if (
            isinstance(source_rate, bool)
            or not isinstance(source_rate, int)
            or source_rate <= 0
        ):
            raise ValueError("sr must be a positive integer")
        if source_rate == SAMPLE_RATE or samples.size == 0:
            return samples.astype(np.float32, copy=True)
        import soxr

        return np.asarray(
            soxr.resample(samples, source_rate, SAMPLE_RATE, quality="HQ"),
            dtype=np.float32,
        )

    def _waveform(self, audio: str | Path | np.ndarray, sr: int) -> np.ndarray:
        if isinstance(audio, (str, Path)):
            if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
                raise ValueError("sr must be a positive integer")
            if sr != SAMPLE_RATE:
                raise ValueError(
                    f"sr must be {SAMPLE_RATE} for file inputs; "
                    "file audio is loaded and resampled internally"
                )
            from mlx_audio.stt.utils import load_audio

            waveform = np.asarray(load_audio(str(audio)), dtype=np.float32)
        else:
            waveform = np.asarray(audio, dtype=np.float32)
            if waveform.ndim != 1:
                raise ValueError("audio must be mono")
            waveform = self._resample(waveform, sr)
        if waveform.ndim != 1:
            raise ValueError("audio must be mono")
        if not np.isfinite(waveform).all():
            raise ValueError("audio must contain only finite samples")
        return waveform

    def _warn_hotwords(self, hotwords: Sequence[str] | None) -> None:
        if not any(word.strip() for word in (hotwords or ())):
            return
        checkpoint = " ".join(
            (str(self.model_path), str(self.config.get("_name_or_path", "")))
        ).lower()
        if "_pro" not in checkpoint:
            warnings.warn(
                "Hotwords are accepted for source compatibility, but this non-Pro "
                "checkpoint has no validated hotword-boosting guarantee.",
                UserWarning,
                stacklevel=3,
            )

    @staticmethod
    def _speculative_enabled(value: bool | str) -> bool:
        if value in (False, None):
            return False
        if value is True or value == "strict":
            return True
        raise ValueError(
            "only strict speculative decoding is supported; pass True or 'strict'"
        )

    @staticmethod
    def _validate_budget(engine: Any, prompt: Sequence[int], maximum: int) -> None:
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        limit = int(getattr(engine.model.dims, "n_text_ctx", 0))
        if limit and len(prompt) + maximum > limit:
            raise ValueError(
                f"prompt plus generation budget exceeds the {limit}-token decoder context "
                f"({len(prompt)} + {maximum})"
            )

    def _decode_tokens(
        self,
        engine: Any,
        encoded: Any,
        prompt: list[int],
        *,
        max_new_tokens: int,
        suppress_tokens: Sequence[int] | None,
        capture_attention: bool,
        speculative_decoding: bool | str,
        speculative_k: int | str | None,
        hallucination_mitigation: bool,
        speculative_controller: AdaptiveK | None = None,
    ) -> _FacadeDecodeOutput:
        self._validate_budget(engine, prompt, max_new_tokens)
        use_speculation = self._speculative_enabled(speculative_decoding)

        if use_speculation:

            def target_next(prefix: Sequence[int]) -> int:
                output = engine.decode(
                    encoded,
                    prefix,
                    1,
                    suppress_tokens=suppress_tokens,
                    begin_suppress_tokens=None if len(prefix) == len(prompt) else (),
                )
                return output.tokens[0] if output.tokens else engine.eos_token_id

            draft_propose = None
            if self.draft_engine is not None:
                draft_engine = self.draft_engine
                draft_encoded = draft_engine.encode_waveform(encoded.waveform)

                def draft_propose(prefix: Sequence[int], count: int) -> Sequence[int]:
                    # Full-prefix draft calls avoid the cached multi-token mask hazard.
                    output = draft_engine.decode(
                        draft_encoded,
                        prefix,
                        count,
                        begin_suppress_tokens=(
                            None if len(prefix) == len(prompt) else ()
                        ),
                    )
                    return output.tokens

            tokens = speculative_decode(
                prompt,
                target_next=target_next,
                draft_propose=draft_propose,
                eot_id=engine.eos_token_id,
                max_new_tokens=max_new_tokens,
                remapper=self._draft_remapper,
                k=speculative_k,
                controller=speculative_controller,
            )
            output = _FacadeDecodeOutput(tokens=tokens)
        else:
            output = engine.decode(
                encoded,
                prompt,
                max_new_tokens,
                suppress_tokens=suppress_tokens,
                capture_attention=capture_attention,
            )

        tokens = output.tokens
        changed = False
        if hallucination_mitigation:
            tokens, changed = self._repair_tokens(
                engine,
                encoded,
                prompt,
                tokens,
                max_new_tokens=max_new_tokens,
                suppress_tokens=suppress_tokens,
            )

        attention = output.attention
        if capture_attention and (attention is None or changed):
            attention = engine.attention_for_tokens(encoded, prompt, tokens)
        return _FacadeDecodeOutput(
            tokens=list(tokens),
            attention=attention,
            ended_on_eos=output.ended_on_eos,
            stop_eot_probability=output.stop_eot_probability,
        )

    @staticmethod
    def _repair_tokens(
        engine: Any,
        encoded: Any,
        prompt: Sequence[int],
        tokens: Sequence[int],
        *,
        max_new_tokens: int,
        suppress_tokens: Sequence[int] | None,
    ) -> tuple[list[int], bool]:
        def decode_next(prefix: tuple[int, ...], banned: frozenset[int]) -> int | None:
            continuation = engine.decode_from_prefix(
                encoded,
                [*prompt, *prefix],
                remaining=1,
                banned_first=tuple(banned),
                suppress_tokens=suppress_tokens,
                begin_suppress_tokens=None if not prefix else (),
            )
            return continuation.tokens[0] if continuation.tokens else None

        repair = repair_token_repetitions(
            list(tokens), decode_next, max_length=max_new_tokens
        )
        return repair.tokens, repair.changed

    def _words(
        self,
        encoded: Any,
        output: Any,
        *,
        keep_unplaceable: bool,
    ) -> list[WordTimestamp]:
        if output.attention is None:
            raise ValueError("word timing requires captured cross-attention")
        return extract_word_timings(
            output.tokens,
            output.attention,
            np.asarray(encoded.mel),
            lambda token: self.tokenizer.decode([token], skip_special_tokens=False),
            encoded.audio_duration,
            clip_to_audio=False,
            keep_unplaceable=keep_unplaceable,
        )

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        *,
        mode: Mode = "verbatim",
        language: str = "en",
        hotwords: Sequence[str] | None = None,
        chunk_duration: float = 30.0,
        stride: float = 26.0,
        context_words: int = 12,
        drop_words: int = 2,
        timestamp_aware_drop: bool = True,
        max_new_tokens: int = 256,
        speculative_decoding: bool | str = False,
        speculative_k: int | str | None = "auto",
        hallucination_mitigation: bool = True,
        early_eot_recovery: bool = True,
        word_timestamps: bool = False,
        alignment_heads: Sequence[Sequence[int]] | None = None,
        suppress_tokens: Sequence[int] | None = None,
        temperature_fallback: bool = False,
        longform_strategy: str = "continuation",
        sr: int = SAMPLE_RATE,
    ) -> TranscriptionResult:
        """Transcribe short audio or source-style continuation longform audio."""

        if temperature_fallback:
            raise NotImplementedError(
                "temperature_fallback=True is not supported by the greedy MLX facade"
            )
        if longform_strategy != "continuation":
            raise ValueError("longform_strategy must be 'continuation'")
        started = time.perf_counter()
        waveform = self._waveform(audio, sr)
        duration = float(waveform.size) / SAMPLE_RATE
        engine = self._active_engine(alignment_heads)
        decoder_prefix = engine.decoder_prefix(language)
        self._warn_hotwords(hotwords)
        speculation_active = self._speculative_enabled(speculative_decoding)
        speculative_controller = (
            AdaptiveK(resolve_k_policy(speculative_k)) if speculation_active else None
        )

        # Continuation is reserved for audio beyond Whisper's encoder window.
        if waveform.size <= 30 * SAMPLE_RATE:
            prompt = build_transcription_prompt(
                self.tokenizer,
                decoder_prefix,
                mode=mode,
                hotwords=hotwords,
            )
            encoded = engine.encode_waveform(waveform)
            output = self._decode_tokens(
                engine,
                encoded,
                prompt,
                max_new_tokens=max_new_tokens,
                suppress_tokens=suppress_tokens,
                capture_attention=word_timestamps,
                speculative_decoding=speculative_decoding,
                speculative_k=speculative_k,
                hallucination_mitigation=hallucination_mitigation,
                speculative_controller=speculative_controller,
            )
            words = (
                self._words(encoded, output, keep_unplaceable=False)
                if word_timestamps
                else None
            )
            text = _strip_prompt_artifacts(
                self.tokenizer.decode(output.tokens, skip_special_tokens=True)
            )
            return TranscriptionResult(
                text=text,
                language=language,
                mode=mode,
                duration=duration,
                processing_time=time.perf_counter() - started,
                words=words,
                tokens=output.tokens,
            )

        config = LongformConfig(
            chunk_duration=chunk_duration,
            stride=stride,
            context_words=context_words,
            drop_words=drop_words,
            max_new_tokens=max_new_tokens,
            timestamp_aware_drop=timestamp_aware_drop,
            temperature_fallback=False,
            early_eot=EarlyEotConfig(enabled=early_eot_recovery),
        )
        confirmed: list[str] = []
        chunks: list[ChunkResult] = []
        global_words: list[WordTimestamp] = []
        all_tokens: list[int] = []
        if speculation_active and early_eot_recovery:
            warnings.warn(
                "early-EOT recovery is skipped when speculative decoding is active",
                UserWarning,
                stacklevel=2,
            )
        need_timing = (
            word_timestamps
            or timestamp_aware_drop
            or (early_eot_recovery and not speculation_active)
        )

        for chunk in chunk_slices(waveform.size, config):
            prior_context = context_text(confirmed, config.context_words)
            prompt = build_transcription_prompt(
                self.tokenizer,
                decoder_prefix,
                mode=mode,
                context=prior_context,
                hotwords=hotwords,
            )
            encoded = engine.encode_waveform(
                waveform[chunk.start_sample : chunk.end_sample]
            )
            output = self._decode_tokens(
                engine,
                encoded,
                prompt,
                max_new_tokens=max_new_tokens,
                suppress_tokens=suppress_tokens,
                capture_attention=need_timing,
                speculative_decoding=speculative_decoding,
                speculative_k=speculative_k,
                hallucination_mitigation=hallucination_mitigation,
                speculative_controller=speculative_controller,
            )
            local_words: list[WordTimestamp] | None = None
            if need_timing:
                local_words = self._words(encoded, output, keep_unplaceable=True)
                if early_eot_recovery and not speculation_active:
                    original_tokens = output.tokens

                    def force_continuation(
                        minimum: int,
                        _encoded: Any = encoded,
                        _prompt: list[int] = prompt,
                    ) -> tuple[Sequence[int], float | None]:
                        forced = engine.decode(
                            _encoded,
                            _prompt,
                            max_new_tokens,
                            suppress_tokens=suppress_tokens,
                            min_new_tokens=min(minimum, max_new_tokens),
                        )
                        return forced.tokens, forced.stop_eot_probability

                    recovered = recover_early_eot(
                        original_tokens,
                        encoded.mel,
                        word_timings=local_words,
                        is_last=chunk.is_last,
                        eot_token_id=engine.eos_token_id,
                        eot_probability=lambda _encoded=encoded, _prompt=prompt, _tokens=output.tokens, _suppress_tokens=suppress_tokens: (
                            engine.eot_probability(
                                _encoded,
                                _prompt,
                                _tokens,
                                suppress_tokens=_suppress_tokens,
                            )
                        ),
                        force_continuation=force_continuation,
                        config=config.early_eot,
                    )
                    if recovered is not original_tokens:
                        recovered_tokens = list(recovered)
                        while (
                            recovered_tokens
                            and recovered_tokens[-1] == engine.eos_token_id
                        ):
                            recovered_tokens.pop()
                        if hallucination_mitigation:
                            recovered_tokens, _ = self._repair_tokens(
                                engine,
                                encoded,
                                prompt,
                                recovered_tokens,
                                max_new_tokens=max_new_tokens,
                                suppress_tokens=suppress_tokens,
                            )
                        attention = engine.attention_for_tokens(
                            encoded, prompt, recovered_tokens
                        )
                        output = _FacadeDecodeOutput(
                            tokens=recovered_tokens,
                            attention=attention,
                            ended_on_eos=True,
                        )
                        local_words = self._words(
                            encoded, output, keep_unplaceable=True
                        )
                word_texts = [word.word for word in local_words]
                kept = select_confirmed_words(
                    word_texts,
                    config=config,
                    is_last=chunk.is_last,
                    word_timestamps=local_words,
                )
            else:
                decoded = _strip_prompt_artifacts(
                    self.tokenizer.decode(output.tokens, skip_special_tokens=True)
                )
                word_texts = decoded.split()
                kept = select_confirmed_words(
                    word_texts, config=config, is_last=chunk.is_last
                )

            all_tokens.extend(output.tokens)
            keep_count = len(kept)
            confirmed.extend(kept)
            if word_timestamps and local_words is not None:
                global_words.extend(
                    offset_word_timestamps(local_words[:keep_count], chunk.start_sec)
                )
            chunk_text = " ".join(kept)
            chunks.append(
                ChunkResult(
                    chunk_idx=chunk.index,
                    start_sec=chunk.start_sec,
                    end_sec=chunk.end_sec,
                    text=chunk_text,
                    context=prior_context,
                    is_last=chunk.is_last,
                )
            )

        return TranscriptionResult(
            text=" ".join(confirmed).strip(),
            language=language,
            mode=mode,
            duration=duration,
            processing_time=time.perf_counter() - started,
            chunks=chunks,
            words=monotonize_word_timestamps(global_words) if word_timestamps else None,
            tokens=all_tokens,
        )

    def verbatimize(
        self,
        audio: str | Path | np.ndarray,
        transcript: str,
        *,
        language: str = "en",
        max_new_tokens: int = 256,
        hallucination_mitigation: bool = True,
        word_timestamps: bool = False,
        alignment_heads: Sequence[Sequence[int]] | None = None,
        suppress_tokens: Sequence[int] | None = None,
        sr: int = SAMPLE_RATE,
    ) -> TranscriptionResult:
        """Recover a verbatim transcript conditioned on an intended transcript."""

        started = time.perf_counter()
        waveform = self._waveform(audio, sr)
        original_duration = float(waveform.size) / SAMPLE_RATE
        if waveform.size > 30 * SAMPLE_RATE:
            warnings.warn(
                "Verbatimize supports one 30-second window; audio was truncated to 30 seconds",
                UserWarning,
                stacklevel=2,
            )
            waveform = waveform[: 30 * SAMPLE_RATE]
        engine = self._active_engine(alignment_heads)
        prompt = build_verbatimize_prompt(
            self.tokenizer, engine.decoder_prefix(language), transcript
        )
        encoded = engine.encode_waveform(waveform)
        output = self._decode_tokens(
            engine,
            encoded,
            prompt,
            max_new_tokens=max_new_tokens,
            suppress_tokens=suppress_tokens,
            capture_attention=word_timestamps,
            speculative_decoding=False,
            speculative_k="auto",
            hallucination_mitigation=hallucination_mitigation,
            speculative_controller=None,
        )
        words = (
            self._words(encoded, output, keep_unplaceable=False)
            if word_timestamps
            else None
        )
        return TranscriptionResult(
            text=_strip_prompt_artifacts(
                self.tokenizer.decode(output.tokens, skip_special_tokens=True)
            ),
            language=language,
            mode="verbatimize",
            duration=original_duration,
            processing_time=time.perf_counter() - started,
            words=words,
            tokens=output.tokens,
        )


CrisperWhisperModel = CrisperWhisperMLX


__all__ = ["CrisperWhisperMLX", "CrisperWhisperModel"]
