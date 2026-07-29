"""Low-level, correctness-first MLX Whisper inference primitives.

The engine deliberately wraps an already-loaded MLX-Audio Whisper graph.  It
does not own model loading and it does not implement higher-level transcript
policy.  In particular, cached decoding only ever feeds one token at a time:
MLX-Audio 0.4.6's decoder causal mask is not offset-aware for cached,
multi-token inputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

# Stable Whisper frontend constants.  The feature functions themselves are
# imported lazily by ``encode_waveform`` so pure decoder-policy tests do not
# initialize MLX-Audio's full model stack (or a Metal device) at import time.
SAMPLE_RATE = 16_000
N_SAMPLES = 30 * SAMPLE_RATE
N_FRAMES = 3_000


@dataclass(frozen=True)
class EncodedAudio:
    """A mono waveform and its full Whisper-window representation."""

    waveform: np.ndarray
    mel: Any
    features: Any
    audio_duration: float


@dataclass(frozen=True)
class DecodeOutput:
    """Generated tokens, plus optional one-row-per-token cross-attention."""

    tokens: list[int]
    attention: np.ndarray | None = None
    ended_on_eos: bool = False
    stop_eot_probability: float | None = None

    def __post_init__(self) -> None:
        if self.attention is not None:
            if self.attention.ndim != 2:
                raise ValueError("attention must have shape [tokens, encoder_frames]")
            if self.attention.shape[0] != len(self.tokens):
                raise ValueError(
                    "attention rows must be one-to-one with generated tokens "
                    f"({self.attention.shape[0]} rows for {len(self.tokens)} tokens)"
                )


def _normalise_heads(heads: Any) -> tuple[tuple[int, int], ...]:
    if heads is None:
        return ()
    if hasattr(heads, "tolist"):
        heads = heads.tolist()
    result: list[tuple[int, int]] = []
    for value in heads:
        if len(value) != 2:
            raise ValueError("each alignment head must be a (layer, head) pair")
        layer, head = (int(value[0]), int(value[1]))
        if layer < 0 or head < 0:
            raise ValueError("alignment head indices must be non-negative")
        result.append((layer, head))
    return tuple(result)


def attention_row_from_cross_qk(
    cross_qk: Sequence[Any],
    heads: Sequence[tuple[int, int]],
    *,
    query_index: int = -1,
) -> np.ndarray:
    """Select, post-softmax, and average one cross-attention query row.

    MLX-Audio returns raw, already-scaled QK logits for each decoder layer with
    shape ``[batch, heads, queries, encoder_frames]``.  Whisper alignment uses
    post-softmax probabilities, so conversion to float32 happens *before* the
    precise softmax.  The batch dimension is intentionally fixed at zero: this
    engine's public decoding contract is one utterance at a time.
    """

    selected = []
    for layer, head in heads:
        if layer >= len(cross_qk) or cross_qk[layer] is None:
            raise ValueError(
                f"cross-attention is unavailable for decoder layer {layer}"
            )
        qk = cross_qk[layer]
        if getattr(qk, "ndim", None) != 4:
            raise ValueError(
                "cross-attention QK must have shape [batch, heads, queries, frames]"
            )
        if head >= qk.shape[1]:
            raise ValueError(f"decoder layer {layer} has no attention head {head}")
        selected.append(qk[0, head, query_index])
    if not selected:
        raise ValueError("at least one alignment head is required to collect attention")

    logits = mx.stack(selected, axis=0).astype(mx.float32)
    probabilities = mx.softmax(logits, axis=-1, precise=True)
    row = mx.mean(probabilities, axis=0).astype(mx.float32)
    mx.eval(row)
    return np.asarray(row, dtype=np.float32).copy()


class MLXWhisperEngine:
    """Reusable greedy inference around an already-loaded MLX Whisper model."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: dict[str, Any],
        generation_config: dict[str, Any] | None = None,
        *,
        alignment_heads: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = dict(config)
        self.generation_config = dict(generation_config or {})

        configured_heads: Any = alignment_heads
        if configured_heads is None:
            configured_heads = self.generation_config.get("alignment_heads")
        if configured_heads is None:
            configured_heads = getattr(model, "alignment_heads", None)
        self.alignment_heads = _normalise_heads(configured_heads)

        eos = self.config.get("eos_token_id", getattr(tokenizer, "eos_token_id", None))
        if eos is None:
            eos = getattr(tokenizer, "eot", None)
        if eos is None:
            raise ValueError("config or tokenizer must provide an EOS token id")
        self.eos_token_id = int(eos)

        vocab_size = self.config.get("vocab_size", getattr(model.dims, "n_vocab", None))
        if vocab_size is None:
            raise ValueError("config or model dimensions must provide vocabulary size")
        self.vocab_size = int(vocab_size)

    def decoder_prefix(
        self,
        language: str = "en",
        *,
        task: str = "transcribe",
        no_timestamps: bool = True,
    ) -> list[int]:
        """Build the Hugging Face-compatible Whisper decoder prefix."""

        language_id = self.generation_config.get("lang_to_id", {}).get(
            f"<|{language}|>"
        )
        if language_id is None:
            raise ValueError(f"unsupported or unknown language code: {language}")
        task_id = self.generation_config.get("task_to_id", {}).get(task)
        if task_id is None:
            raise ValueError(f"unsupported or unknown task: {task}")
        start_id = self.config.get("decoder_start_token_id")
        if start_id is None:
            raise ValueError("config must provide decoder_start_token_id")

        prefix = [int(start_id), int(language_id), int(task_id)]
        if no_timestamps:
            token = self.generation_config.get("no_timestamps_token_id")
            if token is None:
                raise ValueError(
                    "generation config must provide no_timestamps_token_id"
                )
            prefix.append(int(token))
        return prefix

    def encode_waveform(self, waveform: np.ndarray | Sequence[float]) -> EncodedAudio:
        """Create a full padded mel window and encoder features for mono audio."""

        from mlx_audio.stt.models.whisper.audio import (
            log_mel_spectrogram,
            pad_or_trim,
        )

        samples = np.asarray(waveform, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("waveform must be mono")
        if samples.size > N_SAMPLES:
            raise ValueError("waveform exceeds Whisper's 30-second encoder window")
        if not np.isfinite(samples).all():
            raise ValueError("waveform must contain only finite samples")

        mel = log_mel_spectrogram(
            samples,
            n_mels=int(self.model.dims.n_mels),
            padding=N_SAMPLES,
        )
        mel = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
        features = self.model.encoder(mel[None])
        mx.eval(mel, features)
        return EncodedAudio(
            waveform=samples.copy(),
            mel=mel,
            features=features,
            audio_duration=float(samples.size) / SAMPLE_RATE,
        )

    def decode(
        self,
        encoded: EncodedAudio,
        prompt: Sequence[int],
        max_new_tokens: int,
        suppress_tokens: Sequence[int] | None = None,
        begin_suppress_tokens: Sequence[int] | None = None,
        min_new_tokens: int = 0,
        capture_attention: bool = False,
    ) -> DecodeOutput:
        """Greedily decode from ``prompt`` using single-token cached steps."""

        return self._decode_continuation(
            encoded,
            prompt,
            max_new_tokens,
            suppress_tokens=suppress_tokens,
            begin_suppress_tokens=begin_suppress_tokens,
            min_new_tokens=min_new_tokens,
            banned_first=(),
            capture_attention=capture_attention,
        )

    def decode_from_prefix(
        self,
        encoded: EncodedAudio,
        full_prefix: Sequence[int],
        remaining: int,
        banned_first: Sequence[int] = (),
        *,
        suppress_tokens: Sequence[int] | None = None,
        begin_suppress_tokens: Sequence[int] | None = None,
        min_new_tokens: int = 0,
        capture_attention: bool = False,
    ) -> DecodeOutput:
        """Re-decode a continuation, applying ``banned_first`` for one token only.

        ``full_prefix`` includes both the original decoder prompt and any
        generated tokens retained by hallucination repair.  It is re-prefilled
        without a cache, then all subsequent cached calls contain exactly one
        token.
        """

        return self._decode_continuation(
            encoded,
            full_prefix,
            remaining,
            suppress_tokens=suppress_tokens,
            begin_suppress_tokens=begin_suppress_tokens,
            min_new_tokens=min_new_tokens,
            banned_first=banned_first,
            capture_attention=capture_attention,
        )

    def attention_for_tokens(
        self,
        encoded: EncodedAudio,
        prompt: Sequence[int],
        generated: Sequence[int],
    ) -> np.ndarray:
        """Recover prediction-aligned attention with one uncached teacher pass.

        Query ``prompt[-1]`` predicts generated token zero; query
        ``generated[i - 1]`` predicts generated token ``i``.  The final
        generated token is therefore intentionally not fed to the decoder.
        This uncached pass has an offset of zero and avoids the MLX-Audio 0.4.6
        cached multi-token causal-mask bug.
        """

        prefix = self._validate_prefix(prompt)
        tokens = [int(token) for token in generated]
        frame_count = int(encoded.features.shape[-2])
        if not tokens:
            return np.empty((0, frame_count), dtype=np.float32)
        self._require_attention_heads()

        decoder_input = prefix + tokens[:-1]
        self._validate_context_length(decoder_input)
        token_array = mx.array([decoder_input], dtype=mx.int32)
        _, _, cross_qk = self.model.decoder(token_array, encoded.features)
        first_query = len(prefix) - 1
        rows = [
            attention_row_from_cross_qk(
                cross_qk,
                self.alignment_heads,
                query_index=first_query + index,
            )
            for index in range(len(tokens))
        ]
        attention = np.stack(rows).astype(np.float32, copy=False)
        if attention.shape[0] != len(tokens):
            raise AssertionError("attention/token row invariant was violated")
        return attention

    def eot_probability(
        self,
        encoded: EncodedAudio,
        prompt: Sequence[int],
        generated: Sequence[int],
        *,
        suppress_tokens: Sequence[int] | None = None,
    ) -> float | None:
        """Score EOT after a possibly repaired generated prefix."""

        content = [int(token) for token in generated]
        while content and content[-1] == self.eos_token_id:
            content.pop()
        if not content:
            return None

        prefix = self._validate_prefix([*prompt, *content])
        self._validate_context_length(prefix)
        token_array = mx.array([prefix], dtype=mx.int32)
        logits, _, _ = self.model.decoder(token_array, encoded.features)
        scores = logits[0, -1].astype(mx.float32)
        suppressed = self._resolve_token_set(suppress_tokens)
        if suppressed:
            mask = mx.zeros((self.vocab_size,), dtype=mx.float32)
            mask[mx.array(sorted(suppressed), dtype=mx.int32)] = -mx.inf
            scores = scores + mask
        probability = mx.softmax(scores, axis=-1, precise=True)[self.eos_token_id]
        return float(probability.item())

    def _decode_continuation(
        self,
        encoded: EncodedAudio,
        prefix: Sequence[int],
        max_new_tokens: int,
        *,
        suppress_tokens: Sequence[int] | None,
        begin_suppress_tokens: Sequence[int] | None,
        min_new_tokens: int,
        banned_first: Sequence[int],
        capture_attention: bool,
    ) -> DecodeOutput:
        prefix_ids = self._validate_prefix(prefix)
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if isinstance(min_new_tokens, bool) or not isinstance(min_new_tokens, int):
            raise TypeError("min_new_tokens must be an integer")
        if min_new_tokens < 0:
            raise ValueError("min_new_tokens must be non-negative")
        if min_new_tokens > max_new_tokens:
            raise ValueError("min_new_tokens cannot exceed max_new_tokens")
        if max_new_tokens == 0:
            frames = int(encoded.features.shape[-2])
            attention = (
                np.empty((0, frames), dtype=np.float32) if capture_attention else None
            )
            return DecodeOutput(tokens=[], attention=attention, ended_on_eos=False)
        self._validate_context_length(prefix_ids, extra=max_new_tokens)
        if capture_attention:
            self._require_attention_heads()

        suppression = self._resolve_token_set(suppress_tokens)
        begin_suppression = self._resolve_token_set(
            begin_suppress_tokens,
            config_key="begin_suppress_tokens",
        )
        first_bans = self._resolve_token_set(banned_first, default_to_config=False)
        tokens_array = mx.array([prefix_ids], dtype=mx.int32)
        logits, cache, cross_qk = self.model.decoder(tokens_array, encoded.features)

        generated: list[int] = []
        rows: list[np.ndarray] = []
        ended_on_eos = False
        stop_eot_probability: float | None = None
        for index in range(max_new_tokens):
            banned = suppression | (
                begin_suppression | first_bans if index == 0 else set()
            )
            if index < min_new_tokens:
                banned.add(self.eos_token_id)
            # Preserve the model's actual EOT confidence before any persistent,
            # begin-step, or repair-specific suppression is applied.
            raw_scores = logits[0, -1].astype(mx.float32)
            scores = raw_scores
            if banned:
                mask = mx.zeros((self.vocab_size,), dtype=mx.float32)
                mask[mx.array(sorted(banned), dtype=mx.int32)] = -mx.inf
                scores = scores + mask
            token = int(mx.argmax(scores).item())
            if token == self.eos_token_id:
                ended_on_eos = True
                stop_eot_probability = float(
                    mx.softmax(raw_scores, axis=-1, precise=True)[
                        self.eos_token_id
                    ].item()
                )
                break

            generated.append(token)
            if capture_attention:
                rows.append(
                    attention_row_from_cross_qk(
                        cross_qk,
                        self.alignment_heads,
                        query_index=-1,
                    )
                )
            if index + 1 == max_new_tokens:
                break

            # Do not feed multiple tokens with a non-zero cache offset.  The
            # MLX-Audio 0.4.6 causal mask slices from zero rather than offset.
            step = mx.array([[token]], dtype=mx.int32)
            logits, cache, cross_qk = self.model.decoder(
                step,
                encoded.features,
                kv_cache=cache,
            )

        attention: np.ndarray | None = None
        if capture_attention:
            frame_count = int(encoded.features.shape[-2])
            attention = (
                np.stack(rows).astype(np.float32, copy=False)
                if rows
                else np.empty((0, frame_count), dtype=np.float32)
            )
            if attention.shape[0] != len(generated):
                raise AssertionError("attention/token row invariant was violated")
        return DecodeOutput(
            tokens=generated,
            attention=attention,
            ended_on_eos=ended_on_eos,
            stop_eot_probability=stop_eot_probability,
        )

    def _resolve_token_set(
        self,
        tokens: Sequence[int] | None,
        *,
        default_to_config: bool = True,
        config_key: str = "suppress_tokens",
    ) -> set[int]:
        if tokens is None:
            tokens = (
                self.generation_config.get(config_key, ()) if default_to_config else ()
            )
        result = {int(token) for token in tokens if int(token) >= 0}
        invalid = sorted(token for token in result if token >= self.vocab_size)
        if invalid:
            raise ValueError(f"token id is outside vocabulary: {invalid[0]}")
        return result

    def _validate_prefix(self, prefix: Sequence[int]) -> list[int]:
        result = [int(token) for token in prefix]
        if not result:
            raise ValueError("decoder prefix must contain at least one token")
        invalid = next(
            (token for token in result if token < 0 or token >= self.vocab_size), None
        )
        if invalid is not None:
            raise ValueError(f"token id is outside vocabulary: {invalid}")
        return result

    def _validate_context_length(
        self, tokens: Sequence[int], *, extra: int = 0
    ) -> None:
        limit = int(getattr(self.model.dims, "n_text_ctx", 0))
        if limit and len(tokens) + extra > limit:
            raise ValueError(
                f"decoder context would exceed its {limit}-token limit "
                f"({len(tokens)} prefix + {extra} continuation)"
            )

    def _require_attention_heads(self) -> None:
        if not self.alignment_heads:
            raise ValueError(
                "no alignment heads are configured for attention collection"
            )
