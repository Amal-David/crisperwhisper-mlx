"""Correctness-first building blocks for opt-in speculative decoding.

This module deliberately contains no MLX-specific state or cache manipulation.
Callers provide small callbacks around their target and draft models.  The
strict orchestration path asks the target model to validate every proposed
token, so its result is identical to target-only greedy decoding provided that
``target_next`` implements greedy decoding for the supplied prefix.

Speculation is never enabled implicitly by this module.  Without a draft
callback, :func:`speculative_decode` is an exact target-only greedy loop.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

AUTO_K_SEED = 8
AUTO_K_MIN = 1
AUTO_K_MAX = 16


class _TokenizerLike(Protocol):
    def get_vocab(self) -> Mapping[str, int]: ...


Vocabulary = Mapping[str, int] | Sequence[str] | _TokenizerLike
TargetNext = Callable[[Sequence[int]], int]
DraftPropose = Callable[[Sequence[int], int], Sequence[int]]


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class SpeculativeKPolicy:
    """Resolved draft-length policy.

    A policy is fixed when ``minimum == maximum``.  Otherwise it adapts from
    ``seed`` within the inclusive window.
    """

    seed: int
    minimum: int
    maximum: int

    def __post_init__(self) -> None:
        _positive_int(self.minimum, "minimum")
        _positive_int(self.maximum, "maximum")
        _positive_int(self.seed, "seed")
        if self.minimum > self.maximum:
            raise ValueError("minimum cannot exceed maximum")
        if not self.minimum <= self.seed <= self.maximum:
            raise ValueError("seed must lie inside the policy window")

    @property
    def adaptive(self) -> bool:
        return self.minimum < self.maximum

    @classmethod
    def fixed(cls, value: int) -> SpeculativeKPolicy:
        value = _positive_int(value, "K")
        return cls(seed=value, minimum=value, maximum=value)


def resolve_k_policy(
    k: int | str | None = None,
    *,
    num_speculative_tokens: int | None = None,
    min_speculative_tokens: int | None = None,
    max_speculative_tokens: int | None = None,
) -> SpeculativeKPolicy:
    """Resolve modern and legacy K settings without ambiguous activation.

    Precedence is intentionally small and deterministic:

    * an explicit integer ``k`` is fixed and wins over legacy settings;
    * ``k="auto"`` uses seed 8 and window 1..16;
    * a legacy ``num_speculative_tokens`` replaces the auto seed;
    * positive legacy min/max values replace the corresponding auto bounds.

    ``k=None`` preserves legacy behaviour when legacy arguments are supplied:
    a lone ``num_speculative_tokens`` is fixed, while a min/max window is
    adaptive.  With no settings at all it resolves to ``auto``.
    Legacy zero bounds are treated as unspecified, matching the upstream API.
    """

    if isinstance(k, bool):
        raise TypeError("K must be a positive integer or 'auto'")
    if isinstance(k, int):
        return SpeculativeKPolicy.fixed(k)
    if k not in (None, "auto"):
        raise ValueError("K must be a positive integer or 'auto'")

    legacy_seed = None
    if num_speculative_tokens is not None:
        legacy_seed = _positive_int(num_speculative_tokens, "num_speculative_tokens")

    def legacy_bound(value: int | None, name: str) -> int | None:
        if value in (None, 0):
            return None
        return _positive_int(value, name)

    lower = legacy_bound(min_speculative_tokens, "min_speculative_tokens")
    upper = legacy_bound(max_speculative_tokens, "max_speculative_tokens")
    has_window = lower is not None or upper is not None

    if k is None and legacy_seed is not None and not has_window:
        return SpeculativeKPolicy.fixed(legacy_seed)

    minimum = lower if lower is not None else AUTO_K_MIN
    maximum = upper if upper is not None else AUTO_K_MAX
    if minimum > maximum:
        raise ValueError("min_speculative_tokens cannot exceed max_speculative_tokens")
    seed = legacy_seed if legacy_seed is not None else AUTO_K_SEED
    seed = min(max(seed, minimum), maximum)
    return SpeculativeKPolicy(seed=seed, minimum=minimum, maximum=maximum)


# A descriptive alias for integrations that expose the setting by its full
# name rather than as ``k``.
resolve_speculative_k = resolve_k_policy


@dataclass
class AdaptiveK:
    """Additive adaptive-K controller with upstream-compatible +2/-1 steps."""

    policy: SpeculativeKPolicy
    current: int | None = None

    def __post_init__(self) -> None:
        self.reset(self.current)

    def update(self, fully_accepted: bool) -> int:
        if self.policy.adaptive:
            delta = 2 if fully_accepted else -1
            self.current = min(
                self.policy.maximum,
                max(self.policy.minimum, int(self.current) + delta),
            )
        return int(self.current)

    def reset(self, seed: int | None = None) -> int:
        value = self.policy.seed if seed is None else _positive_int(seed, "seed")
        self.current = min(self.policy.maximum, max(self.policy.minimum, value))
        return self.current


def _as_vocab(vocabulary: Vocabulary) -> dict[str, int]:
    if hasattr(vocabulary, "get_vocab") and not isinstance(vocabulary, Mapping):
        vocabulary = vocabulary.get_vocab()
    if isinstance(vocabulary, Mapping):
        items = vocabulary.items()
    else:
        items = ((token, token_id) for token_id, token in enumerate(vocabulary))

    result: dict[str, int] = {}
    seen_ids: set[int] = set()
    for token, token_id in items:
        if not isinstance(token, str):
            raise TypeError("vocabulary token strings must be str")
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("vocabulary token IDs must be non-negative integers")
        if token_id in seen_ids:
            raise ValueError(f"duplicate vocabulary token ID: {token_id}")
        result[token] = token_id
        seen_ids.add(token_id)
    return result


class TokenRemapper:
    """Translate token IDs by exact token-string equality.

    Missing IDs return ``None``; they are never guessed or passed through by
    numerical coincidence.  That makes an unmapped prompt/proposal a safe
    signal for the orchestrator to make target-only progress.
    """

    def __init__(self, target_vocab: Vocabulary, draft_vocab: Vocabulary):
        target = _as_vocab(target_vocab)
        draft = _as_vocab(draft_vocab)
        self._draft_to_target: dict[int, int] = {}
        self._target_to_draft: dict[int, int] = {}
        for token, draft_id in draft.items():
            target_id = target.get(token)
            if target_id is not None:
                self._draft_to_target[draft_id] = target_id
                self._target_to_draft[target_id] = draft_id

        self.is_identity = len(self._draft_to_target) == len(draft) and all(
            draft_id == target_id
            for draft_id, target_id in self._draft_to_target.items()
        )

    def to_target(self, draft_id: int) -> int | None:
        return self._draft_to_target.get(draft_id)

    def to_main(self, draft_id: int) -> int | None:
        """Compatibility spelling for upstream's main/target terminology."""
        return self.to_target(draft_id)

    def to_draft(self, target_id: int) -> int | None:
        return self._target_to_draft.get(target_id)

    def target_to_draft(self, tokens: Sequence[int]) -> list[int] | None:
        mapped: list[int] = []
        for token in tokens:
            draft_token = self.to_draft(token)
            if draft_token is None:
                return None
            mapped.append(draft_token)
        return mapped

    def draft_to_target(self, tokens: Sequence[int]) -> list[int] | None:
        mapped: list[int] = []
        for token in tokens:
            target_token = self.to_target(token)
            if target_token is None:
                return None
            mapped.append(target_token)
        return mapped

    prompt_to_draft = target_to_draft


def strict_accept_count(
    candidates: Sequence[int], target_predictions: Sequence[int]
) -> int:
    """Count the exact, consecutive target-greedy proposal matches."""

    accepted = 0
    for candidate, prediction in zip(candidates, target_predictions):
        if candidate != prediction:
            break
        accepted += 1
    return accepted


_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:['.][a-zA-Z0-9]+)*")


def normalize_text(text: str) -> str:
    """Upstream-compatible normalisation for non-strict diagnostics."""

    return " ".join(word.lower() for word in _WORD_RE.findall(text))


def semantic_accept_count(
    candidates: Sequence[int],
    target_predictions: Sequence[int],
    *,
    eot_id: int,
    decode: Callable[[Sequence[int]], str],
) -> int:
    """Return the compatible proposal prefix under upstream text semantics.

    This helper is intentionally not used by :func:`speculative_decode`;
    strict decoding remains the only correctness-guaranteed orchestration.
    """

    confirmed = 0
    draft_text = ""
    target_text = ""
    diverged = False
    for index, (candidate, prediction) in enumerate(
        zip(candidates, target_predictions)
    ):
        if candidate == prediction:
            piece = decode([candidate])
            draft_text += piece
            target_text += piece
            if not diverged:
                confirmed = index + 1
                if candidate == eot_id:
                    break
                continue
        else:
            draft_text += decode([candidate])
            target_text += decode([prediction])
            diverged = True

        draft_norm = normalize_text(draft_text)
        target_norm = normalize_text(target_text)
        if draft_norm == target_norm:
            confirmed = index + 1
        elif not (
            draft_norm.startswith(target_norm) or target_norm.startswith(draft_norm)
        ):
            break
        if candidate == eot_id:
            break
    return confirmed


def speculative_decode(
    prompt: Sequence[int],
    *,
    target_next: TargetNext,
    draft_propose: DraftPropose | None,
    eot_id: int,
    max_new_tokens: int,
    remapper: TokenRemapper | None = None,
    k: int | str | None = "auto",
    controller: AdaptiveK | None = None,
) -> list[int]:
    """Generate tokens with strict target-greedy verification.

    ``target_next(prefix)`` must return the target model's greedy next token.
    When present, ``draft_propose(prefix, K)`` receives a prefix in draft-token
    space and returns at most K draft-token IDs.  The returned list contains
    generated tokens only (the input prompt is not included).  Passing
    ``draft_propose=None`` does not enable speculation; it runs target-only
    greedy decoding through the same output contract.

    Every proposal is checked against ``target_next`` using the exact prefix
    that target-only greedy decoding would have seen.  At the first mismatch,
    the target prediction is emitted as the correction.  Empty proposals,
    callback failures, and unmapped tokens make one target-only step instead;
    output already accepted is never discarded or rewritten.
    """

    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens < 0
    ):
        raise ValueError("max_new_tokens must be a non-negative integer")
    if controller is None:
        controller = AdaptiveK(resolve_k_policy(k))

    prefix = list(prompt)
    generated: list[int] = []

    def target_step() -> bool:
        token = int(target_next(tuple(prefix)))
        if token == eot_id:
            return True
        prefix.append(token)
        generated.append(token)
        return False

    while len(generated) < max_new_tokens:
        if draft_propose is None:
            if target_step():
                break
            continue

        draft_prefix = (
            list(prefix) if remapper is None else remapper.target_to_draft(prefix)
        )
        if draft_prefix is None:
            controller.update(False)
            if target_step():
                break
            continue

        try:
            raw_proposals = list(
                draft_propose(tuple(draft_prefix), int(controller.current))
            )
        except Exception:  # noqa: BLE001 - a draft failure safely disables this round
            raw_proposals = []

        proposals: list[int] = []
        for draft_token in raw_proposals[: int(controller.current)]:
            target_token = (
                int(draft_token)
                if remapper is None
                else remapper.to_target(int(draft_token))
            )
            if target_token is None:
                break
            proposals.append(target_token)
            if target_token == eot_id:
                break

        if not proposals:
            controller.update(False)
            if target_step():
                break
            continue

        fully_accepted = True
        reached_eot = False
        for candidate in proposals:
            if len(generated) >= max_new_tokens:
                break
            prediction = int(target_next(tuple(prefix)))
            if prediction != candidate:
                fully_accepted = False
                if prediction == eot_id:
                    reached_eot = True
                    break
                prefix.append(prediction)
                generated.append(prediction)
                break
            if candidate == eot_id:
                controller.update(True)
                return generated
            prefix.append(candidate)
            generated.append(candidate)

        controller.update(fully_accepted)
        if reached_eot:
            break

    return generated


# Short integration-friendly spelling.
decode_speculatively = speculative_decode
