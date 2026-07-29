"""Backend-neutral post-hoc repair for repeated token loops.

The repair policy mirrors CrisperWhisper 2.0.1's rewind-and-escape
strategy without importing an inference backend.  A caller supplies a
single-step greedy decoder; this module owns loop detection, rewinding,
and the one-step dynamic ban used to escape a loop.

Temperature-based sampling fallback is deliberately outside this module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

DEFAULT_REPAIR_THRESHOLDS: dict[int, int] = {1: 8, 2: 8, 3: 4, 4: 3, 5: 3}
"""Consecutive repetitions required to repair each n-gram size."""


DecodeNext = Callable[[tuple[int, ...], frozenset[int]], int | None]
"""Return the next greedy token, or ``None`` when decoding is complete.

The first argument is the already-generated output prefix (backend prompts
can be captured by the callback).  The second argument contains dynamic
bans for this step only; repair currently supplies exactly one banned token
on the first step after a rewind and an empty set on every later step.
"""


@dataclass(frozen=True)
class RepairDiagnostic:
    """Details of one rewind-and-escape repair cycle."""

    attempt: int
    loop_start: int
    ngram: tuple[int, ...]
    threshold: int
    observed_repetitions: int
    keep_end: int
    removed_tokens: int
    banned_token: int
    redecoded_tokens: int


@dataclass(frozen=True)
class RepairOutcome:
    """Tokens and diagnostics produced by :func:`repair_token_repetitions`."""

    tokens: list[int]
    repairs: int
    diagnostics: tuple[RepairDiagnostic, ...]
    remaining_loop: tuple[int, tuple[int, ...]] | None

    @property
    def changed(self) -> bool:
        """Whether at least one repair was attempted."""

        return self.repairs > 0

    @property
    def exhausted(self) -> bool:
        """Whether a loop remains after the allowed repair cycles."""

        return self.remaining_loop is not None


def _normalise_thresholds(
    reps: int | Mapping[int, int],
    *,
    min_ngram: int,
    max_ngram: int,
) -> tuple[tuple[int, int], ...]:
    if min_ngram < 1:
        raise ValueError("min_ngram must be at least 1")
    if max_ngram < min_ngram:
        raise ValueError("max_ngram must be greater than or equal to min_ngram")

    if isinstance(reps, int):
        if reps < 1:
            raise ValueError("repetition thresholds must be at least 1")
        return tuple((n, reps) for n in range(min_ngram, max_ngram + 1))

    thresholds: list[tuple[int, int]] = []
    for n, threshold in reps.items():
        if n < 1:
            raise ValueError("n-gram sizes must be at least 1")
        if threshold < 1:
            raise ValueError("repetition thresholds must be at least 1")
        if min_ngram <= n <= max_ngram:
            thresholds.append((n, threshold))

    # Dict insertion order must not change which loop wins at one position.
    return tuple(sorted(thresholds))


def find_token_loop(
    ids: Sequence[int],
    min_ngram: int = 1,
    max_ngram: int = 5,
    reps: int | Mapping[int, int] = 8,
) -> tuple[int, tuple[int, ...]] | None:
    """Return the earliest repeated token loop, preferring its smallest n-gram.

    ``reps`` may be one threshold for the entire n-gram range or a mapping of
    monitored n-gram sizes to thresholds.  A mapping's insertion order has no
    effect: positions are scanned from left to right and sizes from small to
    large.
    """

    thresholds = _normalise_thresholds(reps, min_ngram=min_ngram, max_ngram=max_ngram)

    for start in range(len(ids)):
        for n, needed_repetitions in thresholds:
            needed_tokens = n * needed_repetitions
            if start + needed_tokens > len(ids):
                continue
            gram = tuple(ids[start : start + n])
            if all(
                tuple(ids[start + repetition * n : start + (repetition + 1) * n])
                == gram
                for repetition in range(1, needed_repetitions)
            ):
                return start, gram
    return None


def _threshold_for(
    ngram_size: int,
    detect_reps: int | Mapping[int, int],
) -> int:
    if isinstance(detect_reps, int):
        return detect_reps
    return detect_reps[ngram_size]


def _count_repetitions(
    ids: Sequence[int], loop_start: int, ngram: tuple[int, ...]
) -> int:
    n = len(ngram)
    repetitions = 0
    cursor = loop_start
    while tuple(ids[cursor : cursor + n]) == ngram:
        repetitions += 1
        cursor += n
    return repetitions


def repair_token_repetitions(
    ids: Sequence[int],
    decode_next: DecodeNext,
    *,
    max_length: int = 256,
    detect_reps: int | Mapping[int, int] | None = None,
    keep_reps: int = 1,
    max_ngram: int = 5,
    max_repairs: int = 3,
) -> RepairOutcome:
    """Repair consecutive token loops using callback-driven greedy decoding.

    Generation represented by ``ids`` is scanned freely first.  For each loop,
    tokens are trimmed at ``loop_start + ngram_size * keep_reps``.  The loop's
    first token is passed to ``decode_next`` as a ban for exactly the first
    redecoded token.  Every subsequent callback receives an empty ban set and
    therefore continues ordinary greedy decoding.

    A clean sequence is returned byte-for-byte/token-for-token unchanged and
    never calls ``decode_next``.  If ``ids`` is already a list, that same list
    object is retained in the clean outcome.
    """

    if max_length < 0:
        raise ValueError("max_length must be non-negative")
    if keep_reps < 0:
        raise ValueError("keep_reps must be non-negative")
    if max_ngram < 1:
        raise ValueError("max_ngram must be at least 1")
    if max_repairs < 0:
        raise ValueError("max_repairs must be non-negative")

    thresholds: int | Mapping[int, int]
    thresholds = DEFAULT_REPAIR_THRESHOLDS if detect_reps is None else detect_reps
    # Validate even when max_repairs is zero, so invalid configuration never
    # appears to work merely because repair was disabled.
    _normalise_thresholds(thresholds, min_ngram=1, max_ngram=max_ngram)

    generated = ids if isinstance(ids, list) else list(ids)
    diagnostics: list[RepairDiagnostic] = []

    for attempt in range(1, max_repairs + 1):
        hit = find_token_loop(
            generated,
            min_ngram=1,
            max_ngram=max_ngram,
            reps=thresholds,
        )
        if hit is None:
            return RepairOutcome(generated, len(diagnostics), tuple(diagnostics), None)

        loop_start, ngram = hit
        keep_end = loop_start + len(ngram) * keep_reps
        observed_repetitions = _count_repetitions(generated, loop_start, ngram)
        trimmed = list(generated[:keep_end])
        removed_tokens = len(generated) - len(trimmed)
        remaining = max(0, max_length - len(trimmed))
        tail: list[int] = []

        if remaining:
            banned_token = ngram[0]
            first_bans = frozenset((banned_token,))
            token = decode_next(tuple(trimmed), first_bans)
            if token is not None:
                if token in first_bans:
                    raise ValueError(
                        "decode_next returned the token banned for the repair step"
                    )
                tail.append(token)

                while len(tail) < remaining:
                    token = decode_next(tuple(trimmed + tail), frozenset())
                    if token is None:
                        break
                    tail.append(token)

        diagnostics.append(
            RepairDiagnostic(
                attempt=attempt,
                loop_start=loop_start,
                ngram=ngram,
                threshold=_threshold_for(len(ngram), thresholds),
                observed_repetitions=observed_repetitions,
                keep_end=keep_end,
                removed_tokens=removed_tokens,
                banned_token=ngram[0],
                redecoded_tokens=len(tail),
            )
        )
        generated = trimmed + tail

    remaining_loop = find_token_loop(
        generated,
        min_ngram=1,
        max_ngram=max_ngram,
        reps=thresholds,
    )
    return RepairOutcome(
        generated,
        len(diagnostics),
        tuple(diagnostics),
        remaining_loop,
    )


__all__ = [
    "DEFAULT_REPAIR_THRESHOLDS",
    "DecodeNext",
    "RepairDiagnostic",
    "RepairOutcome",
    "find_token_loop",
    "repair_token_repetitions",
]
