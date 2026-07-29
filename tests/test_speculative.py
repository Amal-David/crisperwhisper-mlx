from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# Keep these policy tests independent of importing the package's MLX-backed
# model module.  The policy itself intentionally has no MLX dependency.
MODULE_PATH = Path(__file__).parents[1] / "src/crisperwhisper_mlx/speculative.py"
SPEC = importlib.util.spec_from_file_location(
    "crisperwhisper_mlx_speculative_test", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

AdaptiveK = MODULE.AdaptiveK
TokenRemapper = MODULE.TokenRemapper
resolve_k_policy = MODULE.resolve_k_policy
speculative_decode = MODULE.speculative_decode
strict_accept_count = MODULE.strict_accept_count


def oracle(sequence: list[int]):
    def target_next(prefix):
        generated_count = max(0, len(prefix) - 1)
        return sequence[generated_count]

    return target_next


def test_k_policy_resolves_auto_fixed_and_legacy_precedence() -> None:
    auto = resolve_k_policy("auto")
    assert (auto.seed, auto.minimum, auto.maximum, auto.adaptive) == (8, 1, 16, True)

    fixed = resolve_k_policy(
        5,
        num_speculative_tokens=12,
        min_speculative_tokens=2,
        max_speculative_tokens=14,
    )
    assert (fixed.seed, fixed.minimum, fixed.maximum, fixed.adaptive) == (
        5,
        5,
        5,
        False,
    )

    legacy_fixed = resolve_k_policy(None, num_speculative_tokens=7)
    assert (legacy_fixed.seed, legacy_fixed.minimum, legacy_fixed.maximum) == (7, 7, 7)

    legacy_window = resolve_k_policy(
        "auto",
        num_speculative_tokens=20,
        min_speculative_tokens=3,
        max_speculative_tokens=10,
    )
    assert (legacy_window.seed, legacy_window.minimum, legacy_window.maximum) == (
        10,
        3,
        10,
    )


def test_adaptive_k_uses_plus_two_minus_one_clamps_and_resets() -> None:
    controller = AdaptiveK(resolve_k_policy("auto"))
    assert controller.current == 8
    assert controller.update(True) == 10
    assert controller.update(False) == 9
    for _ in range(20):
        controller.update(True)
    assert controller.current == 16
    for _ in range(30):
        controller.update(False)
    assert controller.current == 1
    assert controller.reset() == 8
    assert controller.reset(99) == 16


def test_token_remapping_uses_exact_strings_and_never_guesses_unmapped_ids() -> None:
    remapper = TokenRemapper(
        {"<s>": 0, " hello": 1, " world": 2, "<eot>": 3},
        {"<s>": 4, " world": 5, " hello": 6, "draft-only": 7, "<eot>": 8},
    )
    assert remapper.to_target(6) == 1
    assert remapper.to_draft(2) == 5
    assert remapper.to_target(7) is None
    assert remapper.to_draft(999) is None
    assert remapper.target_to_draft([0, 1, 2, 3]) == [4, 6, 5, 8]
    assert remapper.target_to_draft([0, 999]) is None


def test_strict_acceptance_stops_at_first_mismatch() -> None:
    assert strict_accept_count([10, 11, 12], [10, 99, 12]) == 1


def test_full_accept_and_eot() -> None:
    target = oracle([1, 2, 9])

    def draft(prefix, k):
        return [1, 2, 9][:k]

    assert speculative_decode(
        [100], target_next=target, draft_propose=draft, eot_id=9, max_new_tokens=10, k=8
    ) == [1, 2]


def test_rejection_emits_target_correction_without_corrupting_prefix() -> None:
    target_tokens = [1, 2, 3, 9]
    seen_prefixes = []

    def target_next(prefix):
        seen_prefixes.append(tuple(prefix))
        return target_tokens[len(prefix) - 1]

    calls = 0

    def draft(prefix, k):
        nonlocal calls
        calls += 1
        return [1, 77, 88] if calls == 1 else target_tokens[len(prefix) - 1 :]

    result = speculative_decode(
        [100],
        target_next=target_next,
        draft_propose=draft,
        eot_id=9,
        max_new_tokens=10,
        k=3,
    )
    assert result == target_tokens[:-1]
    assert (100, 1) in seen_prefixes
    assert 77 not in result


def test_unmapped_draft_token_falls_back_to_target_only_progress() -> None:
    remapper = TokenRemapper(
        {"<s>": 0, "a": 1, "b": 2, "<eot>": 3},
        {"<s>": 10, "draft-only": 11, "a": 12, "b": 13, "<eot>": 14},
    )

    def draft(prefix, k):
        return [11]

    assert speculative_decode(
        [0],
        target_next=oracle([1, 2, 3]),
        draft_propose=draft,
        remapper=remapper,
        eot_id=3,
        max_new_tokens=10,
        k=4,
    ) == [1, 2]


def test_draft_eot_is_not_returned_and_only_stops_when_target_agrees() -> None:
    calls = 0

    def draft(prefix, k):
        nonlocal calls
        calls += 1
        return [1, 9] if calls == 1 else [9]

    assert speculative_decode(
        [100],
        target_next=oracle([1, 2, 9]),
        draft_propose=draft,
        eot_id=9,
        max_new_tokens=10,
        k=3,
    ) == [1, 2]


@pytest.mark.parametrize(
    "draft_sequences",
    [
        [[4, 5], [6, 7], [8, 9]],
        [[99], [], [6, 999], [7, 8, 9]],
        [[], [], [], [], [], []],
    ],
)
def test_strict_decode_is_identical_to_target_only_oracle(draft_sequences) -> None:
    target_tokens = [4, 5, 6, 7, 8, 9]
    calls = 0

    def draft(prefix, k):
        nonlocal calls
        value = draft_sequences[min(calls, len(draft_sequences) - 1)]
        calls += 1
        return value

    target = oracle(target_tokens)
    expected = []
    prefix = [42]
    while len(expected) < 20:
        token = target(tuple(prefix))
        prefix.append(token)
        if token == 9:
            break
        expected.append(token)

    actual = speculative_decode(
        [42],
        target_next=oracle(target_tokens),
        draft_propose=draft,
        eot_id=9,
        max_new_tokens=20,
    )
    assert actual == expected


def test_no_draft_is_an_exact_target_only_fallback_not_silent_speculation() -> None:
    assert speculative_decode(
        [0],
        target_next=oracle([4, 5, 9]),
        draft_propose=None,
        eot_id=9,
        max_new_tokens=10,
    ) == [4, 5]
