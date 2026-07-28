from crisperwhisper_mlx.hallucination import (
    DEFAULT_REPAIR_THRESHOLDS,
    find_token_loop,
    repair_token_repetitions,
)


def test_default_repair_thresholds_match_crisperwhisper_2() -> None:
    assert DEFAULT_REPAIR_THRESHOLDS == {1: 8, 2: 8, 3: 4, 4: 3, 5: 3}


def test_find_token_loop_prefers_earliest_position_then_smallest_ngram() -> None:
    assert find_token_loop([1, 2, 1, 2, 9, 9], reps={1: 2, 2: 2}) == (
        0,
        (1, 2),
    )

    # The mapping is intentionally in reverse order.  Both sizes match at
    # position zero, but deterministic scanning must select the unigram.
    assert find_token_loop([7, 7, 7, 7], reps={2: 2, 1: 2}) == (0, (7,))


def test_clean_sequence_is_unchanged_and_never_calls_decoder() -> None:
    original = [10, 20, 30, 40]

    def unexpected_decode(
        prefix: tuple[int, ...], banned_tokens: frozenset[int]
    ) -> int | None:
        raise AssertionError((prefix, banned_tokens))

    outcome = repair_token_repetitions(original, unexpected_decode)

    assert outcome.tokens is original
    assert outcome.tokens == [10, 20, 30, 40]
    assert outcome.repairs == 0
    assert outcome.diagnostics == ()
    assert outcome.remaining_loop is None
    assert not outcome.changed
    assert not outcome.exhausted


def test_genuine_repetition_below_threshold_is_preserved() -> None:
    repeated_seven_times = [42] * 7

    outcome = repair_token_repetitions(
        repeated_seven_times,
        lambda _prefix, _bans: (_ for _ in ()).throw(
            AssertionError("decoder must not run below the threshold")
        ),
    )

    assert outcome.tokens is repeated_seven_times
    assert outcome.repairs == 0


def test_repair_trims_to_one_copy_and_bans_only_first_redecoded_token() -> None:
    original = [99] + [1, 2] * 8 + [55]
    scripted = iter((7, 8, None))
    calls: list[tuple[tuple[int, ...], frozenset[int]]] = []

    def decode_next(
        prefix: tuple[int, ...], banned_tokens: frozenset[int]
    ) -> int | None:
        calls.append((prefix, banned_tokens))
        return next(scripted)

    outcome = repair_token_repetitions(original, decode_next, max_length=20)

    assert outcome.tokens == [99, 1, 2, 7, 8]
    assert original == [99] + [1, 2] * 8 + [55]
    assert calls == [
        ((99, 1, 2), frozenset({1})),
        ((99, 1, 2, 7), frozenset()),
        ((99, 1, 2, 7, 8), frozenset()),
    ]
    assert outcome.repairs == 1
    assert outcome.diagnostics[0].loop_start == 1
    assert outcome.diagnostics[0].ngram == (1, 2)
    assert outcome.diagnostics[0].keep_end == 3
    assert outcome.diagnostics[0].banned_token == 1
    assert outcome.diagnostics[0].threshold == 8
    assert outcome.diagnostics[0].observed_repetitions == 8
    assert outcome.diagnostics[0].removed_tokens == 15
    assert outcome.diagnostics[0].redecoded_tokens == 2
    assert outcome.remaining_loop is None


def test_repair_stops_after_three_cycles_and_reports_remaining_loop() -> None:
    calls: list[frozenset[int]] = []

    def decode_next(prefix: tuple[int, ...], banned_tokens: frozenset[int]) -> int:
        calls.append(banned_tokens)
        if banned_tokens:
            return next(iter(banned_tokens)) + 1
        return prefix[-1]

    outcome = repair_token_repetitions(
        [1] * 8,
        decode_next,
        max_length=12,
        max_repairs=3,
    )

    assert outcome.repairs == 3
    assert [diagnostic.attempt for diagnostic in outcome.diagnostics] == [1, 2, 3]
    assert [diagnostic.banned_token for diagnostic in outcome.diagnostics] == [1, 2, 3]
    assert [bans for bans in calls if bans] == [
        frozenset({1}),
        frozenset({2}),
        frozenset({3}),
    ]
    assert all(
        bans == frozenset()
        for index, bans in enumerate(calls)
        if index not in (0, 11, 21)
    )
    assert outcome.remaining_loop == (3, (4,))
    assert outcome.exhausted
