import json
from math import comb
from pathlib import Path

import pytest

from poker_ai.cards import STANDARD_DECK, parse_cards
from poker_ai.equity import estimate_equity
from poker_ai.equity_validation import enumerate_fixed_hands


def test_preflop_mc_matches_exhaustive_reference():
    fixture = Path(__file__).with_name("fixtures") / "as_ah_vs_kc_kd.json"
    reference = json.loads(fixture.read_text(encoding="utf-8"))
    n = reference["enumeration_count"]
    assert n == comb(48, 5) == reference["wins"] + reference["ties"] + reference["losses"]
    expected = (reference["wins"] + reference["ties"] / 2) / n
    assert reference["equity"] == expected
    result = estimate_equity(reference["hero"], opponent_range={reference["villain"]: 1},
                             simulations=100_000, seed=23)
    assert abs(result.equity - expected) <= 0.01


def test_flop_enumeration_equals_sum_of_fixed_turn_results():
    hero, villain, flop = "As Ah", "Kc Kd", parse_cards("2c 4d 6h")
    reference = enumerate_fixed_hands(hero, villain, flop)
    known = set((*parse_cards(hero), *parse_cards(villain), *flop))
    counts = [0, 0, 0]
    for turn in STANDARD_DECK:
        if turn not in known:
            result = enumerate_fixed_hands(hero, villain, (*flop, turn))
            for i, value in enumerate((result.wins, result.ties, result.losses)):
                counts[i] += value
    # The turn-first enumeration counts each unordered two-card completion twice.
    assert [2 * reference.wins, 2 * reference.ties, 2 * reference.losses] == counts
    assert reference.enumeration_count == comb(45, 2)


@pytest.mark.parametrize(("villain", "expected"), [
    ("Ks Kd", 1.0), ("6c 7c", 0.0), ("Ah 8d", 0.5),
])
def test_verifier_and_single_combo_river_agree(villain, expected):
    board = "2c 3d 4h 5s 9c"
    reference = enumerate_fixed_hands("As Ad", villain, board)
    policy_equity = estimate_equity("As Ad", board, opponent_range={villain: 1})
    assert reference.enumeration_count == 1
    assert reference.equity == policy_equity.equity == expected


@pytest.mark.parametrize(("hero", "villain", "board"), [
    ("As", "Kd Kh", ""), ("As Ad", "As Ks", ""), ("As Ad", "Kh Kc", "Kh 2s 5d"),
    ("As Ad", "Kh Kc", "2s 3d"),
])
def test_verifier_rejects_impossible_deals(hero, villain, board):
    with pytest.raises(ValueError):
        enumerate_fixed_hands(hero, villain, board)
