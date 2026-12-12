from __future__ import annotations

import math

import pytest

from poker_ai.equity import monte_carlo_equity
from poker_ai.ranges import WeightedRange


def test_fixed_river_win_uses_pokerkit_evaluation() -> None:
    result = monte_carlo_equity(
        "As Ad",
        "2c 3d 4h 5s 9c",
        simulations=25,
        seed=7,
        opponent_range=WeightedRange({("Ks", "Kd"): 1}),
    )

    assert (result.wins, result.ties, result.losses) == (1, 0, 0)
    assert result.equity == 1.0
    assert result.confidence_interval_95 == (1.0, 1.0)
    assert result.seed is None and result.exact
    assert result.simulations == 0 and result.enumeration_count == 1


def test_board_playing_tie_splits_equity_among_ten_players() -> None:
    result = monte_carlo_equity(
        "2c 3d",
        "As Ks Qs Js Ts",
        opponents=9,
        simulations=7,
        seed=99,
    )

    assert (result.wins, result.ties, result.losses) == (0, 7, 0)
    assert result.tie_probability == 1.0
    assert result.equity == pytest.approx(0.1)
    assert result.seed == 99 and result.enumeration_count == 0
    assert result.ci_method == "hoeffding"


def test_same_seed_reproduces_complete_result() -> None:
    kwargs = dict(opponents=3, simulations=80, seed=20261014)

    first = monte_carlo_equity("As Qs", (), **kwargs)
    second = monte_carlo_equity("As Qs", (), **kwargs)

    assert first == second
    assert first.wins + first.ties + first.losses == first.simulations
    assert first.win_probability + first.tie_probability + first.loss_probability == pytest.approx(1)
    assert first.ci95_low <= first.equity <= first.ci95_high


def test_omitted_seed_is_returned_for_replay() -> None:
    first = monte_carlo_equity("As Qs", (), simulations=30)
    replay = monte_carlo_equity("As Qs", (), simulations=30, seed=first.seed)

    assert isinstance(first.seed, int)
    assert first == replay


def test_weighted_heads_up_range_affects_equity_and_filters_blockers() -> None:
    # On this river hero beats KK but loses to 76.  The specified prior makes
    # hero's theoretical equity 25%.
    weighted = WeightedRange({("Ks", "Kd"): 1, ("6c", "7c"): 3})
    result = monte_carlo_equity(
        "As Ad",
        "2c 3d 4h 5s 9c",
        simulations=2_000,
        seed=44,
        opponent_range=weighted,
    )
    assert result.equity == 0.25

    # The overwhelmingly weighted combo is illegal because As is visible, so
    # conditioning must leave only KK instead of leaking/sampling the blocker.
    blocked = WeightedRange({("As", "Kh"): 1_000, ("Ks", "Kd"): 1})
    filtered = monte_carlo_equity(
        "As Ad",
        "2c 3d 4h 5s 9c",
        simulations=20,
        seed=44,
        opponent_range=blocked,
    )
    assert filtered.equity == 1.0


@pytest.mark.parametrize("count", [0, 10, -1])
def test_rejects_invalid_opponent_count(count: int) -> None:
    with pytest.raises(ValueError, match="between 1 and 9"):
        monte_carlo_equity("As Qs", opponents=count, simulations=1)


@pytest.mark.parametrize("board", ["2c", "2c 3d"])
def test_rejects_impossible_public_board_lengths(board: str) -> None:
    with pytest.raises(ValueError, match="0, 3, 4, or 5"):
        monte_carlo_equity("As Qs", board, simulations=1)


def test_rejects_card_collision_and_invalid_simulation_count() -> None:
    with pytest.raises(ValueError, match="duplicate card As"):
        monte_carlo_equity("As Qs", "As 2d 3h", simulations=1)
    with pytest.raises(ValueError, match="at least two"):
        monte_carlo_equity("As Qs", simulations=0)


def test_weighted_range_is_explicitly_heads_up_only() -> None:
    with pytest.raises(ValueError, match="only heads-up"):
        monte_carlo_equity(
            "As Qs",
            opponents=2,
            simulations=1,
            opponent_range=WeightedRange({("Kd", "Kh"): 1}),
        )


def test_result_dictionary_is_json_friendly() -> None:
    result = monte_carlo_equity(
        "As Ad",
        "2c 3d 4h 5s 9c",
        simulations=1,
        seed=5,
        opponent_range={("Ks", "Kd"): 1},
    )

    payload = result.as_dict()
    assert payload["hero_cards"] == ["As", "Ad"]
    assert payload["board_cards"] == ["2c", "3d", "4h", "5s", "9c"]
    assert payload["confidence_interval_95"] == [1.0, 1.0]


def test_uniform_river_is_exact_and_does_not_touch_rng(monkeypatch):
    def fail_rng(*args):
        pytest.fail("exact river requested random numbers")

    monkeypatch.setattr("poker_ai.equity.secrets.randbits", fail_rng)
    monkeypatch.setattr("poker_ai.equity.random.Random", fail_rng)
    small = monte_carlo_equity("2c 3d", "As Ks Qs Js Ts", simulations=1)
    large = monte_carlo_equity("2c 3d", "As Ks Qs Js Ts", simulations=1_000_000, seed=7)
    assert small == large
    assert small.enumeration_count == small.ties == math.comb(45, 2) == 990
    assert small.equity == 0.5 and small.seed is None
    assert small.confidence_level is None


def test_river_weights_and_intervals_exclude_blocked_or_zero_mass():
    masses = {"Ks Kd": 3, "Ac 8d": 2, "6c 7c": 5, "As Kh": 400, "2c 6s": 100, "8c 8d": 0}
    result = monte_carlo_equity("As Ad", "2c 3d 4h 5s 9c",
                                opponent_range=WeightedRange.from_masses(masses))
    assert (result.wins, result.ties, result.losses) == (1, 1, 1)
    assert result.enumeration_count == 3
    assert result.equity == 0.4
    assert result.confidence_interval_95 == (0.4, 0.4)
    for key, p in (("win", 0.3), ("tie", 0.2), ("loss", 0.5)):
        assert result.outcome_intervals()[key] == {
            "ci_method": "exact", "confidence_level": None, "low": p, "high": p,
            "multiple_comparison_adjustment": "not_applicable",
        }
    with pytest.raises(ValueError, match="positive-mass"):
        monte_carlo_equity("As Ad", "2c 3d 4h 5s 9c", opponent_range={"As Kh": 1})


def test_uniform_river_counts_match_combinatorial_kicker_result():
    result = monte_carlo_equity("Ks Qd", "2s 2h 2d 2c 3d")
    # Board quads: the four aces beat K, and the three remaining kings can tie.
    wins = math.comb(45 - 4 - 3, 2)
    without_ace = math.comb(45 - 4, 2)
    assert (result.wins, result.ties, result.losses) == (wins, without_ace - wins, 990 - without_ace)
    assert result.equity == (wins + (without_ace - wins) / 2) / 990


@pytest.mark.parametrize(("board", "opponents"), [
    ("", 1), ("2c 3d 4h", 1), ("2c 3d 4h 5s", 1), ("2c 3d 4h 5s 9c", 2),
])
def test_mc_requires_two_or_more_samples(board, opponents):
    with pytest.raises(ValueError, match="at least two"):
        monte_carlo_equity("As Ad", board, opponents=opponents, simulations=1)


def test_mc_hoeffding_and_wilson_intervals():
    # All ten players share the board. Each draw contributes 0.1 equity and a tie.
    result = monte_carlo_equity("2c 3d", "As Ks Qs Js Ts", opponents=9, simulations=100, seed=13)
    half_width = math.sqrt(math.log(40) / 200)
    assert result.confidence_interval_95 == pytest.approx((0, 0.1 + half_width))
    assert result.confidence_level == 0.95 and result.ci_method == "hoeffding"
    intervals = result.outcome_intervals()
    assert intervals["win"]["ci_method"] == "wilson"
    assert intervals["win"]["high"] == pytest.approx(0.0369934982)
    assert intervals["win"]["low"] == intervals["loss"]["low"] == 0
    assert intervals["tie"]["low"] == pytest.approx(0.9630065018)
    assert intervals["tie"]["high"] == 1
