"""Range-weighted river equity and Monte Carlo showdown equity."""

from __future__ import annotations

import math
import random
import secrets
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

from pokerkit import Card, StandardHighHand

from .cards import CardsLike, STANDARD_DECK, card_code, parse_cards, validate_unique_cards
from .ranges import HandRange, WeightedRange
from .versions import DECISION_CI_ADJUSTMENT

_LEGAL_BOARD_COUNTS = frozenset((0, 3, 4, 5))
_Z_95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class EquityResult:
    """Counts are sampled deals or enumerated combos; exact probabilities use mass."""

    hero_cards: tuple[str, str]
    board_cards: tuple[str, ...]
    opponents: int
    simulations: int
    wins: int
    ties: int
    losses: int
    win_probability: float
    tie_probability: float
    loss_probability: float
    equity: float
    ci95_low: float
    ci95_high: float
    seed: int | None
    enumeration_count: int = 0

    @property
    def exact(self) -> bool:
        return self.enumeration_count > 0

    @property
    def ci_method(self) -> str:
        return "exact" if self.exact else "hoeffding"

    @property
    def confidence_level(self) -> float | None:
        return None if self.exact else 0.95

    def outcome_intervals(self) -> dict[str, dict]:
        """Exact bounds for enumeration, or two-sided Wilson intervals for MC."""
        intervals = {}
        n = self.simulations
        for name, p in (("win", self.win_probability), ("tie", self.tie_probability),
                        ("loss", self.loss_probability)):
            if self.exact:
                intervals[name] = {
                    "low": p, "high": p, "ci_method": "exact", "confidence_level": None,
                }
                continue
            z2 = _Z_95 ** 2
            denominator = 1 + z2 / n
            center = (p + z2 / (2 * n)) / denominator
            margin = _Z_95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
            intervals[name] = {
                "low": 0.0 if p == 0 else center - margin,
                "high": 1.0 if p == 1 else center + margin,
                "ci_method": "wilson", "confidence_level": 0.95,
            }
        for interval in intervals.values():
            interval["multiple_comparison_adjustment"] = DECISION_CI_ADJUSTMENT
        return intervals

    @property
    def confidence_interval_95(self) -> tuple[float, float]:
        """Return exact equity bounds or the 95% Monte Carlo interval."""

        return self.ci95_low, self.ci95_high

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""

        data = asdict(self)
        data["hero_cards"] = list(self.hero_cards)
        data["board_cards"] = list(self.board_cards)
        data["confidence_interval_95"] = [self.ci95_low, self.ci95_high]
        data["ci_method"] = self.ci_method
        data["exact"] = self.exact
        data["confidence_level"] = self.confidence_level
        data["multiple_comparison_adjustment"] = DECISION_CI_ADJUSTMENT
        data["outcome_intervals"] = self.outcome_intervals()
        return data


def uses_exact_river(board_count: int, opponents: int) -> bool:
    return board_count == 5 and opponents == 1


def _exact_river(
    hero: tuple[Card, ...], board: tuple[Card, ...], remaining: tuple[Card, ...],
    opponent_range: HandRange | None,
) -> EquityResult:
    hero_hand = StandardHighHand.from_game(hero, board)
    wins = ties = losses = 0
    win_mass = tie_mass = total_mass = 0
    masses = None if opponent_range is None else opponent_range.masses
    for combo in combinations(remaining, 2):  # STANDARD_DECK order matches canonical range keys.
        mass = 1 if masses is None else masses.get(combo, 0)
        if mass == 0:
            continue
        other = StandardHighHand.from_game(combo, board)
        if hero_hand > other:
            wins += 1
            win_mass += mass
        elif hero_hand == other:
            ties += 1
            tie_mass += mass
        else:
            losses += 1
        total_mass += mass
    if total_mass == 0:
        raise ValueError("the range has no positive-mass combo after removing dead cards")
    equity = (2 * win_mass + tie_mass) / (2 * total_mass)
    return EquityResult(
        hero_cards=(card_code(hero[0]), card_code(hero[1])),
        board_cards=tuple(card_code(card) for card in board),
        opponents=1, simulations=0, enumeration_count=wins + ties + losses,
        wins=wins, ties=ties, losses=losses,
        win_probability=win_mass / total_mass, tie_probability=tie_mass / total_mass,
        loss_probability=(total_mass - win_mass - tie_mass) / total_mass,
        equity=equity, ci95_low=equity, ci95_high=equity, seed=None,
    )


def estimate_equity(
    hero_cards: CardsLike,
    board_cards: CardsLike | None = (),
    *,
    opponents: int = 1,
    simulations: int = 10_000,
    seed: int | None = None,
    opponent_range: HandRange | Mapping[object, float] | None = None,
) -> EquityResult:
    """Estimate hero showdown equity against one to nine opponents.

    Only hero cards, public board cards, opponent count, and an optional range
    distribution enter this function.  No actual hidden opponent holding is an
    accepted input. With no range supplied, every legal joint deal has the
    same probability. A weighted range is supported for the
    heads-up case and is conditioned on hero/public blockers.

    Args:
        hero_cards: Exactly two private cards visible to the hero.
        board_cards: Zero (preflop), three, four, or five public cards.
        opponents: Number of active opponents, from one through nine.
        simulations: MC deals to sample (at least two); unused on a heads-up river.
        seed: Optional MC seed. MC generates and returns a seed when omitted.
        opponent_range: Optional heads-up distribution over opponent holdings.

    Returns:
        Counts, probabilities and split-pot equity. Heads-up rivers enumerate the
        eligible opponent combos and return point intervals and no RNG seed.
    """

    hero = parse_cards(hero_cards, expected_count=2, field_name="hero_cards")
    board = parse_cards(board_cards, field_name="board_cards")
    if len(board) not in _LEGAL_BOARD_COUNTS:
        raise ValueError(
            "board_cards must contain 0, 3, 4, or 5 cards for a Hold'em decision point",
        )
    validate_unique_cards(hero, board, field_names=("hero_cards", "board_cards"))

    if isinstance(opponents, bool) or not isinstance(opponents, int):
        raise TypeError("opponents must be an integer")
    if not 1 <= opponents <= 9:
        raise ValueError("opponents must be between 1 and 9")
    if isinstance(simulations, bool) or not isinstance(simulations, int):
        raise TypeError("simulations must be an integer")
    if simulations < 0:
        raise ValueError("simulations cannot be negative")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")

    if isinstance(opponent_range, Mapping):
        opponent_range = WeightedRange(opponent_range)
    if opponent_range is not None:
        if not isinstance(opponent_range, HandRange):
            raise TypeError("opponent_range must be a HandRange or combo-to-weight mapping")
        if opponents != 1:
            raise ValueError("a weighted opponent_range is currently supported only heads-up")

    known = frozenset((*hero, *board))
    remaining = tuple(card for card in STANDARD_DECK if card not in known)
    if uses_exact_river(len(board), opponents):
        return _exact_river(hero, board, remaining, opponent_range)

    if simulations < 2:
        raise ValueError("Monte Carlo simulations must be at least two")
    actual_seed = secrets.randbits(64) if seed is None else seed
    rng = random.Random(actual_seed)
    missing_board_count = 5 - len(board)
    required_unknowns = opponents * 2 + missing_board_count
    if required_unknowns > len(remaining):
        raise ValueError("not enough unknown cards remain for the requested deal")

    range_sampler = opponent_range.prepare_sampler(tuple(known)) if opponent_range else None

    wins = 0
    ties = 0
    losses = 0
    equity_sum = 0.0

    for _ in range(simulations):
        if range_sampler is None:
            dealt = rng.sample(remaining, required_unknowns)
            opponent_hands = tuple(
                (dealt[index], dealt[index + 1])
                for index in range(0, opponents * 2, 2)
            )
            runout = tuple(dealt[opponents * 2 :])
        else:
            opponent_hand = range_sampler(rng)
            opponent_hands = (opponent_hand,)
            available_runout = tuple(card for card in remaining if card not in opponent_hand)
            runout = tuple(rng.sample(available_runout, missing_board_count))

        complete_board = (*board, *runout)
        hero_hand = StandardHighHand.from_game(hero, complete_board)
        villain_hands = tuple(
            StandardHighHand.from_game(hole_cards, complete_board)
            for hole_cards in opponent_hands
        )
        best_villain = max(villain_hands)

        if hero_hand > best_villain:
            wins += 1
            share = 1.0
        elif hero_hand < best_villain:
            losses += 1
            share = 0.0
        else:
            tied_villains = sum(hand == hero_hand for hand in villain_hands)
            ties += 1
            share = 1.0 / (tied_villains + 1)

        equity_sum += share

    equity = equity_sum / simulations
    margin = math.sqrt(math.log(2 / 0.05) / (2 * simulations))

    return EquityResult(
        hero_cards=(card_code(hero[0]), card_code(hero[1])),
        board_cards=tuple(card_code(card) for card in board),
        opponents=opponents,
        simulations=simulations,
        wins=wins,
        ties=ties,
        losses=losses,
        win_probability=wins / simulations,
        tie_probability=ties / simulations,
        loss_probability=losses / simulations,
        equity=equity,
        ci95_low=max(0.0, equity - margin),
        ci95_high=min(1.0, equity + margin),
        seed=actual_seed,
    )


# Legacy public name follows the same street-based calculation contract.
monte_carlo_equity = estimate_equity


__all__ = ["EquityResult", "estimate_equity", "monte_carlo_equity"]
