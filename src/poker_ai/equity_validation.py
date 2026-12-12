"""Exhaustive fixed-hand reference calculation, for offline validation only."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from pokerkit import StandardHighHand

from .cards import STANDARD_DECK, CardsLike, parse_cards, validate_unique_cards


@dataclass(frozen=True)
class FixedHandResult:
    wins: int
    ties: int
    losses: int
    enumeration_count: int
    equity: float
    exact: bool = True


def enumerate_fixed_hands(
    hero_cards: CardsLike, villain_cards: CardsLike, board_cards: CardsLike | None = (),
) -> FixedHandResult:
    """Count each legal unordered completion of the public board exactly once."""
    hero = parse_cards(hero_cards, expected_count=2, field_name="hero_cards")
    villain = parse_cards(villain_cards, expected_count=2, field_name="villain_cards")
    board = parse_cards(board_cards, field_name="board_cards")
    if len(board) not in (0, 3, 4, 5):
        raise ValueError("board_cards must contain 0, 3, 4, or 5 cards")
    validate_unique_cards(hero, villain, board, field_names=("hero_cards", "villain_cards", "board_cards"))

    known = frozenset((*hero, *villain, *board))
    remaining = tuple(card for card in STANDARD_DECK if card not in known)
    wins = ties = losses = 0
    for runout in combinations(remaining, 5 - len(board)):
        complete = (*board, *runout)
        own = StandardHighHand.from_game(hero, complete)
        other = StandardHighHand.from_game(villain, complete)
        if own > other:
            wins += 1
        elif own == other:
            ties += 1
        else:
            losses += 1
    count = wins + ties + losses
    return FixedHandResult(wins, ties, losses, count, (2 * wins + ties) / (2 * count))
