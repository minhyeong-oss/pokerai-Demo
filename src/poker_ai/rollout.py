"""Heads-up fold-or-call rollouts from public information."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from statistics import fmean, stdev

from pokerkit import StandardHighHand
from scipy.stats import t

from .actions import CandidateAction
from .cards import STANDARD_DECK, parse_cards
from .observation import Observation
from .opponents import OpponentActionModel, get_style
from .ranges import HandRange, UniformRange
from .seeding import action_candidate_id, derive_analysis_seed, validate_master_seed


ROLLOUT_ASSUMPTION = "fold_or_call_then_checkdown_v1"
_FOLD = CandidateAction("fold")
_RESPONSES = (_FOLD, CandidateAction("call"))


@lru_cache(maxsize=128)
def _critical_value(samples: int) -> float:
    return float(t.ppf(0.975, samples - 1))


@dataclass(frozen=True)
class RolloutEstimate:
    expected_value: float
    samples: int
    sample_stddev: float
    standard_error: float
    ci_low: float
    ci_high: float
    ci_method: str
    confidence_level: float | None
    exact: bool

    @classmethod
    def fold(cls) -> RolloutEstimate:
        return cls(0.0, 0, 0.0, 0.0, 0.0, 0.0, "exact", None, True)

    @classmethod
    def from_samples(cls, outcomes: list[float]) -> RolloutEstimate:
        count = len(outcomes)
        mean = fmean(outcomes)
        deviation = stdev(outcomes)
        error = deviation / math.sqrt(count)
        margin = _critical_value(count) * error
        return cls(mean, count, deviation, error, mean - margin, mean + margin,
                   "student_t_mc", 0.95, False)


def additional_payment(observation: Observation, action: CandidateAction) -> int:
    if action.kind == "raise":
        assert action.raise_to is not None
        return action.raise_to - observation.street_contributions[observation.hero_index]
    return observation.call_cost if action.kind == "call" else 0


@dataclass(frozen=True)
class BaselineRolloutEstimator:
    opponent_style: str = "balanced"
    simulations: int = 2_000
    policy_hand_seed: int = 0
    decision_index: int = 0
    opponent_range: HandRange | None = None

    def __post_init__(self) -> None:
        if isinstance(self.simulations, bool) or not isinstance(self.simulations, int):
            raise TypeError("simulations must be an integer")
        if self.simulations < 2:
            raise ValueError("simulations must be at least two")
        validate_master_seed(self.policy_hand_seed, "policy_hand_seed")
        validate_master_seed(self.decision_index, "decision_index")
        get_style(self.opponent_style)
        if self.opponent_range is not None and not isinstance(self.opponent_range, HandRange):
            raise TypeError("opponent_range must be a HandRange or None")

    def estimate(
        self, observation: Observation, action: CandidateAction, equity_result: object = None,
    ) -> RolloutEstimate:
        """The legacy equity_result argument is accepted but never used to score a branch."""
        if action.kind == "fold":
            return RolloutEstimate.fold()

        hero = observation.hero_index
        villain = 1 - hero
        hero_hole = parse_cards(observation.hole_cards)
        board = parse_cards(observation.board)
        visible = (*hero_hole, *board)
        unseen = tuple(card for card in STANDARD_DECK if card not in visible)
        hand_range = self.opponent_range if self.opponent_range is not None else UniformRange()
        draw_combo = hand_range.prepare_sampler(visible)

        paid = additional_payment(observation, action)
        villain_street = observation.street_contributions[villain]
        call_cost = 0
        if action.raise_to is not None and observation.statuses[villain] == "active":
            call_cost = min(observation.stacks[villain], max(0, action.raise_to - villain_street))
        hero_total = observation.hand_contributions[hero] + paid
        villain_total = observation.hand_contributions[villain] + call_cost
        contestable = 2 * min(hero_total, villain_total)
        refund = max(0, hero_total - villain_total)
        model = OpponentActionModel(self.opponent_style)
        candidate_id = action_candidate_id(action)

        def rng_for(purpose: str, sample: int) -> random.Random:
            return random.Random(derive_analysis_seed(
                self.policy_hand_seed, purpose=purpose, decision_index=self.decision_index,
                candidate_id=candidate_id, sample_index=sample,
            ))

        fold_probabilities = {}
        outcomes = []
        for sample in range(self.simulations):
            response_rng = rng_for("rollout_response", sample)
            combo = draw_combo(response_rng)
            if call_cost:
                if combo not in fold_probabilities:
                    fold_probabilities[combo] = model.probability(
                        _FOLD, combo, board_cards=board, pot=observation.pot + paid,
                        call_cost=call_cost, own_street_contribution=villain_street,
                        candidate_actions=_RESPONSES,
                    )
                if response_rng.random() < fold_probabilities[combo]:
                    outcomes.append(observation.pot)
                    continue

            complete_board = board
            if len(board) < 5:
                remaining = [card for card in unseen if card not in combo]
                runout = rng_for("rollout_runout", sample).sample(remaining, 5 - len(board))
                complete_board = (*board, *runout)
            own = StandardHighHand.from_game(hero_hole, complete_board)
            other = StandardHighHand.from_game(combo, complete_board)
            winnings = contestable if own > other else 0
            if own == other:
                winnings = contestable // 2
            outcomes.append(winnings + refund - paid)
        return RolloutEstimate.from_samples(outcomes)
