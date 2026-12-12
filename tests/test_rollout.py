from dataclasses import replace
from random import Random
from statistics import fmean

import pytest

from poker_ai.actions import CandidateAction, LegalActions, generate_candidate_actions
from poker_ai.environment import PokerKitHeadsUpHand
from poker_ai.opponents import OpponentActionModel
from poker_ai.observation import Observation
from poker_ai.ranges import WeightedRange, canonical_combo
from poker_ai.rollout import BaselineRolloutEstimator, RolloutEstimate
from poker_ai.seeding import derive_analysis_seed


def _observation() -> Observation:
    return Observation(
        hand_id="rollout:h0",
        decision_id="rollout:h0:d0",
        hole_cards=("As", "Qh"),
        board=("2c", "7d", "Jh"),
        street="flop",
        hero_index=0,
        button_index=1,
        actor_index=0,
        pot=1000,
        call_cost=200,
        stacks=(9800, 9800),
        street_contributions=(0, 200),
        hand_contributions=(400, 600),
        statuses=("active", "active"),
        public_history=(),
        legal_actions=LegalActions(False, True, True, 400, 9800),
    )


def test_rollout_is_reproducible_and_finite() -> None:
    observation = _observation()
    action = next(a for a in generate_candidate_actions(observation) if a.kind == "raise")
    estimator = BaselineRolloutEstimator("calling", simulations=200, policy_hand_seed=17)
    first = estimator.estimate(observation, action, equity_result=0.0)
    second = estimator.estimate(observation, action, equity_result=1.0)
    assert first == second
    assert first.samples == 200
    assert first.standard_error is not None and first.standard_error > 0


def test_fold_rollout_is_zero_from_decision_point() -> None:
    observation = _observation()
    action = next(a for a in generate_candidate_actions(observation) if a.kind == "fold")
    result = BaselineRolloutEstimator(simulations=10).estimate(observation, action)
    assert result.expected_value == 0
    assert result.ci_low == result.ci_high == 0
    assert result.samples == 0 and result.exact
    assert result.ci_method == "exact" and result.confidence_level is None


def test_ev_uses_two_sided_student_t_and_sample_deviation():
    result = RolloutEstimate.from_samples([0, 2])
    assert result.expected_value == result.standard_error == 1
    assert result.sample_stddev == pytest.approx(2 ** 0.5)
    assert result.ci_low == pytest.approx(1 - 12.706204736)
    assert result.ci_high == pytest.approx(1 + 12.706204736)
    with pytest.raises(ValueError):
        BaselineRolloutEstimator(simulations=1)


def test_raise_uses_the_calling_hand_for_showdown(monkeypatch):
    observation = replace(_observation(), street="river", board=("2c", "7d", "Jh", "3c", "9d"))
    # Hero's ace high beats KQ and loses to AA. Only AA calls.
    strong = canonical_combo("Ac Ah")
    weak = canonical_combo("Kc Qc")
    prior = WeightedRange({strong: 1, weak: 3, "As Ks": 1000})  # As is a blocker
    def probability(model, action, combo, **context):
        assert context["pot"] == 1400 and context["call_cost"] == 200
        assert context["own_street_contribution"] == 200
        assert [a.kind for a in context["candidate_actions"]] == ["fold", "call"]
        assert action.kind == "fold"
        return float(combo == weak)

    monkeypatch.setattr(OpponentActionModel, "probability", probability)
    expected = []
    for sample in range(64):
        seed = derive_analysis_seed(17, purpose="rollout_response", decision_index=0,
                                    candidate_id="raise:400", sample_index=sample)
        combo = prior.sample(Random(seed), (*observation.hole_cards, *observation.board))
        expected.append(-400 if combo == strong else 1000)
    assert set(expected) == {-400, 1000}
    for count in (16, 64):
        estimate = BaselineRolloutEstimator(simulations=count, policy_hand_seed=17, opponent_range=prior)
        result = estimate.estimate(observation, CandidateAction("raise", 400))
        assert result.expected_value == fmean(expected[:count])


@pytest.mark.parametrize("hero", [0, 1])
def test_short_stack_settlement_matches_pokerkit_on_same_river(monkeypatch, hero):
    hand = PokerKitHeadsUpHand(seed=12, starting_stacks=(4000, 10000))
    while hand.observation_for(hand.state.actor_index).street != "river":
        legal = hand.observation_for(hand.state.actor_index).legal_actions
        hand.apply_action(CandidateAction("check" if legal.check else "call"))
    hand.apply_action(CandidateAction("check"))
    observation = hand.observation_for(1)
    raise_action = CandidateAction("raise", observation.stacks[1])
    if hero == 0:
        hand.apply_action(raise_action)
        observation = hand.observation_for(0)
        action = CandidateAction("call")
    else:
        action = raise_action
    # The synthetic test range fixes the villain's cards and forces a call.
    fixed = WeightedRange({tuple(hand.state.hole_cards[1 - hero]): 1})
    monkeypatch.setattr(OpponentActionModel, "probability", lambda *args, **kwargs: 0.0)
    estimate = BaselineRolloutEstimator(simulations=8, opponent_range=fixed).estimate(observation, action)
    hand.apply_action(action)
    if hero == 1:
        hand.apply_action(CandidateAction("call"))
    assert hand.is_complete
    assert estimate.expected_value == hand.stacks[hero] - observation.stacks[hero]
