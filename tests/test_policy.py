from dataclasses import replace

import pytest

from poker_ai.actions import CandidateAction, LegalActions
from poker_ai.agent import ResearchPokerAgent
from poker_ai.observation import Observation
from poker_ai.policy import ActionEvaluation, select_evaluation
from poker_ai.ranges import WeightedRange


def make_observation():
    return Observation(
        hand_id="policy:h0", decision_id="policy:h0:d0",
        hole_cards=("As", "Ad"), board=("2c", "3d", "4h", "5s", "9c"), street="river",
        hero_index=0, actor_index=0, button_index=1, pot=120, call_cost=40, stacks=(40, 0),
        street_contributions=(20, 100), hand_contributions=(20, 100),
        statuses=("active", "all-in"), public_history=(), legal_actions=LegalActions(False, True, True),
    )


@pytest.mark.parametrize("villain,chosen,call_ev", [
    ("Ks Kd", "call", 80), ("6c 7c", "fold", -40), ("Ac 8d", "call", 20),
])
def test_all_in_river_call_with_unmatched_villain_chips(villain, chosen, call_ev):
    agent = ResearchPokerAgent(equity_simulations=5, rollout_simulations=8)
    agent.opponent_range = WeightedRange({villain: 1})
    decision = agent.decide(make_observation()).decision
    assert decision.action == CandidateAction(chosen)
    call = next(item for item in decision.evaluations if item.action.kind == "call")
    assert call.expected_value == call_ev
    assert call.samples == 8
    assert call.ci_low == call.ci_high == call_ev
    assert not call.exact


def test_check_with_winning_hand_collects_pot():
    observation = replace(make_observation(), street_contributions=(0, 0),
                          hand_contributions=(60, 60), call_cost=0, stacks=(500, 500),
                          statuses=("active", "active"), legal_actions=LegalActions(True, False, False))
    agent = ResearchPokerAgent(equity_simulations=3, rollout_simulations=7)
    agent.opponent_range = WeightedRange({"Ks Kd": 1})
    decision = agent.decide(observation).decision
    assert decision.action.kind == "check"
    assert decision.chosen_evaluation.expected_value == observation.pot
    assert decision.chosen_evaluation.samples == 7


def evaluation(action, mean, radius=1):
    return ActionEvaluation(expected_value=mean, ci_low=mean-radius, ci_high=mean+radius,
                            sample_stddev=1, standard_error=0.5, samples=4,
                            ci_method="student_t_mc", confidence_level=0.95, exact=False,
                            action=action)


def test_global_maximum_defines_tie_group_then_minimize_investment():
    observation = make_observation()
    fold = evaluation(CandidateAction("fold"), 0)
    call = evaluation(CandidateAction("call"), 0.75e-9)
    bigger = evaluation(CandidateAction("raise", 90), 1.5e-9)
    for items in ((fold, call, bigger), (bigger, call, fold)):
        assert select_evaluation(observation, items) == call


def test_check_then_call_then_fold_breaks_equal_investment_ties():
    observation = replace(make_observation(), call_cost=0)
    check, call, fold = (evaluation(CandidateAction(kind), 0) for kind in ("check", "call", "fold"))
    assert select_evaluation(observation, (fold, call, check)) == check
    assert select_evaluation(observation, (fold, call)) == call


def test_overlapping_intervals_do_not_override_mean_ev():
    observation = make_observation()
    fold = evaluation(CandidateAction("fold"), 0, radius=0)
    call = evaluation(CandidateAction("call"), 2, radius=10)
    assert select_evaluation(observation, (fold, call)) == call
