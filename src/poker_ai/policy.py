"""Choose the highest mean action EV under the heads-up checkdown model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
from time import perf_counter

from .actions import CandidateAction, generate_candidate_actions
from .equity import EquityResult
from .observation import Observation
from .opponents import get_style
from .rollout import (
    ROLLOUT_ASSUMPTION, BaselineRolloutEstimator, RolloutEstimate, additional_payment,
)
from .seeding import action_candidate_id
from .versions import DECISION_CI_ADJUSTMENT, POLICY_MODEL_VERSION, PROGRAM_VERSION


@dataclass(frozen=True)
class ActionEvaluation(RolloutEstimate):
    action: CandidateAction
    selection_score: float = field(init=False)
    sample_count: int = field(init=False)
    source: str = field(init=False)
    multiple_comparison_adjustment: str = field(default=DECISION_CI_ADJUSTMENT, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "selection_score", self.expected_value)
        object.__setattr__(self, "sample_count", self.samples)
        object.__setattr__(self, "source", "exact" if self.exact else "rollout")


@dataclass(frozen=True)
class Decision:
    action: CandidateAction
    evaluations: tuple[ActionEvaluation, ...]
    equity: float
    equity_ci_low: float
    equity_ci_high: float
    equity_ci_method: str
    confidence_level: float | None
    equity_enumeration_count: int
    win_probability: float
    tie_probability: float
    loss_probability: float
    outcome_intervals: dict
    selected_payment: int
    overlapping_ev_intervals: tuple[tuple[str, str], ...]
    opponent_model: str
    opponent_model_parameters: dict
    range_version: str
    range_snapshot_id: str
    equity_seed: int | None
    policy_hand_seed: int
    decision_index: int
    calculation_ms: float
    model_version: str
    program_version: str = PROGRAM_VERSION
    rollout_assumption: str = ROLLOUT_ASSUMPTION
    selection_rule: str = "max_expected_value"
    multiple_comparison_adjustment: str = DECISION_CI_ADJUSTMENT

    @property
    def chosen_evaluation(self) -> ActionEvaluation:
        return next(item for item in self.evaluations if item.action == self.action)


def select_evaluation(
    observation: Observation, evaluations: tuple[ActionEvaluation, ...]
) -> ActionEvaluation:
    best = max(item.expected_value for item in evaluations)
    tied = (item for item in evaluations if best - item.expected_value <= 1e-9)
    priority = {"check": 0, "call": 1, "fold": 2, "raise": 3}
    return min(tied, key=lambda item: (
        additional_payment(observation, item.action),
        priority[item.action.kind],
        item.action.raise_to or 0,
    ))


def choose_action(
    observation: Observation,
    equity_result: EquityResult,
    *,
    rollout_estimates: BaselineRolloutEstimator,
    range_version: str,
    range_snapshot_id: str,
    model_version: str = POLICY_MODEL_VERSION,
    started_at: float | None = None,
) -> Decision:
    """Use only candidate-specific rollouts for scoring. Equity is reported separately."""
    start = perf_counter() if started_at is None else started_at
    evaluations = tuple(
        ActionEvaluation(action=action, **asdict(rollout_estimates.estimate(observation, action)))
        for action in generate_candidate_actions(observation)
    )
    chosen = select_evaluation(observation, evaluations)
    overlaps = tuple(
        (action_candidate_id(a.action), action_candidate_id(b.action))
        for a, b in combinations(evaluations, 2)
        if max(a.ci_low, b.ci_low) <= min(a.ci_high, b.ci_high)
    )
    return Decision(
        action=chosen.action, evaluations=evaluations, equity=equity_result.equity,
        equity_ci_low=equity_result.ci95_low, equity_ci_high=equity_result.ci95_high,
        equity_ci_method=equity_result.ci_method, confidence_level=equity_result.confidence_level,
        equity_enumeration_count=equity_result.enumeration_count,
        win_probability=equity_result.win_probability,
        tie_probability=equity_result.tie_probability,
        loss_probability=equity_result.loss_probability,
        outcome_intervals=equity_result.outcome_intervals(),
        selected_payment=additional_payment(observation, chosen.action),
        overlapping_ev_intervals=overlaps, opponent_model=rollout_estimates.opponent_style,
        opponent_model_parameters=get_style(rollout_estimates.opponent_style).as_dict(),
        range_version=range_version, range_snapshot_id=range_snapshot_id,
        model_version=model_version, equity_seed=equity_result.seed,
        policy_hand_seed=rollout_estimates.policy_hand_seed,
        decision_index=rollout_estimates.decision_index,
        calculation_ms=(perf_counter() - start) * 1000,
    )


decide = choose_action
