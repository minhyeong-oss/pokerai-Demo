"""Recompute a recorded hero decision using its policy's range snapshot."""

from pathlib import Path

from .actions import CandidateAction, LegalActions
from .agent import evaluate_snapshot
from .logging import decision_rng_record, to_jsonable, validate_audit_schema
from .observation import ActionEvent, BoardEvent, Observation, PreState, PublicEvent
from .policy import Decision
from .range_snapshots import RangeSnapshotStore
from .versions import PROGRAM_VERSION, dependency_versions


def _restore_event(payload: dict) -> PublicEvent:
    event = dict(payload)
    kind = event.pop("type")
    if kind == "board":
        return BoardEvent(**event)
    if kind != "action":
        raise ValueError(f"unknown public event type: {kind!r}")
    pre = dict(event["pre_state"])
    pre["legal_actions"] = LegalActions(**pre["legal_actions"])
    pre["candidate_actions"] = tuple(CandidateAction(**a) for a in pre["candidate_actions"])
    event["pre_state"] = PreState(**pre)
    return ActionEvent(**event)


def replay_decision(record: dict, snapshot_root: str | Path) -> Decision:
    """Restore from disk inputs alone and verify all recorded decision outputs."""
    validate_audit_schema(record)
    if record.get("program_version") != PROGRAM_VERSION:
        raise ValueError("unsupported audit program version")
    metadata = record["metadata"]
    if "rng" not in record or "policy_id" not in metadata:
        raise ValueError("decision record lacks RNG or snapshot policy information for replay")
    if metadata["dependency_versions"] != dependency_versions():
        raise ValueError("audit dependency versions differ from the installed versions")
    obs = dict(record["observation"])
    obs["legal_actions"] = LegalActions(**obs["legal_actions"])
    obs["public_history"] = tuple(_restore_event(event) for event in obs["public_history"])
    observation = Observation(**obs)
    snapshot_id = metadata["range_snapshot_id"]
    hand_range = RangeSnapshotStore(snapshot_root, metadata["policy_id"]).load(snapshot_id)
    equity, decision = evaluate_snapshot(
        observation, hand_range, opponent_style=metadata["opponent_style"],
        policy_hand_seed=metadata["policy_hand_seed"],
        equity_simulations=metadata["equity_simulations"],
        rollout_simulations=metadata["rollout_simulations"],
        range_version=record["range_version"], range_snapshot_id=snapshot_id,
        model_version=record["model_version"],
    )
    expected = dict(record["decision"])
    actual = to_jsonable(decision)
    expected.pop("calculation_ms")
    actual.pop("calculation_ms")
    if decision_rng_record(decision, len(observation.board)) != record["rng"]:
        raise ValueError("replayed RNG configuration does not match the audit record")
    if (equity.as_dict() != metadata["equity"] or actual != expected
            or metadata["equity_seed"] != equity.seed
            or metadata["decision_index"] != decision.decision_index
            or metadata["opponent_model_parameters"] != decision.opponent_model_parameters):
        raise ValueError("replayed decision does not match the audit record")
    return decision
