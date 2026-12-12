from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import pytest
from pokerkit import Card

from poker_ai.actions import CandidateAction, LegalActions
from poker_ai.audit_replay import replay_decision
from poker_ai.environment import PokerKitHeadsUpHand
from poker_ai.logging import (
    JsonlAuditWriter, make_audit_record, read_audit_records, rollout_seed_at,
    to_jsonable, validate_audit_schema,
)
from poker_ai.observation import Observation
from poker_ai.agent import ResearchPokerAgent
from poker_ai.range_snapshots import RangeSnapshotError, RangeSnapshotStore
from poker_ai.seeding import derive_analysis_seed


def make_observation():
    return Observation(
        hand_id="audit:h0",
        decision_id="audit:h0:d0",
        hole_cards=("As", "Qh"),
        board=(),
        street="preflop",
        hero_index=0,
        button_index=0,
        actor_index=0,
        pot=3000,
        call_cost=1000,
        stacks=(9000, 9000),
        street_contributions=(1000, 2000),
        hand_contributions=(1000, 2000),
        statuses=("active", "active"),
        public_history=(),
        legal_actions=LegalActions(False, True, True),
    )


class AuditLoggingTests(unittest.TestCase):
    def test_record_is_directly_json_serializable(self):
        observation = make_observation()
        decision = ResearchPokerAgent(equity_simulations=8, rollout_simulations=8).decide(observation).decision
        record = make_audit_record(
            observation,
            decision,
            timestamp=datetime(2026, 10, 14, tzinfo=timezone.utc),
            model_version="baseline-v1",
            range_version="uniform-v1",
            calculation_ms=12.5,
            metadata={"seed": 42},
        )

        json.dumps(record, allow_nan=False)
        self.assertEqual(record["timestamp"], "2026-10-14T00:00:00Z")
        self.assertEqual(record["schema_version"], 2)
        self.assertEqual(record["program_version"], "0.2.0")
        self.assertEqual(record["observation"]["hole_cards"], ["As", "Qh"])
        self.assertEqual(record["decision"]["action"]["kind"], decision.action.kind)
        self.assertEqual(record["decision"]["rollout_assumption"], "fold_or_call_then_checkdown_v1")
        for item in record["decision"]["evaluations"]:
            self.assertEqual(item["selection_score"], item["expected_value"])
            self.assertEqual(item["sample_count"], 0 if item["exact"] else 8)
            self.assertEqual(item["ci_method"], "exact" if item["exact"] else "student_t_mc")
        self.assertEqual(record["metadata"], {"seed": 42})

    def test_jsonl_writer_appends_one_valid_object_per_line(self):
        observation = make_observation()
        decision = ResearchPokerAgent(equity_simulations=8, rollout_simulations=8).decide(observation).decision

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "audit.jsonl"
            with JsonlAuditWriter(path) as writer:
                writer.write_decision(
                    observation,
                    decision,
                    timestamp="2026-10-14T00:00:00Z",
                )
                writer.write({"event": "hand_end", "net_bb": 4.0})

            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["schema_version"], 2)
            self.assertEqual(json.loads(lines[1])["event"], "hand_end")
            self.assertTrue(writer.closed)

    def test_unsupported_audit_schema_is_rejected_explicitly(self):
        with self.assertRaisesRegex(ValueError, "unsupported audit schema"):
            validate_audit_schema({"schema_version": 1})
        with self.assertRaisesRegex(ValueError, "unsupported audit schema"):
            JsonlAuditWriter("unused.jsonl").write({"schema_version": 99})


@pytest.mark.parametrize("street", ["flop", "river"])
def test_decision_replays_from_saved_record_and_snapshot(tmp_path, street, monkeypatch):
    hand = PokerKitHeadsUpHand(seed=98765, hero_index=0, run_id="audit-replay")
    obs = hand.apply_action(CandidateAction("raise", 200))
    obs = hand.apply_action(CandidateAction("call"))
    while obs.street != street:
        obs = hand.apply_action(CandidateAction("check"))
    # At the river include e10, whose lexical order differs from processing order.
    if street == "river":
        obs = hand.apply_action(CandidateAction("raise", 100))
        obs = hand.apply_action(CandidateAction("raise", 200))
    actual_seeds = []

    def trace_seed(master, **coords):
        seed = derive_analysis_seed(master, **coords)
        actual_seeds.append((coords, seed))
        return seed

    monkeypatch.setattr("poker_ai.rollout.derive_analysis_seed", trace_seed)
    path = tmp_path / "decisions.jsonl"
    root = tmp_path / "ranges"
    with ResearchPokerAgent(
        policy_id="hero-test", opponent_style="tight", policy_hand_seed=123,
        equity_simulations=8, rollout_simulations=6, audit_path=path, snapshot_root=root,
    ) as agent:
        original = agent.decide(obs)

    record, = read_audit_records(path)
    assert record["metadata"]["processed_event_ids"] == [e.event_id for e in obs.public_history]
    rng = record["rng"]
    assert rng["generator"] == "random.Random/MT19937"
    assert rng["actual_action_rng_used"] is False
    assert rng["actual_action_seed"] == derive_analysis_seed(
        123, decision_index=rng["decision_index"], purpose="actual_action",
        candidate_id="none", sample_index=0,
    )
    assert (rng["equity_seed"] is None) == (street == "river")
    decision = record["decision"]
    intervals = [record["metadata"]["equity"], decision, *decision["outcome_intervals"].values(),
                 *decision["evaluations"]]
    assert all(i["multiple_comparison_adjustment"] == "not_applicable" for i in intervals)
    assert actual_seeds
    for coords, seed in actual_seeds:
        assert rollout_seed_at(rng, coords["candidate_id"], coords["purpose"],
                               coords["sample_index"]) == seed
    if street == "river":
        assert obs.public_history[-1].event_id.endswith(":e10")
        assert "rollout_runout" not in rng["rollouts"]["call"]["purposes"]
        assert rng["rollouts"]["fold"] == {"purposes": [], "sample_index_stop": 0}
    else:
        assert any(c["purpose"] == "rollout_runout" for c, _ in actual_seeds)
    replayed = replay_decision(record, root)
    assert replayed.action == original.action
    assert replayed.evaluations == original.decision.evaluations
    assert replayed.equity == original.equity.equity
    record["decision"]["evaluations"][0]["expected_value"] += 1
    with pytest.raises(ValueError, match="does not match"):
        replay_decision(record, root)
    with pytest.raises(RangeSnapshotError, match="missing"):
        replay_decision(record, tmp_path / "missing")


def test_live_audit_contains_only_the_policy_view(tmp_path):
    hand = PokerKitHeadsUpHand(seed=6789, hero_index=1, run_id="privacy")
    observation = hand.observation_for(1)
    other_cards = hand.observation_for(0).hole_cards
    path = tmp_path / "audit.jsonl"
    with ResearchPokerAgent(audit_path=path, equity_simulations=8, rollout_simulations=6) as agent:
        agent.decide(observation)
    record, = read_audit_records(path)
    assert record["observation"] == to_jsonable(observation)
    raw = json.dumps(record)
    for field in ("deck_seed", "environment_master_seed", "hero_policy_master_seed",
                  "villain_policy_master_seed", "villain_hand_seed", "pokerkit_hand_history",
                  *other_cards):
        assert json.dumps(field) not in raw
    snapshot = RangeSnapshotStore(str(path) + ".snapshots", "hero")
    with gzip.open(snapshot.path_for(record["metadata"]["range_snapshot_id"]), "rt") as handle:
        payload = json.load(handle)
    assert set(payload) == {"schema_version", "quantization_scale", "total_mass", "combinations"}
    assert len(payload["combinations"]) == 1225


@pytest.mark.parametrize(("tail", "reason"), [
    (b'{"schema_version":2', "incomplete final audit line 2"),
    (b'{"schema_version":1}\n', "unsupported audit schema"),
    (b'{"decision":{}}\n', "missing schema_version"),
    (b'{"schema_version":2.0}\n', "unsupported audit schema"),
    (b'{"value":NaN}\n', "invalid audit line 2"),
    (b'not JSON\n', "invalid audit line 2"),
])
def test_damaged_or_unsupported_stream_preserves_complete_prefix(tmp_path, tail, reason):
    path = tmp_path / "audit.jsonl"
    contents = b'{"schema_version":2}\n' + tail
    path.write_bytes(contents)
    stream = read_audit_records(path)
    assert next(stream) == {"schema_version": 2}
    with pytest.raises(ValueError, match=reason):
        next(stream)
    with JsonlAuditWriter(path) as writer, pytest.raises(ValueError, match=reason):
        writer.write({"schema_version": 2})
    assert path.read_bytes() == contents


def test_serializer_rejects_engine_cards_state_and_functions():
    hand = PokerKitHeadsUpHand(seed=11, hero_index=0, run_id="private")
    for private_value in (hand.state, next(Card.parse("As")), lambda: 1):
        with pytest.raises(TypeError):
            to_jsonable({"unexpected": private_value})


if __name__ == "__main__":
    unittest.main()
