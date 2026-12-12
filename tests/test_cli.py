import json

from poker_ai.cli import main


def test_equity_command_outputs_json(capsys) -> None:
    assert main([
        "equity", "--hero", "As", "Ah", "--simulations", "20", "--seed", "4"
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["simulations"] == 20
    assert payload["seed"] == 4


def test_advise_command_logs_chosen_action(capsys) -> None:
    code = main([
        "advise",
        "--hero", "As", "Qs",
        "--pot", "300",
        "--call-cost", "100",
        "--hero-stack", "9900",
        "--villain-stack", "9800",
        "--hero-contribution", "100",
        "--villain-contribution", "200",
        "--min-raise-to", "400",
        "--max-raise-to", "10000",
        "--simulations", "20",
        "--rollouts", "10",
        "--hero-policy-master-seed", "9",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["decision"]["action"]["kind"] in {"fold", "call", "raise"}


def test_play_compact_command(capsys) -> None:
    code = main([
        "play", "--environment-master-seed", "2", "--simulations", "20", "--rollouts", "10",
        "--compact",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert sum(payload["payoffs_bb"]) == 0
    assert "pokerkit_hand_history" not in payload


def test_advise_includes_chips_from_previous_streets(capsys):
    assert main([
        "advise", "--board", "As", "Ks", "Qs", "Js", "Ts", "--hero", "2c", "3d",
        "--pot", "3000", "--call-cost", "1000", "--hero-stack", "9000",
        "--villain-stack", "8000", "--villain-contribution", "1000",
        "--simulations", "4", "--rollouts", "4",
    ]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["observation"]["hand_contributions"] == [1000, 2000]
    call = next(e for e in record["decision"]["evaluations"] if e["action"]["kind"] == "call")
    assert call["expected_value"] == 1000
    assert call["ci_method"] == "student_t_mc" and call["samples"] == 4
    assert record["decision"]["equity_ci_method"] == "exact"
    assert record["decision"]["confidence_level"] is None
    assert record["decision"]["equity_enumeration_count"] == 990
    assert record["decision"]["equity_seed"] is record["metadata"]["equity_seed"] is None
    assert record["metadata"]["equity"]["simulations"] == 0


def test_equity_cli_reports_all_river_combos_without_seed(capsys):
    assert main(["equity", "--hero", "2c", "3d", "--board", "As", "Ks", "Qs", "Js", "Ts",
                 "--simulations", "0", "--seed", "42"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ties"] == result["enumeration_count"] == 990
    assert result["ci_method"] == "exact" and result["seed"] is None


def test_validation_cli_enumerates_both_fixed_hands(capsys):
    assert main(["verify-equity", "--hero", "As", "Ah", "--villain", "Kc", "Kd",
                 "--board", "2c", "4d", "6h", "8s"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["wins"] == 42 and result["losses"] == 2
    assert result["enumeration_count"] == 44 and result["exact"]
