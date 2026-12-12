"""The leaderboard is generated from committed results, and those results reproduce."""

import json
from pathlib import Path

import pytest

from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.evaluation import leaderboard
from parkinsons_Motor.evaluation.evaluate import evaluate
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

ROOT = leaderboard.REPO_ROOT


def _rounded(value, digits=9):
    """Round floats so results compare across numpy/Python builds (they differ in the last bit)."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v, digits) for v in value]
    return value


def test_committed_leaderboard_matches_a_fresh_build():
    markdown, entries = leaderboard.build()
    assert (ROOT / leaderboard.MD_PATH).read_text(encoding="utf-8") == markdown, (
        "docs/LEADERBOARD.md is stale: run python -m parkinsons_Motor.evaluation.leaderboard"
    )
    assert _rounded(
        json.loads((ROOT / leaderboard.JSON_PATH).read_text(encoding="utf-8"))
    ) == _rounded(entries)


def test_collect_groups_interleaved_episodes_in_source_order(tmp_path, monkeypatch):
    baseline = tmp_path / leaderboard.BASELINES
    baseline.parent.mkdir(parents=True)
    data = {
        "results": {"a": {"privileged": False}, "b": {"privileged": True}},
        "episodes": [
            {"policy": "b", "task_id": "easy", "score": 0.4, "success": False},
            {"policy": "a", "task_id": "hard", "score": 0.8, "success": True},
            {"policy": "a", "task_id": "easy", "score": 0.9, "success": True},
            {"policy": "b", "task_id": "easy", "score": 0.6, "success": True},
            {"policy": "a", "task_id": "hard", "score": 0.2, "success": False},
        ],
    }
    baseline.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(leaderboard, "LLM_RUNS", {})
    # A mean would hide changes to the order of scores within a group.
    monkeypatch.setattr(leaderboard, "summarize_scores", lambda scores: {"scores": scores})

    a, b = leaderboard.collect(tmp_path)
    assert [a["name"], b["name"]] == ["a", "b"]
    assert list(a["tasks"]) == ["easy", "hard"]
    assert a["tasks"]["easy"] == {"scores": [0.9], "success_rate": 1.0}
    assert a["tasks"]["hard"] == {"scores": [0.8, 0.2], "success_rate": 0.5}
    assert b["tasks"] == {"easy": {"scores": [0.4, 0.6], "success_rate": 0.5}}


def test_missing_measurements_are_distinct_from_measured_zero(tmp_path, monkeypatch):
    baseline = tmp_path / leaderboard.BASELINES
    baseline.parent.mkdir(parents=True)
    data = {
        "results": {"ctrl": {"privileged": False}},
        "episodes": [{"policy": "ctrl", "task_id": "easy", "score": 0.0, "success": False}],
    }
    baseline.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(leaderboard, "LLM_RUNS", {"model": Path("run.json")})
    run = {"per_task": [{"task_id": "hard", "rollouts": []}]}
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")

    markdown, entries = leaderboard.build(tmp_path)
    ctrl, model = entries
    assert set(ctrl["tasks"]) == {"easy"}
    assert ctrl["tasks"]["easy"]["n"] == 1
    assert model["tasks"] == {}
    assert "| ctrl | scripted | 0.000 [0.000, 0.000] (0%, n=1) | - | - |" in markdown
    assert "| model | zero-shot LLM | - | - | - |" in markdown
    assert "No deployable controller has recorded `hard` task measurements" in markdown


def test_every_row_cites_an_existing_result_file_and_no_placeholder():
    for entry in leaderboard.collect():
        assert (ROOT / entry["source"]).exists()
        assert entry["source"] != "outputs/benchmark/summary.json"  # holds placeholders (#60)


def test_committed_baselines_reproduce():
    committed = json.loads((ROOT / leaderboard.BASELINES).read_text(encoding="utf-8"))
    cfg = committed["config"]
    fresh = evaluate(cfg["policies"], cfg["tasks"], cfg["seeds"])
    key = lambda e: (e["policy"], e["task_id"], e["seed"])  # noqa: E731
    assert {key(e): round(e["score"], 9) for e in fresh["episodes"]} == {
        key(e): round(e["score"], 9) for e in committed["episodes"]
    }


def _replay(rollout):
    env = ParkinsonsMotorEnvironment()
    obs = env.reset(task_id=rollout["task_id"], seed=rollout["seed"])
    rewards = []
    for amp in rollout["amplitudes"]:
        obs = env.step(
            ParkinsonsMotorAction(
                motor_command=max(-1.0, min(1.0, obs.target_output)),
                dbs_amplitude=amp,
                dbs_pulse_width=0.13,
                dbs_frequency=130.0,
            )
        )
        rewards.append(obs.reward)
    return rewards, obs.grader_score


@pytest.mark.parametrize("model", sorted(leaderboard.LLM_RUNS))
def test_saved_llm_rollouts_replay_in_the_current_environment(model):
    """Backs the leaderboard note: same dynamics and grader as when the runs were made."""
    run = json.loads((ROOT / leaderboard.LLM_RUNS[model]).read_text(encoding="utf-8"))
    for task in run["per_task"]:
        for rollout in task["rollouts"]:
            rewards, score = _replay(rollout)
            assert rewards == pytest.approx(rollout["rewards"], abs=1e-3)
            if model.startswith("Qwen2.5-7B") and rollout["task_id"] == "easy":
                # Held exactly 1.2 mA, the cut-off of easy's 0.14 penalty rule (#229): whether
                # the mean lands above or below it depends on the numpy/Python build.
                gap = score - rollout["score"]
                assert gap == pytest.approx(0.0, abs=1e-4) or gap == pytest.approx(0.14, abs=1e-4)
            else:
                assert score == pytest.approx(rollout["score"], abs=1e-4)


def _task_summary(n, mean, successes):
    return {
        "n": n,
        "mean": mean,
        "ci95_low": mean,
        "ci95_high": mean,
        "std": 0.0,
        "sample_std": 0.0,
        "min": mean,
        "max": mean,
        "success_rate": successes / n if n else 0.0,
    }


def _entry(name, kind, hard_n, hard_mean, hard_successes):
    tasks = {
        "easy": _task_summary(2, 0.5, 1),
        "medium": _task_summary(2, 0.5, 1),
        "hard": _task_summary(hard_n, hard_mean, hard_successes),
    }
    return {"name": name, "kind": kind, "source": "synthetic", "tasks": tasks}


def test_markdown_breaks_hard_score_ties_by_policy_name():
    alpha = _entry("alpha", "scripted", 2, 0.5, 0)
    beta = _entry("beta", "oracle (reads hidden state)", 2, 0.5, 0)
    winner = _entry("zeta", "scripted", 2, 0.8, 1)
    missing = [_entry(name, "scripted", 0, 0.0, 0) for name in ("a", "b")]
    for entry in missing:
        del entry["tasks"]["hard"]

    entries = [missing[1], beta, winner, missing[0], alpha]
    md = leaderboard.to_markdown(entries)
    assert md == leaderboard.to_markdown(entries[::-1])
    rows = [line for line in md.splitlines() if line.startswith("| ")][1:]
    assert [row.split("|")[1].strip() for row in rows] == ["zeta", "alpha", "beta", "a", "b"]
    assert "| beta | oracle (reads hidden state) |" in rows[2]
    assert all(" | - | " in row for row in rows[-2:])


def _challenge_section(md):
    tail = md.split("## Open challenge: beat `hard`", 1)[1]
    return tail.split("Trained RL agents", 1)[0]


def test_challenge_reports_no_recorded_successes():
    entries = [_entry("ctrl", "scripted", hard_n=4, hard_mean=0.50, hard_successes=0)]
    md = leaderboard.to_markdown(entries)
    assert "No deployable controller has any recorded `hard` episode success" in md
    assert "pass rate 0.0 over 4 episodes" in md
    assert "highest recorded `hard` mean is `0.500`" in md
    assert "passes `hard` yet" not in md


def test_challenge_reports_partial_successes():
    entries = [_entry("ctrl", "scripted", hard_n=4, hard_mean=0.30, hard_successes=2)]
    md = leaderboard.to_markdown(entries)
    assert "2 of 4 recorded `hard` episodes across deployable controllers passed" in md
    assert "pass rate 50%" in md


def test_challenge_reports_a_successful_row():
    entries = [_entry("ctrl", "scripted", hard_n=3, hard_mean=0.10, hard_successes=3)]
    md = leaderboard.to_markdown(entries)
    assert "3 of 3 recorded `hard` episodes across deployable controllers passed" in md
    assert "pass rate 100%" in md
    assert "the highest recorded `hard` mean is `0.100`" in md
    assert "the benchmark is solved" not in md


def test_oracle_successes_do_not_change_the_deployable_challenge():
    deployable = [_entry("ctrl", "scripted", hard_n=4, hard_mean=0.50, hard_successes=0)]
    oracle = _entry(
        "ref", "oracle (reads hidden state)", hard_n=3, hard_mean=0.90, hard_successes=3
    )
    md_deployable = leaderboard.to_markdown(deployable)
    md_with_oracle = leaderboard.to_markdown([*deployable, oracle])
    assert "ref" in md_with_oracle
    assert _challenge_section(md_deployable) == _challenge_section(md_with_oracle)
    assert "3 of 3 recorded" not in _challenge_section(md_with_oracle)
    assert "highest recorded `hard` mean is `0.500`" in _challenge_section(md_with_oracle)
