"""The policy interface: every registered policy plays a full, graded episode."""

import itertools

import pytest

from parkinsons_Motor.evaluation import eval_suite
from parkinsons_Motor.policies import Policy, list_policies, make_policy, run_episode
from parkinsons_Motor.tasks.registry import TASK_REGISTRY


@pytest.mark.parametrize("name", list_policies())
def test_every_policy_plays_a_full_graded_episode(name):
    policy = make_policy(name)
    assert isinstance(policy, Policy)
    result = run_episode(policy, "easy", seed=0)
    assert result.n_steps == TASK_REGISTRY["easy"].n_steps
    assert 0.0 <= result.score <= 1.0
    assert result.policy == name


def test_only_the_oracle_is_privileged():
    assert [n for n in list_policies() if make_policy(n).privileged] == ["reference"]


@pytest.mark.parametrize("name", sorted(eval_suite.POLICIES))
@pytest.mark.parametrize("task_id", ["easy", "hard"])
def test_runner_matches_the_eval_suite(name, task_id):
    """Moving the policies must not change any benchmark number."""
    old = eval_suite.run_episode(task_id, 0, eval_suite.POLICIES[name])
    new = run_episode(make_policy(name), task_id, seed=0)
    assert new.score == old["score"]
    assert new.success == old["success"]


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="Unknown policy"):
        make_policy("nope")


def test_registry_keeps_a_keyerror_raised_inside_a_factory(monkeypatch):
    from parkinsons_Motor.policies import registry

    def broken_factory():
        raise KeyError("missing_setting")

    monkeypatch.setitem(registry.POLICY_FACTORIES, "broken", broken_factory)
    with pytest.raises(KeyError, match="missing_setting"):
        make_policy("broken")


def test_registry_unknown_name_still_lists_the_available_policies():
    with pytest.raises(ValueError, match=r"Unknown policy 'nope'\. Available: .*'heuristic'"):
        make_policy("nope")


def test_registry_factory_still_builds_a_working_policy():
    policy = make_policy("pid")
    assert isinstance(policy, Policy)
    assert policy.name == "pid"


def test_stateful_policies_are_fresh_per_call():
    assert make_policy("heuristic") is not make_policy("heuristic")
    assert make_policy("pid") is not make_policy("pid")


def test_heuristic_moves_at_most_0_3_ma_per_step():
    from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

    env, policy = ParkinsonsMotorEnvironment(), make_policy("heuristic")
    obs = env.reset(task_id="medium", seed=3)
    policy.reset("medium", 3)
    amps = []
    while not obs.done:
        action = policy.act(obs)
        amps.append(action.dbs_amplitude)
        obs = env.step(action)
    assert max(abs(b - a) for a, b in itertools.pairwise(amps)) <= 0.3 + 1e-9


def test_pid_moves_at_most_0_15_ma_per_step_and_resets_cleanly():
    from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

    env, policy = ParkinsonsMotorEnvironment(), make_policy("pid")
    obs = env.reset(task_id="hard", seed=0)
    policy.reset("hard", 0)
    amps = []
    while not obs.done:
        action = policy.act(obs)
        amps.append(action.dbs_amplitude)
        obs = env.step(action)
    assert max(abs(b - a) for a, b in itertools.pairwise(amps)) <= 0.15 + 1e-9

    # Running again after reset() reproduces the exact same score.
    first = run_episode(policy, "medium", seed=1)
    second = run_episode(policy, "medium", seed=1)
    assert first.score == second.score
