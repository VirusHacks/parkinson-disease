"""Task registry: public ids, legacy aliases and the default task."""

import pytest

from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment
from parkinsons_Motor.tasks.registry import DEFAULT_TASK_ID, TASK_REGISTRY, get_task

LEGACY_ALIASES = {
    "beta_suppression": "easy",
    "calm_start": "easy",
    "tremor_correction": "medium",
    "rescue_phase": "medium",
    "full_episode": "hard",
}


@pytest.mark.parametrize("alias, public_id", sorted(LEGACY_ALIASES.items()))
def test_legacy_alias_resolves_to_its_public_task(alias: str, public_id: str) -> None:
    assert get_task(alias) is get_task(public_id)


@pytest.mark.parametrize("alias, public_id", sorted(LEGACY_ALIASES.items()))
def test_alias_episode_is_identical_to_public_episode(alias: str, public_id: str) -> None:
    def run(task_id: str) -> list[float]:
        env = ParkinsonsMotorEnvironment()
        obs = env.reset(task_id=task_id, seed=3)
        rewards = []
        while not obs.done:
            obs = env.step(
                ParkinsonsMotorAction(
                    motor_command=obs.target_output, dbs_amplitude=1.0, dbs_pulse_width=0.13
                )
            )
            rewards.append(obs.reward)
        return [*rewards, obs.grader_score]

    assert run(alias) == run(public_id)


def test_registry_keys_match_task_ids_except_aliases() -> None:
    for key, task in TASK_REGISTRY.items():
        assert key == task.task_id or key in LEGACY_ALIASES, key


def test_default_task_is_hard() -> None:
    assert DEFAULT_TASK_ID == "hard"
    assert get_task(None).task_id == "hard"


def test_unknown_task_raises_a_helpful_error() -> None:
    with pytest.raises(ValueError, match="Available"):
        get_task("not_a_task")


def test_build_registry_rejects_duplicate_task_ids() -> None:
    from parkinsons_Motor.tasks.registry import build_registry

    task = get_task("easy")
    with pytest.raises(ValueError, match="Duplicate task_id 'easy'"):
        build_registry((("easy", task), ("easy", task)))
