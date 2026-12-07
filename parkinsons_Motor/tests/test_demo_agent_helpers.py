"""Offline unit tests for the viewer demo agent's pure helper functions."""

import pytest

from parkinsons_Motor.demo import agent_runner


@pytest.fixture(autouse=True)
def forbid_llm_client_resolution(monkeypatch):
    """These helper tests must never need an LLM client or credentials."""
    def unexpected_call(*args, **kwargs):
        pytest.fail("_resolve_llm_client must not be called by these tests")

    monkeypatch.setattr(agent_runner, "_resolve_llm_client", unexpected_call)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            '{"dbs_amplitude": 1.2, "dbs_pulse_width": 0.13, "dbs_frequency": 130}',
            {"dbs_amplitude": 1.2, "dbs_pulse_width": 0.13, "dbs_frequency": 130},
        ),
        (
            'Agent response: {"dbs_amplitude": 0.9, "dbs_pulse_width": 0.12, '
            '"dbs_frequency": 120} — use conservative settings.',
            {"dbs_amplitude": 0.9, "dbs_pulse_width": 0.12, "dbs_frequency": 120},
        ),
        (
            '```json\n{"dbs_amplitude": 1.1, "dbs_pulse_width": 0.14, '
            '"dbs_frequency": 135}\n```',
            {"dbs_amplitude": 1.1, "dbs_pulse_width": 0.14, "dbs_frequency": 135},
        ),
        ("{}", {}),
    ],
)
def test_parse_json_action_accepts_json_and_wrapped_json(raw: str, expected: dict) -> None:
    assert agent_runner._parse_json_action(raw) == expected


@pytest.mark.parametrize("raw", ["", "not JSON", "Here is an action: {not valid}", "[]"])
def test_parse_json_action_returns_none_for_garbage(raw: str) -> None:
    assert agent_runner._parse_json_action(raw) is None


def test_build_prompt_includes_task_step_and_observation_values() -> None:
    observation = {
        "beta_arv": 0.12345,
        "tremor_arv": 0.23456,
        "force_preserved": 0.87654,
        "side_effect_load": 0.34567,
        "beta_trend": 0.01234,
        "tremor_trend": -0.02345,
        "side_effect_rate": 0.03456,
        "gamma_arv": 0.45678,
        "dbs_entrainment": 0.56789,
        "target_output": -0.67891,
    }

    prompt = agent_runner._build_prompt(7, "exercise_bout", observation, ["previous step"])

    assert "Task: exercise_bout" in prompt
    assert "Step: 7" in prompt
    assert "Context: Exercise burst" in prompt
    for field, value in observation.items():
        formatted = (
            f"{value:+.4f}"
            if field in {"beta_trend", "tremor_trend", "side_effect_rate"}
            else f"{value:.4f}"
        )
        assert f"{field}={formatted}" in prompt


@pytest.mark.parametrize("task_id", sorted(agent_runner.TASK_LIMITS))
def test_heuristic_action_returns_bounded_action_for_every_demo_task(task_id: str) -> None:
    observation = {
        "beta_arv": 0.8,
        "tremor_arv": 0.7,
        "force_preserved": 0.9,
        "side_effect_load": 0.2,
        "beta_trend": 0.02,
        "tremor_trend": 0.01,
        "dbs_amplitude_ma": 1.0,
        "target_output": 0.75,
        "medication_phase": 0.6,
    }

    action = agent_runner._heuristic_action(observation, task_id)

    assert isinstance(action, agent_runner.ParkinsonsMotorAction)
    assert -1.0 <= action.motor_command <= 1.0
    assert 0.0 <= action.dbs_amplitude <= 5.0
    assert 0.06 <= action.dbs_pulse_width <= 0.20
    assert 60.0 <= action.dbs_frequency <= 185.0
