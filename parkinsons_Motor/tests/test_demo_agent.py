"""Pure demo-agent helpers can be checked without an LLM connection."""

import pytest

from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.demo.agent_runner import _build_prompt, _heuristic_action, _parse_json_action
from parkinsons_Motor.tasks.registry import TASK_REGISTRY


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"dbs_amplitude": 1.2}', {"dbs_amplitude": 1.2}),
        ('Action: ```json\n{"dbs_amplitude": 1.2}\n```', {"dbs_amplitude": 1.2}),
        ("there is no JSON here", None),
        ('{"dbs_amplitude": }', None),
    ],
)
def test_parse_json_action_handles_json_wrappers_and_garbage(text, expected):
    assert _parse_json_action(text) == expected


def test_build_prompt_includes_task_and_observation_values():
    prompt = _build_prompt(
        7,
        "medium",
        {"beta_arv": 0.1234, "tremor_arv": 0.5678, "force_preserved": 0.9},
        [],
    )

    assert "Task: medium" in prompt
    assert "Step: 7" in prompt
    assert "beta_arv=0.1234" in prompt
    assert "tremor_arv=0.5678" in prompt


@pytest.mark.parametrize("task_id", sorted({task.task_id for task in TASK_REGISTRY.values()}))
def test_heuristic_fallback_returns_bounded_action_for_each_task(task_id):
    action = _heuristic_action(
        {
            "beta_arv": 0.8,
            "tremor_arv": 0.7,
            "side_effect_load": 0.4,
            "beta_trend": 0.02,
            "tremor_trend": 0.03,
            "dbs_amplitude_ma": 1.0,
            "target_output": -0.7,
        },
        task_id,
    )

    assert isinstance(action, ParkinsonsMotorAction)
    assert -1.0 <= action.motor_command <= 1.0
    assert 0.0 <= action.dbs_amplitude <= 5.0
    assert 0.06 <= action.dbs_pulse_width <= 0.20
    assert 60.0 <= action.dbs_frequency <= 185.0
