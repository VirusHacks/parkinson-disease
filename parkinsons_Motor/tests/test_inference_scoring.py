"""Tests for the inference script: import behaviour and episode scoring."""

import importlib

import pytest

# Every environment variable _resolve_llm_config() looks at.
_CREDENTIAL_VARS = (
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "API_KEY",
    "HF_TOKEN",
    "API_BASE_URL",
    "OPENAI_BASE_URL",
    "HF_API_BASE_URL",
    "MODEL_NAME",
    "OPENAI_MODEL",
    "HF_MODEL_NAME",
)


@pytest.fixture
def inference():
    # Importing needs no credentials (see test below); reload so the fixture
    # always hands out the module as imported in a clean interpreter.
    import parkinsons_Motor.inference as module

    return importlib.reload(module)


def test_import_succeeds_without_credentials(monkeypatch):
    # Regression test for #56: importing the module used to load .env and
    # resolve LLM credentials at import time, raising RuntimeError when no
    # credentials were set. Importing must stay side-effect free.
    for var in _CREDENTIAL_VARS:
        monkeypatch.delenv(var, raising=False)
    import parkinsons_Motor.inference as module

    module = importlib.reload(module)

    assert module is not None


def test_genuine_zero_grader_score_is_kept(inference):
    # A failed episode scored 0.0 by the grader must not be replaced by mean reward.
    assert inference._episode_score(0.0, [0.5, 0.5, 0.49]) == 0.0


def test_positive_grader_score_is_used(inference):
    assert inference._episode_score(0.73, [0.1, 0.2]) == 0.73


def test_ungraded_episode_falls_back_to_clipped_mean_reward(inference):
    assert inference._episode_score(None, [0.2, 0.4]) == pytest.approx(0.3)
    assert inference._episode_score(None, [1.5, 2.5]) == 1.0
    assert inference._episode_score(None, [-1.0]) == 0.0


def test_no_rewards_scores_zero(inference):
    assert inference._episode_score(None, []) == 0.0
