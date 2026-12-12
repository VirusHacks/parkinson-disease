"""Constructor bounds of the PID baseline (issue #432)."""

from __future__ import annotations

import math

import pytest

from parkinsons_Motor.policies.pid import PIDPolicy


def test_defaults_are_valid() -> None:
    policy = PIDPolicy()
    assert policy.max_step == 0.15
    assert policy.integral_limit == 2.0
    assert (policy.min_amp, policy.max_amp) == (0.10, 2.20)


@pytest.mark.parametrize("name", ["max_step", "integral_limit", "min_amp", "max_amp"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_bounds_are_rejected(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=rf"^{name} must be finite"):
        PIDPolicy(**{name: value})


@pytest.mark.parametrize("name", ["max_step", "integral_limit", "min_amp", "max_amp"])
def test_negative_bounds_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match=rf"^{name} must be >= 0"):
        PIDPolicy(**{name: -0.01})


def test_reversed_amplitude_bounds_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"^min_amp \(2\.0\) must be <= max_amp \(1\.0\)"):
        PIDPolicy(min_amp=2.0, max_amp=1.0)


def test_zero_and_equal_boundaries_are_allowed() -> None:
    policy = PIDPolicy(max_step=0.0, integral_limit=0.0, min_amp=1.0, max_amp=1.0)
    assert policy.max_step == 0.0
    assert policy.integral_limit == 0.0
    assert policy.min_amp == policy.max_amp == 1.0
    assert PIDPolicy(min_amp=0.0).min_amp == 0.0
