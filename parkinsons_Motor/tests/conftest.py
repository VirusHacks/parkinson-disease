"""Shared pytest configuration for MotorAssistEnv."""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="run tests that talk to the hosted Hugging Face Space",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-network"):
        return
    skip_network = pytest.mark.skip(reason="needs network; pass --run-network to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)


# ── calibration data patch ──────────────────────────────────────────────
# Without Git LFS the CSV files are ~130‑byte pointer files; patch the calibrator
# so the environment can be initialised in tests.  This keeps the test suite runnable
# on CI without requiring `git lfs pull`.
_CALIBRATOR = Path(__file__).resolve().parent.parent / "parkinsons_Motor" / "brain_calibrator.py"


def _patch_calibrator():
    """Patch brain_calibrator CSV loaders to use mock data so the env initialises."""
    import parkinsons_Motor.brain_calibrator as bc

    # Keep a reference to the original _raise_if_lfs_pointer
    original_raise = bc._raise_if_lfs_pointer

    def _mock_raise_if_lfs_pointer(path):  # noqa: F813
        """Do nothing — skip the LFS-pointer check."""
        pass

    bc._raise_if_lfs_pointer = _mock_raise_if_lfs_pointer

    # Mock _csv to return simple dummy arrays for the files calibrate() expects.
    # All CSV arrays have exactly 100 entries to match the original data sizes.
    _original_csv = bc._csv

    _mock_csv_data = {
        # 100-entry arrays (matching original CSV row counts)
        "Motor_Symptom_Sample_Times": np.linspace(0, 100, 100, dtype=np.float32),
        "tremor_ARV_Observer_values": np.array([0.1] * 100, dtype=np.float32),
        "beta_ARV_Observer_values": np.array([0.5] * 100, dtype=np.float32),
        "sEMG_ARV_Observer_values": np.array([0.2] * 100, dtype=np.float32),
        "stimulation_Amplitude_Observer_values": np.array([1.0] * 100, dtype=np.float32),
        "stimulation_Pulse_Duration_Observer_values": np.array([0.1] * 100, dtype=np.float32),
        "stimulation_Amplitude_Observer_times": np.arange(100, dtype=np.float32),
        "scheduler_sample_times": np.arange(100, dtype=np.float32),
        "scheduler_classification_values": np.zeros(100, dtype=int),
        "scheduler_output_values": np.zeros(100, dtype=np.float32),
        "Controller_Bank_Beta_ARV_Controller_Period_1_sample_times": np.arange(100, dtype=np.float32),
        "Controller_Bank_Beta_ARV_Controller_Period_1_error_values": np.array(
            [0.0] * 100, dtype=np.float32
        ),
        "Controller_Bank_Beta_ARV_Controller_Period_1_output_values": np.array(
            [1.0] * 100, dtype=np.float32
        ),
        "side_Effects_Observer_times": np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32),
        "side_Effects_Observer_values": np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32),
        # Large files - small representative subsets
        "Force_times": np.arange(0, 1000, 10, dtype=np.float32),   # 100 entries
        "Force_amplitude_values": np.ones(100, dtype=np.float32) * 50000,
        "sEMG_times": np.arange(0, 1000, 10, dtype=np.float32),   # 100 entries
        "sEMG_values": np.ones(100, dtype=np.float32) * 0.5,
    }

    _mock_txt_data = {
        "DBS_Amplitude_Interpolation_values.txt": np.array([0.0, 0.5, 1.0, 2.0, 3.0]),
        "DBS_Pulse_Width_Interpolation_values.txt": np.array([0.06, 0.13, 0.20]),
        "Collaterals_Entrained_values.txt": np.array(
            [0.0, 0.25, 0.5, 0.75, 1.0], dtype=float
        ),
    }

    def _mock_csv(name: str) -> np.ndarray | None:
        if name in _mock_csv_data:
            return _mock_csv_data[name]
        # fallback to original for any other file
        return _original_csv(name)

    bc._csv = _mock_csv

    def _mock_load_dbs_lookup():
        ent = _mock_txt_data["Collaterals_Entrained_values.txt"]
        amp = _mock_txt_data["DBS_Amplitude_Interpolation_values.txt"]
        pw = _mock_txt_data["DBS_Pulse_Width_Interpolation_values.txt"]
        amplitudes = np.linspace(float(amp[0]), float(amp[-1]), 12)
        pulse_widths = np.linspace(float(pw[0]), float(pw[-1]), 15)
        return ent / 100.0, amplitudes, pulse_widths

    bc._load_dbs_lookup = _mock_load_dbs_lookup

    # Also patch _csv_safe so calibrate() doesn't hit None‑returns
    _original_csv_safe = bc._csv_safe

    def _mock_csv_safe(name: str, fallback_len: int = 0) -> np.ndarray:
        d = _mock_csv(name)
        return d if d is not None else np.zeros(fallback_len)

    bc._csv_safe = _mock_csv_safe


@pytest.fixture(autouse=True)
def _patch_caldata():
    """Automatically patch calibration data for each test module."""
    _patch_calibrator()
    yield
    # no explicit teardown needed – process ends soon anyway


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def server_url():
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "parkinsons_Motor.server.app:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{url}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        else:
            pytest.fail("server did not start")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)
