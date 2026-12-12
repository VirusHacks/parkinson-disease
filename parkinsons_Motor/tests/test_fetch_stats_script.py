"""Offline unit tests for scripts/fetch_stats.py."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fetch_stats.py"
SPEC = importlib.util.spec_from_file_location("fetch_stats", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
fetch_stats = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch_stats)

SAMPLE_STATS = {
    "fetched_at_utc": "2026-12-12 09:00 UTC",
    "pypi": {
        "package": "openenv-parkinsons-motor",
        "version": "0.2.1",
        "last_day": 12,
        "last_week": 84,
        "last_month": 320,
        "total_no_mirrors": 320,
        "status": "ok",
    },
    "hf_space": {
        "id": "virustechhacks/parkinsons_Motor",
        "likes": 5,
        "stage": "RUNNING",
        "status": "ok",
    },
    "hf_model": {
        "id": "virustechhacks/dbs-grpo-qwen3-4b",
        "downloads": 42,
        "likes": 3,
        "status": "ok",
    },
    "github": {
        "repo": "VirusHacks/parkinson-disease",
        "stars": 10,
        "forks": 13,
        "open_issues": 81,
        "views_14d": 250,
        "unique_visitors_14d": 90,
        "clones_14d": 40,
        "unique_cloners_14d": 15,
        "status": "ok",
    },
}


@pytest.mark.parametrize(
    "views_error",
    [
        subprocess.TimeoutExpired("gh", 12, stderr=b"private auth output"),
        FileNotFoundError("gh"),
    ],
    ids=["timeout", "missing-gh"],
)
def test_failed_views_lookup_preserves_public_stats_and_clones(
    monkeypatch, capsys, views_error
) -> None:
    repo = {"stargazers_count": 10, "forks_count": 13, "open_issues_count": 81}
    monkeypatch.setattr(fetch_stats, "_http_json", lambda url, headers: (200, repo))
    monkeypatch.setattr(fetch_stats.shutil, "which", lambda name: "gh")
    clones = subprocess.CompletedProcess(["gh"], 0, stdout='{"count": 40, "uniques": 15}')
    run = Mock(side_effect=[views_error, clones])
    monkeypatch.setattr(subprocess, "run", run)

    result = fetch_stats.fetch_github()

    assert result == {**SAMPLE_STATS["github"], "views_14d": None, "unique_visitors_14d": None}
    assert capsys.readouterr() == ("", "")
    assert [call.args[0][-1] for call in run.call_args_list] == [
        f"repos/{fetch_stats.GH_REPO}/traffic/views",
        f"repos/{fetch_stats.GH_REPO}/traffic/clones",
    ]
    for call in run.call_args_list:
        assert 0 < call.kwargs["timeout"] < float("inf")
        assert call.kwargs["capture_output"]


def test_render_markdown_includes_all_sections() -> None:
    md = fetch_stats.render_markdown(SAMPLE_STATS)
    assert "openenv-parkinsons-motor" in md
    assert "`0.2.1`" in md
    assert "RUNNING" in md
    assert "250 views (90 unique)" in md


def test_render_text_handles_missing_values() -> None:
    sparse = {
        **SAMPLE_STATS,
        "pypi": {**SAMPLE_STATS["pypi"], "last_day": None, "version": None},
        "github": {**SAMPLE_STATS["github"], "views_14d": None, "clones_14d": None},
    }
    text = fetch_stats.render_text(sparse)
    assert "day: —" in text
    assert "14d views" not in text
