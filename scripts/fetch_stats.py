#!/usr/bin/env python3
"""Fetch live PyPI, Hugging Face, and GitHub stats for MotorAssistEnv.

Zero external dependencies (Python standard library only). Read-only: prints no
tokens or secrets and makes no repository changes.

Each optional GitHub traffic lookup via `gh` has a 12-second timeout.
If a lookup times out or cannot start, only that measurement is left unavailable.

Usage:
    python3 scripts/fetch_stats.py             # Pretty terminal report
    python3 scripts/fetch_stats.py --markdown  # GitHub-flavored Markdown summary
    python3 scripts/fetch_stats.py --json      # Machine-readable JSON
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PYPI_PKG = "openenv-parkinsons-motor"
HF_SPACE = "virustechhacks/parkinsons_Motor"
HF_MODEL = "virustechhacks/dbs-grpo-qwen3-4b"
GH_REPO = "VirusHacks/parkinson-disease"
USER_AGENT = "motorassistenv-stats/1.0 (+https://github.com/VirusHacks/parkinson-disease)"


def _http_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 12.0,
) -> tuple[int, Any]:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return 0, None


def fetch_pypi() -> dict[str, Any]:
    meta_status, meta = _http_json(f"https://pypi.org/pypi/{PYPI_PKG}/json")
    version = meta["info"]["version"] if meta_status == 200 and isinstance(meta, dict) else None

    recent_status, recent = _http_json(f"https://pypistats.org/api/packages/{PYPI_PKG}/recent")
    overall_status, overall = _http_json(
        f"https://pypistats.org/api/packages/{PYPI_PKG}/overall?mirrors=false"
    )

    out: dict[str, Any] = {
        "package": PYPI_PKG,
        "version": version,
        "last_day": None,
        "last_week": None,
        "last_month": None,
        "total_no_mirrors": None,
        "status": "ok",
    }
    if recent_status == 200 and isinstance(recent, dict) and "data" in recent:
        data = recent["data"]
        out["last_day"] = data.get("last_day")
        out["last_week"] = data.get("last_week")
        out["last_month"] = data.get("last_month")
    elif recent_status == 404:
        out["status"] = "indexing (updates ~24h after first publish)"
    else:
        out["status"] = f"unavailable (HTTP {recent_status})"

    if overall_status == 200 and isinstance(overall, dict) and "data" in overall:
        out["total_no_mirrors"] = sum(
            int(row.get("downloads", 0))
            for row in overall["data"]
            if row.get("category") == "without_mirrors"
        )
    return out


def fetch_hf_space() -> dict[str, Any]:
    status, data = _http_json(f"https://huggingface.co/api/spaces/{HF_SPACE}")
    out: dict[str, Any] = {
        "id": HF_SPACE,
        "likes": None,
        "stage": None,
        "status": "ok" if status == 200 else f"unavailable (HTTP {status})",
    }
    if status == 200 and isinstance(data, dict):
        out["likes"] = data.get("likes")
        runtime = data.get("runtime")
        if isinstance(runtime, dict):
            out["stage"] = runtime.get("stage")
    return out


def fetch_hf_model() -> dict[str, Any]:
    status, data = _http_json(f"https://huggingface.co/api/models/{HF_MODEL}")
    out: dict[str, Any] = {
        "id": HF_MODEL,
        "downloads": None,
        "likes": None,
        "status": "ok" if status == 200 else f"unavailable (HTTP {status})",
    }
    if status == 200 and isinstance(data, dict):
        out["downloads"] = data.get("downloads")
        out["likes"] = data.get("likes")
    return out


def fetch_github() -> dict[str, Any]:
    headers: dict[str, str] = {}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    status, data = _http_json(f"https://api.github.com/repos/{GH_REPO}", headers=headers)
    out: dict[str, Any] = {
        "repo": GH_REPO,
        "stars": None,
        "forks": None,
        "open_issues": None,
        "views_14d": None,
        "unique_visitors_14d": None,
        "clones_14d": None,
        "unique_cloners_14d": None,
        "status": "ok" if status == 200 else f"unavailable (HTTP {status})",
    }
    if status == 200 and isinstance(data, dict):
        out["stars"] = data.get("stargazers_count")
        out["forks"] = data.get("forks_count")
        out["open_issues"] = data.get("open_issues_count")

    if shutil.which("gh"):
        for endpoint, count_key, uniq_key in (
            ("traffic/views", "views_14d", "unique_visitors_14d"),
            ("traffic/clones", "clones_14d", "unique_cloners_14d"),
        ):
            try:
                proc = subprocess.run(
                    ["gh", "api", f"repos/{GH_REPO}/{endpoint}"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=12.0,
                )
            except (subprocess.TimeoutExpired, OSError):
                continue
            if proc.returncode == 0:
                try:
                    t = json.loads(proc.stdout)
                    out[count_key] = t.get("count")
                    out[uniq_key] = t.get("uniques")
                except json.JSONDecodeError:
                    pass
    return out


def _fmt(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return f"{val:,}"
    return str(val)


def render_markdown(stats: dict[str, Any]) -> str:
    p = stats["pypi"]
    s = stats["hf_space"]
    m = stats["hf_model"]
    g = stats["github"]
    lines = [
        f"# MotorAssistEnv Package & Community Stats ({stats['fetched_at_utc']})",
        "",
        "## PyPI Downloads",
        "",
        "| Package | Latest | Last Day | Last Week | Last Month | Total (no mirrors) | Status |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :--- |",
        (
            f"| [`{PYPI_PKG}`](https://pypi.org/project/{PYPI_PKG}/) | `{_fmt(p['version'])}` | "
            f"{_fmt(p['last_day'])} | {_fmt(p['last_week'])} | {_fmt(p['last_month'])} | "
            f"{_fmt(p['total_no_mirrors'])} | {p['status']} |"
        ),
        "",
        "## Hugging Face Hub",
        "",
        f"- **Space** ([`{HF_SPACE}`](https://huggingface.co/spaces/{HF_SPACE})): "
        f"{_fmt(s['likes'])} likes · runtime `{_fmt(s['stage'])}` ({s['status']})",
        f"- **LoRA Model** ([`{HF_MODEL}`](https://huggingface.co/{HF_MODEL})): "
        f"{_fmt(m['downloads'])} recent downloads · {_fmt(m['likes'])} likes ({m['status']})",
        "",
        "## GitHub Repository",
        "",
        f"- **Stars:** {_fmt(g['stars'])} · **Forks:** {_fmt(g['forks'])} · "
        f"**Open Issues & PRs:** {_fmt(g['open_issues'])}",
    ]
    if g["views_14d"] is not None or g["clones_14d"] is not None:
        lines.append(
            f"- **14-Day Traffic:** {_fmt(g['views_14d'])} views "
            f"({_fmt(g['unique_visitors_14d'])} unique) · "
            f"{_fmt(g['clones_14d'])} clones ({_fmt(g['unique_cloners_14d'])} unique)"
        )
    lines.extend(
        [
            "",
            "## External Dashboards",
            "",
            f"- **PyPI:** [pepy.tech](https://pepy.tech/projects/{PYPI_PKG}) · "
            f"[pypistats.org](https://pypistats.org/packages/{PYPI_PKG})",
            "- **CodeTriage:** [codetriage.com/virushacks/parkinson-disease](https://www.codetriage.com/virushacks/parkinson-disease)",
            f"- **GitHub Traffic:** [Insights → Traffic](https://github.com/{GH_REPO}/graphs/traffic)",
        ]
    )
    return "\n".join(lines) + "\n"


def render_text(stats: dict[str, Any]) -> str:
    p = stats["pypi"]
    s = stats["hf_space"]
    m = stats["hf_model"]
    g = stats["github"]
    lines = [
        f"=== MotorAssistEnv stats ({stats['fetched_at_utc']}) ===",
        "",
        f"PyPI ({PYPI_PKG} v{_fmt(p['version'])}) [{p['status']}]:",
        f"  day: {_fmt(p['last_day'])} | week: {_fmt(p['last_week'])} | "
        f"month: {_fmt(p['last_month'])} | total: {_fmt(p['total_no_mirrors'])}",
        f"Hugging Face Space ({HF_SPACE}) [{s['status']}]:",
        f"  likes: {_fmt(s['likes'])} | stage: {_fmt(s['stage'])}",
        f"Hugging Face Model ({HF_MODEL}) [{m['status']}]:",
        f"  downloads: {_fmt(m['downloads'])} | likes: {_fmt(m['likes'])}",
        f"GitHub ({GH_REPO}) [{g['status']}]:",
        f"  stars: {_fmt(g['stars'])} | forks: {_fmt(g['forks'])} | open: {_fmt(g['open_issues'])}",
    ]
    if g["views_14d"] is not None or g["clones_14d"] is not None:
        lines.append(
            f"  14d views: {_fmt(g['views_14d'])} ({_fmt(g['unique_visitors_14d'])} unique) | "
            f"14d clones: {_fmt(g['clones_14d'])} ({_fmt(g['unique_cloners_14d'])} unique)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch live PyPI, Hugging Face, and GitHub stats for MotorAssistEnv."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--markdown", action="store_true", help="Output GitHub-flavored Markdown.")
    group.add_argument("--json", action="store_true", help="Output raw JSON.")
    parser.add_argument(
        "--summary-file",
        type=Path,
        help="Also append the Markdown report to this file (e.g. $GITHUB_STEP_SUMMARY).",
    )
    args = parser.parse_args(argv)

    stats = {
        "fetched_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "pypi": fetch_pypi(),
        "hf_space": fetch_hf_space(),
        "hf_model": fetch_hf_model(),
        "github": fetch_github(),
    }

    if args.summary_file:
        with args.summary_file.open("a", encoding="utf-8") as fh:
            fh.write(render_markdown(stats))

    if args.json:
        print(json.dumps(stats, indent=2))
    elif args.markdown:
        print(render_markdown(stats), end="")
    else:
        print(render_text(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
