"""Public and held-out evaluation suite for the Parkinson's Motor benchmark."""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
from collections.abc import Callable, Iterable
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, TypedDict

from scipy import stats

from parkinsons_Motor.policies.scripted import (
    constant_policy,
    no_dbs_policy,
    reference_policy,
    safety_aware_policy,
)
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

TASKS = ["easy", "medium", "hard"]
EXTENDED_TASKS = [
    "fragile_patient",
    "refractory_patient",
    "personalization_generalization",
]
PUBLIC_SEEDS = [0, 1, 2, 3]
HELDOUT_CONFIG = {
    "easy": {"seed": 101, "patient_profile_id": "fragile"},
    "medium": {"seed": 102, "patient_profile_id": "fragile"},
    "hard": {"seed": 103, "patient_profile_id": "refractory"},
    "fragile_patient": {"seed": 104, "patient_profile_id": "fragile"},
    "refractory_patient": {"seed": 105, "patient_profile_id": "refractory"},
    "personalization_generalization": {"seed": 106, "patient_profile_id": "refractory"},
}

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmark"
JSON_PATH = OUTPUT_DIR / "benchmark_eval.json"
MD_PATH = OUTPUT_DIR / "benchmark_eval.md"


POLICIES: dict[str, Callable] = {
    "no_dbs": no_dbs_policy,
    "const_low": constant_policy(0.3, 0.08),
    "const_mid": constant_policy(0.8, 0.10),
    "const_high": constant_policy(3.0, 0.20),
    "safety_aware": safety_aware_policy,
    "reference": reference_policy,
}


class EpisodeRun(TypedDict):
    """One scripted-policy episode, as returned by :func:`run_episode`."""

    score: float
    success: bool
    patient_profile_id: Any
    score_details: dict[str, Any]


def run_episode(
    task_id: str,
    seed: int,
    policy_fn: Callable,
    patient_profile_id: str | None = None,
) -> EpisodeRun:
    env = ParkinsonsMotorEnvironment()
    obs = env.reset(task_id=task_id, seed=seed, patient_profile_id=patient_profile_id)
    profile_id = obs.metadata["patient_profile_id"]

    while not obs.done:
        obs = env.step(policy_fn(obs))

    return {
        "score": float(obs.grader_score),
        "success": bool(obs.episode_success),
        "patient_profile_id": profile_id,
        "score_details": obs.metadata.get("score_details", {}),
    }


def summarize_scores(scores: Iterable[float]) -> dict[str, float]:
    """Summary statistics across seeds.

    ``std`` is the population standard deviation (kept for compatibility);
    ``sample_std`` and the two-sided 95% Student-t confidence interval of the
    mean are what results should be reported with.
    """
    values = list(scores)
    if not values:
        return {
            "n": 0, "mean": 0.0, "std": 0.0, "sample_std": 0.0,
            "ci95_low": 0.0, "ci95_high": 0.0, "min": 0.0, "max": 0.0,
        }  # fmt: skip
    n = len(values)
    mean = statistics.mean(values)
    sample_std = statistics.stdev(values) if n > 1 else 0.0
    half_width = stats.t.ppf(0.975, n - 1) * sample_std / n**0.5 if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "std": statistics.pstdev(values),
        "sample_std": sample_std,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "min": min(values),
        "max": max(values),
    }


def format_summary(summary: dict[str, float]) -> str:
    return (
        f"{summary['mean']:.3f} [95% CI {summary['ci95_low']:.3f}, {summary['ci95_high']:.3f}] "
        f"(n={summary['n']}, min={summary['min']:.3f}, max={summary['max']:.3f})"
    )


def _evaluate_task_set(task_ids: list[str]) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    for task_id in task_ids:
        task_results: dict[str, object] = {}
        for name, policy_fn in POLICIES.items():
            runs = [run_episode(task_id, seed, policy_fn) for seed in PUBLIC_SEEDS]
            scores = [float(run["score"]) for run in runs]
            task_results[name] = {
                "summary": summarize_scores(scores),
                "successes": sum(1 for run in runs if run["success"]),
                "num_runs": len(runs),
                "profiles": [str(run["patient_profile_id"]) for run in runs],
                "runs": runs,
            }
        results[task_id] = task_results
    return results


def evaluate_public() -> dict[str, dict[str, object]]:
    return _evaluate_task_set(TASKS)


def evaluate_extended() -> dict[str, dict[str, object]]:
    return _evaluate_task_set(EXTENDED_TASKS)


def evaluate_heldout() -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    for task_id in TASKS + EXTENDED_TASKS:
        cfg = HELDOUT_CONFIG[task_id]
        task_results: dict[str, object] = {}
        for name, policy_fn in POLICIES.items():
            run = run_episode(
                task_id,
                int(cfg["seed"]),
                policy_fn,
                patient_profile_id=str(cfg["patient_profile_id"]),
            )
            task_results[name] = run
        results[task_id] = task_results
    return results


def provenance() -> dict[str, object]:
    """Record which code produced a report, so stale results can be recognised."""

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    def package_version_of(dist_name: str) -> str | None:
        try:
            return version(dist_name)
        except PackageNotFoundError:
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "package_version": package_version_of("openenv-parkinsons_Motor"),
        "python_version": platform.python_version() or None,
        "numpy_version": package_version_of("numpy"),
        "scipy_version": package_version_of("scipy"),
        "generated_on": date.today().isoformat(),
    }


def build_markdown(
    public: dict[str, dict[str, object]],
    extended: dict[str, dict[str, object]],
    heldout: dict[str, dict[str, object]],
    meta: dict[str, object] | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# Benchmark Evaluation Report")
    lines.append("")
    lines.append("This report is auto-generated by `parkinsons_Motor/evaluation/eval_suite.py`.")
    if meta:
        dirty = " (with uncommitted changes)" if meta.get("git_dirty") else ""
        lines.append(
            f"Generated on {meta.get('generated_on')} from commit "
            f"`{meta.get('git_commit')}`{dirty}, package version {meta.get('package_version')}."
        )
    lines.append("")
    lines.append("## Public Benchmark")
    lines.append("")
    for task_id in TASKS:
        lines.append(f"### {task_id}")
        lines.append("")
        lines.append("| Policy | Score | Success | Profiles |")
        lines.append("|---|---|---:|---|")
        for name, block in public[task_id].items():
            summary = format_summary(block["summary"])  # type: ignore[index]
            successes = block["successes"]  # type: ignore[index]
            num_runs = block["num_runs"]  # type: ignore[index]
            profiles = ", ".join(block["profiles"])  # type: ignore[index]
            lines.append(f"| {name} | {summary} | {successes}/{num_runs} | {profiles} |")
        lines.append("")

    lines.append("## Extended Scenario Tasks")
    lines.append("")
    lines.append("These are named benchmark-extension tasks requested in the implementation plan.")
    lines.append("")
    for task_id in EXTENDED_TASKS:
        lines.append(f"### {task_id}")
        lines.append("")
        lines.append("| Policy | Score | Success | Profiles |")
        lines.append("|---|---|---:|---|")
        for name, block in extended[task_id].items():
            summary = format_summary(block["summary"])  # type: ignore[index]
            successes = block["successes"]  # type: ignore[index]
            num_runs = block["num_runs"]  # type: ignore[index]
            profiles = ", ".join(block["profiles"])  # type: ignore[index]
            lines.append(f"| {name} | {summary} | {successes}/{num_runs} | {profiles} |")
        lines.append("")

    lines.append("## Held-Out Hard Cases")
    lines.append("")
    for task_id in TASKS + EXTENDED_TASKS:
        cfg = HELDOUT_CONFIG[task_id]
        lines.append(f"### {task_id} (`{cfg['patient_profile_id']}`, seed `{cfg['seed']}`)")
        lines.append("")
        lines.append("| Policy | Score | Success |")
        lines.append("|---|---:|---:|")
        for name, run in heldout[task_id].items():
            score = float(run["score"])  # type: ignore[index]
            success = bool(run["success"])  # type: ignore[index]
            lines.append(f"| {name} | {score:.3f} | {int(success)} |")
        lines.append("")

    lines.append("## Ladder Check")
    lines.append("")
    lines.append("- `no_dbs` should fail all core tasks.")
    lines.append("- Constant policies should mostly fail or remain marginal.")
    lines.append(
        "- `safety_aware` and `reference` should outperform simple constants on at least some tasks."
    )
    lines.append(
        "- Fragile, refractory, and personalization tasks should remain clearly harder than the public core ladder."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    public = evaluate_public()
    extended = evaluate_extended()
    heldout = evaluate_heldout()
    payload = {
        "public": public,
        "extended": extended,
        "heldout": heldout,
        "public_seeds": PUBLIC_SEEDS,
        "heldout_config": HELDOUT_CONFIG,
        "provenance": provenance(),
    }

    JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    MD_PATH.write_text(
        build_markdown(public, extended, heldout, payload["provenance"]), encoding="utf-8"
    )

    print("=" * 72)
    print("Parkinson's Motor Environment Evaluation Suite")
    print("=" * 72)
    print(f"Wrote {JSON_PATH}")
    print(f"Wrote {MD_PATH}")
    print("")

    for task_id in TASKS:
        print(f"Task: {task_id}")
        for name, block in public[task_id].items():
            summary = format_summary(block["summary"])  # type: ignore[index]
            successes = block["successes"]  # type: ignore[index]
            num_runs = block["num_runs"]  # type: ignore[index]
            profiles = block["profiles"]  # type: ignore[index]
            print(
                f"  {name:<12} score={summary:<30} "
                f"success={successes}/{num_runs} profiles={profiles}"
            )
        print("")

    print("Extended tasks:")
    for task_id in EXTENDED_TASKS:
        print(f"Task: {task_id}")
        for name, block in extended[task_id].items():
            summary = format_summary(block["summary"])  # type: ignore[index]
            successes = block["successes"]  # type: ignore[index]
            num_runs = block["num_runs"]  # type: ignore[index]
            profiles = block["profiles"]  # type: ignore[index]
            print(
                f"  {name:<12} score={summary:<30} "
                f"success={successes}/{num_runs} profiles={profiles}"
            )
        print("")


if __name__ == "__main__":
    main()
