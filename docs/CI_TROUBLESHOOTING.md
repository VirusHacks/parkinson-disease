# CI Check Troubleshooting Guide

This guide explains how to read a failing GitHub Actions check on your pull request, reproduce it locally, and decide what to do next. Passing CI checks are one requirement for review; maintainers still review every pull request before merging (see [CONTRIBUTING.md](../CONTRIBUTING.md#making-a-change)).

## 1. Find the first useful error in GitHub Actions

When a check fails on your pull request:

1. Open the **Checks** tab on the pull request (or click **Details** next to the failing check at the bottom of the PR).
2. In the left sidebar, click the job marked with a red **X** (for example, `Lint (ruff)`, `Type check (pyright)`, `Tests (Python 3.12)`, or `Docker image (Hugging Face Space)`).
3. Expand the failed step—usually the only step with a red **X**.
4. **Scroll up to the first failure or traceback**, not just the final `Process completed with exit code 1` line at the bottom. GitHub Actions prints setup output first, then the actual error, and often a summary at the end; the first failing file, line number, or assertion is what tells you what broke.

### Annotated CI log example

Below is a synthetic `Tests (Python 3.12)` log excerpt showing what to read and what to skip:

```text
Run uv run pytest --cov --cov-report=term-missing:skip-covered ...
============================= test session starts ==============================
platform linux -- Python 3.12.x, pytest-x.y.z
...
tests/test_action_bounds.py ........                                     [ 15%]
tests/test_golden_scores.py ...F                                         [ 22%]  <-- 1. First failed test ('F')
...
=================================== FAILURES ===================================
_____________________ test_scores_match_golden[easy-seed0] _____________________  <-- 2. Exact failing test & case

    @pytest.mark.parametrize("expected", GOLDEN, ids=lambda g: f"{g['task_id']}-seed{g['seed']}")
    def test_scores_match_golden(env: ParkinsonsMotorEnvironment, expected: dict) -> None:
        actual = reference_rollout(env, expected["task_id"], expected["seed"])
>       assert actual["grader_score"] == pytest.approx(expected["grader_score"], abs=1e-6)
E       AssertionError: assert 0.712345 == 0.812345 ± 1.0e-06             <-- 3. First actionable error
...
=========================== short test summary info ============================
FAILED tests/test_golden_scores.py::test_scores_match_golden[easy-seed0]
Error: Process completed with exit code 1.                                        <-- 4. Generic exit line (ignore)
```

Focus on markers **2** and **3**: the failing test name, the file and line number, and the `AssertionError` (or `ruff` rule code / `pyright` diagnostic).

## 2. Map CI jobs to local commands

The workflows in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and [`.github/workflows/docs.yml`](../.github/workflows/docs.yml) correspond directly to targets in the [`Makefile`](../Makefile) and commands run inside `parkinsons_Motor/`:

| CI job / step | What it checks | Local `make` command (repo root) | Direct `uv` / CLI command |
|---|---|---|---|
| `Lint (ruff)` — `ruff check` & `ruff format --check` | Linting and code formatting across the repo | `make lint` (auto-fix with `make format`) | `uvx ruff@0.17.6 check .` and `uvx ruff@0.17.6 format --check .` |
| `Type check (pyright)` — `pyright` | Static type checks on `parkinsons_Motor` (Python 3.11) | `make typecheck` | `cd parkinsons_Motor && uv sync --locked --extra dev && uvx pyright@1.1.414` |
| `Tests (Python 3.11–3.14)` — `Run tests with coverage` | Full offline `pytest` suite and coverage | `make test` (or `make coverage`) | `cd parkinsons_Motor && uv run pytest` (or `uv run pytest tests/<file>.py` for one file) |
| `Docker image (Hugging Face Space)` | Container build, `/health`, and `/reset` | `make serve` (runs the server without Docker) | `docker build -t motorassistenv:ci parkinsons_Motor` |
| `Docs` — `Build site` (`mkdocs build --strict`) | Docs build and internal links (when `docs/` or `mkdocs.yml` changes) | `make docs` (local preview server) | `uvx --with mkdocs-material==9.7.6 mkdocs build --strict -d site` |

Tips for common local mismatches:

- **Git LFS pointer files:** The `Tests` job checks out the repo with `lfs: true`. If `pytest` passes in CI or fails locally on calibration data, run `make doctor` (or `git lfs pull` followed by `make install`).
- **Python version differences:** CI runs `pytest` on Python `3.11`, `3.12`, `3.13`, and `3.14`, and runs `pyright` against `3.11`. If only one matrix version fails in CI, test that version locally with `uv run --python 3.11 pytest` (substituting the failing version).
- **Docs strict mode:** If you add or rename a page in `docs/`, make sure relative links resolve (`cd parkinsons_Motor && uv run pytest tests/test_docs_links.py`) and check `mkdocs.yml` navigation if the `Docs` workflow fails.

## 3. Golden-score failures (`test_golden_scores.py`)

`parkinsons_Motor/tests/test_golden_scores.py` pins `grader_score`, `total_reward` (within `1e-6`), and `episode_success` for a fixed reference policy across every public task and seed.

If `test_scores_match_golden` or `test_golden_covers_every_public_task` fails:

- **Do not blindly run `make golden` (`python -m parkinsons_Motor.tests.golden`) just to make CI green.** A golden-score failure means environment dynamics, calibration, events, rewards, graders, or task definitions changed numerically or behaviorally.
- **Investigate first:** Confirm whether your change was supposed to affect simulation or grading results. If it was not, you likely found a regression.
- **If the change is intentional:** Follow the full checklist in [CONTRIBUTING.md — Changes that affect results](../CONTRIBUTING.md#changes-that-affect-results) (document before/after numbers for affected tasks and seeds, update `outputs/` and any quoting docs, regenerate golden scores, and add an entry to `CHANGELOG.md`).

## 4. Non-code failures: skipped jobs and infrastructure outages

Not every non-green status means your code is broken:

- **Skipped or cancelled jobs:**
  - **Upstream job failure (`needs:`):** A downstream job such as `Publish to GitHub Pages` in `.github/workflows/docs.yml` is skipped if the `Build site` job fails (or on pull requests, where deploy is skipped by design). Fix the upstream job first.
  - **Path filters:** Workflows like `Docs` only run when files matching their `paths:` filter change.
  - **Superseded runs:** Both `ci.yml` and `docs.yml` set `cancel-in-progress: true`. If you push a new commit while an earlier run is still executing, the older run is cancelled automatically—check the latest commit's run instead.
- **Infrastructure, runner, or service failures:**
  - Failures during `actions/checkout`, `astral-sh/setup-uv`, package downloads (PyPI / Docker Hub), GitHub Actions runner allocation, or repository billing/quota limits are environment issues rather than code bugs.
  - Look at which step failed: if it failed *before* `ruff`, `pyright`, `pytest`, `docker build`, or `mkdocs build` even started, or reports a network timeout / HTTP 5xx / runner error, wait a few minutes and check the [GitHub Status](https://www.githubstatus.com/) page or ask a maintainer to re-run the workflow.

## 5. How to ask for help

If a CI failure still doesn't make sense after checking the log and running the matching local command, ask in the pull request thread or [GitHub Discussions (Q&A)](https://github.com/VirusHacks/parkinson-disease/discussions/categories/q-a) and include:

1. **A link to the failing GitHub Actions job** (not just a screenshot of the red X).
2. **The exact local command you ran** (plus your OS and Python version, e.g., `make test` on Windows / Python 3.12), and whether it passed or failed locally.
3. **A short, redacted error excerpt** showing the first traceback, rule code, or failing assertion—remove any credentials or private local paths before posting.
