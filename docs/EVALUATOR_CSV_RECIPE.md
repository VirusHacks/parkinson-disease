# Recipe: summarize evaluator CSV results (standard library only)

When you run `parkinsons_Motor.evaluation.evaluate` with `--out <path>`, it writes one row per
episode to the CSV path derived with `Path.with_suffix(".csv")`. The last suffix is replaced: for
example, `--out results` writes `results.csv`, while `--out results.json` also writes `results.csv`
(not `results.json.csv`). The CSV columns are
`policy,privileged,task_id,seed,patient_profile_id,score,success,n_steps,total_reward`. This recipe
groups those rows by `(policy, task_id)` using only Python's standard library (`csv.DictReader`),
without `pandas` or recomputing confidence intervals.

## Script

Save as `summarize_eval_csv.py`:

```python
import csv
import sys
from collections import defaultdict
from pathlib import Path


def parse_csv_bool(raw: str) -> bool:
    """Parse CSV boolean strings explicitly (bool('False') is True in Python)."""
    val = raw.strip().lower()
    if val == "true":
        return True
    if val == "false":
        return False
    raise ValueError(f"unexpected boolean value: {raw!r}")


def summarize_csv(path: Path) -> None:
    groups: dict[tuple[str, str], list[tuple[float, bool]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["policy"], row["task_id"])
            groups[key].append((float(row["score"]), parse_csv_bool(row["success"])))

    if not groups:
        print("No episode rows found.")
        return

    for (policy, task_id), entries in sorted(groups.items()):
        runs = len(entries)
        mean_score = sum(score for score, _ in entries) / runs
        successes = sum(1 for _, ok in entries if ok)
        success_frac = successes / runs
        print(
            f"{policy:12s} | {task_id:8s} | runs={runs} | "
            f"mean_score={mean_score:.3f} | success={successes}/{runs} ({success_frac:.0%})"
        )


if __name__ == "__main__":
    summarize_csv(Path(sys.argv[1]))
```

## Example 1: synthetic CSV

The numbers below are **synthetic** sample values for illustration only (not benchmark or leaderboard results). Save as `synthetic_eval.csv`:

```csv
policy,privileged,task_id,seed,patient_profile_id,score,success,n_steps,total_reward
const_mid,False,easy,0,p0,0.580,True,36,21.4
const_mid,False,easy,1,p1,0.520,False,36,18.9
heuristic,False,easy,0,p0,0.720,True,36,26.1
heuristic,False,medium,0,p0,0.540,True,72,38.0
heuristic,False,medium,1,p1,0.460,False,72,31.2
```

Run:

```bash
python summarize_eval_csv.py synthetic_eval.csv
```

Expected output:

```text
const_mid    | easy     | runs=2 | mean_score=0.550 | success=1/2 (50%)
heuristic    | easy     | runs=1 | mean_score=0.720 | success=1/1 (100%)
heuristic    | medium   | runs=2 | mean_score=0.500 | success=1/2 (50%)
```

## Example 2: empty (header-only) CSV

Save as `empty_eval.csv`:

```csv
policy,privileged,task_id,seed,patient_profile_id,score,success,n_steps,total_reward
```

Run:

```bash
python summarize_eval_csv.py empty_eval.csv
```

Expected output:

```text
No episode rows found.
```

## Compare two saved runs

From the repository root, pass the earlier report first and the later report second:

```bash
python scripts/compare_eval_csv.py before.csv after.csv > changes.csv
```

The script matches `(policy, task_id, patient_profile_id, seed)` regardless of row order.
For a `matched` row, `score_after_minus_before` is the second score minus the first.
For example, a synthetic change from `0.58` to `0.61` gives `0.03`. A key found in just
one file is labelled `before_only` or `after_only` with a blank difference, not zero.
A duplicate key in either file stops the comparison and identifies the file, line and key.

This is a descriptive comparison only. It does not test statistical significance or prove
that a policy improved.
