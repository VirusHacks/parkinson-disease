"""Smoke-test the quickstart notebook's offline Python cells."""

import json
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "quickstart_gym_controller.ipynb"


def test_quickstart_notebook_code_cells_run() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "__quickstart_notebook__"}
    executed = 0

    for index, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell.get("source", []))
        if "!" in code:
            continue
        exec(compile(code, f"{NOTEBOOK}:cell-{index}", "exec"), namespace)
        executed += 1

    assert executed, "expected at least one offline Python cell in the quickstart notebook"
