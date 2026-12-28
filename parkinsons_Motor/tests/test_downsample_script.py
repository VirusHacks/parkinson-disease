"""scripts/data/downsample_fleming_outputs.py reproduces the x100 thinning without touching its input."""

import csv
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "data" / "downsample_fleming_outputs.py"
FILES = ("Force_amplitude_values.csv", "Force_times.csv", "sEMG_values.csv", "sEMG_times.csv")


def make_raw(directory: Path, rows: int = 1000) -> None:
    directory.mkdir()
    for name in FILES:
        (directory / name).write_text("".join(f"{i}\n" for i in range(rows)))


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_keeps_every_hundredth_row_starting_at_the_first(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_raw(raw)
    result = run(str(raw), "--output", str(out))
    assert result.returncode == 0, result.stderr
    for name in FILES:
        assert (out / name).read_text().split() == [str(i) for i in range(0, 1000, 100)]
        assert (raw / name).read_text().count("\n") == 1000  # input untouched


def test_factor_is_configurable(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_raw(raw, rows=10)
    assert run(str(raw), "--output", str(out), "--factor", "5").returncode == 0
    assert (out / "Force_times.csv").read_text().split() == ["0", "5"]


def test_retained_rows_preserve_quoted_and_unicode_fields(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_raw(raw, rows=3)
    name = "Force_times.csv"
    (raw / name).write_text('0,"Café, nord"\n1,skip\n2,"東京, ""est"""\n', encoding="utf-8")
    result = run(str(raw), "--output", str(out), "--factor", "2")
    assert result.returncode == 0, result.stderr
    with (out / name).open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream, strict=True)) == [
            ["0", "Café, nord"],
            ["2", '東京, "est"'],
        ]


def test_refuses_to_overwrite_its_input(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    make_raw(raw)
    result = run(str(raw), "--output", str(raw))
    assert result.returncode != 0
    assert "never overwrites its input" in result.stderr
    assert (raw / "Force_times.csv").read_text().count("\n") == 1000


def test_missing_input_file_is_an_error(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    result = run(str(raw), "--output", str(tmp_path / "out"))
    assert result.returncode != 0
    assert "missing input file" in result.stderr
