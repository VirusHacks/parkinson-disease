"""Every relative link in the repository's Markdown must point at an existing file."""

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VENDORED = ("parkinsons_Motor/static/",)
LINK = re.compile(r"\]\(([^)\s]+)\)")
CODE_BLOCK = re.compile(r"```.*?```", flags=re.S)


def markdown_files() -> list[str]:
    output = subprocess.run(
        ["git", "ls-files", "-z", "*.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    return [f for f in output.split("\0") if f and not f.startswith(VENDORED)]


def relative_links(path: Path) -> list[str]:
    text = CODE_BLOCK.sub("", path.read_text(encoding="utf-8", errors="replace"))
    targets = []
    for match in LINK.finditer(text):
        target = match.group(1).split("#", 1)[0]
        if target and not re.match(r"^[a-z]+:", target):
            targets.append(target)
    return targets


@pytest.mark.parametrize("doc", markdown_files())
def test_relative_links_resolve(doc: str) -> None:
    path = REPO_ROOT / doc
    missing = [t for t in relative_links(path) if not (path.parent / t).exists()]
    assert not missing, f"{doc} links to missing files: {missing}"


def test_markdown_files_handles_spaces_non_ascii_and_vendored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=(
                "README.md\0"
                "docs/first contribution.md\0"
                "docs/guía.md\0"
                "docs/文档.md\0"
                "parkinsons_Motor/static/README.md\0"
            ),
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = markdown_files()

    assert result == [
        "README.md",
        "docs/first contribution.md",
        "docs/guía.md",
        "docs/文档.md",
    ]
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == ["git", "ls-files", "-z", "*.md"]
    assert kwargs["cwd"] == REPO_ROOT
    assert kwargs["check"] is True


def test_markdown_files_empty_output(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert markdown_files() == []
