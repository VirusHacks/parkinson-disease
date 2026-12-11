"""Regression tests for the documentation site's MkDocs hooks."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

HOOK_PATH = Path(__file__).resolve().parents[2] / "scripts" / "mkdocs_hooks.py"
SPEC = importlib.util.spec_from_file_location("mkdocs_hooks", HOOK_PATH)
hooks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hooks)


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        ("<h1>Title</h1><p>First <strong>summary</strong>.</p><p>Later.</p>", "First summary."),
        ("<!-- note --><p><img src='badge.svg'></p><p>Real text.</p>", "Real text."),
        (
            "<pre><code>example</code></pre><p>A <a href='x'>link</a> &amp; code.</p>",
            "A link & code.",
        ),
        ("<ul><li><p>List text.</p></li></ul><p>Summary.</p>", "Summary."),
        ("<p>Line one<br>line two\n  continues.</p>", "Line one line two continues."),
        ("<h1>Title</h1><p>  </p>", ""),
    ],
)
def test_extract_description(html, expected):
    assert hooks.extract_description(html) == expected


def test_long_description_is_truncated_at_word_boundary():
    text = "word " * 80
    result = hooks.extract_description(f"<p>{text}</p>")
    assert len(result) <= 160
    assert result.endswith("word…")


def test_page_description_preserves_front_matter_and_html():
    html = "<p>Generated summary.</p>"
    page = SimpleNamespace(meta={"description": "Explicit description."})
    assert hooks.on_page_content(html, page, None, None) == html
    assert page.meta["description"] == "Explicit description."


def test_page_description_sets_metadata_and_falls_back_when_empty():
    page = SimpleNamespace(meta={})
    html = "<p>Page summary.</p>"
    assert hooks.on_page_content(html, page, None, None) == html
    assert page.meta["description"] == "Page summary."
    empty = SimpleNamespace(meta={})
    hooks.on_page_content("<h1>Title</h1>", empty, None, None)
    assert "description" not in empty.meta


def test_existing_link_rewriting_is_unchanged():
    page = SimpleNamespace(file=SimpleNamespace(src_uri="TASKS.md"))
    markdown = "[Results](../outputs/result.json)"
    assert hooks.on_page_markdown(markdown, page, None, None) == (
        f"[Results]({hooks.REPO}outputs/result.json)"
    )
    page.file.src_uri = "nested/TASKS.md"
    assert hooks.on_page_markdown(markdown, page, None, None) == markdown
