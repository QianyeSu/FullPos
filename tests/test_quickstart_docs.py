"""Execute core Quick Start snippets from README.md, README_PYPI.md, and docs/quickstart.rst."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_FENCED_PYTHON_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _extract_markdown_section(text: str, heading: str) -> str:
    """Return the Markdown body under ``heading`` up to the next level-2 heading."""
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*$(.*?)(?=^##\s+|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    assert match is not None, f"Could not find '## {heading}' section"
    return match.group(1)


def _extract_markdown_python_blocks(text: str, heading: str) -> list[str]:
    section = _extract_markdown_section(text, heading)
    return [match.group(1).strip() for match in _FENCED_PYTHON_RE.finditer(section)]


def _extract_rst_python_blocks(text: str) -> list[str]:
    lines = text.splitlines()
    blocks: list[str] = []
    idx = 0
    while idx < len(lines):
        if lines[idx].strip() == ".. code-block:: python":
            idx += 1
            while idx < len(lines) and (
                not lines[idx].strip() or lines[idx].lstrip().startswith(":")
            ):
                idx += 1
            block_lines: list[str] = []
            while idx < len(lines):
                line = lines[idx]
                if not line.strip():
                    block_lines.append("")
                    idx += 1
                elif line.startswith((" ", "\t")):
                    block_lines.append(line)
                    idx += 1
                else:
                    break
            code = textwrap.dedent("\n".join(block_lines)).strip()
            if code:
                blocks.append(code)
        else:
            idx += 1
    return blocks


def _collect_quickstart_snippets() -> list[tuple[str, str]]:
    snippets: list[tuple[str, str]] = []

    readme_blocks = _extract_markdown_python_blocks(
        (REPO_ROOT / "README.md").read_text(encoding="utf-8"),
        "Quick Start",
    )
    assert readme_blocks, "Expected at least one Python block in README.md Quick Start"
    for i, block in enumerate(readme_blocks, 1):
        snippets.append((f"README.md#quick-start-{i}", block))

    pypi_blocks = _extract_markdown_python_blocks(
        (REPO_ROOT / "README_PYPI.md").read_text(encoding="utf-8"),
        "Quick Start",
    )
    assert pypi_blocks, (
        "Expected at least one Python block in README_PYPI.md Quick Start"
    )
    for i, block in enumerate(pypi_blocks, 1):
        snippets.append((f"README_PYPI.md#quick-start-{i}", block))

    rst_blocks = _extract_rst_python_blocks(
        (REPO_ROOT / "docs" / "quickstart.rst").read_text(encoding="utf-8")
    )
    assert rst_blocks, "Expected at least one Python block in docs/quickstart.rst"
    for i, block in enumerate(rst_blocks, 1):
        snippets.append((f"docs/quickstart.rst#block-{i}", block))

    return snippets


_QUICKSTART_SNIPPETS = _collect_quickstart_snippets()


@pytest.mark.parametrize(
    ("label", "code"),
    _QUICKSTART_SNIPPETS,
    ids=[label for label, _ in _QUICKSTART_SNIPPETS],
)
def test_quickstart_snippet_executes(label: str, code: str) -> None:
    if ".fp." in code:
        assert "register_xarray_accessor(" in code, (
            f"{label} uses .fp accessor without calling register_xarray_accessor()"
        )
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(compile(code, label, "exec"), namespace)


def test_docs_installation_and_toctree_links() -> None:
    install_text = (REPO_ROOT / "docs" / "installation.rst").read_text(encoding="utf-8")
    assert "v0.2.0a0" not in install_text
    assert "python -m fullpos doctor" in install_text
    assert "python tools/doctor.py" not in install_text

    index_text = (REPO_ROOT / "docs" / "index.rst").read_text(encoding="utf-8")
    assert "\n   quickstart\n" in index_text
    assert "\n   tutorials\n" in index_text

    tutorials_text = (REPO_ROOT / "docs" / "tutorials.rst").read_text(encoding="utf-8")
    notebooks = sorted(
        p.name for p in (REPO_ROOT / "docs" / "notebooks").glob("*.ipynb")
    )
    assert len(notebooks) == 14
    for nb_name in notebooks:
        assert nb_name in tutorials_text, f"Missing {nb_name} in docs/tutorials.rst"

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "from fullpos import Regridder, regrid, spectral_wind_synthesis"
        not in readme_text
    )
