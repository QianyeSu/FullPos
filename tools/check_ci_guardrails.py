#!/usr/bin/env python3
"""Lightweight architectural, lazy-import, privacy, and PR-diff guardrails."""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import subprocess
import sys

sys.dont_write_bytecode = True

LOCAL_PATH_PREFIXES = ("/" + "Users/", "/" + "Volumes/")
FORBIDDEN_VERTICAL_IMPORTS = {"xarray", "pandas", "dask"}
APPROVED_DETACH_FILES = {"lib.rs", "frame.rs", "planner.rs"}
DEAD_CODE_RE = re.compile(r"allow\([^)]*dead_code")
RUST_MILESTONE_TEST_RE = re.compile(r"\bfn\s+test_(?:phase|audit)")
PY_MILESTONE_TEST_RE = re.compile(r"\bdef\s+test_(?:phase|audit)")


def scan_local_paths(root: pathlib.Path) -> list[str]:
    """Fail if tracked source, test, or workflow files contain local machine paths."""
    errors: list[str] = []
    for sub in ("rust", "src", "tests", "tools", ".github"):
        base = root / sub
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), 1):
                if any(prefix in line for prefix in LOCAL_PATH_PREFIXES):
                    rel = path.relative_to(root)
                    errors.append(f"local path leak: {rel}:{lineno}: {line.strip()}")
    return errors


def check_vertical_lazy_imports_source(source: str, label: str) -> list[str]:
    """Check one Python module source string for top-level heavy optional imports."""
    errors: list[str] = []
    tree = ast.parse(source, filename=label)
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top = alias.name.split(".", 1)[0]
                if top in FORBIDDEN_VERTICAL_IMPORTS:
                    errors.append(
                        f"lazy-import violation: {label}:{stmt.lineno}: "
                        f"top-level 'import {alias.name}' bypasses _xarray_compat"
                    )
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top = stmt.module.split(".", 1)[0]
            if top in FORBIDDEN_VERTICAL_IMPORTS:
                errors.append(
                    f"lazy-import violation: {label}:{stmt.lineno}: "
                    f"top-level 'from {stmt.module} import ...' bypasses _xarray_compat"
                )
    return errors


def scan_vertical_lazy_imports(root: pathlib.Path) -> list[str]:
    """Enforce lazy optional imports in pure-NumPy vertical modules."""
    errors: list[str] = []
    vertical_dir = root / "src" / "fullpos" / "_vertical"
    if not vertical_dir.exists():
        return errors
    for path in sorted(vertical_dir.glob("*.py")):
        if path.name == "_xarray_compat.py":
            continue
        source = path.read_text(encoding="utf-8")
        rel = str(path.relative_to(root))
        errors.extend(check_vertical_lazy_imports_source(source, rel))
    return errors


def scan_unapproved_detach(root: pathlib.Path) -> list[str]:
    """Defense-in-depth scan against new raw .detach( calls outside approved files."""
    errors: list[str] = []
    py_src = root / "rust" / "fullpos-py" / "src"
    if not py_src.exists():
        return errors
    for path in sorted(py_src.glob("*.rs")):
        if path.name in APPROVED_DETACH_FILES:
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            code = line.split("//", 1)[0]
            if ".detach(" in code:
                rel = path.relative_to(root)
                errors.append(
                    f"unapproved .detach(: {rel}:{lineno}: use crate::detach_scoped(...)"
                )
    return errors


def check_diff_added_line(path_str: str, lineno: str, line: str) -> str | None:
    """Validate one newly added PR-diff line against dead_code & milestone-test rules."""
    if path_str.startswith("rust/") and path_str.endswith(".rs"):
        if DEAD_CODE_RE.search(line):
            return (
                f"new #[allow(dead_code)] in PR diff: {path_str}:{lineno}: {line.strip()}"
            )
        if RUST_MILESTONE_TEST_RE.search(line):
            return (
                f"milestone test name in PR diff: {path_str}:{lineno}: {line.strip()}"
            )
    elif path_str.startswith("tests/") and path_str.endswith(".py"):
        if PY_MILESTONE_TEST_RE.search(line):
            return (
                f"milestone test name in PR diff: {path_str}:{lineno}: {line.strip()}"
            )
    return None


def scan_pr_diff(root: pathlib.Path, base_ref: str) -> list[str]:
    """Scan added lines in git diff <base_ref>...HEAD for regressions."""
    diff = subprocess.check_output(
        ["git", "diff", "--unified=0", "--no-color", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    errors: list[str] = []
    current_file: str | None = None
    line_num = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            current_file = raw[6:]
            continue
        if raw.startswith("+++ "):
            current_file = None
            continue
        m = hunk_re.match(raw)
        if m:
            line_num = int(m.group(1))
            continue
        if raw.startswith("+") and current_file is not None:
            added = raw[1:]
            err = check_diff_added_line(current_file, str(line_num), added)
            if err:
                errors.append(err)
            line_num += 1
    return errors


def run_all(root: pathlib.Path, base_ref: str | None = None) -> list[str]:
    """Run all guardrail checks and return diagnostic messages."""
    errors: list[str] = []
    errors.extend(scan_local_paths(root))
    errors.extend(scan_vertical_lazy_imports(root))
    errors.extend(scan_unapproved_detach(root))
    if base_ref:
        errors.extend(scan_pr_diff(root, base_ref))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Optional git base ref (e.g. origin/main) for PR-diff added-line checks.",
    )
    args = parser.parse_args(argv)
    root = pathlib.Path(__file__).resolve().parent.parent
    errors = run_all(root, base_ref=args.base_ref)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    suffix = f" (diff base={args.base_ref})" if args.base_ref else ""
    print(f"CI_GUARDRAILS_OK{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
