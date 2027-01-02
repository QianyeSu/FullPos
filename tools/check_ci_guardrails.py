#!/usr/bin/env python3
"""Lightweight architectural, lazy-import, privacy, and PR-diff guardrails."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from typing import Any

yaml: Any
try:
    import yaml as _yaml
except ImportError:
    yaml = None
else:
    yaml = _yaml

tomllib: Any
try:
    import tomllib as _tomllib
except ImportError:
    tomllib = None
else:
    tomllib = _tomllib

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, validate_golden_fixture  # noqa: E402

LOCAL_PATH_PREFIXES = ("/" + "Users/", "/" + "Volumes/")
FORBIDDEN_VERTICAL_IMPORTS = {"xarray", "pandas", "dask"}
APPROVED_DETACH_FILES = {"lib.rs"}
RUST_RAYON_DISPATCHER_FILE = "rust/fullpos-core/src/streaming.rs"
RUST_RAYON_ALLOWLIST: dict[str, int] = {
    "rust/fullpos-core/src/thread_pool.rs": 17,
    "rust/fullpos-horizontal/src/conservative_2nd.rs": 2,
    "rust/fullpos-horizontal/src/knn.rs": 2,
    "rust/fullpos-horizontal/src/spatial.rs": 1,
    "rust/fullpos-physics/src/clouds_fog.rs": 1,
}
RUST_RAW_RAYON_METHODS = frozenset(
    {
        "into_par_iter",
        "par_iter",
        "par_iter_mut",
        "par_chunks",
        "par_chunks_mut",
        "par_chunks_exact",
        "par_chunks_exact_mut",
        "par_rchunks",
        "par_rchunks_mut",
        "par_rchunks_exact",
        "par_rchunks_exact_mut",
        "par_windows",
        "par_split",
        "par_split_mut",
        "par_bridge",
        "par_sort",
        "par_sort_by",
        "par_sort_by_key",
        "par_sort_by_cached_key",
        "par_sort_unstable",
        "par_sort_unstable_by",
        "par_sort_unstable_by_key",
    }
)
RUST_RAYON_SKIP_DIRS = frozenset({"tests", "benches", "examples"})
DEAD_CODE_RE = re.compile(r"allow\([^)]*dead_code")
ALLOW_SAFETY_CLIPPY_RE = re.compile(
    r"allow\([^)]*clippy::(?:"
    r"panic|panic_in_result_fn|unwrap_used|expect_used|undocumented_unsafe_blocks|"
    r"arithmetic_side_effects|indexing_slicing|checked_conversions|"
    r"cast_possible_truncation|cast_sign_loss|cast_possible_wrap|"
    r"todo|unimplemented"
    r")\b"
)
RUST_MILESTONE_TEST_RE = re.compile(r"\bfn\s+test_(?:phase|audit)")
PY_MILESTONE_TEST_RE = re.compile(r"\bdef\s+test_(?:phase|audit)")
INTERNAL_LIB_NAME_RE = re.compile(
    r"(?:^|_)(?:numpy|np|xarray|xr|dask)(?:_|$)", re.IGNORECASE
)
APPROVED_INTERNAL_LIB_SHIMS = frozenset(
    {
        "_loaded_xarray",
        "_xarray_types",
        "_ensure_xr_helpers",
        "_has_dask_array",
        "_as_dask_array",
    }
)
OVERSIZED_FILE_LINE_THRESHOLD = 3000
STREAMING_VALUE_ASSERT_CALLS = frozenset(
    {
        "assert_allclose",
        "assert_array_equal",
        "assert_equal",
        "assert_array_almost_equal",
    }
)
STREAMING_VALUE_EXPR_CALLS = frozenset(
    {
        "allclose",
        "array_equal",
        "isclose",
        "nanmax",
        "max",
        "abs",
    }
)
STREAMING_CONTRACT_ALLOWLIST_RE = re.compile(
    r"(?:^|_)(?:lazy_imports?|lazy_exports?|signatures?|invalid(?:_[a-z0-9]+)?|"
    r"missing(?:_[a-z0-9]+)?|errors?|rejection|empty|forwards?(?:_[a-z0-9]+)*|"
    r"decision_matrix|contracts?|avoids_eager|budget_guard|cost_profile|"
    r"reuse_buffer_fallback|mocked|consuming_finalize|peak|rss|scales_monotonically|"
    r"shrinks_working_set|broadcasts_scalar|auto_streams|single_field_stays_monolithic|"
    r"default_chunk_size|routes_through_fused)(?:$|_)"
)
STREAMING_REQUIRE_VALUE_RE = re.compile(r"parity|streaming|chunk|budget|zarr|dask")
METADATA_ATTR_ONLY_RE = re.compile(r"\.(?:shape|dtype|dims|ndim)\b")
TEST_ISSUE_SUFFIX_RE = re.compile(r"^test_.*_[0-9]+\.py$")
ROADMAP_STAGE_FILENAME_RE = re.compile(
    r"(?:^|[_-])(?:stage|phase)[_-]?\d+[a-z]?(?:[_.-]|$)",
    re.IGNORECASE,
)
WORKFLOW_USES_RE = re.compile(r"^\s*(?:-\s+)?uses:\s*['\"]?([^'\"#\s]+)['\"]?")
WORKFLOW_SHA_PIN_RE = re.compile(r"@[0-9a-f]{40}$")
WORKFLOW_DOCKER_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
WORKFLOW_LATEST_IMAGE_RE = re.compile(r":latest(?=$|[\s'\"`,;)])")
_WORKFLOW_SHELL_BIN_RE = r"(?:sudo\s+)?(?:/(?:usr/)?bin/)?(?:ba|da|z)?sh\b"
WORKFLOW_CURL_PIPE_SH_RE = re.compile(
    rf"(?:\b(?:curl|wget)\b[^|\n]*\|\s*{_WORKFLOW_SHELL_BIN_RE}"
    r"|\b(?:sudo\s+)?(?:/(?:usr/)?bin/)?(?:(?:ba|da|z)?sh|source)\b"
    r"[^\n]*<\(\s*(?:curl|wget)\b)"
)
WORKFLOW_GH_RELEASE_DOWNLOAD_RE = re.compile(r"\bgh\s+release\s+download\b")
WORKFLOW_SHA256SUM_RE = re.compile(
    r"(?:^|[|;&(]|\b(?:then|do|else)\b)\s*"
    r"(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*"
    r"(?:"
    r"(?:/(?:usr/)?bin/)?sha256sum(?:\s+-[^\s|;&)]+)*\s+(?:-[A-Za-z]*c[A-Za-z]*\b|--check\b)"
    r"|(?:/(?:usr/)?bin/)?shasum(?:\s+-[^\s|;&)]+)*\s+(?:-a\s*256|--algorithm(?:=|\s+)256)(?:\s+-[^\s|;&)]+)*\s+(?:-[A-Za-z]*c[A-Za-z]*\b|--check\b)"
    r"|(?:/(?:usr/)?bin/)?shasum(?:\s+-[^\s|;&)]+)*\s+(?:-[A-Za-z]*c[A-Za-z]*\b|--check\b)(?:\s+-[^\s|;&)]+)*\s+(?:-a\s*256|--algorithm(?:=|\s+)256)\b"
    r")"
)
WORKFLOW_RUN_KEY_RE = re.compile(r"^(\s*(?:-\s+)?)run:\s*(.*)$")
WORKFLOW_BLOCK_SCALAR_RE = re.compile(r"^[|>][+-]?\d*(?:\s*#.*)?$")
WORKFLOW_GH_DOWNLOAD_VALUE_FLAGS = frozenset(
    {
        "-R",
        "--repo",
        "-p",
        "--pattern",
        "-D",
        "--dir",
        "-O",
        "--output",
        "-A",
        "--archive",
    }
)
WORKFLOW_SHELL_SEPARATORS = frozenset({";", "&&", "||", "|", "&", ">", ">>"})
WHEEL_RELEASE_PUBLISH_JOBS: tuple[str, ...] = (
    "attest-release",
    "publish-github-release",
    "publish-pypi",
)
WHEEL_VERIFY_RELEASE_CMD_RE = re.compile(
    r"\btools/verify_wheels\.py\b[^\n]*--release\b"
)
WORKFLOW_PIP_INSTALL_VALUE_FLAGS = frozenset(
    {
        "-r",
        "--requirement",
        "-c",
        "--constraint",
        "-e",
        "--editable",
        "-t",
        "--target",
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "--cache-dir",
        "--prefix",
        "--root",
        "--platform",
        "--python-version",
        "--implementation",
        "--abi",
        "--only-binary",
        "--no-binary",
        "-C",
        "--config-settings",
        "--global-option",
        "--install-option",
        "--trusted-host",
        "--cert",
        "--client-cert",
        "--proxy",
        "--retries",
        "--timeout",
        "--report",
        "--log",
        "--progress-bar",
        "--upgrade-strategy",
        "--keyring-provider",
        "--use-feature",
        "--use-deprecated",
        "--exclude",
    }
)
WORKFLOW_PIP_BIN_RE = re.compile(
    r"^(?:.*[/\\])?pip(?:3(?:\.\d+)?)?(?:\.exe)?$", re.IGNORECASE
)
WORKFLOW_PIP_EXACT_PIN_RE = re.compile(
    r"^[A-Za-z0-9._-]+(?:\[[A-Za-z0-9._,-]+\])?==[^=*\s]+$"
)
DOCKER_FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?([^\s#]+)(?:\s+[Aa][Ss]\s+([^\s#]+))?",
    re.IGNORECASE,
)

CPD_SKIP_DIRS = {"tests", "target", "extern", "archive"}
PYTHON_TOKEN_RE = re.compile(
    r"#[^\n]*"
    r"|(?:[rRbBfFuU]{0,2}(?:\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r"|[+\-*/%&|^~<>!=]=?|//=?|\*\*=?|<<=?|>>=?|:=|->|[()\[\]{},.:;@]"
)
RUST_TOKEN_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?\*/"
    r"|r#*\"[\s\S]*?\"#*"
    r"|b?\"(?:\\.|[^\"\\])*\""
    r"|'(?:\\.|[^'\\\s]|[^\s']+(?='))'"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+-]?[0-9_]+)?(?:[iu](?:8|16|32|64|128|size)|f(?:32|64))?"
    r"|::|->|=>|\.\.=|\.\.|&&|\|\||<<=?|>>=?|[+\-*/%&|^!<>]=?|[()\[\]{},.;:?@#~$]"
)
ROLLING_BASE = 1_000_000_007
ROLLING_MASK = (1 << 64) - 1


def _iter_tracked_files(
    root: pathlib.Path, roots: tuple[str, ...]
) -> list[pathlib.Path]:
    """Return tracked files under roots via git ls-files, falling back to rglob."""
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "-z", "--", *roots],
            cwd=root,
            stderr=subprocess.DEVNULL,
        )
        paths = [
            root / item.decode("utf-8", errors="ignore")
            for item in out.split(b"\x00")
            if item
        ]
        return sorted(p for p in paths if p.is_file())
    except (OSError, subprocess.CalledProcessError):
        found: list[pathlib.Path] = []
        for sub in roots:
            base = root / sub
            if base.exists():
                found.extend(p for p in base.rglob("*") if p.is_file())
        return sorted(found)


def _iter_tracked_root_text_files(root: pathlib.Path) -> list[pathlib.Path]:
    """Return tracked top-level text/config/docs files via git ls-files, falling back to iterdir."""
    skip_suffixes = frozenset(
        {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".whl", ".so"}
    )
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "-z", "--"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        )
        paths = []
        for item in out.split(b"\x00"):
            if not item:
                continue
            rel = item.decode("utf-8", errors="ignore")
            if "/" in rel:
                continue
            p = root / rel
            if p.is_file() and p.suffix.lower() not in skip_suffixes:
                paths.append(p)
        return sorted(paths)
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            p
            for p in root.iterdir()
            if p.is_file() and p.suffix.lower() not in skip_suffixes
        )


def scan_local_paths(root: pathlib.Path) -> list[str]:
    """Fail if tracked source, test, docs, root config, or workflow files contain local machine paths."""
    errors: list[str] = []
    targets = _iter_tracked_files(
        root, ("rust", "src", "tests", "tools", ".github", "docs", "docker")
    ) + _iter_tracked_root_text_files(root)
    for path in sorted(set(targets)):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if any(prefix in line for prefix in LOCAL_PATH_PREFIXES):
                rel = path.relative_to(root).as_posix()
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
    for path in sorted(vertical_dir.rglob("*.py")):
        if path.relative_to(vertical_dir).as_posix() == "_xarray_compat.py":
            continue
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(root).as_posix()
        errors.extend(check_vertical_lazy_imports_source(source, rel))
    return errors


def scan_unapproved_detach(root: pathlib.Path) -> list[str]:
    """Defense-in-depth scan against new raw .detach( calls outside approved files."""
    errors: list[str] = []
    py_src = root / "rust" / "fullpos-py" / "src"
    if not py_src.exists():
        return errors
    for path in sorted(py_src.rglob("*.rs")):
        if path.relative_to(py_src).as_posix() in APPROVED_DETACH_FILES:
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            code = line.split("//", 1)[0]
            if ".detach(" in code:
                rel = path.relative_to(root).as_posix()
                errors.append(
                    f"unapproved .detach(: {rel}:{lineno}: use crate::detach_scoped(...) or crate::detach_serial(...)"
                )
    return errors


def _tokenize_rust_with_lines(source: str) -> list[tuple[int, str]]:
    """Tokenize Rust source into (1-based lineno, token) pairs, skipping comments."""
    tokens: list[tuple[int, str]] = []
    lineno = 1
    last_pos = 0
    for match in RUST_TOKEN_RE.finditer(source):
        start = match.start()
        lineno += source.count("\n", last_pos, start)
        last_pos = start
        tok = match.group(0)
        if tok.startswith("//") or tok.startswith("/*"):
            continue
        tokens.append((lineno, tok))
    return tokens


def _join_rust_tokens(tokens: list[str]) -> str:
    """Join normalized Rust tokens without spaces around path separators or delimiters."""
    out: list[str] = []
    for tok in tokens:
        if not out:
            out.append(tok)
        elif tok == "::" or out[-1] == "::" or tok in {",", ")"} or out[-1] == "(":
            out.append(tok)
        else:
            out.append(" " + tok)
    return "".join(out)


def _iter_rust_allow_spans(
    source: str,
) -> list[tuple[int, int, int, list[tuple[int, str]]]]:
    """Return (allow_line, open_line, close_line, inner_tokens) for #[allow(...)] / #![allow(...)]."""
    tokens = _tokenize_rust_with_lines(source)
    spans: list[tuple[int, int, int, list[tuple[int, str]]]] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        if tokens[idx][1] == "#":
            j = idx + 1
            if j < n and tokens[j][1] == "!":
                j += 1
            if j < n and tokens[j][1] == "[":
                bracket_depth = 1
                k = j + 1
                while k < n and bracket_depth > 0:
                    tok_line, tok = tokens[k]
                    if tok == "[":
                        bracket_depth += 1
                    elif tok == "]":
                        bracket_depth -= 1
                    elif tok == "allow" and k + 1 < n and tokens[k + 1][1] == "(":
                        open_line = tokens[k + 1][0]
                        paren_depth = 1
                        m = k + 2
                        inner: list[tuple[int, str]] = []
                        close_line = open_line
                        while m < n and paren_depth > 0:
                            m_line, m_tok = tokens[m]
                            if m_tok == "(":
                                paren_depth += 1
                                inner.append((m_line, m_tok))
                            elif m_tok == ")":
                                paren_depth -= 1
                                if paren_depth == 0:
                                    close_line = m_line
                                else:
                                    inner.append((m_line, m_tok))
                            else:
                                inner.append((m_line, m_tok))
                            m += 1
                        spans.append((tok_line, open_line, close_line, inner))
                        k = m
                        continue
                    k += 1
                idx = k
                continue
        idx += 1
    return spans


def _check_rust_diff_allow_spans(
    path_str: str, source: str, added_lines: dict[int, str]
) -> list[str]:
    """Check multiline and single-line #[allow(...)] / #![allow(...)] spans touched by added_lines."""
    errors: list[str] = []
    for allow_line, open_line, close_line, inner_tokens in _iter_rust_allow_spans(
        source
    ):
        span_added = [ln for ln in added_lines if allow_line <= ln <= close_line]
        if not span_added:
            continue
        if allow_line in added_lines or open_line in added_lines:
            tokens_to_check = [tok for _, tok in inner_tokens]
            report_line = allow_line if allow_line in added_lines else span_added[0]
        else:
            tokens_to_check = [tok for ln, tok in inner_tokens if ln in added_lines]
            report_line = min(
                (ln for ln, _ in inner_tokens if ln in added_lines),
                default=span_added[0],
            )
        if not tokens_to_check:
            continue
        normalized = f"allow({_join_rust_tokens(tokens_to_check)})"
        if DEAD_CODE_RE.search(normalized):
            errors.append(
                f"new #[allow(dead_code)] in PR diff: {path_str}:{report_line}: {normalized}"
            )
        if ALLOW_SAFETY_CLIPPY_RE.search(normalized):
            errors.append(
                f"new bare #[allow(clippy::...)] safety suppression in PR diff "
                f'(fix the site or use #[expect(clippy::..., reason = "...")]): '
                f"{path_str}:{report_line}: {normalized}"
            )
    return errors


def check_diff_added_line(path_str: str, lineno: str, line: str) -> str | None:
    """Validate one newly added PR-diff line against dead_code & milestone-test rules."""
    if path_str.startswith("rust/") and path_str.endswith(".rs"):
        if DEAD_CODE_RE.search(line):
            return f"new #[allow(dead_code)] in PR diff: {path_str}:{lineno}: {line.strip()}"
        if ALLOW_SAFETY_CLIPPY_RE.search(line):
            return (
                f"new bare #[allow(clippy::...)] safety suppression in PR diff "
                f'(fix the site or use #[expect(clippy::..., reason = "...")]): '
                f"{path_str}:{lineno}: {line.strip()}"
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
    added_by_file: dict[str, dict[int, str]] = {}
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
            added_by_file.setdefault(current_file, {})[line_num] = raw[1:]
            line_num += 1

    for file_path, added_lines in added_by_file.items():
        if file_path.startswith("rust/") and file_path.endswith(".rs"):
            disk_path = root / file_path
            if disk_path.is_file():
                source = disk_path.read_text(encoding="utf-8", errors="replace")
                errors.extend(
                    _check_rust_diff_allow_spans(file_path, source, added_lines)
                )
                for ln, added in added_lines.items():
                    if RUST_MILESTONE_TEST_RE.search(added):
                        errors.append(
                            f"milestone test name in PR diff: {file_path}:{ln}: {added.strip()}"
                        )
                continue
        for ln, added in added_lines.items():
            err = check_diff_added_line(file_path, str(ln), added)
            if err:
                errors.append(err)
    return errors


@dataclass(frozen=True)
class TokenizedFile:
    """Token stream and rolling-window digests for one source file."""

    rel_path: str
    lang: str
    line_count: int
    tokens: tuple[str, ...]
    lines: tuple[int, ...]
    window_hashes: tuple[int, ...]


@dataclass(frozen=True)
class CloneMatch:
    """One verified duplicated block pair exceeding line and token thresholds."""

    lang: str
    file_a: str
    start_a: int
    end_a: int
    file_b: str
    start_b: int
    end_b: int
    tok_start_b: int
    token_count: int


@dataclass(frozen=True)
class LangCpdSummary:
    """Per-language copy-paste duplication summary metrics."""

    label: str
    files: int
    lines: int
    tokens: int
    clones: int
    dup_lines: int
    dup_tokens: int

    @property
    def lines_pct(self) -> float:
        return 100.0 * self.dup_lines / max(self.lines, 1)

    @property
    def tokens_pct(self) -> float:
        return 100.0 * self.dup_tokens / max(self.tokens, 1)


def _collect_cpd_targets(root: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    """Collect tracked non-test Rust and Python implementation files for CPD."""
    targets: list[tuple[pathlib.Path, str, str]] = []
    for path in _iter_tracked_files(root, ("src", "rust")):
        rel = path.relative_to(root)
        if set(rel.parts) & CPD_SKIP_DIRS:
            continue
        if rel.parts[0] == "src" and path.suffix == ".py":
            targets.append((path, rel.as_posix(), "python"))
        elif (
            rel.parts[0] == "rust" and path.suffix == ".rs" and path.name != "tests.rs"
        ):
            targets.append((path, rel.as_posix(), "rust"))
    return targets


def _tokenize_and_hash_worker(
    task: tuple[str, str, str, int],
) -> TokenizedFile:
    """Worker entrypoint: lex one source file and compute rolling W-token hashes."""
    abs_path, rel_path, lang, min_tokens = task
    text = pathlib.Path(abs_path).read_text(encoding="utf-8", errors="ignore")
    line_count = len(text.splitlines())
    pattern = PYTHON_TOKEN_RE if lang == "python" else RUST_TOKEN_RE

    from bisect import bisect_right

    newlines = [idx for idx, ch in enumerate(text) if ch == "\n"]
    toks: list[str] = []
    tok_lines: list[int] = []
    digests: list[int] = []
    for match in pattern.finditer(text):
        lexeme = match.group(0)
        toks.append(lexeme)
        tok_lines.append(bisect_right(newlines, match.start()) + 1)
        raw = lexeme.encode("utf-8")
        digests.append(
            ((zlib.crc32(raw) & 0xFFFFFFFF) << 32) | (zlib.adler32(raw) & 0xFFFFFFFF)
        )

    window_hashes: list[int] = []
    if len(digests) >= min_tokens:
        pow_base = pow(ROLLING_BASE, min_tokens - 1, 1 << 64)
        rolling = 0
        for d in digests[:min_tokens]:
            rolling = (rolling * ROLLING_BASE + d) & ROLLING_MASK
        window_hashes.append(rolling)
        for idx in range(min_tokens, len(digests)):
            rolling = (
                (rolling - digests[idx - min_tokens] * pow_base) * ROLLING_BASE
                + digests[idx]
            ) & ROLLING_MASK
            window_hashes.append(rolling)

    return TokenizedFile(
        rel_path=rel_path,
        lang=lang,
        line_count=line_count,
        tokens=tuple(toks),
        lines=tuple(tok_lines),
        window_hashes=tuple(window_hashes),
    )


def _tokenize_parallel(
    tasks: list[tuple[str, str, str, int]],
    workers: int,
    t0: float,
) -> list[TokenizedFile]:
    """Run file tokenization across worker processes with sequential fallback."""
    if workers <= 1 or len(tasks) < 4:
        return [_tokenize_and_hash_worker(t) for t in tasks]
    try:
        results: list[TokenizedFile | None] = [None] * len(tasks)
        step = max(1, len(tasks) // 4)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(_tokenize_and_hash_worker, task): idx
                for idx, task in enumerate(tasks)
            }
            done_count = 0
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                results[idx] = fut.result()
                done_count += 1
                if done_count % step == 0 or done_count == len(tasks):
                    print(
                        f"[cpd]   tokenized {done_count}/{len(tasks)} files ({time.perf_counter() - t0:.2f}s)",
                        flush=True,
                    )
        return [item for item in results if item is not None]
    except (OSError, PermissionError):
        return [_tokenize_and_hash_worker(t) for t in tasks]


def _find_language_clones(
    files: list[TokenizedFile],
    min_lines: int,
    min_tokens: int,
) -> list[CloneMatch]:
    """Find maximal verified clones among files of the same language."""
    index: dict[int, list[tuple[int, int]]] = {}
    for file_idx, tf in enumerate(files):
        for pos, hval in enumerate(tf.window_hashes):
            index.setdefault(hval, []).append((file_idx, pos))

    seen_spans: set[tuple[int, int, int, int, int]] = set()
    matches: list[CloneMatch] = []
    for postings in index.values():
        if len(postings) < 2 or len(postings) > 64:
            continue
        for i, (fa_idx, pa) in enumerate(postings):
            for fb_idx, pb in postings[i + 1 :]:
                if fa_idx == fb_idx and abs(pb - pa) < min_tokens:
                    continue
                if fa_idx > fb_idx or (fa_idx == fb_idx and pa > pb):
                    fa_i, pa_i, fb_i, pb_i = fb_idx, pb, fa_idx, pa
                else:
                    fa_i, pa_i, fb_i, pb_i = fa_idx, pa, fb_idx, pb
                t_a = files[fa_i]
                t_b = files[fb_i]
                if (
                    pa_i > 0
                    and pb_i > 0
                    and t_a.tokens[pa_i - 1] == t_b.tokens[pb_i - 1]
                ):
                    continue
                if (
                    t_a.tokens[pa_i : pa_i + min_tokens]
                    != t_b.tokens[pb_i : pb_i + min_tokens]
                ):
                    continue
                length = min_tokens
                max_len = min(len(t_a.tokens) - pa_i, len(t_b.tokens) - pb_i)
                if fa_i == fb_i:
                    max_len = min(max_len, pb_i - pa_i)
                while (
                    length < max_len
                    and t_a.tokens[pa_i + length] == t_b.tokens[pb_i + length]
                ):
                    length += 1
                span_key = (fa_i, pa_i, fb_i, pb_i, length)
                if span_key in seen_spans:
                    continue
                sa, ea = t_a.lines[pa_i], t_a.lines[pa_i + length - 1]
                sb, eb = t_b.lines[pb_i], t_b.lines[pb_i + length - 1]
                if (ea - sa + 1) < min_lines or (eb - sb + 1) < min_lines:
                    continue
                seen_spans.add(span_key)
                matches.append(
                    CloneMatch(
                        lang=t_a.lang,
                        file_a=t_a.rel_path,
                        start_a=sa,
                        end_a=ea,
                        file_b=t_b.rel_path,
                        start_b=sb,
                        end_b=eb,
                        tok_start_b=pb_i,
                        token_count=length,
                    )
                )
    return matches


def _count_duplication_coverage(
    matches: list[CloneMatch],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Count duplicated lines and tokens by marking each N-1 duplicate span."""
    covered_lines: dict[str, set[int]] = {}
    covered_tokens: dict[str, set[int]] = {}
    for m in matches:
        covered_lines.setdefault(m.file_b, set()).update(range(m.start_b, m.end_b + 1))
        covered_tokens.setdefault(m.file_b, set()).update(
            range(m.tok_start_b, m.tok_start_b + m.token_count)
        )
    return covered_lines, covered_tokens


def _format_cpd_console_table(
    rows: list[LangCpdSummary],
    total: LangCpdSummary,
) -> list[str]:
    """Render jscpd's exact 7-column Unicode summary table."""
    headers = (
        "Format",
        "Files analyzed",
        "Total lines",
        "Total tokens",
        "Clones found",
        "Duplicated lines",
        "Duplicated tokens",
    )
    table_rows = [
        (
            r.label,
            str(r.files),
            str(r.lines),
            str(r.tokens),
            str(r.clones),
            f"{r.dup_lines} ({r.lines_pct:.2f}%)",
            f"{r.dup_tokens} ({r.tokens_pct:.2f}%)",
        )
        for r in (*rows, total)
    ]
    widths = [
        max(len(headers[c]), *(len(row[c]) for row in table_rows)) for c in range(7)
    ]

    def _rule(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def _fmt(row: tuple[str, ...]) -> str:
        return "│" + "│".join(f" {row[c].ljust(widths[c])} " for c in range(7)) + "│"

    sep = _rule("├", "┼", "┤")
    out = [_rule("┌", "┬", "┐"), _fmt(headers)]
    for r in table_rows:
        out.append(sep)
        out.append(_fmt(r))
    out.append(_rule("└", "┴", "┘"))
    return out


def _write_cpd_markdown_summary(
    summary_path: str,
    rows: list[LangCpdSummary],
    total: LangCpdSummary,
    top_matches: list[CloneMatch],
    *,
    total_clones: int,
    threshold: float,
    elapsed: float,
) -> None:
    """Append a Markdown summary table and structured duplicate report to GITHUB_STEP_SUMMARY."""
    status = "PASS" if total.lines_pct <= threshold else "FAIL"
    lines = [
        f"### Copy-Paste Duplication Guard ({status}: {total.lines_pct:.2f}% <= {threshold:.2f}% in {elapsed:.3f}s)",
        "",
        "| Format | Files analyzed | Total lines | Total tokens | Clones found | Duplicated lines | Duplicated tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in (*rows, total):
        name = f"**{r.label}**" if r is total else r.label
        lines.append(
            f"| {name} | {r.files} | {r.lines} | {r.tokens} | {r.clones} "
            f"| {r.dup_lines} ({r.lines_pct:.2f}%) | {r.dup_tokens} ({r.tokens_pct:.2f}%) |"
        )
    if top_matches:
        lines.extend(
            [
                "",
                f"<details><summary>Duplicate clone report (top {len(top_matches)} of {total_clones})</summary>",
                "",
                "| # | Format | Lines | Tokens | Location A | Location B |",
                "| ---: | --- | ---: | ---: | --- | --- |",
            ]
        )
        for idx, m in enumerate(top_matches, 1):
            span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
            lines.append(
                f"| {idx} | {m.lang} | {span_lines} | {m.token_count} "
                f"| `{m.file_a}:{m.start_a}-{m.end_a}` | `{m.file_b}:{m.start_b}-{m.end_b}` |"
            )
        lines.extend(["", "</details>", ""])
    with pathlib.Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_cpd(
    root: pathlib.Path,
    *,
    min_lines: int = 30,
    min_tokens: int = 120,
    threshold: float = 0.3,
    workers: int | None = None,
    summary_path: str | None = None,
) -> tuple[bool, list[str]]:
    """Run multiprocess rolling-hash copy-paste detection across src/ and rust/."""
    t0 = time.perf_counter()
    targets = _collect_cpd_targets(root)
    py_count = sum(1 for _, _, lang in targets if lang == "python")
    rs_count = sum(1 for _, _, lang in targets if lang == "rust")
    n_workers = workers if workers and workers > 0 else min(os.cpu_count() or 2, 8)
    print(
        f"[cpd] Stage 1/3: tokenizing {len(targets)} files "
        f"({py_count} python, {rs_count} rust) with {n_workers} worker(s)...",
        flush=True,
    )

    tasks = [(str(path), rel, lang, min_tokens) for path, rel, lang in targets]
    tokenized = _tokenize_parallel(tasks, n_workers, t0)

    print(
        f"[cpd] Stage 2/3: matching {min_tokens}-token windows (min {min_lines} lines)...",
        flush=True,
    )
    by_lang: dict[str, list[TokenizedFile]] = {"python": [], "rust": []}
    for tf in tokenized:
        by_lang.setdefault(tf.lang, []).append(tf)

    all_matches: list[CloneMatch] = []
    rows: list[LangCpdSummary] = []
    for lang in ("python", "rust"):
        group = by_lang.get(lang, [])
        matches = _find_language_clones(
            group, min_lines=min_lines, min_tokens=min_tokens
        )
        cov_lines, cov_tokens = _count_duplication_coverage(matches)
        rows.append(
            LangCpdSummary(
                label=lang,
                files=len(group),
                lines=sum(tf.line_count for tf in group),
                tokens=sum(len(tf.tokens) for tf in group),
                clones=len(matches),
                dup_lines=sum(len(s) for s in cov_lines.values()),
                dup_tokens=sum(len(s) for s in cov_tokens.values()),
            )
        )
        all_matches.extend(matches)

    total = LangCpdSummary(
        label="Total:",
        files=sum(r.files for r in rows),
        lines=sum(r.lines for r in rows),
        tokens=sum(r.tokens for r in rows),
        clones=sum(r.clones for r in rows),
        dup_lines=sum(r.dup_lines for r in rows),
        dup_tokens=sum(r.dup_tokens for r in rows),
    )
    elapsed = time.perf_counter() - t0
    sorted_matches = sorted(
        all_matches, key=lambda m: (-m.token_count, m.file_a, m.start_a)
    )
    console_clones = sorted_matches[:20]
    summary_clones = sorted_matches[:25]

    print(
        f"[cpd] Stage 3/3: clone report (showing top {len(console_clones)} of {total.clones}):",
        flush=True,
    )
    for m in console_clones:
        span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
        print(f"Clone found ({m.lang}):", flush=True)
        print(
            f" - {m.file_a} [{m.start_a} - {m.end_a}] ({span_lines} lines, {m.token_count} tokens)",
            flush=True,
        )
        print(f"   {m.file_b} [{m.start_b} - {m.end_b}]", flush=True)
    if total.clones > len(console_clones):
        print(
            f"... ({total.clones - len(console_clones)} additional smaller clones omitted)",
            flush=True,
        )

    for table_line in _format_cpd_console_table(rows, total):
        print(table_line, flush=True)
    print(f"Found {total.clones} clones.", flush=True)
    print(
        f"Detection time:: {elapsed:.3f}s (threshold <= {threshold:.2f}%)",
        flush=True,
    )

    if summary_path:
        _write_cpd_markdown_summary(
            summary_path,
            rows,
            total,
            summary_clones,
            total_clones=total.clones,
            threshold=threshold,
            elapsed=elapsed,
        )

    if total.lines_pct > threshold:
        return False, [
            f"CPD duplication {total.lines_pct:.2f}% exceeds threshold {threshold:.2f}% "
            f"({total.dup_lines}/{total.lines} lines across {total.clones} clones)"
        ]
    return True, []


def check_internal_lib_helper_names_source(source: str, label: str) -> list[str]:
    """Flag private helpers carrying third-party library names outside allowlisted shims."""
    errors: list[str] = []
    tree = ast.parse(source, filename=label)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        name = node.name
        if not name.startswith("_") or (name.startswith("__") and name.endswith("__")):
            continue
        if name in APPROVED_INTERNAL_LIB_SHIMS:
            continue
        if INTERNAL_LIB_NAME_RE.search(name):
            errors.append(
                f"internal lib-named helper: {label}:{node.lineno}: def {name} "
                "(use neutral semantic/container naming instead of library names)"
            )
    return errors


def scan_internal_lib_helper_names(root: pathlib.Path) -> list[str]:
    """Enforce library-neutral internal helper naming across src/fullpos/."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("src/fullpos",)):
        if path.suffix != ".py":
            continue
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(root).as_posix()
        errors.extend(check_internal_lib_helper_names_source(source, rel))
    return errors


def check_oversized_file_growth(
    rel_path: str,
    base_lines: int,
    current_lines: int,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> str | None:
    """Return a non-blocking advisory when a PR grows a file past the LOC threshold."""
    if current_lines > threshold and current_lines > base_lines:
        return (
            f"oversized file grew beyond {threshold} lines: "
            f"{rel_path} ({base_lines} -> {current_lines} lines)"
        )
    return None


def collect_oversized_file_advisories(
    root: pathlib.Path,
    base_ref: str,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> list[str]:
    """Check modified Python/Rust implementation files in PR diff for >threshold growth."""
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        return []
    advisories: list[str] = []
    for raw in diff.stdout.splitlines():
        rel = raw.strip()
        if not rel:
            continue
        if not (
            (rel.startswith("src/") and rel.endswith(".py"))
            or (rel.startswith("rust/") and rel.endswith(".rs"))
        ):
            continue
        cur_path = root / rel
        if not cur_path.is_file():
            continue
        current_lines = len(
            cur_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        )
        base_proc = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        base_lines = (
            len(base_proc.stdout.splitlines()) if base_proc.returncode == 0 else 0
        )
        adv = check_oversized_file_growth(
            rel, base_lines, current_lines, threshold=threshold
        )
        if adv is not None:
            advisories.append(adv)
    return advisories


def _extract_dict_keys_source(source: str, var_name: str) -> set[str]:
    """Extract string keys from a top-level dict assignment ``var_name`` via AST."""
    tree = ast.parse(source)
    keys: set[str] = set()
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == var_name for t in node.targets):
                value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == var_name
        ):
            value = node.value
        if isinstance(value, ast.Dict):
            for key in value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
    return keys


def _extract_string_collection_source(source: str, var_name: str) -> set[str]:
    """Extract string constants from a top-level set/frozenset/list/tuple assignment."""
    tree = ast.parse(source)
    items: set[str] = set()
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == var_name for t in node.targets):
                value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == var_name
        ):
            value = node.value
        if value is not None:
            for sub in ast.walk(value):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    items.add(sub.value)
    return items


def extract_object_exports_source(source: str) -> set[str]:
    """Extract exported symbol keys from _OBJECT_EXPORTS in src/fullpos/__init__.py."""
    return _extract_dict_keys_source(source, "_OBJECT_EXPORTS")


def extract_rst_python_code_blocks(rst_text: str) -> list[tuple[int, str]]:
    """Extract ``.. code-block:: python`` blocks from reStructuredText as (start_line, code)."""
    lines = rst_text.splitlines()
    blocks: list[tuple[int, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped in {".. code-block:: python", ".. code-block:: py"}:
            i += 1
            while i < n and (not lines[i].strip() or lines[i].lstrip().startswith(":")):
                i += 1
            start_line = i + 1
            block_lines: list[str] = []
            base_indent: int | None = None
            while i < n:
                raw = lines[i]
                if not raw.strip():
                    block_lines.append("")
                    i += 1
                    continue
                indent = len(raw) - len(raw.lstrip(" "))
                if base_indent is None:
                    if indent == 0:
                        break
                    base_indent = indent
                if indent < base_indent:
                    break
                block_lines.append(raw[base_indent:])
                i += 1
            code = "\n".join(block_lines).strip()
            if code:
                blocks.append((start_line, code))
        else:
            i += 1
    return blocks


def _resolve_module_exports_ast(
    root: pathlib.Path, module_name: str
) -> set[str] | None:
    """Return the set of statically resolvable attribute names for ``fullpos.*``."""
    parts = module_name.split(".")
    if not parts or parts[0] != "fullpos":
        return None
    base = root / "src" / pathlib.Path(*parts)
    mod_file: pathlib.Path | None = None
    pkg_dir: pathlib.Path | None = None
    if base.with_suffix(".py").is_file():
        mod_file = base.with_suffix(".py")
    elif (base / "__init__.py").is_file():
        mod_file = base / "__init__.py"
        pkg_dir = base
    else:
        return None

    source = mod_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(mod_file))
    names: set[str] = set()
    names.update(_extract_dict_keys_source(source, "_OBJECT_EXPORTS"))
    names.update(_extract_string_collection_source(source, "_LAZY_SUBMODULES"))
    names.update(_extract_string_collection_source(source, "__all__"))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])

    if pkg_dir is not None:
        for child in pkg_dir.iterdir():
            if child.is_file() and child.suffix == ".py" and child.stem != "__init__":
                names.add(child.stem)
            elif child.is_dir() and (child / "__init__.py").is_file():
                names.add(child.name)
    return names


def check_api_rst_code_block_imports(
    root: pathlib.Path,
    api_rst_text: str,
) -> list[str]:
    """Verify every Python code-block import in docs/api.rst has no duplicates and resolves."""
    init_path = root / "src" / "fullpos" / "__init__.py"
    if not init_path.is_file():
        return []
    init_source = init_path.read_text(encoding="utf-8")
    root_exports = (
        extract_object_exports_source(init_source)
        | _extract_string_collection_source(init_source, "_LAZY_SUBMODULES")
        | {"__version__"}
    )

    errors: list[str] = []
    module_cache: dict[str, set[str] | None] = {}

    for block_start, code in extract_rst_python_code_blocks(api_rst_text):
        try:
            tree = ast.parse(code, filename="docs/api.rst")
        except SyntaxError as exc:
            errors.append(
                f"docs/api.rst:{block_start}: invalid Python syntax in code block: {exc.msg}"
            )
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    if mod == "fullpos" or mod.startswith("fullpos."):
                        if mod not in module_cache:
                            module_cache[mod] = _resolve_module_exports_ast(root, mod)
                        if module_cache[mod] is None:
                            errors.append(
                                f"docs/api.rst:{block_start + node.lineno - 1}: "
                                f"unresolvable module import '{mod}'"
                            )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod != "fullpos" and not mod.startswith("fullpos."):
                    continue
                line_no = block_start + node.lineno - 1
                seen: set[str] = set()
                if mod == "fullpos":
                    for alias in node.names:
                        sym = alias.name
                        if sym in seen:
                            errors.append(
                                f"docs/api.rst:{line_no}: duplicate import '{sym}' from 'fullpos'"
                            )
                            continue
                        seen.add(sym)
                        if sym not in root_exports:
                            errors.append(
                                f"docs/api.rst:{line_no}: unresolvable import '{sym}' "
                                "from 'fullpos'"
                            )
                else:
                    if mod not in module_cache:
                        module_cache[mod] = _resolve_module_exports_ast(root, mod)
                    available = module_cache[mod]
                    if available is None:
                        errors.append(
                            f"docs/api.rst:{line_no}: unresolvable module '{mod}'"
                        )
                        continue
                    for alias in node.names:
                        sym = alias.name
                        if sym in seen:
                            errors.append(
                                f"docs/api.rst:{line_no}: duplicate import '{sym}' from '{mod}'"
                            )
                            continue
                        seen.add(sym)
                        if sym not in available:
                            errors.append(
                                f"docs/api.rst:{line_no}: unresolvable import '{sym}' from '{mod}'"
                            )
    return errors


def check_new_exports_documented(
    base_exports: set[str],
    current_exports: set[str],
    api_rst_text: str,
) -> list[str]:
    """Verify every newly added public export since base_ref appears in docs/api.rst."""
    errors: list[str] = []
    for sym in sorted(current_exports - base_exports):
        if not re.search(rf"\b{re.escape(sym)}\b", api_rst_text):
            errors.append(f"undocumented new export in docs/api.rst: {sym}")
    return errors


def scan_new_undocumented_exports(root: pathlib.Path, base_ref: str) -> list[str]:
    """Ratchet check: any newly exported symbol in fullpos.__init__ must be in docs/api.rst."""
    init_path = root / "src" / "fullpos" / "__init__.py"
    api_rst_path = root / "docs" / "api.rst"
    if not init_path.is_file() or not api_rst_path.is_file():
        return []
    verify_ref = subprocess.run(
        ["git", "rev-parse", "--verify", base_ref],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if verify_ref.returncode != 0:
        return []
    base_proc = subprocess.run(
        ["git", "show", f"{base_ref}:src/fullpos/__init__.py"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    base_exports = (
        extract_object_exports_source(base_proc.stdout)
        if base_proc.returncode == 0
        else set()
    )
    current_exports = extract_object_exports_source(
        init_path.read_text(encoding="utf-8")
    )
    api_rst_text = api_rst_path.read_text(encoding="utf-8")
    return check_new_exports_documented(base_exports, current_exports, api_rst_text)


def scan_api_doc_coverage(root: pathlib.Path) -> list[str]:
    """Verify every exported symbol in src/fullpos/__init__.py is referenced in docs/api.rst."""
    init_path = root / "src" / "fullpos" / "__init__.py"
    api_rst_path = root / "docs" / "api.rst"
    if not init_path.is_file() or not api_rst_path.is_file():
        return []
    exports = extract_object_exports_source(init_path.read_text(encoding="utf-8"))
    api_rst_text = api_rst_path.read_text(encoding="utf-8")
    errors: list[str] = []
    for sym in sorted(exports):
        if not re.search(rf"\b{re.escape(sym)}\b", api_rst_text):
            errors.append(f"undocumented public export in docs/api.rst: {sym}")
    errors.extend(check_api_rst_code_block_imports(root, api_rst_text))
    return errors


def _ast_call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _iter_test_functions(
    body: list[ast.stmt],
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    out: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name.startswith("test_"):
                out.append(stmt)
        elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            out.extend(_iter_test_functions(stmt.body))
    return out


def _has_value_assertion(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and _ast_call_name(sub) in STREAMING_VALUE_ASSERT_CALLS
        ):
            return True
        if isinstance(sub, ast.Assert):
            for inner in ast.walk(sub):
                if (
                    isinstance(inner, ast.Call)
                    and _ast_call_name(inner) in STREAMING_VALUE_EXPR_CALLS
                ):
                    return True
    return False


def check_streaming_value_assertions_source(source: str, label: str) -> list[str]:
    """Flag streaming/parity tests lacking value-level assertions or asserting shape/dtype only."""
    errors: list[str] = []
    tree = ast.parse(source, filename=label)
    for node in _iter_test_functions(tree.body):
        if STREAMING_CONTRACT_ALLOWLIST_RE.search(node.name):
            continue
        if _has_value_assertion(node):
            continue
        assert_nodes = [sub for sub in ast.walk(node) if isinstance(sub, ast.Assert)]
        only_meta_asserts = bool(assert_nodes) and all(
            METADATA_ATTR_ONLY_RE.search(ast.get_source_segment(source, sub) or "")
            for sub in assert_nodes
        )
        if STREAMING_REQUIRE_VALUE_RE.search(node.name) or only_meta_asserts:
            errors.append(
                f"streaming test lacks value-level assertion: {label}:{node.lineno}: def {node.name}"
            )
    return errors


def scan_streaming_value_assertions(root: pathlib.Path) -> list[str]:
    """Enforce value-level parity assertions across tests/test_*streaming*.py and *parity*.py."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("tests",)):
        name = path.name
        if not (name.startswith("test_") and name.endswith(".py")):
            continue
        if "streaming" not in name and "parity" not in name:
            continue
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        errors.extend(check_streaming_value_assertions_source(source, rel))
    return errors


def scan_golden_fixtures(root: pathlib.Path) -> list[str]:
    """Validate provenance schema and compactness of tests/fixtures/golden/*.json."""
    golden_dir = root / "tests" / "fixtures" / "golden"
    if not golden_dir.is_dir():
        return []
    errors: list[str] = []
    for path in sorted(golden_dir.glob("*.json")):
        rel = path.relative_to(root).as_posix()
        size = path.stat().st_size
        if size > MAX_GOLDEN_FIXTURE_BYTES:
            errors.append(
                f"golden fixture {rel} exceeds size budget ({size} > {MAX_GOLDEN_FIXTURE_BYTES} bytes)"
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"golden fixture {rel}: invalid JSON ({exc})")
            continue
        errors.extend(validate_golden_fixture(payload, rel))
    return errors


def check_test_filename_issue_suffix(name: str) -> str | None:
    """Flag test module names carrying an issue-number suffix such as test_*_99.py."""
    if TEST_ISSUE_SUFFIX_RE.match(name):
        return f"test filename must not end with an issue-number suffix: {name}"
    return None


def check_roadmap_stage_filename(name: str) -> str | None:
    """Flag source, test, fixture, or tool filenames encoding roadmap stage/phase labels."""
    if ROADMAP_STAGE_FILENAME_RE.search(name):
        return (
            "filename must use semantic domain naming instead of a roadmap "
            f"stage/phase label: {name}"
        )
    return None


def scan_test_filename_issue_suffixes(root: pathlib.Path) -> list[str]:
    """Ensure tests/test_*.py filenames do not regress to _<issue>.py suffixes."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("tests",)):
        msg = check_test_filename_issue_suffix(path.name)
        if msg is not None:
            errors.append(f"{msg} ({path.relative_to(root).as_posix()})")
    return errors


def scan_roadmap_stage_filenames(root: pathlib.Path) -> list[str]:
    """Ensure tracked files under rust/, src/, tests/, and tools/ avoid stage/phase labels."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust", "src", "tests", "tools")):
        msg = check_roadmap_stage_filename(path.name)
        if msg is not None:
            errors.append(f"{msg} ({path.relative_to(root).as_posix()})")
    return errors


def _extract_gh_release_download_tag(command: str) -> str | None:
    """Return the explicit release tag argument passed to `gh release download`, or None."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()

    for idx in range(len(tokens) - 2):
        if tokens[idx : idx + 3] != ["gh", "release", "download"]:
            continue
        pos = idx + 3
        while pos < len(tokens):
            tok = tokens[pos]
            if tok in WORKFLOW_SHELL_SEPARATORS:
                break
            if tok == "--":
                pos += 1
                if pos < len(tokens) and tokens[pos] not in WORKFLOW_SHELL_SEPARATORS:
                    return tokens[pos]
                break
            if tok in WORKFLOW_GH_DOWNLOAD_VALUE_FLAGS:
                pos += 2
                continue
            if any(
                tok.startswith(f"{flag}=") for flag in WORKFLOW_GH_DOWNLOAD_VALUE_FLAGS
            ):
                pos += 1
                continue
            if tok.startswith("-"):
                pos += 1
                continue
            return tok
        return None
    return None


def _check_workflow_pip_install(
    command: str, label: str, lineno: int, errors: list[str]
) -> None:
    """Flag floating `pip install --upgrade pip` and unpinned `pip install` packages."""
    lowered = command.lower()
    if "pip" not in lowered or "install" not in lowered:
        return
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()

    subcommands: list[list[str]] = []
    current: list[str] = []
    for tok in tokens:
        if tok in WORKFLOW_SHELL_SEPARATORS:
            if current:
                subcommands.append(current)
                current = []
            continue
        if tok.endswith(";") and len(tok) > 1:
            current.append(tok[:-1])
            subcommands.append(current)
            current = []
            continue
        current.append(tok)
    if current:
        subcommands.append(current)

    for sub in subcommands:
        install_idx: int | None = None
        for idx in range(len(sub) - 1):
            if sub[idx + 1] != "install":
                continue
            if WORKFLOW_PIP_BIN_RE.match(sub[idx]) or (
                idx >= 1 and sub[idx - 1] == "-m" and sub[idx].lower() == "pip"
            ):
                install_idx = idx + 1
                break
        if install_idx is None:
            continue

        has_constraint = False
        has_upgrade = False
        packages: list[str] = []
        pos = install_idx + 1
        while pos < len(sub):
            tok = sub[pos]
            if tok == "--":
                packages.extend(sub[pos + 1 :])
                break
            if tok in {"-U", "--upgrade"}:
                has_upgrade = True
                pos += 1
                continue
            if tok in {"-c", "--constraint"}:
                has_constraint = True
                pos += 2
                continue
            if tok.startswith("--constraint=") or (
                tok.startswith("-c") and len(tok) > 2
            ):
                has_constraint = True
                pos += 1
                continue
            if tok in WORKFLOW_PIP_INSTALL_VALUE_FLAGS:
                pos += 2
                continue
            if tok.startswith("-"):
                pos += 1
                continue
            packages.append(tok)
            pos += 1

        flagged_pip_upgrade = False
        unpinned: list[str] = []
        for pkg in packages:
            pkg_name = re.split(r"[<>=!~;\[]", pkg, maxsplit=1)[0].strip().lower()
            if (
                has_upgrade
                and pkg_name == "pip"
                and not WORKFLOW_PIP_EXACT_PIN_RE.match(pkg)
            ):
                if not flagged_pip_upgrade:
                    errors.append(
                        f"floating pip upgrade in workflow: {label}:{lineno}: "
                        f"{command.strip()} (remove --upgrade pip and pin dependencies in .github/requirements/)"
                    )
                    flagged_pip_upgrade = True
                continue
            if (
                pkg.startswith("$")
                or pkg.startswith((".", "/", "~"))
                or "/" in pkg
                or "\\" in pkg
                or pkg.lower().endswith((".whl", ".tar.gz", ".zip"))
            ):
                continue
            if has_constraint:
                continue
            if not WORKFLOW_PIP_EXACT_PIN_RE.match(pkg):
                unpinned.append(pkg)
        if unpinned:
            errors.append(
                f"unpinned pip install in workflow: {label}:{lineno}: "
                f"{', '.join(unpinned)} in {command.strip()} "
                "(pin with == or use -r/-c .github/requirements/...)"
            )


def _check_workflow_uses_ref(
    ref: str, label: str, lineno: int, errors: list[str]
) -> None:
    """Validate one workflow job/step `uses:` reference."""
    if ref.startswith("./"):
        return
    if ref.startswith("docker://"):
        if not WORKFLOW_DOCKER_DIGEST_RE.search(ref):
            errors.append(
                f"unpinned workflow docker action: {label}:{lineno}: {ref} "
                "(pin to an immutable @sha256:<digest>)"
            )
        return
    if not WORKFLOW_SHA_PIN_RE.search(ref):
        errors.append(
            f"unpinned workflow action: {label}:{lineno}: {ref} "
            "(pin to a 40-character commit SHA)"
        )


def _check_workflow_run_script(
    script: str, start_lineno: int, label: str, errors: list[str]
) -> None:
    """Check one workflow `run:` script for download-to-shell pipes and unverified gh downloads."""
    logical_start: int | None = None
    logical_parts: list[str] = []
    run_gh_downloads: list[tuple[int, str]] = []
    run_has_sha256sum = False

    def _flush_logical() -> None:
        nonlocal logical_start, logical_parts, run_has_sha256sum
        if logical_start is not None and logical_parts:
            combined = " ".join(logical_parts)
            if WORKFLOW_CURL_PIPE_SH_RE.search(combined):
                errors.append(
                    f"unverified curl-to-shell pipe in workflow: {label}:{logical_start}: "
                    f"{combined.strip()}"
                )
            if WORKFLOW_SHA256SUM_RE.search(combined):
                run_has_sha256sum = True
            if WORKFLOW_GH_RELEASE_DOWNLOAD_RE.search(combined):
                run_gh_downloads.append((logical_start, combined))
            _check_workflow_pip_install(combined, label, logical_start, errors)
        logical_start = None
        logical_parts = []

    for offset, line in enumerate(script.splitlines()):
        lineno = start_lineno + offset
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            _flush_logical()
            continue
        code_line = re.sub(r"\s+#.*$", "", line)
        if logical_start is None:
            logical_start = lineno
        if code_line.rstrip().endswith("\\"):
            logical_parts.append(code_line.rstrip()[:-1].strip())
        else:
            logical_parts.append(code_line.strip())
            _flush_logical()

    _flush_logical()
    for dl_lineno, dl_cmd in run_gh_downloads:
        tag = _extract_gh_release_download_tag(dl_cmd)
        if tag is None or tag.lower() == "latest":
            errors.append(
                f"unpinned gh release download in workflow: {label}:{dl_lineno}: "
                f"{dl_cmd.strip()} (pin an explicit release tag)"
            )
        if not run_has_sha256sum:
            errors.append(
                f"unverified gh release download in workflow: {label}:{dl_lineno}: "
                f"{dl_cmd.strip()} (verify downloaded artifacts with sha256sum)"
            )


def _check_workflow_latest_images(source: str, label: str, errors: list[str]) -> None:
    """Flag mutable :latest container image references on non-comment workflow lines."""
    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code_line = re.sub(r"\s+#.*$", "", line)
        if WORKFLOW_LATEST_IMAGE_RE.search(code_line):
            errors.append(
                f"mutable :latest container image in workflow: {label}:{lineno}: "
                f"{code_line.strip()}"
            )


def _check_workflow_supply_chain_yaml(source: str, label: str) -> list[str] | None:
    """YAML-aware workflow supply-chain check using PyYAML line marks, or None if unavailable."""
    if yaml is None:
        return None
    try:
        doc = yaml.compose(source, Loader=yaml.SafeLoader)
    except Exception:
        return None
    if doc is None:
        return []
    if not isinstance(doc, yaml.MappingNode):
        return None

    errors: list[str] = []
    _check_workflow_latest_images(source, label, errors)

    def _mapping_get(node: Any, key_name: str) -> Any | None:
        if not isinstance(node, yaml.MappingNode):
            return None
        for k_node, v_node in node.value:
            if isinstance(k_node, yaml.ScalarNode) and k_node.value == key_name:
                return v_node
        return None

    jobs_node = _mapping_get(doc, "jobs")
    if isinstance(jobs_node, yaml.MappingNode):
        for _job_key, job_node in jobs_node.value:
            if not isinstance(job_node, yaml.MappingNode):
                continue
            job_uses = _mapping_get(job_node, "uses")
            if isinstance(job_uses, yaml.ScalarNode) and job_uses.value.strip():
                _check_workflow_uses_ref(
                    job_uses.value.strip(),
                    label,
                    job_uses.start_mark.line + 1,
                    errors,
                )
            steps_node = _mapping_get(job_node, "steps")
            if not isinstance(steps_node, yaml.SequenceNode):
                continue
            for step_node in steps_node.value:
                if not isinstance(step_node, yaml.MappingNode):
                    continue
                step_uses = _mapping_get(step_node, "uses")
                if isinstance(step_uses, yaml.ScalarNode) and step_uses.value.strip():
                    _check_workflow_uses_ref(
                        step_uses.value.strip(),
                        label,
                        step_uses.start_mark.line + 1,
                        errors,
                    )
                step_run = _mapping_get(step_node, "run")
                if isinstance(step_run, yaml.ScalarNode) and step_run.value:
                    start_lineno = step_run.start_mark.line + 1
                    if step_run.style in {"|", ">"}:
                        start_lineno += 1
                    _check_workflow_run_script(
                        step_run.value, start_lineno, label, errors
                    )
    return errors


def _check_workflow_supply_chain_fallback(source: str, label: str) -> list[str]:
    """Fallback line-based workflow supply-chain check with strict `run:` block skipping."""
    errors: list[str] = []
    logical_start: int | None = None
    logical_parts: list[str] = []
    run_indent: int | None = None
    run_gh_downloads: list[tuple[int, str]] = []
    run_has_sha256sum = False

    def _flush_run_block() -> None:
        nonlocal run_indent, run_gh_downloads, run_has_sha256sum
        for dl_lineno, dl_cmd in run_gh_downloads:
            tag = _extract_gh_release_download_tag(dl_cmd)
            if tag is None or tag.lower() == "latest":
                errors.append(
                    f"unpinned gh release download in workflow: {label}:{dl_lineno}: "
                    f"{dl_cmd.strip()} (pin an explicit release tag)"
                )
            if not run_has_sha256sum:
                errors.append(
                    f"unverified gh release download in workflow: {label}:{dl_lineno}: "
                    f"{dl_cmd.strip()} (verify downloaded artifacts with sha256sum)"
                )
        run_indent = None
        run_gh_downloads = []
        run_has_sha256sum = False

    def _flush_logical() -> None:
        nonlocal logical_start, logical_parts, run_has_sha256sum
        if logical_start is not None and logical_parts:
            combined = " ".join(logical_parts)
            if WORKFLOW_CURL_PIPE_SH_RE.search(combined):
                errors.append(
                    f"unverified curl-to-shell pipe in workflow: {label}:{logical_start}: "
                    f"{combined.strip()}"
                )
            if run_indent is not None:
                if WORKFLOW_SHA256SUM_RE.search(combined):
                    run_has_sha256sum = True
                if WORKFLOW_GH_RELEASE_DOWNLOAD_RE.search(combined):
                    run_gh_downloads.append((logical_start, combined))
                _check_workflow_pip_install(combined, label, logical_start, errors)
        logical_start = None
        logical_parts = []

    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            _flush_logical()
            continue

        indent = len(line) - len(line.lstrip(" "))
        run_match = WORKFLOW_RUN_KEY_RE.match(line)
        if run_indent is not None and indent <= run_indent:
            _flush_logical()
            _flush_run_block()

        if run_indent is None:
            uses_match = WORKFLOW_USES_RE.match(line)
            if uses_match:
                _check_workflow_uses_ref(uses_match.group(1), label, lineno, errors)

        code_line = re.sub(r"\s+#.*$", "", line)
        if WORKFLOW_LATEST_IMAGE_RE.search(code_line):
            errors.append(
                f"mutable :latest container image in workflow: {label}:{lineno}: "
                f"{code_line.strip()}"
            )

        if run_match and run_indent is None:
            _flush_logical()
            run_indent = len(run_match.group(1))
            run_gh_downloads = []
            run_has_sha256sum = False
            inline = run_match.group(2).strip()
            if WORKFLOW_BLOCK_SCALAR_RE.match(inline):
                continue
            code_line = re.sub(r"\s+#.*$", "", inline)

        if logical_start is None:
            logical_start = lineno
        if code_line.rstrip().endswith("\\"):
            logical_parts.append(code_line.rstrip()[:-1].strip())
        else:
            logical_parts.append(code_line.strip())
            _flush_logical()

    _flush_logical()
    _flush_run_block()
    return errors


def check_workflow_supply_chain_source(source: str, label: str) -> list[str]:
    """Check one GitHub Actions workflow YAML for unpinned uses:, :latest images, curl|sh, or unverified gh downloads."""
    yaml_errors = _check_workflow_supply_chain_yaml(source, label)
    if yaml_errors is not None:
        return yaml_errors
    return _check_workflow_supply_chain_fallback(source, label)


def scan_workflow_supply_chain(root: pathlib.Path) -> list[str]:
    """Fail if any .github/workflows/*.yml(yaml) uses unpinned actions, :latest images, or curl|sh."""
    workflows_dir = root / ".github" / "workflows"
    if not workflows_dir.is_dir():
        return []
    errors: list[str] = []
    workflow_paths = sorted(
        p
        for p in workflows_dir.iterdir()
        if p.is_file() and p.suffix in {".yml", ".yaml"}
    )
    for path in workflow_paths:
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        errors.extend(check_workflow_supply_chain_source(source, rel))
    return errors


def check_dockerfile_supply_chain_source(source: str, label: str) -> list[str]:
    """Check one Dockerfile for unpinned FROM images, :latest tags, or curl|sh pipes."""
    errors: list[str] = []
    stages: set[str] = {"scratch"}
    logical_start: int | None = None
    logical_parts: list[str] = []

    def _flush_logical() -> None:
        nonlocal logical_start, logical_parts
        if logical_start is not None and logical_parts:
            combined = " ".join(logical_parts)
            if WORKFLOW_CURL_PIPE_SH_RE.search(combined):
                errors.append(
                    f"unverified curl-to-shell pipe in Dockerfile: {label}:{logical_start}: "
                    f"{combined.strip()}"
                )
        logical_start = None
        logical_parts = []

    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            _flush_logical()
            continue

        from_match = DOCKER_FROM_RE.match(line)
        if from_match:
            image = from_match.group(1)
            alias = from_match.group(2)
            if image.lower() not in stages and not WORKFLOW_DOCKER_DIGEST_RE.search(
                image
            ):
                errors.append(
                    f"unpinned Dockerfile base image: {label}:{lineno}: {image} "
                    "(pin to an immutable @sha256:<digest>)"
                )
            if alias:
                stages.add(alias.lower())

        code_line = re.sub(r"\s+#.*$", "", line)
        if WORKFLOW_LATEST_IMAGE_RE.search(code_line):
            errors.append(
                f"mutable :latest container image in Dockerfile: {label}:{lineno}: "
                f"{code_line.strip()}"
            )

        if logical_start is None:
            logical_start = lineno
        if code_line.rstrip().endswith("\\"):
            logical_parts.append(code_line.rstrip()[:-1].strip())
        else:
            logical_parts.append(code_line.strip())
            _flush_logical()

    _flush_logical()
    return errors


def scan_dockerfile_supply_chain(root: pathlib.Path) -> list[str]:
    """Fail if any docker/Dockerfile* uses unpinned FROM images, :latest, or curl|sh."""
    docker_dir = root / "docker"
    if not docker_dir.is_dir():
        return []
    errors: list[str] = []
    dockerfiles = sorted(
        p
        for p in docker_dir.iterdir()
        if p.is_file()
        and (p.name.startswith("Dockerfile") or p.name.endswith(".Dockerfile"))
    )
    for path in dockerfiles:
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        errors.extend(check_dockerfile_supply_chain_source(source, rel))
    return errors


PRE_COMMIT_ENV_RE = re.compile(r"(?:^|\s)env\s+")
PRE_COMMIT_PYTHON3_RE = re.compile(r"\bpython3(?:\.\d+)?\b")
PRE_COMMIT_REPO_RE = re.compile(r"^\s*-\s*repo:\s*(.+?)\s*$")
PRE_COMMIT_ENTRY_RE = re.compile(r"^\s*entry:\s*(.+?)\s*$")


def _strip_yaml_scalar(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return re.sub(r"\s+#.*$", "", value).strip()


def _check_pre_commit_entry_portability(
    entry: str, label: str, lineno: int, errors: list[str]
) -> None:
    if PRE_COMMIT_ENV_RE.search(entry):
        errors.append(
            f"non-portable Unix 'env' in local pre-commit hook: {label}:{lineno}: "
            f"{entry} (set environment variables inside the Python entrypoint)"
        )
    if PRE_COMMIT_PYTHON3_RE.search(entry):
        errors.append(
            f"non-portable 'python3' in local pre-commit hook: {label}:{lineno}: "
            f"{entry} (use 'python' for Windows compatibility)"
        )
    if "/dev/null" in entry:
        errors.append(
            f"non-portable '/dev/null' in local pre-commit hook: {label}:{lineno}: "
            f"{entry} (resolve os.devnull inside Python)"
        )


def _check_pre_commit_portability_yaml(source: str, label: str) -> list[str] | None:
    if yaml is None:
        return None
    try:
        doc = yaml.compose(source, Loader=yaml.SafeLoader)
    except Exception:
        return None
    if doc is None:
        return []
    if not isinstance(doc, yaml.MappingNode):
        return None

    def _mapping_get(node: Any, key_name: str) -> Any | None:
        if not isinstance(node, yaml.MappingNode):
            return None
        for k_node, v_node in node.value:
            if isinstance(k_node, yaml.ScalarNode) and k_node.value == key_name:
                return v_node
        return None

    errors: list[str] = []
    repos_node = _mapping_get(doc, "repos")
    if not isinstance(repos_node, yaml.SequenceNode):
        return errors
    for repo_node in repos_node.value:
        if not isinstance(repo_node, yaml.MappingNode):
            continue
        repo_val = _mapping_get(repo_node, "repo")
        if (
            not isinstance(repo_val, yaml.ScalarNode)
            or repo_val.value.strip() != "local"
        ):
            continue
        hooks_node = _mapping_get(repo_node, "hooks")
        if not isinstance(hooks_node, yaml.SequenceNode):
            continue
        for hook_node in hooks_node.value:
            entry_node = _mapping_get(hook_node, "entry")
            if isinstance(entry_node, yaml.ScalarNode) and entry_node.value:
                _check_pre_commit_entry_portability(
                    entry_node.value.strip(),
                    label,
                    entry_node.start_mark.line + 1,
                    errors,
                )
    return errors


def _check_pre_commit_portability_fallback(source: str, label: str) -> list[str]:
    errors: list[str] = []
    in_local_repo = False
    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        repo_match = PRE_COMMIT_REPO_RE.match(line)
        if repo_match:
            in_local_repo = _strip_yaml_scalar(repo_match.group(1)) == "local"
            continue
        if not in_local_repo:
            continue
        entry_match = PRE_COMMIT_ENTRY_RE.match(line)
        if entry_match:
            entry_val = _strip_yaml_scalar(entry_match.group(1))
            _check_pre_commit_entry_portability(entry_val, label, lineno, errors)
    return errors


def check_pre_commit_portability_source(
    source: str, label: str = ".pre-commit-config.yaml"
) -> list[str]:
    """Check local hooks in .pre-commit-config.yaml for POSIX-only env, python3, or /dev/null."""
    yaml_errors = _check_pre_commit_portability_yaml(source, label)
    if yaml_errors is not None:
        return yaml_errors
    return _check_pre_commit_portability_fallback(source, label)


def check_fast_verify_portability_source(
    source: str, label: str = "tools/fast_verify.py"
) -> list[str]:
    """Check tools/fast_verify.py for hardcoded '/dev/null' string literals."""
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError:
        return errors
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "/dev/null" in node.value:
                errors.append(
                    f"non-portable '/dev/null' literal in {label}:{node.lineno}: "
                    "use os.devnull for cross-platform portability"
                )
    return errors


def scan_local_tooling_portability(root: pathlib.Path) -> list[str]:
    """Fail if local pre-commit hooks or tools/fast_verify.py embed POSIX-only commands/paths."""
    errors: list[str] = []
    pre_commit = root / ".pre-commit-config.yaml"
    if pre_commit.is_file():
        errors.extend(
            check_pre_commit_portability_source(
                pre_commit.read_text(encoding="utf-8"),
                pre_commit.relative_to(root).as_posix(),
            )
        )
    fast_verify_path = root / "tools" / "fast_verify.py"
    if fast_verify_path.is_file():
        errors.extend(
            check_fast_verify_portability_source(
                fast_verify_path.read_text(encoding="utf-8"),
                fast_verify_path.relative_to(root).as_posix(),
            )
        )
    return errors


def _extract_workflow_jobs_yaml(
    source: str,
) -> dict[str, tuple[str | None, list[str]]] | None:
    """Extract job-level `if` and step `run` scripts via PyYAML, or None if unavailable."""
    if yaml is None:
        return None
    try:
        data = yaml.safe_load(source)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    raw_jobs = data.get("jobs")
    if not isinstance(raw_jobs, dict):
        return {}

    result: dict[str, tuple[str | None, list[str]]] = {}
    for job_name, job_cfg in raw_jobs.items():
        if not isinstance(job_cfg, dict):
            continue
        raw_if = job_cfg.get("if")
        job_if = str(raw_if).strip() if raw_if is not None else None
        runs: list[str] = []
        raw_steps = job_cfg.get("steps")
        if isinstance(raw_steps, list):
            for step in raw_steps:
                if isinstance(step, dict) and isinstance(step.get("run"), str):
                    runs.append(step["run"])
        result[str(job_name)] = (job_if, runs)
    return result


def _extract_workflow_jobs_fallback(
    source: str,
) -> dict[str, tuple[str | None, list[str]]]:
    """Indentation-based fallback extractor for job-level `if` and step `run` scripts."""
    jobs: dict[str, tuple[str | None, list[str]]] = {}
    in_jobs = False
    job_indent: int | None = None
    current_job: str | None = None
    job_prop_indent: int | None = None
    in_steps = False
    steps_indent: int | None = None
    run_indent: int | None = None
    run_lines: list[str] = []

    def _flush_run() -> None:
        nonlocal run_indent, run_lines
        if run_indent is not None and current_job is not None:
            jobs[current_job][1].append("\n".join(run_lines))
        run_indent = None
        run_lines = []

    for line in source.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if run_indent is not None:
            if not stripped:
                run_lines.append("")
                continue
            if indent > run_indent:
                run_lines.append(line)
                continue
            _flush_run()

        if not stripped or stripped.startswith("#"):
            continue

        if not in_jobs:
            if indent == 0 and re.match(r"^jobs:\s*(?:#.*)?$", stripped):
                in_jobs = True
            continue

        if indent == 0:
            break

        if job_indent is None:
            job_indent = indent

        if indent == job_indent:
            job_match = re.match(r"^([A-Za-z0-9_-]+):\s*(?:#.*)?$", stripped)
            if job_match:
                current_job = job_match.group(1)
                jobs[current_job] = (None, [])
                job_prop_indent = None
                in_steps = False
                steps_indent = None
            continue

        if current_job is None or indent < job_indent:
            continue

        if job_prop_indent is None:
            job_prop_indent = indent

        if indent == job_prop_indent:
            in_steps = False
            steps_indent = None
            if stripped.startswith("if:"):
                raw_if = re.sub(r"\s+#.*$", "", stripped[3:]).strip()
                _, existing_runs = jobs[current_job]
                jobs[current_job] = (raw_if, existing_runs)
            elif re.match(r"^steps:\s*(?:#.*)?$", stripped):
                in_steps = True
                steps_indent = indent
            continue

        if in_steps and steps_indent is not None and indent > steps_indent:
            run_match = WORKFLOW_RUN_KEY_RE.match(line)
            if run_match:
                inline = run_match.group(2).strip()
                if WORKFLOW_BLOCK_SCALAR_RE.match(inline):
                    run_indent = indent
                    run_lines = []
                else:
                    jobs[current_job][1].append(inline)

    _flush_run()
    return jobs


def _run_scripts_invoke_release_verify(runs: list[str]) -> bool:
    """Return True if any non-comment line in `runs` invokes `tools/verify_wheels.py --release`."""
    for script in runs:
        for raw_line in script.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            code_line = re.sub(r"\s+#.*$", "", raw_line)
            if WHEEL_VERIFY_RELEASE_CMD_RE.search(code_line):
                return True
    return False


def check_wheel_workflow_verification_source(source: str, label: str) -> list[str]:
    """Verify build-wheels.yml runs verify-wheels on non-tag builds and guards publish jobs to tags."""
    jobs = _extract_workflow_jobs_yaml(source)
    if jobs is None:
        jobs = _extract_workflow_jobs_fallback(source)

    errors: list[str] = []
    if "verify-wheels" not in jobs:
        errors.append(f"missing verify-wheels job in {label}")
    else:
        verify_if, verify_runs = jobs["verify-wheels"]
        if verify_if is not None and "refs/tags/v" in verify_if:
            errors.append(
                f"verify-wheels job in {label} must not restrict execution to "
                f"refs/tags/v: {verify_if}"
            )
        if not _run_scripts_invoke_release_verify(verify_runs):
            errors.append(
                f"verify-wheels job in {label} must invoke "
                "tools/verify_wheels.py --release"
            )

    for job_name in WHEEL_RELEASE_PUBLISH_JOBS:
        if job_name not in jobs:
            errors.append(f"missing release/publish job {job_name!r} in {label}")
            continue
        job_if, _ = jobs[job_name]
        if not job_if or "refs/tags/v" not in job_if:
            errors.append(
                f"release/publish job {job_name!r} in {label} must guard execution "
                f"on refs/tags/v (got if={job_if!r})"
            )

    return errors


def scan_wheel_workflow_verification(root: pathlib.Path) -> list[str]:
    """Fail if build-wheels.yml restricts verify-wheels to tags, drops --release, or unguards publish jobs."""
    workflow_path = root / ".github" / "workflows" / "build-wheels.yml"
    if not workflow_path.is_file():
        return []
    rel = workflow_path.relative_to(root).as_posix()
    return check_wheel_workflow_verification_source(
        workflow_path.read_text(encoding="utf-8"), rel
    )


TOOL_VERSION_PARITY_REQ_FILES = (
    ".github/requirements/type-check.txt",
    ".github/requirements/test-constraints.txt",
)
RUFF_ACTION_USES_RE = re.compile(r"^astral-sh/ruff-action(?:@|$)")
REQ_NAME_RE = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?(.*)$")
REQ_EXACT_PIN_RE = re.compile(r"^\s*==\s*([^\s,;#]+)\s*$")
TOML_SECTION_HEADER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
TOML_DEV_KEY_RE = re.compile(r"^\s*dev\s*=\s*\[(.*)$")
TOML_ARRAY_TOKEN_RE = re.compile(r'"([^"]*)"|\'([^\']*)\'|(#)|(])')


def _strip_yaml_scalar_value(raw: str) -> str:
    """Strip inline comments and surrounding quotes from a single-line YAML scalar."""
    value = raw.strip()
    if not value:
        return ""
    if value[0] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        if end != -1:
            return value[1:end].strip()
        return value[1:].strip()
    return re.sub(r"\s+#.*$", "", value).strip()


def _extract_pyproject_dev_deps_toml(source: str) -> list[str] | None:
    """Extract `[project.optional-dependencies].dev` via `tomllib`, or None if unavailable."""
    if tomllib is None:
        return None
    try:
        data = tomllib.loads(source)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    project = data.get("project")
    if not isinstance(project, dict):
        return []
    opt_deps = project.get("optional-dependencies")
    if not isinstance(opt_deps, dict):
        return []
    dev_deps = opt_deps.get("dev")
    if not isinstance(dev_deps, list):
        return []
    return [item for item in dev_deps if isinstance(item, str)]


def _extract_pyproject_dev_deps_fallback(source: str) -> list[str]:
    """Line-based fallback extractor for `[project.optional-dependencies].dev`."""
    deps: list[str] = []
    in_opt_deps = False
    in_dev_array = False

    for line in source.splitlines():
        if not in_dev_array:
            header_match = TOML_SECTION_HEADER_RE.match(line)
            if header_match:
                in_opt_deps = (
                    header_match.group(1).strip() == "project.optional-dependencies"
                )
                continue
            if not in_opt_deps:
                continue
            dev_match = TOML_DEV_KEY_RE.match(line)
            if not dev_match:
                continue
            in_dev_array = True
            scan_segment = dev_match.group(1)
        else:
            scan_segment = line

        for match in TOML_ARRAY_TOKEN_RE.finditer(scan_segment):
            if match.group(3):  # '#' outside quotes starts a comment
                break
            if match.group(4):  # ']' closes the dev array
                return deps
            quoted = match.group(1) if match.group(1) is not None else match.group(2)
            if quoted is not None:
                deps.append(quoted)

    return deps


def _parse_exact_requirement_pins(
    specs: list[str], package_name: str
) -> tuple[list[str], list[str]]:
    """Return `(exact_versions, non_exact_specs)` for `package_name` in requirement specs."""
    target = package_name.lower()
    exact_versions: list[str] = []
    non_exact_specs: list[str] = []

    for raw in specs:
        cleaned = raw.split("#", 1)[0].split(";", 1)[0].strip()
        if not cleaned or cleaned.startswith("-"):
            continue
        name_match = REQ_NAME_RE.match(cleaned)
        if not name_match:
            continue
        if name_match.group(1).lower() != target:
            continue
        remainder = name_match.group(2)
        pin_match = REQ_EXACT_PIN_RE.match(remainder)
        if pin_match:
            exact_versions.append(pin_match.group(1))
        else:
            non_exact_specs.append(cleaned)

    return exact_versions, non_exact_specs


def _extract_ruff_action_steps_yaml(
    source: str,
) -> list[tuple[str, str, str | None]] | None:
    """Extract `(job_name, step_label, version)` for `astral-sh/ruff-action` steps via PyYAML."""
    if yaml is None:
        return None
    try:
        data = yaml.safe_load(source)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    raw_jobs = data.get("jobs")
    if not isinstance(raw_jobs, dict):
        return []

    matches: list[tuple[str, str, str | None]] = []
    for job_name, job_cfg in raw_jobs.items():
        if not isinstance(job_cfg, dict):
            continue
        raw_steps = job_cfg.get("steps")
        if not isinstance(raw_steps, list):
            continue
        for idx, step in enumerate(raw_steps, start=1):
            if not isinstance(step, dict):
                continue
            uses = step.get("uses")
            if not isinstance(uses, str) or not RUFF_ACTION_USES_RE.match(uses.strip()):
                continue
            step_name = step.get("name")
            label = (
                step_name.strip()
                if isinstance(step_name, str) and step_name.strip()
                else f"step #{idx}"
            )
            version: str | None = None
            with_cfg = step.get("with")
            if isinstance(with_cfg, dict):
                raw_ver = with_cfg.get("version")
                if raw_ver is not None and not isinstance(raw_ver, (bool, dict, list)):
                    ver_str = str(raw_ver).strip()
                    if ver_str:
                        version = ver_str
            matches.append((str(job_name), label, version))
    return matches


def _extract_ruff_action_steps_fallback(
    source: str,
) -> list[tuple[str, str, str | None]]:
    """Indentation-based fallback extractor for `astral-sh/ruff-action` steps and `with.version`."""
    matches: list[tuple[str, str, str | None]] = []
    in_jobs = False
    job_indent: int | None = None
    current_job: str | None = None
    job_prop_indent: int | None = None
    in_steps = False
    steps_indent: int | None = None
    step_indent: int | None = None
    step_idx = 0
    step_name: str | None = None
    step_uses: str | None = None
    step_version: str | None = None
    in_step = False
    with_indent: int | None = None
    block_scalar_indent: int | None = None

    def _flush_step() -> None:
        nonlocal in_step, step_name, step_uses, step_version, with_indent
        if (
            in_step
            and current_job is not None
            and step_uses is not None
            and RUFF_ACTION_USES_RE.match(step_uses)
        ):
            label = step_name if step_name else f"step #{step_idx}"
            matches.append((current_job, label, step_version))
        in_step = False
        step_name = None
        step_uses = None
        step_version = None
        with_indent = None

    def _consume_step_kv(key: str, raw_val: str, key_indent: int) -> None:
        nonlocal step_name, step_uses, with_indent, block_scalar_indent
        val = raw_val.strip()
        if WORKFLOW_BLOCK_SCALAR_RE.match(val):
            block_scalar_indent = key_indent
            return
        if key == "name":
            parsed = _strip_yaml_scalar_value(val)
            if parsed:
                step_name = parsed
        elif key == "uses":
            parsed = _strip_yaml_scalar_value(val)
            if parsed:
                step_uses = parsed
        elif key == "with":
            with_indent = key_indent

    for line in source.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if block_scalar_indent is not None:
            if not stripped or indent > block_scalar_indent:
                continue
            block_scalar_indent = None

        if not stripped or stripped.startswith("#"):
            continue

        if not in_jobs:
            if indent == 0 and re.match(r"^jobs:\s*(?:#.*)?$", stripped):
                in_jobs = True
            continue

        if indent == 0:
            _flush_step()
            break

        if job_indent is None:
            job_indent = indent

        if indent == job_indent:
            _flush_step()
            job_match = re.match(r"^([A-Za-z0-9_-]+):\s*(?:#.*)?$", stripped)
            if job_match:
                current_job = job_match.group(1)
                job_prop_indent = None
                in_steps = False
                steps_indent = None
                step_indent = None
                step_idx = 0
            continue

        if current_job is None or indent < job_indent:
            continue

        if job_prop_indent is None:
            job_prop_indent = indent

        if indent == job_prop_indent:
            _flush_step()
            in_steps = False
            steps_indent = None
            step_indent = None
            if re.match(r"^steps:\s*(?:#.*)?$", stripped):
                in_steps = True
                steps_indent = indent
                step_idx = 0
            continue

        if not (in_steps and steps_indent is not None and indent > steps_indent):
            continue

        if step_indent is None and stripped.startswith("-"):
            step_indent = indent

        if (
            step_indent is not None
            and indent == step_indent
            and stripped.startswith("-")
        ):
            _flush_step()
            in_step = True
            step_idx += 1
            after_dash = stripped[1:].lstrip()
            kv_match = re.match(r"^([A-Za-z0-9_-]+):(.*)$", after_dash)
            if kv_match:
                key_indent = indent + (len(stripped) - len(after_dash))
                _consume_step_kv(kv_match.group(1), kv_match.group(2), key_indent)
            continue

        if not in_step:
            continue

        if with_indent is not None:
            if indent > with_indent:
                kv_match = re.match(r"^([A-Za-z0-9_-]+):(.*)$", stripped)
                if kv_match:
                    key, val = kv_match.group(1), kv_match.group(2).strip()
                    if WORKFLOW_BLOCK_SCALAR_RE.match(val):
                        block_scalar_indent = indent
                    elif key == "version":
                        parsed = _strip_yaml_scalar_value(val)
                        if parsed:
                            step_version = parsed
                continue
            with_indent = None

        kv_match = re.match(r"^([A-Za-z0-9_-]+):(.*)$", stripped)
        if kv_match:
            _consume_step_kv(kv_match.group(1), kv_match.group(2), indent)

    _flush_step()
    return matches


def scan_tool_version_parity(root: pathlib.Path) -> list[str]:
    """Fail if ruff or mypy pins diverge across pyproject.toml, ci.yml, and .github/requirements/."""
    errors: list[str] = []

    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.is_file():
        return ["missing pyproject.toml for tool version parity check"]

    pyproject_source = pyproject_path.read_text(encoding="utf-8")
    dev_deps = _extract_pyproject_dev_deps_toml(pyproject_source)
    if dev_deps is None:
        dev_deps = _extract_pyproject_dev_deps_fallback(pyproject_source)

    expected_pins: dict[str, str] = {}
    for tool in ("ruff", "mypy"):
        exact, non_exact = _parse_exact_requirement_pins(dev_deps, tool)
        unique_exact = list(dict.fromkeys(exact))
        if len(unique_exact) == 1 and not non_exact:
            expected_pins[tool] = unique_exact[0]
        elif len(unique_exact) > 1:
            errors.append(
                f"conflicting {tool}== pins in pyproject.toml [project.optional-dependencies].dev: "
                f"{', '.join(unique_exact)}"
            )
        elif non_exact:
            errors.append(
                f"non-exact {tool} pin in pyproject.toml [project.optional-dependencies].dev: "
                f"{non_exact[0]!r} (expected '{tool}==<version>')"
            )
        else:
            errors.append(
                f"missing exact '{tool}==<version>' pin in pyproject.toml "
                "[project.optional-dependencies].dev"
            )

    expected_ruff = expected_pins.get("ruff")
    ci_workflow_path = root / ".github" / "workflows" / "ci.yml"
    if not ci_workflow_path.is_file():
        errors.append("missing .github/workflows/ci.yml for ruff version parity check")
    elif expected_ruff is not None:
        ci_source = ci_workflow_path.read_text(encoding="utf-8")
        ruff_steps = _extract_ruff_action_steps_yaml(ci_source)
        if ruff_steps is None:
            ruff_steps = _extract_ruff_action_steps_fallback(ci_source)
        if not ruff_steps:
            errors.append(
                "missing astral-sh/ruff-action step in .github/workflows/ci.yml "
                f"(expected version {expected_ruff!r} from pyproject.toml)"
            )
        for job_name, step_label, actual_version in ruff_steps:
            if actual_version is None:
                errors.append(
                    f"missing 'with.version' input on astral-sh/ruff-action step "
                    f"{step_label!r} (job {job_name!r}) in .github/workflows/ci.yml "
                    f"(expected {expected_ruff!r} from pyproject.toml)"
                )
            elif actual_version != expected_ruff:
                errors.append(
                    f"ruff version mismatch in .github/workflows/ci.yml "
                    f"(job {job_name!r}, step {step_label!r}): "
                    f"ruff-action pins {actual_version!r}, expected {expected_ruff!r} "
                    "from pyproject.toml"
                )

    expected_mypy = expected_pins.get("mypy")
    for rel_req in TOOL_VERSION_PARITY_REQ_FILES:
        req_path = root / rel_req
        if not req_path.is_file():
            errors.append(f"missing {rel_req} for mypy version parity check")
            continue
        if expected_mypy is None:
            continue
        req_lines = req_path.read_text(encoding="utf-8").splitlines()
        exact, non_exact = _parse_exact_requirement_pins(req_lines, "mypy")
        for spec in non_exact:
            errors.append(
                f"non-exact mypy pin in {rel_req}: {spec!r} "
                f"(expected 'mypy=={expected_mypy}' from pyproject.toml)"
            )
        if not exact and not non_exact:
            errors.append(
                f"missing 'mypy=={expected_mypy}' pin in {rel_req} "
                "(expected from pyproject.toml)"
            )
        for actual_ver in exact:
            if actual_ver != expected_mypy:
                errors.append(
                    f"mypy version mismatch in {rel_req}: "
                    f"pins 'mypy=={actual_ver}', expected 'mypy=={expected_mypy}' "
                    "from pyproject.toml"
                )

    return errors


def _strip_cfg_test_tokens(tokens: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Drop items annotated with `#[cfg(test)]` (or `#[cfg(all(test, ...))]`) from Rust tokens."""
    out: list[tuple[int, str]] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        if tokens[idx][1] == "#" and idx + 1 < n and tokens[idx + 1][1] == "[":
            attr_end = idx + 2
            bracket_depth = 1
            while attr_end < n and bracket_depth > 0:
                if tokens[attr_end][1] == "[":
                    bracket_depth += 1
                elif tokens[attr_end][1] == "]":
                    bracket_depth -= 1
                attr_end += 1
            attr_toks = [tok for _, tok in tokens[idx + 2 : attr_end - 1]]
            if _is_cfg_test_attr(attr_toks):
                idx = _skip_rust_item(tokens, attr_end)
                continue
        out.append(tokens[idx])
        idx += 1
    return out


def _is_cfg_test_attr(attr_toks: list[str]) -> bool:
    """Return True for `cfg(test)` or `cfg(all(..., test, ...))` (excluding `not(test)`)."""
    if len(attr_toks) < 4 or attr_toks[0] != "cfg" or attr_toks[1] != "(":
        return False
    inner = attr_toks[2:-1]
    if inner == ["test"]:
        return True
    if len(inner) >= 4 and inner[0] == "all" and inner[1] == "(" and inner[-1] == ")":
        depth = 0
        for tok in inner[2:-1]:
            if tok == "(":
                depth += 1
            elif tok == ")":
                depth -= 1
            elif tok == "test" and depth == 0:
                return True
    return False


def _skip_rust_item(tokens: list[tuple[int, str]], start: int) -> int:
    """Advance past one Rust item (skipping subsequent attributes and `{...}` or `;`)."""
    n = len(tokens)
    idx = start
    paren_depth = 0
    bracket_depth = 0
    while idx < n:
        tok = tokens[idx][1]
        if (
            paren_depth == 0
            and bracket_depth == 0
            and tok == "#"
            and idx + 1 < n
            and tokens[idx + 1][1] == "["
        ):
            idx += 2
            attr_depth = 1
            while idx < n and attr_depth > 0:
                if tokens[idx][1] == "[":
                    attr_depth += 1
                elif tokens[idx][1] == "]":
                    attr_depth -= 1
                idx += 1
            continue
        if tok == "(":
            paren_depth += 1
        elif tok == ")" and paren_depth > 0:
            paren_depth -= 1
        elif tok == "[":
            bracket_depth += 1
        elif tok == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif paren_depth == 0 and bracket_depth == 0 and tok == "{":
            brace_depth = 1
            idx += 1
            while idx < n and brace_depth > 0:
                if tokens[idx][1] == "{":
                    brace_depth += 1
                elif tokens[idx][1] == "}":
                    brace_depth -= 1
                idx += 1
            return idx
        elif paren_depth == 0 and bracket_depth == 0 and tok == ";":
            return idx + 1
        idx += 1
    return idx


def check_rust_rayon_usage_source(
    source: str, label: str, *, max_allowed: int = 0
) -> list[str]:
    """Flag raw Rayon usages outside `streaming.rs` and `#[cfg(test)]` beyond `max_allowed`."""
    if label == RUST_RAYON_DISPATCHER_FILE:
        return []
    tokens = _strip_cfg_test_tokens(_tokenize_rust_with_lines(source))
    hits: list[tuple[int, str]] = []
    n = len(tokens)
    for idx, (lineno, tok) in enumerate(tokens):
        if tok == "rayon" and idx + 1 < n and tokens[idx + 1][1] == "::":
            snippet = "rayon::" + (tokens[idx + 2][1] if idx + 2 < n else "")
            hits.append((lineno, snippet))
        elif (
            tok == "."
            and idx + 2 < n
            and tokens[idx + 1][1] in RUST_RAW_RAYON_METHODS
            and tokens[idx + 2][1] in {"(", "::"}
        ):
            hits.append((lineno, f".{tokens[idx + 1][1]}(...)"))
    if len(hits) <= max_allowed:
        return []
    detail = ", ".join(f"{ln}:{snip}" for ln, snip in hits)
    return [
        f"raw Rayon usage exceeds allowlist in {label}: "
        f"found {len(hits)} > allowed {max_allowed} ({detail}); "
        f"route parallel loops through {RUST_RAYON_DISPATCHER_FILE}"
    ]


def scan_rust_rayon_usage(root: pathlib.Path) -> list[str]:
    """Enforce centralized type-erased Rayon dispatch across non-test Rust sources."""
    rust_dir = root / "rust"
    if not rust_dir.is_dir():
        return []
    errors: list[str] = []
    for path in sorted(_iter_tracked_files(root, ("rust",))):
        if path.suffix != ".rs":
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in RUST_RAYON_SKIP_DIRS for part in rel_parts):
            continue
        rel = path.relative_to(root).as_posix()
        if rel == RUST_RAYON_DISPATCHER_FILE:
            continue
        source = path.read_text(encoding="utf-8")
        max_allowed = RUST_RAYON_ALLOWLIST.get(rel, 0)
        errors.extend(
            check_rust_rayon_usage_source(source, rel, max_allowed=max_allowed)
        )
    return errors


def run_all(root: pathlib.Path, base_ref: str | None = None) -> list[str]:
    """Run all guardrail checks and return diagnostic messages."""
    errors: list[str] = []
    errors.extend(scan_local_paths(root))
    errors.extend(scan_vertical_lazy_imports(root))
    errors.extend(scan_unapproved_detach(root))
    errors.extend(scan_rust_rayon_usage(root))
    errors.extend(scan_internal_lib_helper_names(root))
    errors.extend(scan_api_doc_coverage(root))
    errors.extend(scan_streaming_value_assertions(root))
    errors.extend(scan_test_filename_issue_suffixes(root))
    errors.extend(scan_roadmap_stage_filenames(root))
    errors.extend(scan_golden_fixtures(root))
    errors.extend(scan_workflow_supply_chain(root))
    errors.extend(scan_wheel_workflow_verification(root))
    errors.extend(scan_dockerfile_supply_chain(root))
    errors.extend(scan_local_tooling_portability(root))
    errors.extend(scan_tool_version_parity(root))
    if base_ref:
        errors.extend(scan_pr_diff(root, base_ref))
        errors.extend(scan_new_undocumented_exports(root, base_ref))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Optional git base ref (e.g. origin/main) for PR-diff added-line checks.",
    )
    parser.add_argument(
        "--cpd",
        action="store_true",
        help="Run multiprocess rolling-hash copy-paste duplication check on src/ and rust/.",
    )
    parser.add_argument(
        "--cpd-only",
        action="store_true",
        help="Run only the copy-paste duplication check without re-running static guardrails.",
    )
    parser.add_argument(
        "--cpd-threshold", type=float, default=0.3, help="Max allowed duplication %%."
    )
    parser.add_argument(
        "--cpd-min-lines", type=int, default=30, help="Minimum lines per clone."
    )
    parser.add_argument(
        "--cpd-min-tokens", type=int, default=120, help="Minimum tokens per clone."
    )
    parser.add_argument(
        "--cpd-workers", type=int, default=0, help="Worker processes (0 = auto)."
    )
    parser.add_argument(
        "--cpd-summary", default=None, help="Optional Markdown summary output file."
    )
    args = parser.parse_args(argv)
    root = pathlib.Path(__file__).resolve().parent.parent
    errors: list[str] = []
    if not args.cpd_only:
        errors.extend(run_all(root, base_ref=args.base_ref))
        if args.base_ref:
            for advisory in collect_oversized_file_advisories(root, args.base_ref):
                print(f"ADVISORY: {advisory}")
    if args.cpd or args.cpd_only:
        _, cpd_errors = run_cpd(
            root,
            min_lines=args.cpd_min_lines,
            min_tokens=args.cpd_min_tokens,
            threshold=args.cpd_threshold,
            workers=args.cpd_workers or None,
            summary_path=args.cpd_summary,
        )
        errors.extend(cpd_errors)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if args.cpd_only:
        suffix = " (cpd-only)"
    elif args.base_ref:
        suffix = f" (diff base={args.base_ref})"
    else:
        suffix = ""
    print(f"CI_GUARDRAILS_OK{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
