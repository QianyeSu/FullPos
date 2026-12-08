#!/usr/bin/env python3
"""Lightweight architectural, lazy-import, privacy, and PR-diff guardrails."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
from dataclasses import dataclass
import os
import pathlib
import re
import subprocess
import sys
import time
import zlib

sys.dont_write_bytecode = True

LOCAL_PATH_PREFIXES = ("/" + "Users/", "/" + "Volumes/")
FORBIDDEN_VERTICAL_IMPORTS = {"xarray", "pandas", "dask"}
APPROVED_DETACH_FILES = {"lib.rs", "frame.rs", "planner.rs"}
DEAD_CODE_RE = re.compile(r"allow\([^)]*dead_code")
RUST_MILESTONE_TEST_RE = re.compile(r"\bfn\s+test_(?:phase|audit)")
PY_MILESTONE_TEST_RE = re.compile(r"\bdef\s+test_(?:phase|audit)")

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


def _iter_tracked_files(root: pathlib.Path, roots: tuple[str, ...]) -> list[pathlib.Path]:
    """Return tracked files under roots via git ls-files, falling back to rglob."""
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "-z", "--", *roots],
            cwd=root,
            stderr=subprocess.DEVNULL,
        )
        paths = [root / item.decode("utf-8", errors="ignore") for item in out.split(b"\x00") if item]
        return sorted(p for p in paths if p.is_file())
    except (OSError, subprocess.CalledProcessError):
        found: list[pathlib.Path] = []
        for sub in roots:
            base = root / sub
            if base.exists():
                found.extend(p for p in base.rglob("*") if p.is_file())
        return sorted(found)


def scan_local_paths(root: pathlib.Path) -> list[str]:
    """Fail if tracked source, test, or workflow files contain local machine paths."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust", "src", "tests", "tools", ".github")):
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
    token_count: int


def _collect_cpd_targets(root: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    """Collect tracked non-test Rust and Python implementation files for CPD."""
    targets: list[tuple[pathlib.Path, str, str]] = []
    for path in _iter_tracked_files(root, ("src", "rust")):
        rel = path.relative_to(root)
        if set(rel.parts) & CPD_SKIP_DIRS:
            continue
        if rel.parts[0] == "src" and path.suffix == ".py":
            targets.append((path, rel.as_posix(), "python"))
        elif rel.parts[0] == "rust" and path.suffix == ".rs" and path.name != "tests.rs":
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
    comment_prefix = "#" if lang == "python" else ("//", "/*")

    from bisect import bisect_right

    newlines = [idx for idx, ch in enumerate(text) if ch == "\n"]
    toks: list[str] = []
    tok_lines: list[int] = []
    digests: list[int] = []
    for match in pattern.finditer(text):
        lexeme = match.group(0)
        if lexeme.startswith(comment_prefix):
            continue
        toks.append(lexeme)
        tok_lines.append(bisect_right(newlines, match.start()) + 1)
        raw = lexeme.encode("utf-8")
        digests.append(((zlib.crc32(raw) & 0xFFFFFFFF) << 32) | (zlib.adler32(raw) & 0xFFFFFFFF))

    window_hashes: list[int] = []
    if len(digests) >= min_tokens:
        pow_base = pow(ROLLING_BASE, min_tokens - 1, 1 << 64)
        rolling = 0
        for d in digests[:min_tokens]:
            rolling = (rolling * ROLLING_BASE + d) & ROLLING_MASK
        window_hashes.append(rolling)
        for idx in range(min_tokens, len(digests)):
            rolling = ((rolling - digests[idx - min_tokens] * pow_base) * ROLLING_BASE + digests[idx]) & ROLLING_MASK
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
            ta = files[fa_idx]
            for fb_idx, pb in postings[i + 1 :]:
                if fa_idx == fb_idx and abs(pb - pa) < min_tokens:
                    continue
                if fa_idx > fb_idx or (fa_idx == fb_idx and pa > pb):
                    fa_i, pa_i, fb_i, pb_i = fb_idx, pb, fa_idx, pa
                else:
                    fa_i, pa_i, fb_i, pb_i = fa_idx, pa, fb_idx, pb
                t_a = files[fa_i]
                t_b = files[fb_i]
                if pa_i > 0 and pb_i > 0 and t_a.tokens[pa_i - 1] == t_b.tokens[pb_i - 1]:
                    continue
                if t_a.tokens[pa_i : pa_i + min_tokens] != t_b.tokens[pb_i : pb_i + min_tokens]:
                    continue
                length = min_tokens
                max_len = min(len(t_a.tokens) - pa_i, len(t_b.tokens) - pb_i)
                if fa_i == fb_i:
                    max_len = min(max_len, pb_i - pa_i)
                while length < max_len and t_a.tokens[pa_i + length] == t_b.tokens[pb_i + length]:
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
                        token_count=length,
                    )
                )
    return matches


def _count_duplicated_lines(matches: list[CloneMatch]) -> dict[str, set[int]]:
    """Count duplicated lines by marking each N-1 duplicate span (keeping 1 canonical copy)."""
    covered: dict[str, set[int]] = {}
    for m in matches:
        covered.setdefault(m.file_b, set()).update(range(m.start_b, m.end_b + 1))
    return covered


def run_cpd(
    root: pathlib.Path,
    *,
    min_lines: int = 30,
    min_tokens: int = 120,
    threshold: float = 2.0,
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
        f"({py_count} Python, {rs_count} Rust) with {n_workers} worker(s)...",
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
    lang_stats: list[str] = []
    total_lines = 0
    total_dup = 0
    for lang, label in (("python", "Python"), ("rust", "Rust")):
        group = by_lang.get(lang, [])
        matches = _find_language_clones(group, min_lines=min_lines, min_tokens=min_tokens)
        covered = _count_duplicated_lines(matches)
        lines = sum(tf.line_count for tf in group)
        dup = sum(len(s) for s in covered.values())
        pct = 100.0 * dup / max(lines, 1)
        total_lines += lines
        total_dup += dup
        all_matches.extend(matches)
        lang_stats.append(f"{label} {pct:.2f}% ({dup}/{lines} lines, {len(matches)} clones)")

    overall_pct = 100.0 * total_dup / max(total_lines, 1)
    elapsed = time.perf_counter() - t0
    report_lines = [
        f"[cpd] Stage 3/3: {' | '.join(lang_stats)} | Total {overall_pct:.2f}% "
        f"({total_dup}/{total_lines} lines, threshold <= {threshold:.2f}%) in {elapsed:.2f}s"
    ]
    top_matches = sorted(all_matches, key=lambda m: (-m.token_count, m.file_a, m.start_a))[:15]
    for m in top_matches:
        report_lines.append(
            f"[cpd]   clone ({m.lang}, {m.token_count} tokens): "
            f"{m.file_a}:{m.start_a}-{m.end_a} <-> {m.file_b}:{m.start_b}-{m.end_b}"
        )

    for line in report_lines:
        print(line, flush=True)

    if summary_path:
        with pathlib.Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(f"### Copy-Paste Duplication Guard (multiprocess CPD <= {threshold:.2f}%)\n")
            fh.write("```text\n")
            for line in report_lines:
                fh.write(line + "\n")
            fh.write("```\n")

    if overall_pct > threshold:
        return False, [
            f"CPD duplication {overall_pct:.2f}% exceeds threshold {threshold:.2f}% "
            f"({total_dup}/{total_lines} lines across {len(all_matches)} clones)"
        ]
    return True, []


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
    parser.add_argument(
        "--cpd",
        action="store_true",
        help="Run multiprocess rolling-hash copy-paste duplication check on src/ and rust/.",
    )
    parser.add_argument("--cpd-threshold", type=float, default=2.0, help="Max allowed duplication %%.")
    parser.add_argument("--cpd-min-lines", type=int, default=30, help="Minimum lines per clone.")
    parser.add_argument("--cpd-min-tokens", type=int, default=120, help="Minimum tokens per clone.")
    parser.add_argument("--cpd-workers", type=int, default=0, help="Worker processes (0 = auto).")
    parser.add_argument("--cpd-summary", default=None, help="Optional Markdown summary output file.")
    args = parser.parse_args(argv)
    root = pathlib.Path(__file__).resolve().parent.parent
    errors = run_all(root, base_ref=args.base_ref)
    if args.cpd:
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
    suffix = f" (diff base={args.base_ref})" if args.base_ref else ""
    print(f"CI_GUARDRAILS_OK{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
