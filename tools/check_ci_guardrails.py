#!/usr/bin/env python3
"""Lightweight architectural, lazy-import, privacy, and PR-diff guardrails."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
from dataclasses import dataclass
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
import zlib

sys.dont_write_bytecode = True

_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
from golden_reference import MAX_GOLDEN_FIXTURE_BYTES, validate_golden_fixture  # noqa: E402

LOCAL_PATH_PREFIXES = ("/" + "Users/", "/" + "Volumes/")
FORBIDDEN_VERTICAL_IMPORTS = {"xarray", "pandas", "dask"}
APPROVED_DETACH_FILES = {"lib.rs"}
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
WORKFLOW_CURL_PIPE_SH_RE = re.compile(
    r"\bcurl\b[^|\n]*\|\s*(?:sudo\s+)?(?:/(?:usr/)?bin/)?(?:ba|da|z)?sh\b"
)
WORKFLOW_GH_RELEASE_DOWNLOAD_RE = re.compile(r"\bgh\s+release\s+download\b")
WORKFLOW_SHA256SUM_RE = re.compile(r"\bsha256sum\b")
WORKFLOW_RUN_KEY_RE = re.compile(r"^(\s*(?:-\s+)?)run:\s*(.*)$")
WORKFLOW_GH_DOWNLOAD_VALUE_FLAGS = frozenset(
    {"-R", "--repo", "-p", "--pattern", "-D", "--dir", "-O", "--output", "-A", "--archive"}
)
WORKFLOW_SHELL_SEPARATORS = frozenset({";", "&&", "||", "|", "&", ">", ">>"})
DOCKER_FROM_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?([^\s#]+)(?:\s+[Aa][Ss]\s+([^\s#]+))?",
    re.IGNORECASE,
)

FORBIDDEN_LEGACY_PARAM_NAMES: dict[str, str] = {
    "ps": "surface_pressure",
    "sp": "surface_pressure",
    "p_surf": "surface_pressure",
    "lnsp": "surface_pressure",
    "ak": "hybrid_coefficients",
    "bk": "hybrid_coefficients",
    "target_ak": "target_hybrid_coefficients",
    "target_bk": "target_hybrid_coefficients",
    "a": "hybrid_coefficients",
    "b": "hybrid_coefficients",
    "t": "temperature",
    "q": "specific_humidity",
    "lat": "latitudes",
    "lon": "longitudes",
    "lats": "latitudes",
    "lons": "longitudes",
    "lsm": "land_sea_mask",
    "src_mask": "source_mask",
    "src_lsm": "source_land_sea_mask",
    "dim": "vertical_dim",
    "vertical_axis": "axis",
}

# Keyword-only deprecated aliases retained for backward compatibility until 1.0.0,
# plus domain-specific exceptions where the name is not a vertical/canonical clash
# (vertical_axis on mass_streamfunction / remap_model_levels_3d where axis has a
# different meaning; dim on diagnose_dprecips_xfu where it is a temporal dimension).
DEPRECATED_PARAM_ALIAS_ALLOWLIST: dict[str, frozenset[str]] = {
    "apache_pressure_interpolate": frozenset({"t", "q", "ak", "bk", "ps", "target_ak", "target_bk"}),
    "apply_qm_limiter": frozenset({"dim"}),
    "cartesian_3d_to_uv": frozenset({"lats", "lons"}),
    "clip_physical_fields": frozenset({"lsm"}),
    "conservative_interpolate": frozenset({"src_mask"}),
    "correct_surface_orography": frozenset({"sp"}),
    "crop_area": frozenset({"lats", "lons"}),
    "diagnose_cloud_base": frozenset({"ak", "bk", "dim"}),
    "diagnose_dprecips_xfu": frozenset({"dim"}),
    "diagnose_freezing_level": frozenset({"ak", "bk", "dim"}),
    "diagnose_geopotential_gradient": frozenset({"t", "ak", "bk", "ps", "q"}),
    "diagnose_gpcty": frozenset({"ak", "bk", "ps"}),
    "diagnose_gpgrxyb": frozenset({"ak", "bk"}),
    "diagnose_gphpre_extended": frozenset({"ak", "bk"}),
    "diagnose_gpmasscor": frozenset({"lnsp"}),
    "diagnose_gppwc": frozenset({"q", "ak", "bk", "ps"}),
    "diagnose_gptco3": frozenset({"ak", "bk", "ps"}),
    "diagnose_precipitation_type": frozenset({"ak", "bk", "dim"}),
    "diagnose_pressure_gradient_force": frozenset({"t", "ak", "bk", "ps", "q"}),
    "diagnose_surface_achmt": frozenset({"p_surf"}),
    "diagnose_surface_canopy_resistance": frozenset({"p_surf"}),
    "diagnose_surface_evap_partition": frozenset({"p_surf"}),
    "diagnose_surface_kinematic_fluxes": frozenset({"t", "q", "ps"}),
    "diagnose_upper_level_edr": frozenset({"t"}),
    "diagnose_wind_gust": frozenset({"ak", "bk", "dim"}),
    "fe_interpolate": frozenset({"src_lsm", "src_mask"}),
    "gridbox_statistics": frozenset({"src_mask"}),
    "interpolate_3d_points": frozenset({"lat", "lon", "ak", "bk", "sp"}),
    "knn_interpolate": frozenset({"src_lsm", "src_mask"}),
    "land_sea_mask_to_grid": frozenset({"lsm"}),
    "mass_streamfunction": frozenset({"vertical_axis", "lat", "lon"}),
    "mass_weighted_conservative_interpolate": frozenset({"sp", "a", "b", "src_mask"}),
    "nabla_curl": frozenset({"src_mask"}),
    "nabla_divergence": frozenset({"src_mask"}),
    "nabla_gradient": frozenset({"src_mask"}),
    "nabla_laplacian": frozenset({"src_mask"}),
    "ocean_vertical_interpolate": frozenset({"dim"}),
    "plan_stream_regrid": frozenset({"src_mask"}),
    "regrid_vector": frozenset({"src_mask"}),
    "regrid_zarr": frozenset({"src_mask"}),
    "remap_model_levels_3d": frozenset({"vertical_axis"}),
    "restructure_interpolate": frozenset({"src_mask"}),
    "sample_trajectories": frozenset({"lats", "lons", "ak", "bk", "sp"}),
    "schmidt_coordinates": frozenset({"lon", "lat"}),
    "schmidt_map_factor": frozenset({"lon", "lat"}),
    "schmidt_rotate_winds": frozenset({"lon", "lat"}),
    "shift_longitude": frozenset({"lats", "lons"}),
    "stream_regrid": frozenset({"src_mask"}),
    "unstructured_grid": frozenset({"lats", "lons"}),
    "uv_to_cartesian_3d": frozenset({"lats", "lons"}),
    "vector_interpolate": frozenset({"src_mask"}),
    "voronoi_interpolate": frozenset({"src_lsm", "src_mask"}),
    "wave_smooth": frozenset({"lon", "lat"}),
}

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


def _iter_tracked_root_text_files(root: pathlib.Path) -> list[pathlib.Path]:
    """Return tracked top-level text/config/docs files via git ls-files, falling back to iterdir."""
    skip_suffixes = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".whl", ".so"})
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
        root, ("rust", "src", "tests", "tools", ".github", "docs")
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
    for path in sorted(vertical_dir.glob("*.py")):
        if path.name == "_xarray_compat.py":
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
    for path in sorted(py_src.glob("*.rs")):
        if path.name in APPROVED_DETACH_FILES:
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


def check_diff_added_line(path_str: str, lineno: str, line: str) -> str | None:
    """Validate one newly added PR-diff line against dead_code & milestone-test rules."""
    if path_str.startswith("rust/") and path_str.endswith(".rs"):
        if DEAD_CODE_RE.search(line):
            return (
                f"new #[allow(dead_code)] in PR diff: {path_str}:{lineno}: {line.strip()}"
            )
        if ALLOW_SAFETY_CLIPPY_RE.search(line):
            return (
                f"new bare #[allow(clippy::...)] safety suppression in PR diff "
                f"(fix the site or use #[expect(clippy::..., reason = \"...\")]): "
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
    widths = [max(len(headers[c]), *(len(row[c]) for row in table_rows)) for c in range(7)]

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
        matches = _find_language_clones(group, min_lines=min_lines, min_tokens=min_tokens)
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
    sorted_matches = sorted(all_matches, key=lambda m: (-m.token_count, m.file_a, m.start_a))
    console_clones = sorted_matches[:20]
    summary_clones = sorted_matches[:25]

    print(f"[cpd] Stage 3/3: clone report (showing top {len(console_clones)} of {total.clones}):", flush=True)
    for m in console_clones:
        span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
        print(f"Clone found ({m.lang}):", flush=True)
        print(
            f" - {m.file_a} [{m.start_a} - {m.end_a}] ({span_lines} lines, {m.token_count} tokens)",
            flush=True,
        )
        print(f"   {m.file_b} [{m.start_b} - {m.end_b}]", flush=True)
    if total.clones > len(console_clones):
        print(f"... ({total.clones - len(console_clones)} additional smaller clones omitted)", flush=True)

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
        if not ((rel.startswith("src/") and rel.endswith(".py")) or (rel.startswith("rust/") and rel.endswith(".rs"))):
            continue
        cur_path = root / rel
        if not cur_path.is_file():
            continue
        current_lines = len(cur_path.read_text(encoding="utf-8", errors="ignore").splitlines())
        base_proc = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        base_lines = len(base_proc.stdout.splitlines()) if base_proc.returncode == 0 else 0
        adv = check_oversized_file_growth(
            rel, base_lines, current_lines, threshold=threshold
        )
        if adv is not None:
            advisories.append(adv)
    return advisories


def extract_object_exports_source(source: str) -> set[str]:
    """Extract exported symbol keys from _OBJECT_EXPORTS in src/fullpos/__init__.py."""
    tree = ast.parse(source)
    exports: set[str] = set()
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "_OBJECT_EXPORTS" for t in node.targets):
                value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_OBJECT_EXPORTS"
        ):
            value = node.value
        if isinstance(value, ast.Dict):
            for key in value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    exports.add(key.value)
    return exports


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
    current_exports = extract_object_exports_source(init_path.read_text(encoding="utf-8"))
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
        if isinstance(sub, ast.Call) and _ast_call_name(sub) in STREAMING_VALUE_ASSERT_CALLS:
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
            if any(tok.startswith(f"{flag}=") for flag in WORKFLOW_GH_DOWNLOAD_VALUE_FLAGS):
                pos += 1
                continue
            if tok.startswith("-"):
                pos += 1
                continue
            return tok
        return None
    return None


def check_workflow_supply_chain_source(source: str, label: str) -> list[str]:
    """Check one GitHub Actions workflow YAML for unpinned uses:, :latest images, curl|sh, or unverified gh downloads."""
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

        uses_match = WORKFLOW_USES_RE.match(line)
        if uses_match:
            ref = uses_match.group(1)
            if ref.startswith("./"):
                pass
            elif ref.startswith("docker://"):
                if not WORKFLOW_DOCKER_DIGEST_RE.search(ref):
                    errors.append(
                        f"unpinned workflow docker action: {label}:{lineno}: {ref} "
                        "(pin to an immutable @sha256:<digest>)"
                    )
            elif not WORKFLOW_SHA_PIN_RE.search(ref):
                errors.append(
                    f"unpinned workflow action: {label}:{lineno}: {ref} "
                    "(pin to a 40-character commit SHA)"
                )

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
            if inline in {"|", "|-", "|+", ">", ">-", ">+"}:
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
            if image.lower() not in stages and not WORKFLOW_DOCKER_DIGEST_RE.search(image):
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
    """Fail if any .github/docker/Dockerfile* uses unpinned FROM images, :latest, or curl|sh."""
    docker_dir = root / ".github" / "docker"
    if not docker_dir.is_dir():
        return []
    errors: list[str] = []
    dockerfiles = sorted(
        p
        for p in docker_dir.iterdir()
        if p.is_file() and (p.name.startswith("Dockerfile") or p.name.endswith(".Dockerfile"))
    )
    for path in dockerfiles:
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        errors.extend(check_dockerfile_supply_chain_source(source, rel))
    return errors


def _is_overload_decorator(dec: ast.expr) -> bool:
    return (isinstance(dec, ast.Name) and dec.id == "overload") or (
        isinstance(dec, ast.Attribute) and dec.attr == "overload"
    )


def _extract_object_export_targets(source: str) -> dict[str, tuple[str, str]]:
    """Extract {export_name: (module_name, attr_name)} from _OBJECT_EXPORTS."""
    tree = ast.parse(source)
    targets: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "_OBJECT_EXPORTS" for t in node.targets):
                value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_OBJECT_EXPORTS"
        ):
            value = node.value
        if isinstance(value, ast.Dict):
            for key, val in zip(value.keys, value.values, strict=False):
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and isinstance(val, ast.Tuple)
                    and len(val.elts) == 2
                    and isinstance(val.elts[0], ast.Constant)
                    and isinstance(val.elts[0].value, str)
                    and isinstance(val.elts[1], ast.Constant)
                    and isinstance(val.elts[1].value, str)
                ):
                    targets[key.value] = (val.elts[0].value, val.elts[1].value)
    return targets


def _resolve_ast_function_def(
    root: pathlib.Path,
    mod_name: str,
    attr_name: str,
    cache: dict[str, tuple[pathlib.Path | None, ast.Module | None, bool]],
    depth: int = 0,
) -> tuple[pathlib.Path | None, ast.FunctionDef | ast.AsyncFunctionDef | None]:
    """Resolve an exported public function AST node via pure static analysis."""
    if depth > 6:
        return None, None
    if mod_name not in cache:
        rel = mod_name.replace(".", "/")
        mod_path = root / "src" / f"{rel}.py"
        is_pkg = False
        if not mod_path.is_file():
            mod_path = root / "src" / rel / "__init__.py"
            is_pkg = True
        if mod_path.is_file():
            parsed_tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
            cache[mod_name] = (mod_path, parsed_tree, is_pkg)
        else:
            cache[mod_name] = (None, None, False)
    path, tree, is_pkg = cache[mod_name]
    if tree is None:
        return None, None

    fn_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for stmt in tree.body:
        if (
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            and stmt.name == attr_name
            and not any(_is_overload_decorator(d) for d in stmt.decorator_list)
        ):
            fn_node = stmt
    if fn_node is not None:
        return path, fn_node

    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                bound = alias.asname or alias.name
                if bound == attr_name:
                    if stmt.level > 0:
                        parts = mod_name.split(".")
                        base = parts if is_pkg else parts[:-1]
                        up = stmt.level - 1
                        prefix = base[: len(base) - up] if up else base
                        target_mod = ".".join(prefix + ([stmt.module] if stmt.module else []))
                    else:
                        target_mod = stmt.module or ""
                    return _resolve_ast_function_def(root, target_mod, alias.name, cache, depth + 1)

    for stmt in tree.body:
        val: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            if any(
                isinstance(tg, ast.Name) and tg.id in ("_OBJECT_EXPORTS", "_LAZY_EXPORTS", "_EXPORTS")
                for tg in stmt.targets
            ):
                val = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in ("_OBJECT_EXPORTS", "_LAZY_EXPORTS", "_EXPORTS")
        ):
            val = stmt.value
        if isinstance(val, ast.Dict):
            for k, v in zip(val.keys, val.values, strict=False):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == attr_name
                    and isinstance(v, ast.Tuple)
                    and len(v.elts) == 2
                    and isinstance(v.elts[0], ast.Constant)
                    and isinstance(v.elts[0].value, str)
                    and isinstance(v.elts[1], ast.Constant)
                    and isinstance(v.elts[1].value, str)
                ):
                    sub_mod = v.elts[0].value
                    sub_attr = v.elts[1].value
                    if sub_mod.startswith("."):
                        parts = mod_name.split(".")
                        base = parts if is_pkg else parts[:-1]
                        dots = len(sub_mod) - len(sub_mod.lstrip("."))
                        up = dots - 1
                        prefix = base[: len(base) - up] if up else base
                        rem = sub_mod.lstrip(".")
                        sub_mod = ".".join(prefix + ([rem] if rem else []))
                    return _resolve_ast_function_def(root, sub_mod, sub_attr, cache, depth + 1)
    return None, None


def check_public_function_param_names(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    public_name: str,
    label: str,
    allowlist: dict[str, frozenset[str]] | None = None,
) -> list[str]:
    """Validate one public function signature against canonical parameter-naming rules."""
    allow = DEPRECATED_PARAM_ALIAS_ALLOWLIST if allowlist is None else allowlist
    allowed_kw = allow.get(public_name, frozenset())
    errors: list[str] = []

    positional = list(func_node.args.posonlyargs) + list(func_node.args.args)
    for arg in positional:
        canonical = FORBIDDEN_LEGACY_PARAM_NAMES.get(arg.arg)
        if canonical is not None:
            errors.append(
                f"non-canonical positional parameter: {label}:{func_node.lineno}: "
                f"{public_name}() uses '{arg.arg}' (use canonical '{canonical}'; "
                f"deprecated aliases must be keyword-only)"
            )

    for arg in func_node.args.kwonlyargs:
        canonical = FORBIDDEN_LEGACY_PARAM_NAMES.get(arg.arg)
        if canonical is not None and arg.arg not in allowed_kw:
            errors.append(
                f"non-canonical public parameter: {label}:{func_node.lineno}: "
                f"{public_name}() uses legacy parameter '{arg.arg}' "
                f"(use canonical '{canonical}')"
            )
    return errors


def check_public_param_naming_source(
    source: str,
    label: str,
    *,
    exported_names: set[str] | None = None,
    allowlist: dict[str, frozenset[str]] | None = None,
) -> list[str]:
    """Check top-level public functions in a source string for canonical parameter names."""
    tree = ast.parse(source, filename=label)
    errors: list[str] = []
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if any(_is_overload_decorator(d) for d in stmt.decorator_list):
            continue
        if exported_names is not None:
            if stmt.name not in exported_names:
                continue
        elif stmt.name.startswith("_"):
            continue
        errors.extend(
            check_public_function_param_names(
                stmt,
                public_name=stmt.name,
                label=label,
                allowlist=allowlist,
            )
        )
    return errors


def scan_public_param_naming(root: pathlib.Path) -> list[str]:
    """Enforce canonical parameter naming across all public functions exported by fullpos."""
    init_path = root / "src" / "fullpos" / "__init__.py"
    if not init_path.is_file():
        return []
    exports = _extract_object_export_targets(init_path.read_text(encoding="utf-8"))
    cache: dict[str, tuple[pathlib.Path | None, ast.Module | None, bool]] = {}
    errors: list[str] = []
    for pub_name, (mod_name, attr_name) in sorted(exports.items()):
        path, fn_node = _resolve_ast_function_def(root, mod_name, attr_name, cache)
        if path is None or fn_node is None:
            continue
        rel = path.relative_to(root).as_posix()
        errors.extend(
            check_public_function_param_names(
                fn_node,
                public_name=pub_name,
                label=rel,
            )
        )
    return errors


def run_all(root: pathlib.Path, base_ref: str | None = None) -> list[str]:
    """Run all guardrail checks and return diagnostic messages."""
    errors: list[str] = []
    errors.extend(scan_local_paths(root))
    errors.extend(scan_vertical_lazy_imports(root))
    errors.extend(scan_unapproved_detach(root))
    errors.extend(scan_internal_lib_helper_names(root))
    errors.extend(scan_public_param_naming(root))
    errors.extend(scan_api_doc_coverage(root))
    errors.extend(scan_streaming_value_assertions(root))
    errors.extend(scan_test_filename_issue_suffixes(root))
    errors.extend(scan_roadmap_stage_filenames(root))
    errors.extend(scan_golden_fixtures(root))
    errors.extend(scan_workflow_supply_chain(root))
    errors.extend(scan_dockerfile_supply_chain(root))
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
    parser.add_argument("--cpd-threshold", type=float, default=0.3, help="Max allowed duplication %%.")
    parser.add_argument("--cpd-min-lines", type=int, default=30, help="Minimum lines per clone.")
    parser.add_argument("--cpd-min-tokens", type=int, default=120, help="Minimum tokens per clone.")
    parser.add_argument("--cpd-workers", type=int, default=0, help="Worker processes (0 = auto).")
    parser.add_argument("--cpd-summary", default=None, help="Optional Markdown summary output file.")
    args = parser.parse_args(argv)
    root = pathlib.Path(__file__).resolve().parent.parent
    errors = run_all(root, base_ref=args.base_ref)
    if args.base_ref:
        for advisory in collect_oversized_file_advisories(root, args.base_ref):
            print(f"ADVISORY: {advisory}")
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
