#!/usr/bin/env python3
"""Verify opt-level=3 kernel separation and audit LLVM IR for minsize/optsize regressions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import pathlib
import re
import subprocess
import sys

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

ATTR_RE = re.compile(r"^attributes #(\d+) = \{([^}]*)\}")
DEFINE_RE = re.compile(r"^define\b.*@([^\s(]+)\(.*\)\s*(?:unnamed_addr\s+)?#(\d+)\b")
SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
KV_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*=\s*(.+?)\s*$")

# Non-kernel cold/glue/trait-boilerplate symbols that Rust/LLVM legitimately emits
# with minsize/optsize inside cold paths or opt-level="z" PyO3 glue.
ALLOWED_MINSIZE_SUBSTRINGS: tuple[str, ...] = (
    "once_lock",
    "panicking",
    "drop_in_place",
    "is_default",
    "PartialEq",
    "9PartialEq",
    "5Clone",
    "7Default",
    "3fmt",
    "5Debug",
    "ensure_not_consumed",
    "active_rayon_threads",
    "fe_plan_cache_size",
    "nspec2_for_truncation",
    "should_parallelize",
    "is_unit_stretch",
    "next_fft_smooth",
    "verify_nlev_min",
    "validate_level_bounds",
    "effective_tile_cols",
    "adaptive_tile_plan",
    "into_effective_custom",
    "resolve_mapping",
    "resolve_custom_convection",
    "plane_seam_bufs",
    "alloc_zeroed",
    "update_parts_mut",
    "commit_range",
    "as_mut_sub",
    "as_ref_sub",
    "slices_mut",
    "streaming_step_weight",
    "FeDigest2565mix_4",
    "FeDigest2567mix_u64",
)

# Hot numerical kernel symbol substrings that MUST NEVER carry minsize or optsize.
HOT_KERNEL_PATTERNS: tuple[str, ...] = (
    "rotate_vector_field",
    "pack_c_contiguous",
    "pack_strided",
    "unpack_c_contiguous",
    "unpack_strided_2d",
    "mix_f64_slice",
    "mix_bool_slice",
    "apply_knn_batch",
    "apache_with_constants",
    "apply_spectral_into",
)


@dataclass(frozen=True)
class IrAuditReport:
    """Summary of LLVM IR minsize/optsize audit across fullpos_* definitions."""

    files_scanned: int
    opt_fullpos_defs: int
    minsize_hot_violations: tuple[str, ...]
    minsize_kernel_violations: tuple[str, ...]


def _parse_toml_sections(text: str) -> dict[str, dict[str, str]]:
    """Minimal Python-3.10-compatible TOML section/key-value parser for Cargo manifests."""
    sections: dict[str, dict[str, str]] = {}
    current = ""
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        sec_match = SECTION_RE.match(line)
        if sec_match:
            current = sec_match.group(1).strip()
            sections.setdefault(current, {})
            continue
        kv_match = KV_RE.match(line)
        if kv_match and current:
            sections.setdefault(current, {})[kv_match.group(1)] = kv_match.group(2)
    return sections


def check_cargo_profiles(repo_root: pathlib.Path = REPO_ROOT) -> list[str]:
    """Validate Cargo.toml profile separation and fullpos-kernels manifest invariants."""
    errors: list[str] = []
    cargo_path = repo_root / "Cargo.toml"
    kernels_cargo_path = repo_root / "rust" / "fullpos-kernels" / "Cargo.toml"

    if not cargo_path.is_file():
        return [f"Missing root Cargo.toml at {cargo_path}"]
    if not kernels_cargo_path.is_file():
        return [f"Missing rust/fullpos-kernels/Cargo.toml at {kernels_cargo_path}"]

    root_text = cargo_path.read_text(encoding="utf-8")
    if '"rust/fullpos-kernels"' not in root_text:
        errors.append('Cargo.toml [workspace].members must include "rust/fullpos-kernels"')

    sections = _parse_toml_sections(root_text)
    release_opt = sections.get("profile.release", {}).get("opt-level")
    if release_opt != "3":
        errors.append(f"[profile.release] opt-level must be 3, got {release_opt!r}")

    dist_sec = sections.get("profile.dist", {})
    if dist_sec.get("inherits") != '"release"' and dist_sec.get("opt-level") != "3":
        errors.append("[profile.dist] must inherit 'release' or set opt-level = 3")

    for profile in ("release", "dist"):
        k_sec = sections.get(f"profile.{profile}.package.fullpos-kernels", {})
        if k_sec.get("opt-level") in {'"z"', '"s"', "0", "1"}:
            errors.append(
                f"[profile.{profile}.package.fullpos-kernels] must not override opt-level to {k_sec.get('opt-level')!r}"
            )
        for compact_pkg in ("fullpos-py", "pyo3", "numpy"):
            pkg_opt = sections.get(f"profile.{profile}.package.{compact_pkg}", {}).get("opt-level")
            if pkg_opt != '"z"':
                errors.append(
                    f'[profile.{profile}.package.{compact_pkg}] must keep opt-level = "z", got {pkg_opt!r}'
                )

    kernels_text = kernels_cargo_path.read_text(encoding="utf-8")
    kernels_sections = _parse_toml_sections(kernels_text)
    if kernels_sections.get("package", {}).get("version.workspace") != "true":
        errors.append("rust/fullpos-kernels/Cargo.toml must set version.workspace = true")
    if kernels_sections.get("lints", {}).get("workspace") != "true":
        errors.append("rust/fullpos-kernels/Cargo.toml must inherit [lints] workspace = true")
    for forbidden_dep in ("pyo3", "numpy"):
        if forbidden_dep in kernels_sections.get("dependencies", {}):
            errors.append(
                f"rust/fullpos-kernels/Cargo.toml must not depend on {forbidden_dep!r}"
            )

    return errors


def _is_fullpos_kernel_symbol(sym: str) -> bool:
    if "fullpos_" not in sym or "_fullpos_rs" in sym:
        return False
    return True


def audit_llvm_ir_files(ll_paths: list[pathlib.Path]) -> IrAuditReport:
    """Scan LLVM IR (.ll) files and report any minsize/optsize hot fullpos_* kernels."""
    opt_fullpos_defs = 0
    minsize_hot_violations: list[str] = []
    minsize_kernel_violations: list[str] = []

    for path in ll_paths:
        attrs: dict[str, str] = {}
        defs: list[tuple[str, str]] = []
        with path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.startswith("attributes #"):
                    m = ATTR_RE.match(line)
                    if m:
                        attrs[m.group(1)] = m.group(2)
                elif line.startswith("define "):
                    m = DEFINE_RE.match(line)
                    if m:
                        defs.append((m.group(1), m.group(2)))

        for sym, attr_id in defs:
            if not _is_fullpos_kernel_symbol(sym):
                continue
            attr_str = attrs.get(attr_id, "")
            has_size_opt = ("minsize" in attr_str) or ("optsize" in attr_str)
            if not has_size_opt:
                opt_fullpos_defs += 1
                continue

            if any(pat in sym for pat in HOT_KERNEL_PATTERNS):
                minsize_hot_violations.append(f"{path.name}: {sym}")
                continue

            if any(allowed in sym for allowed in ALLOWED_MINSIZE_SUBSTRINGS):
                continue

            # Any monomorphized batch/dispatch kernel in fullpos_kernels or fullpos_* carrying
            # minsize/optsize outside cold/glue helpers is a regression.
            if "batch" in sym or "fullpos_kernels" in sym or "interpolate" in sym:
                minsize_kernel_violations.append(f"{path.name}: {sym}")

    return IrAuditReport(
        files_scanned=len(ll_paths),
        opt_fullpos_defs=opt_fullpos_defs,
        minsize_hot_violations=tuple(minsize_hot_violations),
        minsize_kernel_violations=tuple(minsize_kernel_violations),
    )


def find_latest_ll_dir(repo_root: pathlib.Path = REPO_ROOT) -> pathlib.Path | None:
    """Locate the most recently generated fullpos-py LLVM IR output directory."""
    candidates: list[pathlib.Path] = []
    for base in (repo_root / "target" / "release" / "build" / "fullpos-py", repo_root / "target" / "release" / "deps"):
        if not base.is_dir():
            continue
        for ll_file in base.rglob("_fullpos_rs*.ll"):
            if ll_file.parent not in candidates:
                candidates.append(ll_file.parent)
    if not candidates:
        return None
    return max(candidates, key=lambda d: max(p.stat().st_mtime for p in d.glob("*.ll")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify opt-level=3 kernel separation and LLVM IR attributes."
    )
    parser.add_argument(
        "--emit",
        action="store_true",
        help="Run `cargo rustc --release -p fullpos-py --lib -- --emit=llvm-ir` before auditing.",
    )
    parser.add_argument(
        "--ll-dir",
        type=pathlib.Path,
        default=None,
        help="Directory containing emitted _fullpos_rs*.ll files to audit.",
    )
    parser.add_argument(
        "--profiles-only",
        action="store_true",
        help="Only validate Cargo.toml profile separation without scanning LLVM IR.",
    )
    args = parser.parse_args(argv)

    profile_errors = check_cargo_profiles(REPO_ROOT)
    if profile_errors:
        for err in profile_errors:
            print(f"[kernel-opt-check] PROFILE ERROR: {err}", file=sys.stderr)
        return 1
    print("[kernel-opt-check] Cargo.toml profile separation OK")

    if args.profiles_only:
        return 0

    if args.emit:
        cmd = [
            "cargo",
            "rustc",
            "--release",
            "-p",
            "fullpos-py",
            "--lib",
            "--",
            "--emit=llvm-ir",
        ]
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    ll_dir = args.ll_dir or find_latest_ll_dir(REPO_ROOT)
    if ll_dir is None or not ll_dir.is_dir():
        print(
            "[kernel-opt-check] No emitted LLVM IR directory found; pass --emit or --ll-dir.",
            file=sys.stderr,
        )
        return 1

    ll_paths = sorted(ll_dir.glob("*.ll"))
    report = audit_llvm_ir_files(ll_paths)
    print(
        f"[kernel-opt-check] Scanned {report.files_scanned} IR files in {ll_dir}: "
        f"{report.opt_fullpos_defs} non-minsize fullpos_* definitions, "
        f"{len(report.minsize_hot_violations)} hot violations, "
        f"{len(report.minsize_kernel_violations)} kernel violations"
    )

    if report.opt_fullpos_defs == 0:
        print("[kernel-opt-check] ERROR: Found zero non-minsize fullpos_* definitions!", file=sys.stderr)
        return 1

    if report.minsize_hot_violations or report.minsize_kernel_violations:
        for item in (*report.minsize_hot_violations, *report.minsize_kernel_violations)[:25]:
            print(f"[kernel-opt-check] MINSIZE REGRESSION: {item}", file=sys.stderr)
        return 1

    print("KERNEL_OPT_LEVEL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
