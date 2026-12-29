#!/usr/bin/env python3
"""Verify Cargo opt-level=3 core profile settings and LLVM IR kernel attributes."""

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

# Core compute crates and numerical dependencies that must inherit workspace opt-level = 3
# (never downgraded to opt-level = 2, "s", or "z").
OPT3_PROTECTED_PACKAGES: tuple[str, ...] = (
    "fullpos-core",
    "fullpos-horizontal",
    "fullpos-spectral",
    "fullpos-vertical",
    "fullpos-physics",
    "rustfft",
    "faer",
    "rayon-core",
    "ndarray",
)

# Concrete inner hot numerical kernel symbols compiled inside fullpos-* at opt-level = 3
# that must never carry LLVM minsize or optsize attributes.
CONCRETE_HOT_KERNEL_PATTERNS: tuple[str, ...] = (
    "rotate_vector_field_into_f64",
    "rotate_vector_field_into_f32",
    "rotate_tensor_field_into_f64",
    "rotate_tensor_field_into_f32",
    "apply_optional_mask_to_nan_into_f64",
    "apply_optional_mask_to_nan_into_f32",
    "pack_c_contiguous_u64",
    "pack_c_contiguous_u32",
    "pack_c_contiguous_u8",
    "pack_c_contiguous_f64_to_f32",
    "pack_c_contiguous_f32_to_f64",
    "unpack_c_contiguous_u64",
    "unpack_c_contiguous_u32",
    "unpack_c_contiguous_u8",
    "reorder_width_8",
    "reorder_width_4",
    "apply_field_into_f64",
    "apply_field_into_f32",
    "apply_batch_into_f64",
    "apply_batch_into_f32",
    "apply_spectral_source_into_f64",
    "apply_spectral_source_into_f32",
    "prepare_and_run_core_col_concrete",
    "mix_f64_slice",
    "mix_bool_slice",
)


@dataclass(frozen=True)
class LlvmIrOptReport:
    """Summary of LLVM IR minsize/optsize inspection across concrete fullpos_* kernels."""

    files_scanned: int
    opt_fullpos_defs: int
    minsize_hot_violations: tuple[str, ...]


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
    """Validate Cargo.toml keeps opt-level=3 for core compute crates and opt-level='z' for PyO3 glue."""
    errors: list[str] = []
    cargo_path = repo_root / "Cargo.toml"
    if not cargo_path.is_file():
        return [f"Missing root Cargo.toml at {cargo_path}"]

    root_text = cargo_path.read_text(encoding="utf-8")
    sections = _parse_toml_sections(root_text)

    release_sec = sections.get("profile.release", {})
    if release_sec.get("opt-level") != "3":
        errors.append(
            f"[profile.release] opt-level must be 3, got {release_sec.get('opt-level')!r}"
        )
    if release_sec.get("codegen-units") != "4":
        errors.append(
            f"[profile.release] codegen-units must remain 4, got {release_sec.get('codegen-units')!r}"
        )

    dist_sec = sections.get("profile.dist", {})
    if dist_sec.get("inherits") != '"release"' and dist_sec.get("opt-level") != "3":
        errors.append("[profile.dist] must inherit 'release' or set opt-level = 3")

    for profile in ("release", "dist"):
        for pkg in OPT3_PROTECTED_PACKAGES:
            pkg_opt = sections.get(f"profile.{profile}.package.{pkg}", {}).get("opt-level")
            if pkg_opt is not None and pkg_opt != "3":
                errors.append(
                    f"[profile.{profile}.package.{pkg}] must not downgrade opt-level from 3, got {pkg_opt!r}"
                )
        for compact_pkg in ("fullpos-py", "pyo3", "numpy"):
            pkg_opt = sections.get(f"profile.{profile}.package.{compact_pkg}", {}).get("opt-level")
            if pkg_opt != '"z"':
                errors.append(
                    f'[profile.{profile}.package.{compact_pkg}] must keep opt-level = "z", got {pkg_opt!r}'
                )

    return errors


def _is_fullpos_symbol(sym: str) -> bool:
    return "fullpos_" in sym and "_fullpos_rs" not in sym


def inspect_llvm_ir_files(ll_paths: list[pathlib.Path]) -> LlvmIrOptReport:
    """Scan LLVM IR (.ll) files and report any minsize/optsize concrete hot fullpos_* kernels."""
    opt_fullpos_defs = 0
    minsize_hot_violations: list[str] = []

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
            if not _is_fullpos_symbol(sym):
                continue
            attr_str = attrs.get(attr_id, "")
            has_size_opt = ("minsize" in attr_str) or ("optsize" in attr_str)
            if not has_size_opt:
                opt_fullpos_defs += 1
                continue
            if any(pat in sym for pat in CONCRETE_HOT_KERNEL_PATTERNS):
                minsize_hot_violations.append(f"{path.name}: {sym}")

    return LlvmIrOptReport(
        files_scanned=len(ll_paths),
        opt_fullpos_defs=opt_fullpos_defs,
        minsize_hot_violations=tuple(minsize_hot_violations),
    )


def find_latest_ll_dir(repo_root: pathlib.Path = REPO_ROOT) -> pathlib.Path | None:
    """Locate the most recently generated fullpos-py LLVM IR output directory."""
    candidates: list[pathlib.Path] = []
    for base in (
        repo_root / "target" / "release" / "build" / "fullpos-py",
        repo_root / "target" / "release" / "deps",
    ):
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
        description="Verify opt-level=3 core kernel profiles and LLVM IR attributes."
    )
    parser.add_argument(
        "--emit",
        action="store_true",
        help="Run `cargo rustc --release -p fullpos-py --lib -- --emit=llvm-ir` before inspecting.",
    )
    parser.add_argument(
        "--ll-dir",
        type=pathlib.Path,
        default=None,
        help="Directory containing emitted _fullpos_rs*.ll files to inspect.",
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
    print("[kernel-opt-check] Cargo.toml profile settings OK")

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
    report = inspect_llvm_ir_files(ll_paths)
    print(
        f"[kernel-opt-check] Scanned {report.files_scanned} IR files in {ll_dir}: "
        f"{report.opt_fullpos_defs} non-minsize fullpos_* definitions, "
        f"{len(report.minsize_hot_violations)} hot kernel violations"
    )

    if report.opt_fullpos_defs == 0:
        print(
            "[kernel-opt-check] ERROR: Found zero non-minsize fullpos_* definitions!",
            file=sys.stderr,
        )
        return 1

    if report.minsize_hot_violations:
        for item in report.minsize_hot_violations[:25]:
            print(f"[kernel-opt-check] MINSIZE REGRESSION: {item}", file=sys.stderr)
        return 1

    print("KERNEL_OPT_LEVEL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
