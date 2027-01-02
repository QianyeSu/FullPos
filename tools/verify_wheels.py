#!/usr/bin/env python3
"""Shared wheel size, typing-stub, binary-only, matrix, and source-leak verifier."""

from __future__ import annotations

import argparse
import fnmatch
import pathlib
import sys
import zipfile
from collections.abc import Sequence

sys.dont_write_bytecode = True

MAX_WHEEL_BYTES: int = 9_961_472  # 9.50 MiB
REQUIRED_MEMBERS: tuple[str, ...] = (
    "fullpos/py.typed",
    "fullpos/_fullpos_rs.pyi",
)
REQUIRED_RELEASE_ABIS: tuple[str, ...] = (
    "cp310",
    "cp311",
    "cp312",
    "cp313",
    "cp314",
    "cp315",
)
REQUIRED_RELEASE_PLATFORMS: tuple[tuple[str, str], ...] = (
    ("manylinux2014_x86_64", "*manylinux2014_x86_64*"),
    ("manylinux2014_aarch64", "*manylinux2014_aarch64*"),
    ("macosx_*_arm64", "macosx_*_arm64"),
    ("macosx_*_x86_64", "macosx_*_x86_64"),
    ("win_amd64", "win_amd64"),
)
EXPECTED_RELEASE_WHEEL_COUNT: int = len(REQUIRED_RELEASE_PLATFORMS) * len(
    REQUIRED_RELEASE_ABIS
)
FORBIDDEN_DIRS: frozenset[str] = frozenset({"extern", "legacy", "tools"})
FORBIDDEN_BASENAMES: frozenset[str] = frozenset(
    {"Cargo.toml", "VALIDATION.md", "CHANGELOG.md"}
)
FORBIDDEN_META_TOKENS: tuple[str, ...] = (
    "/" + "Users/",
    "/" + "Volumes/",
    "/" + "home/",
    "/" + "private/tmp/",
    "C:" + "\\Users\\",
    "file://",
)


def _collect_targets(
    paths: Sequence[pathlib.Path], *, release: bool
) -> tuple[list[pathlib.Path], list[str]]:
    """Expand input wheel paths or directories into files and collect lookup errors."""
    files: list[pathlib.Path] = []
    errors: list[str] = []

    for raw in paths:
        if not raw.exists():
            errors.append(f"Path does not exist: {raw}")
            continue
        if raw.is_file():
            files.append(raw)
        elif raw.is_dir():
            if release:
                found = sorted(p for p in raw.rglob("*") if p.is_file())
            else:
                found = sorted(p for p in raw.rglob("*.whl") if p.is_file())
            if not found:
                kind = "distribution files" if release else "wheel files"
                errors.append(f"No {kind} found in {raw}")
            files.extend(found)
        else:
            errors.append(f"Unsupported path type: {raw}")

    return files, errors


def _validate_abis(
    abis: Sequence[str] | None,
) -> tuple[tuple[str, ...], list[str]]:
    """Validate optional ABI list and default to REQUIRED_RELEASE_ABIS."""
    if abis is None:
        return REQUIRED_RELEASE_ABIS, []

    normalized = [a.strip() for a in abis]
    if not normalized or any(not a for a in normalized):
        return (), [
            "--abis must specify one or more non-empty ABIs "
            f"(allowed: {list(REQUIRED_RELEASE_ABIS)})"
        ]

    unknown = [a for a in normalized if a not in REQUIRED_RELEASE_ABIS]
    if unknown:
        return (), [
            f"Unknown ABI(s) in --abis: {unknown} "
            f"(allowed: {list(REQUIRED_RELEASE_ABIS)})"
        ]

    seen: set[str] = set()
    duplicates: list[str] = []
    for abi in normalized:
        if abi in seen and abi not in duplicates:
            duplicates.append(abi)
        seen.add(abi)
    if duplicates:
        return (), [f"Duplicate ABI(s) in --abis: {duplicates}"]

    return tuple(normalized), []


def _verify_release_matrix(
    wheels: Sequence[pathlib.Path],
    *,
    abis: Sequence[str] = REQUIRED_RELEASE_ABIS,
) -> list[str]:
    """Enforce exact 5-platform x N-ABI release wheel completeness and uniqueness."""
    errors: list[str] = []
    names = [p.name for p in wheels]
    expected_count = len(REQUIRED_RELEASE_PLATFORMS) * len(abis)
    for platform_label, platform_pat in REQUIRED_RELEASE_PLATFORMS:
        for abi in abis:
            pat = f"*-{abi}-{abi}-{platform_pat}.whl"
            matched = [n for n in names if fnmatch.fnmatch(n, pat)]
            if len(matched) != 1:
                errors.append(
                    f"Expected exactly 1 wheel for platform={platform_label!r} "
                    f"abi={abi!r} (pattern {pat!r}), got {len(matched)}: "
                    f"{matched}; all wheels: {names}"
                )
    if len(wheels) != expected_count:
        errors.append(
            f"Expected {expected_count} wheels "
            f"({len(REQUIRED_RELEASE_PLATFORMS)} platforms x "
            f"{len(abis)} ABIs), found {len(wheels)}: {names}"
        )
    return errors


def _verify_single_wheel(
    whl: pathlib.Path,
    *,
    max_bytes: int,
) -> tuple[int, list[str]]:
    """Verify size, required typing files, and source/metadata leak hygiene."""
    errors: list[str] = []
    size = whl.stat().st_size
    if size > max_bytes:
        errors.append(
            f"Wheel {whl.name} exceeds size limit: {size} bytes > {max_bytes} bytes"
        )

    try:
        with zipfile.ZipFile(whl, "r") as zf:
            members = zf.namelist()
            member_set = set(members)
            missing = [req for req in REQUIRED_MEMBERS if req not in member_set]
            if missing:
                present_typing = sorted(
                    n for n in member_set if n.endswith(("py.typed", ".pyi"))
                )
                errors.append(
                    f"Wheel {whl.name} missing required typing files {missing} "
                    f"(found: {present_typing})"
                )

            bad_entries: list[str] = []
            meta_members: list[str] = []
            for member in members:
                pure = pathlib.PurePosixPath(member)
                if (
                    member.endswith(".rs")
                    or pure.name in FORBIDDEN_BASENAMES
                    or any(part in FORBIDDEN_DIRS for part in pure.parts)
                ):
                    bad_entries.append(member)
                if (
                    len(pure.parts) == 2
                    and pure.parts[0].endswith(".dist-info")
                    and pure.parts[1] == "METADATA"
                ):
                    meta_members.append(member)

            if bad_entries:
                errors.append(
                    f"Source/internal files leaked into {whl.name}: {bad_entries}"
                )
            if len(meta_members) != 1:
                errors.append(
                    f"Expected single METADATA in {whl.name}, got {meta_members}"
                )
            else:
                try:
                    metadata = zf.read(meta_members[0]).decode("utf-8")
                except UnicodeDecodeError as exc:
                    errors.append(
                        f"Invalid UTF-8 in {whl.name} {meta_members[0]}: {exc}"
                    )
                else:
                    leaked_tokens = [
                        tok for tok in FORBIDDEN_META_TOKENS if tok in metadata
                    ]
                    if leaked_tokens:
                        errors.append(
                            f"Forbidden strings leaked into {whl.name} METADATA: "
                            f"{leaked_tokens}"
                        )
    except zipfile.BadZipFile as exc:
        errors.append(f"Invalid wheel archive {whl.name}: {exc}")

    return size, errors


def verify_wheels(
    paths: Sequence[pathlib.Path],
    *,
    release: bool = False,
    max_bytes: int = MAX_WHEEL_BYTES,
    abis: Sequence[str] | None = None,
) -> tuple[list[tuple[pathlib.Path, int]], list[str]]:
    """Verify one or more wheels or wheel directories and return (verified, errors)."""
    if max_bytes <= 0:
        return [], [f"--max-bytes must be positive, got {max_bytes}"]

    expected_abis, abi_errors = _validate_abis(abis)
    if abi_errors:
        return [], abi_errors

    files, errors = _collect_targets(paths, release=release)
    if not files:
        if not errors:
            errors.append("No wheel files provided")
        return [], errors

    non_wheels = [str(p) for p in files if not p.name.endswith(".whl")]
    if non_wheels:
        errors.append(f"Forbidden non-wheel / sdist files present: {non_wheels}")

    wheels = [p for p in files if p.name.endswith(".whl")]
    if release:
        errors.extend(_verify_release_matrix(wheels, abis=expected_abis))

    verified: list[tuple[pathlib.Path, int]] = []
    for whl in wheels:
        size, whl_errors = _verify_single_wheel(whl, max_bytes=max_bytes)
        verified.append((whl, size))
        errors.extend(whl_errors)

    return verified, errors


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify FullPos wheel size, typing stubs, source-leak/METADATA "
            "hygiene, and optional release matrix & binary-only guards."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=pathlib.Path,
        help="Wheel file(s) or directory(ies) containing wheel distributions.",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help=(
            "Enable release verification mode (strict binary-only check and exact "
            "5-platform x N-ABI matrix completeness/uniqueness)."
        ),
    )
    parser.add_argument(
        "--abis",
        default=None,
        help=(
            "Comma-separated Python ABI tags expected in --release mode "
            f"(default: {','.join(REQUIRED_RELEASE_ABIS)})."
        ),
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_WHEEL_BYTES,
        help=f"Maximum allowed wheel size in bytes (default: {MAX_WHEEL_BYTES}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success and 1 on verification failure."""
    args = build_parser().parse_args(argv)
    parsed_abis = args.abis.split(",") if args.abis is not None else None
    verified, errors = verify_wheels(
        args.paths,
        release=args.release,
        max_bytes=args.max_bytes,
        abis=parsed_abis,
    )
    for whl, size in verified:
        print(f"Wheel: {whl} ({size} bytes)")
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    mode = "release" if args.release else "single"
    print(f"WHEEL_VERIFY_OK mode={mode} wheels={len(verified)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
