#!/usr/bin/env python3
"""Shared wheel size, typing-stub, binary-only, matrix, and source-leak verifier."""

from __future__ import annotations

import argparse
import base64
import csv
import fnmatch
import hashlib
import io
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Sequence

sys.dont_write_bytecode = True

MAX_WHEEL_BYTES: int = 8_912_896  # 8.50 MiB
MAX_RAYON_SYMBOLS: int = 500
MAX_DEFAULT_KERNEL_SYMBOLS: int = 0
DEFAULT_SYMBOL_TOP_N: int = 15
_READELF_SECTION_RE = re.compile(
    r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\b"
)
_NM_SIZED_RE = re.compile(r"^[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+[A-Za-z]\s+(.+)$")
_NM_UNSIZED_RE = re.compile(r"^[0-9a-fA-F]+\s+[A-Za-z]\s+(.+)$")
_RAYON_SYMBOL_RE = re.compile(r"\brayon(?:_core)?::")
_DEFAULT_KERNEL_SYMBOL_RE = re.compile(
    r"\bfullpos_[a-z0-9_]+::(?:[a-z0-9_]+::)*Default[A-Z][A-Za-z0-9_]*\b"
)
_LLVM_SUFFIX_RE = re.compile(r"\.llvm\.[0-9]+$")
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


def parse_readelf_sections(output: str) -> dict[str, int]:
    """Parse `readelf -SW` output into `{section_name: size_bytes}`."""
    sections: dict[str, int] = {}
    for line in output.splitlines():
        match = _READELF_SECTION_RE.match(line)
        if match:
            sections[match.group(1)] = int(match.group(2), 16)
    return sections


def parse_nm_symbols(output: str) -> list[tuple[int, str]]:
    """Parse `nm -C --defined-only -S` output into `(size_bytes, demangled_name)` pairs."""
    symbols: list[tuple[int, str]] = []
    for line in output.splitlines():
        sized = _NM_SIZED_RE.match(line)
        if sized:
            symbols.append((int(sized.group(1), 16), sized.group(2).strip()))
            continue
        unsized = _NM_UNSIZED_RE.match(line)
        if unsized:
            symbols.append((0, unsized.group(1).strip()))
    return symbols


def symbol_prefix(name: str) -> str:
    """Collapse a demangled Rust/C symbol into a compact crate::module prefix."""
    cleaned = name.strip()
    if cleaned.startswith("<"):
        cleaned = cleaned[1:]
        if " as " in cleaned:
            cleaned = cleaned.split(" as ", 1)[0]
        elif ">" in cleaned:
            cleaned = cleaned.split(">", 1)[0]
    cleaned = cleaned.split("<", 1)[0]
    cleaned = _LLVM_SUFFIX_RE.sub("", cleaned)
    parts = [p for p in cleaned.split("::") if p]
    if len(parts) >= 2:
        return f"{parts[0]}::{parts[1]}"
    return parts[0] if parts else cleaned


def analyze_elf_profile(
    sections: dict[str, int],
    symbols: Sequence[tuple[int, str]],
    *,
    top_n: int = DEFAULT_SYMBOL_TOP_N,
    max_rayon_symbols: int = MAX_RAYON_SYMBOLS,
    max_default_kernel_symbols: int = MAX_DEFAULT_KERNEL_SYMBOLS,
) -> tuple[dict[str, object], list[str]]:
    """Compute ELF section/symbol telemetry and enforce Rayon and Default* kernel caps."""
    errors: list[str] = []
    text_bytes = sections.get(".text", 0)
    eh_frame_bytes = sections.get(".eh_frame", 0)
    total_symbols = len(symbols)
    rayon_symbols = sum(1 for _, name in symbols if _RAYON_SYMBOL_RE.search(name))
    default_kernel_names = [
        name for _, name in symbols if _DEFAULT_KERNEL_SYMBOL_RE.search(name)
    ]
    default_kernel_symbols = len(default_kernel_names)

    if text_bytes <= 0:
        errors.append("ELF profile missing non-empty .text section")
    if total_symbols <= 0:
        errors.append(
            "ELF profile found 0 defined symbols (pass an unstripped .so "
            "built with CARGO_PROFILE_DIST_STRIP=false to avoid vacuous checks)"
        )
    if rayon_symbols > max_rayon_symbols:
        errors.append(
            f"Rayon symbol count exceeds cap: {rayon_symbols} > {max_rayon_symbols}"
        )
    if default_kernel_symbols > max_default_kernel_symbols:
        sample = ", ".join(default_kernel_names[:5])
        errors.append(
            f"Default* kernel symbol count exceeds cap: "
            f"{default_kernel_symbols} > {max_default_kernel_symbols} (sample: {sample})"
        )

    prefix_stats: dict[str, list[int]] = {}
    for size, name in symbols:
        prefix = symbol_prefix(name)
        entry = prefix_stats.get(prefix)
        if entry is None:
            prefix_stats[prefix] = [1, size]
        else:
            entry[0] += 1
            entry[1] += size

    limit = max(top_n, 0)
    top_prefixes = sorted(
        ((prefix, stats[0], stats[1]) for prefix, stats in prefix_stats.items()),
        key=lambda item: (-item[2], -item[1], item[0]),
    )[:limit]
    top_symbols = sorted(
        ((name, size) for size, name in symbols if size > 0),
        key=lambda item: (-item[1], item[0]),
    )[:limit]

    profile: dict[str, object] = {
        "text_bytes": text_bytes,
        "eh_frame_bytes": eh_frame_bytes,
        "total_symbols": total_symbols,
        "rayon_symbols": rayon_symbols,
        "default_kernel_symbols": default_kernel_symbols,
        "max_rayon_symbols": max_rayon_symbols,
        "max_default_kernel_symbols": max_default_kernel_symbols,
        "top_prefixes": top_prefixes,
        "top_symbols": top_symbols,
    }
    return profile, errors


def _format_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MiB"


def format_elf_profile_markdown(
    profile: dict[str, object],
    *,
    label: str,
    wheel_bytes: int | None = None,
    max_wheel_bytes: int | None = None,
) -> str:
    """Render ELF section and symbol-prefix telemetry as concise GFM Markdown."""
    text_bytes = int(str(profile["text_bytes"]))
    eh_frame_bytes = int(str(profile["eh_frame_bytes"]))
    total_symbols = int(str(profile["total_symbols"]))
    rayon_symbols = int(str(profile["rayon_symbols"]))
    default_kernel_symbols = int(str(profile["default_kernel_symbols"]))
    max_rayon = int(str(profile["max_rayon_symbols"]))
    max_default = int(str(profile["max_default_kernel_symbols"]))
    top_prefixes = profile["top_prefixes"]
    top_symbols = profile["top_symbols"]

    lines = [
        f"### ELF Symbol & Size Profile (`{label}`)",
        "",
        "| Metric | Value | Limit |",
        "| --- | ---: | ---: |",
    ]
    if wheel_bytes is not None and max_wheel_bytes is not None:
        lines.append(
            f"| Wheel size | {wheel_bytes:,} B ({_format_mib(wheel_bytes)}) "
            f"| <= {max_wheel_bytes:,} B ({_format_mib(max_wheel_bytes)}) |"
        )
    lines.extend(
        [
            f"| `.text` | {text_bytes:,} B ({_format_mib(text_bytes)}) | - |",
            f"| `.eh_frame` | {eh_frame_bytes:,} B ({_format_mib(eh_frame_bytes)}) | - |",
            f"| Defined symbols (`nm -C`) | {total_symbols:,} | > 0 |",
            f"| Rayon symbols | {rayon_symbols:,} | <= {max_rayon:,} |",
            f"| `Default*` kernel symbols | {default_kernel_symbols:,} | <= {max_default:,} |",
        ]
    )

    if isinstance(top_prefixes, list) and top_prefixes:
        lines.extend(
            [
                "",
                "| Prefix | Symbols | Bytes |",
                "| --- | ---: | ---: |",
            ]
        )
        for prefix, count, size in top_prefixes:
            lines.append(f"| `{prefix}` | {count:,} | {size:,} |")

    if isinstance(top_symbols, list) and top_symbols:
        lines.extend(
            [
                "",
                "| Top Symbol | Bytes |",
                "| --- | ---: |",
            ]
        )
        for name, size in top_symbols:
            compact = name if len(name) <= 96 else name[:93] + "..."
            lines.append(f"| `{compact.replace('|', '&#124;')}` | {size:,} |")

    lines.append("")
    return "\n".join(lines)


def profile_elf_binary(
    so_path: pathlib.Path,
    *,
    top_n: int = DEFAULT_SYMBOL_TOP_N,
    max_rayon_symbols: int = MAX_RAYON_SYMBOLS,
    max_default_kernel_symbols: int = MAX_DEFAULT_KERNEL_SYMBOLS,
) -> tuple[dict[str, object], list[str]]:
    """Inspect an unstripped ELF shared object with `readelf` and `nm` (zero rebuild)."""
    if not so_path.is_file():
        return {}, [f"ELF profile target does not exist: {so_path}"]
    try:
        readelf_proc = subprocess.run(
            ["readelf", "-SW", str(so_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {}, ["`readelf` command not found for --elf-profile"]
    if readelf_proc.returncode != 0:
        return {}, [
            f"`readelf -SW` failed ({readelf_proc.returncode}): "
            f"{readelf_proc.stderr.strip()}"
        ]
    try:
        nm_proc = subprocess.run(
            ["nm", "-C", "--defined-only", "-S", str(so_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {}, ["`nm` command not found for --elf-profile"]
    if nm_proc.returncode != 0:
        return {}, [
            f"`nm -C --defined-only -S` failed ({nm_proc.returncode}): "
            f"{nm_proc.stderr.strip()}"
        ]

    sections = parse_readelf_sections(readelf_proc.stdout)
    symbols = parse_nm_symbols(nm_proc.stdout)
    return analyze_elf_profile(
        sections,
        symbols,
        top_n=top_n,
        max_rayon_symbols=max_rayon_symbols,
        max_default_kernel_symbols=max_default_kernel_symbols,
    )


def _record_digest(data: bytes) -> tuple[str, str]:
    digest = (
        base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    return f"sha256={digest}", str(len(data))


def strip_wheel_shared_objects(
    whl_path: pathlib.Path, *, strip_cmd: str = "strip"
) -> tuple[int, list[str]]:
    """Strip ELF `.so` members inside a wheel and update `dist-info/RECORD` atomically."""
    if not whl_path.is_file():
        return 0, [f"Wheel does not exist: {whl_path}"]
    errors: list[str] = []
    stripped_count = 0
    replaced_data: dict[str, bytes] = {}
    record_name: str | None = None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = pathlib.Path(tmp_dir)
        with zipfile.ZipFile(whl_path, "r") as zf:
            infos = zf.infolist()
            for info in infos:
                pure = pathlib.PurePosixPath(info.filename)
                if (
                    len(pure.parts) == 2
                    and pure.parts[0].endswith(".dist-info")
                    and pure.parts[1] == "RECORD"
                ):
                    record_name = info.filename
                if not info.filename.endswith(".so"):
                    continue
                so_tmp = tmp_root / f"member_{stripped_count}.so"
                so_tmp.write_bytes(zf.read(info.filename))
                try:
                    proc = subprocess.run(
                        [strip_cmd, "--strip-all", str(so_tmp)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                except FileNotFoundError:
                    return 0, [f"`{strip_cmd}` command not found for --strip-wheel"]
                if proc.returncode != 0:
                    return 0, [
                        f"`{strip_cmd} --strip-all` failed on {info.filename} "
                        f"({proc.returncode}): {proc.stderr.strip()}"
                    ]
                replaced_data[info.filename] = so_tmp.read_bytes()
                stripped_count += 1

            if stripped_count == 0:
                return 0, [f"No .so members found to strip in {whl_path.name}"]
            if record_name is None:
                return 0, [f"Missing dist-info/RECORD in {whl_path.name}"]

            raw_record = zf.read(record_name).decode("utf-8")
            out_buf = io.StringIO(newline="")
            writer = csv.writer(out_buf, lineterminator="\n")
            for row in csv.reader(io.StringIO(raw_record)):
                if not row:
                    continue
                member = row[0]
                if member in replaced_data:
                    digest, length = _record_digest(replaced_data[member])
                    writer.writerow([member, digest, length])
                else:
                    writer.writerow(row)
            replaced_data[record_name] = out_buf.getvalue().encode("utf-8")

            fd, tmp_whl_str = tempfile.mkstemp(
                dir=whl_path.parent, prefix=f".{whl_path.name}.", suffix=".tmp"
            )
            os.close(fd)
            tmp_whl = pathlib.Path(tmp_whl_str)
            try:
                with zipfile.ZipFile(tmp_whl, "w") as out_zf:
                    for info in infos:
                        payload = replaced_data.get(info.filename)
                        if payload is None:
                            payload = zf.read(info.filename)
                        new_info = zipfile.ZipInfo(
                            info.filename, date_time=info.date_time
                        )
                        new_info.compress_type = info.compress_type
                        new_info.create_system = info.create_system
                        new_info.external_attr = info.external_attr
                        new_info.internal_attr = info.internal_attr
                        out_zf.writestr(new_info, payload)
                os.chmod(tmp_whl, whl_path.stat().st_mode & 0o777)
            except BaseException:
                tmp_whl.unlink(missing_ok=True)
                raise
        try:
            os.replace(tmp_whl, whl_path)
        except BaseException:
            tmp_whl.unlink(missing_ok=True)
            raise

    return stripped_count, errors


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify FullPos wheel size, typing stubs, source-leak/METADATA "
            "hygiene, optional ELF section/symbol telemetry, and release matrix guards."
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
    parser.add_argument(
        "--elf-profile",
        type=pathlib.Path,
        default=None,
        help="Optional unstripped ELF .so path to inspect with readelf/nm (zero rebuild).",
    )
    parser.add_argument(
        "--summary",
        type=pathlib.Path,
        default=None,
        help="Optional Markdown summary file (e.g. GITHUB_STEP_SUMMARY) to append to.",
    )
    parser.add_argument(
        "--max-rayon-symbols",
        type=int,
        default=MAX_RAYON_SYMBOLS,
        help=f"Maximum allowed Rayon symbols in --elf-profile (default: {MAX_RAYON_SYMBOLS}).",
    )
    parser.add_argument(
        "--max-default-kernel-symbols",
        type=int,
        default=MAX_DEFAULT_KERNEL_SYMBOLS,
        help=(
            "Maximum allowed Default* kernel symbols in --elf-profile "
            f"(default: {MAX_DEFAULT_KERNEL_SYMBOLS})."
        ),
    )
    parser.add_argument(
        "--strip-wheel",
        action="store_true",
        help=(
            "Strip ELF .so members inside each input wheel (updating RECORD) before "
            "size verification while keeping the external --elf-profile .so unstripped."
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_SYMBOL_TOP_N,
        help=f"Number of top symbol prefixes/symbols in summary (default: {DEFAULT_SYMBOL_TOP_N}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success and 1 on verification failure."""
    args = build_parser().parse_args(argv)
    parsed_abis = args.abis.split(",") if args.abis is not None else None
    pre_errors: list[str] = []
    if args.strip_wheel:
        for raw_path in args.paths:
            if raw_path.is_file() and raw_path.name.endswith(".whl"):
                _, strip_errs = strip_wheel_shared_objects(raw_path)
                pre_errors.extend(strip_errs)
            elif raw_path.is_dir():
                for whl_path in sorted(raw_path.glob("*.whl")):
                    _, strip_errs = strip_wheel_shared_objects(whl_path)
                    pre_errors.extend(strip_errs)
    verified, errors = verify_wheels(
        args.paths,
        release=args.release,
        max_bytes=args.max_bytes,
        abis=parsed_abis,
    )
    errors = pre_errors + errors
    for whl, size in verified:
        print(f"Wheel: {whl} ({size} bytes)")

    if args.elf_profile is not None:
        profile, elf_errors = profile_elf_binary(
            args.elf_profile,
            top_n=args.top_n,
            max_rayon_symbols=args.max_rayon_symbols,
            max_default_kernel_symbols=args.max_default_kernel_symbols,
        )
        errors.extend(elf_errors)
        if profile:
            first_whl = verified[0] if verified else None
            label = (
                first_whl[0].name if first_whl is not None else args.elf_profile.name
            )
            md = format_elf_profile_markdown(
                profile,
                label=label,
                wheel_bytes=first_whl[1] if first_whl is not None else None,
                max_wheel_bytes=args.max_bytes if first_whl is not None else None,
            )
            print(md)
            if args.summary is not None:
                with args.summary.open("a", encoding="utf-8") as fh:
                    fh.write(md + "\n")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    mode = "release" if args.release else "single"
    print(f"WHEEL_VERIFY_OK mode={mode} wheels={len(verified)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
