"""Command-line interface for ``fullpos`` and ``python -m fullpos``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

__all__ = ["main", "run_doctor_cli"]


def _print_doctor_report(report: dict[str, Any]) -> None:
    info = report["backend_info"]
    print("FullPos doctor")
    if "fullpos" in info:
        print(f"  fullpos: {info['fullpos']}")
    print(f"  backend: {info['backend']}")
    print(f"  python: {info['python']}")
    print(f"  platform: {info['platform']}")
    print(f"  numpy: {info['numpy']}")
    print(f"  native_module: {info['native_module']}")
    print(f"  native_prefix: {info['native_prefix']}")
    print(f"  native_runtime_platform: {info['native_runtime_platform']}")
    print(f"  native_runtime_dir: {info['native_runtime_dir']}")
    packages = info.get("packages")
    if isinstance(packages, dict) and packages:
        print("  packages:")
        for name, ver in packages.items():
            print(f"    {name}: {ver if ver is not None else 'not installed'}")
    if info.get("external_runtime_libraries"):
        print("  external_runtime_libraries:")
        for name, path in info["external_runtime_libraries"].items():
            print(f"    {name}: {path}")
    print("checks:")
    for check in report["checks"]:
        status = "PASS" if check["ok"] else "FAIL"
        print(f"  [{status}] {check['name']}: {check['detail']}")


def run_doctor_cli(*, json_output: bool = False) -> int:
    """Run ``fullpos.diagnostics.doctor()`` and print a human or JSON report."""
    from .diagnostics import doctor

    report = doctor()
    if json_output:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_doctor_report(report)
    return 0 if report["ok"] else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fullpos",
        description="FullPos command-line utilities.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Check FullPos native backend runtime health.",
        description="Check FullPos native backend runtime health.",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the diagnostic report as formatted JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m fullpos`` and the ``fullpos`` console script."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "doctor":
        return run_doctor_cli(json_output=bool(args.json))
    parser.error(f"Unknown command: {args.command}")
    return 2
