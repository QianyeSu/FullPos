#!/usr/bin/env python3
"""Read-only live code-topology explorer across Python, PyO3, Rust crates, and tests."""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import sys
from typing import Any

sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUST_PUB_RE = re.compile(
    r"^\s*pub\s+(?:const\s+fn|async\s+fn|fn|struct|enum|trait|type)\s+([A-Za-z0-9_]+)"
)
PYO3_DEF_RE = re.compile(r"#\[(?:pyfunction|pyclass|pymethods)\b")


def _rel(path: pathlib.Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _parse_workspace_dag() -> dict[str, list[str]]:
    """Parse Cargo workspace crate dependency edges without requiring tomllib (Python 3.10+)."""
    dag: dict[str, list[str]] = {}
    for cargo in sorted((ROOT / "rust").glob("*/Cargo.toml")):
        name, deps, section = cargo.parent.name, [], ""
        for raw in cargo.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line.startswith("["):
                section = line
            elif section == "[package]" and (
                m := re.match(r'^name\s*=\s*"([^"]+)"', line)
            ):
                name = m.group(1)
            elif section in {"[dependencies]", "[build-dependencies]"} and (
                m := re.match(r"^(fullpos-[a-z0-9_-]+)(?:\.[a-z0-9_-]+)?\s*=", line)
            ):
                deps.append(m.group(1))
        dag[name] = sorted(set(deps))
    return dag


def _parse_lazy_exports() -> tuple[dict[str, tuple[str, str]], list[str]]:
    """Extract `_OBJECT_EXPORTS` and `_LAZY_SUBMODULES` from `src/fullpos/__init__.py` via AST."""
    tree = ast.parse((ROOT / "src/fullpos/__init__.py").read_text(encoding="utf-8"))
    exports: dict[str, tuple[str, str]] = {}
    submods: list[str] = []
    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        if not targets or not isinstance(targets[0], ast.Name):
            continue
        val_node = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
        if val_node is None:
            continue
        if targets[0].id == "_OBJECT_EXPORTS" and isinstance(val_node, ast.Dict):
            for k, v in zip(val_node.keys, val_node.values, strict=False):
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(v, ast.Tuple)
                    and len(v.elts) == 2
                ):
                    mod, attr = (e.value for e in v.elts if isinstance(e, ast.Constant))
                    exports[str(k.value)] = (str(mod), str(attr))
        elif targets[0].id == "_LAZY_SUBMODULES":
            submods.extend(
                e.value
                for e in ast.walk(val_node)
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            )
    return exports, sorted(set(submods))


def _python_packages() -> dict[str, list[str]]:
    pkg_dir = ROOT / "src/fullpos"
    out = {"top_level": sorted(_rel(p) for p in pkg_dir.glob("*.py"))}
    for sub in sorted(
        p for p in pkg_dir.iterdir() if p.is_dir() and not p.name.startswith("__")
    ):
        out[sub.name] = sorted(_rel(p) for p in sub.glob("*.py"))
    return out


def _collect_module(needle: str) -> dict[str, Any]:
    q = needle.lower()
    rust_crates: dict[str, list[dict[str, Any]]] = {}
    for rs in sorted((ROOT / "rust").glob("fullpos-*/src/*.rs")):
        crate = rs.parents[1].name
        if crate != "fullpos-py" and (q in crate.lower() or q in rs.stem.lower()):
            items = [
                m.group(1)
                for ln in rs.read_text(encoding="utf-8").splitlines()
                if (m := RUST_PUB_RE.match(ln))
            ]
            rust_crates.setdefault(crate, []).append(
                {"file": _rel(rs), "pub_items": items}
            )

    pyo3_mods: list[dict[str, Any]] = []
    for rs in sorted((ROOT / "rust/fullpos-py/src").glob("*.rs")):
        text = rs.read_text(encoding="utf-8")
        if q in rs.stem.lower() or q in text.lower()[:1200]:
            lines = text.splitlines()
            syms = [
                m.group(1)
                for i, ln in enumerate(lines)
                if (
                    m := re.match(
                        r"^\s*(?:pub\s+)?(?:fn|struct|enum)\s+([A-Za-z0-9_]+)", ln
                    )
                )
                and any(PYO3_DEF_RE.search(lines[j]) for j in range(max(0, i - 3), i))
            ]
            pyo3_mods.append({"file": _rel(rs), "pyo3_items": syms})

    py_mods: list[dict[str, Any]] = []
    for py in sorted((ROOT / "src/fullpos").rglob("*.py")):
        rel = _rel(py)
        if q not in rel.lower():
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        defs = [
            n.name
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef))
            and not n.name.startswith("_")
        ]
        imps = sorted(
            {
                "." * n.level + n.module
                for n in tree.body
                if isinstance(n, ast.ImportFrom) and n.module and n.level > 0
            }
        )
        py_mods.append({"file": rel, "public_defs": defs, "relative_imports": imps})

    tests = sorted(
        _rel(p)
        for p in [
            *((ROOT / "tests").glob("*.py")),
            *((ROOT / "rust").glob("*/tests/*.rs")),
        ]
        if q in p.name.lower()
    )
    return {
        "query": needle,
        "rust_crates": rust_crates,
        "pyo3_modules": pyo3_mods,
        "python_modules": py_mods,
        "tests": tests,
    }


def _collect_symbol(symbol: str) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "python": [],
        "stub": [],
        "pyo3": [],
        "rust": [],
        "tests": [],
    }
    def_re = re.compile(
        rf"\b(?:def|class|fn|struct|enum|trait|type)\s+{re.escape(symbol)}\b"
    )
    ref_re = re.compile(rf"\b{re.escape(symbol)}\b")
    targets = [
        ("python", sorted((ROOT / "src/fullpos").rglob("*.py"))),
        ("stub", [ROOT / "src/fullpos/_fullpos_rs.pyi"]),
        ("pyo3", sorted((ROOT / "rust/fullpos-py/src").glob("*.rs"))),
        ("rust", sorted((ROOT / "rust").glob("fullpos-*/src/*.rs"))),
        (
            "tests",
            [
                *sorted((ROOT / "tests").glob("*.py")),
                *sorted((ROOT / "rust").glob("*/tests/*.rs")),
            ],
        ),
    ]
    for bucket, paths in targets:
        for path in paths:
            if not path.exists() or (
                bucket == "rust" and _rel(path).startswith("rust/fullpos-py/")
            ):
                continue
            rel = _rel(path)
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1
            ):
                if def_re.search(line) or (
                    bucket in {"python", "pyo3", "tests"} and ref_re.search(line)
                ):
                    buckets[bucket].append(
                        {
                            "file": rel,
                            "line": lineno,
                            "kind": "def" if def_re.search(line) else "ref",
                            "text": line.strip(),
                        }
                    )
                    if len(buckets[bucket]) >= 40:
                        break
    return {"symbol": symbol, "matches": buckets}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect FullPos cross-layer code topology (read-only)."
    )
    parser.add_argument(
        "--module", help="Substring filter for crates, PyO3/Python modules, and tests."
    )
    parser.add_argument(
        "--symbol", help="Locate definitions & cross-layer wiring for an exact symbol."
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON."
    )
    args = parser.parse_args()

    if args.symbol:
        payload = _collect_symbol(args.symbol)
    elif args.module:
        payload = _collect_module(args.module)
    else:
        dag = _parse_workspace_dag()
        exports, submods = _parse_lazy_exports()
        payload = {
            "workspace_dag": dag,
            "python_packages": _python_packages(),
            "lazy_object_count": len(exports),
            "lazy_submodules": submods,
        }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    if args.symbol:
        print(f"Symbol cross-layer map: {payload['symbol']}")
        for layer, hits in payload["matches"].items():
            if hits:
                print(f"  [{layer}]")
                for h in hits[:15]:
                    print(f"    {h['file']}:{h['line']} ({h['kind']}): {h['text']}")
    elif args.module:
        print(f"Module filter: {payload['query']}")
        for crate, entries in payload["rust_crates"].items():
            for e in entries:
                print(
                    f"  [rust:{crate}] {e['file']} ({len(e['pub_items'])} pub items: {', '.join(e['pub_items'][:8])})"
                )
        for e in payload["pyo3_modules"]:
            print(f"  [pyo3] {e['file']} ({', '.join(e['pyo3_items'][:8])})")
        for e in payload["python_modules"]:
            print(
                f"  [python] {e['file']} (defs={len(e['public_defs'])}, imports={', '.join(e['relative_imports'])})"
            )
        if payload["tests"]:
            print(f"  [tests] {', '.join(payload['tests'])}")
    else:
        print("FullPos Rust Workspace Dependency DAG:")
        for crate, deps in payload["workspace_dag"].items():
            print(f"  {crate} -> {', '.join(deps) if deps else '(leaf crate)'}")
        print("\nPython Package Structure (src/fullpos/):")
        for group, files in payload["python_packages"].items():
            print(f"  {group}: {len(files)} file(s)")
        print(
            f"\nPEP 562 Lazy Exports: {payload['lazy_object_count']} objects across {len(payload['lazy_submodules'])} lazy submodules"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
