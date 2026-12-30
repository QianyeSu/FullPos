#!/usr/bin/env python3
"""Schema validator and loader for deterministic offline Golden Reference fixtures."""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any

sys.dont_write_bytecode = True

GOLDEN_SCHEMA_VERSION = 1
MAX_GOLDEN_FIXTURE_BYTES = 262_144
REQUIRED_PROVENANCE_KEYS: tuple[str, ...] = (
    "schema_version",
    "upstream_repo",
    "upstream_version",
    "upstream_commit_sha",
    "routine_or_api",
    "compiler_or_env",
    "generated_by",
)


def validate_golden_fixture(payload: Any, label: str) -> list[str]:
    """Return validation error messages for a Golden Reference fixture payload."""
    if not isinstance(payload, dict):
        return [f"golden fixture {label}: top-level JSON must be an object"]

    errors: list[str] = []
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        errors.append(f"golden fixture {label}: missing object 'provenance'")
    else:
        for key in REQUIRED_PROVENANCE_KEYS:
            val = provenance.get(key)
            if key == "schema_version":
                if val != GOLDEN_SCHEMA_VERSION:
                    errors.append(
                        f"golden fixture {label}: provenance.schema_version must be {GOLDEN_SCHEMA_VERSION}, got {val!r}"
                    )
            elif not isinstance(val, str) or not val.strip():
                errors.append(
                    f"golden fixture {label}: provenance.{key} must be a non-empty string"
                )

    cases = payload.get("cases")
    if not isinstance(cases, (dict, list)) or len(cases) == 0:
        errors.append(
            f"golden fixture {label}: 'cases' must be a non-empty dict or list"
        )
    return errors


def load_golden_fixture(path: pathlib.Path) -> dict[str, Any]:
    """Load and validate a Golden Reference JSON fixture."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    errors = validate_golden_fixture(payload, str(path.name))
    if errors:
        raise ValueError("; ".join(errors))
    return payload


def write_golden_fixture(
    out_path: pathlib.Path,
    payload: dict[str, Any],
    *,
    repo_root: pathlib.Path | None = None,
    indent: int | None = None,
) -> int:
    """Validate, atomically write, and size-check a Golden Reference JSON fixture."""
    separators = None if indent is not None else (",", ":")
    raw = json.dumps(payload, indent=indent, separators=separators) + "\n"
    encoded = raw.encode("utf-8")
    if len(encoded) > MAX_GOLDEN_FIXTURE_BYTES:
        raise ValueError(
            f"Fixture {out_path.name} exceeds 256 KiB limit: {len(encoded)} bytes"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_bytes(encoded)
    os.replace(tmp_path, out_path)
    load_golden_fixture(out_path)
    resolved_out = out_path.resolve()
    disp: pathlib.Path = resolved_out
    if repo_root is not None:
        try:
            disp = resolved_out.relative_to(repo_root.resolve())
        except ValueError:
            pass
    print(f"Wrote {disp} ({len(encoded)} bytes)")
    return len(encoded)
