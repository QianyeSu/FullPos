"""Module execution entry point for ``python -m fullpos``."""

from __future__ import annotations

from .cli import main, run_doctor_cli

__all__ = ["main", "run_doctor_cli"]


if __name__ == "__main__":
    raise SystemExit(main())
