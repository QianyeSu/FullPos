from __future__ import annotations

from collections.abc import Sequence
import sys

from fullpos.__main__ import main as _cli_main


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    return _cli_main(["doctor", *args])


if __name__ == "__main__":
    raise SystemExit(main())
