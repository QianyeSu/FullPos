from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def inspect(path: Path) -> None:
    import gribx

    index = gribx.GribIndex.open(str(path))
    rows = index.metadata()
    groups: Counter[tuple[object, ...]] = Counter()
    levels: defaultdict[tuple[Any, Any], set[Any]] = defaultdict(set)
    first_pl = None

    for row in rows:
        groups[
            (
                row.get("shortName"),
                row.get("typeOfLevel"),
                row.get("gridType"),
                row.get("packingType"),
            )
        ] += 1
        levels[(row.get("shortName"), row.get("typeOfLevel"))].add(row.get("level"))
        if first_pl is None and row.get("pl") is not None:
            first_pl = np.asarray(row["pl"], dtype=np.int64)

    print(f"path: {path}")
    print(f"messages: {len(rows)}")
    print("groups:")
    for key, value in groups.most_common():
        print(f"  {value}: {key}")
    print("levels:")
    for key, values in sorted(levels.items()):
        values_sorted = sorted(values)
        print(
            f"  {key}: {len(values_sorted)} levels, {values_sorted[:3]} ... {values_sorted[-3:]}"
        )
    if first_pl is not None:
        print("first message pl:")
        print(f"  rows: {first_pl.size}")
        print(f"  points: {int(first_pl.sum())}")
        print(f"  min/max row length: {int(first_pl.min())}/{int(first_pl.max())}")
        print(f"  symmetric: {bool(np.array_equal(first_pl, first_pl[::-1]))}")
        print(f"  first 20: {first_pl[:20].tolist()}")
        print(f"  last 20: {first_pl[-20:].tolist()}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect GRIB messages and reduced-grid pl layout."
    )
    parser.add_argument("path", type=Path, help="Path to the GRIB file to inspect")
    return parser.parse_args()


if __name__ == "__main__":
    inspect(_parse_args().path)
