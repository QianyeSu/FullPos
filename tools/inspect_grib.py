from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import gribx
import numpy as np


DEFAULT_PATH = Path(
    r"L:\ERA5_test\era5_reanalysis_model_level_20250102_packing_CCSDS_O320.grib2"
)


def inspect(path: Path = DEFAULT_PATH) -> None:
    index = gribx.GribIndex.open(str(path))
    rows = index.metadata()
    groups: Counter[tuple[object, ...]] = Counter()
    levels: defaultdict[tuple[object, object], set[object]] = defaultdict(set)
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
        print(f"  {key}: {len(values_sorted)} levels, {values_sorted[:3]} ... {values_sorted[-3:]}")
    if first_pl is not None:
        print("first message pl:")
        print(f"  rows: {first_pl.size}")
        print(f"  points: {int(first_pl.sum())}")
        print(f"  min/max row length: {int(first_pl.min())}/{int(first_pl.max())}")
        print(f"  symmetric: {bool(np.array_equal(first_pl, first_pl[::-1]))}")
        print(f"  first 20: {first_pl[:20].tolist()}")
        print(f"  last 20: {first_pl[-20:].tolist()}")


if __name__ == "__main__":
    inspect()
