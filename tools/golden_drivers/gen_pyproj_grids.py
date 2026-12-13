#!/usr/bin/env python3
"""Generate version-pinned pyproj Golden Reference fixtures for FullPos projected grids."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pyproj

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from golden_reference import GOLDEN_SCHEMA_VERSION, load_golden_fixture  # noqa: E402

ECMWF_RADIUS_M = 6_371_229.0
OUT_PATH = REPO_ROOT / "tests" / "fixtures" / "golden" / "pyproj_grids_v1.json"


def _wrap_0_360(lons: np.ndarray) -> np.ndarray:
    wrapped = np.where(np.isfinite(lons), np.mod(lons, 360.0), np.nan)
    wrapped = np.where(np.abs(wrapped - 360.0) < 1.0e-12, 0.0, wrapped)
    return wrapped


def _build_laea_case(
    name: str,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    lat0: float,
    lon0: float,
    a: float,
    b: float,
    earth_radius: float,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
) -> dict[str, Any]:
    x0 = -0.5 * (nx - 1) * dx
    y0 = -0.5 * (ny - 1) * dy
    xv = x0 + np.arange(nx, dtype=np.float64) * dx
    yv = y0 + np.arange(ny, dtype=np.float64) * dy
    xx, yy = np.meshgrid(xv, yv)

    src_crs = pyproj.CRS.from_proj4(
        f"+proj=laea +lat_0={lat0} +lon_0={lon0} +x_0=0 +y_0=0 +a={a} +b={b} +units=m +no_defs"
    )
    geog_crs = pyproj.CRS.from_proj4(f"+proj=longlat +a={a} +b={b} +no_defs")
    tr = pyproj.Transformer.from_crs(src_crs, geog_crs, always_xy=True)
    lons, lats = tr.transform(xx, yy)
    lons = _wrap_0_360(np.asarray(lons, dtype=np.float64))
    lats = np.asarray(lats, dtype=np.float64)

    params: dict[str, Any] = {
        "nx": nx,
        "ny": ny,
        "dx": dx,
        "dy": dy,
        "lat0": lat0,
        "lon0": lon0,
        "earth_radius": earth_radius,
    }
    if semi_major_axis is not None and semi_minor_axis is not None:
        params["semi_major_axis"] = semi_major_axis
        params["semi_minor_axis"] = semi_minor_axis

    return {
        "name": name,
        "grid_fn": "laea_grid",
        "params": params,
        "expected_lats_deg": np.round(lats, 11).tolist(),
        "expected_lons_deg": np.round(lons, 11).tolist(),
    }


def _build_space_view_case(
    name: str,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    sat_lon: float,
    sat_lat: float,
    altitude: float,
    sweep_axis: str,
    earth_radius: float,
) -> dict[str, Any]:
    x0 = -0.5 * (nx - 1) * dx
    y0 = -0.5 * (ny - 1) * dy
    xv_rad = x0 + np.arange(nx, dtype=np.float64) * dx
    yv_rad = y0 + np.arange(ny, dtype=np.float64) * dy
    xx_m, yy_m = np.meshgrid(xv_rad * altitude, yv_rad * altitude)

    src_crs = pyproj.CRS.from_proj4(
        f"+proj=geos +h={altitude} +lon_0={sat_lon} +sweep={sweep_axis} "
        f"+a={earth_radius} +b={earth_radius} +units=m +no_defs"
    )
    geog_crs = pyproj.CRS.from_proj4(
        f"+proj=longlat +a={earth_radius} +b={earth_radius} +no_defs"
    )
    tr = pyproj.Transformer.from_crs(src_crs, geog_crs, always_xy=True)
    lons, lats = tr.transform(xx_m, yy_m)
    lons_arr = np.asarray(lons, dtype=np.float64)
    lats_arr = np.asarray(lats, dtype=np.float64)
    mask = np.isfinite(lons_arr) & np.isfinite(lats_arr)
    lons_arr = _wrap_0_360(lons_arr)

    return {
        "name": name,
        "grid_fn": "space_view_grid",
        "params": {
            "nx": nx,
            "ny": ny,
            "dx": dx,
            "dy": dy,
            "sat_lon": sat_lon,
            "sat_lat": sat_lat,
            "altitude": altitude,
            "sweep_axis": sweep_axis,
            "earth_radius": earth_radius,
        },
        "expected_disk_mask": mask.tolist(),
        "expected_lats_deg": [
            [None if not np.isfinite(v) else round(float(v), 10) for v in row]
            for row in lats_arr
        ],
        "expected_lons_deg": [
            [None if not np.isfinite(v) else round(float(v), 10) for v in row]
            for row in lons_arr
        ],
    }


def main() -> int:
    payload: dict[str, Any] = {
        "provenance": {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "upstream_repo": "https://github.com/pyproj4/pyproj",
            "upstream_version": str(pyproj.__version__),
            "upstream_commit_sha": f"proj-{pyproj.proj_version_str}",
            "routine_or_api": "pyproj.CRS(+proj=laea,+proj=geos) -> pyproj.Transformer.transform(always_xy=True)",
            "compiler_or_env": f"python-{sys.version_info.major}.{sys.version_info.minor}; numpy-{np.__version__}",
            "generated_by": "tools/golden_drivers/gen_pyproj_grids.py",
        },
        "cases": [
            _build_laea_case(
                "laea_europe_sphere",
                nx=5,
                ny=4,
                dx=250_000.0,
                dy=250_000.0,
                lat0=50.0,
                lon0=10.0,
                a=ECMWF_RADIUS_M,
                b=ECMWF_RADIUS_M,
                earth_radius=ECMWF_RADIUS_M,
            ),
            _build_laea_case(
                "laea_wgs84_ellipsoid",
                nx=5,
                ny=4,
                dx=200_000.0,
                dy=200_000.0,
                lat0=35.0,
                lon0=-95.0,
                a=6_378_137.0,
                b=6_356_752.314245179,
                earth_radius=ECMWF_RADIUS_M,
                semi_major_axis=6_378_137.0,
                semi_minor_axis=6_356_752.314245179,
            ),
            _build_space_view_case(
                "space_view_meteosat_sweep_y",
                nx=7,
                ny=7,
                dx=0.04,
                dy=0.04,
                sat_lon=0.0,
                sat_lat=0.0,
                altitude=35_785_831.0,
                sweep_axis="y",
                earth_radius=ECMWF_RADIUS_M,
            ),
            _build_space_view_case(
                "space_view_goes_sweep_x",
                nx=7,
                ny=7,
                dx=0.04,
                dy=0.04,
                sat_lon=-75.0,
                sat_lat=0.0,
                altitude=35_786_023.0,
                sweep_axis="x",
                earth_radius=ECMWF_RADIUS_M,
            ),
        ],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    load_golden_fixture(OUT_PATH)
    print(f"WROTE_GOLDEN_FIXTURE {OUT_PATH.relative_to(REPO_ROOT)} ({OUT_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
