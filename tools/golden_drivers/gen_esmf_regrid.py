#!/usr/bin/env python3
"""Generate version-pinned ESMF / xESMF Golden Reference fixtures for FullPos.

Executes genuine ``xesmf.Regridder`` (backed by ``esmpy``) across canonical
global regular lat-lon, regional lat-lon, and curvilinear grid pairs for
``conservative``, ``bilinear``, and ``nearest_s2d`` regridding, 3D Cartesian
vector rotation, and compact 1-based ESMF/SCRIP sparse weight tables.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any

import esmpy
import numpy as np
import scipy
import xarray as xr
import xesmf

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from golden_reference import (  # noqa: E402
    GOLDEN_SCHEMA_VERSION,
    write_golden_fixture,
)

DEFAULT_OUT_PATH = REPO_ROOT / "tests" / "fixtures" / "golden" / "esmf_regrid_v1.json"


def _spherical_rect_areas_sr(
    lat_bounds_deg: np.ndarray, lon_bounds_deg: np.ndarray
) -> np.ndarray:
    """Compute exact spherical cell solid angles [steradians] for regular lat/lon bounds."""
    lat_b_rad = np.deg2rad(np.asarray(lat_bounds_deg, dtype=np.float64))
    lon_b_rad = np.deg2rad(np.asarray(lon_bounds_deg, dtype=np.float64))
    dsin = np.abs(np.diff(np.sin(lat_b_rad)))
    dlon = np.abs(np.diff(lon_b_rad))
    return np.outer(dsin, dlon)


def _extract_sparse_table(
    regridder: xesmf.Regridder,
    *,
    src_shape: tuple[int, int],
    tgt_shape: tuple[int, int],
) -> dict[str, Any]:
    """Extract compact 1-based ESMF/SCRIP sparse weight triplets from xESMF."""
    weights_coo = regridder.weights.data
    row_1 = (np.asarray(weights_coo.coords[0, :], dtype=np.int64) + 1).tolist()
    col_1 = (np.asarray(weights_coo.coords[1, :], dtype=np.int64) + 1).tolist()
    s_vals = np.asarray(weights_coo.data, dtype=np.float64).tolist()
    n_b, n_a = (int(regridder.weights.shape[0]), int(regridder.weights.shape[1]))
    return {
        "n_a": n_a,
        "n_b": n_b,
        "src_grid_dims": [int(src_shape[1]), int(src_shape[0])],
        "dst_grid_dims": [int(tgt_shape[1]), int(tgt_shape[0])],
        "row": row_1,
        "col": col_1,
        "S": s_vals,
    }


def _uv_to_cartesian_3d(
    u: np.ndarray,
    v: np.ndarray,
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat_r = np.deg2rad(lats_deg)
    lon_r = np.deg2rad(lons_deg)
    vx = -u * np.sin(lon_r) - v * np.sin(lat_r) * np.cos(lon_r)
    vy = u * np.cos(lon_r) - v * np.sin(lat_r) * np.sin(lon_r)
    vz = v * np.cos(lat_r)
    return vx, vy, vz


def _cartesian_3d_to_uv(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lat_r = np.deg2rad(lats_deg)
    lon_r = np.deg2rad(lons_deg)
    u = -vx * np.sin(lon_r) + vy * np.cos(lon_r)
    v = (
        -vx * np.sin(lat_r) * np.cos(lon_r)
        - vy * np.sin(lat_r) * np.sin(lon_r)
        + vz * np.cos(lat_r)
    )
    return u, v


def _build_global_ll_case() -> dict[str, Any]:
    lat_s = 90.0 - (np.arange(15, dtype=np.float64) + 0.5) * 12.0
    lon_s = np.arange(30, dtype=np.float64) * 12.0
    lat_s_b = 90.0 - np.arange(16, dtype=np.float64) * 12.0
    lon_s_b = -6.0 + np.arange(31, dtype=np.float64) * 12.0

    lat_t = 90.0 - (np.arange(10, dtype=np.float64) + 0.5) * 18.0
    lon_t = 1.5 + np.arange(20, dtype=np.float64) * 18.0
    lat_t_b = 90.0 - np.arange(11, dtype=np.float64) * 18.0
    lon_t_b = -7.5 + np.arange(21, dtype=np.float64) * 18.0

    la_s, lo_s = np.meshgrid(lat_s, lon_s, indexing="ij")
    la_t, lo_t = np.meshgrid(lat_t, lon_t, indexing="ij")

    f_scalar = (
        280.0
        + 15.0 * np.cos(np.deg2rad(la_s)) * np.cos(np.deg2rad(2.0 * lo_s))
        + 5.0 * np.sin(np.deg2rad(la_s))
    )
    omega = 25.0
    u_geo = -omega * np.sin(np.deg2rad(la_s)) * np.sin(np.deg2rad(lo_s))
    v_geo = -omega * np.cos(np.deg2rad(lo_s))
    vx_s, vy_s, vz_s = _uv_to_cartesian_3d(u_geo, v_geo, la_s, lo_s)

    ds_in = xr.Dataset({"lat": lat_s, "lon": lon_s, "lat_b": lat_s_b, "lon_b": lon_s_b})
    ds_out = xr.Dataset(
        {"lat": lat_t, "lon": lon_t, "lat_b": lat_t_b, "lon_b": lon_t_b}
    )

    rg_cons = xesmf.Regridder(ds_in, ds_out, "conservative", periodic=True)
    rg_bil = xesmf.Regridder(ds_in, ds_out, "bilinear", periodic=True)
    rg_near = xesmf.Regridder(ds_in, ds_out, "nearest_s2d", periodic=True)

    out_cons = np.asarray(rg_cons(f_scalar), dtype=np.float64)
    out_bil = np.asarray(rg_bil(f_scalar), dtype=np.float64)
    out_near = np.asarray(rg_near(f_scalar), dtype=np.float64)

    u_bil, v_bil = _cartesian_3d_to_uv(
        np.asarray(rg_bil(vx_s), dtype=np.float64),
        np.asarray(rg_bil(vy_s), dtype=np.float64),
        np.asarray(rg_bil(vz_s), dtype=np.float64),
        la_t,
        lo_t,
    )

    area_a = _spherical_rect_areas_sr(lat_s_b, lon_s_b)
    area_b = _spherical_rect_areas_sr(lat_t_b, lon_t_b)
    integral_src = float(np.sum(f_scalar * area_a))
    integral_cons = float(np.sum(out_cons * area_b))

    return {
        "source_grid": {
            "kind": "regular_ll",
            "lat_step": 12.0,
            "lon_step": 12.0,
            "lon_start": 0.0,
            "lats_deg": lat_s.tolist(),
            "lons_deg": lon_s.tolist(),
        },
        "target_grid": {
            "kind": "regular_ll",
            "lat_step": 18.0,
            "lon_step": 18.0,
            "lon_start": 1.5,
            "lats_deg": lat_t.tolist(),
            "lons_deg": lon_t.tolist(),
        },
        "src_field": f_scalar.tolist(),
        "src_u": u_geo.tolist(),
        "src_v": v_geo.tolist(),
        "area_a_sr": area_a.ravel().tolist(),
        "area_b_sr": area_b.ravel().tolist(),
        "global_integral_src": integral_src,
        "global_integral_conservative": integral_cons,
        "golden_conservative": out_cons.tolist(),
        "golden_bilinear": out_bil.tolist(),
        "golden_nearest": out_near.tolist(),
        "golden_vector_bilinear_u": u_bil.tolist(),
        "golden_vector_bilinear_v": v_bil.tolist(),
        "esmf_weights": {
            "conservative": _extract_sparse_table(
                rg_cons, src_shape=f_scalar.shape, tgt_shape=out_cons.shape
            ),
            "bilinear": _extract_sparse_table(
                rg_bil, src_shape=f_scalar.shape, tgt_shape=out_bil.shape
            ),
            "nearest_s2d": _extract_sparse_table(
                rg_near, src_shape=f_scalar.shape, tgt_shape=out_near.shape
            ),
        },
    }


def _build_regional_ll_case() -> dict[str, Any]:
    lat_s = np.linspace(12.0, 48.0, 7, dtype=np.float64)
    lon_s = np.linspace(100.0, 148.0, 9, dtype=np.float64)
    lat_s_b = np.linspace(9.0, 51.0, 8, dtype=np.float64)
    lon_s_b = np.linspace(97.0, 151.0, 10, dtype=np.float64)

    lat_t = np.linspace(16.0, 44.0, 5, dtype=np.float64)
    lon_t = np.linspace(106.0, 142.0, 7, dtype=np.float64)
    lat_t_b = np.linspace(12.5, 47.5, 6, dtype=np.float64)
    lon_t_b = np.linspace(103.0, 145.0, 8, dtype=np.float64)

    la_s, lo_s = np.meshgrid(lat_s, lon_s, indexing="ij")
    f_scalar = (
        300.0
        + 10.0 * np.sin(np.deg2rad(3.0 * la_s))
        + 4.0 * np.cos(np.deg2rad(2.0 * lo_s))
    )

    ds_in = xr.Dataset({"lat": lat_s, "lon": lon_s, "lat_b": lat_s_b, "lon_b": lon_s_b})
    ds_out = xr.Dataset(
        {"lat": lat_t, "lon": lon_t, "lat_b": lat_t_b, "lon_b": lon_t_b}
    )

    rg_cons = xesmf.Regridder(ds_in, ds_out, "conservative", periodic=False)
    rg_bil = xesmf.Regridder(ds_in, ds_out, "bilinear", periodic=False)
    rg_near = xesmf.Regridder(ds_in, ds_out, "nearest_s2d", periodic=False)

    out_cons = np.asarray(rg_cons(f_scalar), dtype=np.float64)
    out_bil = np.asarray(rg_bil(f_scalar), dtype=np.float64)
    out_near = np.asarray(rg_near(f_scalar), dtype=np.float64)

    area_a = _spherical_rect_areas_sr(lat_s_b, lon_s_b)
    area_b = _spherical_rect_areas_sr(lat_t_b, lon_t_b)

    return {
        "source_lats_deg": lat_s.tolist(),
        "source_lons_deg": lon_s.tolist(),
        "target_lats_deg": lat_t.tolist(),
        "target_lons_deg": lon_t.tolist(),
        "src_field": f_scalar.tolist(),
        "area_a_sr": area_a.ravel().tolist(),
        "area_b_sr": area_b.ravel().tolist(),
        "golden_conservative": out_cons.tolist(),
        "golden_bilinear": out_bil.tolist(),
        "golden_nearest": out_near.tolist(),
        "esmf_weights": {
            "conservative": _extract_sparse_table(
                rg_cons, src_shape=f_scalar.shape, tgt_shape=out_cons.shape
            ),
        },
    }


def _build_curvilinear_to_ll_case() -> dict[str, Any]:
    j_idx, i_idx = np.meshgrid(
        np.linspace(-1.0, 1.0, 7, dtype=np.float64),
        np.linspace(-1.0, 1.0, 9, dtype=np.float64),
        indexing="ij",
    )
    src_lats = 20.0 * j_idx + 2.0 * (i_idx**2 - 0.5)
    src_lons = 120.0 + 25.0 * i_idx + 2.5 * j_idx * i_idx
    f_scalar = (
        250.0
        + 8.0 * np.cos(np.deg2rad(2.0 * src_lats))
        + 6.0 * np.sin(np.deg2rad(src_lons - 120.0))
    )

    tgt_lats = np.linspace(-14.0, 14.0, 5, dtype=np.float64)
    tgt_lons = np.linspace(102.0, 138.0, 6, dtype=np.float64)

    ds_in = xr.Dataset({"lat": (("y", "x"), src_lats), "lon": (("y", "x"), src_lons)})
    ds_out = xr.Dataset({"lat": tgt_lats, "lon": tgt_lons})

    rg_bil = xesmf.Regridder(ds_in, ds_out, "bilinear", periodic=False)
    rg_near = xesmf.Regridder(ds_in, ds_out, "nearest_s2d", periodic=False)
    out_bil = np.asarray(rg_bil(f_scalar), dtype=np.float64)
    out_near = np.asarray(rg_near(f_scalar), dtype=np.float64)

    return {
        "source_lats_2d_deg": src_lats.tolist(),
        "source_lons_2d_deg": src_lons.tolist(),
        "target_lats_deg": tgt_lats.tolist(),
        "target_lons_deg": tgt_lons.tolist(),
        "src_field": f_scalar.tolist(),
        "golden_bilinear": out_bil.tolist(),
        "golden_nearest": out_near.tolist(),
        "esmf_weights": {
            "bilinear": _extract_sparse_table(
                rg_bil, src_shape=f_scalar.shape, tgt_shape=out_bil.shape
            ),
        },
    }


def _build_ll_to_curvilinear_case() -> dict[str, Any]:
    src_lats = np.linspace(-16.0, 16.0, 6, dtype=np.float64)
    src_lons = np.linspace(98.0, 142.0, 8, dtype=np.float64)
    la_s, lo_s = np.meshgrid(src_lats, src_lons, indexing="ij")
    f_scalar = (
        270.0
        + 9.0 * np.sin(np.deg2rad(2.0 * la_s))
        + 5.0 * np.cos(np.deg2rad(3.0 * (lo_s - 120.0)))
    )

    j_idx, i_idx = np.meshgrid(
        np.linspace(-1.0, 1.0, 5, dtype=np.float64),
        np.linspace(-1.0, 1.0, 6, dtype=np.float64),
        indexing="ij",
    )
    tgt_lats = 10.0 * j_idx + 1.2 * (i_idx**2 - 0.3)
    tgt_lons = 120.0 + 14.0 * i_idx + 1.5 * j_idx * i_idx

    ds_in = xr.Dataset({"lat": src_lats, "lon": src_lons})
    ds_out = xr.Dataset({"lat": (("y", "x"), tgt_lats), "lon": (("y", "x"), tgt_lons)})

    rg_bil = xesmf.Regridder(ds_in, ds_out, "bilinear", periodic=False)
    rg_near = xesmf.Regridder(ds_in, ds_out, "nearest_s2d", periodic=False)
    out_bil = np.asarray(rg_bil(f_scalar), dtype=np.float64)
    out_near = np.asarray(rg_near(f_scalar), dtype=np.float64)

    return {
        "source_lats_deg": src_lats.tolist(),
        "source_lons_deg": src_lons.tolist(),
        "target_lats_2d_deg": tgt_lats.tolist(),
        "target_lons_2d_deg": tgt_lons.tolist(),
        "src_field": f_scalar.tolist(),
        "golden_bilinear": out_bil.tolist(),
        "golden_nearest": out_near.tolist(),
    }


def build_payload() -> dict[str, Any]:
    """Build the complete schema-v1 ESMF/xESMF Golden Reference payload."""
    esmpy_ver = str(esmpy.__version__)
    xesmf_ver = str(xesmf.__version__)
    return {
        "provenance": {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "upstream_repo": "https://github.com/pangeo-data/xESMF",
            "upstream_version": f"xesmf-{xesmf_ver};esmpy-{esmpy_ver}",
            "upstream_commit_sha": f"xesmf-{xesmf_ver}+esmpy-{esmpy_ver}",
            "routine_or_api": (
                "xesmf.Regridder(method='conservative'|'bilinear'|'nearest_s2d') "
                "-> esmpy.Regrid"
            ),
            "compiler_or_env": (
                f"python-{sys.version_info.major}.{sys.version_info.minor}; "
                f"numpy-{np.__version__}; xarray-{xr.__version__}; scipy-{scipy.__version__}"
            ),
            "generated_by": "tools/golden_drivers/gen_esmf_regrid.py",
        },
        "cases": {
            "global_ll12_to_ll18": _build_global_ll_case(),
            "regional_ll_subgrid": _build_regional_ll_case(),
            "curvilinear_to_ll": _build_curvilinear_to_ll_case(),
            "ll_to_curvilinear": _build_ll_to_curvilinear_case(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate ESMF/xESMF Golden Reference fixture JSON."
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=DEFAULT_OUT_PATH,
        help=f"Output fixture path (default: {DEFAULT_OUT_PATH})",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=None,
        help="Optional JSON indentation (omit for compact <= 256 KiB output)",
    )
    args = parser.parse_args(argv)
    payload = build_payload()
    write_golden_fixture(args.out, payload, repo_root=REPO_ROOT, indent=args.indent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
