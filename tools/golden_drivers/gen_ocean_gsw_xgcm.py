#!/usr/bin/env python3
"""Generate version-pinned gsw (TEOS-10) and xgcm (Arakawa-C) Golden Reference fixtures.

Uses official ``gsw`` (TEOS-10 Gibbs SeaWater) and ``xgcm`` (general circulation
model staggered-grid operators) to emit a compact, desensitized schema-v1 JSON
fixture for offline CI parity gates.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any

import gsw
import numpy as np
import xarray as xr
import xgcm

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from golden_reference import (  # noqa: E402
    GOLDEN_SCHEMA_VERSION,
    write_golden_fixture,
)

ECMWF_RADIUS_M = 6_371_229.0
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "golden"


def _build_gsw_eos_cases() -> dict[str, Any]:
    """Build canonical TEOS-10 ocean water-mass profiles using official ``gsw``."""
    raw_profiles: dict[str, dict[str, Any]] = {
        "polar_weddell": {
            "description": "Cold polar Southern Ocean cast near freezing point",
            "lon": 0.0,
            "lat": -70.0,
            "p_dbar": [10.0, 50.0, 150.0, 400.0, 800.0, 1500.0, 2500.0, 3500.0],
            "sp_psu": [33.80, 34.05, 34.35, 34.58, 34.67, 34.68, 34.67, 34.66],
            "t_insitu_c": [-1.80, -1.65, -0.80, 0.45, 0.55, 0.30, -0.10, -0.35],
        },
        "subtropical_gyre": {
            "description": "Stratified subtropical North Pacific gyre cast with intermediate S-min",
            "lon": -150.0,
            "lat": 26.0,
            "p_dbar": [5.0, 25.0, 75.0, 150.0, 350.0, 800.0, 1600.0, 3000.0],
            "sp_psu": [35.35, 35.30, 35.10, 34.75, 34.25, 34.38, 34.58, 34.68],
            "t_insitu_c": [25.50, 24.80, 20.60, 15.80, 10.20, 4.90, 2.65, 1.65],
        },
        "deep_abyssal": {
            "description": "Deep abyssal South Pacific cast exercising sigma2/sigma4 compressibility",
            "lon": 170.0,
            "lat": -45.0,
            "p_dbar": [500.0, 1000.0, 1800.0, 2600.0, 3400.0, 4200.0, 4900.0, 5500.0],
            "sp_psu": [34.42, 34.50, 34.65, 34.72, 34.71, 34.70, 34.69, 34.69],
            "t_insitu_c": [4.20, 3.10, 2.25, 1.75, 1.40, 1.15, 1.02, 0.96],
        },
        "brackish_estuary": {
            "description": "Brackish coastal/estuarine low-salinity profile",
            "lon": 19.5,
            "lat": 58.5,
            "p_dbar": [2.0, 8.0, 15.0, 25.0, 40.0, 60.0, 90.0, 120.0],
            "sp_psu": [6.50, 6.80, 7.40, 8.60, 10.20, 11.80, 12.90, 13.50],
            "t_insitu_c": [14.50, 13.80, 11.50, 8.20, 5.60, 4.90, 4.70, 4.55],
        },
    }

    profiles: dict[str, Any] = {}
    for name, spec in raw_profiles.items():
        p = np.asarray(spec["p_dbar"], dtype=np.float64)
        sp = np.asarray(spec["sp_psu"], dtype=np.float64)
        t_in = np.asarray(spec["t_insitu_c"], dtype=np.float64)
        lon = float(spec["lon"])
        lat = float(spec["lat"])

        sa = gsw.SA_from_SP(sp, p, lon, lat)
        ct = gsw.CT_from_t(sa, t_in, p)
        pt0 = gsw.pt0_from_t(sa, t_in, p)
        sigma0 = gsw.sigma0(sa, ct)
        sigma2 = gsw.sigma2(sa, ct)
        sigma4 = gsw.sigma4(sa, ct)
        rho = gsw.rho(sa, ct, p)

        profiles[name] = {
            "description": spec["description"],
            "lon": lon,
            "lat": lat,
            "p_dbar": p.tolist(),
            "sp_psu": sp.tolist(),
            "t_insitu_c": t_in.tolist(),
            "sa_g_kg": sa.tolist(),
            "ct_degc": ct.tolist(),
            "pt0_degc": pt0.tolist(),
            "gsw_sigma0": sigma0.tolist(),
            "gsw_sigma2": sigma2.tolist(),
            "gsw_sigma4": sigma4.tolist(),
            "gsw_rho": rho.tolist(),
        }

    # Vertical & isopycnal remapping reference derived from the subtropical cast
    sub = profiles["subtropical_gyre"]
    return {
        "profiles": profiles,
        "vertical_remapping_profile": {
            "source_profile": "subtropical_gyre",
            "depth_m": [5.0, 25.0, 75.0, 150.0, 350.0, 800.0, 1600.0, 3000.0],
            "edges_m": [0.0, 15.0, 50.0, 110.0, 250.0, 550.0, 1200.0, 2200.0, 3500.0],
            "target_depths_m": [15.0, 50.0, 120.0, 250.0, 600.0, 1200.0, 2400.0],
            "target_edges_m": [0.0, 50.0, 200.0, 700.0, 2200.0],
            "bathymetry_m": 2200.0,
            "target_sigma0": [24.0, 25.0, 26.2, 27.0, 27.5],
            "target_sigma2": [33.0, 35.0, 36.4, 36.9],
            "sa_g_kg": sub["sa_g_kg"],
            "ct_degc": sub["ct_degc"],
            "gsw_sigma0": sub["gsw_sigma0"],
            "gsw_sigma2": sub["gsw_sigma2"],
        },
    }


def _unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat_r = np.deg2rad(lat_deg)
    lon_r = np.deg2rad(lon_deg)
    return np.stack(
        [
            np.cos(lat_r) * np.cos(lon_r),
            np.cos(lat_r) * np.sin(lon_r),
            np.sin(lat_r),
        ],
        axis=-1,
    )


def _spherical_cgrid_geometry(
    t_lat_1d: np.ndarray,
    t_lon_1d: np.ndarray,
    tmask: np.ndarray,
    *,
    periodic_x: bool,
) -> dict[str, Any]:
    """Build exact spherical Arakawa-C coordinates, scale factors, and masks."""
    ny, nx = t_lat_1d.size, t_lon_1d.size
    dlat_deg = float(t_lat_1d[1] - t_lat_1d[0])
    dlon_deg = float(t_lon_1d[1] - t_lon_1d[0])
    dlat_r = np.deg2rad(dlat_deg)
    dlon_r = np.deg2rad(dlon_deg)

    t_lat, t_lon = np.meshgrid(t_lat_1d, t_lon_1d, indexing="ij")
    u_lat, u_lon = np.meshgrid(t_lat_1d, t_lon_1d + 0.5 * dlon_deg, indexing="ij")
    v_lat, v_lon = np.meshgrid(t_lat_1d + 0.5 * dlat_deg, t_lon_1d, indexing="ij")
    f_lat, f_lon = np.meshgrid(
        t_lat_1d + 0.5 * dlat_deg, t_lon_1d + 0.5 * dlon_deg, indexing="ij"
    )

    e1t = ECMWF_RADIUS_M * np.cos(np.deg2rad(t_lat)) * dlon_r
    e2t = np.full((ny, nx), ECMWF_RADIUS_M * dlat_r, dtype=np.float64)
    e1u = ECMWF_RADIUS_M * np.cos(np.deg2rad(u_lat)) * dlon_r
    e2u = np.full((ny, nx), ECMWF_RADIUS_M * dlat_r, dtype=np.float64)
    e1v = ECMWF_RADIUS_M * np.cos(np.deg2rad(v_lat)) * dlon_r
    e2v = np.full((ny, nx), ECMWF_RADIUS_M * dlat_r, dtype=np.float64)
    e1f = ECMWF_RADIUS_M * np.cos(np.deg2rad(f_lat)) * dlon_r
    e2f = np.full((ny, nx), ECMWF_RADIUS_M * dlat_r, dtype=np.float64)

    umask = np.zeros((ny, nx), dtype=bool)
    vmask = np.zeros((ny, nx), dtype=bool)
    fmask = np.zeros((ny, nx), dtype=bool)
    for j in range(ny):
        for i in range(nx):
            if i + 1 < nx or periodic_x:
                umask[j, i] = bool(tmask[j, i] and tmask[j, (i + 1) % nx])
            if j + 1 < ny:
                vmask[j, i] = bool(tmask[j, i] and tmask[j + 1, i])
    for j in range(ny - 1):
        for i in range(nx):
            if i + 1 < nx or periodic_x:
                ir = (i + 1) % nx
                fmask[j, i] = bool(
                    umask[j, i] and umask[j + 1, i] and vmask[j, i] and vmask[j, ir]
                )

    return {
        "ny": ny,
        "nx": nx,
        "periodic_x": periodic_x,
        "t_lat": t_lat,
        "t_lon": t_lon,
        "u_lat": u_lat,
        "u_lon": u_lon,
        "v_lat": v_lat,
        "v_lon": v_lon,
        "f_lat": f_lat,
        "f_lon": f_lon,
        "e1t": e1t,
        "e2t": e2t,
        "e1u": e1u,
        "e2u": e2u,
        "e1v": e1v,
        "e2v": e2v,
        "e1f": e1f,
        "e2f": e2f,
        "tmask": tmask,
        "umask": umask,
        "vmask": vmask,
        "fmask": fmask,
    }


def _evaluate_xgcm_ops(
    geom: dict[str, Any],
    u_2d: np.ndarray,
    v_2d: np.ndarray,
    *,
    e3t_3d: np.ndarray | None = None,
    e3u_3d: np.ndarray | None = None,
    e3v_3d: np.ndarray | None = None,
    u_3d: np.ndarray | None = None,
    v_3d: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute staggered divergence, vorticity, and C->A interpolations via ``xgcm.Grid``."""
    ny, nx = geom["ny"], geom["nx"]
    padding: dict[str, str] = {
        "X": "periodic" if geom["periodic_x"] else "fill",
        "Y": "fill",
    }
    fill_value: dict[str, float] = {"Y": 0.0}
    if not geom["periodic_x"]:
        fill_value["X"] = 0.0

    data_vars: dict[str, Any] = {
        "u": (("y_c", "x_g"), u_2d),
        "v": (("y_g", "x_c"), v_2d),
        "e1t": (("y_c", "x_c"), geom["e1t"]),
        "e2t": (("y_c", "x_c"), geom["e2t"]),
        "e1u": (("y_c", "x_g"), geom["e1u"]),
        "e2u": (("y_c", "x_g"), geom["e2u"]),
        "e1v": (("y_g", "x_c"), geom["e1v"]),
        "e2v": (("y_g", "x_c"), geom["e2v"]),
        "e1f": (("y_g", "x_g"), geom["e1f"]),
        "e2f": (("y_g", "x_g"), geom["e2f"]),
    }
    coords: dict[str, Any] = {
        "x_c": np.arange(nx, dtype=np.float64),
        "x_g": np.arange(nx, dtype=np.float64) + 0.5,
        "y_c": np.arange(ny, dtype=np.float64),
        "y_g": np.arange(ny, dtype=np.float64) + 0.5,
    }
    if e3t_3d is not None and e3u_3d is not None and e3v_3d is not None:
        nz = e3t_3d.shape[0]
        coords["z"] = np.arange(nz, dtype=np.float64)
        data_vars["u3"] = (("z", "y_c", "x_g"), u_3d)
        data_vars["v3"] = (("z", "y_g", "x_c"), v_3d)
        data_vars["e3t"] = (("z", "y_c", "x_c"), e3t_3d)
        data_vars["e3u"] = (("z", "y_c", "x_g"), e3u_3d)
        data_vars["e3v"] = (("z", "y_g", "x_c"), e3v_3d)

    ds = xr.Dataset(data_vars, coords=coords)
    grid = xgcm.Grid(
        ds,
        coords={
            "X": {"center": "x_c", "right": "x_g"},
            "Y": {"center": "y_c", "right": "y_g"},
        },
        padding=padding,
        fill_value=fill_value,
        autoparse_metadata=False,
    )

    div_2d = (
        grid.diff(ds["u"] * ds["e2u"], "X") + grid.diff(ds["v"] * ds["e1v"], "Y")
    ) / (ds["e1t"] * ds["e2t"])
    vort_2d = (
        grid.diff(ds["v"] * ds["e2v"], "X") - grid.diff(ds["u"] * ds["e1u"], "Y")
    ) / (ds["e1f"] * ds["e2f"])
    u_a_arith = grid.interp(ds["u"], "X")
    v_a_arith = grid.interp(ds["v"], "Y")
    u_a_flux = grid.interp(ds["u"] * ds["e2u"], "X") / grid.interp(ds["e2u"], "X")
    v_a_flux = grid.interp(ds["v"] * ds["e1v"], "Y") / grid.interp(ds["e1v"], "Y")

    out: dict[str, Any] = {
        "div_2d": div_2d.values.tolist(),
        "vort_2d": vort_2d.values.tolist(),
        "u_a_arith": u_a_arith.values.tolist(),
        "v_a_arith": v_a_arith.values.tolist(),
        "u_a_flux": u_a_flux.values.tolist(),
        "v_a_flux": v_a_flux.values.tolist(),
    }
    if "u3" in ds:
        div_3d = (
            grid.diff(ds["u3"] * ds["e2u"] * ds["e3u"], "X")
            + grid.diff(ds["v3"] * ds["e1v"] * ds["e3v"], "Y")
        ) / (ds["e1t"] * ds["e2t"] * ds["e3t"])
        u_a_flux_3d = grid.interp(ds["u3"] * ds["e2u"] * ds["e3u"], "X") / grid.interp(
            ds["e2u"] * ds["e3u"], "X"
        )
        v_a_flux_3d = grid.interp(ds["v3"] * ds["e1v"] * ds["e3v"], "Y") / grid.interp(
            ds["e1v"] * ds["e3v"], "Y"
        )
        out["div_3d"] = div_3d.values.tolist()
        out["u_a_flux_3d"] = u_a_flux_3d.values.tolist()
        out["v_a_flux_3d"] = v_a_flux_3d.values.tolist()
    return out


def _serialize_geom(geom: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ny": int(geom["ny"]),
        "nx": int(geom["nx"]),
        "periodic_x": bool(geom["periodic_x"]),
        "north_fold": "none",
    }
    for key in (
        "t_lat",
        "t_lon",
        "u_lat",
        "u_lon",
        "v_lat",
        "v_lon",
        "f_lat",
        "f_lon",
        "e1t",
        "e2t",
        "e1u",
        "e2u",
        "e1v",
        "e2v",
        "e1f",
        "e2f",
    ):
        out[key] = geom[key].tolist()
    for key in ("tmask", "umask", "vmask", "fmask"):
        out[key] = geom[key].tolist()
    return out


def _build_xgcm_cgrid_cases() -> dict[str, Any]:
    """Build Arakawa-C golden references from ``xgcm.Grid``."""
    # Case 1: Periodic zonal ocean channel with southern continent & interior island (2D + 3D e3)
    ny1, nx1 = 8, 12
    tmask1 = np.ones((ny1, nx1), dtype=bool)
    tmask1[0, :] = False
    tmask1[3:5, 4:6] = False
    geom1 = _spherical_cgrid_geometry(
        np.linspace(-35.0, 35.0, ny1),
        np.linspace(0.0, 330.0, nx1),
        tmask1,
        periodic_x=True,
    )
    u_lat_r = np.deg2rad(geom1["u_lat"])
    u_lon_r = np.deg2rad(geom1["u_lon"])
    v_lat_r = np.deg2rad(geom1["v_lat"])
    v_lon_r = np.deg2rad(geom1["v_lon"])
    u_2d_1 = np.where(
        geom1["umask"],
        0.7 * np.cos(u_lat_r) * (1.0 + 0.35 * np.sin(2.0 * u_lon_r)),
        0.0,
    )
    v_2d_1 = np.where(
        geom1["vmask"],
        -0.45 * np.sin(2.0 * v_lat_r) * np.cos(v_lon_r + 0.3),
        0.0,
    )

    nz = 2
    t_lat_r = np.deg2rad(geom1["t_lat"])
    t_lon_r = np.deg2rad(geom1["t_lon"])
    e3t_base = 12.0 + 2.5 * np.cos(t_lat_r) * np.sin(t_lon_r)
    e3t_3d = np.stack([e3t_base, 2.0 * e3t_base], axis=0)
    e3u_3d = 0.5 * (e3t_3d + np.roll(e3t_3d, -1, axis=-1))
    e3v_3d = np.where(
        np.arange(ny1)[None, :, None] < ny1 - 1,
        0.5 * (e3t_3d + np.roll(e3t_3d, -1, axis=-2)),
        e3t_3d,
    )
    u_3d_1 = np.stack([u_2d_1, 0.6 * u_2d_1], axis=0)
    v_3d_1 = np.stack([v_2d_1, 0.7 * v_2d_1], axis=0)
    xgcm1 = _evaluate_xgcm_ops(
        geom1,
        u_2d_1,
        v_2d_1,
        e3t_3d=e3t_3d,
        e3u_3d=e3u_3d,
        e3v_3d=e3v_3d,
        u_3d=u_3d_1,
        v_3d=v_3d_1,
    )

    # Case 2: Non-periodic fine 1-degree regional patch (for A->C and non-periodic div/vort/C->A)
    ny2, nx2 = 6, 10
    tmask2 = np.ones((ny2, nx2), dtype=bool)
    tmask2[0, :] = False
    tmask2[:, 0] = False
    geom2 = _spherical_cgrid_geometry(
        np.linspace(-2.5, 2.5, ny2),
        np.linspace(10.0, 19.0, nx2),
        tmask2,
        periodic_x=False,
    )
    u2_lat_r = np.deg2rad(geom2["u_lat"])
    u2_lon_r = np.deg2rad(geom2["u_lon"])
    v2_lat_r = np.deg2rad(geom2["v_lat"])
    v2_lon_r = np.deg2rad(geom2["v_lon"])
    u_2d_2 = np.where(
        geom2["umask"],
        0.8 * np.cos(4.0 * u2_lat_r) + 0.25 * np.sin(8.0 * u2_lon_r),
        0.0,
    )
    v_2d_2 = np.where(
        geom2["vmask"],
        -0.5 * np.sin(6.0 * v2_lat_r) * np.cos(6.0 * v2_lon_r),
        0.0,
    )
    xgcm2 = _evaluate_xgcm_ops(geom2, u_2d_2, v_2d_2)

    # A -> C golden reference via xgcm.Grid.interp (planar component + 3D Cartesian projection)
    t2_lat_r = np.deg2rad(geom2["t_lat"])
    t2_lon_r = np.deg2rad(geom2["t_lon"])
    ua_in = np.where(
        geom2["tmask"],
        np.cos(t2_lat_r) * (1.0 + 0.2 * np.sin(10.0 * t2_lon_r)),
        0.0,
    )
    va_in = np.where(
        geom2["tmask"],
        0.5 * np.sin(10.0 * t2_lat_r) * np.cos(10.0 * t2_lon_r),
        0.0,
    )
    vx = -ua_in * np.sin(t2_lon_r) - va_in * np.sin(t2_lat_r) * np.cos(t2_lon_r)
    vy = ua_in * np.cos(t2_lon_r) - va_in * np.sin(t2_lat_r) * np.sin(t2_lon_r)
    vz = va_in * np.cos(t2_lat_r)
    ds_a2c = xr.Dataset(
        {
            "ua": (("y_c", "x_c"), ua_in),
            "va": (("y_c", "x_c"), va_in),
            "vx": (("y_c", "x_c"), vx),
            "vy": (("y_c", "x_c"), vy),
            "vz": (("y_c", "x_c"), vz),
        },
        coords={
            "x_c": np.arange(nx2, dtype=np.float64),
            "x_g": np.arange(nx2, dtype=np.float64) + 0.5,
            "y_c": np.arange(ny2, dtype=np.float64),
            "y_g": np.arange(ny2, dtype=np.float64) + 0.5,
        },
    )
    grid_a2c = xgcm.Grid(
        ds_a2c,
        coords={
            "X": {"center": "x_c", "right": "x_g"},
            "Y": {"center": "y_c", "right": "y_g"},
        },
        padding={"X": "extend", "Y": "extend"},
        autoparse_metadata=False,
    )
    u_c_planar = grid_a2c.interp(ds_a2c["ua"], "X").values
    v_c_planar = grid_a2c.interp(ds_a2c["va"], "Y").values

    pt = _unit_xyz(geom2["t_lat"], geom2["t_lon"])
    pu = _unit_xyz(geom2["u_lat"], geom2["u_lon"])
    pv = _unit_xyz(geom2["v_lat"], geom2["v_lon"])

    du_raw = np.empty_like(pt)
    du_raw[:, :-1, :] = pt[:, 1:, :] - pt[:, :-1, :]
    du_raw[:, -1, :] = pt[:, -1, :] - pt[:, -2, :]
    du_proj = du_raw - np.sum(du_raw * pu, axis=-1, keepdims=True) * pu
    eu = du_proj / np.linalg.norm(du_proj, axis=-1, keepdims=True)

    dv_raw = np.empty_like(pt)
    dv_raw[:-1, :, :] = pt[1:, :, :] - pt[:-1, :, :]
    dv_raw[-1, :, :] = pt[-1, :, :] - pt[-2, :, :]
    dv_proj = dv_raw - np.sum(dv_raw * pv, axis=-1, keepdims=True) * pv
    ev = dv_proj / np.linalg.norm(dv_proj, axis=-1, keepdims=True)

    vx_u = grid_a2c.interp(ds_a2c["vx"], "X").values
    vy_u = grid_a2c.interp(ds_a2c["vy"], "X").values
    vz_u = grid_a2c.interp(ds_a2c["vz"], "X").values
    u_c_3d = vx_u * eu[..., 0] + vy_u * eu[..., 1] + vz_u * eu[..., 2]

    vx_v = grid_a2c.interp(ds_a2c["vx"], "Y").values
    vy_v = grid_a2c.interp(ds_a2c["vy"], "Y").values
    vz_v = grid_a2c.interp(ds_a2c["vz"], "Y").values
    v_c_3d = vx_v * ev[..., 0] + vy_v * ev[..., 1] + vz_v * ev[..., 2]

    return {
        "periodic_channel_coastal": {
            "grid": _serialize_geom(geom1),
            "u_2d": u_2d_1.tolist(),
            "v_2d": v_2d_1.tolist(),
            "e3t_3d": e3t_3d.tolist(),
            "e3u_3d": e3u_3d.tolist(),
            "e3v_3d": e3v_3d.tolist(),
            "u_3d": u_3d_1.tolist(),
            "v_3d": v_3d_1.tolist(),
            "xgcm_golden": xgcm1,
        },
        "regional_fine_patch": {
            "grid": _serialize_geom(geom2),
            "u_2d": u_2d_2.tolist(),
            "v_2d": v_2d_2.tolist(),
            "ua_in": ua_in.tolist(),
            "va_in": va_in.tolist(),
            "xgcm_golden": {
                **xgcm2,
                "u_c_xgcm_planar": u_c_planar.tolist(),
                "v_c_xgcm_planar": v_c_planar.tolist(),
                "u_c_xgcm_3d": u_c_3d.tolist(),
                "v_c_xgcm_3d": v_c_3d.tolist(),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for Golden JSON fixture.",
    )
    args = parser.parse_args()

    payload: dict[str, Any] = {
        "provenance": {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "upstream_repo": "https://github.com/TEOS-10/GSW-Python ; https://github.com/xgcm/xgcm",
            "upstream_version": f"gsw-{gsw.__version__}; xgcm-{xgcm.__version__}",
            "upstream_commit_sha": f"gsw-{gsw.__version__}; xgcm-{xgcm.__version__}; xarray-{xr.__version__}",
            "routine_or_api": (
                "gsw(SA_from_SP, CT_from_t, pt0_from_t, sigma0, sigma2, sigma4, rho); "
                "xgcm.Grid(diff, interp)"
            ),
            "compiler_or_env": (
                f"python-{sys.version_info.major}.{sys.version_info.minor}; "
                f"numpy-{np.__version__}; xarray-{xr.__version__}"
            ),
            "generated_by": "tools/golden_drivers/gen_ocean_gsw_xgcm.py",
        },
        "cases": {
            "gsw_eos": _build_gsw_eos_cases(),
            "xgcm_cgrid": _build_xgcm_cgrid_cases(),
        },
    }

    write_golden_fixture(
        args.out_dir / "ocean_gsw_xgcm_v1.json",
        payload,
        repo_root=REPO_ROOT,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
