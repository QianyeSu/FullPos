"""Comprehensive tests for OpenIFS weather diagnostics (Issue #24):
- diagnose_freezing_level (FPZ0)
- diagnose_wind_gust (FPGUST / FG10)
- diagnose_precipitation_type (PTYPE / WMO 4.201)
- diagnose_cloud_base (cloud base, BKN ceiling, LCL fallback)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fullpos import (
    diagnose_cloud_base,
    diagnose_freezing_level,
    diagnose_precipitation_type,
    diagnose_wind_gust,
)

_RD = 287.0596736665907
_RG = 9.80665


def _make_hybrid_l20(p_top: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    nlev = 20
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.maximum(0.0, (eta - 0.2) / 0.8) ** 1.5
    ak = p_top * (1.0 - bk) + 100000.0 * (eta - bk) * (eta > 0.0)
    ak[0] = p_top
    ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0
    return ak, bk


def test_pep562_lazy_import_and_exports() -> None:
    """``import fullpos`` must remain lazy and expose all 4 weather diagnostics."""
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
    code = """
import sys
import fullpos

blocked = sorted(
    {"numpy", "xarray", "pandas", "gribx", "fullpos._fullpos_rs", "fullpos._vertical.weather"}
    & set(sys.modules)
)
assert not blocked, f"unexpected eager imports: {blocked}"
syms = (
    "diagnose_freezing_level",
    "diagnose_wind_gust",
    "diagnose_precipitation_type",
    "diagnose_cloud_base",
)
for sym in syms:
    assert sym in fullpos.__all__
    assert sym in fullpos.vertical.__all__
    assert getattr(fullpos, sym) is getattr(fullpos.vertical, sym)
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_freezing_level_analytical_hydrostatic_and_pressure_modes() -> None:
    """Verify FPZ0 against analytical hydrostatic lapse-rate atmosphere on hybrid & pressure levels."""
    gamma = 0.0065  # K m-1
    t_sfc = 292.65  # +19.5 C -> 0 C exactly at 3000 m AGL
    z_sfc = np.array([0.0, 500.0], dtype=np.float64)
    p_sfc = np.array([101325.0, 95500.0], dtype=np.float64)

    # 1) Pressure levels (top-to-bottom and reversed bottom-to-top)
    z_grid = np.linspace(8000.0, 0.0, 41)  # 200 m spacing
    t_1d = t_sfc - gamma * z_grid
    p_1d = 101325.0 * (t_1d / t_sfc) ** (_RG / (_RD * gamma))

    t_2d = np.stack([t_1d, t_1d], axis=0)  # (ncol=2, nlev=41)
    gh_2d = np.stack([z_grid + z_sfc[0], z_grid + z_sfc[1]], axis=0)
    res_p = diagnose_freezing_level(
        t_2d,
        pressure=p_1d,
        geopotential_height=gh_2d,
        z_sfc=z_sfc,
        axis=-1,
    )
    expected_z_agl = (t_sfc - 273.15) / gamma  # 3000.0 m
    expected_p = 101325.0 * (273.15 / t_sfc) ** (_RG / (_RD * gamma))
    np.testing.assert_allclose(
        res_p["height_above_orography"], expected_z_agl, atol=1.0e-9
    )
    np.testing.assert_allclose(res_p["height"], z_sfc + expected_z_agl, atol=1.0e-9)
    np.testing.assert_allclose(res_p["pressure"], expected_p, rtol=1.0e-4)

    # Reversed vertical pressure axis (bottom-to-top) + reconstructed hydrostatic height
    res_rev = diagnose_freezing_level(
        t_2d[:, ::-1],
        pressure=p_1d[::-1],
        z_sfc=z_sfc,
        axis=-1,
    )
    np.testing.assert_allclose(
        res_rev["height_above_orography"], expected_z_agl, atol=1.5
    )
    np.testing.assert_allclose(res_rev["pressure"], expected_p, rtol=1.0e-4)

    # 2) Hybrid model levels with GPGEO hydrostatic height & f32 parity
    ak, bk = _make_hybrid_l20()
    p_half = ak[:, None] + bk[:, None] * p_sfc[None, :]
    p_full = 0.5 * (p_half[:-1] + p_half[1:])  # (nlev, ncol)
    t_hyb = t_sfc * (p_full / p_sfc[None, :]) ** (_RD * gamma / _RG)  # (nlev, ncol)
    q_hyb = np.zeros_like(t_hyb)

    res_h64 = diagnose_freezing_level(
        t_hyb,
        ak=ak,
        bk=bk,
        surface_pressure=p_sfc,
        specific_humidity=q_hyb,
        z_sfc=z_sfc,
        axis=0,
    )
    res_h32 = diagnose_freezing_level(
        t_hyb.astype(np.float32),
        ak=ak,
        bk=bk,
        surface_pressure=p_sfc.astype(np.float32),
        z_sfc=z_sfc.astype(np.float32),
        axis=0,
    )
    assert res_h32["height"].dtype == np.float32
    expected_p_fz = p_sfc * (273.15 / t_sfc) ** (_RG / (_RD * gamma))
    np.testing.assert_allclose(
        res_h64["height_above_orography"], expected_z_agl, atol=15.0
    )
    np.testing.assert_allclose(
        res_h64["height"] - z_sfc, res_h64["height_above_orography"], atol=1e-12
    )
    np.testing.assert_allclose(res_h64["pressure"], expected_p_fz, rtol=2e-3)
    np.testing.assert_allclose(res_h32["height"], res_h64["height"], rtol=1.0e-5)
    np.testing.assert_allclose(
        res_h32["height_above_orography"],
        res_h64["height_above_orography"],
        rtol=1.0e-5,
    )
    np.testing.assert_allclose(res_h32["pressure"], res_h64["pressure"], rtol=1.0e-5)


def test_freezing_level_inversions_subfreezing_and_nan_masking() -> None:
    """Verify FPZ0 multiple-inversion modes, subfreezing clamping, and NaN masking."""
    # Profile with elevated warm nose:
    # z = [4000, 3000, 2000, 1000, 0] m
    # T = [-10,  -4,   +3,   -2,  +5] C
    z = np.array([4000.0, 3000.0, 2000.0, 1000.0, 0.0], dtype=np.float64)
    p = np.array([61600.0, 70100.0, 79500.0, 89900.0, 101325.0], dtype=np.float64)
    t_inv = 273.15 + np.array([-10.0, -4.0, 3.0, -2.0, 5.0], dtype=np.float64)
    t_sub = 273.15 + np.array([-15.0, -10.0, -6.0, -3.0, -1.0], dtype=np.float64)
    t_warm_nose_cold_sfc = 273.15 + np.array(
        [-10.0, -4.0, 3.0, -2.0, -1.0], dtype=np.float64
    )
    t_nan = np.full_like(t_inv, np.nan)

    # Shape (2, 5, 2) with vertical axis=1 (arbitrary strided layout!)
    t_3d = np.zeros((2, 5, 2), dtype=np.float64)
    t_3d[0, :, 0] = t_inv
    t_3d[0, :, 1] = t_sub
    t_3d[1, :, 0] = t_warm_nose_cold_sfc
    t_3d[1, :, 1] = t_nan

    z_3d = np.broadcast_to(z[None, :, None], t_3d.shape).copy()

    res_hi = diagnose_freezing_level(
        t_3d,
        pressure=p,
        geopotential_height=z_3d,
        axis=1,
        crossing_mode="highest",
        subfreezing_mode="nan",
    )
    # Highest crossing in [3000 (-4), 2000 (+3)] -> 2000 + (3/7)*1000 = 2428.5714 m
    w_hi = (273.15 - t_inv[1]) / (t_inv[2] - t_inv[1])
    p_hi_exp = np.exp(np.log(p[1]) + w_hi * (np.log(p[2]) - np.log(p[1])))
    assert res_hi["height"].shape == (2, 2)
    np.testing.assert_allclose(
        res_hi["height"][0, 0], 2000.0 + 3000.0 / 7.0, atol=1.0e-9
    )
    np.testing.assert_allclose(
        res_hi["height_above_orography"][0, 0], 2000.0 + 3000.0 / 7.0, atol=1.0e-9
    )
    np.testing.assert_allclose(res_hi["pressure"][0, 0], p_hi_exp, rtol=1.0e-12)
    assert (
        np.isnan(res_hi["height"][0, 1])
        and np.isnan(res_hi["height_above_orography"][0, 1])
        and np.isnan(res_hi["pressure"][0, 1])
    )
    np.testing.assert_allclose(
        res_hi["height"][1, 0], 2000.0 + 3000.0 / 7.0, atol=1.0e-9
    )
    np.testing.assert_allclose(
        res_hi["height_above_orography"][1, 0], 2000.0 + 3000.0 / 7.0, atol=1.0e-9
    )
    np.testing.assert_allclose(res_hi["pressure"][1, 0], p_hi_exp, rtol=1.0e-12)
    assert (
        np.isnan(res_hi["height"][1, 1])
        and np.isnan(res_hi["height_above_orography"][1, 1])
        and np.isnan(res_hi["pressure"][1, 1])
    )

    res_lo = diagnose_freezing_level(
        t_3d,
        pressure=p,
        geopotential_height=z_3d,
        axis=1,
        crossing_mode="lowest",
        subfreezing_mode="surface",
    )
    # Lowest crossing in [1000 (-2), 0 (+5)] -> 0 + (5/7)*1000 = 714.2857 m
    w_lo = (273.15 - t_inv[3]) / (t_inv[4] - t_inv[3])
    p_lo_exp = np.exp(np.log(p[3]) + w_lo * (np.log(p[4]) - np.log(p[3])))
    np.testing.assert_allclose(res_lo["height"][0, 0], 5000.0 / 7.0, atol=1.0e-9)
    np.testing.assert_allclose(
        res_lo["height_above_orography"][0, 0], 5000.0 / 7.0, atol=1.0e-9
    )
    np.testing.assert_allclose(res_lo["pressure"][0, 0], p_lo_exp, rtol=1.0e-12)
    # Entirely subfreezing clamps to surface (0 m, 101325 Pa)
    np.testing.assert_allclose(res_lo["height"][0, 1], 0.0)
    np.testing.assert_allclose(res_lo["height_above_orography"][0, 1], 0.0)
    np.testing.assert_allclose(res_lo["pressure"][0, 1], 101325.0)
    assert np.isnan(res_lo["height"][1, 1]) and np.isnan(
        res_lo["height_above_orography"][1, 1]
    )

    res_sz = diagnose_freezing_level(
        t_3d, pressure=p, geopotential_height=z_3d, axis=1, crossing_mode="surface_zero"
    )
    # Warm surface falls back to lowest crossing; subfreezing surface immediately returns 0 m
    np.testing.assert_allclose(res_sz["height"][0, 0], 5000.0 / 7.0, atol=1.0e-9)
    np.testing.assert_allclose(
        res_sz["height_above_orography"][0, 0], 5000.0 / 7.0, atol=1.0e-9
    )
    np.testing.assert_allclose(res_sz["pressure"][0, 0], p_lo_exp, rtol=1.0e-12)
    np.testing.assert_allclose(res_sz["height"][1, 0], 0.0)
    np.testing.assert_allclose(res_sz["height_above_orography"][1, 0], 0.0)
    np.testing.assert_allclose(res_sz["pressure"][1, 0], 101325.0)


def test_wind_gust_monotonic_stability_and_convective_shear() -> None:
    """Verify FPGUST monotonic scaling, stability effects, convective shear boost, and gust >= |u10|."""
    u10 = np.array([0.0, 5.0, 12.0, 20.0, np.nan], dtype=np.float64)
    v10 = np.array([0.0, 0.0, 5.0, -15.0, 3.0], dtype=np.float64)
    spd10 = np.hypot(u10, v10)

    g_neutral = diagnose_wind_gust(u10, v10)
    assert np.isnan(g_neutral[-1])
    assert np.all(g_neutral[:-1] >= spd10[:-1])
    # Strictly increasing with wind speed
    assert np.all(np.diff(g_neutral[:-1]) > 0.0)
    # Calm wind has zero turbulent gust
    np.testing.assert_allclose(g_neutral[0], 0.0)

    # Unstable boundary layer (L < 0) enhances gust over neutral (with explicit u_star)
    ustar = np.full_like(u10, 0.6)
    g_ust_neutral = diagnose_wind_gust(u10, v10, u_star=ustar)
    g_unstable = diagnose_wind_gust(
        u10, v10, u_star=ustar, obukhov_length=np.full_like(u10, -25.0)
    )
    g_stable = diagnose_wind_gust(
        u10, v10, u_star=ustar, obukhov_length=np.full_like(u10, 50.0)
    )
    assert np.all(g_unstable[:-1] > g_ust_neutral[:-1])
    np.testing.assert_allclose(g_stable[:-1], g_ust_neutral[:-1])

    # Thermal t2m/t_skin proxy: t_skin > t2m enhances gust vs t_skin < t2m
    g_warm_sfc = diagnose_wind_gust(
        u10, v10, t2m=np.full_like(u10, 290.0), t_skin=np.full_like(u10, 296.0)
    )
    g_cool_sfc = diagnose_wind_gust(
        u10, v10, t2m=np.full_like(u10, 290.0), t_skin=np.full_like(u10, 284.0)
    )
    assert np.all(g_warm_sfc[1:-1] > g_cool_sfc[1:-1])

    # Deep-convective downdraft gust boost gated by convective_precip
    u850 = np.full_like(u10, 25.0)
    u950 = np.full_like(u10, 10.0)
    cp = np.array([0.0, 0.0, 1.0e-3, 1.0e-3, 0.0], dtype=np.float64)
    g_conv = diagnose_wind_gust(
        u10, v10, u_star=ustar, u850=u850, u950=u950, convective_precip=cp
    )
    np.testing.assert_allclose(g_conv[1], g_ust_neutral[1])  # dry -> no boost
    np.testing.assert_allclose(
        g_conv[2] - g_ust_neutral[2], 0.3 * 15.0
    )  # wet -> +0.3*(25-10)
    g_conv_custom = diagnose_wind_gust(
        u10, v10, u_star=ustar, u850=u850, u950=u950, convective_precip=cp, c_conv=0.6
    )
    np.testing.assert_allclose(g_conv_custom[2] - g_ust_neutral[2], 0.6 * 15.0)

    # Native float32 preservation
    g32 = diagnose_wind_gust(u10[:-1].astype(np.float32), v10[:-1].astype(np.float32))
    assert g32.dtype == np.float32
    np.testing.assert_allclose(g32, g_neutral[:-1], rtol=1.0e-5)


def test_wind_gust_3d_streaming_matches_monolithic_sppgust_and_scalar_shear() -> None:
    """Verify 3D hybrid streaming matches monolithic SPPGUST with surface turbulence & scalar shear."""
    xr = pytest.importorskip("xarray")

    ak = np.zeros(6, dtype=np.float64)
    bk = np.array([0.50, 0.80, 0.90, 0.92, 0.98, 1.00], dtype=np.float64)
    # Full sigma at ps=1000 hPa: [650, 850, 910, 950, 990] hPa.
    nlev = len(bk) - 1
    ny, nx = 2, 3
    ps = np.array(
        [[100_000.0, 100_000.0, 100_000.0], [100_000.0, 90_000.0, 78_000.0]],
        dtype=np.float64,
    )
    u10 = np.array([[5.0, 10.0, 8.0], [12.0, 7.0, 14.0]], dtype=np.float64)
    v10 = np.array([[-3.0, 4.0, 6.0], [-5.0, 1.0, -2.0]], dtype=np.float64)
    u_star = np.array([[0.45, 0.72, 0.50], [0.35, 0.60, 0.80]], dtype=np.float64)
    obukhov = np.array([[-20.0, 80.0, -10.0], [-5.0, -15.0, 30.0]], dtype=np.float64)
    cp = np.array([[0.0, 2.0e-3, 1.0e-3], [5.0e-4, 2.0e-3, 2.0e-3]], dtype=np.float64)

    u3d = np.broadcast_to(
        np.linspace(12.0, 6.0, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    v3d = np.broadcast_to(
        np.linspace(8.0, -2.0, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    # Grid cell (0, 2) has constant speed 10 m/s turning 90 deg from 950 (k=3) -> 850 hPa (k=1).
    u3d[1, 0, 2], v3d[1, 0, 2] = 0.0, 10.0
    u3d[3, 0, 2], v3d[3, 0, 2] = 10.0, 0.0

    u850_ref = u3d[1].copy()
    v850_ref = v3d[1].copy()
    u950_ref = u3d[3].copy()
    v950_ref = v3d[3].copy()
    # High-elevation cells without 950 / 850 crossing have NaN at missing levels.
    u950_ref[1, 1:] = np.nan
    v950_ref[1, 1:] = np.nan
    u850_ref[1, 2] = np.nan
    v850_ref[1, 2] = np.nan

    mono = diagnose_wind_gust(
        u10,
        v10,
        u_star=u_star,
        obukhov_length=obukhov,
        u850=u850_ref,
        v850=v850_ref,
        u950=u950_ref,
        v950=v950_ref,
        convective_precip=cp,
        c_ugn=7.2,
    )
    stream_np = diagnose_wind_gust(
        u10,
        v10,
        u=u3d,
        v=v3d,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        axis=0,
        u_star=u_star,
        obukhov_length=obukhov,
        convective_precip=cp,
        c_ugn=7.2,
        chunks=2,
        auto_stream=True,
    )
    np.testing.assert_allclose(stream_np, mono, rtol=1.0e-12, atol=1.0e-12)

    ds = xr.Dataset(
        {
            "u10": (("lat", "lon"), u10),
            "v10": (("lat", "lon"), v10),
            "u_star": (("lat", "lon"), u_star),
            "obukhov_length": (("lat", "lon"), obukhov),
            "convective_precip": (("lat", "lon"), cp),
            "u": (("hybrid", "lat", "lon"), u3d),
            "v": (("hybrid", "lat", "lon"), v3d),
            "sp": (("lat", "lon"), ps),
        },
        coords={
            "hybrid": np.arange(nlev),
            "hyam": ("hybrid", 0.5 * (ak[:-1] + ak[1:])),
            "hybm": ("hybrid", 0.5 * (bk[:-1] + bk[1:])),
            "hyai": ("nhalf", ak),
            "hybi": ("nhalf", bk),
        },
    )
    stream_ds = diagnose_wind_gust(
        ds, c_ugn=7.2, auto_stream=True, chunks={"hybrid": 2}
    )
    np.testing.assert_allclose(stream_ds.values, mono, rtol=1.0e-12, atol=1.0e-12)


def test_precipitation_type_all_wmo_regimes_and_wet_bulb() -> None:
    """Verify PTYPE WMO 4.201 classification across rain, snow, wet snow, sleet, freezing rain, ice pellets."""
    p = np.array(
        [50000.0, 70000.0, 75000.0, 85000.0, 92500.0, 100000.0], dtype=np.float64
    )

    # 1) Rain (warm lower column)
    t_rain = 273.15 + np.array([-15.0, 1.0, 4.0, 8.0, 11.0, 14.0])
    # 2) Freezing rain (classic elevated warm nose +4/+2 C over shallow -2 C surface layer)
    t_fzra = 273.15 + np.array([-15.0, -1.0, 2.5, 4.0, -2.5, -2.0])
    # 3) Snow (sub-freezing throughout)
    t_snow = 273.15 + np.array([-25.0, -12.0, -9.0, -6.0, -4.0, -2.0])
    # 4) Wet snow (marginal +0.7 C near surface)
    t_wsnow = 273.15 + np.array([-20.0, -10.0, -7.0, -4.0, -1.0, 0.7])
    # 5) Mixture rain & snow / sleet (moderate melting energy PA ~ 10 J kg-1)
    t_sleet = 273.15 + np.array([-18.0, -8.0, -5.0, -2.0, -1.0, 1.6])
    # 6) Ice pellets (warm nose +2.5 C over deep frigid -9 C surface dome)
    t_ipel = 273.15 + np.array([-16.0, -2.0, 2.5, -6.0, -9.0, -8.5])
    # 7) Dry column (precip = 0)
    t_dry = t_rain.copy()

    t_all = np.stack([t_rain, t_fzra, t_snow, t_wsnow, t_sleet, t_ipel, t_dry], axis=0)
    precip = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)

    ptype = diagnose_precipitation_type(t_all, pressure=p, precip=precip, axis=-1)
    assert ptype.dtype == np.int32
    np.testing.assert_array_equal(ptype, [1, 3, 5, 6, 7, 8, 0])

    # Wet-bulb evaporative cooling: T = +1.6 C with very dry air (q = 1e-4 kg/kg -> Tw < 0 C) -> snow (5)
    t_evap = 273.15 + np.array([-18.0, -10.0, -6.0, -3.0, -1.0, 1.6])
    q_dry = np.full_like(t_evap, 1.0e-4)
    ptype_tw = diagnose_precipitation_type(
        t_evap, pressure=p, specific_humidity=q_dry, use_wet_bulb=True, axis=0
    )
    ptype_drybulb = diagnose_precipitation_type(
        t_evap, pressure=p, specific_humidity=q_dry, use_wet_bulb=False, axis=0
    )
    assert int(ptype_tw) == 5
    assert int(ptype_drybulb) == 7


def test_cloud_base_ceiling_and_lcl_fallback() -> None:
    """Verify cloud base (0.01), BKN ceiling (> 0.5), clear-sky NaN, and LCL fallback."""
    z = np.array([5000.0, 3000.0, 1500.0, 800.0, 200.0], dtype=np.float64)
    p = np.array([54000.0, 70000.0, 84500.0, 92000.0, 99000.0], dtype=np.float64)
    z_sfc = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)

    # Col 0: SCT at 800 m (0.50 -> base, NOT ceiling since 0.50 <= 0.5), BKN at 3000 m (0.70 -> ceiling)
    # Col 1: OVC at 1500 m (0.85 -> both base and ceiling)
    # Col 2: Clear sky (all 0.0 -> NaN by default, or LCL when lcl_fallback=True)
    # Col 3: Masked NaN
    cc = np.array(
        [
            [0.0, 0.70, 0.20, 0.50, 0.0],
            [0.0, 0.0, 0.85, 0.005, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )

    out = diagnose_cloud_base(cc, pressure=p, height=z, z_sfc=z_sfc, axis=-1)
    np.testing.assert_allclose(out["cloud_base"][:2], [800.0, 1500.0])
    np.testing.assert_allclose(out["cloud_base_above_orography"][:2], [700.0, 1400.0])
    np.testing.assert_allclose(out["ceiling"][:2], [3000.0, 1500.0])
    np.testing.assert_allclose(out["ceiling_above_orography"][:2], [2900.0, 1400.0])
    np.testing.assert_allclose(out["cloud_base_pressure"][:2], [92000.0, 84500.0])
    np.testing.assert_allclose(out["ceiling_pressure"][:2], [70000.0, 84500.0])
    assert np.isnan(out["cloud_base"][2]) and np.isnan(
        out["cloud_base_above_orography"][2]
    )
    assert np.isnan(out["ceiling"][2]) and np.isnan(out["ceiling_above_orography"][2])
    assert np.isnan(out["cloud_base_pressure"][2]) and np.isnan(
        out["ceiling_pressure"][2]
    )
    assert np.isnan(out["cloud_base"][3]) and np.isnan(
        out["cloud_base_above_orography"][3]
    )

    # LCL fallback when thermodynamic profile is provided
    t = np.broadcast_to(np.array([255.0, 270.0, 282.0, 288.0, 293.0]), cc.shape).copy()
    q = np.broadcast_to(
        np.array([1.0e-3, 3.0e-3, 6.0e-3, 8.0e-3, 1.0e-2]), cc.shape
    ).copy()
    out_lcl = diagnose_cloud_base(
        cc,
        pressure=p,
        height=z,
        temperature=t,
        specific_humidity=q,
        z_sfc=z_sfc,
        lcl_fallback=True,
        axis=-1,
    )
    assert np.isfinite(out_lcl["cloud_base"][2])
    assert out_lcl["cloud_base"][2] > z[-1]
    np.testing.assert_allclose(
        out_lcl["cloud_base_above_orography"][2], out_lcl["cloud_base"][2] - 100.0
    )
    assert (
        np.isfinite(out_lcl["cloud_base_pressure"][2])
        and out_lcl["cloud_base_pressure"][2] < p[-1]
    )
    assert (
        np.isnan(out_lcl["ceiling"][2])
        and np.isnan(out_lcl["ceiling_above_orography"][2])
        and np.isnan(out_lcl["ceiling_pressure"][2])
    )

    with pytest.raises(ValueError, match="lcl_fallback=True requires"):
        diagnose_cloud_base(cc, height=z, lcl_fallback=True, axis=-1)


def test_xarray_dataset_metadata_curvilinear_coords_and_grid_mapping() -> None:
    """Verify xarray DataArray & Dataset preserve CF attrs, 2D coords, grid_mapping, and history."""
    xr = pytest.importorskip("xarray")

    ny, nx, nz = 3, 4, 5
    lat2d = np.linspace(40.0, 50.0, ny * nx).reshape(ny, nx)
    lon2d = np.linspace(-5.0, 5.0, ny * nx).reshape(ny, nx)
    p = np.array([50000.0, 70000.0, 85000.0, 92500.0, 100000.0], dtype=np.float64)
    z = np.broadcast_to(
        np.array([5500.0, 3000.0, 1500.0, 750.0, 100.0])[:, None, None], (nz, ny, nx)
    )
    t = np.broadcast_to(
        (273.15 + np.array([-20.0, -5.0, 4.0, 9.0, 14.0]))[:, None, None], (nz, ny, nx)
    )
    cc = np.zeros((nz, ny, nx), dtype=np.float64)
    cc[2, :, :] = 0.25
    cc[1, :, :] = 0.75

    crs_var = xr.DataArray(
        np.int32(0), attrs={"grid_mapping_name": "lambert_conformal_conic"}
    )
    ds = xr.Dataset(
        data_vars={
            "t": (("pressure", "y", "x"), t, {"units": "K", "grid_mapping": "crs"}),
            "gh": (("pressure", "y", "x"), z, {"units": "m", "grid_mapping": "crs"}),
            "cc": (("pressure", "y", "x"), cc, {"units": "1", "grid_mapping": "crs"}),
            "u10": (
                ("y", "x"),
                np.full((ny, nx), 8.0),
                {"units": "m s-1", "grid_mapping": "crs"},
            ),
            "v10": (
                ("y", "x"),
                np.full((ny, nx), 6.0),
                {"units": "m s-1", "grid_mapping": "crs"},
            ),
            "crs": crs_var,
        },
        coords={
            "pressure": ("pressure", p / 100.0, {"units": "hPa"}),
            "lat": (("y", "x"), lat2d),
            "lon": (("y", "x"), lon2d),
        },
        attrs={"history": "synthetic"},
    )

    fz = diagnose_freezing_level(ds)
    assert isinstance(fz, xr.Dataset)
    assert fz["height"].dims == ("y", "x")
    assert fz["height"].attrs["standard_name"] == "freezing_level_altitude"
    assert fz["height"].attrs["units"] == "m"
    assert fz["pressure"].attrs["units"] == "Pa"
    assert fz["height"].attrs["grid_mapping"] == "crs"
    np.testing.assert_allclose(
        fz["height_above_orography"].values, fz["height"].values - 100.0
    )
    assert "crs" in fz.data_vars
    assert "lat" in fz.coords and fz.coords["lat"].dims == ("y", "x")
    assert "diagnose_freezing_level" in fz.attrs["history"]

    gust = diagnose_wind_gust(ds)
    assert isinstance(gust, xr.DataArray)
    assert gust.attrs["standard_name"] == "wind_speed_of_gust"
    assert gust.attrs["units"] == "m s-1"
    assert gust.attrs["grid_mapping"] == "crs"
    assert np.all(gust.values > 10.0)

    pt = diagnose_precipitation_type(ds)
    assert isinstance(pt, xr.DataArray)
    assert pt.dtype == np.int32
    assert pt.attrs["standard_name"] == "precipitation_type"
    assert np.all(pt.values == 1)

    cb = diagnose_cloud_base(ds)
    assert isinstance(cb, xr.Dataset)
    assert cb["cloud_base"].attrs["standard_name"] == "cloud_base_altitude"
    assert cb["ceiling"].attrs["standard_name"] == "cloud_ceiling_altitude"
    np.testing.assert_allclose(cb["cloud_base"].values, 1500.0)
    np.testing.assert_allclose(cb["cloud_base_above_orography"].values, 1500.0)
    np.testing.assert_allclose(cb["ceiling"].values, 3000.0)
    np.testing.assert_allclose(cb["ceiling_above_orography"].values, 3000.0)
    np.testing.assert_allclose(cb["cloud_base_pressure"].values, 85000.0)
    np.testing.assert_allclose(cb["ceiling_pressure"].values, 70000.0)


def test_bottom_to_top_terrain_masked_nan_endpoints() -> None:
    """Ensure reversed bottom-to-top pressure/height columns with surface NaNs detect orientation."""
    p = np.array([np.nan, 92500.0, 85000.0, 70000.0, 50000.0], dtype=np.float64)
    z = np.array([np.nan, 750.0, 1500.0, 3000.0, 5500.0], dtype=np.float64)
    t_rain = np.array([np.nan, 285.15, 279.15, 269.15, 255.15], dtype=np.float64)
    cc = np.array([np.nan, 0.0, 0.2, 0.8, 0.0], dtype=np.float64)
    t_inv = np.array([np.nan, 278.15, 271.15, 276.15, 266.15], dtype=np.float64)

    pt = diagnose_precipitation_type(t_rain, pressure=p, axis=0)
    assert int(pt) == 1

    cb = diagnose_cloud_base(cc, pressure=p, height=z, axis=0)
    np.testing.assert_allclose(cb["cloud_base"], 1500.0)
    np.testing.assert_allclose(cb["cloud_base_above_orography"], 1500.0)
    np.testing.assert_allclose(cb["ceiling"], 3000.0)
    np.testing.assert_allclose(cb["ceiling_above_orography"], 3000.0)
    np.testing.assert_allclose(cb["cloud_base_pressure"], 85000.0)
    np.testing.assert_allclose(cb["ceiling_pressure"], 70000.0)

    fz_hi = diagnose_freezing_level(
        t_inv, pressure=p, geopotential_height=z, crossing_mode="highest", axis=0
    )
    fz_lo = diagnose_freezing_level(
        t_inv, pressure=p, geopotential_height=z, crossing_mode="lowest", axis=0
    )
    w_hi = (273.15 - t_inv[3]) / (t_inv[4] - t_inv[3])
    p_hi_exp = np.exp(np.log(p[3]) + w_hi * (np.log(p[4]) - np.log(p[3])))
    w_lo = (273.15 - t_inv[1]) / (t_inv[2] - t_inv[1])
    p_lo_exp = np.exp(np.log(p[1]) + w_lo * (np.log(p[2]) - np.log(p[1])))
    np.testing.assert_allclose(fz_hi["height"], 3750.0)
    np.testing.assert_allclose(fz_hi["height_above_orography"], 3000.0)
    np.testing.assert_allclose(fz_hi["pressure"], p_hi_exp)
    np.testing.assert_allclose(fz_lo["height"], 750.0 + 3750.0 / 7.0)
    np.testing.assert_allclose(fz_lo["height_above_orography"], 3750.0 / 7.0)
    np.testing.assert_allclose(fz_lo["pressure"], p_lo_exp)


def test_precipitation_type_streaming_matches_monolithic_all_regimes_dry_and_wet_bulb() -> (
    None
):
    """Verify streaming ptype matches monolithic across all 7 WMO 4.201 regimes, dry cols, and wet-bulb q."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    ak = np.zeros(7, dtype=np.float64)
    bk = np.array([0.50, 0.70, 0.85, 0.92, 0.97, 0.99, 1.00], dtype=np.float64)
    # 8 columns covering WMO 4.201 codes {0, 1, 3, 5, 6, 7, 8} + NaN precip dry col.
    t_cols = np.array(
        [
            [260.0, 270.0, 276.0, 278.0, 280.0, 282.0],  # 0 (dry precip=0)
            [260.0, 270.0, 276.0, 278.0, 280.0, 282.0],  # 1 (rain)
            [260.0, 276.0, 276.0, 275.0, 272.15, 270.15],  # 3 (freezing rain)
            [255.0, 260.0, 265.0, 268.0, 270.0, 271.0],  # 5 (snow)
            [255.0, 262.0, 268.0, 271.15, 273.35, 273.65],  # 6 (wet snow)
            [255.0, 262.0, 268.0, 271.15, 274.15, 275.35],  # 7 (rain/snow mix)
            [255.0, 275.5, 275.5, 260.0, 260.0, 260.0],  # 8 (ice pellets)
            [260.0, 270.0, 276.0, 278.0, 280.0, 282.0],  # 0 (dry precip=NaN)
        ],
        dtype=np.float64,
    )
    t_3d = t_cols.T[:, None, :]  # (lev=6, y=1, x=8)
    q_3d = np.full_like(t_3d, 2.5e-3)
    sp_2d = np.full((1, 8), 100_000.0, dtype=np.float64)
    pr_2d = np.array(
        [[0.0, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, np.nan]], dtype=np.float64
    )
    ts_2d = np.array(
        [[283.0, 283.0, 270.15, 271.0, 273.65, 275.35, 260.0, 283.0]], dtype=np.float64
    )
    thresholds = {"pa_weak_nose_frzr": 5.6}

    for use_wb in (False, True):
        mono = diagnose_precipitation_type(
            t_3d,
            specific_humidity=q_3d,
            ak=ak,
            bk=bk,
            surface_pressure=sp_2d,
            t_sfc=ts_2d,
            precip=pr_2d,
            axis=0,
            use_wet_bulb=use_wb,
            precip_threshold=1.0e-5,
            thresholds=thresholds,
        )
        if not use_wb:
            assert set(np.unique(mono).tolist()) == {0, 1, 3, 5, 6, 7, 8}
        assert mono.dtype == np.int32
        assert mono[0, 0] == 0 and mono[0, -1] == 0

        stream_np = diagnose_precipitation_type(
            t_3d,
            specific_humidity=q_3d,
            ak=ak,
            bk=bk,
            surface_pressure=sp_2d,
            t_sfc=ts_2d,
            precip=pr_2d,
            axis=0,
            use_wet_bulb=use_wb,
            precip_threshold=1.0e-5,
            thresholds=thresholds,
            auto_stream=True,
            chunks=2,
        )
        assert stream_np.dtype == np.int32
        np.testing.assert_array_equal(stream_np, mono)

        ds = xr.Dataset(
            {
                "t": xr.DataArray(
                    da.from_array(t_3d, chunks=(2, 1, 4)),
                    dims=("hybrid", "y", "x"),
                ),
                "q": xr.DataArray(
                    da.from_array(q_3d, chunks=(2, 1, 4)),
                    dims=("hybrid", "y", "x"),
                ),
                "sp": xr.DataArray(sp_2d, dims=("y", "x")),
                "t2m": xr.DataArray(ts_2d, dims=("y", "x")),
                "tp": xr.DataArray(pr_2d, dims=("y", "x")),
                "hyai": xr.DataArray(ak, dims=("nhalf",)),
                "hybi": xr.DataArray(bk, dims=("nhalf",)),
            }
        )
        stream_xr = diagnose_precipitation_type(
            ds,
            use_wet_bulb=use_wb,
            precip_threshold=1.0e-5,
            thresholds=thresholds,
            chunks={"hybrid": 2},
        )
        assert stream_xr.dtype == np.int32
        np.testing.assert_array_equal(stream_xr.values, mono)


def test_weather_planner_autostream_ptype_and_scalar_gust_parity() -> None:
    """Verify planner-triggered streaming ptype and scalar surface options on 3D wind gust."""
    xr = pytest.importorskip("xarray")
    from fullpos._resource_budget import PlannerPolicy, ResourceBudget, resource_budget

    nlev, nt, ny, nx = 8, 2, 4, 4
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.linspace(0.4, 1.0, nlev + 1, dtype=np.float64)
    t = np.linspace(260.0, 276.0, nlev * nt * ny * nx, dtype=np.float64).reshape(
        nt, nlev, ny, nx
    )
    sp = np.full((nt, ny, nx), 100_000.0, dtype=np.float64)
    pr = np.full((nt, ny, nx), 1.0e-3, dtype=np.float64)
    pr[0, 0, 0] = 0.0

    ref = diagnose_precipitation_type(
        t,
        ak=ak,
        bk=bk,
        surface_pressure=sp,
        precip=pr,
        axis=1,
        use_wet_bulb=False,
        auto_stream=False,
    )
    tight = ResourceBudget(
        max_mem=4096,
        policy=PlannerPolicy(
            slab_min_chunk_bytes=1, slab_budget_fraction=0.25, high_watermark_ratio=0.25
        ),
    )
    with resource_budget(tight):
        auto_np = diagnose_precipitation_type(
            t, ak=ak, bk=bk, surface_pressure=sp, precip=pr, axis=1, use_wet_bulb=False
        )
        t_da = xr.DataArray(t, dims=("time", "hybrid", "y", "x"))
        sp_da = xr.DataArray(sp, dims=("time", "y", "x"))
        pr_da = xr.DataArray(pr, dims=("time", "y", "x"))
        auto_xr = diagnose_precipitation_type(
            t_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp_da,
            precip=pr_da,
            use_wet_bulb=False,
        )
    np.testing.assert_array_equal(auto_np, ref)
    np.testing.assert_array_equal(auto_xr.values, ref)

    u = np.full((nlev, ny, nx), 14.0, dtype=np.float64)
    v = np.full((nlev, ny, nx), 6.0, dtype=np.float64)
    u10 = np.full((ny, nx), 7.0, dtype=np.float64)
    v10 = np.full((ny, nx), 2.0, dtype=np.float64)
    sp2 = np.full((ny, nx), 100_000.0, dtype=np.float64)
    g_ref = diagnose_wind_gust(
        u10,
        v10,
        u=u,
        v=v,
        ak=ak,
        bk=bk,
        surface_pressure=sp2,
        axis=0,
        roughness_length=np.full((ny, nx), 0.05),
        convective_precip=np.full((ny, nx), 5.0e-4),
        auto_stream=True,
    )
    g_scalar_np = diagnose_wind_gust(
        u10,
        v10,
        u=u,
        v=v,
        ak=ak,
        bk=bk,
        surface_pressure=sp2,
        axis=0,
        roughness_length=0.05,
        convective_precip=5.0e-4,
        auto_stream=True,
    )
    np.testing.assert_allclose(g_scalar_np, g_ref, rtol=1e-12, atol=1e-12)


def test_weather_align_labeled_obj_subsets_coords_errors_and_dask_laziness() -> None:
    """_align_labeled_obj aligns subsets & 1D coords lazily and rejects mismatched dims/labels."""
    dask_array = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")
    from fullpos._vertical.weather import _align_labeled_obj

    levels = np.array([500.0, 700.0, 850.0, 1000.0], dtype=np.float64)
    lats = np.array([60.0, 30.0, 0.0, -30.0], dtype=np.float64)
    lons = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)
    tpl_vals = np.arange(4 * 4 * 4, dtype=np.float64).reshape(4, 4, 4)
    tpl = xr.DataArray(
        tpl_vals,
        dims=("level", "lat", "lon"),
        coords={"level": levels, "lat": lats, "lon": lons},
    )
    t_dims = ("level", "lat", "lon")

    # Fast-path preservation for None, scalars, raw NumPy arrays, and already-aligned DataArray.
    assert _align_labeled_obj(None, t_dims, "level", template=tpl) is None
    np.testing.assert_array_equal(
        _align_labeled_obj(3.5, t_dims, "level", template=tpl), np.asarray(3.5)
    )
    raw = np.ones((4, 4), dtype=np.float64)
    np.testing.assert_array_equal(
        _align_labeled_obj(raw, t_dims, "level", template=tpl), raw
    )
    assert _align_labeled_obj(tpl, t_dims, "level", template=tpl) is tpl

    # Vertical-containing subset ('lat', 'level') with reversed level & permuted lat.
    sub_ref = np.arange(16, dtype=np.float64).reshape(4, 4)
    lat_perm = [2, 0, 3, 1]
    sub_mis = xr.DataArray(
        sub_ref[::-1, lat_perm].T,
        dims=("lat", "level"),
        coords={"lat": lats[lat_perm], "level": levels[::-1]},
    )
    sub_aligned = _align_labeled_obj(sub_mis, t_dims, "level", template=tpl)
    assert sub_aligned.dims == ("level", "lat")
    np.testing.assert_array_equal(sub_aligned.values, sub_ref)
    np.testing.assert_array_equal(sub_aligned.coords["level"].values, levels)
    np.testing.assert_array_equal(sub_aligned.coords["lat"].values, lats)

    # Dask laziness preserved across reversed + multi-axis permuted coordinates.
    lon_perm = [3, 1, 0, 2]
    dask_mis = xr.DataArray(
        dask_array.from_array(
            tpl_vals[::-1][:, lat_perm][:, :, lon_perm], chunks=(2, 2, 2)
        ),
        dims=("level", "lat", "lon"),
        coords={
            "level": levels[::-1],
            "lat": lats[lat_perm],
            "lon": lons[lon_perm],
        },
    )
    dask_aligned = _align_labeled_obj(dask_mis, t_dims, "level", template=tpl)
    assert hasattr(dask_aligned.data, "chunks")
    np.testing.assert_array_equal(dask_aligned.compute().values, tpl_vals)

    # Unrecognized square-grid dims ('y', 'x') must raise ValueError.
    bad_dims = xr.DataArray(np.ones((4, 4)), dims=("y", "x"))
    with pytest.raises(ValueError, match="incompatible with template dims"):
        _align_labeled_obj(bad_dims, t_dims, "level", template=tpl)

    # Mismatched coordinate label sets must raise ValueError.
    bad_labels = xr.DataArray(
        np.ones((4, 4)),
        dims=("lat", "lon"),
        coords={"lat": np.array([60.0, 30.0, 0.0, -45.0]), "lon": lons},
    )
    with pytest.raises(ValueError, match="labels do not match template"):
        _align_labeled_obj(bad_labels, t_dims, "level", template=tpl)

    # Duplicate coordinate labels when reindexing is needed must raise ValueError.
    dup_labels = xr.DataArray(
        np.ones((4, 4)),
        dims=("lat", "lon"),
        coords={"lat": np.array([60.0, 60.0, 0.0, -30.0]), "lon": lons},
    )
    with pytest.raises(ValueError, match="duplicate labels"):
        _align_labeled_obj(dup_labels, t_dims, "level", template=tpl)

    # Coordinate-less auxiliary DataArrays fall back to dimension-size validation.
    no_coord_ok = xr.DataArray(np.ones((4, 4)), dims=("lon", "lat"))
    ok_aligned = _align_labeled_obj(no_coord_ok, t_dims, "level", template=tpl)
    assert ok_aligned.dims == ("lat", "lon")

    no_coord_bad_len = xr.DataArray(np.ones((3, 4)), dims=("lat", "lon"))
    with pytest.raises(ValueError, match="has length 3, expected 4"):
        _align_labeled_obj(no_coord_bad_len, t_dims, "level", template=tpl)


def test_diagnose_freezing_level_aligns_reversed_aux_coords_and_rejects_bad_dims() -> (
    None
):
    """diagnose_freezing_level aligns reversed level/lat aux coords and rejects ('y', 'x')."""
    xr = pytest.importorskip("xarray")

    levels = np.array([500.0, 700.0, 850.0, 1000.0], dtype=np.float64)
    lats = np.array([60.0, 30.0, 0.0], dtype=np.float64)
    lons = np.array([0.0, 90.0, 180.0], dtype=np.float64)

    # Distinct freezing heights across latitudes.
    t_col = np.array([258.0, 268.0, 276.0, 286.0], dtype=np.float64)
    lat_offset = np.array([-4.0, 0.0, 6.0], dtype=np.float64)
    t_vals = (
        t_col[:, None, None]
        + lat_offset[None, :, None]
        + np.zeros((1, 1, 3), dtype=np.float64)
    )
    z_col = np.array([5500.0, 3000.0, 1500.0, 100.0], dtype=np.float64)
    z_vals = np.broadcast_to(z_col[:, None, None], (4, 3, 3)).copy()
    z_vals[:, 2, :] += 400.0
    zs_vals = np.array(
        [[50.0, 50.0, 50.0], [200.0, 200.0, 200.0], [600.0, 600.0, 600.0]],
        dtype=np.float64,
    )

    t_da = xr.DataArray(
        t_vals,
        dims=("level", "lat", "lon"),
        coords={"level": levels, "lat": lats, "lon": lons},
    )
    z_da = xr.DataArray(
        z_vals,
        dims=("level", "lat", "lon"),
        coords={"level": levels, "lat": lats, "lon": lons},
    )
    zs_da = xr.DataArray(
        zs_vals,
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons},
    )
    p_da = xr.DataArray(
        levels * 100.0,
        dims=("level",),
        coords={"level": levels},
        attrs={"units": "Pa"},
    )

    ref = diagnose_freezing_level(
        t_da, pressure=p_da, geopotential_height=z_da, z_sfc=zs_da
    )

    z_rev = z_da.isel(level=slice(None, None, -1), lat=slice(None, None, -1))
    zs_rev = zs_da.isel(lat=slice(None, None, -1))
    p_rev = p_da.isel(level=slice(None, None, -1))
    got = diagnose_freezing_level(
        t_da, pressure=p_rev, geopotential_height=z_rev, z_sfc=zs_rev
    )

    for var in ("height", "height_above_orography", "pressure"):
        np.testing.assert_allclose(got[var].values, ref[var].values, rtol=1e-12)

    zs_bad_dims = xr.DataArray(zs_vals, dims=("y", "x"))
    with pytest.raises(ValueError, match="incompatible with template dims"):
        diagnose_freezing_level(
            t_da, pressure=p_da, geopotential_height=z_da, z_sfc=zs_bad_dims
        )


def test_diagnose_precipitation_type_aligns_reversed_aux_coords_and_rejects_bad_dims() -> (
    None
):
    """diagnose_precipitation_type aligns reversed level/lat aux coords instead of flipping ptype."""
    xr = pytest.importorskip("xarray")

    levels = np.array([500.0, 700.0, 850.0, 1000.0], dtype=np.float64)
    lats = np.array([60.0, 30.0, 0.0], dtype=np.float64)
    lons = np.array([0.0, 90.0, 180.0], dtype=np.float64)

    # Lat 0 (60N): cold snow profile; Lat 2 (0N): warm rain profile.
    t_vals = np.empty((4, 3, 3), dtype=np.float64)
    t_vals[:, 0, :] = np.array([250.0, 260.0, 268.0, 270.0])[:, None]
    t_vals[:, 1, :] = np.array([256.0, 266.0, 274.5, 274.0])[:, None]
    t_vals[:, 2, :] = np.array([262.0, 274.0, 282.0, 290.0])[:, None]

    q_vals = np.empty((4, 3, 3), dtype=np.float64)
    q_vals[:, 0, :] = 1.0e-4
    q_vals[:, 1, :] = 1.0e-4  # dry low level -> evaporative cooling to snow
    q_vals[:, 2, :] = 1.2e-2  # moist warm -> rain

    ts_vals = np.array(
        [[269.0, 269.0, 269.0], [274.0, 274.0, 274.0], [291.0, 291.0, 291.0]],
        dtype=np.float64,
    )
    pr_vals = np.array(
        [[1.0e-3, 1.0e-3, 1.0e-3], [1.0e-3, 1.0e-3, 1.0e-3], [0.0, 1.0e-3, 1.0e-3]],
        dtype=np.float64,
    )

    t_da = xr.DataArray(
        t_vals,
        dims=("level", "lat", "lon"),
        coords={"level": levels, "lat": lats, "lon": lons},
    )
    q_da = xr.DataArray(
        q_vals,
        dims=("level", "lat", "lon"),
        coords={"level": levels, "lat": lats, "lon": lons},
    )
    ts_da = xr.DataArray(
        ts_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    pr_da = xr.DataArray(
        pr_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    p_da = xr.DataArray(
        levels * 100.0,
        dims=("level",),
        coords={"level": levels},
        attrs={"units": "Pa"},
    )

    ref = diagnose_precipitation_type(
        t_da,
        pressure=p_da,
        specific_humidity=q_da,
        t_sfc=ts_da,
        precip=pr_da,
        use_wet_bulb=True,
    )
    got = diagnose_precipitation_type(
        t_da,
        pressure=p_da.isel(level=slice(None, None, -1)),
        specific_humidity=q_da.isel(
            level=slice(None, None, -1), lat=slice(None, None, -1)
        ),
        t_sfc=ts_da.isel(lat=slice(None, None, -1)),
        precip=pr_da.isel(lat=slice(None, None, -1)),
        use_wet_bulb=True,
    )
    np.testing.assert_array_equal(got.values, ref.values)

    pr_bad_dims = xr.DataArray(pr_vals, dims=("y", "x"))
    with pytest.raises(ValueError, match="incompatible with template dims"):
        diagnose_precipitation_type(
            t_da, pressure=p_da, precip=pr_bad_dims, use_wet_bulb=False
        )


def test_diagnose_wind_gust_aligns_reversed_aux_coords_and_rejects_bad_dims() -> None:
    """diagnose_wind_gust aligns reversed lat/level aux coords in 2D and 3D modes and rejects bad dims."""
    xr = pytest.importorskip("xarray")

    lats = np.array([60.0, 30.0, 0.0], dtype=np.float64)
    lons = np.array([0.0, 90.0, 180.0], dtype=np.float64)

    u10_vals = np.array(
        [[2.0, 2.5, 3.0], [8.0, 8.5, 9.0], [16.0, 17.0, 18.0]], dtype=np.float64
    )
    v10_vals = np.array(
        [[1.0, 1.0, 1.0], [4.0, 4.0, 4.0], [10.0, 10.0, 10.0]], dtype=np.float64
    )
    u850_vals = u10_vals * 1.8
    v850_vals = v10_vals * 1.5
    u950_vals = u10_vals * 1.3
    v950_vals = v10_vals * 1.2

    u10_da = xr.DataArray(
        u10_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    v10_da = xr.DataArray(
        v10_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    u850_da = xr.DataArray(
        u850_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    v850_da = xr.DataArray(
        v850_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    u950_da = xr.DataArray(
        u950_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )
    v950_da = xr.DataArray(
        v950_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )

    ref_2d = diagnose_wind_gust(
        u10_da,
        v10_da,
        u850=u850_da,
        v850=v850_da,
        u950=u950_da,
        v950=v950_da,
    )
    got_2d = diagnose_wind_gust(
        u10_da,
        v10_da.isel(lat=slice(None, None, -1)),
        u850=u850_da.isel(lat=slice(None, None, -1)),
        v850=v850_da.isel(lat=slice(None, None, -1)),
        u950=u950_da.isel(lat=slice(None, None, -1)),
        v950=v950_da.isel(lat=slice(None, None, -1)),
    )
    np.testing.assert_allclose(got_2d.values, ref_2d.values, rtol=1e-12, atol=1e-12)

    v10_bad_dims = xr.DataArray(v10_vals, dims=("y", "x"))
    with pytest.raises(ValueError, match="incompatible with template dims"):
        diagnose_wind_gust(u10_da, v10_bad_dims)

    # 3D hybrid wind gust with reversed level and lat on auxiliary fields.
    nlev = 4
    levels = np.arange(1, nlev + 1, dtype=np.float64)
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.linspace(0.5, 1.0, nlev + 1, dtype=np.float64)
    u3d_vals = (
        np.broadcast_to(u10_vals[None, :, :], (nlev, 3, 3)).copy()
        * np.array([2.2, 1.8, 1.4, 1.1])[:, None, None]
    )
    v3d_vals = (
        np.broadcast_to(v10_vals[None, :, :], (nlev, 3, 3)).copy()
        * np.array([2.0, 1.6, 1.3, 1.0])[:, None, None]
    )
    sp_vals = np.array(
        [
            [98000.0, 99000.0, 100000.0],
            [100500.0, 101000.0, 101200.0],
            [101500.0, 101800.0, 102000.0],
        ],
        dtype=np.float64,
    )

    u3d_da = xr.DataArray(
        u3d_vals,
        dims=("hybrid", "lat", "lon"),
        coords={"hybrid": levels, "lat": lats, "lon": lons},
    )
    v3d_da = xr.DataArray(
        v3d_vals,
        dims=("hybrid", "lat", "lon"),
        coords={"hybrid": levels, "lat": lats, "lon": lons},
    )
    sp_da = xr.DataArray(
        sp_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )

    ref_3d = diagnose_wind_gust(
        u10_da, v10_da, u=u3d_da, v=v3d_da, ak=ak, bk=bk, surface_pressure=sp_da
    )
    got_3d = diagnose_wind_gust(
        u10_da.isel(lat=slice(None, None, -1)),
        v10_da.isel(lat=slice(None, None, -1)),
        u=u3d_da,
        v=v3d_da.isel(hybrid=slice(None, None, -1), lat=slice(None, None, -1)),
        ak=ak,
        bk=bk,
        surface_pressure=sp_da.isel(lat=slice(None, None, -1)),
    )
    np.testing.assert_allclose(got_3d.values, ref_3d.values, rtol=1e-12, atol=1e-12)


def test_diagnose_cloud_base_aligns_reversed_aux_coords() -> None:
    """diagnose_cloud_base aligns reversed level and lat coordinates on height and z_sfc."""
    xr = pytest.importorskip("xarray")

    levels = np.array([500.0, 700.0, 850.0, 1000.0], dtype=np.float64)
    lats = np.array([60.0, 30.0, 0.0], dtype=np.float64)
    lons = np.array([0.0, 90.0, 180.0], dtype=np.float64)

    cc_vals = np.zeros((4, 3, 3), dtype=np.float64)
    cc_vals[2, 0, :] = 0.8
    cc_vals[1, 1, :] = 0.9
    cc_vals[3, 2, :] = 0.7

    h_col = np.array([5500.0, 3000.0, 1500.0, 300.0], dtype=np.float64)
    h_vals = np.broadcast_to(h_col[:, None, None], (4, 3, 3)).copy()
    h_vals[:, 2, :] += 250.0
    zs_vals = np.array(
        [[50.0, 50.0, 50.0], [150.0, 150.0, 150.0], [200.0, 200.0, 200.0]],
        dtype=np.float64,
    )

    cc_da = xr.DataArray(
        cc_vals,
        dims=("level", "lat", "lon"),
        coords={"level": levels, "lat": lats, "lon": lons},
    )
    h_da = xr.DataArray(
        h_vals,
        dims=("level", "lat", "lon"),
        coords={"level": levels, "lat": lats, "lon": lons},
    )
    zs_da = xr.DataArray(
        zs_vals, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
    )

    ref = diagnose_cloud_base(cc_da, height=h_da, z_sfc=zs_da)
    got = diagnose_cloud_base(
        cc_da,
        height=h_da.isel(level=slice(None, None, -1), lat=slice(None, None, -1)),
        z_sfc=zs_da.isel(lat=slice(None, None, -1)),
    )
    for var in ("cloud_base", "ceiling", "cloud_base_above_orography"):
        np.testing.assert_allclose(got[var].values, ref[var].values, rtol=1e-12)
