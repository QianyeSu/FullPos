"""Tests for conservative atmospheric vertical remapping (1st-order & 2nd/3rd-order PPM)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from fullpos import vertical_conservative_remap, vertical_interpolate
from fullpos.vertical import pressure_half_levels_from_centers

_HAS_NATIVE = importlib.util.find_spec("fullpos._fullpos_rs") is not None


def _ifs_like_ab(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth ECMWF-like hybrid half-level (ak, bk) monotonic for all sp > 250 hPa."""
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**2
    ak = 50_000.0 * eta * (1.0 - eta)
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _era5_37p_levels() -> np.ndarray:
    """Standard 37 ERA5 pressure levels in Pa (ascending top-to-bottom)."""
    hpa = np.array(
        [
            1,
            2,
            3,
            5,
            7,
            10,
            20,
            30,
            50,
            70,
            100,
            125,
            150,
            175,
            200,
            225,
            250,
            300,
            350,
            400,
            450,
            500,
            550,
            600,
            650,
            700,
            750,
            775,
            800,
            825,
            850,
            875,
            900,
            925,
            950,
            975,
            1000,
        ],
        dtype=np.float64,
    )
    return hpa * 100.0


def _exact_cell_means(p_half: np.ndarray, antideriv) -> np.ndarray:
    return (antideriv(p_half[1:]) - antideriv(p_half[:-1])) / (p_half[1:] - p_half[:-1])


def _column_mass(values: np.ndarray, p_half: np.ndarray) -> np.ndarray:
    dp = np.abs(np.diff(p_half, axis=-1))
    return np.sum(values.astype(np.float64) * dp.astype(np.float64), axis=-1)


# ---------------------------------------------------------------------------
# 1. Exact column integral conservation (f64 < 1e-13, f32 < 1e-6)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
@pytest.mark.parametrize("dtype,tol", [(np.float64, 1.0e-13), (np.float32, 1.0e-6)])
def test_hybrid_to_hybrid_137_60_roundtrip_conservation(
    method: str,
    dtype: type,
    tol: float,
) -> None:
    ak137, bk137 = _ifs_like_ab(137)
    ak60, bk60 = _ifs_like_ab(60)
    rng = np.random.default_rng(42)
    ncol = 64
    sp = rng.uniform(62_000.0, 103_500.0, size=ncol)

    p137 = ak137[None, :] + sp[:, None] * bk137[None, :]
    p60 = ak60[None, :] + sp[:, None] * bk60[None, :]
    pm137 = 0.5 * (p137[:, :-1] + p137[:, 1:]) / sp[:, None]
    q137 = (220.0 + 70.0 * pm137 + 15.0 * np.sin(4.0 * np.pi * pm137)).astype(dtype)

    q60 = vertical_conservative_remap(
        q137,
        hybrid_coefficients=(ak137, bk137),
        surface_pressure=sp,
        target_hybrid_coefficients=(ak60, bk60),
        method=method,
    )
    assert q60.shape == (ncol, 60)
    assert q60.dtype == dtype

    q137_back = vertical_conservative_remap(
        q60,
        hybrid_coefficients=(ak60, bk60),
        surface_pressure=sp,
        target_hybrid_coefficients=(ak137, bk137),
        method=method,
    )
    assert q137_back.shape == (ncol, 137)
    assert q137_back.dtype == dtype

    mass_src = _column_mass(q137, p137)
    mass_60 = _column_mass(q60, p60)
    mass_back = _column_mass(q137_back, p137)

    rel_err_60 = np.max(np.abs(mass_60 - mass_src) / np.abs(mass_src))
    rel_err_back = np.max(np.abs(mass_back - mass_src) / np.abs(mass_src))
    assert rel_err_60 < tol, f"137->60 rel_err={rel_err_60:.3e} >= {tol:.3e}"
    assert rel_err_back < tol, f"60->137 rel_err={rel_err_back:.3e} >= {tol:.3e}"


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
@pytest.mark.parametrize("order", [1, 2])
def test_hybrid_137_to_37p_pressure_layers_conservation(order: int) -> None:
    ak137, bk137 = _ifs_like_ab(137)
    p37_centers = _era5_37p_levels()
    p37_half = pressure_half_levels_from_centers(p37_centers)
    p37_half[0] = 0.0

    # Columns spanning mountains (700 hPa) to deep lows/highs (1012 hPa)
    sp = np.array([101_250.0, 100_000.0, 92_000.0, 74_500.0], dtype=np.float64)
    p137 = ak137[None, :] + sp[:, None] * bk137[None, :]
    q137 = 0.014 * np.exp(
        -3.5 * (1.0 - 0.5 * (p137[:, :-1] + p137[:, 1:]) / sp[:, None])
    )

    out = vertical_conservative_remap(
        q137,
        hybrid_coefficients=(ak137, bk137),
        surface_pressure=sp,
        target_half_pressures=p37_half,
        order=order,
        out_of_bounds="renormalize",
        positive_definite=True,
    )
    assert out.shape == (sp.size, 37)
    assert np.nanmin(out) >= 0.0

    # Verify exact column mass conservation using effective overlapping thickness
    # (for column 0 where sp == p37_half[-1], eff_dp == full dp identically!).
    mass_src = _column_mass(q137, p137)
    for j in range(sp.size):
        ov_a = np.maximum(p37_half[:-1], p137[j, 0])
        ov_b = np.minimum(p37_half[1:], p137[j, -1])
        eff_dp = np.maximum(0.0, ov_b - ov_a)
        valid = eff_dp > 0.0
        assert np.all(np.isfinite(out[j, valid]))
        assert np.all(np.isnan(out[j, ~valid]))
        mass_tgt = float(np.sum(out[j, valid] * eff_dp[valid]))
        rel_err = abs(mass_tgt - mass_src[j]) / abs(mass_src[j])
        assert rel_err < 1.0e-13, f"col {j} rel_err={rel_err:.3e}"
    # Column 0 spans full 37-layer target range identically
    assert np.all(np.isfinite(out[0]))
    full_mass_0 = float(np.sum(out[0] * np.diff(p37_half)))
    assert abs(full_mass_0 - mass_src[0]) / abs(mass_src[0]) < 1.0e-13


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
def test_explicit_nonuniform_interfaces_1d_2d_and_orderings(method: str) -> None:
    p_src_asc = np.array(
        [0.0, 2500.0, 12_000.0, 31_000.0, 62_000.0, 88_000.0, 100_000.0]
    )
    p_tgt_asc = np.array([0.0, 7000.0, 25_000.0, 50_000.0, 79_000.0, 100_000.0])
    q_asc = np.array(
        [
            [205.0, 218.0, 240.0, 268.0, 286.0, 298.0],
            [212.0, 224.0, 248.0, 271.0, 289.0, 301.0],
        ],
        dtype=np.float64,
    )

    ref = vertical_conservative_remap(q_asc, p_src_asc, p_tgt_asc, method=method)
    assert ref.shape == (2, 5)
    # Conservation
    np.testing.assert_allclose(
        _column_mass(ref, p_tgt_asc), _column_mass(q_asc, p_src_asc), rtol=1e-14
    )

    # All 4 combinations of ascending/descending source & target interfaces must match bit-exact!
    p_src_desc = p_src_asc[::-1].copy()
    p_tgt_desc = p_tgt_asc[::-1].copy()
    q_desc = q_asc[:, ::-1].copy()

    out_ds = vertical_conservative_remap(q_desc, p_src_desc, p_tgt_asc, method=method)
    out_dt = vertical_conservative_remap(q_asc, p_src_asc, p_tgt_desc, method=method)[
        :, ::-1
    ]
    out_dd = vertical_conservative_remap(q_desc, p_src_desc, p_tgt_desc, method=method)[
        :, ::-1
    ]
    np.testing.assert_array_equal(out_ds, ref)
    np.testing.assert_array_equal(out_dt, ref)
    np.testing.assert_array_equal(out_dd, ref)

    # 2D per-column explicit interfaces match 1D broadcast to machine precision
    p_src_2d = np.broadcast_to(p_src_asc, (2, p_src_asc.size)).copy()
    p_tgt_2d = np.broadcast_to(p_tgt_asc, (2, p_tgt_asc.size)).copy()
    out_2d = vertical_conservative_remap(q_asc, p_src_2d, p_tgt_2d, method=method)
    np.testing.assert_allclose(out_2d, ref, rtol=1.0e-14, atol=0.0)

    # Constant preservation
    c = np.full_like(q_asc, 273.15)
    out_c = vertical_conservative_remap(c, p_src_asc, p_tgt_asc, method=method)
    np.testing.assert_allclose(out_c, 273.15, rtol=0.0, atol=1.0e-13)


# ---------------------------------------------------------------------------
# 2. High-order O(dp^2 / dp^3) smooth convergence of PPM vs 1st-order
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_ppm_smooth_profile_convergence_vs_first_order() -> None:
    p_max = 100_000.0

    # Smooth profile with non-zero curvature and interior extremum:
    # q(p) = 240 + 35 * cos(1.5 * pi * p / P) + 18 * (p / P)^2
    def antideriv(p: np.ndarray) -> np.ndarray:
        x = p / p_max
        return (
            240.0 * p
            + 35.0 * (p_max / (1.5 * np.pi)) * np.sin(1.5 * np.pi * x)
            + 6.0 * p_max * x**3
        )

    ns = [16, 32, 64, 128, 256]
    l2_c1 = []
    l2_ppm = []
    for n in ns:
        s_src = np.linspace(0.0, 1.0, n + 1)
        p_src = p_max * (0.4 * s_src + 0.6 * s_src**2)  # non-uniform stretched grid
        m_out = n // 2
        s_tgt = np.linspace(0.0, 1.0, m_out + 1)
        p_tgt = p_max * (0.7 * s_tgt + 0.3 * s_tgt**2)  # staggered non-uniform target

        q_src = _exact_cell_means(p_src, antideriv)
        q_exact = _exact_cell_means(p_tgt, antideriv)

        out_c1 = vertical_conservative_remap(q_src, p_src, p_tgt, method="conservative")
        out_ppm = vertical_conservative_remap(
            q_src, p_src, p_tgt, method="conservative_ppm"
        )

        l2_c1.append(float(np.sqrt(np.mean((out_c1 - q_exact) ** 2))))
        l2_ppm.append(float(np.sqrt(np.mean((out_ppm - q_exact) ** 2))))

    # Log-log convergence rate across 4 doublings (16 -> 256)
    log_n = np.log2(np.asarray(ns, dtype=np.float64))
    rate_c1 = float(-np.polyfit(log_n, np.log2(l2_c1), 1)[0])
    rate_ppm = float(-np.polyfit(log_n, np.log2(l2_ppm), 1)[0])
    assert 0.9 <= rate_c1 <= 1.25, f"expected ~1st-order rate, got {rate_c1:.3f}"
    assert rate_ppm >= 2.3, (
        f"expected >= O(dp^2.3) PPM convergence, got {rate_ppm:.3f} ({l2_ppm})"
    )
    assert l2_ppm[-1] < 1.0e-2 * l2_c1[-1]


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_ppm_third_order_convergence_on_monotone_smooth_profile() -> None:
    p_max = 100_000.0

    # Strictly monotone smooth profile q(p) = 200 + 95 * exp(-2.2 * (1 - p / P))
    def antideriv(p: np.ndarray) -> np.ndarray:
        return 200.0 * p + 95.0 * (p_max / 2.2) * np.exp(-2.2 * (1.0 - p / p_max))

    ns = [24, 48, 96, 192]
    l2_ppm = []
    for n in ns:
        s_src = np.linspace(0.0, 1.0, n + 1)
        p_src = p_max * (0.4 * s_src + 0.6 * s_src**2)
        m_out = n // 2
        s_tgt = np.linspace(0.0, 1.0, m_out + 1)
        p_tgt = p_max * (0.7 * s_tgt + 0.3 * s_tgt**2)
        q_src = _exact_cell_means(p_src, antideriv)
        q_exact = _exact_cell_means(p_tgt, antideriv)
        out_ppm = vertical_conservative_remap(
            q_src, p_src, p_tgt, method="conservative_ppm"
        )
        l2_ppm.append(float(np.sqrt(np.mean((out_ppm - q_exact) ** 2))))

    rate = np.log2(l2_ppm[1] / l2_ppm[3]) / 2.0
    assert rate >= 2.85, (
        f"expected ~3rd-order PPM convergence on monotone smooth profile, got {rate:.3f}"
    )


# ---------------------------------------------------------------------------
# 3. Strict monotonicity & positivity on sharp humidity/tracer fronts
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_sharp_humidity_tracer_fronts_monotonicity_and_positivity() -> None:
    p_src = np.linspace(0.0, 100_000.0, 41)
    p_tgt = np.linspace(0.0, 100_000.0, 113)  # fine staggered target grid

    # 1. Sharp PBL humidity step front
    q_step = np.where(0.5 * (p_src[:-1] + p_src[1:]) > 72_000.0, 0.018, 0.0)
    # 2. Mid-tropospheric top-hat aerosol plume
    q_plume = np.zeros(40, dtype=np.float64)
    q_plume[14:22] = 1.0
    # 3. Random non-smooth positive tracer across multiple columns
    rng = np.random.default_rng(7)
    q_rand = rng.uniform(0.0, 0.02, size=(12, 40))

    for profile in (q_step, q_plume):
        out = vertical_conservative_remap(
            profile,
            p_src,
            p_tgt,
            method="conservative_ppm",
            positive_definite=True,
        )
        assert float(out.min()) >= 0.0
        assert float(out.min()) >= float(profile.min()) - 1.0e-15
        assert float(out.max()) <= float(profile.max()) + 1.0e-15
        # Conservation still exact to machine precision
        np.testing.assert_allclose(
            float(np.sum(out * np.diff(p_tgt))),
            float(np.sum(profile * np.diff(p_src))),
            rtol=1.0e-14,
        )

    out_rand = vertical_conservative_remap(
        q_rand, p_src, p_tgt, method="conservative_ppm", positive_definite=True
    )
    assert np.all(out_rand >= 0.0)
    assert np.all(out_rand.min(axis=-1) >= q_rand.min(axis=-1) - 1.0e-15)
    assert np.all(out_rand.max(axis=-1) <= q_rand.max(axis=-1) + 1.0e-15)

    # Tiny negative spectral ringing clamped cleanly when positive_definite=True
    q_noisy = q_step.copy()
    q_noisy[0:5] = -1.0e-9
    out_pos = vertical_conservative_remap(
        q_noisy, p_src, p_tgt, method="conservative_ppm", positive_definite=True
    )
    assert float(out_pos.min()) >= 0.0


# ---------------------------------------------------------------------------
# 4. Out-of-bounds & NaN / masked layer handling
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
def test_out_of_bounds_policies(method: str) -> None:
    p_src = np.array([10_000.0, 30_000.0, 60_000.0, 90_000.0])
    p_tgt = np.array([0.0, 5_000.0, 20_000.0, 75_000.0, 95_000.0, 105_000.0])
    q_src = np.array([220.0, 250.0, 280.0])

    out_renorm = vertical_conservative_remap(
        q_src, p_src, p_tgt, method=method, out_of_bounds="renormalize"
    )
    assert np.isnan(out_renorm[0])
    assert np.isfinite(out_renorm[1]) and np.isclose(out_renorm[1], 220.0, atol=1e-12)
    assert np.isfinite(out_renorm[2])
    assert np.isfinite(out_renorm[3]) and np.isclose(out_renorm[3], 280.0, atol=1e-12)
    assert np.isnan(out_renorm[4])

    out_nan = vertical_conservative_remap(
        q_src, p_src, p_tgt, method=method, out_of_bounds="nan"
    )
    assert np.isnan(out_nan[0])
    assert np.isnan(out_nan[1])  # straddles p_top
    assert np.isfinite(out_nan[2])
    assert np.isnan(out_nan[3])  # straddles p_sfc
    assert np.isnan(out_nan[4])

    out_clamp = vertical_conservative_remap(
        q_src, p_src, p_tgt, method=method, out_of_bounds="clamp"
    )
    assert np.all(np.isfinite(out_clamp))
    assert np.isclose(out_clamp[0], 220.0, atol=1e-12)
    assert np.isclose(out_clamp[1], 220.0, atol=1e-12)
    assert np.isclose(out_clamp[3], 280.0, atol=1e-12)
    assert np.isclose(out_clamp[4], 280.0, atol=1e-12)


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_nan_and_masked_layer_isolation() -> None:
    p_src = np.linspace(0.0, 100_000.0, 11)
    p_tgt = np.linspace(0.0, 100_000.0, 11)

    q = np.array(
        [
            [210.0, 220.0, 230.0, 240.0, np.nan, 260.0, 270.0, 280.0, 290.0, 300.0],
            [np.nan] * 10,
            [210.0, 220.0, 230.0, 240.0, 250.0, 260.0, 270.0, 280.0, np.nan, np.nan],
        ],
        dtype=np.float64,
    )

    out_renorm = vertical_conservative_remap(
        q, p_src, p_tgt, method="conservative_ppm", out_of_bounds="renormalize"
    )
    # Row 0: interior NaN must NOT bleed into neighbors
    assert np.all(np.isfinite(out_renorm[0, [0, 1, 2, 3, 5, 6, 7, 8, 9]]))
    assert np.isnan(out_renorm[0, 4])
    np.testing.assert_allclose(out_renorm[0, 3], 240.0, atol=1e-12)
    np.testing.assert_allclose(out_renorm[0, 5], 260.0, atol=1e-12)
    # Row 1: all-NaN stays all-NaN
    assert np.all(np.isnan(out_renorm[1]))
    # Row 2: bottom masked layers clamped under out_of_bounds="clamp"
    out_clamp = vertical_conservative_remap(
        q, p_src, p_tgt, method="conservative_ppm", out_of_bounds="clamp"
    )
    assert np.all(np.isfinite(out_clamp[2]))
    np.testing.assert_allclose(out_clamp[2, 8:], 280.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Axis layouts, Fortran-contiguous arrays, f32/f64 precision
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_numpy_nd_axis_fortran_and_f32_support() -> None:
    ak137, bk137 = _ifs_like_ab(24)
    ak12, bk12 = _ifs_like_ab(12)
    rng = np.random.default_rng(11)
    sp = rng.uniform(80_000.0, 102_000.0, size=(2, 3, 4))
    q_last = rng.uniform(210.0, 300.0, size=(2, 3, 4, 24)).astype(np.float32)

    ref = vertical_conservative_remap(
        q_last,
        hybrid_coefficients=(ak137, bk137),
        surface_pressure=sp,
        target_hybrid_coefficients=(ak12, bk12),
        axis=-1,
    )
    assert ref.shape == (2, 3, 4, 12)
    assert ref.dtype == np.float32

    # Vertical axis at position 1, C-contiguous strided & Fortran-ordered memory layouts
    q_ax1_c = np.ascontiguousarray(np.moveaxis(q_last, -1, 1))
    out_ax1_c = vertical_conservative_remap(
        q_ax1_c,
        hybrid_coefficients=(ak137, bk137),
        surface_pressure=sp,
        target_hybrid_coefficients=(ak12, bk12),
        axis=1,
    )
    assert out_ax1_c.shape == (2, 12, 3, 4)
    assert out_ax1_c.dtype == np.float32
    assert out_ax1_c.flags.c_contiguous
    np.testing.assert_array_equal(np.moveaxis(out_ax1_c, 1, -1), ref)

    q_ax1 = np.asfortranarray(np.moveaxis(q_last, -1, 1))
    out_ax1 = vertical_conservative_remap(
        q_ax1,
        hybrid_coefficients=(ak137, bk137),
        surface_pressure=sp,
        target_hybrid_coefficients=(ak12, bk12),
        axis=1,
    )
    assert out_ax1.shape == (2, 12, 3, 4)
    assert out_ax1.dtype == np.float32
    np.testing.assert_array_equal(np.moveaxis(out_ax1, 1, -1), ref)

    # Level-first axis=0 (24, ncol) strided hybrid -> pressure-layer interfaces
    q_ax0 = np.ascontiguousarray(np.moveaxis(q_last.reshape((-1, 24)), -1, 0))
    p_tgt_1d = np.linspace(0.0, 100_000.0, 11)
    out_ax0 = vertical_conservative_remap(
        q_ax0,
        hybrid_coefficients=(ak137, bk137),
        surface_pressure=sp.reshape(-1),
        target_half_pressures=p_tgt_1d,
        axis=0,
    )
    out_ref_p = vertical_conservative_remap(
        q_last.reshape((-1, 24)),
        hybrid_coefficients=(ak137, bk137),
        surface_pressure=sp.reshape(-1),
        target_half_pressures=p_tgt_1d,
        axis=-1,
    )
    assert out_ax0.shape == (10, 24)
    assert out_ax0.flags.c_contiguous
    np.testing.assert_array_equal(out_ax0.T, out_ref_p)


# ---------------------------------------------------------------------------
# 6. xarray DataArray & Dataset (CF metadata, grid_mapping, history, chunking)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
def test_xarray_dataarray_and_dataset_metadata_and_vertical_interpolate() -> None:
    ak_src, bk_src = _ifs_like_ab(30)
    ak_tgt, bk_tgt = _ifs_like_ab(15)
    grib_pv = np.concatenate([ak_src, bk_src])

    lat = np.linspace(60.0, -60.0, 4)
    lon = np.linspace(0.0, 270.0, 5)
    sp_vals = np.full((2, 4, 5), 100_000.0, dtype=np.float64)
    sp = xr.DataArray(
        sp_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lat, "longitude": lon},
        name="sp",
    )
    lnsp = xr.DataArray(
        np.log(sp_vals),
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lat, "longitude": lon},
        name="lnsp",
        attrs={"GRIB_shortName": "lnsp"},
    )
    crs = xr.DataArray(
        np.int32(0),
        attrs={"grid_mapping_name": "latitude_longitude", "semi_major_axis": 6371229.0},
    )

    rng = np.random.default_rng(19)
    q_da = xr.DataArray(
        rng.uniform(1.0e-5, 0.015, size=(2, 30, 4, 5)).astype(np.float32),
        dims=("time", "hybrid", "latitude", "longitude"),
        coords={
            "time": [0, 1],
            "hybrid": np.arange(1, 31, dtype=np.int32),
            "latitude": lat,
            "longitude": lon,
            "crs": crs,
        },
        attrs={
            "standard_name": "specific_humidity",
            "units": "kg kg-1",
            "grid_mapping": "crs",
            "GRIB_pv": grib_pv,
            "history": "original step",
        },
        name="q",
    )

    # DataArray hybrid -> hybrid with auto GRIB_pv & lnsp & chunked bit-exactness
    out_da = vertical_conservative_remap(
        q_da,
        surface_pressure=lnsp,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        method="conservative_ppm",
        positive_definite=True,
    )
    out_da_chunked = vertical_conservative_remap(
        q_da,
        surface_pressure=sp,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        method="conservative_ppm",
        positive_definite=True,
        chunks={"time": 1, "latitude": 2},
    )
    assert out_da.dims == ("time", "model_level", "latitude", "longitude")
    assert out_da.shape == (2, 15, 4, 5)
    assert out_da.dtype == np.float32
    np.testing.assert_allclose(
        out_da.values, out_da_chunked.values, rtol=1e-6, atol=1e-7
    )
    assert out_da.attrs["standard_name"] == "specific_humidity"
    assert out_da.attrs["units"] == "kg kg-1"
    assert out_da.attrs["grid_mapping"] == "crs"
    assert "crs" in out_da.coords
    assert out_da.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
    assert "vertical_conservative_remap" in out_da.attrs["history"]
    assert out_da.attrs["history"].splitlines()[1] == "original step"

    # Dataset with packed auxiliary coords + vertical_interpolate(..., method=...)
    npts = 12
    packed_lat = np.linspace(80.0, -80.0, npts)
    packed_lon = np.linspace(0.0, 330.0, npts)
    ds = xr.Dataset(
        data_vars={
            "q": (
                ("hybrid", "values"),
                rng.uniform(0.0, 0.015, size=(30, npts)),
                {"units": "kg kg-1", "grid_mapping": "crs", "GRIB_pv": grib_pv},
            ),
            "t": (
                ("hybrid", "values"),
                rng.uniform(210.0, 300.0, size=(30, npts)),
                {"units": "K", "grid_mapping": "crs", "GRIB_pv": grib_pv},
            ),
            "sp": (("values",), np.full(npts, 99_500.0)),
        },
        coords={
            "hybrid": np.arange(1, 31, dtype=np.int32),
            "latitude": ("values", packed_lat, {"units": "degrees_north"}),
            "longitude": ("values", packed_lon, {"units": "degrees_east"}),
            "crs": crs,
        },
        attrs={"Conventions": "CF-1.8"},
    )

    out_ds_ml = vertical_interpolate(
        ds,
        target="model_level",
        method="conservative_ppm",
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        variables=["q", "t"],
    )
    assert set(out_ds_ml.data_vars) == {"q", "t"}
    assert out_ds_ml["q"].dims == ("model_level", "values")
    assert "latitude" in out_ds_ml.coords and "longitude" in out_ds_ml.coords
    assert "crs" in out_ds_ml.coords
    assert "vertical_conservative_remap" in out_ds_ml.attrs["history"]

    # vertical_interpolate(target="pressure", method="conservative")
    p_levels = np.array([10_000.0, 30_000.0, 50_000.0, 85_000.0, 95_000.0])
    out_ds_p = vertical_interpolate(
        ds,
        target="pressure",
        levels=p_levels,
        method="conservative",
        variables=["q"],
    )
    assert out_ds_p["q"].dims == ("pressure", "values")
    np.testing.assert_array_equal(out_ds_p["pressure"].values, p_levels)

    # Confirm default pointwise vertical_interpolate (no method) remains untouched!
    out_pointwise = vertical_interpolate(
        ds["q"],
        target="pressure",
        levels=[50_000.0, 85_000.0],
        surface_pressure=ds["sp"],
        hybrid_coefficients=(ak_src, bk_src),
    )
    assert out_pointwise.dims == ("pressure", "values")
    assert "vertical_remap_method" not in out_pointwise.attrs


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled fullpos._fullpos_rs")
@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
def test_pressure_to_hybrid_native_path_and_1d_lazy_parity(method: str) -> None:
    """Verify native on-the-fly pressure->hybrid (1D & 2D, ax=-1 & ax=0, NumPy & xarray)
    and 1D precomputed vs 2D lazy PPM parity."""
    rng = np.random.default_rng(77)
    ak137, bk137 = _ifs_like_ab(137)
    p37 = pressure_half_levels_from_centers(_era5_37p_levels())
    p37[0] = 0.0
    p37[-1] = 105_000.0

    ncol = 40
    sp = rng.uniform(70_000.0, 102_000.0, size=ncol)
    p37_mid = 0.5 * (p37[:-1] + p37[1:])
    q37 = (
        0.002
        + 0.014
        * np.exp(-3.5 * (1.0 - p37_mid / 105_000.0))[None, :]
        * (0.8 + 0.4 * (sp / 101_325.0))[:, None]
    )

    # 1. NumPy 37P(1D) -> 137H (ax=-1 and ax=0) vs explicit 2D target pressures.
    p137_2d = ak137[None, :] + sp[:, None] * bk137[None, :]
    out_last = vertical_conservative_remap(
        q37,
        p37,
        target_hybrid_coefficients=(ak137, bk137),
        target_surface_pressure=sp,
        method=method,
        positive_definite=True,
    )
    out_ax0 = vertical_conservative_remap(
        np.ascontiguousarray(q37.T),
        p37,
        target_hybrid_coefficients=(ak137, bk137),
        target_surface_pressure=sp,
        method=method,
        positive_definite=True,
        axis=0,
    )
    ref_explicit = vertical_conservative_remap(
        q37,
        p37,
        p137_2d,
        method=method,
        positive_definite=True,
    )
    np.testing.assert_array_equal(out_last, ref_explicit)
    np.testing.assert_array_equal(out_ax0.T, out_last)
    assert float(np.min(out_last)) >= 0.0

    # Conservation over the overlapping domain [0, sp].
    ov_a = np.maximum(p37[None, :-1], 0.0)
    ov_b = np.minimum(p37[None, 1:], sp[:, None])
    eff_dp = np.maximum(0.0, ov_b - ov_a)
    if method == "conservative":
        m_src = np.sum(q37 * eff_dp, axis=-1)
        m_tgt = _column_mass(out_last, p137_2d)
        np.testing.assert_allclose(m_tgt, m_src, rtol=1.0e-13, atol=0.0)

    # 2. xarray DataArray 37P(1D) -> 137H (pressure, values) layout.
    da = xr.DataArray(
        np.ascontiguousarray(q37.T),
        dims=("pressure", "values"),
        coords={"pressure": _era5_37p_levels(), "values": np.arange(ncol)},
        attrs={"units": "kg kg-1"},
        name="q",
    )
    sp_da = xr.DataArray(
        sp, dims=("values",), coords={"values": np.arange(ncol)}, name="sp"
    )
    out_da = vertical_conservative_remap(
        da,
        p37,
        target_hybrid_coefficients=(ak137, bk137),
        target_surface_pressure=sp_da,
        method=method,
        positive_definite=True,
    )
    assert out_da.dims == ("model_level", "values")
    np.testing.assert_array_equal(out_da.values, out_ax0)

    # 3. 1D precomputed PPM vs 2D lazy coarsening PPM parity on 137P -> 37P.
    p137_1d = ak137 + 101_325.0 * bk137
    p137_bcast = np.broadcast_to(p137_1d[None, :], (ncol, 138)).copy()
    q137 = np.linspace(210.0, 295.0, 137)[None, :] + 5.0 * np.sin(
        np.linspace(0.0, 4.0 * np.pi, 137)
    )[None, :] * (0.7 + 0.6 * rng.random((ncol, 1)))
    out_1d = vertical_conservative_remap(q137, p137_1d, p37, method=method)
    out_2d = vertical_conservative_remap(q137, p137_bcast, p37, method=method)
    np.testing.assert_allclose(out_1d, out_2d, rtol=1.0e-13, atol=1.0e-12)


# ---------------------------------------------------------------------------
# 7. Validation & PEP 562 lazy import checks
# ---------------------------------------------------------------------------


def test_validation_errors() -> None:
    q = np.ones((2, 4), dtype=np.float64)
    p_src = np.array([0.0, 25_000.0, 50_000.0, 75_000.0, 100_000.0])
    p_tgt = np.array([0.0, 50_000.0, 100_000.0])

    with pytest.raises(ValueError, match="conflicting"):
        vertical_conservative_remap(q, p_src, p_tgt, method="conservative_ppm", order=1)
    with pytest.raises(ValueError, match="out_of_bounds"):
        vertical_conservative_remap(q, p_src, p_tgt, out_of_bounds="bogus")
    with pytest.raises(ValueError, match="at least 2"):
        pressure_half_levels_from_centers([50_000.0])
    if _HAS_NATIVE:
        p_nonmono = np.array([0.0, 50_000.0, 25_000.0, 75_000.0, 100_000.0])
        with pytest.raises(ValueError, match="monotonic"):
            vertical_conservative_remap(q, p_nonmono, p_tgt)


def test_pep562_lazy_import_and_zero_xarray_numpy_path() -> None:
    code = (
        "import sys, fullpos, fullpos.vertical\n"
        "blocked = sorted({'numpy', 'xarray', 'pandas', 'fullpos._fullpos_rs'} & set(sys.modules))\n"
        "assert not blocked, f'eager imports detected: {blocked}'\n"
        "assert 'vertical_conservative_remap' in fullpos.__all__\n"
        "assert 'vertical_conservative_remap' in fullpos.vertical.__all__\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    if _HAS_NATIVE:
        code_np = (
            "import sys, numpy as np\n"
            "from fullpos import vertical_conservative_remap\n"
            "q = np.ones((4, 5), dtype=np.float64)\n"
            "p_s = np.linspace(0.0, 100_000.0, 6)\n"
            "p_t = np.linspace(0.0, 100_000.0, 4)\n"
            "out = vertical_conservative_remap(q, p_s, p_t)\n"
            "assert out.shape == (4, 3)\n"
            "blocked = sorted({'xarray', 'pandas'} & set(sys.modules))\n"
            "assert not blocked, f'xarray/pandas imported on NumPy path: {blocked}'\n"
        )
        proc_np = subprocess.run(
            [sys.executable, "-c", code_np], capture_output=True, text=True, check=False
        )
        assert proc_np.returncode == 0, proc_np.stderr
