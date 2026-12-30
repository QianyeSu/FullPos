"""Tests for ECMWF MIR CesaroSummationFilter, Bandpass filter, and kinetic_energy_spectrum()."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

import fullpos
from fullpos import (
    _ectrans,
    _fullpos_rs,
    bandpass_spectral_filter,
    capabilities,
    cesaro_filter_profile,
    cesaro_summation_filter,
    kinetic_energy_spectrum,
    spectral_fit,
    spectral_synthesis,
    spectral_vordiv,
    spectral_wind_synthesis,
    stretched_map_factor,
)
from fullpos.grids import gaussian_latitudes, octahedral_pl, parse_grid

RA = 6_371_229.0


def _pl_for(grid_name: str) -> np.ndarray:
    grid = parse_grid(grid_name)
    if grid.pl is None:
        return np.full(grid.nlat, grid.work_nlon, dtype=np.int32)
    return np.asarray(grid.pl, dtype=np.int32)


def _mir_cesaro_profile_ref(ntrunc: int, k: float = 2.0, tmin: int = 1) -> np.ndarray:
    """Verbatim Python reference of ecmwf/mir CesaroSummationFilter.cc."""
    filt = np.ones(ntrunc + 1, dtype=np.float64)
    for n in range(tmin, ntrunc + 1):
        a = float(ntrunc - n + 1)
        f = filt[n - 1]
        filt[n] = (f * a) / (a + k)
    return filt


def _mir_cesaro_spectral_ref(
    coeffs: np.ndarray, ntrunc: int, k: float = 2.0, tmin: int = 1
) -> np.ndarray:
    """Verbatim Python reference of ecmwf/mir CesaroSummationFilter::execute."""
    filt = _mir_cesaro_profile_ref(ntrunc, k=k, tmin=tmin)
    arr = np.asarray(coeffs, dtype=np.float64)
    lead = arr.shape[:-1]
    flat = arr.reshape((-1, arr.shape[-1])).copy()
    for d in range(flat.shape[0]):
        pos = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                flat[d, pos] *= filt[n]
                flat[d, pos + 1] *= filt[n]
                pos += 2
    return flat.reshape(lead + (arr.shape[-1],))


def _mir_bandpass_spectral_ref(
    coeffs: np.ndarray,
    ntrunc: int,
    min_m: int,
    max_m: int,
    min_n: int,
    max_n: int,
) -> np.ndarray:
    """Verbatim Python reference of ecmwf/mir Bandpass::execute."""
    arr = np.asarray(coeffs)
    lead = arr.shape[:-1]
    flat = arr.reshape((-1, arr.shape[-1]))
    out = np.zeros_like(flat)
    for d in range(flat.shape[0]):
        j = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                if min_m <= m <= max_m and min_n <= n <= max_n:
                    out[d, j] = flat[d, j]
                    out[d, j + 1] = flat[d, j + 1]
                j += 2
    return out.reshape(lead + (arr.shape[-1],))


def _synthetic_scalar_coeffs(
    ntrunc: int, nfield: int, *, dtype=np.float64
) -> np.ndarray:
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    coeffs = np.zeros((nfield, nspec2), dtype=np.float64)
    for f in range(nfield):
        pos = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                phase = 0.61 * (f + 1) + 0.37 * m + 0.23 * n
                coeffs[f, pos] = np.sin(phase) / (n + 1.0)
                if m > 0:
                    coeffs[f, pos + 1] = np.cos(phase) / (n + 1.0)
                pos += 2
    return coeffs.astype(dtype, copy=False)


def _synthetic_vordiv(
    ntrunc: int, nfield: int, *, dtype=np.float64
) -> tuple[np.ndarray, np.ndarray]:
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    vor = np.zeros((nfield, nspec2), dtype=np.float64)
    div = np.zeros((nfield, nspec2), dtype=np.float64)
    for f in range(nfield):
        pos = 0
        for m in range(ntrunc + 1):
            for n in range(m, ntrunc + 1):
                if n >= 1:
                    scale = 1.0e-5 / (n * n + 1.0)
                    phase = 0.73 * (f + 1) + 0.41 * m + 0.19 * n
                    vor[f, pos] = scale * np.sin(phase)
                    div[f, pos] = 0.65 * scale * np.cos(1.3 * phase)
                    if m > 0:
                        vor[f, pos + 1] = scale * np.cos(0.9 * phase)
                        div[f, pos + 1] = 0.65 * scale * np.sin(1.1 * phase)
                pos += 2
    return vor.astype(dtype, copy=False), div.astype(dtype, copy=False)


def _grid_global_mean_ke(u: np.ndarray, v: np.ndarray, grid_name: str) -> np.ndarray:
    grid = parse_grid(grid_name)
    _, weights_std = np.polynomial.legendre.leggauss(grid.nlat)
    weights = (0.5 * weights_std)[::-1]
    u_flat = np.asarray(u, dtype=np.float64).reshape((-1, grid.size))
    v_flat = np.asarray(v, dtype=np.float64).reshape((-1, grid.size))
    pl = _pl_for(grid_name)
    out = np.zeros(u_flat.shape[0], dtype=np.float64)
    for f in range(u_flat.shape[0]):
        acc = 0.0
        off = 0
        for jgl, nlon in enumerate(pl):
            n = int(nlon)
            ur = u_flat[f, off : off + n]
            vr = v_flat[f, off : off + n]
            acc += weights[jgl] * float(np.mean(0.5 * (ur * ur + vr * vr)))
            off += n
        out[f] = acc
    return out


# ---------------------------------------------------------------------------
# 1. CesaroSummationFilter tests
# ---------------------------------------------------------------------------


def test_cesaro_filter_profile_exact_mir_recurrence_and_validation() -> None:
    for ntrunc, k, tmin in [
        (4, 2.0, 1),
        (15, 2.0, 1),
        (15, 0.0, 1),
        (15, 1.5, 5),
        (8, 3.0, 8),
    ]:
        got = cesaro_filter_profile(ntrunc, k=k, tmin=tmin)
        ref = _mir_cesaro_profile_ref(ntrunc, k=k, tmin=tmin)
        assert got.dtype == np.float64
        assert got.shape == (ntrunc + 1,)
        np.testing.assert_array_equal(got, ref)

    # Validation errors.
    with pytest.raises(ValueError):
        cesaro_filter_profile(10, k=-0.5)
    with pytest.raises(ValueError):
        cesaro_filter_profile(10, k=float("nan"))
    with pytest.raises(ValueError):
        cesaro_filter_profile(10, k=float("inf"))
    with pytest.raises(ValueError):
        cesaro_filter_profile(10, tmin=0)
    with pytest.raises(ValueError):
        cesaro_filter_profile(10, tmin=11)
    with pytest.raises(ValueError):
        cesaro_filter_profile(0, tmin=1)
    with pytest.raises(ValueError):
        cesaro_filter_profile(-1, tmin=1)


def test_cesaro_summation_filter_spectral_paths_and_dtypes() -> None:
    ntrunc = 15
    coeffs = _synthetic_scalar_coeffs(ntrunc, 6, dtype=np.float64)

    # 1D and 2D bit-exact parity against MIR reference.
    ref_2d = _mir_cesaro_spectral_ref(coeffs, ntrunc, k=2.0, tmin=3)
    got_2d = cesaro_summation_filter(coeffs, k=2.0, tmin=3)
    assert got_2d.dtype == np.float64
    np.testing.assert_array_equal(got_2d, ref_2d)

    got_1d = cesaro_summation_filter(coeffs[0], k=2.0, tmin=3)
    assert got_1d.shape == (coeffs.shape[1],)
    np.testing.assert_array_equal(got_1d, ref_2d[0])

    # 3D batch & non-trailing axis.
    c3 = coeffs.reshape((2, 3, -1))
    got_3d = cesaro_summation_filter(c3, k=2.0, tmin=3)
    np.testing.assert_array_equal(got_3d, ref_2d.reshape((2, 3, -1)))

    c3_perm = np.moveaxis(c3, -1, 1)
    got_perm = cesaro_summation_filter(c3_perm, k=2.0, tmin=3, axis=1)
    assert got_perm.shape == c3_perm.shape
    np.testing.assert_array_equal(np.moveaxis(got_perm, 1, -1), got_3d)

    # Native float32 and Fortran-contiguous safety.
    c_f32 = coeffs.astype(np.float32)
    got_f32 = cesaro_summation_filter(c_f32, k=2.0, tmin=3)
    assert got_f32.dtype == np.float32
    np.testing.assert_allclose(got_f32, ref_2d, rtol=1.0e-6, atol=1.0e-6)

    c_fortran = np.asfortranarray(coeffs)
    assert not c_fortran.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        _fullpos_rs.apply_cesaro_spectral(c_fortran, ntrunc, 2.0, 3),
        ref_2d,
    )

    # Spectral xarray.DataArray (grid=None, no GRIB attrs).
    da_spec = xr.DataArray(
        c3, dims=("time", "level", "coeff"), attrs={"source": "test"}
    )
    da_out = cesaro_summation_filter(da_spec, k=2.0, tmin=3)
    assert isinstance(da_out, xr.DataArray)
    assert da_out.dims == da_spec.dims
    assert da_out.attrs["source"] == "test"
    np.testing.assert_array_equal(da_out.values, got_3d)


@pytest.mark.parametrize("grid_name,ntrunc", [("F16", 15), ("O16", 15)])
def test_cesaro_summation_filter_gridpoint_and_xarray(
    grid_name: str, ntrunc: int
) -> None:
    coeffs = _synthetic_scalar_coeffs(ntrunc, 4, dtype=np.float64)
    gp = spectral_synthesis(coeffs, grid=grid_name, ntrunc=ntrunc)
    axis = -1 if grid_name.startswith("O") else (-2, -1)

    fused = cesaro_summation_filter(
        gp, grid=grid_name, ntrunc=ntrunc, k=2.0, tmin=2, axis=axis, chunk_size=2
    )
    ref_coeffs = cesaro_summation_filter(coeffs, k=2.0, tmin=2, ntrunc=ntrunc)
    ref_gp = spectral_synthesis(ref_coeffs, grid=grid_name, ntrunc=ntrunc)

    assert fused.shape == gp.shape
    assert fused.dtype == np.float64
    scale = float(np.max(np.abs(gp)))
    assert float(np.max(np.abs(fused - ref_gp))) / scale < 1.0e-12
    assert float(np.std(fused)) < float(np.std(gp))

    # Native float32 gridpoint path.
    fused_f32 = cesaro_summation_filter(
        gp.astype(np.float32),
        grid=grid_name,
        ntrunc=ntrunc,
        k=2.0,
        tmin=2,
        axis=axis,
        chunk_size=2,
    )
    assert fused_f32.dtype == np.float32
    assert float(np.max(np.abs(fused_f32.astype(np.float64) - fused))) / scale < 1.0e-5

    # DataArray gridpoint path (explicit grid and GRIB-inferred grid for O16).
    if grid_name == "F16":
        da = xr.DataArray(gp, dims=("level", "latitude", "longitude"))
        da_out = cesaro_summation_filter(da, grid="F16", ntrunc=ntrunc, k=2.0, tmin=2)
    else:
        da = xr.DataArray(
            gp,
            dims=("level", "values"),
            attrs={
                "GRIB_gridType": "reduced_gg",
                "GRIB_N": 16,
                "GRIB_pl": octahedral_pl(16),
            },
        )
        da_out = cesaro_summation_filter(da, ntrunc=ntrunc, k=2.0, tmin=2)
    assert isinstance(da_out, xr.DataArray)
    assert "cesaro_summation_filter" in da_out.attrs["history"]
    np.testing.assert_allclose(da_out.values, fused, rtol=1.0e-13, atol=1.0e-13)

    # Missing-value policy enforcement.
    gp_nan = gp.copy()
    gp_nan.reshape(-1)[0] = np.nan
    with pytest.raises(ValueError, match="requires finite input"):
        cesaro_summation_filter(gp_nan, grid=grid_name, ntrunc=ntrunc, axis=axis)


# ---------------------------------------------------------------------------
# 2. Bandpass filter tests
# ---------------------------------------------------------------------------


def test_bandpass_spectral_filter_spectral_paths_and_edge_cases() -> None:
    ntrunc = 15
    coeffs = _synthetic_scalar_coeffs(ntrunc, 6, dtype=np.float64)

    for min_m, max_m, min_n, max_n in [
        (0, None, 0, None),
        (2, 7, 4, 11),
        (3, 3, 5, 5),
        (0, 0, 1, 1),
        (10, 14, 0, 5),  # empty band
    ]:
        hi_m = ntrunc if max_m is None else max_m
        hi_n = ntrunc if max_n is None else max_n
        ref = _mir_bandpass_spectral_ref(coeffs, ntrunc, min_m, hi_m, min_n, hi_n)
        got = bandpass_spectral_filter(
            coeffs, min_m=min_m, max_m=max_m, min_n=min_n, max_n=max_n
        )
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, ref)

    # 1D, 3D, non-trailing axis, f32, and F-contiguous safety.
    ref_band = _mir_bandpass_spectral_ref(coeffs, ntrunc, 2, 7, 4, 11)
    np.testing.assert_array_equal(
        bandpass_spectral_filter(coeffs[0], min_m=2, max_m=7, min_n=4, max_n=11),
        ref_band[0],
    )
    c3 = coeffs.reshape((2, 3, -1))
    c3_perm = np.moveaxis(c3, -1, 0)
    got_perm = bandpass_spectral_filter(
        c3_perm, min_m=2, max_m=7, min_n=4, max_n=11, axis=0
    )
    np.testing.assert_array_equal(
        np.moveaxis(got_perm, 0, -1), ref_band.reshape((2, 3, -1))
    )

    c_f32 = coeffs.astype(np.float32)
    got_f32 = bandpass_spectral_filter(c_f32, min_m=2, max_m=7, min_n=4, max_n=11)
    assert got_f32.dtype == np.float32
    np.testing.assert_array_equal(
        got_f32,
        _mir_bandpass_spectral_ref(c_f32, ntrunc, 2, 7, 4, 11),
    )

    c_fortran = np.asfortranarray(coeffs)
    assert not c_fortran.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        _fullpos_rs.apply_bandpass_spectral(c_fortran, ntrunc, 2, 7, 4, 11),
        ref_band,
    )

    # Spectral xarray.DataArray.
    da_spec = xr.DataArray(c3, dims=("time", "level", "coeff"))
    da_out = bandpass_spectral_filter(da_spec, min_m=2, max_m=7, min_n=4, max_n=11)
    assert isinstance(da_out, xr.DataArray)
    np.testing.assert_array_equal(da_out.values, ref_band.reshape((2, 3, -1)))

    # Invalid bounds raise ValueError.
    with pytest.raises(ValueError):
        bandpass_spectral_filter(coeffs, min_m=6, max_m=4)
    with pytest.raises(ValueError):
        bandpass_spectral_filter(coeffs, min_m=0, max_m=ntrunc + 1)
    with pytest.raises(ValueError):
        bandpass_spectral_filter(coeffs, min_n=8, max_n=3)
    with pytest.raises(ValueError):
        bandpass_spectral_filter(coeffs, min_n=0, max_n=ntrunc + 1)
    with pytest.raises(ValueError):
        bandpass_spectral_filter(coeffs, min_m=-1)


@pytest.mark.parametrize("grid_name,ntrunc", [("F16", 15), ("O16", 15)])
def test_bandpass_spectral_filter_fused_gridpoint_and_xarray(
    grid_name: str, ntrunc: int
) -> None:
    coeffs = _synthetic_scalar_coeffs(ntrunc, 4, dtype=np.float64)
    gp = spectral_synthesis(coeffs, grid=grid_name, ntrunc=ntrunc)
    axis = -1 if grid_name.startswith("O") else (-2, -1)
    scale = float(np.max(np.abs(gp)))

    for min_m, max_m, min_n, max_n in [
        (0, ntrunc, 0, ntrunc),
        (2, 7, 4, 11),
        (3, 3, 3, 3),
        (3, 3, 4, 4),
        (0, 0, 1, 1),
        (10, 15, 10, 15),
        (10, 12, 0, 5),
    ]:
        fused = bandpass_spectral_filter(
            gp,
            min_m=min_m,
            max_m=max_m,
            min_n=min_n,
            max_n=max_n,
            grid=grid_name,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=2,
        )
        fitted = spectral_fit(gp, grid=grid_name, ntrunc=ntrunc, axis=axis)
        masked = bandpass_spectral_filter(
            fitted, min_m=min_m, max_m=max_m, min_n=min_n, max_n=max_n, ntrunc=ntrunc
        )
        ref = spectral_synthesis(masked, grid=grid_name, ntrunc=ntrunc)
        assert fused.shape == gp.shape
        assert fused.dtype == np.float64
        assert float(np.max(np.abs(fused - ref))) / scale < 1.0e-12

    # Native float32 parity.
    fused_f64 = bandpass_spectral_filter(
        gp,
        min_m=2,
        max_m=7,
        min_n=4,
        max_n=11,
        grid=grid_name,
        ntrunc=ntrunc,
        axis=axis,
    )
    fused_f32 = bandpass_spectral_filter(
        gp.astype(np.float32),
        min_m=2,
        max_m=7,
        min_n=4,
        max_n=11,
        grid=grid_name,
        ntrunc=ntrunc,
        axis=axis,
    )
    assert fused_f32.dtype == np.float32
    assert (
        float(np.max(np.abs(fused_f32.astype(np.float64) - fused_f64))) / scale < 1.0e-5
    )

    # DataArray gridpoint path.
    if grid_name == "F16":
        da = xr.DataArray(gp, dims=("level", "latitude", "longitude"))
        da_out = bandpass_spectral_filter(
            da, min_m=2, max_m=7, min_n=4, max_n=11, grid="F16", ntrunc=ntrunc
        )
    else:
        da = xr.DataArray(
            gp,
            dims=("level", "values"),
            attrs={
                "GRIB_gridType": "reduced_gg",
                "GRIB_N": 16,
                "GRIB_pl": octahedral_pl(16),
            },
        )
        da_out = bandpass_spectral_filter(
            da, min_m=2, max_m=7, min_n=4, max_n=11, ntrunc=ntrunc
        )
    assert isinstance(da_out, xr.DataArray)
    assert "bandpass_spectral_filter" in da_out.attrs["history"]
    np.testing.assert_allclose(da_out.values, fused_f64, rtol=1.0e-13, atol=1.0e-13)


# ---------------------------------------------------------------------------
# 3. kinetic_energy_spectrum() tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid_name,ntrunc", [("F16", 15), ("O16", 15), ("O32", 31)])
def test_kinetic_energy_spectrum_exact_parseval_and_decomposition(
    grid_name: str, ntrunc: int
) -> None:
    vor_s, div_s = _synthetic_vordiv(ntrunc, 4, dtype=np.float64)
    zero_s = np.zeros_like(vor_s)
    axis = -1 if grid_name.startswith("O") else (-2, -1)

    # 1. Mixed rotational + divergent wind.
    u, v = spectral_wind_synthesis(vor_s, div_s, grid=grid_name, ntrunc=ntrunc)
    mean_ke = _grid_global_mean_ke(u, v, grid_name)

    ke_spec = kinetic_energy_spectrum(vor_s, div_s, ntrunc=ntrunc, spectral_input=True)
    ke_grid = kinetic_energy_spectrum(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=2
    )

    assert set(ke_spec) == {"wavenumber", "total", "rotational", "divergent"}
    assert set(ke_grid) == {"wavenumber", "total", "rotational", "divergent"}
    np.testing.assert_array_equal(
        ke_spec["wavenumber"], np.arange(ntrunc + 1, dtype=np.int64)
    )
    np.testing.assert_array_equal(
        ke_grid["wavenumber"], np.arange(ntrunc + 1, dtype=np.int64)
    )

    for res in (ke_spec, ke_grid):
        assert res["total"].shape == (4, ntrunc + 1)
        assert res["rotational"].shape == (4, ntrunc + 1)
        assert res["divergent"].shape == (4, ntrunc + 1)
        assert res["total"].dtype == np.float64
        np.testing.assert_array_equal(res["total"][:, 0], 0.0)
        np.testing.assert_array_equal(res["rotational"][:, 0], 0.0)
        np.testing.assert_array_equal(res["divergent"][:, 0], 0.0)
        # Bit-exact E_tot == E_rot + E_div.
        np.testing.assert_array_equal(
            res["total"], res["rotational"] + res["divergent"]
        )
        # Exact Parseval conservation (< 1e-13 relative).
        rel_err = np.abs(np.sum(res["total"], axis=-1) - mean_ke) / mean_ke
        assert float(np.max(rel_err)) < 1.0e-13

    # Fused gridpath matches spectral_vordiv -> kinetic_energy_spectrum bit-exact
    # in f64 when given the same chunk size, and within 1e-13 across different
    # GEMM chunk sizes (different BLAS/faer SIMD blocking on ARM64 vs x86_64).
    vor_rt_c2, div_rt_c2 = spectral_vordiv(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=2
    )
    ke_rt_c2 = kinetic_energy_spectrum(
        vor_rt_c2, div_rt_c2, ntrunc=ntrunc, spectral_input=True
    )
    np.testing.assert_array_equal(ke_grid["total"], ke_rt_c2["total"])
    np.testing.assert_array_equal(ke_grid["rotational"], ke_rt_c2["rotational"])
    np.testing.assert_array_equal(ke_grid["divergent"], ke_rt_c2["divergent"])

    vor_rt, div_rt = spectral_vordiv(u, v, grid=grid_name, ntrunc=ntrunc, axis=axis)
    ke_rt = kinetic_energy_spectrum(vor_rt, div_rt, ntrunc=ntrunc, spectral_input=True)
    np.testing.assert_allclose(
        ke_grid["total"], ke_rt["total"], rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_allclose(
        ke_grid["rotational"], ke_rt["rotational"], rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_allclose(
        ke_grid["divergent"], ke_rt["divergent"], rtol=1.0e-13, atol=1.0e-13
    )

    # 2. Pure rotational wind: E_div == 0 (< 1e-24 rel), Parseval < 1e-13.
    u_rot, v_rot = spectral_wind_synthesis(vor_s, zero_s, grid=grid_name, ntrunc=ntrunc)
    ke_rot_gp = _grid_global_mean_ke(u_rot, v_rot, grid_name)
    pr = kinetic_energy_spectrum(u_rot, v_rot, grid=grid_name, ntrunc=ntrunc, axis=axis)
    assert (
        float(np.max(np.abs(np.sum(pr["total"], axis=-1) - ke_rot_gp) / ke_rot_gp))
        < 1.0e-13
    )
    assert float(np.max(np.sum(pr["divergent"], axis=-1) / ke_rot_gp)) < 1.0e-24

    # 3. Pure divergent wind: E_rot == 0 (< 1e-24 rel), Parseval < 1e-13.
    u_div, v_div = spectral_wind_synthesis(zero_s, div_s, grid=grid_name, ntrunc=ntrunc)
    ke_div_gp = _grid_global_mean_ke(u_div, v_div, grid_name)
    pd = kinetic_energy_spectrum(u_div, v_div, grid=grid_name, ntrunc=ntrunc, axis=axis)
    assert (
        float(np.max(np.abs(np.sum(pd["total"], axis=-1) - ke_div_gp) / ke_div_gp))
        < 1.0e-13
    )
    assert float(np.max(np.sum(pd["rotational"], axis=-1) / ke_div_gp)) < 1.0e-24


def test_kinetic_energy_spectrum_analytic_nd_f32_stretched_and_fortran() -> None:
    # 1. Analytic solid-body rotation: u = u0 * cos(lat), v = 0 => E_rot[1] = u0^2 / 3.
    grid = parse_grid("F16")
    lats_rad = np.deg2rad(gaussian_latitudes(grid.nlat))
    u0 = 24.0
    u_sb = np.broadcast_to(
        (u0 * np.cos(lats_rad))[:, None], (grid.nlat, grid.work_nlon)
    ).copy()
    v_sb = np.zeros_like(u_sb)
    ke_sb = kinetic_energy_spectrum(u_sb, v_sb, grid="F16", ntrunc=15)
    assert ke_sb["total"].shape == (16,)
    exact_ke = (u0 * u0) / 3.0
    np.testing.assert_allclose(ke_sb["rotational"][1], exact_ke, rtol=1.0e-13)
    np.testing.assert_allclose(ke_sb["total"][1], exact_ke, rtol=1.0e-13)
    assert float(np.max(ke_sb["divergent"])) < 1.0e-24
    assert float(np.max(np.delete(ke_sb["rotational"], 1))) < 1.0e-24

    # 2. 4D batch (time=2, level=3, lat=32, lon=64) + non-trailing axis + float32.
    ntrunc = 15
    vor_s, div_s = _synthetic_vordiv(ntrunc, 6, dtype=np.float64)
    u3, v3 = spectral_wind_synthesis(vor_s, div_s, grid="F16", ntrunc=ntrunc)
    u4 = u3.reshape((2, 3, 32, 64))
    v4 = v3.reshape((2, 3, 32, 64))
    ke4 = kinetic_energy_spectrum(u4, v4, grid="F16", ntrunc=ntrunc, chunk_size=2)
    assert ke4["total"].shape == (2, 3, 16)

    u_perm = np.transpose(u4, (2, 0, 1, 3))
    v_perm = np.transpose(v4, (2, 0, 1, 3))
    ke_perm = kinetic_energy_spectrum(
        u_perm, v_perm, grid="F16", ntrunc=ntrunc, axis=(0, 3), chunk_size=2
    )
    assert ke_perm["total"].shape == (2, 3, 16)
    np.testing.assert_array_equal(ke_perm["total"], ke4["total"])

    ke_f32 = kinetic_energy_spectrum(
        u4.astype(np.float32), v4.astype(np.float32), grid="F16", ntrunc=ntrunc
    )
    assert ke_f32["total"].dtype == np.float64
    peak = float(np.max(ke4["total"]))
    assert float(np.max(np.abs(ke_f32["total"] - ke4["total"]))) / peak < 1.0e-5

    # 3. Stretched map factor gm / rstret parity.
    rstret = 1.6
    gm_2d = stretched_map_factor("F16", rstret)
    u_phys = u3 * gm_2d[None, :, :]
    v_phys = v3 * gm_2d[None, :, :]
    ke_r = kinetic_energy_spectrum(
        u_phys, v_phys, grid="F16", ntrunc=ntrunc, rstret=rstret
    )
    ke_gm = kinetic_energy_spectrum(u_phys, v_phys, grid="F16", ntrunc=ntrunc, gm=gm_2d)
    for key in ("total", "rotational", "divergent"):
        np.testing.assert_allclose(ke_r[key], ke_gm[key], rtol=1.0e-13, atol=1.0e-20)

    # 4. Direct PyO3 F-contiguous safety.
    pl = _pl_for("F16")
    vor_f = np.asfortranarray(vor_s)
    div_f = np.asfortranarray(div_s)
    u_flat_f = np.asfortranarray(u3.reshape((6, -1)))
    v_flat_f = np.asfortranarray(v3.reshape((6, -1)))
    s_c = _fullpos_rs.kinetic_energy_spectrum_spectral(vor_s, div_s, ntrunc)
    s_f = _fullpos_rs.kinetic_energy_spectrum_spectral(vor_f, div_f, ntrunc)
    g_c = _fullpos_rs.kinetic_energy_spectrum_grid(
        u3.reshape((6, -1)), v3.reshape((6, -1)), pl, ntrunc
    )
    g_f = _fullpos_rs.kinetic_energy_spectrum_grid(u_flat_f, v_flat_f, pl, ntrunc)
    for key in ("wavenumber", "total", "rotational", "divergent"):
        np.testing.assert_array_equal(s_f[key], s_c[key])
        np.testing.assert_array_equal(g_f[key], g_c[key])


# ---------------------------------------------------------------------------
# 4. Lazy import (PEP 562) & public API export tests
# ---------------------------------------------------------------------------


def test_pep562_lazy_import_and_exports() -> None:
    expected = {
        "cesaro_filter_profile",
        "cesaro_summation_filter",
        "bandpass_spectral_filter",
        "kinetic_energy_spectrum",
    }
    assert expected.issubset(set(fullpos.__all__))
    assert {
        "apply_bandpass_spectral",
        "apply_cesaro_spectral",
        "bandpass_filter_fused",
        "cesaro_filter_profile",
        "kinetic_energy_spectrum_grid",
        "kinetic_energy_spectrum_spectral",
    }.issubset(set(_ectrans.__all__))

    cap = capabilities()
    assert cap["spectral"]["kinetic_energy_spectrum"] == "native"
    assert cap["filtering"]["cesaro_summation_filter"] == "native"
    assert cap["filtering"]["bandpass_spectral_filter"] == "native"

    # Fresh-subprocess PEP 562 check: `import fullpos` must NOT eagerly load numpy/xarray/_fullpos_rs.
    code = (
        "import sys, fullpos; "
        "heavy = [m for m in ('numpy', 'xarray', 'pandas', 'fullpos._fullpos_rs', 'fullpos._ectrans') "
        "if m in sys.modules]; "
        "assert not heavy, f'eagerly imported: {heavy}'; "
        "assert {'cesaro_filter_profile', 'cesaro_summation_filter', "
        "'bandpass_spectral_filter', 'kinetic_energy_spectrum'}.issubset(set(fullpos.__all__)); "
        "from fullpos.spectral import cesaro_filter_profile, cesaro_summation_filter, "
        "bandpass_spectral_filter, kinetic_energy_spectrum; "
        "assert callable(cesaro_filter_profile) and callable(cesaro_summation_filter); "
        "assert callable(bandpass_spectral_filter) and callable(kinetic_energy_spectrum)"
    )
    env = dict(os.environ)
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, (
        f"subprocess failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    )
