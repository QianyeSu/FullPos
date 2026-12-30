from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    bandpass_spectral_filter,
    cesaro_summation_filter,
    fpuv2kp,
    helmholtz_decomposition,
    kinetic_energy_spectrum,
    register_xarray_accessor,
    spectral_filter,
    spectral_fit,
    spectral_fit_values,
    spectral_regrid,
    spectral_streamfunction_velocity_potential,
    spectral_synthesis,
    spectral_synthesis_values,
    spectral_vordiv,
    spectral_wind_synthesis,
)
from fullpos._vertical.diagnostics import _normalize_ntrunc
from fullpos.grids import classic_reduced_grid_from_pl, parse_grid
from fullpos.spectral import (
    spectral_fit_batch,
    spectral_fit_chunks,
    spectral_regrid_batch,
    spectral_synthesis_batch,
    spectral_synthesis_chunks,
)


def _synthetic_scalar_coeffs(
    ntrunc: int, nfield: int = 1, *, dtype=np.float64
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


def _synthetic_vordiv_coeffs(
    ntrunc: int, nfield: int = 1, *, dtype=np.float64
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


def _sparse_high_wavenumber_coeffs(
    ntrunc: int, active_ns: tuple[int, ...]
) -> np.ndarray:
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    coeffs = np.zeros(nspec2, dtype=np.float64)
    active = set(active_ns)
    pos = 0
    for m in range(ntrunc + 1):
        for n in range(m, ntrunc + 1):
            if n in active and (m == 0 or m in (1, 17, 120, n // 2, n)):
                phase = 0.31 * m + 0.19 * n
                coeffs[pos] = np.sin(phase) / (n + 1.0)
                if m > 0:
                    coeffs[pos + 1] = np.cos(phase) / (n + 1.0)
            pos += 2
    return coeffs


def _sparse_high_wavenumber_vordiv(
    ntrunc: int, active_ns: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    vor = np.zeros(nspec2, dtype=np.float64)
    div = np.zeros(nspec2, dtype=np.float64)
    active = set(active_ns)
    pos = 0
    for m in range(ntrunc + 1):
        for n in range(m, ntrunc + 1):
            if n >= 1 and n in active and (m == 0 or m in (1, 17, 120, n // 2, n)):
                scale = 1.0e-5 / (n + 10.0)
                phase = 0.43 * m + 0.27 * n
                vor[pos] = scale * np.sin(phase)
                div[pos] = 0.6 * scale * np.cos(1.2 * phase)
                if m > 0:
                    vor[pos + 1] = scale * np.cos(0.8 * phase)
                    div[pos + 1] = 0.6 * scale * np.sin(1.1 * phase)
            pos += 2
    return vor, div


def _grid_global_mean_ke(u: np.ndarray, v: np.ndarray, grid_name: str) -> np.ndarray:
    grid = parse_grid(grid_name)
    _, weights_std = np.polynomial.legendre.leggauss(grid.nlat)
    weights = (0.5 * weights_std)[::-1]
    u_flat = np.asarray(u, dtype=np.float64).reshape((-1, grid.size))
    v_flat = np.asarray(v, dtype=np.float64).reshape((-1, grid.size))
    pl = (
        np.full(grid.nlat, grid.work_nlon, dtype=np.int64)
        if grid.pl is None
        else np.asarray(grid.pl, dtype=np.int64)
    )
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


@pytest.mark.parametrize("grid_name", ["F32", "O32"])
def test_ntrunc_none_remains_backward_compatible_default(grid_name: str) -> None:
    grid = parse_grid(grid_name)
    default_ntrunc = grid.n - 1
    expected_nspec2 = (default_ntrunc + 1) * (default_ntrunc + 2)
    shape = (grid.size,) if grid.is_reduced else (grid.nlat, grid.work_nlon)
    rng = np.random.default_rng(123)
    field = rng.normal(size=shape)
    u = rng.normal(size=shape)
    v = rng.normal(size=shape)

    assert _normalize_ntrunc(grid, None) == default_ntrunc
    assert spectral_fit_values(field, grid=grid_name).shape == (expected_nspec2,)
    assert spectral_fit(field, grid=grid_name).shape == (expected_nspec2,)
    assert spectral_fit_batch(field.reshape(1, -1), grid=grid_name).shape == (
        1,
        expected_nspec2,
    )
    assert spectral_fit_chunks(field.reshape(1, -1), grid=grid_name).shape == (
        1,
        expected_nspec2,
    )

    vor_s, div_s = spectral_vordiv(u, v, grid=grid_name)
    assert vor_s.shape == (expected_nspec2,)
    assert div_s.shape == (expected_nspec2,)

    ke = kinetic_energy_spectrum(u, v, grid=grid_name)
    assert ke["wavenumber"].shape == (default_ntrunc + 1,)

    # Inverse synthesis with ntrunc=None infers ntrunc from nspec2 (both default and explicit high trunc).
    c_default = _synthetic_scalar_coeffs(default_ntrunc, 1)
    assert spectral_synthesis_values(c_default[0], grid=grid_name).shape == shape
    c_linear = _synthetic_scalar_coeffs(grid.nlat - 1, 1)
    assert spectral_synthesis_values(c_linear[0], grid=grid_name).shape == shape


@pytest.mark.parametrize(
    "grid_name,ntrunc", [("F32", 42), ("F32", 63), ("O32", 42), ("O32", 63)]
)
def test_explicit_cubic_and_linear_ntrunc_roundtrips_f32_and_f64(
    grid_name: str, ntrunc: int
) -> None:
    grid = parse_grid(grid_name)
    axis = -1 if grid.is_reduced else (-2, -1)
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    if not grid.is_reduced:
        tol_scalar = 1.0e-13
        tol_wind = 1.0e-12
    elif ntrunc <= 42:
        tol_scalar = 1.0e-8
        tol_wind = 1.0e-7
    else:
        tol_scalar = 5.0e-2
        tol_wind = 5.0e-2

    # 1. Scalar fit <-> synthesis across all public wrappers in f64 and f32.
    coeffs = _synthetic_scalar_coeffs(ntrunc, 2, dtype=np.float64)
    gp_batch = spectral_synthesis_batch(coeffs, grid=grid_name, ntrunc=ntrunc)
    rt_batch = spectral_fit_batch(
        gp_batch.reshape((2, -1)), grid=grid_name, ntrunc=ntrunc
    )
    assert rt_batch.shape == (2, nspec2)
    scale_c = float(np.max(np.abs(coeffs)))
    assert float(np.max(np.abs(rt_batch - coeffs))) / scale_c < tol_scalar

    gp_chunks = spectral_synthesis_chunks(
        coeffs, grid=grid_name, ntrunc=ntrunc, chunk_size=1
    )
    rt_chunks = spectral_fit_chunks(
        gp_chunks.reshape((2, -1)), grid=grid_name, ntrunc=ntrunc, chunk_size=1
    )
    np.testing.assert_allclose(rt_chunks, rt_batch, rtol=1.0e-13, atol=1.0e-13)

    gp_1 = spectral_synthesis_values(coeffs[0], grid=grid_name, ntrunc=ntrunc)
    rt_1 = spectral_fit_values(gp_1, grid=grid_name, ntrunc=ntrunc)
    assert float(np.max(np.abs(rt_1 - coeffs[0]))) / scale_c < tol_scalar

    coeffs_nd = spectral_fit(
        gp_batch, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=1
    )
    gp_nd = spectral_synthesis(coeffs_nd, grid=grid_name, ntrunc=ntrunc, chunk_size=1)
    scale_gp = float(np.max(np.abs(gp_batch)))
    assert float(np.max(np.abs(gp_nd - gp_batch))) / scale_gp < tol_scalar

    coeffs_f32 = coeffs.astype(np.float32)
    gp_f32 = spectral_synthesis(coeffs_f32, grid=grid_name, ntrunc=ntrunc, chunk_size=1)
    assert gp_f32.dtype == np.float32
    rt_f32 = spectral_fit(
        gp_f32, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=1
    )
    assert rt_f32.dtype == np.float32
    rt_f64_from_f32 = spectral_fit(
        gp_f32.astype(np.float64),
        grid=grid_name,
        ntrunc=ntrunc,
        axis=axis,
        chunk_size=1,
    )
    assert (
        float(np.max(np.abs(rt_f32.astype(np.float64) - rt_f64_from_f32))) / scale_c
        < 1.0e-5
    )

    # 2. spectral_vordiv <-> spectral_wind_synthesis + helmholtz_decomposition + FPUV2KP + KE.
    vor_s, div_s = _synthetic_vordiv_coeffs(ntrunc, 2, dtype=np.float64)
    u, v = spectral_wind_synthesis(vor_s, div_s, grid=grid_name, ntrunc=ntrunc)
    vor_rt, div_rt = spectral_vordiv(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis, chunk_size=1
    )
    assert (
        float(np.max(np.abs(vor_rt - vor_s))) / float(np.max(np.abs(vor_s))) < tol_wind
    )
    assert (
        float(np.max(np.abs(div_rt - div_s))) / float(np.max(np.abs(div_s))) < tol_wind
    )

    u_rt, v_rt = spectral_wind_synthesis(vor_rt, div_rt, grid=grid_name)
    max_u = float(np.max(np.abs(u)))
    max_v = float(np.max(np.abs(v)))
    assert float(np.max(np.abs(u_rt - u))) / max_u < tol_wind
    assert float(np.max(np.abs(v_rt - v))) / max_v < tol_wind

    dec = helmholtz_decomposition(
        u,
        v,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
        axis=axis,
        chunk_size=1,
    )
    assert float(np.max(np.abs(dec["u_rot"] + dec["u_div"] - u))) / max_u < tol_wind
    assert float(np.max(np.abs(dec["v_rot"] + dec["v_div"] - v))) / max_v < tol_wind

    psi_gp, chi_gp = spectral_streamfunction_velocity_potential(
        u, v, grid=grid_name, ntrunc=ntrunc, axis=axis
    )
    assert (
        float(np.max(np.abs(psi_gp - dec["psi"]))) / float(np.max(np.abs(dec["psi"])))
        < 1.0e-12
    )
    assert (
        float(np.max(np.abs(chi_gp - dec["chi"]))) / float(np.max(np.abs(dec["chi"])))
        < 1.0e-12
    )

    kp = fpuv2kp(u, v, grid=grid_name, ntrunc=ntrunc, axis=axis)
    assert (
        float(np.max(np.abs(kp["psi"] - dec["psi"])))
        / float(np.max(np.abs(dec["psi"])))
        < 1.0e-12
    )
    assert (
        float(np.max(np.abs(kp["chi"] - dec["chi"])))
        / float(np.max(np.abs(dec["chi"])))
        < 1.0e-12
    )

    ke_grid = kinetic_energy_spectrum(u, v, grid=grid_name, ntrunc=ntrunc, axis=axis)
    ke_spec = kinetic_energy_spectrum(
        vor_rt, div_rt, ntrunc=ntrunc, spectral_input=True
    )
    np.testing.assert_allclose(
        ke_grid["total"], ke_spec["total"], rtol=1.0e-12, atol=1.0e-20
    )
    mean_ke = _grid_global_mean_ke(u, v, grid_name)
    assert (
        float(np.max(np.abs(np.sum(ke_grid["total"], axis=-1) - mean_ke) / mean_ke))
        < tol_wind
    )

    # f32 Helmholtz & vordiv parity.
    u_f32 = u.astype(np.float32)
    v_f32 = v.astype(np.float32)
    vor_f32, div_f32 = spectral_vordiv(
        u_f32, v_f32, grid=grid_name, ntrunc=ntrunc, axis=axis
    )
    assert vor_f32.dtype == np.float32 and div_f32.dtype == np.float32
    dec_f32 = helmholtz_decomposition(
        u_f32, v_f32, grid=grid_name, ntrunc=ntrunc, axis=axis, include_vordiv=True
    )
    assert dec_f32["u_rot"].dtype == np.float32
    assert (
        float(np.max(np.abs(dec_f32["u_rot"].astype(np.float64) - dec["u_rot"])))
        / max_u
        < 1.0e-5
    )


def test_explicit_ntrunc_filters_regrid_and_xarray_accessors() -> None:
    register_xarray_accessor()
    ntrunc = 42
    coeffs = _synthetic_scalar_coeffs(ntrunc, 2, dtype=np.float64)
    gp = spectral_synthesis(coeffs, grid="F32", ntrunc=ntrunc)

    # spectral_regrid, spectral_filter, cesaro, bandpass
    regrid_out = spectral_regrid_batch(
        gp.reshape((2, -1)), source_grid="F32", target_grid="F32", ntrunc=ntrunc
    )
    assert (
        float(np.max(np.abs(regrid_out - gp.astype(np.float32))))
        / float(np.max(np.abs(gp)))
        < 1.0e-5
    )

    da = xr.DataArray(
        gp,
        dims=("level", "latitude", "longitude"),
        attrs={"GRIB_gridType": "regular_gg", "GRIB_N": 32},
    )
    da_filt = da.fp.spectral_filter(ntrunc)
    np.testing.assert_allclose(da_filt.values, gp, rtol=1.0e-12, atol=1.0e-12)
    assert f"ntrunc={ntrunc}" in da_filt.attrs["history"]

    da_regrid = da.fp.spectral_regrid("F32", ntrunc=ntrunc)
    assert da_regrid.shape == gp.shape

    da_ces = cesaro_summation_filter(da, ntrunc=ntrunc, k=2.0, tmin=2)
    assert da_ces.shape == gp.shape

    da_bp = bandpass_spectral_filter(da, ntrunc=ntrunc, min_n=35, max_n=42)
    assert da_bp.shape == gp.shape
    assert float(np.std(da_bp.values)) > 0.0

    # .fp.kinetic_energy_spectrum on DataArray & Dataset
    vor_s, div_s = _synthetic_vordiv_coeffs(ntrunc, 2, dtype=np.float64)
    u, v = spectral_wind_synthesis(vor_s, div_s, grid="F32", ntrunc=ntrunc)
    attrs = {"GRIB_gridType": "regular_gg", "GRIB_N": 32}
    u_da = xr.DataArray(u, dims=("level", "latitude", "longitude"), attrs=attrs)
    v_da = xr.DataArray(v, dims=("level", "latitude", "longitude"), attrs=attrs)
    ke_da = u_da.fp.kinetic_energy_spectrum(v_da, ntrunc=ntrunc)
    assert ke_da.sizes["wavenumber"] == ntrunc + 1

    ds = xr.Dataset({"u": u_da, "v": v_da})
    ke_ds = ds.fp.kinetic_energy_spectrum(ntrunc=ntrunc)
    np.testing.assert_array_equal(ke_ds["total"].values, ke_da["total"].values)

    # Vertical diagnostics _normalize_ntrunc accepts explicit linear/cubic ntrunc.
    f32 = parse_grid("F32")
    assert _normalize_ntrunc(f32, 42) == 42
    assert _normalize_ntrunc(f32, 63) == 63
    assert spectral_regrid(da, target_grid="F32", ntrunc=63).shape == gp.shape


def test_explicit_ntrunc_validation_bounds_unified() -> None:
    f32 = parse_grid("F32")
    shape = (f32.nlat, f32.work_nlon)
    field = np.zeros(shape, dtype=np.float64)
    u = np.zeros((1, f32.nlat, f32.work_nlon), dtype=np.float64)
    v = np.zeros((1, f32.nlat, f32.work_nlon), dtype=np.float64)

    for bad_ntrunc in (-1, 64):
        nspec2_bad = 2 if bad_ntrunc < 0 else (bad_ntrunc + 1) * (bad_ntrunc + 2)
        c_bad = np.zeros((1, nspec2_bad), dtype=np.float64)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_fit(field, grid="F32", ntrunc=bad_ntrunc)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_fit_values(field, grid="F32", ntrunc=bad_ntrunc)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_synthesis(c_bad, grid="F32", ntrunc=bad_ntrunc)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_synthesis_values(c_bad[0], grid="F32", ntrunc=bad_ntrunc)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_wind_synthesis(c_bad, c_bad, grid="F32", ntrunc=bad_ntrunc)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_vordiv(u, v, grid="F32", ntrunc=bad_ntrunc)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            helmholtz_decomposition(u, v, grid="F32", ntrunc=bad_ntrunc)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_streamfunction_velocity_potential(
                u, v, grid="F32", ntrunc=bad_ntrunc
            )
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            kinetic_energy_spectrum(u, v, grid="F32", ntrunc=bad_ntrunc)
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_regrid_batch(
                field.reshape(1, -1),
                source_grid="F32",
                target_grid="F32",
                ntrunc=bad_ntrunc,
            )
        with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
            spectral_filter(field, grid="F32", ntrunc=bad_ntrunc)

    # spectral_wind_synthesis with ntrunc=None also rejects T64 coefficients on F32.
    c64 = np.zeros((1, 65 * 66), dtype=np.float64)
    with pytest.raises(ValueError, match="ntrunc must be between 0 and 63"):
        spectral_wind_synthesis(c64, c64, grid="F32")

    # Reduced grid with smaller equatorial nloen is bounded by min(nlat - 1, max_nlon // 2 - 1).
    pl_narrow = np.array([12, 16, 20, 24, 24, 20, 16, 12], dtype=np.int64)
    narrow_grid = classic_reduced_grid_from_pl(
        4, pl_narrow
    )  # nlat=8 -> 7, max_nlon=24 -> 11; min=7
    assert _normalize_ntrunc(narrow_grid, 7) == 7
    with pytest.raises(ValueError, match="ntrunc must be between 0 and 7"):
        _normalize_ntrunc(narrow_grid, 8)

    # Symmetric 16-lat grid with max_nlon = 24 -> nlat - 1 = 15, max_nlon // 2 - 1 = 11 -> limit 11.
    sym_pl = np.array(
        [12, 16, 20, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 20, 16, 12], dtype=np.int64
    )
    short_grid = classic_reduced_grid_from_pl(8, sym_pl)
    assert _normalize_ntrunc(short_grid, 11) == 11
    with pytest.raises(ValueError, match="ntrunc must be between 0 and 11"):
        _normalize_ntrunc(short_grid, 12)


@pytest.mark.skipif(
    sys.platform == "darwin" and os.environ.get("FULLPOS_RUN_HEAVY_TESTS") != "1",
    reason="F480 T639 test runs on Linux/HPC compute nodes; set FULLPOS_RUN_HEAVY_TESTS=1 to run on macOS",
)
def test_f480_t639_roundtrip_helmholtz_and_default_invariance() -> None:
    grid_name = "F480"
    ntrunc = 639
    nspec2_t639 = (ntrunc + 1) * (ntrunc + 2)
    nspec2_t479 = 480 * 481

    # 1. Backward-compatible ntrunc=None on F480 still returns T479 shapes.
    zeros_gp = np.zeros((960, 1920), dtype=np.float32)
    assert spectral_fit_values(zeros_gp, grid=grid_name).shape == (nspec2_t479,)

    # 2. Scalar F480 T639 roundtrip with energy explicitly in wavenumbers > 479 (T480..T639).
    coeffs = _sparse_high_wavenumber_coeffs(ntrunc, active_ns=(1, 120, 480, 560, 639))
    gp_f64 = spectral_synthesis_values(coeffs, grid=grid_name, ntrunc=ntrunc)
    assert gp_f64.shape == (960, 1920)
    assert gp_f64.dtype == np.float64
    rt_f64 = spectral_fit_values(gp_f64, grid=grid_name, ntrunc=ntrunc)
    assert rt_f64.shape == (nspec2_t639,)
    c_scale = float(np.max(np.abs(coeffs)))
    assert float(np.max(np.abs(rt_f64 - coeffs))) / c_scale < 1.0e-13

    # Native float32 scalar roundtrip at T639.
    coeffs_f32 = coeffs.astype(np.float32)
    gp_f32 = spectral_synthesis(coeffs_f32, grid=grid_name, ntrunc=ntrunc)
    assert gp_f32.dtype == np.float32
    rt_f32 = spectral_fit(gp_f32, grid=grid_name, ntrunc=ntrunc, axis=(-2, -1))
    assert rt_f32.dtype == np.float32
    assert float(np.max(np.abs(rt_f32.astype(np.float64) - coeffs))) / c_scale < 1.0e-5

    # 3. Vector spectral_vordiv <-> spectral_wind_synthesis & helmholtz_decomposition at F480 T639.
    vor_s, div_s = _sparse_high_wavenumber_vordiv(ntrunc, active_ns=(2, 200, 500, 639))
    u, v = spectral_wind_synthesis(
        vor_s[None, :], div_s[None, :], grid=grid_name, ntrunc=ntrunc
    )
    assert u.shape == (1, 960, 1920)
    vor_rt, div_rt = spectral_vordiv(u, v, grid=grid_name, ntrunc=ntrunc)
    assert vor_rt.shape == (1, nspec2_t639)
    assert (
        float(np.max(np.abs(vor_rt[0] - vor_s))) / float(np.max(np.abs(vor_s)))
        < 1.0e-11
    )
    assert (
        float(np.max(np.abs(div_rt[0] - div_s))) / float(np.max(np.abs(div_s)))
        < 1.0e-11
    )

    dec = helmholtz_decomposition(
        u,
        v,
        grid=grid_name,
        ntrunc=ntrunc,
        include_potentials=True,
        include_vordiv=True,
        include_ke=True,
    )
    max_u = float(np.max(np.abs(u)))
    max_v = float(np.max(np.abs(v)))
    assert float(np.max(np.abs(dec["u_rot"] + dec["u_div"] - u))) / max_u < 1.0e-11
    assert float(np.max(np.abs(dec["v_rot"] + dec["v_div"] - v))) / max_v < 1.0e-11

    psi_gp, chi_gp = spectral_streamfunction_velocity_potential(
        u, v, grid=grid_name, ntrunc=ntrunc
    )
    assert (
        float(np.max(np.abs(psi_gp - dec["psi"]))) / float(np.max(np.abs(dec["psi"])))
        < 1.0e-12
    )
    assert (
        float(np.max(np.abs(chi_gp - dec["chi"]))) / float(np.max(np.abs(dec["chi"])))
        < 1.0e-12
    )

    ke_grid = kinetic_energy_spectrum(u, v, grid=grid_name, ntrunc=ntrunc)
    ke_spec = kinetic_energy_spectrum(vor_s, div_s, ntrunc=ntrunc, spectral_input=True)
    ke_rt = kinetic_energy_spectrum(
        vor_rt[0], div_rt[0], ntrunc=ntrunc, spectral_input=True
    )
    np.testing.assert_allclose(
        ke_grid["total"][0], ke_spec["total"], rtol=1.0e-11, atol=1.0e-22
    )
    np.testing.assert_allclose(
        ke_grid["total"][0], ke_rt["total"], rtol=1.0e-13, atol=1.0e-22
    )
    assert float(ke_grid["total"][0, 639]) > 0.0

    # Native float32 vector check at F480 T639.
    u_f32 = u.astype(np.float32)
    v_f32 = v.astype(np.float32)
    vor_f32, div_f32 = spectral_vordiv(u_f32, v_f32, grid=grid_name, ntrunc=ntrunc)
    assert vor_f32.dtype == np.float32 and div_f32.dtype == np.float32
    assert (
        float(np.max(np.abs(vor_f32[0].astype(np.float64) - vor_s)))
        / float(np.max(np.abs(vor_s)))
        < 1.0e-5
    )
    dec_f32 = helmholtz_decomposition(u_f32, v_f32, grid=grid_name, ntrunc=ntrunc)
    assert dec_f32["u_rot"].dtype == np.float32
    assert (
        float(np.max(np.abs(dec_f32["u_rot"].astype(np.float64) - dec["u_rot"])))
        / max_u
        < 1.0e-5
    )

    # Validation cap on F480 is 959 (T959).
    with pytest.raises(ValueError, match="ntrunc must be between 0 and 959"):
        spectral_fit_values(zeros_gp, grid=grid_name, ntrunc=960)
