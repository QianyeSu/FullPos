from __future__ import annotations

from typing import Any

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    lam_geometry_info,
    lam_spectral_norms,
    lam_uv_to_vordiv,
    lam_vordiv_to_uv,
    spectral_filter,
    spectral_fit,
    spectral_norms,
    spectral_regrid,
    spectral_regrid_values,
    spectral_synthesis,
)
from fullpos.errors import FullposError, FullposGridError, FullposValueError
from fullpos.filters.spectral import _lazy_resolve_axes, spectral_filter_fused
from fullpos.grids import GaussianGrid, classic_reduced_grid_from_pl, parse_grid
from fullpos.spectral import spectral_regrid_batch, spectral_regrid_chunks


def _band_limited_field(grid: GaussianGrid, ntrunc: int, dtype: Any) -> np.ndarray:
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    rng = np.random.default_rng(2026)
    coeffs = np.zeros(nspec2, dtype=np.float64)
    coeffs[0] = 280.0
    coeffs[2] = 5.0
    coeffs[4] = -2.5
    if nspec2 > 2 * (ntrunc + 1) + 4:
        coeffs[2 * (ntrunc + 1)] = 3.0
        coeffs[2 * (ntrunc + 1) + 1] = -1.5
    coeffs += 0.05 * rng.standard_normal(nspec2)
    field = spectral_synthesis(coeffs, grid=grid, ntrunc=ntrunc)
    return field.astype(dtype)


# ---------------------------------------------------------------------------
# #205: Symmetric non-monotonic reduced Gaussian pl must fail with ValueError
# ---------------------------------------------------------------------------


def test_205_non_monotonic_symmetric_reduced_pl_raises_clean_value_error() -> None:
    from fullpos import _fullpos_rs

    # Linear mode (trunc >= nlat - 1): previously panicked with OOB/underflow.
    pl_lin = np.array([20, 12, 12, 20], dtype=np.int64)
    vals_lin = np.zeros(int(pl_lin.sum()), dtype=np.float64)
    with pytest.raises(ValueError, match="non-decreasing"):
        _fullpos_rs.fit(vals_lin, pl_lin, 7)
    with pytest.raises(ValueError, match="non-decreasing"):
        _fullpos_rs.synthesis(np.zeros((8 * 9,), dtype=np.float64), pl_lin, 7)

    # Python high-level path in linear regime (nlat=4 -> max trunc=3, ring 1 has nloen=6 -> nmen=2 < 3).
    # _call_ectrans_tracked propagates FullposGridError directly (never wrapped or PanicException).
    bad_grid = classic_reduced_grid_from_pl(2, [20, 6, 6, 20])
    with pytest.raises(FullposGridError, match="non-decreasing") as exc_fit:
        spectral_fit(np.zeros(bad_grid.size, dtype=np.float64), grid=bad_grid, ntrunc=3)
    assert isinstance(exc_fit.value, (FullposError, FullposValueError, ValueError))

    with pytest.raises(FullposGridError, match="non-decreasing") as exc_reg:
        spectral_regrid_values(
            np.zeros(bad_grid.size, dtype=np.float64),
            source_grid=bad_grid,
            target_grid="F4",
            ntrunc=3,
        )
    assert isinstance(exc_reg.value, (FullposError, FullposValueError, ValueError))

    # Quadratic and cubic modes: previously clamped nmen above FFT Nyquist limit.
    pl_quad = np.array([24, 10, 10, 10, 10, 10, 10, 24], dtype=np.int64)
    with pytest.raises(ValueError, match="non-decreasing"):
        _fullpos_rs.fit(np.zeros(int(pl_quad.sum()), dtype=np.float64), pl_quad, 5)

    pl_cub = np.array([32, 6, 6, 6, 6, 6, 6, 32], dtype=np.int64)
    with pytest.raises(ValueError, match="non-decreasing"):
        _fullpos_rs.fit(np.zeros(int(pl_cub.sum()), dtype=np.float64), pl_cub, 4)

    # Valid monotonic symmetric reduced grid still succeeds cleanly.
    ok_grid = classic_reduced_grid_from_pl(2, [12, 20, 20, 12])
    coeffs = spectral_fit(
        np.ones(ok_grid.size, dtype=np.float64), grid=ok_grid, ntrunc=3
    )
    assert np.isfinite(coeffs).all()


# ---------------------------------------------------------------------------
# #207: spectral_norms and lam_spectral_norms must propagate NaN
# ---------------------------------------------------------------------------


def test_207_spectral_and_lam_norms_propagate_nan() -> None:
    ntrunc = 7
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    coeffs = np.zeros((2, nspec2), dtype=np.float64)
    coeffs[0, 0] = 2.5
    coeffs[1, 0] = 1.0
    # Inject a single NaN in an m > 0 mode (after the first m=0 column of 2*(ntrunc+1) reals).
    coeffs[1, 2 * (ntrunc + 1) + 2] = np.nan

    norms = spectral_norms(coeffs, ntrunc=ntrunc)
    assert np.isclose(norms["rms"][0], 2.5, rtol=1e-13, atol=1e-13)
    assert np.isnan(norms["total_energy"][1])
    assert np.isnan(norms["rms"][1])
    assert np.isnan(norms["energy_by_n"][1, 2])
    assert np.isnan(norms["rms_by_n"][1, 2])
    assert np.isnan(norms["energy_by_m"][1, 1])

    # Inject a single NaN in m=0 mode.
    coeffs_m0 = np.zeros((1, nspec2), dtype=np.float64)
    coeffs_m0[0, 0] = np.nan
    norms_m0 = spectral_norms(coeffs_m0, ntrunc=ntrunc)
    assert np.isnan(norms_m0["total_energy"][0])
    assert np.isnan(norms_m0["rms"][0])
    assert np.isnan(norms_m0["rms_by_n"][0, 0])

    # LAM spectral norms: single NaN propagates to rms, total_energy, and max_amp.
    nx, ny, dx, dy, nmsmax, nsmax = 16, 16, 10_000.0, 10_000.0, 4, 4
    lam_nspec2 = lam_geometry_info(nx, ny, dx, dy, nmsmax, nsmax)["nspec2"]
    lam_c = np.zeros((2, lam_nspec2), dtype=np.float64)
    lam_c[0, 0] = 3.0
    lam_c[1, 0] = 1.5
    lam_c[1, 4] = np.nan
    lam_n = lam_spectral_norms(
        lam_c, nx=nx, ny=ny, dx=dx, dy=dy, nmsmax=nmsmax, nsmax=nsmax
    )
    assert np.isclose(lam_n["rms"][0], 3.0, rtol=1e-13, atol=1e-13)
    assert np.isnan(lam_n["total_energy"][1])
    assert np.isnan(lam_n["rms"][1])
    assert np.isnan(lam_n["max_amp"][1])
    assert np.isclose(lam_n["mean"][1], 1.5, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# #232: 2D per-field weights on Dask, strict weight validation, _lazy_resolve_axes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid_name", ["F16", "O16"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_232_fused_2d_weights_dask_parity_and_validation(
    grid_name: str, dtype: Any
) -> None:
    grid = parse_grid(grid_name)
    ntrunc = 15
    rng = np.random.default_rng(17)

    # 1D leading dim with multi-chunk Dask
    x_shape = (6, grid.size) if grid.is_reduced else (6, grid.nlat, grid.work_nlon)
    x_np = rng.standard_normal(x_shape).astype(dtype)
    w_rows = np.arange(1.0, 7.0)[:, None] * np.linspace(1.0, 0.2, ntrunc + 1)[None, :]
    ref = spectral_filter_fused(x_np, grid=grid, ntrunc=ntrunc, weights=w_rows)
    chunks_1d = (2, -1) if grid.is_reduced else (2, grid.nlat, grid.work_nlon)
    got = spectral_filter_fused(
        da.from_array(x_np, chunks=chunks_1d),
        grid=grid,
        ntrunc=ntrunc,
        weights=w_rows,
    ).compute()
    assert got.dtype == ref.dtype
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Single broadcast 2D row (1, ntrunc + 1) also matches across NumPy and Dask
    w_single = w_rows[:1]
    ref_single = spectral_filter_fused(x_np, grid=grid, ntrunc=ntrunc, weights=w_single)
    got_single = spectral_filter_fused(
        da.from_array(x_np, chunks=chunks_1d),
        grid=grid,
        ntrunc=ntrunc,
        weights=w_single,
    ).compute()
    np.testing.assert_allclose(
        got_single, ref_single, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 2D leading dims (2, 3) with chunking along BOTH leading axes (non-contiguous C-slices)
    x_2d = x_np.reshape((2, 3) + x_shape[1:])
    ref_2d = spectral_filter_fused(x_2d, grid=grid, ntrunc=ntrunc, weights=w_rows)
    chunks_2d = (
        ((2,), (2, 1), -1)
        if grid.is_reduced
        else ((2,), (2, 1), grid.nlat, grid.work_nlon)
    )
    got_2d = spectral_filter_fused(
        da.from_array(x_2d, chunks=chunks_2d),
        grid=grid,
        ntrunc=ntrunc,
        weights=w_rows,
    ).compute()
    np.testing.assert_allclose(got_2d, ref_2d, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Non-trailing horizontal axes on Dask
    if not grid.is_reduced:
        x_perm = np.moveaxis(x_2d, (2, 3), (0, 2))  # (nlat, 2, nlon, 3)
        ref_perm = spectral_filter_fused(
            x_perm, grid=grid, ntrunc=ntrunc, weights=w_rows, axis=(0, 2)
        )
        d_perm = da.from_array(
            x_perm, chunks=(grid.nlat, (1, 1), grid.work_nlon, (2, 1))
        )
        got_perm = spectral_filter_fused(
            d_perm, grid=grid, ntrunc=ntrunc, weights=w_rows, axis=(0, 2)
        ).compute()
        np.testing.assert_allclose(
            got_perm, ref_perm, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Mismatched 2D weights row counts must raise ValueError eagerly on both NumPy and Dask
    for bad_rows in (2, 10, 0):
        bad_w = np.ones((bad_rows, ntrunc + 1), dtype=np.float64)
        with pytest.raises(ValueError, match="weights has"):
            spectral_filter_fused(x_np, grid=grid, ntrunc=ntrunc, weights=bad_w)
        with pytest.raises(ValueError, match="weights has"):
            spectral_filter_fused(
                da.from_array(x_np, chunks=chunks_1d),
                grid=grid,
                ntrunc=ntrunc,
                weights=bad_w,
            )


def test_232_lazy_resolve_axes_bounds_and_zero_allocation() -> None:
    assert _lazy_resolve_axes(2, (2, 10), (10,), -1) == (1,)
    assert _lazy_resolve_axes(3, (4, 5, 8), (4, 8), (0, 2)) == (0, 2)

    with pytest.raises(ValueError, match="out of bounds"):
        _lazy_resolve_axes(2, (2, 10), (10,), 5)
    with pytest.raises(ValueError, match="out of bounds"):
        _lazy_resolve_axes(3, (2, 4, 8), (4, 8), (4, 5))
    # Huge symbolic shape must fail immediately without allocating a dense NumPy buffer.
    with pytest.raises(ValueError, match="pass axis="):
        _lazy_resolve_axes(4, (1000, 137, 640, 1280), (640, 1280), 2)


# ---------------------------------------------------------------------------
# #233: spectral_regrid* must preserve float64 precision and Dask meta dtype
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid_name", ["F16", "O16"])
def test_233_spectral_regrid_preserves_float64_and_dask_meta(grid_name: str) -> None:
    grid = parse_grid(grid_name)
    ntrunc = 15
    f64 = _band_limited_field(grid, ntrunc, np.float64)
    f32 = f64.astype(np.float32)

    # Eager spectral_regrid_values / batch / chunks / Regridder preserve f64 and f32
    out_val_64 = spectral_regrid_values(
        f64, source_grid=grid, target_grid=grid, ntrunc=ntrunc
    )
    assert out_val_64.dtype == np.float64
    np.testing.assert_allclose(out_val_64, f64, rtol=1e-12, atol=1e-12)

    out_val_32 = spectral_regrid_values(
        f32, source_grid=grid, target_grid=grid, ntrunc=ntrunc
    )
    assert out_val_32.dtype == np.float32

    flat_64 = f64.reshape((1, -1))
    assert (
        spectral_regrid_batch(
            flat_64, source_grid=grid, target_grid=grid, ntrunc=ntrunc
        ).dtype
        == np.float64
    )
    assert (
        spectral_regrid_chunks(
            flat_64, source_grid=grid, target_grid=grid, ntrunc=ntrunc
        ).dtype
        == np.float64
    )

    for method in ("spectral", "linear"):
        reg = Regridder(grid, grid, ntrunc=ntrunc, method=method)
        r64 = reg.regrid_values(f64)
        assert r64.dtype == np.float64
        np.testing.assert_allclose(r64, f64, rtol=1e-12, atol=1e-12)
        assert reg.regrid_values(f32).dtype == np.float32

    # Lazy Dask xarray.DataArray preserves meta == computed dtype
    if grid.is_reduced:
        dims: tuple[str, ...] = ("time", "values")
        chunks: tuple[Any, ...] = (1, grid.size)
        stacked = np.stack([f64, f64 * 1.05], axis=0)
    else:
        dims = ("time", "latitude", "longitude")
        chunks = (1, grid.nlat, grid.work_nlon)
        stacked = np.stack([f64, f64 * 1.05], axis=0)

    da_lazy = xr.DataArray(
        da.from_array(stacked, chunks=chunks),
        dims=dims,
        attrs=grid.to_grib_attrs(),
    )
    out_lazy = spectral_regrid(da_lazy, target_grid=grid, ntrunc=ntrunc)
    assert out_lazy.dtype == np.float64
    computed = out_lazy.compute()
    assert computed.dtype == np.float64
    np.testing.assert_allclose(computed.values, stacked, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# #269: spectral_filter(Dataset) must not swallow validation/execution ValueErrors
# ---------------------------------------------------------------------------


def test_269_spectral_filter_dataset_propagates_validation_errors() -> None:
    g = parse_grid("F8")
    rng = np.random.default_rng(7)
    t_da = xr.DataArray(
        rng.standard_normal((g.nlat, g.work_nlon)),
        dims=("latitude", "longitude"),
        attrs=g.to_grib_attrs(),
    )
    meta_da = xr.DataArray(np.float64(42.0), dims=(), attrs={"units": "1"})
    ds = xr.Dataset({"t": t_da, "meta": meta_da})

    # Valid call skips non-horizontal var and matches DataArray filtering bit-for-bit.
    out_ok = spectral_filter(ds, ntrunc=7)
    ref_da = spectral_filter(t_da, ntrunc=7)
    np.testing.assert_array_equal(out_ok["t"].values, ref_da.values)
    np.testing.assert_array_equal(out_ok["meta"].values, meta_da.values)

    # Invalid ntrunc must raise ValueError loudly.
    for bad_n in (-1, 99999):
        with pytest.raises(ValueError, match="ntrunc must be between"):
            spectral_filter(ds, ntrunc=bad_n)

    # Non-finite values under default missing_policy='error' must raise ValueError.
    for bad_val in (np.nan, np.inf):
        t_bad = t_da.copy(deep=True)
        t_bad.values[0, 0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            spectral_filter(xr.Dataset({"t": t_bad, "meta": meta_da}), ntrunc=7)

    # Invalid missing_policy / chunk_size / explicit grid must raise ValueError.
    with pytest.raises(ValueError):
        spectral_filter(ds, ntrunc=7, missing_policy="bogus")
    with pytest.raises(ValueError):
        spectral_filter(ds, ntrunc=7, chunk_size=-5)
    with pytest.raises(ValueError):
        spectral_filter(ds, grid="NOT_A_GRID", ntrunc=7)

    # Explicit non-horizontal variable or skip_non_horizontal=False must raise ValueError.
    with pytest.raises(ValueError):
        spectral_filter(ds, ntrunc=7, skip_non_horizontal=False)
    with pytest.raises(ValueError):
        spectral_filter(ds, ntrunc=7, variables=["meta"])


# ---------------------------------------------------------------------------
# #271: lam_vordiv_to_uv mean_u / mean_v validation and chunked invariance
# ---------------------------------------------------------------------------


def test_271_lam_vordiv_to_uv_mean_wind_validation_and_chunk_invariance() -> None:
    nx, ny, dx, dy, nmsmax, nsmax = 16, 16, 10_000.0, 10_000.0, 4, 4
    nspec2 = lam_geometry_info(nx, ny, dx, dy, nmsmax, nsmax)["nspec2"]

    rng = np.random.default_rng(11)
    vor_2d = rng.standard_normal((6, nspec2)).astype(np.float64) * 1e-6
    div_2d = rng.standard_normal((6, nspec2)).astype(np.float64) * 1e-6

    # Wrong length (including len == chunk_size != nfield) must raise across all chunk_size modes.
    wrong_len = np.array([1.0, 2.0], dtype=np.float64)
    for cs in (None, 1, 2, "auto"):
        with pytest.raises(ValueError, match="shape"):
            lam_vordiv_to_uv(
                vor_2d,
                div_2d,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                nmsmax=nmsmax,
                nsmax=nsmax,
                mean_u=wrong_len,
                chunk_size=cs,
            )
        with pytest.raises(ValueError, match="shape"):
            lam_vordiv_to_uv(
                vor_2d,
                div_2d,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                nmsmax=nmsmax,
                nsmax=nsmax,
                mean_v=np.array([3.0], dtype=np.float64),
                chunk_size=cs,
            )

    # Wrong multi-dim shape ((3, 2) or flat (6,) for (2, 3)) must raise across all chunk_size modes.
    vor_3d = vor_2d.reshape((2, 3, nspec2))
    div_3d = div_2d.reshape((2, 3, nspec2))
    for bad_mean in (np.arange(6.0).reshape((3, 2)), np.arange(6.0)):
        for cs in (None, 1, 2, "auto"):
            with pytest.raises(ValueError, match="shape"):
                lam_vordiv_to_uv(
                    vor_3d,
                    div_3d,
                    nx=nx,
                    ny=ny,
                    dx=dx,
                    dy=dy,
                    nmsmax=nmsmax,
                    nsmax=nsmax,
                    mean_u=bad_mean,
                    chunk_size=cs,
                )

    # 1D input rejects non-scalar arrays; bools rejected for all shapes.
    with pytest.raises(ValueError, match="scalar"):
        lam_vordiv_to_uv(
            vor_2d[0],
            div_2d[0],
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            nmsmax=nmsmax,
            nsmax=nsmax,
            mean_u=np.array([1.0]),
        )
    for bad_bool in (True, np.bool_(False), np.array(True), np.ones(6, dtype=bool)):
        with pytest.raises(ValueError, match="bool"):
            lam_vordiv_to_uv(
                vor_2d,
                div_2d,
                nx=nx,
                ny=ny,
                dx=dx,
                dy=dy,
                nmsmax=nmsmax,
                nsmax=nsmax,
                mean_u=bad_bool,
            )

    # Valid scalar and (2, 3) mean winds match identically across chunk_size=(None, 1, 2, 3, "auto")
    # and round-trip non-zero (0, 0) mean wind via lam_uv_to_vordiv.
    mean_u_3d = np.array([[1.5, -2.0, 3.25], [0.5, 4.0, -1.25]], dtype=np.float64)
    mean_v_3d = np.array([[-0.5, 2.5, -1.0], [3.0, -2.5, 0.75]], dtype=np.float64)
    u_ref, v_ref = lam_vordiv_to_uv(
        vor_3d,
        div_3d,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        mean_u=mean_u_3d,
        mean_v=mean_v_3d,
        chunk_size=None,
    )
    for cs in (1, 2, 3, "auto"):
        u_c, v_c = lam_vordiv_to_uv(
            vor_3d,
            div_3d,
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            nmsmax=nmsmax,
            nsmax=nsmax,
            mean_u=mean_u_3d,
            mean_v=mean_v_3d,
            chunk_size=cs,
        )
        np.testing.assert_allclose(u_c, u_ref, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(v_c, v_ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    _, _, mu_rt, mv_rt = lam_uv_to_vordiv(
        u_ref,
        v_ref,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
    )
    np.testing.assert_allclose(mu_rt, mean_u_3d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mv_rt, mean_v_3d, rtol=1e-12, atol=1e-12)

    # Scalar mean wind broadcast on 3D batch
    u_sc_ref, v_sc_ref = lam_vordiv_to_uv(
        vor_3d,
        div_3d,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        mean_u=2.5,
        mean_v=-1.25,
        chunk_size=None,
    )
    u_sc_chk, v_sc_chk = lam_vordiv_to_uv(
        vor_3d,
        div_3d,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        nmsmax=nmsmax,
        nsmax=nsmax,
        mean_u=np.float64(2.5),
        mean_v=np.array(-1.25),
        chunk_size=2,
    )
    np.testing.assert_allclose(
        u_sc_chk, u_sc_ref, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        v_sc_chk, v_sc_ref, rtol=1e-12, atol=1e-12, equal_nan=True
    )
