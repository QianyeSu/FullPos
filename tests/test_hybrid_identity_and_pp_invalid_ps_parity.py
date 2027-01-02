"""Dual-path parity tests for hybrid identity remapping, negative ak_top rejection, and PP masked-ps handling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import _fullpos_rs as rs
from fullpos._vertical.model_level import interpolate_to_model_levels
from fullpos._vertical.pressure import interpolate_to_pressure


def _hybrid_grid(
    nlev: int = 8,
    *,
    ak_top: float = 0.0,
    reversed_levels: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 20_000.0 * s * (1.0 - s)
    ak[0] = ak_top
    bk = s**2
    if reversed_levels:
        return ak[::-1].copy(), bk[::-1].copy()
    return ak, bk


def _masked_ps(case: str) -> np.ndarray:
    if case == "clean":
        return np.array(
            [101_325.0, 99_200.0, 97_500.0, 100_400.0, 98_600.0, 100_900.0],
            dtype=np.float64,
        )
    if case == "mixed":
        return np.array(
            [101_325.0, np.nan, 0.0, -500.0, np.inf, -np.inf],
            dtype=np.float64,
        )
    if case == "all_masked":
        return np.array(
            [np.nan, 0.0, -500.0, -1.0, np.inf, -np.inf],
            dtype=np.float64,
        )
    raise ValueError(f"unknown ps case: {case}")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["mixed", "all_masked"])
def test_hybrid_pressure_pp_identity_masks_invalid_ps_parity(
    dtype: Any,
    reversed_levels: bool,
    ps_case: str,
) -> None:
    """Identity hybrid_pressure_ppq/ppt/ppuv must validate (ak, bk) and mask invalid-ps columns to NaN."""
    nlev = 6
    dt = np.dtype(dtype)
    ak, bk = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    ps = _masked_ps(ps_case)
    ncol = ps.size
    invalid = ~(np.isfinite(ps) & (ps > 0.0))

    vals = (
        220.0 + np.arange(ncol * nlev, dtype=np.float64).reshape(ncol, nlev) * 1.5
    ).astype(dt)
    u = (
        5.0 + np.arange(ncol * nlev, dtype=np.float64).reshape(ncol, nlev) * 0.4
    ).astype(dt)
    v = (
        -3.0 + np.arange(ncol * nlev, dtype=np.float64).reshape(ncol, nlev) * 0.25
    ).astype(dt)

    q_id = rs.hybrid_pressure_ppq(vals, ak, bk, ps, ak, bk)
    t_id = rs.hybrid_pressure_ppt(vals, ak, bk, ps, ak, bk)
    u_id, v_id = rs.hybrid_pressure_ppuv(u, v, ak, bk, ps, ak, bk)

    expected_vals = np.where(invalid[:, None], np.nan, vals).astype(dt)
    expected_u = np.where(invalid[:, None], np.nan, u).astype(dt)
    expected_v = np.where(invalid[:, None], np.nan, v).astype(dt)
    np.testing.assert_array_equal(q_id, expected_vals)
    np.testing.assert_array_equal(t_id, expected_vals)
    np.testing.assert_array_equal(u_id, expected_u)
    np.testing.assert_array_equal(v_id, expected_v)

    # Perturbed target grid takes the non-identity tiled path; invalid columns must match NaN mask.
    target_ak = ak.copy()
    mid = nlev // 2
    target_ak[mid] += 10.0
    q_non = rs.hybrid_pressure_ppq(vals, ak, bk, ps, target_ak, bk)
    t_non = rs.hybrid_pressure_ppt(vals, ak, bk, ps, target_ak, bk)
    u_non, v_non = rs.hybrid_pressure_ppuv(u, v, ak, bk, ps, target_ak, bk)
    np.testing.assert_array_equal(np.isnan(q_id), np.isnan(q_non))
    np.testing.assert_array_equal(np.isnan(t_id), np.isnan(t_non))
    np.testing.assert_array_equal(np.isnan(u_id), np.isnan(u_non))
    np.testing.assert_array_equal(np.isnan(v_id), np.isnan(v_non))

    # Non-monotonic and negative (ak, bk) must still raise ValueError on identity grids.
    ak_bad = np.array([0.0, 60_000.0, 10_000.0, 25_000.0, 12_000.0, 5_000.0, 0.0])
    bk_bad = np.array([0.0, 0.0, 0.1, 0.3, 0.5, 0.8, 1.0])
    ak_neg = ak.copy()
    ak_neg[nlev if reversed_levels else 0] = -100.0
    for a_err, b_err in ((ak_bad, bk_bad), (ak_neg, bk)):
        with pytest.raises(ValueError):
            rs.hybrid_pressure_ppq(vals, a_err, b_err, ps, a_err, b_err)
        with pytest.raises(ValueError):
            rs.hybrid_pressure_ppt(vals, a_err, b_err, ps, a_err, b_err)
        with pytest.raises(ValueError):
            rs.hybrid_pressure_ppuv(u, v, a_err, b_err, ps, a_err, b_err)


@pytest.mark.parametrize("reversed_levels", [False, True])
def test_interpolate_to_pressure_negative_ak_top_rejected_monolithic_and_streaming(
    reversed_levels: bool,
) -> None:
    """Negative ak_top with bk_top == 0 must raise identically across monolithic and streaming paths."""
    nlev, ncol = 6, 4
    ak_valid, bk_valid = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    ak_neg = ak_valid.copy()
    ak_neg[nlev if reversed_levels else 0] = -100.0
    ps = xr.DataArray(
        np.array([101_325.0, 100_000.0, 98_500.0, 99_200.0], dtype=np.float64),
        dims=("col",),
    )
    eta = np.linspace(0.05, 1.0, nlev, dtype=np.float64)
    if reversed_levels:
        eta = eta[::-1].copy()
    t_da = xr.DataArray(
        (215.0 + 75.0 * eta)[:, None] + np.linspace(-1.0, 1.0, ncol)[None, :],
        dims=("level", "col"),
        name="t",
    )
    q_da = xr.DataArray(
        np.broadcast_to((0.012 * eta**2)[:, None], (nlev, ncol)).copy(),
        dims=("level", "col"),
        name="q",
    )
    u_da = xr.DataArray(
        np.broadcast_to((20.0 - 10.0 * eta)[:, None], (nlev, ncol)).copy(),
        dims=("level", "col"),
        name="u",
    )
    v_da = xr.DataArray(
        np.broadcast_to((-5.0 + 8.0 * eta)[:, None], (nlev, ncol)).copy(),
        dims=("level", "col"),
        name="v",
    )
    uv_ds = xr.Dataset({"u": u_da, "v": v_da})
    levels = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    for obj in (t_da, q_da, uv_ds):
        with pytest.raises(ValueError):
            interpolate_to_pressure(
                obj,
                levels=levels,
                hybrid_coefficients=(ak_neg, bk_valid),
                surface_pressure=ps,
                auto_stream=False,
            )
        with pytest.raises(ValueError):
            interpolate_to_pressure(
                obj,
                levels=levels,
                hybrid_coefficients=(ak_neg, bk_valid),
                surface_pressure=ps,
                auto_stream=True,
                chunks={"level": 2},
            )
        with fp.resource_budget(max_mem="4KiB"), pytest.raises(ValueError):
            interpolate_to_pressure(
                obj,
                levels=levels,
                hybrid_coefficients=(ak_neg, bk_valid),
                surface_pressure=ps,
                auto_stream=None,
            )

    # Valid ak_top == 0.0 must still produce exact monolithic/streaming/budget parity.
    for obj in (t_da, q_da, uv_ds):
        mono = interpolate_to_pressure(
            obj,
            levels=levels,
            hybrid_coefficients=(ak_valid, bk_valid),
            surface_pressure=ps,
            auto_stream=False,
        )
        streamed = interpolate_to_pressure(
            obj,
            levels=levels,
            hybrid_coefficients=(ak_valid, bk_valid),
            surface_pressure=ps,
            auto_stream=True,
            chunks={"level": 2},
        )
        with fp.resource_budget(max_mem="4KiB"):
            budgeted = interpolate_to_pressure(
                obj,
                levels=levels,
                hybrid_coefficients=(ak_valid, bk_valid),
                surface_pressure=ps,
                auto_stream=None,
            )
        if isinstance(obj, xr.Dataset):
            for key in ("u", "v"):
                np.testing.assert_allclose(
                    streamed[key].values,
                    mono[key].values,
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )
                np.testing.assert_allclose(
                    budgeted[key].values,
                    mono[key].values,
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )
        else:
            np.testing.assert_allclose(
                streamed.values,
                mono.values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                budgeted.values,
                mono.values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )


@pytest.mark.parametrize("identity_grid", [True, False])
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["clean", "mixed", "all_masked"])
def test_interpolate_to_model_levels_identity_and_target_ps_masked_parity(
    identity_grid: bool,
    reversed_levels: bool,
    ps_case: str,
) -> None:
    """interpolate_to_model_levels must preserve masked-ps NaN parity across eager, streaming, budget, and Dask."""
    dask_array = pytest.importorskip("dask.array")
    nlev, ncol = 6, 6
    src_ak, src_bk = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    if identity_grid:
        tgt_ak, tgt_bk = src_ak.copy(), src_bk.copy()
    else:
        tgt_ak, tgt_bk = _hybrid_grid(5, ak_top=500.0, reversed_levels=False)

    ps_np = _masked_ps(ps_case)
    invalid = ~(np.isfinite(ps_np) & (ps_np > 0.0))
    ps_da = xr.DataArray(ps_np, dims=("col",))
    orog_da = xr.DataArray(
        np.linspace(0.0, 1500.0, ncol, dtype=np.float64), dims=("col",)
    )

    eta = np.linspace(0.05, 1.0, nlev, dtype=np.float64)
    if reversed_levels:
        eta = eta[::-1].copy()
    col_shift = np.linspace(-1.2, 1.2, ncol, dtype=np.float64)[None, :]
    t_da = xr.DataArray(
        (220.0 + 72.0 * eta)[:, None] + col_shift, dims=("level", "col")
    )
    q_da = xr.DataArray(
        np.broadcast_to((0.011 * eta**2)[:, None], (nlev, ncol)).copy(),
        dims=("level", "col"),
    )
    u_da = xr.DataArray((22.0 - 12.0 * eta)[:, None] + col_shift, dims=("level", "col"))
    v_da = xr.DataArray(
        (-4.0 + 9.0 * eta)[:, None] - 0.5 * col_shift, dims=("level", "col")
    )
    ds = xr.Dataset({"t": t_da, "q": q_da, "u": u_da, "v": v_da})

    common: dict[str, Any] = dict(
        hybrid_coefficients=(src_ak, src_bk),
        target_hybrid_coefficients=(tgt_ak, tgt_bk),
        surface_pressure=ps_da,
        orography_geopotential=orog_da,
        variables=("t", "q", "u", "v", "z"),
    )
    mono = interpolate_to_model_levels(ds, auto_stream=False, **common)
    streamed = interpolate_to_model_levels(
        ds, auto_stream=True, chunks={"level": 2}, **common
    )
    with fp.resource_budget(max_mem="4KiB"):
        budgeted = interpolate_to_model_levels(ds, auto_stream=None, **common)

    ds_lazy = ds.chunk({"level": nlev, "col": 2})
    lazy_out = interpolate_to_model_levels(
        ds_lazy,
        hybrid_coefficients=(src_ak, src_bk),
        target_hybrid_coefficients=(tgt_ak, tgt_bk),
        surface_pressure=ps_da.chunk({"col": 2}),
        orography_geopotential=orog_da.chunk({"col": 2}),
        variables=("t", "q", "u", "v", "z"),
    )
    for key in ("t", "q", "u", "v", "z"):
        assert isinstance(lazy_out[key].data, dask_array.Array)
    lazy_computed = lazy_out.compute()

    for got in (streamed, budgeted, lazy_computed):
        for key in ("t", "q", "u", "v", "z"):
            np.testing.assert_allclose(
                got[key].values,
                mono[key].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )

    if np.any(invalid):
        for key in ("t", "q", "u", "v", "z"):
            assert np.all(np.isnan(mono[key].values[:, invalid]))

    if ps_case == "mixed":
        clean_ref = interpolate_to_model_levels(
            ds,
            hybrid_coefficients=(src_ak, src_bk),
            target_hybrid_coefficients=(tgt_ak, tgt_bk),
            surface_pressure=xr.DataArray(_masked_ps("clean"), dims=("col",)),
            orography_geopotential=orog_da,
            variables=("t", "q", "u", "v", "z"),
            auto_stream=False,
        )
        valid = ~invalid
        for key in ("t", "q", "u", "v", "z"):
            np.testing.assert_allclose(
                mono[key].values[:, valid],
                clean_ref[key].values[:, valid],
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ps_case", ["clean", "mixed", "all_masked"])
def test_interpolate_to_model_levels_identity_dtype_and_inplace_mask_parity(
    dtype: Any,
    ps_case: str,
) -> None:
    """CDCONF='M' identity path preserves float32/float64 dtype across eager, streamed, budgeted, and Dask."""
    dask_array = pytest.importorskip("dask.array")
    nlev, ncol = 6, 6
    ak, bk = _hybrid_grid(nlev, ak_top=0.0)
    ps_np = _masked_ps(ps_case)
    invalid = ~(np.isfinite(ps_np) & (ps_np > 0.0))
    ps_da = xr.DataArray(ps_np, dims=("col",))

    eta = np.linspace(0.05, 1.0, nlev, dtype=np.float64)
    col_shift = np.linspace(-1.2, 1.2, ncol, dtype=np.float64)[None, :]
    t_vals = ((220.0 + 72.0 * eta)[:, None] + col_shift).astype(dtype)
    q_vals = np.broadcast_to((0.011 * eta**2).astype(dtype)[:, None], (nlev, ncol))
    u_vals = ((22.0 - 12.0 * eta)[:, None] + col_shift).astype(dtype)
    v_vals = ((-4.0 + 9.0 * eta)[:, None] - 0.5 * col_shift).astype(dtype)

    # Mark scalar input read-only to verify single-copy in-place masking never mutates inputs.
    t_vals.flags.writeable = False
    t_orig = t_vals.copy()

    ds = xr.Dataset(
        {
            "t": xr.DataArray(t_vals, dims=("level", "col")),
            "q": xr.DataArray(q_vals, dims=("level", "col")),
            "u": xr.DataArray(u_vals, dims=("level", "col")),
            "v": xr.DataArray(v_vals, dims=("level", "col")),
        }
    )
    ds_f64 = xr.Dataset({k: v.astype(np.float64) for k, v in ds.data_vars.items()})

    common: dict[str, Any] = dict(
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak.copy(), bk.copy()),
        surface_pressure=ps_da,
        variables=("t", "q", "u", "v"),
    )
    ref_f64 = interpolate_to_model_levels(ds_f64, auto_stream=False, **common)
    mono = interpolate_to_model_levels(ds, auto_stream=False, **common)
    streamed = interpolate_to_model_levels(
        ds, auto_stream=True, chunks={"level": 2}, **common
    )
    with fp.resource_budget(max_mem="4KiB"):
        budgeted = interpolate_to_model_levels(ds, auto_stream=None, **common)

    ds_lazy = ds.chunk({"level": nlev, "col": 2})
    lazy_out = interpolate_to_model_levels(
        ds_lazy,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak.copy(), bk.copy()),
        surface_pressure=ps_da.chunk({"col": 2}),
        variables=("t", "q", "u", "v"),
    )
    expected_dtype = np.dtype(dtype)
    for key in ("t", "q", "u", "v"):
        assert isinstance(lazy_out[key].data, dask_array.Array)
        assert lazy_out[key].dtype == expected_dtype
        assert lazy_out[key].data._meta.dtype == expected_dtype
    lazy_computed = lazy_out.compute()

    # Input read-only array must remain untouched.
    np.testing.assert_array_equal(t_vals, t_orig)

    for got in (mono, streamed, budgeted, lazy_computed):
        for key in ("t", "q", "u", "v"):
            assert got[key].dtype == expected_dtype
            assert got[key].values.flags.writeable
            np.testing.assert_allclose(
                got[key].values.astype(np.float64),
                ref_f64[key].values,
                rtol=1e-11,
                atol=1e-12,
                equal_nan=True,
            )
            if np.any(invalid):
                assert np.all(np.isnan(got[key].values[:, invalid]))


def test_interpolate_to_model_levels_identity_v_axis_and_mixed_wind_dtype() -> None:
    """Identity copy handles non-zero v_axis, mixed (float32, float64) winds, non-float inputs, and 1D float32."""
    dask_array = pytest.importorskip("dask.array")
    ntime, nlev, ncol = 2, 5, 6
    ak, bk = _hybrid_grid(nlev, ak_top=0.0)
    ps_np = np.stack([_masked_ps("mixed"), _masked_ps("clean")], axis=0)
    ps_da = xr.DataArray(ps_np, dims=("time", "col"))
    invalid = ~(np.isfinite(ps_np) & (ps_np > 0.0))

    # Non-zero v_axis (time, level, col) with float32 scalar and mixed (float32, float64) wind pair.
    base = np.arange(ntime * nlev * ncol, dtype=np.float32).reshape(ntime, nlev, ncol)
    q_da = xr.DataArray(base, dims=("time", "level", "col"), name="q")
    u_da = xr.DataArray((base + 1.0).astype(np.float32), dims=("time", "level", "col"))
    v_da = xr.DataArray((base - 2.0).astype(np.float64), dims=("time", "level", "col"))
    ds = xr.Dataset({"q": q_da, "u": u_da, "v": v_da})

    eager = interpolate_to_model_levels(
        ds,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak.copy(), bk.copy()),
        surface_pressure=ps_da,
        variables=("q", "u", "v"),
        auto_stream=False,
    )
    lazy = interpolate_to_model_levels(
        ds.chunk({"time": 1, "level": nlev, "col": 3}),
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak.copy(), bk.copy()),
        surface_pressure=ps_da.chunk({"time": 1, "col": 3}),
        variables=("q", "u", "v"),
    )

    assert eager["q"].dtype == np.float32
    assert eager["u"].dtype == np.float64
    assert eager["v"].dtype == np.float64
    for key, exp_dt in (("q", np.float32), ("u", np.float64), ("v", np.float64)):
        assert isinstance(lazy[key].data, dask_array.Array)
        assert lazy[key].dtype == np.dtype(exp_dt)
        assert lazy[key].data._meta.dtype == np.dtype(exp_dt)

    lazy_c = lazy.compute()
    for key in ("q", "u", "v"):
        assert lazy_c[key].dtype == eager[key].dtype
        np.testing.assert_allclose(
            lazy_c[key].values,
            eager[key].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        for t_idx in range(ntime):
            assert np.all(np.isnan(eager[key].values[t_idx, :, invalid[t_idx]]))
            assert np.all(np.isfinite(eager[key].values[t_idx, :, ~invalid[t_idx]]))

    # Non-float integer input promotes to float64 cleanly when masking invalid ps.
    int_da = xr.DataArray(
        np.arange(nlev * ncol, dtype=np.int32).reshape(ncol, nlev),
        dims=("col", "level"),
        name="q",
    )
    int_out = interpolate_to_model_levels(
        int_da,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak.copy(), bk.copy()),
        surface_pressure=xr.DataArray(_masked_ps("mixed"), dims=("col",)),
        auto_stream=False,
    )
    assert int_out.dtype == np.float64
    assert np.all(np.isnan(int_out.values[invalid[0], :]))
    assert np.all(np.isfinite(int_out.values[~invalid[0], :]))

    # 1D float32 vertical-only column with 0D masked ps preserves float32.
    col1d_f32 = xr.DataArray(
        np.linspace(230.0, 290.0, nlev, dtype=np.float32), dims=("level",), name="t"
    )
    out1d_f32 = interpolate_to_model_levels(
        col1d_f32,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak.copy(), bk.copy()),
        surface_pressure=xr.DataArray(np.nan),
        auto_stream=False,
    )
    assert out1d_f32.dtype == np.float32
    assert np.all(np.isnan(out1d_f32.values))


def test_interpolate_to_model_levels_distinct_target_ps_and_identity_validation() -> (
    None
):
    """Distinct masked target_surface_pressure, 1D/0D identity copy, and invalid (ak, bk) rejection."""
    dask_array = pytest.importorskip("dask.array")
    nlev, ncol = 6, 4
    src_ak, src_bk = _hybrid_grid(nlev, ak_top=500.0)
    tgt_ak, tgt_bk = _hybrid_grid(5, ak_top=500.0)
    src_ps = xr.DataArray(
        np.array([101_000.0, 99_500.0, np.nan, 98_000.0], dtype=np.float64),
        dims=("col",),
    )
    # Column 1 has valid source ps but masked target ps; column 2 has masked source ps.
    tgt_ps = xr.DataArray(
        np.array([100_200.0, np.nan, 99_000.0, -50.0], dtype=np.float64),
        dims=("col",),
    )
    q_da = xr.DataArray(
        np.linspace(1e-4, 1e-2, nlev)[:, None] + np.zeros((1, ncol)),
        dims=("level", "col"),
        name="q",
    )

    mono = interpolate_to_model_levels(
        q_da,
        hybrid_coefficients=(src_ak, src_bk),
        target_hybrid_coefficients=(tgt_ak, tgt_bk),
        surface_pressure=src_ps,
        target_surface_pressure=tgt_ps,
        auto_stream=False,
    )
    streamed = interpolate_to_model_levels(
        q_da,
        hybrid_coefficients=(src_ak, src_bk),
        target_hybrid_coefficients=(tgt_ak, tgt_bk),
        surface_pressure=src_ps,
        target_surface_pressure=tgt_ps,
        auto_stream=True,
        chunks={"level": 2},
    )
    lazy = interpolate_to_model_levels(
        q_da.chunk({"level": nlev, "col": 2}),
        hybrid_coefficients=(src_ak, src_bk),
        target_hybrid_coefficients=(tgt_ak, tgt_bk),
        surface_pressure=src_ps.chunk({"col": 2}),
        target_surface_pressure=tgt_ps.chunk({"col": 2}),
    )
    assert isinstance(lazy.data, dask_array.Array)
    lazy_c = lazy.compute()
    np.testing.assert_allclose(
        streamed.values, mono.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        lazy_c.values, mono.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    assert np.all(np.isfinite(mono.values[:, 0]))
    assert np.all(np.isnan(mono.values[:, 1:]))

    # 1D vertical column + 0D scalar masked ps on identity grid
    col1d = xr.DataArray(np.linspace(230.0, 290.0, nlev), dims=("level",), name="t")
    out1d_bad = interpolate_to_model_levels(
        col1d,
        hybrid_coefficients=(src_ak, src_bk),
        target_hybrid_coefficients=(src_ak, src_bk),
        surface_pressure=xr.DataArray(np.nan),
        auto_stream=False,
    )
    assert np.all(np.isnan(out1d_bad.values))

    # Non-monotonic (ak, bk) must still raise ValueError on both eager and Dask identity paths
    ak_bad = np.array([0.0, 60_000.0, 10_000.0, 25_000.0, 12_000.0, 5_000.0, 0.0])
    bk_bad = np.array([0.0, 0.0, 0.1, 0.3, 0.5, 0.8, 1.0])
    ps_all_bad = xr.DataArray(np.array([np.nan, 0.0, -50.0, np.inf]), dims=("col",))
    with pytest.raises(ValueError):
        interpolate_to_model_levels(
            q_da,
            hybrid_coefficients=(ak_bad, bk_bad),
            target_hybrid_coefficients=(ak_bad, bk_bad),
            surface_pressure=ps_all_bad,
            auto_stream=False,
        )
    with pytest.raises(ValueError):
        interpolate_to_model_levels(
            q_da.chunk({"level": nlev, "col": 2}),
            hybrid_coefficients=(ak_bad, bk_bad),
            target_hybrid_coefficients=(ak_bad, bk_bad),
            surface_pressure=ps_all_bad.chunk({"col": 2}),
        ).compute()

    # Mixed lazy/eager Dataset with eager ps on identity grid must validate (ak, bk)
    ds_mixed = xr.Dataset({"q": q_da, "t": q_da.chunk({"level": nlev, "col": 2})})
    with pytest.raises(ValueError):
        interpolate_to_model_levels(
            ds_mixed,
            hybrid_coefficients=(ak_bad, bk_bad),
            target_hybrid_coefficients=(ak_bad, bk_bad),
            surface_pressure=ps_all_bad,
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("ps_case", ["mixed", "all_masked"])
def test_pp2dint_and_ppvvel_masked_ps_parity_and_validation(
    dtype: Any,
    reversed_levels: bool,
    ps_case: str,
) -> None:
    """pressure_pp2dint and pressure_ppvvel must mask invalid-ps columns to NaN and validate (ak, bk)."""
    dask_array = pytest.importorskip("dask.array")
    nlev = 6
    dt = np.dtype(dtype)
    ak, bk = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    ps_np = _masked_ps(ps_case)
    ncol = ps_np.size
    invalid = ~(np.isfinite(ps_np) & (ps_np > 0.0))
    levels = np.array([25_000.0, 55_000.0, 85_000.0], dtype=np.float64)
    col_targets = np.broadcast_to(levels[None, :], (ncol, levels.size)).copy()

    vals_2d = (
        220.0 + np.arange(ncol * nlev, dtype=np.float64).reshape(ncol, nlev) * 2.0
    ).astype(dt)
    vvel_2d = (
        -0.5 + np.arange(ncol * nlev, dtype=np.float64).reshape(ncol, nlev) * 0.04
    ).astype(dt)
    rtol, atol = (1e-4, 1e-3) if dt == np.dtype(np.float32) else (1e-11, 1e-12)

    for log_p in (False, True):
        out_1d = rs.pressure_pp2dint(vals_2d, ak, bk, ps_np, levels, log_pressure=log_p)
        out_col = rs.column_pressure_pp2dint(
            vals_2d, ak, bk, ps_np, col_targets, log_pressure=log_p
        )
        np.testing.assert_allclose(
            out_col, out_1d, rtol=rtol, atol=atol, equal_nan=True
        )
        assert np.all(np.isnan(out_1d[invalid]))
        if ps_case == "mixed":
            ref0 = rs.pressure_pp2dint(
                vals_2d[:1], ak, bk, ps_np[:1], levels, log_pressure=log_p
            )
            np.testing.assert_allclose(out_1d[:1], ref0, rtol=rtol, atol=atol)

    for omega_over_p in (False, True):
        v_1d = rs.pressure_ppvvel(
            vvel_2d, ak, bk, ps_np, levels, omega_over_p=omega_over_p
        )
        v_col = rs.column_pressure_ppvvel(
            vvel_2d, ak, bk, ps_np, col_targets, omega_over_p=omega_over_p
        )
        np.testing.assert_allclose(v_col, v_1d, rtol=rtol, atol=atol, equal_nan=True)
        assert np.all(np.isnan(v_1d[invalid]))
        if ps_case == "mixed":
            vref0 = rs.pressure_ppvvel(
                vvel_2d[:1], ak, bk, ps_np[:1], levels, omega_over_p=omega_over_p
            )
            np.testing.assert_allclose(v_1d[:1], vref0, rtol=rtol, atol=atol)

    # High-level xarray eager + Dask lazy parity for fp.pressure_pp2dint & fp.diagnose_vertical_velocity
    vals_da = xr.DataArray(vals_2d.T.copy(), dims=("level", "col"))
    vvel_da = xr.DataArray(vvel_2d.T.copy(), dims=("level", "col"))
    ps_da = xr.DataArray(ps_np, dims=("col",))

    pp2_eager = fp.pressure_pp2dint(
        vals_da,
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
        log_pressure=True,
    )
    pp2_lazy = fp.pressure_pp2dint(
        vals_da.chunk({"level": nlev, "col": 2}),
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da.chunk({"col": 2}),
        log_pressure=True,
    )
    assert isinstance(pp2_lazy.data, dask_array.Array)
    np.testing.assert_allclose(
        pp2_lazy.compute().values,
        pp2_eager.values,
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )
    assert np.all(np.isnan(pp2_eager.values[:, invalid]))

    vv_eager = fp.diagnose_vertical_velocity(
        vvel_da,
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da,
    )
    vv_lazy = fp.diagnose_vertical_velocity(
        vvel_da.chunk({"level": nlev, "col": 2}),
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da.chunk({"col": 2}),
    )
    assert isinstance(vv_lazy.data, dask_array.Array)
    np.testing.assert_allclose(
        vv_lazy.compute().values,
        vv_eager.values,
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )
    assert np.all(np.isnan(vv_eager.values[:, invalid]))

    # Non-monotonic (ak, bk) must still raise ValueError even when all ps are masked.
    ak_bad = np.array([0.0, 60_000.0, 10_000.0, 25_000.0, 12_000.0, 5_000.0, 0.0])
    bk_bad = np.array([0.0, 0.0, 0.1, 0.3, 0.5, 0.8, 1.0])
    with pytest.raises(ValueError):
        rs.pressure_pp2dint(vals_2d, ak_bad, bk_bad, ps_np, levels)
    with pytest.raises(ValueError):
        rs.column_pressure_pp2dint(vals_2d, ak_bad, bk_bad, ps_np, col_targets)
    with pytest.raises(ValueError):
        rs.pressure_ppvvel(vvel_2d, ak_bad, bk_bad, ps_np, levels)
    with pytest.raises(ValueError):
        rs.column_pressure_ppvvel(vvel_2d, ak_bad, bk_bad, ps_np, col_targets)
