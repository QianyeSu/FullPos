"""Dual-path parity tests for APACHE and terrain-ps hybrid validation and masked surface pressure."""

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
    nlev: int = 6,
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


def _invalid_hybrid_grids(
    nlev: int,
    *,
    reversed_levels: bool,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    ak_base, bk_base = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    top_idx = nlev if reversed_levels else 0

    ak_neg = ak_base.copy()
    ak_neg[top_idx] = -100.0

    ak_nonmono = ak_base.copy()
    ak_nonmono[2] = 60_000.0
    ak_nonmono[3] = 5_000.0

    ak_nan = ak_base.copy()
    ak_nan[1] = np.nan

    bk_inf = bk_base.copy()
    bk_inf[1] = np.inf

    return [
        ("negative_top_ak", ak_neg, bk_base.copy()),
        ("non_monotonic", ak_nonmono, bk_base.copy()),
        ("nan_ak", ak_nan, bk_base.copy()),
        ("inf_bk", ak_base.copy(), bk_inf),
    ]


def _build_coupled_dataset(
    *,
    nlev: int = 6,
    shape_horiz: tuple[int, ...] = (2, 3),
    reversed_levels: bool = False,
    dtype: Any = np.float64,
    zero_q: bool = False,
    include_tracer: bool = True,
) -> tuple[xr.Dataset, tuple[str, ...]]:
    dt = np.dtype(dtype)
    eta = np.linspace(0.05, 1.0, nlev, dtype=np.float64)
    if reversed_levels:
        eta = eta[::-1].copy()

    if len(shape_horiz) == 1:
        horiz_dims = ("col",)
        full_dims = ("level", "col")
        full_shape = (nlev, shape_horiz[0])
        pert = np.linspace(-1.0, 1.0, shape_horiz[0], dtype=np.float64)[None, :]
        eta_b = eta[:, None]
    elif len(shape_horiz) == 2:
        horiz_dims = ("lat", "lon")
        full_dims = ("level", "lat", "lon")
        full_shape = (nlev, shape_horiz[0], shape_horiz[1])
        pert = np.linspace(
            -1.0, 1.0, shape_horiz[0] * shape_horiz[1], dtype=np.float64
        ).reshape(1, shape_horiz[0], shape_horiz[1])
        eta_b = eta[:, None, None]
    else:
        horiz_dims = ("time", "lat", "lon")
        full_dims = ("time", "level", "lat", "lon")
        full_shape = (shape_horiz[0], nlev, shape_horiz[1], shape_horiz[2])
        pert = np.linspace(
            -1.0,
            1.0,
            shape_horiz[0] * shape_horiz[1] * shape_horiz[2],
            dtype=np.float64,
        ).reshape(shape_horiz[0], 1, shape_horiz[1], shape_horiz[2])
        eta_b = eta[None, :, None, None]

    t_vals = np.broadcast_to(215.0 + 75.0 * eta_b + pert, full_shape).astype(dt).copy()
    q_vals = (
        np.zeros(full_shape, dtype=dt)
        if zero_q
        else np.broadcast_to(0.012 * (eta_b**2) + 1e-4 * np.abs(pert), full_shape)
        .astype(dt)
        .copy()
    )
    u_vals = (
        np.broadcast_to(18.0 - 8.0 * eta_b + 0.5 * pert, full_shape).astype(dt).copy()
    )
    v_vals = (
        np.broadcast_to(-4.0 + 6.0 * eta_b - 0.3 * pert, full_shape).astype(dt).copy()
    )

    data_vars: dict[str, xr.DataArray] = {
        "t": xr.DataArray(t_vals, dims=full_dims, name="t"),
        "q": xr.DataArray(q_vals, dims=full_dims, name="q"),
        "u": xr.DataArray(u_vals, dims=full_dims, name="u"),
        "v": xr.DataArray(v_vals, dims=full_dims, name="v"),
    }
    if include_tracer:
        tr_vals = (
            np.broadcast_to(50.0 + 25.0 * eta_b + 2.0 * pert, full_shape)
            .astype(dt)
            .copy()
        )
        data_vars["o3"] = xr.DataArray(tr_vals, dims=full_dims, name="o3")
    return xr.Dataset(data_vars), horiz_dims


def _surface_pressure_da(
    shape_horiz: tuple[int, ...],
    horiz_dims: tuple[str, ...],
    *,
    mode: str,
) -> xr.DataArray:
    ncol = int(np.prod(shape_horiz))
    if mode == "clean":
        vals = np.linspace(98_000.0, 101_325.0, ncol, dtype=np.float64)
    elif mode == "mixed":
        pattern = np.array(
            [101_325.0, np.nan, 0.0, -500.0, np.inf, -np.inf], dtype=np.float64
        )
        vals = np.resize(pattern, ncol).copy()
        vals[0] = 101_325.0
        vals[-1] = 99_400.0
    elif mode == "all_masked":
        pattern = np.array(
            [np.nan, 0.0, -500.0, np.inf, -np.inf, -1.0], dtype=np.float64
        )
        vals = np.resize(pattern, ncol).copy()
    else:
        raise ValueError(f"unknown ps mode: {mode}")
    return xr.DataArray(vals.reshape(shape_horiz), dims=horiz_dims, name="sp")


@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("shape_horiz", [(6,), (2, 3), (2, 2, 3)])
def test_coupled_interpolate_to_pressure_rejects_invalid_hybrid_coeffs_all_paths(
    reversed_levels: bool,
    shape_horiz: tuple[int, ...],
) -> None:
    """Coupled APACHE pressure interpolation must reject invalid (ak, bk) across eager, streaming, budget, and Dask."""
    nlev = 6
    ds, horiz_dims = _build_coupled_dataset(
        nlev=nlev, shape_horiz=shape_horiz, reversed_levels=reversed_levels
    )
    ps = _surface_pressure_da(shape_horiz, horiz_dims, mode="clean")
    levels = np.array([30_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    dask = pytest.importorskip("dask.array")
    chunk_spec = {d: max(1, ds.sizes[d] // 2) for d in horiz_dims}
    ds_lazy = ds.chunk(chunk_spec)
    ps_lazy = ps.chunk(chunk_spec)
    assert isinstance(ds_lazy["t"].data, dask.Array)

    for _label, ak_bad, bk_bad in _invalid_hybrid_grids(
        nlev, reversed_levels=reversed_levels
    ):
        with pytest.raises(ValueError):
            interpolate_to_pressure(
                ds,
                levels=levels,
                hybrid_coefficients=(ak_bad, bk_bad),
                surface_pressure=ps,
                auto_stream=False,
            )
        with pytest.raises(ValueError):
            interpolate_to_pressure(
                ds,
                levels=levels,
                hybrid_coefficients=(ak_bad, bk_bad),
                surface_pressure=ps,
                auto_stream=True,
                chunks=chunk_spec,
            )
        with fp.resource_budget(max_mem="4KiB"), pytest.raises(ValueError):
            interpolate_to_pressure(
                ds,
                levels=levels,
                hybrid_coefficients=(ak_bad, bk_bad),
                surface_pressure=ps,
                auto_stream=None,
            )
        with pytest.raises(ValueError):
            interpolate_to_pressure(
                ds_lazy,
                levels=levels,
                hybrid_coefficients=(ak_bad, bk_bad),
                surface_pressure=ps_lazy,
            ).compute()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("reversed_levels", [False, True])
@pytest.mark.parametrize("shape_horiz", [(2, 3), (2, 2, 3)])
@pytest.mark.parametrize("ps_mode", ["mixed", "all_masked"])
def test_coupled_interpolate_to_pressure_masked_ps_parity_across_paths(
    dtype: Any,
    reversed_levels: bool,
    shape_horiz: tuple[int, ...],
    ps_mode: str,
) -> None:
    """Coupled APACHE pressure interpolation must match scalar/wind-pair and streaming NaN masking."""
    nlev = 6
    ak, bk = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    ds, horiz_dims = _build_coupled_dataset(
        nlev=nlev,
        shape_horiz=shape_horiz,
        reversed_levels=reversed_levels,
        dtype=dtype,
    )
    ps = _surface_pressure_da(shape_horiz, horiz_dims, mode=ps_mode)
    levels = np.array([25_000.0, 50_000.0, 85_000.0], dtype=np.float64)
    chunk_spec = {d: max(1, ds.sizes[d] // 2) for d in horiz_dims}

    mono = interpolate_to_pressure(
        ds,
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        auto_stream=False,
    )
    streamed = interpolate_to_pressure(
        ds,
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        auto_stream=True,
        chunks=chunk_spec,
    )
    with fp.resource_budget(max_mem="4KiB"):
        budgeted = interpolate_to_pressure(
            ds,
            levels=levels,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            auto_stream=None,
        )

    dask = pytest.importorskip("dask.array")
    lazy = interpolate_to_pressure(
        ds.chunk(chunk_spec),
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps.chunk(chunk_spec),
    )
    assert isinstance(lazy["t"].data, dask.Array)
    lazy_computed = lazy.compute()

    # Independent scalar/wind-pair reference paths
    q_ref = interpolate_to_pressure(
        ds["q"],
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        auto_stream=False,
    )
    uv_ref = interpolate_to_pressure(
        xr.Dataset({"u": ds["u"], "v": ds["v"]}),
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        auto_stream=False,
    )
    tr_ref = interpolate_to_pressure(
        ds["o3"],
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        auto_stream=False,
    )

    rtol = 1e-11 if dtype == np.float64 else 1e-5
    atol = 1e-12 if dtype == np.float64 else 1e-5
    invalid_mask = ~(np.isfinite(ps.values) & (ps.values > 0.0))

    for var in ("t", "q", "u", "v", "o3"):
        np.testing.assert_allclose(
            mono[var].values,
            streamed[var].values,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            mono[var].values,
            budgeted[var].values,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            mono[var].values,
            lazy_computed[var].values,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
        v_axis = mono[var].dims.index("pressure")
        expected_nan = np.broadcast_to(
            np.expand_dims(invalid_mask, axis=v_axis), mono[var].shape
        )
        np.testing.assert_array_equal(np.isnan(mono[var].values), expected_nan)

    np.testing.assert_allclose(
        mono["q"].values, q_ref.values, rtol=rtol, atol=atol, equal_nan=True
    )
    np.testing.assert_allclose(
        mono["u"].values, uv_ref["u"].values, rtol=rtol, atol=atol, equal_nan=True
    )
    np.testing.assert_allclose(
        mono["v"].values, uv_ref["v"].values, rtol=rtol, atol=atol, equal_nan=True
    )
    np.testing.assert_allclose(
        mono["o3"].values, tr_ref.values, rtol=rtol, atol=atol, equal_nan=True
    )

    if dtype == np.float64 and shape_horiz == (2, 3):
        ds_dry, dry_horiz = _build_coupled_dataset(
            nlev=nlev,
            shape_horiz=shape_horiz,
            reversed_levels=reversed_levels,
            dtype=np.float64,
            zero_q=True,
        )
        ps_dry = _surface_pressure_da(shape_horiz, dry_horiz, mode=ps_mode)
        dry_coupled = interpolate_to_pressure(
            ds_dry,
            levels=levels,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_dry,
            auto_stream=False,
        )
        dry_scalar_t = interpolate_to_pressure(
            ds_dry["t"],
            levels=levels,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps_dry,
            auto_stream=False,
        )
        np.testing.assert_allclose(
            dry_coupled["t"].values,
            dry_scalar_t.values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize("reversed_levels", [False, True])
def test_coupled_poro_diff_fpps_and_model_levels_validation_and_masked_ps(
    reversed_levels: bool,
) -> None:
    """Changed-orography fpps_terrain_ps and coupled APACHE model-level remapping validate (ak, bk) and mask invalid ps."""
    nlev = 6
    shape_horiz = (2, 3)
    ak, bk = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    ak_tgt, bk_tgt = _hybrid_grid(5, ak_top=0.0, reversed_levels=reversed_levels)
    ds, horiz_dims = _build_coupled_dataset(
        nlev=nlev, shape_horiz=shape_horiz, reversed_levels=reversed_levels
    )
    ps = _surface_pressure_da(shape_horiz, horiz_dims, mode="mixed")
    oro1 = xr.DataArray(
        np.full(shape_horiz, 1_500.0, dtype=np.float64), dims=horiz_dims
    )
    oro2 = xr.DataArray(
        np.full(shape_horiz, 5_500.0, dtype=np.float64), dims=horiz_dims
    )
    levels = np.array([30_000.0, 60_000.0, 85_000.0], dtype=np.float64)
    chunk_spec = {"lat": 1, "lon": 2}
    dask = pytest.importorskip("dask.array")

    # 1. Changed-orography pressure interpolation exercises fpps_terrain_ps -> apache_remap_927
    p_eager = interpolate_to_pressure(
        ds,
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        source_orography=oro1,
        target_orography=oro2,
        lescale=True,
        pdpblc=10_000.0,
        auto_stream=False,
    )
    p_lazy = interpolate_to_pressure(
        ds.chunk(chunk_spec),
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps.chunk(chunk_spec),
        source_orography=oro1.chunk(chunk_spec),
        target_orography=oro2.chunk(chunk_spec),
        lescale=True,
        pdpblc=10_000.0,
    )
    assert isinstance(p_lazy["t"].data, dask.Array)
    p_lazy_val = p_lazy.compute()

    invalid_mask = ~(np.isfinite(ps.values) & (ps.values > 0.0))
    for var in ("t", "q", "u", "v", "o3"):
        np.testing.assert_allclose(
            p_eager[var].values,
            p_lazy_val[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        expected_nan = np.broadcast_to(invalid_mask[None, :, :], p_eager[var].shape)
        np.testing.assert_array_equal(np.isnan(p_eager[var].values), expected_nan)

    # 2. Changed-orography coupled model-level remapping exercises both fpps_terrain_ps and ApacheTarget::Hybrid
    ml_eager = interpolate_to_model_levels(
        ds,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        source_orography=oro1,
        target_orography=oro2,
        lescale=True,
        pdpblc=10_000.0,
        auto_stream=False,
    )
    ml_lazy = interpolate_to_model_levels(
        ds.chunk(chunk_spec),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps.chunk(chunk_spec),
        source_orography=oro1.chunk(chunk_spec),
        target_orography=oro2.chunk(chunk_spec),
        lescale=True,
        pdpblc=10_000.0,
    ).compute()

    for var in ("t", "q", "u", "v", "o3"):
        np.testing.assert_allclose(
            ml_eager[var].values,
            ml_lazy[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        expected_nan = np.broadcast_to(invalid_mask[None, :, :], ml_eager[var].shape)
        np.testing.assert_array_equal(np.isnan(ml_eager[var].values), expected_nan)

    # 3. Direct native fpps_terrain_ps and apache_remap_927 reject invalid source and target (ak, bk)
    t_2d = ds["t"].values.reshape(nlev, -1).T.copy()
    q_2d = ds["q"].values.reshape(nlev, -1).T.copy()
    ps_1d = ps.values.reshape(-1)
    oro1_1d = oro1.values.reshape(-1)
    oro2_1d = oro2.values.reshape(-1)

    for _label, ak_bad, bk_bad in _invalid_hybrid_grids(
        nlev, reversed_levels=reversed_levels
    ):
        with pytest.raises(ValueError):
            rs.fpps_terrain_ps(t_2d, ak_bad, bk_bad, ps_1d, oro1_1d, oro2_1d, q=q_2d)
        with pytest.raises(ValueError):
            rs.apache_remap_927(t_2d, ak_bad, bk_bad, ps_1d, target_levels=levels)
        with pytest.raises(ValueError):
            rs.apache_remap_927(t_2d, ak, bk, ps_1d, target_ak=ak_bad, target_bk=bk_bad)


@pytest.mark.parametrize("reversed_levels", [False, True])
def test_fpps_terrain_ps_and_remap_927_propagate_nan_columns_across_paths(
    reversed_levels: bool,
) -> None:
    """Masked NaN T/q columns propagate NaN in fpps_terrain_ps and remap_model_levels_3d across monolithic, tight-budget, and Dask paths."""
    dask = pytest.importorskip("dask.array")
    nlev = 6
    ak, bk = _hybrid_grid(nlev, ak_top=0.0, reversed_levels=reversed_levels)
    ak_tgt, bk_tgt = _hybrid_grid(5, ak_top=0.0, reversed_levels=reversed_levels)
    bot_idx = 0 if reversed_levels else nlev - 1

    # 1. Direct native fpps_terrain_ps across 2D (n_inner=1) and strided (2, nlev, 3) layouts
    shape_horiz = (2, 3)
    ds, horiz_dims = _build_coupled_dataset(
        nlev=nlev, shape_horiz=shape_horiz, reversed_levels=reversed_levels
    )
    t_3d = ds["t"].values.copy()
    q_3d = ds["q"].values.copy()
    # (0, 0): valid; (0, 1): all-NaN t; (0, 2): bottom-level NaN t;
    # (1, 0): bottom-level NaN q; (1, 1): valid; (1, 2): valid with oro1 == oro2.
    t_3d[:, 0, 1] = np.nan
    t_3d[bot_idx, 0, 2] = np.nan
    q_3d[bot_idx, 1, 0] = np.nan
    t_2d = t_3d.reshape(nlev, -1).T.copy()
    q_2d = q_3d.reshape(nlev, -1).T.copy()

    ps_1d = np.full(6, 100_000.0, dtype=np.float64)
    oro1_up = np.array(
        [1000.0, 1000.0, 1000.0, 1000.0, 2000.0, 1500.0], dtype=np.float64
    )
    oro2_up = np.array(
        [2000.0, 2000.0, 2000.0, 2000.0, 1000.0, 1500.0], dtype=np.float64
    )
    # Include tiny sub-millimeter downward orography step (oro1=1000.0005 -> oro2=1000.0)
    oro1_dn = np.array(
        [2000.0, 1000.0005, 2000.0, 2000.0, 1000.0, 1500.0], dtype=np.float64
    )
    oro2_dn = np.array(
        [1000.0, 1000.0, 1000.0, 1000.0, 2000.0, 1500.0], dtype=np.float64
    )

    t_3d_strided = np.ascontiguousarray(t_3d.transpose(1, 0, 2))
    q_3d_strided = np.ascontiguousarray(q_3d.transpose(1, 0, 2))

    for is_upward, o1, o2 in ((True, oro1_up, oro2_up), (False, oro1_dn, oro2_dn)):
        out_2d = rs.fpps_terrain_ps(t_2d, ak, bk, ps_1d, o1, o2, q=q_2d)
        out_3d = rs.fpps_terrain_ps(
            t_3d_strided,
            ak,
            bk,
            ps_1d.reshape(shape_horiz),
            o1.reshape(shape_horiz),
            o2.reshape(shape_horiz),
            q=q_3d_strided,
        )
        np.testing.assert_allclose(
            out_3d.reshape(-1), out_2d, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        assert np.isfinite(out_2d[0]) and out_2d[0] > 0.0
        assert np.isnan(out_2d[1])
        assert np.isnan(out_2d[2])
        if is_upward:
            assert np.isnan(out_2d[3])
        else:
            assert np.isfinite(out_2d[3]) and out_2d[3] > 0.0
        assert np.isfinite(out_2d[4]) and out_2d[4] > 0.0
        assert out_2d[5] == ps_1d[5]

    # Invalid finite/infinite bottom temperature must still raise FullposNumericalError,
    # even on downward extrapolation alongside an unused upper-level NaN T or NaN q.
    t_zero = np.zeros_like(t_2d[:1])
    with pytest.raises(fp.FullposNumericalError):
        rs.fpps_terrain_ps(
            t_zero, ak, bk, ps_1d[:1], oro1_up[:1], oro2_up[:1], q=q_2d[:1]
        )

    bot_idx = 0 if reversed_levels else nlev - 1
    top_idx = nlev - 1 if reversed_levels else 0
    for bad_t in (np.inf, -np.inf):
        t_inf_top_nan = t_2d[:1].copy()
        t_inf_top_nan[0, top_idx] = np.nan
        t_inf_top_nan[0, bot_idx] = bad_t
        with pytest.raises(fp.FullposNumericalError):
            rs.fpps_terrain_ps(
                t_inf_top_nan, ak, bk, ps_1d[:1], oro1_dn[:1], oro2_dn[:1], q=q_2d[:1]
            )

        t_inf_q_nan = t_2d[:1].copy()
        t_inf_q_nan[0, bot_idx] = bad_t
        q_bot_nan = q_2d[:1].copy()
        q_bot_nan[0, bot_idx] = np.nan
        with pytest.raises(fp.FullposNumericalError):
            rs.fpps_terrain_ps(
                t_inf_q_nan, ak, bk, ps_1d[:1], oro1_dn[:1], oro2_dn[:1], q=q_bot_nan
            )

    # 2. Full remap_model_levels_3d parity: monolithic vs tight max_mem vs Dask lazy vs corphy mask
    ds_masked = ds.assign(
        t=xr.DataArray(t_3d, dims=ds["t"].dims),
        q=xr.DataArray(q_3d, dims=ds["q"].dims),
    )
    ps_da = xr.DataArray(ps_1d.reshape(shape_horiz), dims=horiz_dims, name="sp")
    oro1_da = xr.DataArray(oro1_up.reshape(shape_horiz), dims=horiz_dims)
    oro2_da = xr.DataArray(oro2_up.reshape(shape_horiz), dims=horiz_dims)
    chunk_spec = {"lat": 1, "lon": 2}

    mono = fp.remap_model_levels_3d(
        ds_masked,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=ps_da,
        source_orography=oro1_da,
        target_orography=oro2_da,
        sp_correction_method="fpps",
        lescale=True,
        pdpblc=10_000.0,
    )
    slabbed = fp.remap_model_levels_3d(
        ds_masked,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=ps_da,
        source_orography=oro1_da,
        target_orography=oro2_da,
        sp_correction_method="fpps",
        lescale=True,
        pdpblc=10_000.0,
        max_mem="4KiB",
    )
    lazy_ds = interpolate_to_model_levels(
        ds_masked.chunk(chunk_spec),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps_da.chunk(chunk_spec),
        source_orography=oro1_da.chunk(chunk_spec),
        target_orography=oro2_da.chunk(chunk_spec),
        lescale=True,
        pdpblc=10_000.0,
    )
    assert isinstance(lazy_ds["t"].data, dask.Array)
    lazy_val = lazy_ds.compute()

    corphy = fp.remap_model_levels_3d(
        ds_masked,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=ps_da,
        source_orography=oro1_da,
        target_orography=oro2_da,
        sp_correction_method="corphy",
        lescale=True,
        pdpblc=10_000.0,
    )

    for var in ("t", "q", "u", "v", "o3"):
        np.testing.assert_allclose(
            slabbed[var].values,
            mono[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            lazy_val[var].values,
            mono[var].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        # Masked all-NaN t (0, 1) and bottom-level NaN t (0, 2) propagate NaN across fpps paths
        assert np.all(np.isnan(mono[var].values[:, 0, 1]))
        assert np.all(np.isnan(mono[var].values[:, 0, 2]))
        assert np.all(np.isnan(corphy[var].values[:, 0, 1]))
        assert np.all(np.isnan(corphy[var].values[:, 0, 2]))
        # Clean valid columns remain finite across both oro1 != oro2 and oro1 == oro2
        assert np.all(np.isfinite(mono[var].values[:, 0, 0]))
        assert np.all(np.isfinite(mono[var].values[:, 1, 1]))
        assert np.all(np.isfinite(mono[var].values[:, 1, 2]))


@pytest.mark.parametrize(
    "method",
    ["corphy", "surface", "correct_surface_orography", "hydrostatic"],
)
def test_remap_model_levels_corphy_reversed_hybrid_and_constants_parity(
    method: str,
) -> None:
    """corphy and aliases pick the lowest atmospheric level regardless of hybrid order."""
    nlev = 6
    s = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 20_000.0 * s * (1.0 - s)
    ak[0] = 0.0
    bk = s**2
    t_prof = 212.0 + 78.0 * np.linspace(0.05, 1.0, nlev)
    t_top = np.broadcast_to(t_prof[:, None, None], (nlev, 2, 2)).copy()
    t_top[-1, 0, 1] = np.nan  # surface-layer mask

    ps = xr.DataArray(np.full((2, 2), 100_000.0), dims=("lat", "lon"), name="sp")
    ds_top = xr.Dataset(
        {"t": xr.DataArray(t_top, dims=("hybrid", "lat", "lon")), "sp": ps}
    )
    ds_bot = xr.Dataset(
        {"t": xr.DataArray(t_top[::-1].copy(), dims=("hybrid", "lat", "lon")), "sp": ps}
    )
    oro1 = xr.DataArray(np.full((2, 2), 1000.0), dims=("lat", "lon"))
    oro2 = xr.DataArray(np.full((2, 2), 5000.0), dims=("lat", "lon"))

    out_top = fp.remap_model_levels_3d(
        ds_top,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        source_orography=oro1,
        target_orography=oro2,
        sp_correction_method=method,
    )
    out_bot = fp.remap_model_levels_3d(
        ds_bot,
        hybrid_coefficients=(ak[::-1], bk[::-1]),
        target_hybrid_coefficients=(ak[::-1], bk[::-1]),
        surface_pressure=ps,
        source_orography=oro1,
        target_orography=oro2,
        sp_correction_method=method,
    )
    out_bot_slab = fp.remap_model_levels_3d(
        ds_bot,
        hybrid_coefficients=(ak[::-1], bk[::-1]),
        target_hybrid_coefficients=(ak[::-1], bk[::-1]),
        surface_pressure=ps,
        source_orography=oro1,
        target_orography=oro2,
        sp_correction_method=method,
        max_mem="4KiB",
    )

    np.testing.assert_allclose(
        out_bot["t"].values[::-1],
        out_top["t"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        out_bot["sp"].values,
        out_top["sp"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        out_bot_slab["t"].values,
        out_bot["t"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        out_bot_slab["sp"].values,
        out_bot["sp"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    assert np.all(np.isnan(out_bot["t"].values[:, 0, 1]))
    assert np.isnan(out_bot["sp"].values[0, 1])

    if method == "corphy":
        custom_tc = fp.ThermodynamicConstants(rd=320.0)
        out_top_c = fp.remap_model_levels_3d(
            ds_top,
            hybrid_coefficients=(ak, bk),
            target_hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            source_orography=oro1,
            target_orography=oro2,
            sp_correction_method="corphy",
            constants=custom_tc,
        )
        out_bot_c = fp.remap_model_levels_3d(
            ds_bot,
            hybrid_coefficients=(ak[::-1], bk[::-1]),
            target_hybrid_coefficients=(ak[::-1], bk[::-1]),
            surface_pressure=ps,
            source_orography=oro1,
            target_orography=oro2,
            sp_correction_method="corphy",
            constants=custom_tc,
        )
        np.testing.assert_allclose(
            out_bot_c["sp"].values,
            out_top_c["sp"].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
        assert not np.isclose(out_bot_c["sp"].values[0, 0], out_bot["sp"].values[0, 0])


@pytest.mark.parametrize("bad_kind", ["neg_top", "nonmonotonic", "nan", "inf"])
def test_hybrid_rh_w_and_target_pressure_reject_invalid_half_pressures(
    bad_kind: str,
) -> None:
    """gprh_hybrid, convert_vertical_velocity_hybrid, and target full-level pressures reject invalid half-levels."""
    from fullpos._vertical._hybrid import compute_target_full_level_pressures_tolerant
    from fullpos._vertical.diagnostics import diagnose_relative_humidity
    from fullpos._vertical.model_level import interpolate_to_model_levels
    from fullpos._vertical.thermodynamics import diagnose_vertical_velocity

    nlev = 6
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 20_000.0 * eta * (1.0 - eta)
    bk = eta**2
    ak[0] = ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0

    ak_bad = ak.copy()
    if bad_kind == "neg_top":
        ak_bad[0] = -100.0
    elif bad_kind == "nonmonotonic":
        ak_bad[2], ak_bad[3] = ak_bad[3] + 25_000.0, ak_bad[2] - 25_000.0
    elif bad_kind == "nan":
        ak_bad[0] = np.nan
    else:
        ak_bad[0] = np.inf

    t = xr.DataArray(
        np.broadcast_to(np.linspace(220.0, 290.0, nlev)[:, None], (nlev, 4)).copy(),
        dims=("level", "x"),
        name="t",
    )
    q = xr.DataArray(np.full((nlev, 4), 0.004), dims=("level", "x"), name="q")
    ps = xr.DataArray(
        np.array([101_000.0, 99_000.0, 98_000.0, 96_000.0]),
        dims=("x",),
        name="sp",
    )

    for use_dask in (False, True):
        t_in = t.chunk({"x": 2}) if use_dask else t
        q_in = q.chunk({"x": 2}) if use_dask else q
        ps_in = ps.chunk({"x": 2}) if use_dask else ps
        with pytest.raises(ValueError):
            res = diagnose_relative_humidity(
                t_in, q_in, hybrid_coefficients=(ak_bad, bk), surface_pressure=ps_in
            )
            if use_dask:
                res.compute()
        with pytest.raises(ValueError):
            res = diagnose_vertical_velocity(
                q_in,
                temperature=t_in,
                output="w",
                hybrid_coefficients=(ak_bad, bk),
                surface_pressure=ps_in,
            )
            if use_dask:
                res.compute()
        with pytest.raises(ValueError):
            res = interpolate_to_model_levels(
                q_in,
                hybrid_coefficients=(ak, bk),
                target_hybrid_coefficients=(ak_bad, bk),
                surface_pressure=ps_in,
                target_surface_pressure=ps_in,
            )
            if use_dask:
                res.compute()

    # Direct tolerant helper across all-valid, mixed-NaN, all-invalid, and ncol==0 surface pressures.
    for ps_case in (
        np.array([101_000.0, 98_000.0]),
        np.array([101_000.0, np.nan]),
        np.array([np.nan, -1.0]),
        np.array([], dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            compute_target_full_level_pressures_tolerant(ak_bad, bk, ps_case)

    # Empty ncol == 0 inputs also reject invalid hybrid coefficients consistently.
    t_empty = t.isel(x=slice(0, 0))
    q_empty = q.isel(x=slice(0, 0))
    ps_empty = ps.isel(x=slice(0, 0))
    with pytest.raises(ValueError):
        diagnose_relative_humidity(
            t_empty,
            q_empty,
            hybrid_coefficients=(ak_bad, bk),
            surface_pressure=ps_empty,
        )
    with pytest.raises(ValueError):
        diagnose_vertical_velocity(
            q_empty,
            temperature=t_empty,
            output="w",
            hybrid_coefficients=(ak_bad, bk),
            surface_pressure=ps_empty,
        )
    with pytest.raises(ValueError):
        interpolate_to_model_levels(
            q_empty,
            hybrid_coefficients=(ak, bk),
            target_hybrid_coefficients=(ak_bad, bk),
            surface_pressure=ps_empty,
            target_surface_pressure=ps_empty,
        )

    # Valid reversed hybrid ordering continues to succeed and matches top-down.
    p_top = compute_target_full_level_pressures_tolerant(
        ak, bk, np.array([101_000.0, np.nan])
    )
    p_bot = compute_target_full_level_pressures_tolerant(
        ak[::-1], bk[::-1], np.array([101_000.0, np.nan])
    )
    np.testing.assert_allclose(
        p_bot[:, ::-1], p_top, rtol=1e-12, atol=1e-12, equal_nan=True
    )
