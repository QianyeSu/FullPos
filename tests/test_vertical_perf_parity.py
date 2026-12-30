"""Parity tests for tiled pressure continuity, parallel column_cumsum, MSF, conservative hybrid targets, and native f32 diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
from fullpos import (
    StreamingVerticalVelocityAccumulator,
    column_cumsum,
    diagnose_potential_vorticity,
    diagnose_relative_humidity,
    mass_streamfunction,
    regular_latlon_grid,
    vertical_conservative_remap,
    vertical_velocity,
)
from fullpos._vertical.vertical_velocity import _compute_u_grad_lnps, _find_horiz_axes
from fullpos.operators import _grid_horiz_shape

_TOL = {
    np.float64: {"rtol": 1e-11, "atol": 1e-12},
    np.float32: {"rtol": 1e-5, "atol": 1e-6},
}
_GRID = regular_latlon_grid(
    resolution=15.0
)  # (12, 24) -> 288 cols (> strided_tile_cols=64)
_NLAT, _NLON = _GRID.nlat, _GRID.nlon


def _hybrid(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.where(eta <= 0.2, 0.0, np.maximum((eta - 0.2) / 0.8, 0.0) ** 1.5)
    bk[0], bk[-1] = 0.0, 1.0
    ak = np.maximum(100_000.0 * (eta - bk), 0.0)
    ak[0], ak[-1] = 0.0, 0.0
    return ak, bk


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("output", ["omega", "w"])
@pytest.mark.parametrize("loc", ["full", "half"])
def test_pressure_vertical_velocity_tiled_matches_streaming_and_threads(
    dtype, axis, output, loc
) -> None:
    rng = np.random.default_rng(101)
    nlev = 6
    shape = (nlev, _NLAT, _NLON)
    div = np.moveaxis((rng.standard_normal(shape) * 1e-5).astype(dtype), 0, axis).copy()
    temp = np.moveaxis(
        (240.0 + 15.0 * rng.standard_normal(shape)).astype(dtype), 0, axis
    ).copy()
    ps = (96_000.0 + 3_000.0 * rng.random((_NLAT, _NLON))).astype(np.float64)
    p_half = np.linspace(10_000.0, 100_000.0, nlev + 1)

    kw = {
        "half_pressures": p_half,
        "surface_pressure": ps,
        "temperature": temp,
        "axis": axis,
        "output": output,
        "level_location": loc,
    }
    one = vertical_velocity(div, num_threads=1, auto_stream=False, **kw)
    many = vertical_velocity(div, num_threads=4, auto_stream=False, **kw)
    streamed = vertical_velocity(div, auto_stream=True, chunks=2, **kw)
    np.testing.assert_array_equal(np.asarray(one), np.asarray(many))
    np.testing.assert_allclose(
        np.asarray(one), np.asarray(streamed), equal_nan=True, **_TOL[dtype]
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("output", ["omega", "sigma_dot"])
def test_streaming_vvel_fused_uv_matches_precomputed(dtype, axis, output) -> None:
    rng = np.random.default_rng(202)
    nlev = 6
    ak, bk = _hybrid(nlev)
    shape = (nlev, _NLAT, _NLON)
    div = np.moveaxis((rng.standard_normal(shape) * 1e-5).astype(dtype), 0, axis).copy()
    u = np.moveaxis((rng.standard_normal(shape) * 10.0).astype(dtype), 0, axis).copy()
    v = np.moveaxis((rng.standard_normal(shape) * 10.0).astype(dtype), 0, axis).copy()
    ps = (98_000.0 + 2_000.0 * rng.random((_NLAT, _NLON))).astype(np.float64)
    dt = (rng.standard_normal((_NLAT, _NLON)) * 1e-6).astype(np.float64)
    norm_ax = axis % div.ndim
    h_axes = _find_horiz_axes(u.shape, norm_ax, _grid_horiz_shape(_GRID))
    ug, _ = _compute_u_grad_lnps(
        u, v, ps, grid_obj=_GRID, v_axis=norm_ax, h_axes=h_axes
    )

    acc_pre = StreamingVerticalVelocityAccumulator(
        div.shape,
        axis=axis,
        grid=_GRID,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        dlnps_dt=dt,
        output=output,
        dtype=dtype,
    )
    acc_fus = StreamingVerticalVelocityAccumulator(
        div.shape,
        axis=axis,
        grid=_GRID,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        dlnps_dt=dt,
        output=output,
        dtype=dtype,
    )
    pieces_pre, pieces_fus = [], []
    for ks, ke in ((0, 3), (3, nlev)):
        sl = (slice(None),) * norm_ax + (slice(ks, ke),)
        pieces_pre.append(
            acc_pre.update(div[sl], u_grad_lnps_chunk=ug[sl], k_start=ks, k_stop=ke)
        )
        pieces_fus.append(
            acc_fus.update(div[sl], u_chunk=u[sl], v_chunk=v[sl], k_start=ks, k_stop=ke)
        )
    out_pre = np.concatenate(pieces_pre, axis=norm_ax)
    out_fus = np.concatenate(pieces_fus, axis=norm_ax)
    np.testing.assert_allclose(out_fus, out_pre, equal_nan=True, **_TOL[dtype])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("direction", ["top_down", "bottom_up"])
@pytest.mark.parametrize("coord_mode", ["hybrid", "p1d", "pnd"])
def test_column_cumsum_n_outer_1_parallel_tiles_parity(
    dtype, direction, coord_mode
) -> None:
    rng = np.random.default_rng(303)
    nlev = 6
    x = (rng.standard_normal((nlev, _NLAT, _NLON)) * 5.0).astype(dtype)
    ps = (97_000.0 + 3_000.0 * rng.random((_NLAT, _NLON))).astype(np.float64)
    ak, bk = _hybrid(nlev)
    if coord_mode == "hybrid":
        kw = {"hybrid_coefficients": (ak, bk), "surface_pressure": ps}
    elif coord_mode == "p1d":
        kw = {
            "pressure": np.linspace(10_000.0, 100_000.0, nlev),
            "surface_pressure": ps,
        }
    else:
        p_nd = (
            ak[:-1, None, None]
            + 0.5 * (ak[1:] - ak[:-1])[:, None, None]
            + (0.5 * (bk[:-1] + bk[1:])[:, None, None] * ps[None, :, :])
        )
        kw = {"pressure": p_nd, "surface_pressure": ps}
    one = column_cumsum(
        x, axis=0, direction=direction, num_threads=1, auto_stream=False, **kw
    )
    many = column_cumsum(
        x, axis=0, direction=direction, num_threads=4, auto_stream=False, **kw
    )
    np.testing.assert_allclose(
        np.asarray(many), np.asarray(one), equal_nan=True, **_TOL[dtype]
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("below_surface", ["mask", "clamp", "zero"])
def test_msf_pressure_1d_descending_matches_ascending(dtype, below_surface) -> None:
    rng = np.random.default_rng(404)
    nlev = 5
    p_asc = np.linspace(10_000.0, 95_000.0, nlev)
    v_asc = rng.standard_normal((nlev, _NLAT, _NLON)).astype(dtype) * 5.0
    ps = (85_000.0 + 10_000.0 * rng.random((_NLAT, _NLON))).astype(np.float64)
    targets = np.array([20_000.0, 50_000.0, 88_000.0])

    psi_ref, lat_ref = mass_streamfunction(
        v_asc,
        grid=_GRID,
        axis="meridional",
        pressure=p_asc,
        surface_pressure=ps,
        target_pressures=targets,
        vertical_axis=0,
        below_surface=below_surface,
        auto_stream=False,
    )
    psi_got, lat_got = mass_streamfunction(
        v_asc[::-1].copy(),
        grid=_GRID,
        axis="meridional",
        pressure=p_asc[::-1].copy(),
        surface_pressure=ps,
        target_pressures=targets,
        vertical_axis=0,
        below_surface=below_surface,
        auto_stream=False,
    )
    np.testing.assert_allclose(
        np.asarray(lat_got), np.asarray(lat_ref), **_TOL[np.float64]
    )
    np.testing.assert_allclose(
        np.asarray(psi_got), np.asarray(psi_ref), equal_nan=True, **_TOL[dtype]
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("reversed_tgt", [False, True])
def test_conservative_streaming_hybrid_target_matches_monolithic(
    dtype, reversed_tgt
) -> None:
    rng = np.random.default_rng(505)
    nlev, nout = 6, 4
    ak_s, bk_s = _hybrid(nlev)
    ak_t, bk_t = _hybrid(nout)
    if reversed_tgt:
        ak_t, bk_t = ak_t[::-1].copy(), bk_t[::-1].copy()
    vals = (rng.standard_normal((nlev, _NLAT, _NLON)) + 2.0).astype(dtype)
    ps = (92_000.0 + 7_000.0 * rng.random((_NLAT, _NLON))).astype(np.float64)

    ref = vertical_conservative_remap(
        vals,
        hybrid_coefficients=(ak_s, bk_s),
        surface_pressure=ps,
        target_hybrid_coefficients=(ak_t, bk_t),
        axis=0,
        auto_stream=False,
    )
    with fp.resource_budget(max_mem="4KiB"):
        got = vertical_conservative_remap(
            vals,
            hybrid_coefficients=(ak_s, bk_s),
            surface_pressure=ps,
            target_hybrid_coefficients=(ak_t, bk_t),
            axis=0,
            chunks=2,
            auto_stream=True,
        )
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(ref), equal_nan=True, **_TOL[dtype]
    )


def test_diagnostics_pv_and_rh_preserve_float32_and_match_float64() -> None:
    xr = pytest.importorskip("xarray")
    rng = np.random.default_rng(606)
    nlev, nlat, nlon = 6, 8, 16  # N4 Gaussian grid
    ak, bk = _hybrid(nlev)
    attrs = {"GRIB_pv": np.concatenate([ak, bk])}
    dims = ("time", "hybrid", "latitude", "longitude")
    shape = (2, nlev, nlat, nlon)
    u32 = xr.DataArray(
        (10.0 + rng.standard_normal(shape)).astype(np.float32), dims=dims, attrs=attrs
    )
    v32 = xr.DataArray(
        (5.0 + rng.standard_normal(shape)).astype(np.float32), dims=dims, attrs=attrs
    )
    t32 = xr.DataArray(
        (260.0 + 10.0 * rng.standard_normal(shape)).astype(np.float32),
        dims=dims,
        attrs=attrs,
    )
    q32 = xr.DataArray(
        (0.005 * rng.random(shape)).astype(np.float32), dims=dims, attrs=attrs
    )
    sp = xr.DataArray(
        np.full((2, nlat, nlon), 98_000.0, dtype=np.float64),
        dims=("time", "latitude", "longitude"),
    )

    pv32 = diagnose_potential_vorticity(
        u=u32,
        v=v32,
        temperature=t32,
        surface_pressure=sp,
        specific_humidity=q32,
        source_grid="N4",
        chunks={"time": 1},
    )
    pv64 = diagnose_potential_vorticity(
        u=u32.astype(np.float64),
        v=v32.astype(np.float64),
        temperature=t32.astype(np.float64),
        surface_pressure=sp,
        specific_humidity=q32.astype(np.float64),
        source_grid="N4",
        chunks={"time": 1},
    )
    assert pv32.potential_vorticity.dtype == np.float32
    assert pv32.potential_temperature.dtype == np.float32
    np.testing.assert_allclose(
        pv32.potential_vorticity.values,
        pv64.potential_vorticity.values,
        rtol=1e-4,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        pv32.potential_temperature.values,
        pv64.potential_temperature.values,
        rtol=1e-5,
        atol=1e-3,
    )

    rh32 = diagnose_relative_humidity(
        t32, q32, surface_pressure=sp, chunks={"hybrid": 3}, auto_stream=True
    )
    rh64 = diagnose_relative_humidity(
        t32.astype(np.float64),
        q32.astype(np.float64),
        surface_pressure=sp,
        chunks={"hybrid": 3},
        auto_stream=True,
    )
    assert rh32.dtype == np.float32
    np.testing.assert_allclose(
        rh32.values, rh64.values, equal_nan=True, rtol=1e-5, atol=1e-6
    )
