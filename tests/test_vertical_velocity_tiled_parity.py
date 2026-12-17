"""Tiled / fused hybrid continuity kernel parity (``u . grad(ln ps)`` fused in the kernel).

The reference is the precomputed ``u_grad_lnps`` input path, which does not use the fused
``(u, v, grad_lnps_x, grad_lnps_y)`` arguments of the native kernel.
"""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import regular_latlon_grid, vertical_velocity
from fullpos._vertical.vertical_velocity import _compute_u_grad_lnps, _find_horiz_axes
from fullpos.operators import _grid_horiz_shape

_TOL = {
    np.float64: {"rtol": 1e-11, "atol": 1e-12},
    np.float32: {"rtol": 1e-6, "atol": 1e-7},
}
_GRID = regular_latlon_grid(resolution=15.0)
_NLAT, _NLON = _GRID.nlat, _GRID.nlon


def _hybrid(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1)
    bk = np.where(eta <= 0.2, 0.0, np.maximum((eta - 0.2) / 0.8, 0.0) ** 1.5)
    bk[0], bk[-1] = 0.0, 1.0
    ak = np.maximum(100_000.0 * (eta - bk), 0.0)
    ak[0], ak[-1] = 0.0, 0.0
    return ak, bk


def _fields(nlev: int, dtype: type, axis: int, *, with_nan: bool):
    rng = np.random.default_rng(11)
    shape = (nlev, _NLAT, _NLON)
    div = (rng.standard_normal(shape) * 1e-5).astype(dtype)
    u = (rng.standard_normal(shape) * 15.0).astype(dtype)
    v = (rng.standard_normal(shape) * 15.0).astype(dtype)
    t = (250.0 + 20.0 * rng.standard_normal(shape)).astype(dtype)
    lat = np.linspace(-1.0, 1.0, _NLAT)[:, None]
    lon = np.linspace(0.0, 2.0 * np.pi, _NLON, endpoint=False)[None, :]
    ps = (100_000.0 + 3_000.0 * np.sin(lon) * np.cos(lat) + 500.0 * lat).astype(
        np.float64
    )
    if with_nan:
        div[nlev // 2, 3, 5] = np.nan
        div[:, 7, 9] = np.nan
    moved = [np.moveaxis(a, 0, axis).copy() for a in (div, u, v, t)]
    return (*moved, ps)


def _kw(axis: int, ps, output: str, location: str, skipna: bool, nlev: int, dlnps_dt):
    ak, bk = _hybrid(nlev)
    return {
        "hybrid_coefficients": (ak, bk),
        "surface_pressure": ps,
        "axis": axis,
        "output": output,
        "level_location": location,
        "skipna": skipna,
        "dlnps_dt": dlnps_dt,
    }


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("output", ["omega", "w", "sigma_dot"])
@pytest.mark.parametrize("location", ["full", "half"])
@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("explicit_dt", [False, True])
def test_fused_uv_matches_precomputed_u_grad(
    dtype, axis, output, location, skipna, explicit_dt
) -> None:
    nlev = 7
    div, u, v, t, ps = _fields(nlev, dtype, axis, with_nan=True)
    dlnps_dt = (
        (1e-6 * np.cos(np.linspace(0.0, 3.0, _NLAT))[:, None] * np.ones((1, _NLON)))
        if explicit_dt
        else None
    )
    kw = _kw(axis, ps, output, location, skipna, nlev, dlnps_dt)
    extra = {"temperature": t} if output == "w" else {}
    norm_axis = axis % div.ndim
    h_axes = _find_horiz_axes(u.shape, norm_axis, _grid_horiz_shape(_GRID))
    ug, _ = _compute_u_grad_lnps(
        u, v, ps, grid_obj=_GRID, v_axis=norm_axis, h_axes=h_axes
    )
    ref = vertical_velocity(div, u_grad_lnps=ug, **extra, **kw)
    out = vertical_velocity(div, u=u, v=v, grid=_GRID, **extra, **kw)
    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    np.testing.assert_allclose(
        np.asarray(out), np.asarray(ref), equal_nan=True, **_TOL[dtype]
    )
    assert np.isfinite(np.asarray(ref)).any()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, -1])
def test_fused_uv_without_div_matches_precomputed(dtype, axis) -> None:
    """``div=None`` computes the divergence from ``(u, v)``; both paths must agree."""
    nlev = 5
    div, u, v, _, ps = _fields(nlev, dtype, axis, with_nan=False)
    kw = _kw(axis, ps, "omega", "full", False, nlev, None)
    norm_axis = axis % u.ndim
    h_axes = _find_horiz_axes(u.shape, norm_axis, _grid_horiz_shape(_GRID))
    ug, _ = _compute_u_grad_lnps(
        u, v, ps, grid_obj=_GRID, v_axis=norm_axis, h_axes=h_axes
    )
    ref = vertical_velocity(u=u, v=v, grid=_GRID, u_grad_lnps=ug, **kw)
    out = vertical_velocity(u=u, v=v, grid=_GRID, **kw)
    np.testing.assert_allclose(
        np.asarray(out), np.asarray(ref), equal_nan=True, **_TOL[dtype]
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_single_level_matches_precomputed(dtype) -> None:
    nlev = 1
    div, u, v, _, ps = _fields(nlev, dtype, 0, with_nan=False)
    ak, bk = np.array([0.0, 0.0]), np.array([0.0, 1.0])
    kw = {
        "hybrid_coefficients": (ak, bk),
        "surface_pressure": ps,
        "axis": 0,
        "output": "sigma_dot",
    }
    h_axes = _find_horiz_axes(u.shape, 0, _grid_horiz_shape(_GRID))
    ug, _ = _compute_u_grad_lnps(u, v, ps, grid_obj=_GRID, v_axis=0, h_axes=h_axes)
    ref = vertical_velocity(div, u_grad_lnps=ug, **kw)
    out = vertical_velocity(div, u=u, v=v, grid=_GRID, **kw)
    np.testing.assert_allclose(
        np.asarray(out), np.asarray(ref), equal_nan=True, **_TOL[dtype]
    )
    assert out.shape == (1, _NLAT, _NLON)


@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("output", ["omega", "sigma_dot"])
def test_thread_count_does_not_change_result(axis, output) -> None:
    nlev = 9
    div, u, v, _, ps = _fields(nlev, np.float32, axis, with_nan=True)
    kw = _kw(axis, ps, output, "half", True, nlev, None)
    one = np.asarray(vertical_velocity(div, u=u, v=v, grid=_GRID, num_threads=1, **kw))
    many = np.asarray(vertical_velocity(div, u=u, v=v, grid=_GRID, num_threads=4, **kw))
    np.testing.assert_array_equal(one, many)


def test_xarray_fused_matches_numpy() -> None:
    xr = pytest.importorskip("xarray")
    nlev = 6
    dtype = np.float32
    div, u, v, _, ps = _fields(nlev, dtype, 0, with_nan=True)
    dims = ("level", "lat", "lon")
    da = {
        name: xr.DataArray(arr, dims=dims)
        for name, arr in (("div", div), ("u", u), ("v", v))
    }
    ps_da = xr.DataArray(ps, dims=("lat", "lon"))
    kw = _kw(0, ps, "sigma_dot", "full", True, nlev, None)
    ref = vertical_velocity(div, u=u, v=v, grid=_GRID, **kw)
    kw_x = {**kw, "surface_pressure": ps_da, "vertical_dim": "level"}
    out = vertical_velocity(da["div"], u=da["u"], v=da["v"], grid=_GRID, **kw_x)
    np.testing.assert_allclose(
        np.asarray(out.values), np.asarray(ref), equal_nan=True, **_TOL[dtype]
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("output", ["omega", "sigma_dot"])
def test_leading_time_dimension_matches_precomputed(dtype, output) -> None:
    """``(time, level, lat, lon)`` with ``axis=1`` exercises several outer planes."""
    nlev = 6
    div, u, v, _, ps = _fields(nlev, dtype, 0, with_nan=True)
    stack = lambda a: np.stack([a, 0.5 * a + 1e-7], axis=0).astype(dtype)  # noqa: E731
    div, u, v = stack(div), stack(u), stack(v)
    ps4 = np.stack([ps, 1.001 * ps], axis=0)
    kw = _kw(1, ps4, output, "half", True, nlev, None)
    h_axes = _find_horiz_axes(u.shape, 1, _grid_horiz_shape(_GRID))
    ug, _ = _compute_u_grad_lnps(u, v, ps4, grid_obj=_GRID, v_axis=1, h_axes=h_axes)
    ref = vertical_velocity(div, u_grad_lnps=ug, **kw)
    out = vertical_velocity(div, u=u, v=v, grid=_GRID, **kw)
    np.testing.assert_allclose(
        np.asarray(out), np.asarray(ref), equal_nan=True, **_TOL[dtype]
    )
    assert out.shape == (2, nlev + 1, _NLAT, _NLON)
