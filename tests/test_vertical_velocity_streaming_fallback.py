"""Streaming vs monolithic parity for ``vertical_velocity`` inputs the single-pass accumulator cannot take."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
from fullpos import vertical_velocity

_NLEV = 10
_SHAPE_H = (4, 6)
_TOL = {
    np.float64: {"rtol": 1e-11, "atol": 1e-12},
    np.float32: {"rtol": 1e-5, "atol": 1e-6},
}


def _fields(
    dtype: type, axis: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    div = rng.standard_normal((_NLEV, *_SHAPE_H)).astype(dtype) * 1e-5
    ps = np.full(_SHAPE_H, 101325.0, dtype=dtype) + rng.standard_normal(
        _SHAPE_H
    ).astype(dtype)
    ak = np.linspace(0.0, 2000.0, _NLEV + 1)
    ak[-1] = 0.0
    bk = np.linspace(0.0, 1.0, _NLEV + 1)
    div = np.moveaxis(div, 0, axis).copy()
    return div, ps, ak, bk, np.linspace(10000.0, 100000.0, _NLEV)


def _call(div, axis, auto_stream, budget, **kw):
    if budget:
        with fp.resource_budget(max_mem="4KiB"):
            return vertical_velocity(div, axis=axis, auto_stream=auto_stream, **kw)
    return vertical_velocity(div, axis=axis, auto_stream=auto_stream, **kw)


def _as_xr(div, axis):
    xr = pytest.importorskip("xarray")
    dims = ["lat", "lon"]
    dims.insert(axis, "level")
    return xr.DataArray(div, dims=dims)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("auto_stream", [None, True])
@pytest.mark.parametrize("budget", [False, True])
@pytest.mark.parametrize("use_xarray", [False, True])
def test_sigma_dot_without_dlnps_dt_matches_monolithic(
    dtype, axis, auto_stream, budget, use_xarray
) -> None:
    """#352: sigma_dot with dlnps_dt omitted must not enter single-pass streaming."""
    div, ps, ak, bk, _ = _fields(dtype, axis)
    if use_xarray:
        div_in = _as_xr(div, axis)
        ps_in = _as_xr(ps[None, ...], 0).isel(level=0, drop=True)
    else:
        div_in, ps_in = div, ps
    kw = {
        "hybrid_coefficients": (ak, bk),
        "surface_pressure": ps_in,
        "output": "sigma_dot",
    }
    ref = _call(div_in, axis, False, False, **kw)
    out = _call(div_in, axis, auto_stream, budget, **kw)
    np.testing.assert_allclose(
        np.asarray(out), np.asarray(ref), equal_nan=True, **_TOL[dtype]
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("auto_stream", [None, True])
@pytest.mark.parametrize("budget", [False, True])
@pytest.mark.parametrize("use_xarray", [False, True])
@pytest.mark.parametrize("coord", ["pressure", "half_pressures"])
def test_descending_pressure_matches_monolithic(
    dtype, axis, auto_stream, budget, use_xarray, coord
) -> None:
    """#353: descending 1-D pressure coordinates match the monolithic result."""
    div, ps, _, _, p = _fields(dtype, axis)
    if coord == "pressure":
        p_desc = p[::-1].copy()
    else:
        p_desc = np.linspace(100000.0, 5000.0, _NLEV + 1)
    if use_xarray:
        div_in = _as_xr(div, axis)
        ps_in = _as_xr(ps[None, ...], 0).isel(level=0, drop=True)
    else:
        div_in, ps_in = div, ps
    kw = {coord: p_desc, "surface_pressure": ps_in, "output": "omega"}
    ref = _call(div_in, axis, False, False, **kw)
    out = _call(div_in, axis, auto_stream, budget, **kw)
    np.testing.assert_allclose(
        np.asarray(out), np.asarray(ref), equal_nan=True, **_TOL[dtype]
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("auto_stream", [None, True, False])
def test_descending_pressure_equals_flipped_ascending(axis, auto_stream) -> None:
    """Independent oracle: reversing the level order mirrors the ascending-pressure result."""
    div, ps, _, _, p = _fields(np.float64, axis)
    asc = _call(
        div, axis, False, False, pressure=p, surface_pressure=ps, output="omega"
    )
    div_flip = np.flip(div, axis=axis).copy()
    out = _call(
        div_flip,
        axis,
        auto_stream,
        True,
        pressure=p[::-1].copy(),
        surface_pressure=ps,
        output="omega",
    )
    np.testing.assert_allclose(
        np.flip(np.asarray(out), axis=axis), asc, equal_nan=True, **_TOL[np.float64]
    )
