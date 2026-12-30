"""Reversed (bottom-to-top) vertical ordering: multi-chunk streaming vs monolithic."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos
import fullpos._vertical.hybrid_dynamics as hd
from fullpos._vertical._level_order import (
    hybrid_levels_reversed,
    pressure_levels_reversed,
)
from fullpos._vertical.column_cumsum import column_cumsum
from fullpos._vertical.column_integral import diagnose_column_energy

NLEV = 12


def _tols(dtype: Any) -> dict[str, float]:
    if np.dtype(dtype) == np.float32:
        return {"rtol": 1e-5, "atol": 1e-6}
    return {"rtol": 1e-11, "atol": 1e-12}


def _fields(out: Any) -> dict[str, np.ndarray]:
    if isinstance(out, dict):
        return {k: np.asarray(v) for k, v in out.items()}
    if hasattr(out, "data_vars"):
        return {str(k): np.asarray(out[k]) for k in out.data_vars}
    return {"out": np.asarray(out)}


def _layout(
    axis: int, dtype: Any
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...]]:
    rng = np.random.default_rng(7)
    spatial = (4, 3)
    shape = (*spatial[:axis], NLEV, *spatial[axis:])
    dims = tuple(
        "lev" if i == axis else n
        for i, n in enumerate(("y", "x")[:axis] + ("lev",) + ("y", "x")[axis:])
    )
    return rng.random(shape).astype(dtype) + 0.5, dims, spatial


def _coord_kwargs(kind: str, ps: np.ndarray) -> dict[str, Any]:
    if kind == "pressure":
        return {"pressure": np.linspace(100000.0, 10000.0, NLEV)}
    if kind == "half_pressures":
        return {"half_pressures": np.linspace(100000.0, 5000.0, NLEV + 1)}
    ak = np.zeros(NLEV + 1)
    bk = np.linspace(1.0, 0.0, NLEV + 1)
    return {"hybrid_coefficients": (ak, bk), "surface_pressure": ps}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("kind", ["pressure", "half_pressures", "hybrid"])
@pytest.mark.parametrize("direction", ["top_down", "bottom_up"])
@pytest.mark.parametrize("level_location", ["full", "half"])
@pytest.mark.parametrize("mode", ["chunks", "budget"])
@pytest.mark.parametrize("use_xarray", [False, True])
def test_column_cumsum_reversed_levels_streaming_matches_monolithic(
    dtype: Any,
    axis: int,
    kind: str,
    direction: str,
    level_location: str,
    mode: str,
    use_xarray: bool,
) -> None:
    vals, dims, spatial = _layout(axis, dtype)
    ps = np.full(spatial, 100000.0)
    kw = _coord_kwargs(kind, ps)
    kw.update(direction=direction, level_location=level_location)
    data: Any = xr.DataArray(vals, dims=dims) if use_xarray else vals
    loc = {"vertical_dim": "lev"} if use_xarray else {"axis": axis}
    ref = column_cumsum(data, auto_stream=False, **loc, **kw)
    if mode == "chunks":
        got = column_cumsum(data, chunks={"lev": 4}, auto_stream=True, **loc, **kw)
    else:
        with fullpos.resource_budget(max_mem="4KiB"):
            got = column_cumsum(data, auto_stream=None, **loc, **kw)
    _g, _r = _fields(got), _fields(ref)
    assert set(_g) == set(_r)
    for _key in _r:
        np.testing.assert_allclose(_g[_key], _r[_key], equal_nan=True, **_tols(dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("mode", ["chunks", "budget"])
@pytest.mark.parametrize("use_xarray", [False, True])
def test_column_energy_reversed_hybrid_streaming_matches_monolithic(
    dtype: Any, axis: int, mode: str, use_xarray: bool
) -> None:
    t, dims, spatial = _layout(axis, dtype)
    t = (t * 40.0 + 220.0).astype(dtype)
    ak = np.zeros(NLEV + 1)
    bk = np.linspace(1.0, 0.0, NLEV + 1)
    ps = np.full(spatial, 100000.0)
    data: Any = xr.DataArray(t, dims=dims) if use_xarray else t
    loc = {"vertical_dim": "lev"} if use_xarray else {"axis": axis}
    ps_arg: Any = (
        xr.DataArray(ps, dims=tuple(d for d in dims if d != "lev"))
        if use_xarray
        else ps
    )
    kw = dict(hybrid_coefficients=(ak, bk), surface_pressure=ps_arg, **loc)
    ref = diagnose_column_energy(data, auto_stream=False, **kw)
    if mode == "chunks":
        got = diagnose_column_energy(data, chunks={"lev": 4}, auto_stream=True, **kw)
    else:
        with fullpos.resource_budget(max_mem="4KiB"):
            got = diagnose_column_energy(data, auto_stream=None, **kw)
    _g, _r = _fields(got), _fields(ref)
    assert set(_g) == set(_r)
    for _key in _r:
        np.testing.assert_allclose(_g[_key], _r[_key], equal_nan=True, **_tols(dtype))


def test_level_order_helpers() -> None:
    ak = np.zeros(NLEV + 1)
    bk_rev = np.linspace(1.0, 0.0, NLEV + 1)
    assert hybrid_levels_reversed(ak, bk_rev, np.array([np.nan, 90000.0, 101325.0]))
    assert not hybrid_levels_reversed(
        ak, bk_rev[::-1], np.array([np.nan, 90000.0, 101325.0])
    )
    assert hybrid_levels_reversed(ak, bk_rev, None)
    assert not hybrid_levels_reversed(ak, bk_rev[::-1], np.array([np.nan]))
    # Column-varying ps that flips the sign of the top-minus-bottom pressure is ambiguous.
    ak_mix = np.linspace(20000.0, 0.0, NLEV + 1)
    bk_mix = np.linspace(0.0, 0.5, NLEV + 1)
    with pytest.raises(ValueError, match="across columns"):
        hybrid_levels_reversed(ak_mix, bk_mix, np.array([10000.0, 90000.0]))
    assert pressure_levels_reversed(np.linspace(1e5, 1e4, NLEV))
    assert not pressure_levels_reversed(np.linspace(1e4, 1e5, NLEV))


@pytest.mark.parametrize("use_xarray", [False, True])
def test_reversed_hybrid_with_column_varying_surface_pressure(use_xarray: bool) -> None:
    rng = np.random.default_rng(3)
    ps = 95000.0 + 8000.0 * rng.random((4, 3))
    ps[0, 0] = np.nan
    ps_fill = np.where(np.isfinite(ps), ps, 100000.0)
    vals = rng.random((NLEV, 4, 3)) + 0.5
    ak = np.zeros(NLEV + 1)
    bk = np.linspace(1.0, 0.0, NLEV + 1)
    data: Any = xr.DataArray(vals, dims=("lev", "y", "x")) if use_xarray else vals
    ps_arg: Any = xr.DataArray(ps_fill, dims=("y", "x")) if use_xarray else ps_fill
    loc = {"vertical_dim": "lev"} if use_xarray else {"axis": 0}
    kw = dict(hybrid_coefficients=(ak, bk), surface_pressure=ps_arg, **loc)
    ref = column_cumsum(data, auto_stream=False, **kw)
    got = column_cumsum(data, chunks={"lev": 4}, auto_stream=True, **kw)
    _g, _r = _fields(got), _fields(ref)
    assert set(_g) == set(_r)
    for _key in _r:
        np.testing.assert_allclose(
            _g[_key], _r[_key], equal_nan=True, **_tols(np.float64)
        )


def test_hybrid_dynamics_explicit_max_mem_matches_context_budget_slab_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[Any] = []
    orig = hd.resolve_leading_slab_chunks

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        recorded.append(out)
        return out

    monkeypatch.setattr(hd, "resolve_leading_slab_chunks", spy)
    nlev = 20
    ak = np.zeros(nlev + 1)
    bk = np.linspace(0.0, 1.0, nlev + 1)
    ps = xr.DataArray(np.full((128, 128), 100000.0), dims=("lat", "lon"))
    out_a = hd.diagnose_gphpre_extended(ps, ak=ak, bk=bk, max_mem=64 * 1024)
    with fullpos.resource_budget(max_mem=64 * 1024):
        out_b = hd.diagnose_gphpre_extended(ps, ak=ak, bk=bk)
    assert len(recorded) == 2 and recorded[0] == recorded[1] and recorded[0] is not None
    assert set(out_a) == set(out_b)
    for key in out_a:
        np.testing.assert_allclose(
            np.asarray(out_a[key]),
            np.asarray(out_b[key]),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
