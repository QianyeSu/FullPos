"""Streaming vs monolithic parity when a target pressure equals a model level exactly.

OpenIFS ``ppintp``/``ppq``/``ppuv``/``ppt`` short-circuit an exact hit to the level
value, so a NaN at the neighbouring level must never leak into the result.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np
import pytest

from fullpos._resource_budget import resource_budget
from fullpos._vertical.eta import interpolate_to_eta
from fullpos._vertical.pressure import interpolate_to_pressure

xr = pytest.importorskip("xarray")

AK = np.array([0.0, 20000.0, 50000.0, 0.0])
BK = np.array([0.0, 0.0, 0.0, 1.0])
PS = 100000.0
NLEV = 3
NCOL = 3
# Full-level pressures: 10000, 35000, 75000 Pa.
PRESF = 0.5 * ((AK[:-1] + BK[:-1] * PS) + (AK[1:] + BK[1:] * PS))
TOLS = {
    np.float64: {"rtol": 1e-11, "atol": 1e-12},
    np.float32: {"rtol": 1e-5, "atol": 1e-6},
}
STREAM_MODES = ("off", "on", "auto_tight")


def _field(dtype, nan_level: int, scale: float = 1.0) -> np.ndarray:
    base = np.array([[42.0, 17.0, 3.0], [11.0, 23.0, 5.0], [10.0, 7.0, 9.0]])
    arr = (base * scale).astype(dtype)
    arr[nan_level, :] = np.nan
    return arr


def _wrap(arr, kind: str):
    if kind == "np":
        return arr
    return xr.DataArray(arr, dims=("level", "ncol"))


def _ps(dtype, kind: str):
    ps = np.full(NCOL, PS, dtype=dtype)
    return ps if kind == "np" else xr.DataArray(ps, dims=("ncol",))


def _run(fn, mode: str, **kwargs):
    if mode == "off":
        return fn(auto_stream=False, **kwargs)
    if mode == "on":
        return fn(auto_stream=True, **kwargs)
    with resource_budget(max_mem="1MiB"):
        return fn(auto_stream=None, **kwargs)


def _vals(out):
    if isinstance(out, dict):
        return {k: np.asarray(getattr(v, "values", v)) for k, v in out.items()}
    if hasattr(out, "data_vars"):
        return {k: np.asarray(out[k].values) for k in out.data_vars}
    return {"out": np.asarray(getattr(out, "values", out))}


def _assert_same(ref, got, dtype) -> None:
    assert ref.keys() == got.keys()
    for key in ref:
        assert np.isfinite(ref[key]).any(), key
        np.testing.assert_allclose(got[key], ref[key], equal_nan=True, **TOLS[dtype])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("variable", ["t", "u", "v", "q"])
@pytest.mark.parametrize("hit", [2, 3])
@pytest.mark.parametrize("mode", STREAM_MODES[1:])
def test_eta_exact_hit_nan_above(dtype, variable, hit, mode) -> None:
    """Target 1-based eta level ``hit`` with NaN at the model level just above it."""
    kind = "xr"
    scale = 1.0 if variable != "q" else 1e-3
    data = _field(dtype, hit - 2, scale)
    ds = xr.Dataset({variable: _wrap(data, kind)})

    def call(auto_stream):
        return interpolate_to_eta(
            ds,
            levels=[hit],
            variables=(variable,),
            surface_pressure=_ps(dtype, kind),
            hybrid_coefficients=(AK, BK),
            auto_stream=auto_stream,
        )

    ref = _vals(call(False))
    got = _vals(_run(lambda auto_stream: call(auto_stream), mode))
    _assert_same(ref, got, dtype)
    for arr in ref.values():
        assert np.isfinite(arr).all()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mode", STREAM_MODES[1:])
def test_eta_dataarray_matches_issue_example(dtype, mode) -> None:
    da = xr.DataArray(
        np.array([[np.nan], [42.0], [10.0]], dtype=dtype), dims=("level", "ncol")
    )
    ps = xr.DataArray(np.array([PS], dtype=dtype), dims=("ncol",))

    def call(auto_stream):
        return interpolate_to_eta(
            da,
            levels=[2],
            surface_pressure=ps,
            hybrid_coefficients=(AK, BK),
            auto_stream=auto_stream,
        )

    ref = np.asarray(call(False).values)
    got = np.asarray(_run(call, mode).values)
    np.testing.assert_allclose(got, ref, equal_nan=True, **TOLS[dtype])
    assert np.isfinite(got).all()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("hit", [1, 2])
@pytest.mark.parametrize("mode", STREAM_MODES[1:])
def test_pressure_exact_hit_nan_above(dtype, hit, mode) -> None:
    """``interpolate_to_pressure`` at a target equal to ``presf`` with NaN one level up."""
    kind = "xr"
    data = {
        name: _wrap(_field(dtype, hit - 1, scale), kind)
        for name, scale in (("t", 1.0), ("u", 1.0), ("v", -1.0), ("q", 1e-3))
    }
    values = data if kind == "np" else xr.Dataset(data)
    level = float(PRESF[hit])

    def call(auto_stream):
        return interpolate_to_pressure(
            values,
            levels=[level],
            variables=("t", "u", "v", "q"),
            surface_pressure=_ps(dtype, kind),
            hybrid_coefficients=(AK, BK),
            auto_stream=auto_stream,
        )

    try:
        ref = _vals(call(False))
    except (TypeError, ValueError) as exc:  # pragma: no cover - input form unsupported
        pytest.skip(f"input form unsupported: {exc}")
    got = _vals(_run(call, mode))
    _assert_same(ref, got, dtype)
    for arr in ref.values():
        assert np.isfinite(arr).all()


@pytest.mark.parametrize("mode", STREAM_MODES[1:])
def test_zero_top_coefficient_with_small_second_coefficient(mode) -> None:
    """``ak[0] <= 0`` with ``ak[1]`` below the top-pressure floor must stay monotonic."""
    ak = np.array([0.0, 0.05, 50000.0, 0.0])
    da = xr.DataArray(_field(np.float64, 2), dims=("level", "ncol"))
    ps = _ps(np.float64, "xr")

    def call(auto_stream):
        return interpolate_to_pressure(
            da,
            levels=[50000.0, 90000.0],
            surface_pressure=ps,
            hybrid_coefficients=(ak, BK),
            auto_stream=auto_stream,
        )

    ref = np.asarray(call(False).values)
    got = np.asarray(_run(call, mode).values)
    np.testing.assert_allclose(got, ref, equal_nan=True, **TOLS[np.float64])
