"""Streaming ``vertical_conservative_remap`` must validate inputs exactly like the monolithic path."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import resource_budget
from fullpos._vertical.conservative import vertical_conservative_remap as vcr

xr = pytest.importorskip("xarray")

NLEV = 6
HORIZ = (3, 2)
DIMS = ("level", "y", "x")
TOL = {
    np.float64: {"rtol": 1e-11, "atol": 1e-12},
    np.float32: {"rtol": 1e-5, "atol": 1e-6},
}

SRC_GOOD = np.linspace(0.0, 1000.0, NLEV + 1)
TGT_HALF = np.array([0.0, 250.0, 600.0, 1000.0])

INVALID_1D = {
    "non_monotonic": (lambda p: _set(p, 3, p[2] - 10.0), "strictly monotonic"),
    "nan_interior": (lambda p: _set(p, 2, np.nan), "strictly monotonic"),
    "inf_interior": (lambda p: _set(p, 2, np.inf), "strictly monotonic"),
    "nan_endpoint": (lambda p: _set(p, NLEV, np.nan), "finite and non-negative"),
    "zero_thickness": (lambda p: _set(p, 3, p[2]), "strictly monotonic"),
    "negative": (lambda p: _set(p, 0, -5.0), "finite and non-negative"),
    "equal_endpoints": (lambda p: np.full_like(p, 500.0), "strictly monotonic"),
}

STREAM_MODES = (
    pytest.param(True, None, id="auto_stream_true"),
    pytest.param(None, "tight", id="auto_stream_none_tight_budget"),
)


def _set(p, k, v):
    out = np.array(p, dtype=np.float64)
    out[k] = v
    return out


def _call(fn, mode, **kw):
    stream, budget = mode
    if budget == "tight":
        with resource_budget(max_mem=4096):
            return fn(auto_stream=stream, **kw)
    return fn(auto_stream=stream, chunks=2 if stream else None, **kw)


def _values(axis, dtype=np.float64, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.uniform(1.0, 2.0, size=(NLEV, *HORIZ)).astype(dtype)
    return np.moveaxis(v, 0, axis)


def _wrap(arr, axis):
    dims = list(DIMS[1:])
    dims.insert(axis, DIMS[0])
    return xr.DataArray(arr, dims=tuple(dims))


def _per_col(base, axis, dtype=np.float64):
    """Per-column half pressures with a column dependent scale; levels on ``axis``."""
    scale = 1.0 + 0.1 * np.arange(np.prod(HORIZ)).reshape(HORIZ)
    full = base[:, None, None] * scale[None]
    return np.moveaxis(full, 0, axis).astype(dtype)


def _expect_error(call_ref, call_stream, match):
    with pytest.raises(ValueError, match=match):
        call_ref()
    with pytest.raises(ValueError, match=match):
        call_stream()


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", sorted(INVALID_1D))
@pytest.mark.parametrize(
    ("stream", "budget"), [m.values for m in STREAM_MODES], ids=["true", "none_tight"]
)
@pytest.mark.parametrize("use_xarray", [False, True], ids=["numpy", "xarray"])
def test_source_half_pressures_1d_error_parity(axis, kind, stream, budget, use_xarray):
    make, match = INVALID_1D[kind]
    bad = make(SRC_GOOD)
    vals = _values(axis)
    kw = {"source_half_pressures": bad, "target_half_pressures": TGT_HALF}
    if use_xarray:
        vals = _wrap(vals, axis)
        kw["vertical_dim"] = "level"
    mode = (stream, budget)
    _expect_error(
        lambda: vcr(vals, axis=axis, auto_stream=False, **kw),
        lambda: _call(lambda **k: vcr(vals, axis=axis, **k, **kw), mode),
        match,
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    "kind",
    ["non_monotonic", "nan_interior", "inf_interior", "zero_thickness", "negative"],
)
@pytest.mark.parametrize(
    ("stream", "budget"), [m.values for m in STREAM_MODES], ids=["true", "none_tight"]
)
@pytest.mark.parametrize("use_xarray", [False, True], ids=["numpy", "xarray"])
def test_source_half_pressures_per_column_error_parity(
    axis, kind, stream, budget, use_xarray
):
    make, _ = INVALID_1D[kind]
    p = _per_col(SRC_GOOD, axis)
    # corrupt a single column at an interior interface that falls inside a later chunk
    p_lv = np.moveaxis(p, axis, 0).copy()
    p_lv[:, 2, 1] = make(p_lv[:, 2, 1])
    p = np.moveaxis(p_lv, 0, axis)
    vals = _values(axis)
    kw = {"source_half_pressures": p, "target_half_pressures": TGT_HALF * 1.5}
    if use_xarray:
        vals = _wrap(vals, axis)
        kw["source_half_pressures"] = _wrap(p, axis)
        kw["vertical_dim"] = "level"
    mode = (stream, budget)
    _expect_error(
        lambda: vcr(vals, axis=axis, auto_stream=False, **kw),
        lambda: _call(lambda **k: vcr(vals, axis=axis, **k, **kw), mode),
        "monotonic|finite",
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    ("stream", "budget"), [m.values for m in STREAM_MODES], ids=["true", "none_tight"]
)
@pytest.mark.parametrize("use_xarray", [False, True], ids=["numpy", "xarray"])
def test_target_hybrid_ordering_reversal_error_parity(axis, stream, budget, use_xarray):
    ak_s, bk_s = np.zeros(NLEV + 1), np.linspace(0.0, 1.0, NLEV + 1)
    ak_t, bk_t = np.array([1000.0, 500.0, 0.0]), np.array([0.0, 0.01, 0.02])
    ps = np.linspace(10000.0, 100000.0, int(np.prod(HORIZ))).reshape(HORIZ)
    vals = _values(axis)
    kw = {
        "hybrid_coefficients": (ak_s, bk_s),
        "surface_pressure": ps,
        "target_hybrid_coefficients": (ak_t, bk_t),
        "target_surface_pressure": ps,
    }
    if use_xarray:
        vals = _wrap(vals, axis)
        kw["surface_pressure"] = xr.DataArray(ps, dims=DIMS[1:])
        kw["target_surface_pressure"] = kw["surface_pressure"]
        kw["vertical_dim"] = "level"
    mode = (stream, budget)
    _expect_error(
        lambda: vcr(vals, axis=axis, auto_stream=False, **kw),
        lambda: _call(lambda **k: vcr(vals, axis=axis, **k, **kw), mode),
        "reverses across surface pressure range",
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["conservative", "ppm"])
@pytest.mark.parametrize("use_xarray", [False, True], ids=["numpy", "xarray"])
def test_valid_pressure_inputs_value_parity(axis, dtype, method, use_xarray):
    vals = _values(axis, dtype)
    p_src = _per_col(SRC_GOOD, axis, dtype)
    # descending (bottom-to-top) per-column source pressures are valid and must match as well
    p_desc = np.flip(p_src, axis=axis).copy()
    for src in (SRC_GOOD, p_src, p_desc):
        kw = {
            "source_half_pressures": src,
            "target_half_pressures": TGT_HALF,
            "method": method,
        }
        v = vals
        if use_xarray:
            v = _wrap(vals, axis)
            kw["vertical_dim"] = "level"
            if np.ndim(src) > 1:
                kw["source_half_pressures"] = _wrap(src, axis)
        ref = vcr(v, axis=axis, auto_stream=False, **kw)
        for chunks in (None, 2):
            got = vcr(v, axis=axis, auto_stream=True, chunks=chunks, **kw)
            np.testing.assert_allclose(
                np.asarray(getattr(got, "values", got)),
                np.asarray(getattr(ref, "values", ref)),
                equal_nan=True,
                **TOL[dtype],
            )


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("use_xarray", [False, True], ids=["numpy", "xarray"])
def test_valid_hybrid_inputs_value_parity(axis, dtype, use_xarray):
    ak_s, bk_s = np.zeros(NLEV + 1), np.linspace(0.0, 1.0, NLEV + 1)
    ak_t, bk_t = np.array([0.0, 300.0, 0.0]), np.array([0.0, 0.2, 1.0])
    ps = np.linspace(80000.0, 101000.0, int(np.prod(HORIZ))).reshape(HORIZ)
    vals = _values(axis, dtype)
    kw = {
        "hybrid_coefficients": (ak_s, bk_s),
        "surface_pressure": ps,
        "target_hybrid_coefficients": (ak_t, bk_t),
    }
    if use_xarray:
        vals = _wrap(vals, axis)
        kw["surface_pressure"] = xr.DataArray(ps, dims=DIMS[1:])
        kw["vertical_dim"] = "level"
    ref = vcr(vals, axis=axis, auto_stream=False, **kw)
    for chunks in (None, 2):
        got = vcr(vals, axis=axis, auto_stream=True, chunks=chunks, **kw)
        np.testing.assert_allclose(
            np.asarray(getattr(got, "values", got)),
            np.asarray(getattr(ref, "values", ref)),
            equal_nan=True,
            **TOL[dtype],
        )


def test_numpy_mapping_chunks_set_vertical_chunk():
    """An integer-keyed ``chunks`` mapping addresses the NumPy vertical axis."""
    from fullpos._vertical.conservative import (
        _array_vertical_chunks,
        _resolve_remap_stream_plan,
    )

    chunks = _array_vertical_chunks({-1: 2}, axis=-1, ndim=3)
    plan = _resolve_remap_stream_plan(
        nlev=NLEV,
        ncol=6,
        nout=3,
        itemsize=8,
        n_fields=1,
        chunks=chunks,
        auto_stream=True,
        vertical_key="2",
    )
    assert plan.v_chunk_levels == 2
    np.testing.assert_array_equal(np.asarray([plan.v_chunk_levels]), np.asarray([2]))
