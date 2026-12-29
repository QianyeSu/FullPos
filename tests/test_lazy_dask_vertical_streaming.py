"""Tests for vertical-chunk-preserving lazy Dask streaming graphs.

Verifies that ``vertical_interpolate``, ``diagnose_geopotential``, and
``vertical_conservative_remap`` build lazy Dask task graphs without inserting
full-column vertical ``rechunk`` nodes or eagerly evaluating Dask blocks before
``.compute()``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tracemalloc
from typing import Any

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos.native import get_native_module


def _has_native_backend() -> bool:
    try:
        mod = get_native_module()
    except Exception:
        return False
    return (
        hasattr(mod, "StreamingVerticalInterpAccumulator")
        and hasattr(mod, "StreamingConservativeRemapAccumulator")
    )


def _build_hybrid_levels(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**1.7
    ak = 12_000.0 * eta * (1.0 - eta)
    ak[0] = 100.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _build_atmosphere_ds(
    *,
    nt: int = 2,
    nlev: int = 16,
    nlat: int = 8,
    nlon: int = 16,
    dtype: Any = np.float64,
) -> tuple[xr.Dataset, np.ndarray, np.ndarray, xr.DataArray, xr.DataArray]:
    rng = np.random.default_rng(20261229)
    ak, bk = _build_hybrid_levels(nlev)
    lat = np.linspace(-60.0, 60.0, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False, dtype=np.float64)
    time = np.arange(nt, dtype=np.int64)
    hybrid = np.arange(1, nlev + 1, dtype=np.int32)

    sp_vals = (101_325.0 + rng.normal(0.0, 1200.0, size=(nt, nlat, nlon))).astype(dtype)
    orog_vals = (2500.0 + rng.uniform(0.0, 4000.0, size=(nt, nlat, nlon))).astype(dtype)

    half_p = ak[None, :, None, None] + sp_vals[:, None, :, :] * bk[None, :, None, None]
    full_p = 0.5 * (half_p[:, :-1, :, :] + half_p[:, 1:, :, :])

    t_vals = (215.0 + 75.0 * (full_p / 101_325.0) ** 0.286 + rng.normal(0.0, 1.5, size=full_p.shape)).astype(dtype)
    q_vals = np.clip(0.014 * (full_p / 101_325.0) ** 2.2 + rng.uniform(0.0, 1e-4, size=full_p.shape), 1e-6, 0.03).astype(dtype)
    u_vals = (10.0 + 25.0 * np.sin(np.pi * full_p / 101_325.0) + rng.normal(0.0, 2.0, size=full_p.shape)).astype(dtype)
    v_vals = (-5.0 + 10.0 * np.cos(np.pi * full_p / 101_325.0) + rng.normal(0.0, 1.5, size=full_p.shape)).astype(dtype)
    pv_vals = (0.5 + 4.5 * (1.0 - full_p / 101_325.0) + rng.uniform(0.0, 0.05, size=full_p.shape)).astype(dtype)

    coords = {
        "time": time,
        "hybrid": hybrid,
        "latitude": lat,
        "longitude": lon,
    }
    attrs = {"GRIB_pv": np.concatenate([ak, bk]).tolist()}
    ds = xr.Dataset(
        {
            "t": (("time", "hybrid", "latitude", "longitude"), t_vals, attrs),
            "q": (("time", "hybrid", "latitude", "longitude"), q_vals, attrs),
            "u": (("time", "hybrid", "latitude", "longitude"), u_vals, attrs),
            "v": (("time", "hybrid", "latitude", "longitude"), v_vals, attrs),
            "pv": (("time", "hybrid", "latitude", "longitude"), pv_vals, attrs),
        },
        coords=coords,
    )
    sp = xr.DataArray(
        sp_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": time, "latitude": lat, "longitude": lon},
        name="sp",
    )
    orog = xr.DataArray(
        orog_vals,
        dims=("time", "latitude", "longitude"),
        coords={"time": time, "latitude": lat, "longitude": lon},
        name="orog",
    )
    return ds, ak, bk, sp, orog


def _instrument_da(da: xr.DataArray, counter: dict[str, int], key: str) -> xr.DataArray:
    """Wrap a Dask-backed DataArray so every block evaluation increments ``counter[key]``."""
    import dask.array as dask_array

    assert isinstance(da.data, dask_array.Array)

    def _count_block(block: np.ndarray) -> np.ndarray:
        if block.size > 0:
            counter[key] = counter.get(key, 0) + 1
        return block

    wrapped = da.data.map_blocks(_count_block, dtype=da.dtype, meta=np.empty((0,) * da.ndim, dtype=da.dtype))
    return da.copy(data=wrapped)


def _instrument_ds(ds: xr.Dataset, counter: dict[str, int]) -> xr.Dataset:
    return xr.Dataset(
        {name: _instrument_da(ds[name], counter, str(name)) for name in ds.data_vars},
        coords=ds.coords,
        attrs=ds.attrs,
    )


def _assert_no_rechunk_in_graph(arr: Any) -> None:
    """Assert that a Dask array's task graph contains no ``rechunk`` node."""
    dsk = arr.__dask_graph__()
    rechunk_keys = [
        k for k in dsk.keys()
        if "rechunk" in (str(k[0]) if isinstance(k, tuple) else str(k)).lower()
    ]
    assert not rechunk_keys, f"Unexpected rechunk nodes in Dask graph: {rechunk_keys[:5]}"


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_lazy_pointwise_all_targets_zero_eval_before_compute(dtype: Any) -> None:
    dask_array = pytest.importorskip("dask.array")
    ds, ak, bk, sp, orog = _build_atmosphere_ds(nt=2, nlev=16, nlat=8, nlon=16, dtype=dtype)
    ak_tgt, bk_tgt = _build_hybrid_levels(10)
    rtol = 1e-10 if dtype == np.float64 else 1e-4
    atol = 1e-10 if dtype == np.float64 else 1e-5

    chunks_4d = {"time": 1, "hybrid": 4, "latitude": 4, "longitude": 8}
    chunks_3d = {"time": 1, "latitude": 4, "longitude": 8}

    target_specs: list[tuple[str, dict[str, Any], int]] = [
        ("pressure", {"levels": [30_000.0, 50_000.0, 85_000.0], "variables": ["t", "u", "v", "q", "z", "r"], "orography_geopotential": orog}, 3),
        ("eta", {"levels": [2, 6, 12], "variables": ["u", "v", "t", "q"]}, 3),
        ("height_above_orography", {"levels": [250.0, 1500.0], "variables": ["u", "v", "t", "q", "z", "r"], "orography_geopotential": orog}, 2),
        ("height_above_sea", {"levels": [500.0, 3000.0], "variables": ["u", "v", "t", "q", "gh"], "orography_geopotential": orog}, 2),
        ("flight_level", {"levels": [50.0, 180.0], "variables": ["u", "v", "t", "q"], "orography_geopotential": orog}, 2),
        ("model_level", {"target_hybrid_coefficients": (ak_tgt, bk_tgt), "variables": ["u", "v", "t", "q", "z", "r"], "orography_geopotential": orog}, 10),
        ("potential_temperature", {"levels": [290.0, 320.0], "variables": ["u", "v", "t", "q", "z", "r"], "orography_geopotential": orog}, 2),
        ("potential_vorticity", {"levels": [1.5, 3.0], "variables": ["u", "v", "q", "z", "r"], "potential_vorticity": ds["pv"], "orography_geopotential": orog}, 2),
        ("temperature", {"levels": [240.0, 270.0], "variables": ["u", "v", "q", "z", "r"], "orography_geopotential": orog}, 2),
    ]

    for target, extra_kw, nout in target_specs:
        counter: dict[str, int] = {}
        ds_lazy = _instrument_ds(ds.chunk(chunks_4d), counter)
        sp_lazy = _instrument_da(sp.chunk(chunks_3d), counter, "sp")
        orog_lazy = _instrument_da(orog.chunk(chunks_3d), counter, "orog")

        ref = fp.vertical_interpolate(
            ds,
            target=target,
            surface_pressure=sp,
            auto_stream=False,
            **extra_kw,
        )
        lazy_kw = dict(extra_kw)
        if "orography_geopotential" in lazy_kw:
            lazy_kw["orography_geopotential"] = orog_lazy
        if "potential_vorticity" in lazy_kw:
            lazy_kw["potential_vorticity"] = ds_lazy["pv"]

        got_lazy = fp.vertical_interpolate(
            ds_lazy,
            target=target,
            surface_pressure=sp_lazy,
            **lazy_kw,
        )

        # 1. Zero Dask blocks evaluated prior to .compute()
        assert counter == {}, f"Target {target!r} eagerly evaluated blocks: {counter}"

        # 2. All outputs are lazy Dask arrays with preserved non-vertical chunks and no rechunk node
        for vname in ref.data_vars:
            arr = got_lazy[vname].data
            assert isinstance(arr, dask_array.Array), f"{target}.{vname} is not Dask-backed"
            _assert_no_rechunk_in_graph(arr)
            assert arr.chunks == ((1, 1), (nout,), (4, 4), (8, 8))
            assert arr.dtype == ref[vname].dtype

        # 3. Computing evaluates blocks and matches monolithic reference
        computed = got_lazy.compute()
        assert sum(counter.values()) > 0
        for vname in ref.data_vars:
            np.testing.assert_allclose(computed[vname].values, ref[vname].values, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
@pytest.mark.parametrize("height", [False, True])
@pytest.mark.parametrize("with_q", [False, True])
def test_lazy_diagnose_geopotential_zero_eval_and_parity(height: bool, with_q: bool) -> None:
    dask_array = pytest.importorskip("dask.array")
    ds, ak, bk, sp, orog = _build_atmosphere_ds(nt=2, nlev=16, nlat=8, nlon=16, dtype=np.float64)
    levels = [30_000.0, 50_000.0, 85_000.0, 102_000.0]

    counter: dict[str, int] = {}
    t_lazy = _instrument_da(ds["t"].chunk({"time": 1, "hybrid": 4, "latitude": 4, "longitude": 8}), counter, "t")
    q_lazy = _instrument_da(ds["q"].chunk({"time": 1, "hybrid": 4, "latitude": 4, "longitude": 8}), counter, "q") if with_q else None
    sp_lazy = _instrument_da(sp.chunk({"time": 1, "latitude": 4, "longitude": 8}), counter, "sp")
    orog_lazy = _instrument_da(orog.chunk({"time": 1, "latitude": 4, "longitude": 8}), counter, "orog")

    ref = fp.diagnose_geopotential(
        ds["t"],
        levels=levels,
        surface_pressure=sp,
        orography_geopotential=orog,
        specific_humidity=ds["q"] if with_q else None,
        hybrid_coefficients=(ak, bk),
        height=height,
        auto_stream=False,
    )
    got_lazy = fp.diagnose_geopotential(
        t_lazy,
        levels=levels,
        surface_pressure=sp_lazy,
        orography_geopotential=orog_lazy,
        specific_humidity=q_lazy,
        hybrid_coefficients=(ak, bk),
        height=height,
    )

    assert counter == {}, f"diagnose_geopotential eagerly evaluated blocks: {counter}"
    assert isinstance(got_lazy.data, dask_array.Array)
    _assert_no_rechunk_in_graph(got_lazy.data)
    assert got_lazy.data.chunks == ((1, 1), (len(levels),), (4, 4), (8, 8))

    computed = got_lazy.compute()
    assert sum(counter.values()) > 0
    np.testing.assert_allclose(computed.values, ref.values, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_lazy_conservative_remap_all_modes_zero_eval_and_parity(method: str, dtype: Any) -> None:
    dask_array = pytest.importorskip("dask.array")
    ds, ak_src, bk_src, sp, _ = _build_atmosphere_ds(nt=2, nlev=16, nlat=8, nlon=16, dtype=dtype)
    ak_tgt, bk_tgt = _build_hybrid_levels(10)
    rtol = 1e-10 if dtype == np.float64 else 1e-4
    atol = 1e-10 if dtype == np.float64 else 1e-5

    ph_src_vals = ak_src[None, :, None, None] + sp.values[:, None, :, :] * bk_src[None, :, None, None]
    ph_tgt_vals = ak_tgt[None, :, None, None] + sp.values[:, None, :, :] * bk_tgt[None, :, None, None]
    ph_src_da = xr.DataArray(
        ph_src_vals.astype(np.float64),
        dims=("time", "hybrid_half", "latitude", "longitude"),
        coords={"time": ds.coords["time"], "latitude": ds.coords["latitude"], "longitude": ds.coords["longitude"]},
    )
    ph_tgt_da = xr.DataArray(
        ph_tgt_vals.astype(np.float64),
        dims=("time", "target_half", "latitude", "longitude"),
        coords={"time": ds.coords["time"], "latitude": ds.coords["latitude"], "longitude": ds.coords["longitude"]},
    )
    ph_tgt_1d = np.linspace(100.0, 101_325.0, 11, dtype=np.float64)

    chunks_4d = {"time": 1, "hybrid": 4, "latitude": 4, "longitude": 8}
    chunks_3d = {"time": 1, "latitude": 4, "longitude": 8}
    chunks_half_src = {"time": 1, "hybrid_half": 5, "latitude": 4, "longitude": 8}
    chunks_half_tgt = {"time": 1, "target_half": 4, "latitude": 4, "longitude": 8}

    mode_cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "hybrid->hybrid",
            {"hybrid_coefficients": (ak_src, bk_src), "target_hybrid_coefficients": (ak_tgt, bk_tgt), "surface_pressure": sp},
            {"hybrid_coefficients": (ak_src, bk_src), "target_hybrid_coefficients": (ak_tgt, bk_tgt)},
        ),
        (
            "hybrid->half_1d",
            {"hybrid_coefficients": (ak_src, bk_src), "target_half_pressures": ph_tgt_1d, "surface_pressure": sp},
            {"hybrid_coefficients": (ak_src, bk_src), "target_half_pressures": ph_tgt_1d},
        ),
        (
            "hybrid->half_nd",
            {"hybrid_coefficients": (ak_src, bk_src), "target_half_pressures": ph_tgt_da, "surface_pressure": sp},
            {"hybrid_coefficients": (ak_src, bk_src)},
        ),
        (
            "half_nd->hybrid",
            {"source_half_pressures": ph_src_da, "target_hybrid_coefficients": (ak_tgt, bk_tgt), "surface_pressure": sp},
            {"target_hybrid_coefficients": (ak_tgt, bk_tgt)},
        ),
        (
            "half_nd->half_nd",
            {"source_half_pressures": ph_src_da, "target_half_pressures": ph_tgt_da},
            {},
        ),
    ]

    for label, ref_kw, lazy_base_kw in mode_cases:
        counter: dict[str, int] = {}
        q_lazy = _instrument_da(ds["q"].chunk(chunks_4d), counter, "q")
        sp_lazy = _instrument_da(sp.chunk(chunks_3d), counter, "sp")
        ph_src_lazy = _instrument_da(ph_src_da.chunk(chunks_half_src), counter, "ph_src")
        ph_tgt_lazy = _instrument_da(ph_tgt_da.chunk(chunks_half_tgt), counter, "ph_tgt")

        lazy_kw = dict(lazy_base_kw)
        if "surface_pressure" in ref_kw:
            lazy_kw["surface_pressure"] = sp_lazy
        if "source_half_pressures" in ref_kw:
            lazy_kw["source_half_pressures"] = ph_src_lazy
        if "target_half_pressures" in ref_kw and isinstance(ref_kw["target_half_pressures"], xr.DataArray):
            lazy_kw["target_half_pressures"] = ph_tgt_lazy

        ref = fp.vertical_conservative_remap(
            ds["q"],
            method=method,
            auto_stream=False,
            **ref_kw,
        )
        got_lazy = fp.vertical_conservative_remap(
            q_lazy,
            method=method,
            **lazy_kw,
        )

        assert counter == {}, f"Mode {label} ({method}) eagerly evaluated blocks: {counter}"
        assert isinstance(got_lazy.data, dask_array.Array), f"{label} output is not Dask-backed"
        _assert_no_rechunk_in_graph(got_lazy.data)
        assert got_lazy.data.chunks == ((1, 1), (10,), (4, 4), (8, 8))
        assert got_lazy.dtype == ref.dtype

        computed = got_lazy.compute()
        assert sum(counter.values()) > 0
        np.testing.assert_allclose(computed.values, ref.values, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_lazy_conservative_remap_raw_dask_array() -> None:
    dask_array = pytest.importorskip("dask.array")
    ds, ak_src, bk_src, sp, _ = _build_atmosphere_ds(nt=2, nlev=16, nlat=8, nlon=16, dtype=np.float64)
    ak_tgt, bk_tgt = _build_hybrid_levels(10)

    counter: dict[str, int] = {}

    def _count(block: np.ndarray, key: str = "x") -> np.ndarray:
        if block.size > 0:
            counter[key] = counter.get(key, 0) + 1
        return block

    q_raw = dask_array.from_array(ds["q"].values, chunks=(1, 4, 4, 8)).map_blocks(
        _count, key="q", dtype=np.float64, meta=np.empty((0, 0, 0, 0), dtype=np.float64)
    )
    sp_raw = dask_array.from_array(sp.values, chunks=(1, 4, 8)).map_blocks(
        _count, key="sp", dtype=np.float64, meta=np.empty((0, 0, 0), dtype=np.float64)
    )

    ref = fp.vertical_conservative_remap(
        ds["q"].values,
        hybrid_coefficients=(ak_src, bk_src),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp.values,
        axis=1,
        method="conservative_ppm",
        auto_stream=False,
    )
    got_lazy = fp.vertical_conservative_remap(
        q_raw,
        hybrid_coefficients=(ak_src, bk_src),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp_raw,
        axis=1,
        method="conservative_ppm",
    )

    assert counter == {}, f"Raw Dask conservative remap eagerly evaluated: {counter}"
    assert isinstance(got_lazy, dask_array.Array)
    _assert_no_rechunk_in_graph(got_lazy)
    assert got_lazy.chunks == ((1, 1), (10,), (4, 4), (8, 8))

    computed = got_lazy.compute()
    assert sum(counter.values()) > 0
    np.testing.assert_allclose(computed, ref, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_lazy_reversed_hybrid_levels_zero_eval_and_parity() -> None:
    dask_array = pytest.importorskip("dask.array")
    ds, ak, bk, sp, orog = _build_atmosphere_ds(nt=2, nlev=16, nlat=8, nlon=16, dtype=np.float64)
    ak_rev = ak[::-1].copy()
    bk_rev = bk[::-1].copy()
    ak_tgt, bk_tgt = _build_hybrid_levels(10)

    rev_attrs = {"GRIB_pv": np.concatenate([ak_rev, bk_rev]).tolist()}
    ds_rev = xr.Dataset(
        {
            name: (("time", "hybrid", "latitude", "longitude"), ds[name].values[:, ::-1, :, :].copy(), rev_attrs)
            for name in ("t", "q", "u", "v")
        },
        coords={
            "time": ds.coords["time"],
            "hybrid": np.arange(16, 0, -1, dtype=np.int32),
            "latitude": ds.coords["latitude"],
            "longitude": ds.coords["longitude"],
        },
    )

    counter: dict[str, int] = {}
    ds_rev_lazy = _instrument_ds(ds_rev.chunk({"time": 1, "hybrid": 4, "latitude": 4, "longitude": 8}), counter)
    sp_lazy = _instrument_da(sp.chunk({"time": 1, "latitude": 4, "longitude": 8}), counter, "sp")
    orog_lazy = _instrument_da(orog.chunk({"time": 1, "latitude": 4, "longitude": 8}), counter, "orog")

    # 1. Pointwise vertical_interpolate on reversed levels
    ref_vi = fp.vertical_interpolate(
        ds_rev,
        target="pressure",
        levels=[30_000.0, 50_000.0, 85_000.0],
        variables=["q", "u", "v", "z"],
        surface_pressure=sp,
        orography_geopotential=orog,
        auto_stream=False,
    )
    got_vi = fp.vertical_interpolate(
        ds_rev_lazy,
        target="pressure",
        levels=[30_000.0, 50_000.0, 85_000.0],
        variables=["q", "u", "v", "z"],
        surface_pressure=sp_lazy,
        orography_geopotential=orog_lazy,
    )
    assert counter == {}, f"Reversed vertical_interpolate eagerly evaluated: {counter}"
    for vname in ("q", "u", "v", "z"):
        assert isinstance(got_vi[vname].data, dask_array.Array)
        _assert_no_rechunk_in_graph(got_vi[vname].data)
    got_vi_c = got_vi.compute()
    for vname in ("q", "u", "v", "z"):
        np.testing.assert_allclose(got_vi_c[vname].values, ref_vi[vname].values, rtol=1e-10, atol=1e-10)

    # 2. Conservative remap on reversed source levels
    counter.clear()
    ref_cr = fp.vertical_conservative_remap(
        ds_rev["q"],
        hybrid_coefficients=(ak_rev, bk_rev),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp,
        method="conservative_ppm",
        auto_stream=False,
    )
    got_cr = fp.vertical_conservative_remap(
        ds_rev_lazy["q"],
        hybrid_coefficients=(ak_rev, bk_rev),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp_lazy,
        method="conservative_ppm",
    )
    assert counter == {}, f"Reversed conservative remap eagerly evaluated: {counter}"
    assert isinstance(got_cr.data, dask_array.Array)
    _assert_no_rechunk_in_graph(got_cr.data)
    got_cr_c = got_cr.compute()
    np.testing.assert_allclose(got_cr_c.values, ref_cr.values, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_lazy_output_blocks_match_horizontal_slabs_with_native_dependencies() -> None:
    """Verify the Dask graph emits 1 output block per horizontal slab and exposes native upstream dependencies."""
    ds, _, _, sp, _ = _build_atmosphere_ds(nt=2, nlev=16, nlat=8, nlon=16, dtype=np.float64)
    sp_lazy = sp.chunk({"time": 1, "latitude": 4, "longitude": 8})

    ds_c8 = ds.chunk({"time": 1, "hybrid": 8, "latitude": 4, "longitude": 8})
    ds_c2 = ds.chunk({"time": 1, "hybrid": 2, "latitude": 4, "longitude": 8})

    out_c8 = fp.vertical_interpolate(ds_c8, target="pressure", levels=[50_000.0, 85_000.0], variables=["q"], surface_pressure=sp_lazy)
    out_c2 = fp.vertical_interpolate(ds_c2, target="pressure", levels=[50_000.0, 85_000.0], variables=["q"], surface_pressure=sp_lazy)

    # 2 time x 1 vertical x 2 lat x 2 lon = 8 output blocks regardless of 2 vs 8 vertical chunks
    assert out_c8["q"].data.numblocks == (2, 1, 2, 2)
    assert out_c2["q"].data.numblocks == (2, 1, 2, 2)
    _assert_no_rechunk_in_graph(out_c8["q"].data)
    _assert_no_rechunk_in_graph(out_c2["q"].data)

    # Native Dask graph exposes upstream input chunks directly (no hidden _DeferredRef),
    # so 8 vertical chunks has strictly more upstream dependency keys than 2 vertical chunks.
    assert len(out_c2["q"].data.__dask_graph__()) > len(out_c8["q"].data.__dask_graph__())

    # Pointwise DataArray path emits 1 finalize task per horizontal slab (8 total)
    da_c8 = fp.vertical_interpolate(ds_c8["q"], target="pressure", levels=[50_000.0, 85_000.0], surface_pressure=sp_lazy)
    da_c2 = fp.vertical_interpolate(ds_c2["q"], target="pressure", levels=[50_000.0, 85_000.0], surface_pressure=sp_lazy)
    assert da_c8.data.numblocks == (2, 1, 2, 2)
    assert da_c2.data.numblocks == (2, 1, 2, 2)
    assert sum(1 for k in da_c8.data.__dask_graph__().keys() if "_finalize_pointwise_acc" in str(k)) == 8
    assert sum(1 for k in da_c2.data.__dask_graph__().keys() if "_finalize_pointwise_acc" in str(k)) == 8

    np.testing.assert_allclose(out_c8["q"].compute().values, out_c2["q"].compute().values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(da_c8.compute().values, da_c2.compute().values, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_lazy_streaming_peak_memory_below_full_column_materialization() -> None:
    """Profile memory during synchronous .compute() on a vertically chunked Dask dataset."""
    dask = pytest.importorskip("dask")
    dask_array = pytest.importorskip("dask.array")

    nlev = 128
    nlat = 64
    nlon = 64
    vchunk = 4
    ak, bk = _build_hybrid_levels(nlev)
    ak_tgt, bk_tgt = _build_hybrid_levels(8)

    rng = np.random.default_rng(77)
    sp_np = (101_325.0 + rng.normal(0.0, 500.0, size=(nlat, nlon))).astype(np.float64)

    # Lazily generate each vertical chunk on demand so the full 3D array is never resident
    # in memory before .compute()!
    def _make_q_chunk(block_info: dict[Any, Any] | None = None) -> np.ndarray:
        assert block_info is not None
        loc = block_info[None]["array-location"]
        k0, k1 = loc[0]
        j0, j1 = loc[1]
        i0, i1 = loc[2]
        ks = np.arange(k0, k1, dtype=np.float64)[:, None, None]
        return np.full((k1 - k0, j1 - j0, i1 - i0), 0.005, dtype=np.float64) * (1.0 + ks / nlev)

    q_dask = dask_array.map_blocks(
        _make_q_chunk,
        chunks=((vchunk,) * (nlev // vchunk), (nlat,), (nlon,)),
        dtype=np.float64,
    )
    sp_dask = dask_array.from_array(sp_np, chunks=(nlat, nlon))

    q_da = xr.DataArray(
        q_dask,
        dims=("hybrid", "latitude", "longitude"),
        coords={"hybrid": np.arange(1, nlev + 1, dtype=np.int32)},
        attrs={"GRIB_pv": np.concatenate([ak, bk]).tolist()},
        name="q",
    )
    sp_da = xr.DataArray(sp_dask, dims=("latitude", "longitude"), name="sp")

    # Full 3D column size = 128 * 64 * 64 * 8 bytes = 4 MiB
    full_col_bytes = nlev * nlat * nlon * 8

    out_vi = fp.vertical_interpolate(
        q_da,
        target="pressure",
        levels=[30_000.0, 50_000.0, 85_000.0],
        surface_pressure=sp_da,
    )
    out_cr = fp.vertical_conservative_remap(
        q_da,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp_da,
        method="conservative",
    )

    with dask.config.set(scheduler="synchronous"):
        tracemalloc.start()
        res_vi = out_vi.compute()
        _, peak_vi = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        res_cr = out_cr.compute()
        _, peak_cr = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    # Peak traced Python/NumPy memory during streaming compute must stay well below full 3D column size
    assert peak_vi < full_col_bytes, f"vertical_interpolate peak {peak_vi} >= full column {full_col_bytes}"
    assert peak_cr < full_col_bytes, f"vertical_conservative_remap peak {peak_cr} >= full column {full_col_bytes}"

    # Verify numerical accuracy against exact reference on a small slice
    q_full_ref = np.stack(
        [np.full((nlat, nlon), 0.005 * (1.0 + k / nlev), dtype=np.float64) for k in range(nlev)],
        axis=0,
    )
    ref_vi = fp.vertical_interpolate(
        xr.DataArray(
            q_full_ref,
            dims=("hybrid", "latitude", "longitude"),
            attrs={"GRIB_pv": np.concatenate([ak, bk]).tolist()},
        ),
        target="pressure",
        levels=[30_000.0, 50_000.0, 85_000.0],
        surface_pressure=xr.DataArray(sp_np, dims=("latitude", "longitude")),
        auto_stream=False,
    )
    np.testing.assert_allclose(res_vi.values, ref_vi.values, rtol=1e-10, atol=1e-10)
    assert np.all(np.isfinite(res_cr.values))
    assert float(res_cr.values.min()) > 0.0


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_lazy_chained_horizontal_regrid_and_vertical_streaming() -> None:
    """Chained lazy Regridder -> vertical_interpolate / vertical_conservative_remap stays lazy until .compute()."""
    dask_array = pytest.importorskip("dask.array")
    ds, ak, bk, sp, _ = _build_atmosphere_ds(nt=1, nlev=12, nlat=8, nlon=16, dtype=np.float64)
    ak_tgt, bk_tgt = _build_hybrid_levels(6)

    src_lat = ds.coords["latitude"].values
    src_lon = ds.coords["longitude"].values
    tgt_lat = np.linspace(-50.0, 50.0, 6, dtype=np.float64)
    tgt_lon = np.linspace(0.0, 360.0, 12, endpoint=False, dtype=np.float64)
    src_grid = fp.RegularLatLonGrid(
        name="src_ll",
        nlat=len(src_lat),
        nlon=len(src_lon),
        latitudes=tuple(float(v) for v in src_lat),
        longitudes=tuple(float(v) for v in src_lon),
    )
    tgt_grid = fp.RegularLatLonGrid(
        name="tgt_ll",
        nlat=len(tgt_lat),
        nlon=len(tgt_lon),
        latitudes=tuple(float(v) for v in tgt_lat),
        longitudes=tuple(float(v) for v in tgt_lon),
    )
    regridder = fp.Regridder(src_grid, tgt_grid, method="bilinear")

    counter: dict[str, int] = {}
    q_lazy = _instrument_da(ds["q"].chunk({"time": 1, "hybrid": 4}), counter, "q")
    sp_lazy = _instrument_da(sp.chunk({"time": 1}), counter, "sp")

    q_h_lazy = regridder(q_lazy)
    sp_h_lazy = regridder(sp_lazy)
    q_h_lazy.attrs.update({"GRIB_pv": np.concatenate([ak, bk]).tolist()})

    vi_lazy = fp.vertical_interpolate(
        q_h_lazy,
        target="pressure",
        levels=[30_000.0, 70_000.0],
        surface_pressure=sp_h_lazy,
    )
    cr_lazy = fp.vertical_conservative_remap(
        q_h_lazy,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp_h_lazy,
        method="conservative",
    )

    assert counter == {}, f"Chained horizontal+vertical pipeline eagerly evaluated: {counter}"
    assert isinstance(vi_lazy.data, dask_array.Array)
    assert isinstance(cr_lazy.data, dask_array.Array)
    _assert_no_rechunk_in_graph(vi_lazy.data)
    _assert_no_rechunk_in_graph(cr_lazy.data)

    # Compare against eager horizontal + vertical pipeline
    q_h_eager = regridder(ds["q"])
    sp_h_eager = regridder(sp)
    q_h_eager.attrs.update({"GRIB_pv": np.concatenate([ak, bk]).tolist()})

    vi_ref = fp.vertical_interpolate(
        q_h_eager,
        target="pressure",
        levels=[30_000.0, 70_000.0],
        surface_pressure=sp_h_eager,
        auto_stream=False,
    )
    cr_ref = fp.vertical_conservative_remap(
        q_h_eager,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp_h_eager,
        method="conservative",
        auto_stream=False,
    )

    np.testing.assert_allclose(vi_lazy.compute().values, vi_ref.values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(cr_lazy.compute().values, cr_ref.values, rtol=1e-10, atol=1e-10)
    assert sum(counter.values()) > 0


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_eager_numpy_and_xarray_paths_do_not_import_dask() -> None:
    """Pure NumPy and in-memory xarray vertical paths must never import dask."""
    script = """
import sys
import numpy as np
import xarray as xr
import fullpos as fp

nlev, nlat, nlon = 8, 4, 6
eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
bk = eta ** 1.7
ak = 12_000.0 * eta * (1.0 - eta)
ak[0], bk[0], ak[-1], bk[-1] = 100.0, 0.0, 0.0, 1.0
eta2 = np.linspace(0.0, 1.0, 5, dtype=np.float64)
bk2 = eta2 ** 1.7
ak2 = 12_000.0 * eta2 * (1.0 - eta2)
ak2[0], bk2[0], ak2[-1], bk2[-1] = 100.0, 0.0, 0.0, 1.0

sp_np = np.full((nlat, nlon), 101_325.0, dtype=np.float64)
t_np = np.full((nlev, nlat, nlon), 260.0, dtype=np.float64)
q_np = np.full((nlev, nlat, nlon), 0.005, dtype=np.float64)
orog_np = np.full((nlat, nlon), 1000.0, dtype=np.float64)

# 1. Pure NumPy conservative remap
out_np = fp.vertical_conservative_remap(
    q_np, hybrid_coefficients=(ak, bk), target_hybrid_coefficients=(ak2, bk2), surface_pressure=sp_np, axis=0
)
assert out_np.shape == (4, nlat, nlon)

# 2. In-memory xarray vertical_interpolate + diagnose_geopotential + vertical_conservative_remap
attrs = {"GRIB_pv": np.concatenate([ak, bk]).tolist()}
t_da = xr.DataArray(t_np, dims=("hybrid", "latitude", "longitude"), attrs=attrs, name="t")
q_da = xr.DataArray(q_np, dims=("hybrid", "latitude", "longitude"), attrs=attrs, name="q")
sp_da = xr.DataArray(sp_np, dims=("latitude", "longitude"), name="sp")
orog_da = xr.DataArray(orog_np, dims=("latitude", "longitude"), name="orog")

out_vi = fp.vertical_interpolate(q_da, target="pressure", levels=[50_000.0, 85_000.0], surface_pressure=sp_da)
out_gp = fp.diagnose_geopotential(t_da, levels=[50_000.0, 85_000.0], surface_pressure=sp_da, orography_geopotential=orog_da, hybrid_coefficients=(ak, bk))
out_cr = fp.vertical_conservative_remap(q_da, hybrid_coefficients=(ak, bk), target_hybrid_coefficients=(ak2, bk2), surface_pressure=sp_da)

assert out_vi.shape == (2, nlat, nlon)
assert out_gp.shape == (2, nlat, nlon)
assert out_cr.shape == (4, nlat, nlon)
np.testing.assert_allclose(out_cr.values, out_np, rtol=1e-12, atol=1e-12)
assert "dask" not in sys.modules, f"dask was unexpectedly imported: {[m for m in sys.modules if m.startswith('dask')]}"
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    # Explicit numerical assertion for CI guardrails
    np.testing.assert_array_equal(np.array([proc.returncode]), np.array([0]))


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_lazy_no_nested_dask_compute_and_cse_deduplication(monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker tasks must never call nested dask.compute() and must share upstream chunks via CSE."""
    dask = pytest.importorskip("dask")
    ds, ak, bk, sp, orog = _build_atmosphere_ds(nt=2, nlev=16, nlat=8, nlon=16, dtype=np.float64)
    ak_tgt, bk_tgt = _build_hybrid_levels(8)

    chunks_4d = {"time": 1, "hybrid": 4, "latitude": 4, "longitude": 8}
    chunks_3d = {"time": 1, "latitude": 4, "longitude": 8}

    # Track nesting depth of dask.compute so any nested call from a worker fails immediately.
    orig_compute = dask.compute
    depth = {"cur": 0, "max": 0}

    def _guarded_compute(*args: Any, **kwargs: Any) -> Any:
        depth["cur"] += 1
        depth["max"] = max(depth["max"], depth["cur"])
        if depth["cur"] > 1:
            raise AssertionError("Nested dask.compute() called inside a worker task!")
        try:
            return orig_compute(*args, **kwargs)
        finally:
            depth["cur"] -= 1

    monkeypatch.setattr(dask, "compute", _guarded_compute)
    monkeypatch.setattr(dask.base, "compute", _guarded_compute)

    # 1. Multi-variable height_above_orography: 2*2*2 = 8 horizontal sp slabs must be evaluated ONCE each (CSE)
    counter: dict[str, int] = {}
    ds_lazy = _instrument_ds(ds.chunk(chunks_4d), counter)
    sp_lazy = _instrument_da(sp.chunk(chunks_3d), counter, "sp")
    orog_lazy = _instrument_da(orog.chunk(chunks_3d), counter, "orog")

    out_h = fp.vertical_interpolate(
        ds_lazy,
        target="height_above_orography",
        levels=[250.0, 1500.0],
        variables=["u", "v", "t", "q", "z", "r"],
        surface_pressure=sp_lazy,
        orography_geopotential=orog_lazy,
    )
    assert counter == {}
    with dask.config.set(scheduler="synchronous"):
        (res_h,) = dask.compute(out_h)
    assert depth["max"] == 1
    # 8 horizontal chunks for sp and orog shared across all 6 output variables via native Dask CSE!
    assert counter["sp"] == 8, f"Expected 8 sp chunk evaluations (CSE), got {counter['sp']}"
    assert counter["orog"] == 8, f"Expected 8 orog chunk evaluations (CSE), got {counter['orog']}"
    assert np.all(np.isfinite(res_h["z"].values))

    # 2. Verify zero nested compute on pressure, model_level, temperature, theta, pv, eta, conservative remap
    for target, kw in [
        ("pressure", {"levels": [30_000.0, 85_000.0], "variables": ["t", "u", "v", "q", "z", "r"], "orography_geopotential": orog_lazy}),
        ("eta", {"levels": [2, 8], "variables": ["u", "v", "q"]}),
        ("model_level", {"target_hybrid_coefficients": (ak_tgt, bk_tgt), "variables": ["u", "v", "t", "z"], "orography_geopotential": orog_lazy}),
        ("temperature", {"levels": [240.0, 270.0], "variables": ["u", "v", "q", "z"], "orography_geopotential": orog_lazy}),
        ("potential_temperature", {"levels": [290.0, 320.0], "variables": ["u", "v", "q", "z"], "orography_geopotential": orog_lazy}),
        ("potential_vorticity", {"levels": [1.5, 3.0], "variables": ["u", "v", "q", "z"], "potential_vorticity": ds_lazy["pv"], "orography_geopotential": orog_lazy}),
    ]:
        depth["max"] = 0
        out_t = fp.vertical_interpolate(ds_lazy, target=target, surface_pressure=sp_lazy, **kw)
        with dask.config.set(scheduler="threads"):
            (res_t,) = dask.compute(out_t)
        assert depth["max"] == 1, f"Nested dask.compute detected for target={target!r}"
        assert all(np.all(np.isfinite(res_t[v].values)) for v in res_t.data_vars)

    depth["max"] = 0
    out_cr = fp.vertical_conservative_remap(
        ds_lazy["q"],
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp_lazy,
        method="conservative_ppm",
    )
    with dask.config.set(scheduler="threads"):
        (res_cr,) = dask.compute(out_cr)
    assert depth["max"] == 1
    ref_cr = fp.vertical_conservative_remap(
        ds["q"],
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        surface_pressure=sp,
        method="conservative_ppm",
        auto_stream=False,
    )
    np.testing.assert_allclose(res_cr.values, ref_cr.values, rtol=1e-10, atol=1e-10)


def test_target_pressure_cache_thread_safety() -> None:
    """TargetPressureCache must be thread-safe under concurrent get_or_compute and picklable."""
    from concurrent.futures import ThreadPoolExecutor
    import pickle

    from fullpos._vertical._stream_dispatch import TargetPressureCache

    arr_bytes = 64 * 8
    cache = TargetPressureCache(max_bytes=arr_bytes * 4)
    selections = [{"time": slice(i, i + 1), "latitude": slice(0, 4)} for i in range(8)]

    def _worker(idx: int) -> np.ndarray:
        sel = selections[idx % len(selections)]
        return cache.get_or_compute(
            sel,
            lambda: np.full((64,), float(idx % len(selections)), dtype=np.float64),
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(128)))

    for idx, res in enumerate(results):
        np.testing.assert_allclose(res, float(idx % len(selections)))
    assert cache._nbytes <= arr_bytes * 4
    assert len(cache._entries) <= 4

    # Verify pickle round-trip preserves entries and reconstructs lock cleanly
    restored = pickle.loads(pickle.dumps(cache))
    assert restored._nbytes == cache._nbytes
    out = restored.get_or_compute(selections[0], lambda: np.zeros((64,), dtype=np.float64))
    np.testing.assert_allclose(out, 0.0)


@pytest.mark.skipif(not _has_native_backend(), reason="compiled fullpos._fullpos_rs extension not available")
def test_lazy_identity_model_level_validates_surface_pressure() -> None:
    """Identity CDCONF='M' model-level Dask paths must validate surface_pressure (never silently skip)."""
    dask_array = pytest.importorskip("dask.array")
    ds, ak, bk, sp, _ = _build_atmosphere_ds(nt=2, nlev=16, nlat=8, nlon=16, dtype=np.float64)
    chunks_4d = {"time": 1, "hybrid": 4, "latitude": 4, "longitude": 8}
    chunks_3d = {"time": 1, "latitude": 4, "longitude": 8}

    # 1. Valid Dask Dataset + Dask sp: lazy before compute, preserves chunks, CSE-deduplicates sp validation
    counter: dict[str, int] = {}
    ds_lazy = _instrument_ds(ds.chunk(chunks_4d), counter)
    sp_lazy = _instrument_da(sp.chunk(chunks_3d), counter, "sp")

    ref_id = fp.vertical_interpolate(
        ds,
        target="model_level",
        target_hybrid_coefficients=(ak, bk),
        variables=["u", "v", "q"],
        surface_pressure=sp,
    )
    got_id = fp.vertical_interpolate(
        ds_lazy,
        target="model_level",
        target_hybrid_coefficients=(ak, bk),
        variables=["u", "v", "q"],
        surface_pressure=sp_lazy,
    )
    assert counter == {}, f"Identity model_level eagerly evaluated: {counter}"
    for vname in ("u", "v", "q"):
        assert isinstance(got_id[vname].data, dask_array.Array)
        _assert_no_rechunk_in_graph(got_id[vname].data)
        assert got_id[vname].data.chunks == ((1, 1), (4, 4, 4, 4), (4, 4), (8, 8))

    got_id_c = got_id.compute()
    assert counter["sp"] == 8, f"Expected 8 sp validation calls via CSE, got {counter['sp']}"
    for vname in ("u", "v", "q"):
        np.testing.assert_allclose(got_id_c[vname].values, ref_id[vname].values, rtol=1e-12, atol=1e-12)

    # 2. Invalid Dask ps (negative, zero, NaN, Inf) must raise ValueError at .compute() time
    for bad_val in (-10.0, 0.0, np.nan, np.inf):
        bad_sp = sp.copy(deep=True)
        bad_sp.values[1, 3, 5] = bad_val
        bad_counter: dict[str, int] = {}
        bad_sp_lazy = _instrument_da(bad_sp.chunk(chunks_3d), bad_counter, "sp")

        # DataArray Dask + Dask invalid ps
        out_da = fp.vertical_interpolate(
            ds_lazy["q"],
            target="model_level",
            target_hybrid_coefficients=(ak, bk),
            surface_pressure=bad_sp_lazy,
        )
        assert bad_counter == {}
        with pytest.raises(ValueError, match="surface pressure must be positive and finite"):
            out_da.compute()

        # Dataset Dask + Dask invalid ps (covers both wind pair and scalar)
        out_ds = fp.vertical_interpolate(
            ds_lazy,
            target="model_level",
            target_hybrid_coefficients=(ak, bk),
            variables=["u", "v", "q"],
            surface_pressure=bad_sp_lazy,
        )
        with pytest.raises(ValueError, match="surface pressure must be positive and finite"):
            out_ds.compute()

        # NumPy DataArray + Dask invalid ps
        out_np_da = fp.vertical_interpolate(
            ds["q"],
            target="model_level",
            target_hybrid_coefficients=(ak, bk),
            surface_pressure=bad_sp_lazy,
        )
        with pytest.raises(ValueError, match="surface pressure must be positive and finite"):
            out_np_da.compute()

    # 3. Dask DataArray + NumPy invalid ps must raise eagerly
    bad_sp_np = sp.copy(deep=True)
    bad_sp_np.values[0, 0, 0] = -1.0
    with pytest.raises(ValueError, match="surface pressure must be positive and finite"):
        fp.vertical_interpolate(
            ds_lazy["q"],
            target="model_level",
            target_hybrid_coefficients=(ak, bk),
            surface_pressure=bad_sp_np,
        )

