"""Tests for lazy Dask-backed xarray vertical interpolation via xr.apply_ufunc."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import fullpos as fp
from fullpos._vertical.conservative import vertical_conservative_remap

xr = pytest.importorskip("xarray")
da = pytest.importorskip("dask.array")
dask_callbacks = pytest.importorskip("dask.callbacks")


class _NoComputeCallback(dask_callbacks.Callback):
    """Fail immediately if any Dask graph execution is triggered."""

    def _start(self, dsk: Any) -> None:
        raise AssertionError("Unexpected eager Dask compute triggered during graph construction")

    def _pretask(self, key: Any, dsk: Any, state: Any) -> None:
        raise AssertionError(f"Unexpected Dask task execution for key {key!r}")


def _build_hybrid_levels(nlev: int) -> tuple[np.ndarray, np.ndarray]:
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    bk = eta**1.6
    ak = 20_000.0 * eta * (1.0 - eta)
    ak[0] = 100.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _build_atmosphere(
    *,
    nt: int = 2,
    nlev: int = 12,
    nlat: int = 4,
    nlon: int = 8,
    dtype: Any = np.float64,
) -> tuple[Any, np.ndarray, np.ndarray, Any, Any]:
    ak, bk = _build_hybrid_levels(nlev)
    lat = np.linspace(-60.0, 60.0, nlat, dtype=np.float64)
    lon = np.linspace(0.0, 315.0, nlon, dtype=np.float64)
    time = np.arange(nt, dtype=np.int64)
    hybrid = np.arange(1, nlev + 1, dtype=np.int64)

    sp_vals = (
        101_000.0
        - 800.0 * np.cos(np.deg2rad(lat))[None, :, None]
        + 300.0 * np.sin(np.deg2rad(lon))[None, None, :]
        + 150.0 * np.arange(nt)[:, None, None]
    ).astype(dtype)
    orog_vals = (
        2000.0 * np.maximum(0.0, np.cos(np.deg2rad(lat))[None, :, None])
        + 500.0 * np.cos(np.deg2rad(lon))[None, None, :]
        + np.zeros((nt, 1, 1), dtype=np.float64)
    ).astype(dtype)

    p_half = ak[None, :, None, None] + bk[None, :, None, None] * sp_vals[:, None, :, :]
    p_full = 0.5 * (p_half[:, :-1, :, :] + p_half[:, 1:, :, :])

    t_vals = (210.0 + 80.0 * (p_full / 101_325.0) ** 0.25).astype(dtype)
    u_vals = (5.0 + 18.0 * np.sin(np.pi * (p_full / 101_325.0))).astype(dtype)
    v_vals = (-4.0 + 9.0 * np.cos(np.pi * (p_full / 101_325.0))).astype(dtype)
    q_vals = (1.0e-5 + 0.012 * (p_full / 101_325.0) ** 2).astype(dtype)

    coords_4d = {
        "time": time,
        "hybrid": hybrid,
        "latitude": lat,
        "longitude": lon,
    }
    coords_3d = {
        "time": time,
        "latitude": lat,
        "longitude": lon,
    }

    pv_coeff = np.concatenate([ak, bk])
    var_attrs = {"GRIB_pv": pv_coeff}

    ds = xr.Dataset(
        {
            "t": (("time", "hybrid", "latitude", "longitude"), t_vals, dict(var_attrs)),
            "u": (("time", "hybrid", "latitude", "longitude"), u_vals, dict(var_attrs)),
            "v": (("time", "hybrid", "latitude", "longitude"), v_vals, dict(var_attrs)),
            "q": (("time", "hybrid", "latitude", "longitude"), q_vals, dict(var_attrs)),
        },
        coords=coords_4d,
        attrs={"source_grid": "N2"},
    )
    ds.coords["ak"] = ("hybrid_half", ak)
    ds.coords["bk"] = ("hybrid_half", bk)

    sp = xr.DataArray(sp_vals, dims=("time", "latitude", "longitude"), coords=coords_3d, name="sp")
    orog = xr.DataArray(orog_vals, dims=("time", "latitude", "longitude"), coords=coords_3d, name="z")
    return ds, ak, bk, sp, orog


def _assert_lazy_da_parity(lazy_da: Any, eager_da: Any, *, rtol: float, atol: float) -> None:
    assert isinstance(lazy_da.data, da.Array), f"Expected lazy dask array, got {type(lazy_da.data)}"
    assert lazy_da.dims == eager_da.dims
    assert lazy_da.shape == eager_da.shape
    assert lazy_da.dtype == eager_da.dtype
    for key in ("vertical_target", "vertical_backend", "pressure_units", "vertical_remap_method"):
        if key in eager_da.attrs:
            assert lazy_da.attrs.get(key) == eager_da.attrs[key]
    if "history" in eager_da.attrs:
        assert "history" in lazy_da.attrs
    for cname in eager_da.coords:
        assert cname in lazy_da.coords
        np.testing.assert_allclose(np.asarray(lazy_da.coords[cname]), np.asarray(eager_da.coords[cname]))
    computed = lazy_da.compute()
    assert isinstance(computed.data, np.ndarray)
    np.testing.assert_allclose(computed.values, eager_da.values, rtol=rtol, atol=atol)


def _assert_lazy_ds_parity(lazy_ds: Any, eager_ds: Any, *, rtol: float, atol: float) -> None:
    assert list(lazy_ds.data_vars) == list(eager_ds.data_vars)
    for vname in eager_ds.data_vars:
        _assert_lazy_da_parity(lazy_ds[vname], eager_ds[vname], rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_nine_targets_dataset_and_dataarray_lazy_no_compute(dtype: Any) -> None:
    ds, ak, bk, sp, orog = _build_atmosphere(dtype=dtype)
    ak_tgt, bk_tgt = _build_hybrid_levels(8)
    rtol = 1e-10 if dtype == np.float64 else 1e-4
    atol = 1e-10 if dtype == np.float64 else 1e-4

    # Multi-chunk vertical axis (hybrid: 4) + non-vertical chunks
    ds_lazy = ds.chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4})
    sp_lazy = sp.chunk({"time": 1, "latitude": 2, "longitude": 4})
    orog_lazy = orog.chunk({"time": 1, "latitude": 2, "longitude": 4})

    pv_vals = np.linspace(-2.0, 5.0, ds["t"].sizes["hybrid"], dtype=dtype)[None, :, None, None]
    pv_da = xr.DataArray(
        np.broadcast_to(pv_vals, ds["t"].shape).copy(),
        dims=ds["t"].dims,
        coords=ds["t"].coords,
        name="pv",
    )
    pv_lazy = pv_da.chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4})

    target_specs: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "pressure",
            {"levels": [30_000.0, 50_000.0, 85_000.0], "variables": ["t", "u", "v", "q", "z", "r"], "orography_geopotential": orog},
            {"levels": [30_000.0, 50_000.0, 85_000.0]},
        ),
        (
            "eta",
            {"levels": [2, 6, 10], "variables": ["t", "u", "v", "q"]},
            {"levels": [2, 6, 10]},
        ),
        (
            "height_above_orography",
            {"levels": [250.0, 1500.0], "variables": ["t", "u", "v", "q", "z", "r"], "orography_geopotential": orog},
            {"levels": [250.0, 1500.0], "temperature": ds["t"], "specific_humidity": ds["q"], "orography_geopotential": orog},
        ),
        (
            "height_above_sea",
            {"levels": [500.0, 3000.0], "variables": ["t", "u", "v", "q", "gh"], "orography_geopotential": orog},
            {"levels": [500.0, 3000.0], "temperature": ds["t"], "specific_humidity": ds["q"], "orography_geopotential": orog},
        ),
        (
            "flight_level",
            {"levels": [50.0, 180.0], "variables": ["t", "u", "v", "q"], "orography_geopotential": orog},
            {"levels": [50.0, 180.0], "temperature": ds["t"], "specific_humidity": ds["q"], "orography_geopotential": orog},
        ),
        (
            "model_level",
            {"target_hybrid_coefficients": (ak_tgt, bk_tgt), "variables": ["t", "u", "v", "q", "z", "r"], "orography_geopotential": orog},
            {"target_hybrid_coefficients": (ak_tgt, bk_tgt)},
        ),
        (
            "potential_temperature",
            {"levels": [290.0, 320.0], "variables": ["t", "u", "v", "q", "z", "r"], "orography_geopotential": orog},
            {"levels": [290.0, 320.0], "temperature": ds["t"]},
        ),
        (
            "potential_vorticity",
            {"levels": [1.5, 3.0], "variables": ["u", "v", "q", "z", "r"], "potential_vorticity": pv_da, "orography_geopotential": orog},
            {"levels": [1.5, 3.0], "potential_vorticity": pv_da},
        ),
        (
            "temperature",
            {"levels": [240.0, 270.0], "variables": ["u", "v", "q", "z", "r"], "orography_geopotential": orog},
            {"levels": [240.0, 270.0], "temperature": ds["t"]},
        ),
    ]

    for target, ds_kw, da_kw in target_specs:
        # 1. Dataset path (exercises coupled APACHE, wind-pair, scalar, derived z/gh/r)
        eager_ds = fp.vertical_interpolate(ds, target=target, surface_pressure=sp, **ds_kw)
        lazy_ds_kw = dict(ds_kw)
        if "orography_geopotential" in lazy_ds_kw:
            lazy_ds_kw["orography_geopotential"] = orog_lazy
        if "potential_vorticity" in lazy_ds_kw:
            lazy_ds_kw["potential_vorticity"] = pv_lazy

        with _NoComputeCallback():
            lazy_ds = fp.vertical_interpolate(ds_lazy, target=target, surface_pressure=sp_lazy, **lazy_ds_kw)
        _assert_lazy_ds_parity(lazy_ds, eager_ds, rtol=rtol, atol=atol)

        # 2. DataArray path
        eager_da = fp.vertical_interpolate(
            ds["q"],
            target=target,
            surface_pressure=sp,
            hybrid_coefficients=(ak, bk),
            **da_kw,
        )
        lazy_da_kw = dict(da_kw)
        if "orography_geopotential" in lazy_da_kw:
            lazy_da_kw["orography_geopotential"] = orog_lazy
        if "temperature" in lazy_da_kw:
            lazy_da_kw["temperature"] = ds_lazy["t"]
        if "specific_humidity" in lazy_da_kw:
            lazy_da_kw["specific_humidity"] = ds_lazy["q"]
        if "potential_vorticity" in lazy_da_kw:
            lazy_da_kw["potential_vorticity"] = pv_lazy

        with _NoComputeCallback():
            lazy_da = fp.vertical_interpolate(
                ds_lazy["q"],
                target=target,
                surface_pressure=sp_lazy,
                hybrid_coefficients=(ak, bk),
                **lazy_da_kw,
            )
        _assert_lazy_da_parity(lazy_da, eager_da, rtol=rtol, atol=atol)


def test_wind_pair_ppuv_lazy_multi_output_parity() -> None:
    """Dataset with only (u, v) routes directly through apply_column_pressure_wind_pair (PPUV)."""
    ds, ak, bk, sp, orog = _build_atmosphere(dtype=np.float64)
    uv_ds = ds[["u", "v"]]
    uv_lazy = uv_ds.chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4})
    sp_lazy = sp.chunk({"time": 1, "latitude": 2, "longitude": 4})
    t_lazy = ds["t"].chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4})
    orog_lazy = orog.chunk({"time": 1, "latitude": 2, "longitude": 4})
    ak_tgt, bk_tgt = _build_hybrid_levels(8)

    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("pressure", {"levels": [30_000.0, 70_000.0]}, {"levels": [30_000.0, 70_000.0]}),
        ("eta", {"levels": [2, 8]}, {"levels": [2, 8]}),
        (
            "height_above_orography",
            {"levels": [300.0, 1200.0], "temperature": ds["t"], "orography_geopotential": orog},
            {"levels": [300.0, 1200.0], "temperature": t_lazy, "orography_geopotential": orog_lazy},
        ),
        (
            "potential_temperature",
            {"levels": [295.0, 315.0], "temperature": ds["t"]},
            {"levels": [295.0, 315.0], "temperature": t_lazy},
        ),
        (
            "temperature",
            {"levels": [245.0, 265.0], "temperature": ds["t"]},
            {"levels": [245.0, 265.0], "temperature": t_lazy},
        ),
        (
            "model_level",
            {"target_hybrid_coefficients": (ak_tgt, bk_tgt)},
            {"target_hybrid_coefficients": (ak_tgt, bk_tgt)},
        ),
    ]

    for target, eager_kw, lazy_kw in cases:
        eager = fp.vertical_interpolate(uv_ds, target=target, surface_pressure=sp, **eager_kw)
        with _NoComputeCallback():
            lazy = fp.vertical_interpolate(uv_lazy, target=target, surface_pressure=sp_lazy, **lazy_kw)
        assert isinstance(lazy["u"].data, da.Array)
        assert isinstance(lazy["v"].data, da.Array)
        assert lazy["u"].chunks == lazy["v"].chunks
        _assert_lazy_ds_parity(lazy, eager, rtol=1e-10, atol=1e-10)


def test_model_level_identity_and_terrain_ps_lazy() -> None:
    ds, ak, bk, sp, orog = _build_atmosphere(dtype=np.float64)
    target_orog = orog + 300.0
    ds_lazy = ds.chunk({"time": 1, "hybrid": 4, "latitude": 2})
    sp_lazy = sp.chunk({"time": 1, "latitude": 2})
    orog_lazy = orog.chunk({"time": 1, "latitude": 2})
    target_orog_lazy = target_orog.chunk({"time": 1, "latitude": 2})

    # 1. Identity model_level (CDCONF='M' fast path)
    eager_id = fp.vertical_interpolate(
        ds,
        target="model_level",
        surface_pressure=sp,
        target_hybrid_coefficients=(ak, bk),
        variables=["t", "u", "v", "q"],
    )
    with _NoComputeCallback():
        lazy_id = fp.vertical_interpolate(
            ds_lazy,
            target="model_level",
            surface_pressure=sp_lazy,
            target_hybrid_coefficients=(ak, bk),
            variables=["t", "u", "v", "q"],
        )
    _assert_lazy_ds_parity(lazy_id, eager_id, rtol=1e-12, atol=1e-12)

    # 2. Different source_orography / target_orography (exercises _compute_fpps_target_ps_da)
    ak_tgt, bk_tgt = _build_hybrid_levels(8)
    eager_oro = fp.vertical_interpolate(
        ds,
        target="model_level",
        surface_pressure=sp,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        source_orography=orog,
        target_orography=target_orog,
        variables=["t", "u", "v", "q"],
    )
    with _NoComputeCallback():
        lazy_oro = fp.vertical_interpolate(
            ds_lazy,
            target="model_level",
            surface_pressure=sp_lazy,
            target_hybrid_coefficients=(ak_tgt, bk_tgt),
            source_orography=orog_lazy,
            target_orography=target_orog_lazy,
            variables=["t", "u", "v", "q"],
        )
    _assert_lazy_ds_parity(lazy_oro, eager_oro, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("height", [False, True])
@pytest.mark.parametrize("moist", [False, True])
def test_diagnose_geopotential_lazy_no_compute(height: bool, moist: bool) -> None:
    ds, ak, bk, sp, orog = _build_atmosphere(dtype=np.float64)
    levels = [30_000.0, 50_000.0, 85_000.0, 102_000.0]
    t_lazy = ds["t"].chunk({"time": 1, "hybrid": 4, "latitude": 2})
    q_lazy = ds["q"].chunk({"time": 1, "hybrid": 4, "latitude": 2}) if moist else None
    sp_lazy = sp.chunk({"time": 1, "latitude": 2})
    orog_lazy = orog.chunk({"time": 1, "latitude": 2})

    eager = fp.diagnose_geopotential(
        ds["t"],
        levels=levels,
        surface_pressure=sp,
        orography_geopotential=orog,
        hybrid_coefficients=(ak, bk),
        specific_humidity=ds["q"] if moist else None,
        height=height,
    )
    with _NoComputeCallback():
        lazy = fp.diagnose_geopotential(
            t_lazy,
            levels=levels,
            surface_pressure=sp_lazy,
            orography_geopotential=orog_lazy,
            hybrid_coefficients=(ak, bk),
            specific_humidity=q_lazy,
            height=height,
        )
    _assert_lazy_da_parity(lazy, eager, rtol=1e-10, atol=1e-10)


def test_broadcasted_and_mismatched_non_vertical_chunks() -> None:
    """Broadcasted inputs and differing non-vertical chunk shapes align cleanly lazily."""
    ds, ak, bk, sp, _ = _build_atmosphere(nt=2, nlev=12, nlat=4, nlon=8, dtype=np.float64)

    # Case 1: Differing non-vertical chunk grids between field and surface_pressure
    t_chunked = ds["t"].chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4})
    sp_mismatched = sp.chunk({"time": 2, "latitude": 4, "longitude": 2})

    eager = fp.vertical_interpolate(
        ds["t"],
        target="pressure",
        levels=[30_000.0, 60_000.0, 90_000.0],
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
    )
    with _NoComputeCallback():
        lazy = fp.vertical_interpolate(
            t_chunked,
            target="pressure",
            levels=[30_000.0, 60_000.0, 90_000.0],
            surface_pressure=sp_mismatched,
            hybrid_coefficients=(ak, bk),
        )
    _assert_lazy_da_parity(lazy, eager, rtol=1e-10, atol=1e-10)

    # Case 2: 2D static orography_geopotential(latitude, longitude) broadcast over 4D field(time, hybrid, lat, lon)
    orog_2d = xr.DataArray(
        2000.0 * np.maximum(0.0, np.cos(np.deg2rad(ds.coords["latitude"].values)))[:, None]
        + 500.0 * np.cos(np.deg2rad(ds.coords["longitude"].values))[None, :],
        dims=("latitude", "longitude"),
        coords={"latitude": ds.coords["latitude"], "longitude": ds.coords["longitude"]},
        name="z",
    )
    orog_2d_lazy = orog_2d.chunk({"latitude": 4, "longitude": 2})

    eager_bcast = fp.vertical_interpolate(
        ds["q"],
        target="height_above_orography",
        levels=[250.0, 1500.0],
        surface_pressure=sp,
        temperature=ds["t"],
        specific_humidity=ds["q"],
        orography_geopotential=orog_2d,
        hybrid_coefficients=(ak, bk),
    )
    with _NoComputeCallback():
        lazy_bcast = fp.vertical_interpolate(
            ds["q"].chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4}),
            target="height_above_orography",
            levels=[250.0, 1500.0],
            surface_pressure=sp_mismatched,
            temperature=t_chunked,
            specific_humidity=ds["q"].chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4}),
            orography_geopotential=orog_2d_lazy,
            hybrid_coefficients=(ak, bk),
        )
    _assert_lazy_da_parity(lazy_bcast, eager_bcast, rtol=1e-10, atol=1e-10)

    # Case 3: 1D coriolis(latitude) broadcast on PV target
    pv_vals = np.linspace(-2.0, 5.0, ds["t"].sizes["hybrid"], dtype=np.float64)[None, :, None, None]
    pv_da = xr.DataArray(
        np.broadcast_to(pv_vals, ds["t"].shape).copy(),
        dims=ds["t"].dims,
        coords=ds["t"].coords,
        name="pv",
    )
    coriolis_1d = xr.DataArray(
        2.0 * 7.2921e-5 * np.sin(np.deg2rad(ds.coords["latitude"].values)),
        dims=("latitude",),
        coords={"latitude": ds.coords["latitude"]},
        name="f",
    )
    eager_pv = fp.vertical_interpolate(
        ds["q"],
        target="potential_vorticity",
        levels=[1.5, 3.0],
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        potential_vorticity=pv_da,
        coriolis=coriolis_1d,
    )
    with _NoComputeCallback():
        lazy_pv = fp.vertical_interpolate(
            ds["q"].chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4}),
            target="potential_vorticity",
            levels=[1.5, 3.0],
            surface_pressure=sp_mismatched,
            hybrid_coefficients=(ak, bk),
            potential_vorticity=pv_da.chunk({"time": 2, "hybrid": 6, "latitude": 4, "longitude": 2}),
            coriolis=coriolis_1d.chunk({"latitude": 2}),
        )
    _assert_lazy_da_parity(lazy_pv, eager_pv, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_conservative_remapping_lazy_no_compute(method: str, dtype: Any) -> None:
    ds, ak, bk, sp, _ = _build_atmosphere(dtype=dtype)
    ak_tgt, bk_tgt = _build_hybrid_levels(7)
    target_half = np.array([100.0, 15_000.0, 40_000.0, 70_000.0, 102_000.0], dtype=np.float64)
    rtol = 1e-10 if dtype == np.float64 else 1e-4
    atol = 1e-10 if dtype == np.float64 else 1e-5

    ds_lazy = ds.chunk({"time": 1, "hybrid": 4, "latitude": 2, "longitude": 4})
    sp_lazy = sp.chunk({"time": 1, "latitude": 2, "longitude": 4})

    # 1. Hybrid-to-pressure via vertical_interpolate (DataArray and Dataset)
    eager_da = fp.vertical_interpolate(
        ds["q"],
        target="pressure",
        method=method,
        surface_pressure=sp,
        hybrid_coefficients=(ak, bk),
        target_half_pressures=target_half,
    )
    with _NoComputeCallback():
        lazy_da = fp.vertical_interpolate(
            ds_lazy["q"],
            target="pressure",
            method=method,
            surface_pressure=sp_lazy,
            hybrid_coefficients=(ak, bk),
            target_half_pressures=target_half,
        )
    _assert_lazy_da_parity(lazy_da, eager_da, rtol=rtol, atol=atol)

    eager_ds = fp.vertical_interpolate(
        ds[["t", "q"]],
        target="pressure",
        method=method,
        surface_pressure=sp,
        target_half_pressures=target_half,
    )
    with _NoComputeCallback():
        lazy_ds = fp.vertical_interpolate(
            ds_lazy[["t", "q"]],
            target="pressure",
            method=method,
            surface_pressure=sp_lazy,
            target_half_pressures=target_half,
        )
    _assert_lazy_ds_parity(lazy_ds, eager_ds, rtol=rtol, atol=atol)

    # 2. Hybrid-to-hybrid with mismatched chunk shapes
    sp_mismatched = sp.chunk({"time": 2, "latitude": 4, "longitude": 2})
    eager_hh = vertical_conservative_remap(
        ds["q"],
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        target_hybrid_coefficients=(ak_tgt, bk_tgt),
        method=method,
    )
    with _NoComputeCallback():
        lazy_hh = vertical_conservative_remap(
            ds_lazy["q"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp_mismatched,
            target_hybrid_coefficients=(ak_tgt, bk_tgt),
            method=method,
        )
    _assert_lazy_da_parity(lazy_hh, eager_hh, rtol=rtol, atol=atol)

    # 3. 4D Dask-backed source/target half pressures + raw dask.array surface_pressure
    p_src_half = ak[None, :, None, None] + bk[None, :, None, None] * sp.values[:, None, :, :]
    p_tgt_half = ak_tgt[None, :, None, None] + bk_tgt[None, :, None, None] * sp.values[:, None, :, :]
    p_src_da = xr.DataArray(
        p_src_half,
        dims=("time", "hybrid_half", "latitude", "longitude"),
        coords={
            "time": ds.coords["time"],
            "latitude": ds.coords["latitude"],
            "longitude": ds.coords["longitude"],
        },
    )
    p_tgt_da = xr.DataArray(
        p_tgt_half,
        dims=("time", "target_half", "latitude", "longitude"),
        coords={
            "time": ds.coords["time"],
            "latitude": ds.coords["latitude"],
            "longitude": ds.coords["longitude"],
        },
    )

    eager_pp = vertical_conservative_remap(
        ds["q"],
        source_half_pressures=p_src_da,
        target_half_pressures=p_tgt_da,
        method=method,
    )
    with _NoComputeCallback():
        lazy_pp = vertical_conservative_remap(
            ds_lazy["q"],
            source_half_pressures=p_src_da.chunk({"time": 1, "hybrid_half": 5, "latitude": 2, "longitude": 4}),
            target_half_pressures=p_tgt_da.chunk({"time": 1, "target_half": 4, "latitude": 2, "longitude": 4}),
            method=method,
        )
    _assert_lazy_da_parity(lazy_pp, eager_pp, rtol=rtol, atol=atol)

    # 4. Raw dask.array.Array passed as surface_pressure to DataArray remap
    raw_sp_dask = da.from_array(sp.values, chunks=(1, 2, 4))
    with _NoComputeCallback():
        lazy_raw_sp = vertical_conservative_remap(
            ds_lazy["q"],
            hybrid_coefficients=(ak, bk),
            surface_pressure=raw_sp_dask,
            target_half_pressures=target_half,
            method=method,
        )
    _assert_lazy_da_parity(lazy_raw_sp, eager_da, rtol=rtol, atol=atol)


def test_eager_paths_zero_dask_import_overhead() -> None:
    """Eager NumPy and in-memory xarray vertical paths must not import dask."""
    code = r"""
import sys
import numpy as np
import xarray as xr
import fullpos as fp
from fullpos._vertical.conservative import vertical_conservative_remap

nlev = 8
eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
bk = eta**1.6
ak = 20000.0 * eta * (1.0 - eta)
ak[0], bk[0], ak[-1], bk[-1] = 100.0, 0.0, 0.0, 1.0

sp = xr.DataArray(
    np.full((2, 3), 100500.0, dtype=np.float64),
    dims=("latitude", "longitude"),
)
p_half = ak[:, None, None] + bk[:, None, None] * sp.values[None, :, :]
p_full = 0.5 * (p_half[:-1] + p_half[1:])
pv_coeff = np.concatenate([ak, bk])
t = xr.DataArray(
    220.0 + 70.0 * (p_full / 101325.0) ** 0.25,
    dims=("hybrid", "latitude", "longitude"),
    attrs={"GRIB_pv": pv_coeff},
)
u = xr.DataArray(np.ones_like(t.values) * 10.0, dims=t.dims, attrs={"GRIB_pv": pv_coeff})
v = xr.DataArray(np.ones_like(t.values) * -3.0, dims=t.dims, attrs={"GRIB_pv": pv_coeff})
ds = xr.Dataset({"t": t, "u": u, "v": v})
ds.coords["ak"] = ("hybrid_half", ak)
ds.coords["bk"] = ("hybrid_half", bk)

out_p = fp.vertical_interpolate(ds, target="pressure", levels=[30000.0, 70000.0], surface_pressure=sp)
out_c = vertical_conservative_remap(
    t,
    hybrid_coefficients=(ak, bk),
    surface_pressure=sp,
    target_half_pressures=np.array([100.0, 50000.0, 102000.0]),
    method="conservative",
)
assert isinstance(out_p["t"].data, np.ndarray)
assert isinstance(out_c.data, np.ndarray)
assert "dask" not in sys.modules, f"dask was imported unexpectedly: {[m for m in sys.modules if m.startswith('dask')]}"
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
