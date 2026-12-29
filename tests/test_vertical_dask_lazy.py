from __future__ import annotations

import pickle
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from fullpos import (
    Regridder,
    ThermodynamicConstants,
    diagnose_geopotential,
    vertical_conservative_remap,
    vertical_interpolate,
)
from fullpos._vertical import _lazy_blocks


def _make_hybrid_state(
    *,
    dtype: np.dtype = np.dtype(np.float64),
    reversed_levels: bool = False,
    n_time: int = 4,
    n_lev: int = 8,
    n_lat: int = 4,
    n_lon: int = 6,
) -> tuple[xr.Dataset, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Build a physically realistic synthetic hybrid-level atmospheric Dataset."""
    rng = np.random.default_rng(1234 if dtype == np.float64 else 5678)
    s_src = np.linspace(0.0, 1.0, n_lev + 1, dtype=np.float64)
    ak = 20_000.0 * s_src * (1.0 - s_src)
    bk = s_src**2
    ak[0] = 500.0
    ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0

    # Smooth monotonic vertical profiles for T, theta, PV, u, v, q
    z_frac = np.linspace(0.0, 1.0, n_lev, dtype=np.float64)
    t_prof = 215.0 + 75.0 * z_frac
    q_prof = 1.0e-5 + 1.2e-2 * (z_frac**2)
    u_prof = 35.0 - 25.0 * z_frac
    v_prof = -10.0 + 18.0 * z_frac
    pv_prof = np.linspace(5.0e-6, 0.2e-6, n_lev, dtype=np.float64)

    shape = (n_time, n_lev, n_lat, n_lon)
    t_data = (t_prof[None, :, None, None] + 2.0 * rng.standard_normal(shape)).astype(dtype)
    q_data = np.clip(
        q_prof[None, :, None, None] + 1.0e-4 * rng.standard_normal(shape), 1.0e-6, 0.05
    ).astype(dtype)
    u_data = (u_prof[None, :, None, None] + 1.5 * rng.standard_normal(shape)).astype(dtype)
    v_data = (v_prof[None, :, None, None] + 1.5 * rng.standard_normal(shape)).astype(dtype)
    pv_data = (pv_prof[None, :, None, None] + 1.0e-8 * rng.standard_normal(shape)).astype(dtype)

    sp_data = (101_000.0 + 1_500.0 * rng.standard_normal((n_time, n_lat, n_lon))).astype(np.float64)
    orog_data = (2_000.0 + 500.0 * rng.standard_normal((n_time, n_lat, n_lon))).astype(np.float64)
    lats = np.linspace(-45.0, 45.0, n_lat, dtype=np.float64)
    lons = np.linspace(0.0, 300.0, n_lon, dtype=np.float64)
    corio_2d = (2.0 * 7.2921150e-5 * np.sin(np.deg2rad(lats)))[:, None] * np.ones((1, n_lon))
    corio_data = np.broadcast_to(corio_2d[None, :, :], (n_time, n_lat, n_lon)).copy()

    if reversed_levels:
        ak = ak[::-1].copy()
        bk = bk[::-1].copy()
        t_data = t_data[:, ::-1, :, :].copy()
        q_data = q_data[:, ::-1, :, :].copy()
        u_data = u_data[:, ::-1, :, :].copy()
        v_data = v_data[:, ::-1, :, :].copy()
        pv_data = pv_data[:, ::-1, :, :].copy()

    hybrid_coord = np.arange(1, n_lev + 1, dtype=np.int32)
    coords = {
        "time": np.arange(n_time, dtype=np.int32),
        "hybrid": hybrid_coord,
        "latitude": lats,
        "longitude": lons,
    }
    dims4 = ("time", "hybrid", "latitude", "longitude")
    dims3 = ("time", "latitude", "longitude")
    ds = xr.Dataset(
        {
            "t": xr.DataArray(t_data, dims=dims4, coords=coords, attrs={"units": "K"}, name="t"),
            "u": xr.DataArray(u_data, dims=dims4, coords=coords, attrs={"units": "m s-1"}, name="u"),
            "v": xr.DataArray(v_data, dims=dims4, coords=coords, attrs={"units": "m s-1"}, name="v"),
            "q": xr.DataArray(q_data, dims=dims4, coords=coords, attrs={"units": "kg kg-1"}, name="q"),
            "pv": xr.DataArray(pv_data, dims=dims4, coords=coords, attrs={"units": "K m2 kg-1 s-1"}, name="pv"),
            "sp": xr.DataArray(sp_data, dims=dims3, coords={k: coords[k] for k in dims3}, attrs={"units": "Pa"}, name="sp"),
            "orog": xr.DataArray(orog_data, dims=dims3, coords={k: coords[k] for k in dims3}, attrs={"units": "m2 s-2"}, name="orog"),
            "coriolis": xr.DataArray(corio_data, dims=dims3, coords={k: coords[k] for k in dims3}, attrs={"units": "s-1"}, name="coriolis"),
        },
        attrs={"source": "synthetic"},
    )

    # Target hybrid grid (6 levels)
    n_tgt = 6
    s_tgt = np.linspace(0.0, 1.0, n_tgt + 1, dtype=np.float64)
    tgt_ak = 18_000.0 * s_tgt * (1.0 - s_tgt)
    tgt_bk = s_tgt**2
    tgt_ak[0] = 500.0
    tgt_ak[-1] = 0.0
    tgt_bk[0] = 0.0
    tgt_bk[-1] = 1.0
    return ds, (ak, bk), (tgt_ak, tgt_bk)


def _chunk_dataset_misaligned(ds: xr.Dataset) -> xr.Dataset:
    """Chunk Dataset variables with multi-chunk vertical axis and intentionally misaligned aux chunks."""
    out = ds.chunk({"time": 2, "hybrid": 4, "latitude": 2, "longitude": 3})
    # Deliberately misalign sp / orog / coriolis chunks to test chunk alignment
    out["sp"] = out["sp"].chunk({"time": 1, "latitude": 4, "longitude": 2})
    out["orog"] = out["orog"].chunk({"time": 4, "latitude": 2, "longitude": 6})
    out["coriolis"] = out["coriolis"].chunk({"time": 2, "latitude": 4, "longitude": 3})
    return out


class _ComputeSpy:
    """Dask Callback spy counting how many tasks execute during construction."""

    def __init__(self) -> None:
        from dask.callbacks import Callback

        self.tasks_executed = 0

        spy = self

        class _SpyCallback(Callback):
            def _pretask(self, key, dsk, state) -> None:
                spy.tasks_executed += 1

        self._cb = _SpyCallback()

    def __enter__(self) -> _ComputeSpy:
        self._cb.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._cb.__exit__(exc_type, exc_val, exc_tb)


@pytest.mark.parametrize(
    "target",
    [
        "pressure",
        "model_level",
        "height_above_orography",
        "height_above_sea",
        "flight_level",
        "potential_temperature",
        "potential_vorticity",
        "temperature",
        "eta",
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all_nine_pointwise_targets_lazy_dask_parity(
    target: str, dtype: np.dtype
) -> None:
    pytest.importorskip("dask.array")
    ds_eager, src_ab, tgt_ab = _make_hybrid_state(dtype=dtype)
    ds_lazy = _chunk_dataset_misaligned(ds_eager)

    common_kwargs: dict[str, object] = {"hybrid_coefficients": src_ab}
    if target == "pressure":
        extra_da: dict[str, object] = {"levels": [30_000.0, 50_000.0, 85_000.0]}
        extra_ds = dict(extra_da)
    elif target == "model_level":
        extra_da = {"target_hybrid_coefficients": tgt_ab}
        extra_ds = dict(extra_da)
    elif target == "height_above_orography":
        extra_da = {
            "levels": [500.0, 1500.0, 3000.0],
            "temperature": ds_eager["t"],
            "orography_geopotential": ds_eager["orog"],
            "specific_humidity": ds_eager["q"],
        }
        extra_ds = {
            "levels": [500.0, 1500.0, 3000.0],
            "orography_geopotential": ds_eager["orog"],
        }
    elif target == "height_above_sea":
        extra_da = {
            "levels": [1000.0, 3000.0, 5000.0],
            "temperature": ds_eager["t"],
            "orography_geopotential": ds_eager["orog"],
            "specific_humidity": ds_eager["q"],
        }
        extra_ds = {
            "levels": [1000.0, 3000.0, 5000.0],
            "orography_geopotential": ds_eager["orog"],
        }
    elif target == "flight_level":
        extra_da = {
            "levels": [50.0, 150.0, 250.0],
            "temperature": ds_eager["t"],
            "orography_geopotential": ds_eager["orog"],
        }
        extra_ds = {
            "levels": [50.0, 150.0, 250.0],
            "orography_geopotential": ds_eager["orog"],
        }
    elif target == "potential_temperature":
        extra_da = {
            "levels": [300.0, 320.0, 340.0],
            "temperature": ds_eager["t"],
            "specific_humidity": ds_eager["q"],
        }
        extra_ds = {"levels": [300.0, 320.0, 340.0]}
    elif target == "potential_vorticity":
        extra_da = {
            "levels": [1.5e-6, 2.0e-6],
            "potential_vorticity": ds_eager["pv"],
            "coriolis": ds_eager["coriolis"],
        }
        extra_ds = {
            "levels": [1.5e-6, 2.0e-6],
            "potential_vorticity": ds_eager["pv"],
            "coriolis": ds_eager["coriolis"],
        }
    elif target == "temperature":
        extra_da = {
            "levels": [240.0, 260.0, 273.15],
            "temperature": ds_eager["t"],
        }
        extra_ds = {"levels": [240.0, 260.0, 273.15]}
    elif target == "eta":
        extra_da = {"levels": [2, 4, 6]}
        extra_ds = {"levels": [2, 4, 6]}
    else:
        raise AssertionError(f"unexpected target {target}")

    # Swap eager aux DataArrays to lazy aux DataArrays for the lazy calls
    lazy_extra_da = {
        k: (ds_lazy[v.name] if isinstance(v, xr.DataArray) and v.name in ds_lazy else v)
        for k, v in extra_da.items()
    }
    lazy_extra_ds = {
        k: (ds_lazy[v.name] if isinstance(v, xr.DataArray) and v.name in ds_lazy else v)
        for k, v in extra_ds.items()
    }

    # 1. DataArray path
    eager_da = vertical_interpolate(
        ds_eager["t"],
        target=target,
        surface_pressure=ds_eager["sp"],
        **common_kwargs,
        **extra_da,
    )
    with _ComputeSpy() as spy:
        lazy_da = vertical_interpolate(
            ds_lazy["t"],
            target=target,
            surface_pressure=ds_lazy["sp"],
            **common_kwargs,
            **lazy_extra_da,
        )
        assert spy.tasks_executed == 0, f"{target} DataArray triggered eager compute!"
    assert lazy_da.chunks is not None
    assert lazy_da.dtype == eager_da.dtype
    assert lazy_da.dims == eager_da.dims
    assert lazy_da.attrs.get("vertical_backend") == "FULLPOS"
    assert "history" in lazy_da.attrs

    # Verify pickleability of the Dask graph for distributed workers
    pickled = pickle.dumps(lazy_da.data)
    unpickled = pickle.loads(pickled)

    rtol = 1e-5 if dtype == np.float32 else 1e-12
    atol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(lazy_da.compute().values, eager_da.values, rtol=rtol, atol=atol, equal_nan=True)
    np.testing.assert_allclose(unpickled.compute(), eager_da.values, rtol=rtol, atol=atol, equal_nan=True)

    # 2. Dataset path (including wind pair u, v and scalars t, q)
    ds_vars = ["t", "u", "v", "q"]
    eager_ds = vertical_interpolate(
        ds_eager,
        target=target,
        variables=ds_vars,
        surface_pressure=ds_eager["sp"],
        **common_kwargs,
        **extra_ds,
    )
    with _ComputeSpy() as spy:
        lazy_ds = vertical_interpolate(
            ds_lazy,
            target=target,
            variables=ds_vars,
            surface_pressure=ds_lazy["sp"],
            **common_kwargs,
            **lazy_extra_ds,
        )
        assert spy.tasks_executed == 0, f"{target} Dataset triggered eager compute!"
    for vname in ds_vars:
        assert lazy_ds[vname].chunks is not None
        assert lazy_ds[vname].dtype == eager_ds[vname].dtype
        assert lazy_ds[vname].dims == eager_ds[vname].dims

    computed_ds = lazy_ds.compute()
    for vname in ds_vars:
        np.testing.assert_allclose(
            computed_ds[vname].values,
            eager_ds[vname].values,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )


def test_reversed_hybrid_levels_and_identity_model_level_lazy_parity() -> None:
    pytest.importorskip("dask.array")
    ds_eager, src_ab, _ = _make_hybrid_state(dtype=np.float64, reversed_levels=True)
    ds_lazy = _chunk_dataset_misaligned(ds_eager)

    # Reversed hybrid levels to pressure
    eager_p = vertical_interpolate(
        ds_eager["t"],
        target="pressure",
        levels=[30_000.0, 50_000.0, 85_000.0],
        hybrid_coefficients=src_ab,
        surface_pressure=ds_eager["sp"],
    )
    with _ComputeSpy() as spy:
        lazy_p = vertical_interpolate(
            ds_lazy["t"],
            target="pressure",
            levels=[30_000.0, 50_000.0, 85_000.0],
            hybrid_coefficients=src_ab,
            surface_pressure=ds_lazy["sp"],
        )
        assert spy.tasks_executed == 0
    assert lazy_p.chunks is not None
    np.testing.assert_allclose(lazy_p.compute().values, eager_p.values, rtol=1e-12, atol=1e-12)

    # Identity model_level (CDCONF='M') stays lazy
    eager_id = vertical_interpolate(
        ds_eager,
        target="model_level",
        variables=["t", "u", "v"],
        hybrid_coefficients=src_ab,
        target_hybrid_coefficients=src_ab,
        surface_pressure=ds_eager["sp"],
    )
    with _ComputeSpy() as spy:
        lazy_id = vertical_interpolate(
            ds_lazy,
            target="model_level",
            variables=["t", "u", "v"],
            hybrid_coefficients=src_ab,
            target_hybrid_coefficients=src_ab,
            surface_pressure=ds_lazy["sp"],
        )
        assert spy.tasks_executed == 0
    for vname in ("t", "u", "v"):
        assert lazy_id[vname].chunks is not None
    comp_id = lazy_id.compute()
    for vname in ("t", "u", "v"):
        np.testing.assert_array_equal(comp_id[vname].values, eager_id[vname].values)


def test_wind_pair_evaluates_ppuv_once_per_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("dask.array")
    ds_eager, src_ab, _ = _make_hybrid_state(dtype=np.float64)
    # 2 time chunks x 2 lat chunks x 2 lon chunks = 8 spatial/temporal blocks
    ds_lazy = ds_eager[["u", "v", "sp"]].chunk(
        {"time": 2, "hybrid": 4, "latitude": 2, "longitude": 3}
    )

    calls = 0
    orig_block = _lazy_blocks._lazy_wind_pair_block

    def _counting_block(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_block(*args, **kwargs)

    monkeypatch.setattr(_lazy_blocks, "_lazy_wind_pair_block", _counting_block)

    eager_ds = vertical_interpolate(
        ds_eager[["u", "v", "sp"]],
        target="pressure",
        levels=[50_000.0, 85_000.0],
        variables=["u", "v"],
        hybrid_coefficients=src_ab,
        surface_pressure=ds_eager["sp"],
    )
    with _ComputeSpy() as spy:
        lazy_ds = vertical_interpolate(
            ds_lazy,
            target="pressure",
            levels=[50_000.0, 85_000.0],
            variables=["u", "v"],
            hybrid_coefficients=src_ab,
            surface_pressure=ds_lazy["sp"],
        )
        assert spy.tasks_executed == 0
    assert calls == 0
    assert lazy_ds["u"].chunks is not None
    assert lazy_ds["v"].chunks is not None

    computed = lazy_ds.compute()
    # Exactly 8 chunks (2 * 2 * 2), NOT 16!
    assert calls == 8
    np.testing.assert_allclose(computed["u"].values, eager_ds["u"].values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(computed["v"].values, eager_ds["v"].values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("height", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_diagnose_geopotential_lazy_dask_parity(height: bool, dtype: np.dtype) -> None:
    pytest.importorskip("dask.array")
    ds_eager, src_ab, _ = _make_hybrid_state(dtype=dtype)
    ds_lazy = _chunk_dataset_misaligned(ds_eager)
    tc = ThermodynamicConstants(g=9.81)

    eager = diagnose_geopotential(
        ds_eager["t"],
        levels=[30_000.0, 50_000.0, 85_000.0],
        hybrid_coefficients=src_ab,
        surface_pressure=ds_eager["sp"],
        orography_geopotential=ds_eager["orog"],
        specific_humidity=ds_eager["q"],
        height=height,
        constants=tc,
    )
    with _ComputeSpy() as spy:
        lazy = diagnose_geopotential(
            ds_lazy["t"],
            levels=[30_000.0, 50_000.0, 85_000.0],
            hybrid_coefficients=src_ab,
            surface_pressure=ds_lazy["sp"],
            orography_geopotential=ds_lazy["orog"],
            specific_humidity=ds_lazy["q"],
            height=height,
            constants=tc,
        )
        assert spy.tasks_executed == 0
    assert lazy.chunks is not None
    assert lazy.dtype == eager.dtype
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    atol = 1e-4 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(lazy.compute().values, eager.values, rtol=rtol, atol=atol)


@pytest.mark.parametrize("method", ["conservative", "conservative_ppm"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_conservative_remap_lazy_dask_parity(method: str, dtype: np.dtype) -> None:
    da = pytest.importorskip("dask.array")
    ds_eager, src_ab, tgt_ab = _make_hybrid_state(dtype=dtype)
    ds_lazy = _chunk_dataset_misaligned(ds_eager)
    p_levels = [25_000.0, 50_000.0, 85_000.0]
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    atol = 1e-5 if dtype == np.float32 else 1e-12

    # 1. vertical_interpolate(..., target="pressure", method=...) on DataArray & Dataset
    eager_da = vertical_interpolate(
        ds_eager["q"],
        target="pressure",
        method=method,
        levels=p_levels,
        hybrid_coefficients=src_ab,
        surface_pressure=ds_eager["sp"],
    )
    with _ComputeSpy() as spy:
        lazy_da = vertical_interpolate(
            ds_lazy["q"],
            target="pressure",
            method=method,
            levels=p_levels,
            hybrid_coefficients=src_ab,
            surface_pressure=ds_lazy["sp"],
        )
        assert spy.tasks_executed == 0
    assert lazy_da.chunks is not None
    assert lazy_da.dtype == eager_da.dtype
    assert lazy_da.dims == eager_da.dims
    np.testing.assert_allclose(lazy_da.compute().values, eager_da.values, rtol=rtol, atol=atol, equal_nan=True)

    eager_ds = vertical_interpolate(
        ds_eager,
        target="model_level",
        method=method,
        variables=["t", "q"],
        hybrid_coefficients=src_ab,
        target_hybrid_coefficients=tgt_ab,
        surface_pressure=ds_eager["sp"],
    )
    with _ComputeSpy() as spy:
        lazy_ds = vertical_interpolate(
            ds_lazy,
            target="model_level",
            method=method,
            variables=["t", "q"],
            hybrid_coefficients=src_ab,
            target_hybrid_coefficients=tgt_ab,
            surface_pressure=ds_lazy["sp"],
        )
        assert spy.tasks_executed == 0
    for vname in ("t", "q"):
        assert lazy_ds[vname].chunks is not None
    comp_ds = lazy_ds.compute()
    for vname in ("t", "q"):
        np.testing.assert_allclose(
            comp_ds[vname].values, eager_ds[vname].values, rtol=rtol, atol=atol, equal_nan=True
        )

    # 2. Raw dask.array.Array inputs with N-D Dask half-pressures
    ak, bk = src_ab
    sp_np = ds_eager["sp"].values
    p_src_np = (ak[None, :, None, None] + bk[None, :, None, None] * sp_np[:, None, :, :]).astype(dtype)
    p_tgt_np = np.array([10_000.0, 40_000.0, 70_000.0, 100_000.0], dtype=np.float64)
    vals_np = ds_eager["q"].values

    vals_d = da.from_array(vals_np, chunks=(2, 4, 2, 3))
    p_src_d = da.from_array(p_src_np, chunks=(1, 5, 4, 2))
    p_tgt_d = da.from_array(p_tgt_np, chunks=(2,))

    eager_arr = vertical_conservative_remap(
        vals_np,
        source_half_pressures=p_src_np,
        target_half_pressures=p_tgt_np,
        method=method,
        axis=1,
    )
    with _ComputeSpy() as spy:
        lazy_arr = vertical_conservative_remap(
            vals_d,
            source_half_pressures=p_src_d,
            target_half_pressures=p_tgt_d,
            method=method,
            axis=1,
        )
        assert spy.tasks_executed == 0
    assert hasattr(lazy_arr, "dask")
    assert lazy_arr.dtype == eager_arr.dtype
    assert lazy_arr.shape == eager_arr.shape
    np.testing.assert_allclose(lazy_arr.compute(), eager_arr, rtol=rtol, atol=atol, equal_nan=True)


def test_regridder_chained_with_vertical_interpolate_stays_lazy() -> None:
    da = pytest.importorskip("dask.array")
    rng = np.random.default_rng(99)
    n_time, n_lev, n_vals = 2, 6, 208  # O4 octahedral grid has 208 points
    s_src = np.linspace(0.0, 1.0, n_lev + 1, dtype=np.float64)
    ak = 20_000.0 * s_src * (1.0 - s_src)
    bk = s_src**2
    ak[0] = 500.0
    ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0

    t_np = (220.0 + 70.0 * np.linspace(0.0, 1.0, n_lev)[None, :, None] + rng.normal(size=(n_time, n_lev, n_vals))).astype(np.float64)
    sp_np = (101_000.0 + 1_000.0 * rng.normal(size=(n_time, n_vals))).astype(np.float64)

    t_eager = xr.DataArray(t_np, dims=("time", "hybrid", "values"), name="t")
    sp_eager = xr.DataArray(sp_np, dims=("time", "values"), name="sp")
    t_lazy = xr.DataArray(da.from_array(t_np, chunks=(1, 3, 104)), dims=("time", "hybrid", "values"), name="t")
    sp_lazy = xr.DataArray(da.from_array(sp_np, chunks=(1, 104)), dims=("time", "values"), name="sp")

    rg = Regridder("O4", "LL45.0", method="bilinear")
    levels = [30_000.0, 50_000.0, 85_000.0]

    # Eager pipeline
    t_h_eager = rg(t_eager)
    sp_h_eager = rg(sp_eager)
    out_eager = vertical_interpolate(
        t_h_eager,
        target="pressure",
        levels=levels,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp_h_eager,
    )

    # Chained lazy pipeline
    with _ComputeSpy() as spy:
        t_h_lazy = rg(t_lazy)
        sp_h_lazy = rg(sp_lazy)
        out_lazy = vertical_interpolate(
            t_h_lazy,
            target="pressure",
            levels=levels,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp_h_lazy,
        )
        assert spy.tasks_executed == 0, "Chained Regridder + vertical_interpolate triggered eager compute!"

    assert out_lazy.chunks is not None
    assert out_lazy.dims == out_eager.dims
    np.testing.assert_allclose(out_lazy.compute().values, out_eager.values, rtol=1e-12, atol=1e-12)


def test_eager_vertical_interpolation_keeps_dask_unimported() -> None:
    code = """
import builtins
import sys
import numpy as np
from fullpos import vertical_interpolate, vertical_conservative_remap

ak = np.array([0.0, 10000.0, 20000.0, 0.0], dtype=np.float64)
bk = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
t_np = np.array([[[220.0, 221.0], [250.0, 251.0], [285.0, 286.0]]], dtype=np.float64)
sp_np = np.array([[101000.0, 100500.0]], dtype=np.float64)

# 1. Pure NumPy eager path must never import dask or xarray.
out_c_np = vertical_conservative_remap(
    t_np,
    hybrid_coefficients=(ak, bk),
    surface_pressure=sp_np,
    target_levels=[40000.0, 80000.0],
    axis=1,
)
assert out_c_np.shape == (1, 2, 2)
assert np.all(np.isfinite(out_c_np))
dask_mods = [k for k in sys.modules if k.startswith("dask")]
assert "dask" not in sys.modules, f"dask was unexpectedly imported on NumPy path: {dask_mods}"
assert "xarray" not in sys.modules, "xarray was unexpectedly imported on NumPy path"

# 2. Eager xarray path: fullpos itself must never import dask.
# Note: xarray <= 2025.6 (latest for Python 3.10) probes `from dask.base import
# is_dask_collection` inside DataArray(..., coords=...) when dask is installed,
# whereas newer xarray checks `"dask" in sys.modules` first.
import xarray as xr

_baseline = xr.DataArray(np.zeros((1, 2)), dims=("a", "b"), coords={"a": np.array([0.0])})
del _baseline
xarray_probes_dask = "dask" in sys.modules

fullpos_dask_imports: list[tuple[str, str]] = []
_orig_import = builtins.__import__


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "dask" or name.startswith("dask."):
        caller = (globals or {}).get("__name__", "")
        if caller.startswith("fullpos"):
            fullpos_dask_imports.append((caller, name))
    return _orig_import(name, globals, locals, fromlist, level)


builtins.__import__ = _guarded_import
try:
    t = xr.DataArray(t_np, dims=("time", "hybrid", "values"), name="t")
    sp = xr.DataArray(sp_np, dims=("time", "values"), name="sp")

    out_p = vertical_interpolate(
        t,
        target="pressure",
        levels=[50000.0, 85000.0],
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
    )
    out_c = vertical_conservative_remap(
        t,
        hybrid_coefficients=(ak, bk),
        surface_pressure=sp,
        target_levels=[40000.0, 80000.0],
    )
finally:
    builtins.__import__ = _orig_import

assert out_p.shape == (1, 2, 2)
assert out_c.shape == (1, 2, 2)
assert np.all(np.isfinite(out_p.values))
assert np.all(np.isfinite(out_c.values))
assert not fullpos_dask_imports, f"fullpos unexpectedly imported dask on eager path: {fullpos_dask_imports}"
if not xarray_probes_dask:
    dask_mods = [k for k in sys.modules if k.startswith("dask")]
    assert "dask" not in sys.modules, f"dask was unexpectedly imported: {dask_mods}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_eager_xarray_paths_do_not_access_chunks_property() -> None:
    code = """
import sys
import numpy as np
import xarray as xr

def _forbid_chunks(_self):
    raise AssertionError("DataArray/Dataset.chunks must not be accessed on eager inputs")

xr.DataArray.chunks = property(_forbid_chunks)
xr.Dataset.chunks = property(_forbid_chunks)

from fullpos import column_integral, vertical_conservative_remap, vertical_interpolate
from fullpos._vertical._stream_dispatch import is_streaming_dataarray
from fullpos._xarray_compat import is_dask_xarray, lazy_chunks

ak = np.array([0.0, 10000.0, 20000.0, 0.0], dtype=np.float64)
bk = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
t = xr.DataArray(
    np.array([[[220.0, 221.0], [250.0, 251.0], [285.0, 286.0]]], dtype=np.float64),
    dims=("time", "hybrid", "values"),
    name="t",
)
sp = xr.DataArray(np.array([[101000.0, 100500.0]], dtype=np.float64), dims=("time", "values"), name="sp")
ds = xr.Dataset({"t": t, "sp": sp})

assert is_dask_xarray(t) is False
assert is_dask_xarray(ds) is False
assert is_streaming_dataarray(t) is False
assert lazy_chunks(t) is None
assert "dask" not in sys.modules

out_p = vertical_interpolate(t, target="pressure", levels=[50000.0, 85000.0], hybrid_coefficients=(ak, bk), surface_pressure=sp)
out_c = vertical_conservative_remap(t, hybrid_coefficients=(ak, bk), surface_pressure=sp, target_levels=[40000.0, 80000.0])
out_ci = column_integral(t, hybrid_coefficients=(ak, bk), surface_pressure=sp)
assert out_p.shape == (1, 2, 2)
assert out_c.shape == (1, 2, 2)
assert out_ci.shape == (1, 2)
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
