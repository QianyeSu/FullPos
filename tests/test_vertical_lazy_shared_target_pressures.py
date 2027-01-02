"""Tests for sharing one lazy Dask target-pressure array across dataset variables."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest
import xarray as xr

from fullpos import vertical_interpolate
from fullpos._vertical import _lazy_blocks
from fullpos._vertical._stream_dispatch import construct_dataset_nan_safe


def _build_synthetic_state(
    *,
    n_time: int = 4,
    n_lev: int = 8,
    n_lat: int = 4,
    n_lon: int = 6,
    mixed_dtypes: bool = False,
) -> tuple[
    xr.Dataset,
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    xr.DataArray,
]:
    """Build a multi-variable synthetic hybrid-level Dataset for lazy target-pressure tests."""
    rng = np.random.default_rng(2027)
    s_src = np.linspace(0.0, 1.0, n_lev + 1, dtype=np.float64)
    ak = 20_000.0 * s_src * (1.0 - s_src)
    bk = s_src**2
    ak[0] = 500.0
    ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0

    z_frac = np.linspace(0.0, 1.0, n_lev, dtype=np.float64)
    t_prof = 215.0 + 75.0 * z_frac
    q_prof = 1.0e-5 + 1.2e-2 * (z_frac**2)
    u_prof = 35.0 - 25.0 * z_frac
    v_prof = -10.0 + 18.0 * z_frac
    pv_prof = np.linspace(5.0e-6, 0.2e-6, n_lev, dtype=np.float64)
    o3_prof = 5.0e-6 * (1.0 - 0.7 * z_frac)
    clwc_prof = 1.0e-5 + 2.0e-4 * z_frac * (1.0 - z_frac)

    shape = (n_time, n_lev, n_lat, n_lon)
    f32 = np.float32 if mixed_dtypes else np.float64
    t_data = (t_prof[None, :, None, None] + 2.0 * rng.standard_normal(shape)).astype(
        f32
    )
    q_data = np.clip(
        q_prof[None, :, None, None] + 1.0e-4 * rng.standard_normal(shape), 1.0e-6, 0.05
    ).astype(f32)
    u_data = (u_prof[None, :, None, None] + 1.5 * rng.standard_normal(shape)).astype(
        f32
    )
    v_data = (v_prof[None, :, None, None] + 1.5 * rng.standard_normal(shape)).astype(
        f32
    )
    pv_data = (
        pv_prof[None, :, None, None] + 1.0e-8 * rng.standard_normal(shape)
    ).astype(np.float64)
    o3_data = np.clip(
        o3_prof[None, :, None, None] + 1.0e-7 * rng.standard_normal(shape), 1.0e-8, 1.0
    ).astype(np.float64)
    clwc_data = np.clip(
        clwc_prof[None, :, None, None] + 1.0e-5 * rng.standard_normal(shape), 0.0, 0.01
    ).astype(f32)

    sp_data = (
        101_000.0 + 1_500.0 * rng.standard_normal((n_time, n_lat, n_lon))
    ).astype(np.float64)
    target_sp_data = (
        99_500.0 + 1_200.0 * rng.standard_normal((n_time, n_lat, n_lon))
    ).astype(np.float64)
    orog_data = (2_000.0 + 500.0 * rng.standard_normal((n_time, n_lat, n_lon))).astype(
        np.float64
    )
    lats = np.linspace(-45.0, 45.0, n_lat, dtype=np.float64)
    lons = np.linspace(0.0, 300.0, n_lon, dtype=np.float64)
    corio_2d = (2.0 * 7.2921150e-5 * np.sin(np.deg2rad(lats)))[:, None] * np.ones(
        (1, n_lon)
    )
    corio_data = np.broadcast_to(corio_2d[None, :, :], (n_time, n_lat, n_lon)).copy()

    coords = {
        "time": np.arange(n_time, dtype=np.int32),
        "hybrid": np.arange(1, n_lev + 1, dtype=np.int32),
        "latitude": lats,
        "longitude": lons,
    }
    dims4 = ("time", "hybrid", "latitude", "longitude")
    dims3 = ("time", "latitude", "longitude")
    coords3 = {k: coords[k] for k in dims3}

    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                t_data, dims=dims4, coords=coords, attrs={"units": "K"}, name="t"
            ),
            "u": xr.DataArray(
                u_data, dims=dims4, coords=coords, attrs={"units": "m s-1"}, name="u"
            ),
            "v": xr.DataArray(
                v_data, dims=dims4, coords=coords, attrs={"units": "m s-1"}, name="v"
            ),
            "q": xr.DataArray(
                q_data, dims=dims4, coords=coords, attrs={"units": "kg kg-1"}, name="q"
            ),
            "pv": xr.DataArray(
                pv_data,
                dims=dims4,
                coords=coords,
                attrs={"units": "K m2 kg-1 s-1"},
                name="pv",
            ),
            "o3": xr.DataArray(
                o3_data,
                dims=dims4,
                coords=coords,
                attrs={"units": "kg kg-1"},
                name="o3",
            ),
            "clwc": xr.DataArray(
                clwc_data,
                dims=dims4,
                coords=coords,
                attrs={"units": "kg kg-1"},
                name="clwc",
            ),
            "sp": xr.DataArray(
                sp_data, dims=dims3, coords=coords3, attrs={"units": "Pa"}, name="sp"
            ),
            "orog": xr.DataArray(
                orog_data,
                dims=dims3,
                coords=coords3,
                attrs={"units": "m2 s-2"},
                name="orog",
            ),
            "coriolis": xr.DataArray(
                corio_data,
                dims=dims3,
                coords=coords3,
                attrs={"units": "s-1"},
                name="coriolis",
            ),
        },
        attrs={"source": "synthetic"},
    )
    target_sp = xr.DataArray(
        target_sp_data,
        dims=dims3,
        coords=coords3,
        attrs={"units": "Pa"},
        name="target_sp",
    )

    n_tgt = 5
    s_tgt = np.linspace(0.0, 1.0, n_tgt + 1, dtype=np.float64)
    tgt_ak = 18_000.0 * s_tgt * (1.0 - s_tgt)
    tgt_bk = s_tgt**2
    tgt_ak[0] = 500.0
    tgt_ak[-1] = 0.0
    tgt_bk[0] = 0.0
    tgt_bk[-1] = 1.0
    return ds, (ak, bk), (tgt_ak, tgt_bk), target_sp


def _target_kwargs(
    target: str,
    ds: xr.Dataset,
    src_ab: tuple[np.ndarray, np.ndarray],
    tgt_ab: tuple[np.ndarray, np.ndarray],
    target_sp: xr.DataArray,
    *,
    include_derived: bool = True,
) -> dict[str, Any]:
    """Return vertical_interpolate kwargs for each target kind."""
    base: dict[str, Any] = {"hybrid_coefficients": src_ab}
    base_vars = ["t", "u", "v", "q", "o3", "clwc"]
    if target == "eta":
        return {
            **base,
            "target": "eta",
            "levels": [2, 4, 6],
            "variables": base_vars,
        }
    if target == "model_level_column":
        vars_out = [*base_vars, "z", "gh", "r"] if include_derived else base_vars
        return {
            **base,
            "target": "model_level",
            "target_hybrid_coefficients": tgt_ab,
            "target_surface_pressure": target_sp,
            "orography_geopotential": ds["orog"],
            "variables": vars_out,
        }
    if target in {"height_above_sea", "height_above_orography"}:
        vars_out = [*base_vars, "z", "gh", "r"] if include_derived else base_vars
        return {
            **base,
            "target": target,
            "levels": [500.0, 1500.0, 3000.0],
            "orography_geopotential": ds["orog"],
            "variables": vars_out,
        }
    if target == "temperature":
        vars_out = [*base_vars, "z", "gh", "r"] if include_derived else base_vars
        return {
            **base,
            "target": "temperature",
            "levels": [240.0, 260.0, 275.0],
            "orography_geopotential": ds["orog"],
            "variables": vars_out,
        }
    if target == "potential_temperature":
        vars_out = [*base_vars, "z", "gh", "r"] if include_derived else base_vars
        return {
            **base,
            "target": "potential_temperature",
            "levels": [295.0, 315.0, 335.0],
            "orography_geopotential": ds["orog"],
            "variables": vars_out,
        }
    if target == "potential_vorticity":
        vars_out = [*base_vars, "z", "gh", "r"] if include_derived else base_vars
        return {
            **base,
            "target": "potential_vorticity",
            "levels": [1.5e-6, 2.5e-6, 3.5e-6],
            "orography_geopotential": ds["orog"],
            "coriolis": ds["coriolis"],
            "variables": vars_out,
        }
    raise ValueError(f"unknown target {target!r}")


@pytest.mark.parametrize(
    "target",
    [
        "eta",
        "model_level_column",
        "height_above_sea",
        "height_above_orography",
        "temperature",
        "potential_temperature",
        "potential_vorticity",
    ],
)
def test_shared_lazy_target_pressures_solves_once_per_chunk_and_matches_eager(
    target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 6 non-fixed target kinds solve target pressures once per spatial chunk across K chains."""
    pytest.importorskip("dask.array")
    ds_eager, src_ab, tgt_ab, target_sp_eager = _build_synthetic_state()
    chunk_spec = {"time": 2, "hybrid": 4, "latitude": 2, "longitude": 3}
    ds_lazy = ds_eager.chunk(chunk_spec)
    target_sp_lazy = target_sp_eager.chunk({"time": 2, "latitude": 2, "longitude": 3})

    eager_kw = _target_kwargs(target, ds_eager, src_ab, tgt_ab, target_sp_eager)
    lazy_kw = _target_kwargs(target, ds_lazy, src_ab, tgt_ab, target_sp_lazy)

    ref = vertical_interpolate(ds_eager, **eager_kw)

    lock = threading.Lock()
    tp_solve_calls = 0
    orig_compute_tp = _lazy_blocks._compute_block_target_pressures

    def _counting_compute_tp(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal tp_solve_calls
        with lock:
            tp_solve_calls += 1
        return orig_compute_tp(*args, **kwargs)

    monkeypatch.setattr(
        _lazy_blocks, "_compute_block_target_pressures", _counting_compute_tp
    )

    lazy_out = vertical_interpolate(ds_lazy, **lazy_kw)
    assert tp_solve_calls == 0

    computed = lazy_out.compute()
    expected_spatial_chunks = 2 * 2 * 2  # time=4/2, lat=4/2, lon=6/3
    assert tp_solve_calls == expected_spatial_chunks

    assert set(computed.data_vars) == set(ref.data_vars)
    for name in ref.data_vars:
        assert computed[name].dtype == ref[name].dtype
        np.testing.assert_allclose(
            computed[name].values,
            ref[name].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize(
    "target,aux_var_names",
    [
        ("height_above_sea", ("t", "q")),
        ("temperature", ("t",)),
        ("potential_temperature", ("t", "q")),
        ("potential_vorticity", ("pv",)),
    ],
)
def test_tracer_graph_depends_on_shared_tp_and_not_raw_3d_aux(
    target: str, aux_var_names: tuple[str, ...]
) -> None:
    """Scalar tracers depend on one shared target-pressure layer and have zero direct 3D aux edges."""
    pytest.importorskip("dask.array")
    ds_eager, src_ab, tgt_ab, target_sp_eager = _build_synthetic_state()
    ds_lazy = ds_eager.chunk({"time": 2, "hybrid": 8, "latitude": 2, "longitude": 3})
    target_sp_lazy = target_sp_eager.chunk({"time": 2, "latitude": 2, "longitude": 3})

    lazy_kw = _target_kwargs(
        target, ds_lazy, src_ab, tgt_ab, target_sp_lazy, include_derived=False
    )
    lazy_out = vertical_interpolate(ds_lazy, **lazy_kw)

    aux_layer_names = {ds_lazy[v].data.name for v in aux_var_names}
    o3_graph = lazy_out["o3"].data.dask
    clwc_graph = lazy_out["clwc"].data.dask

    o3_layer = lazy_out["o3"].data.name
    clwc_layer = lazy_out["clwc"].data.name

    o3_direct_deps = set(o3_graph.dependencies[o3_layer])
    clwc_direct_deps = set(clwc_graph.dependencies[clwc_layer])

    o3_tp_deps = {
        dep for dep in o3_direct_deps if "_lazy_target_pressures_block" in dep
    }
    clwc_tp_deps = {
        dep for dep in clwc_direct_deps if "_lazy_target_pressures_block" in dep
    }
    assert len(o3_tp_deps) == 1
    assert o3_tp_deps == clwc_tp_deps

    assert o3_direct_deps.isdisjoint(aux_layer_names)
    assert clwc_direct_deps.isdisjoint(aux_layer_names)

    # Also verify low-level task keys in o3's output layer never reference raw 3D aux keys
    o3_layer_dict = dict(o3_graph.layers[o3_layer])
    shared_tp_name = next(iter(o3_tp_deps))
    assert len(o3_layer_dict) == 8
    for task in o3_layer_dict.values():
        if hasattr(task, "dependencies"):
            dep_names = {
                k[0] if isinstance(k, tuple) else str(k) for k in task.dependencies
            }
        else:
            dep_names = set()
            stack: list[Any] = [task]
            while stack:
                item = stack.pop()
                if isinstance(item, tuple) and item and isinstance(item[0], str):
                    dep_names.add(item[0])
                if isinstance(item, (tuple, list)):
                    stack.extend(item)
        assert shared_tp_name in dep_names
        assert dep_names.isdisjoint(aux_layer_names)


@pytest.mark.parametrize("target", ["height_above_sea", "eta"])
def test_partial_variable_compute_evaluates_only_tp_and_selected_variable(
    target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Computing ds['o3'].compute() evaluates only target_pressures and o3, leaving others uncomputed."""
    pytest.importorskip("dask.array")
    ds_eager, src_ab, tgt_ab, target_sp_eager = _build_synthetic_state()
    ds_lazy = ds_eager.chunk({"time": 2, "hybrid": 4, "latitude": 2, "longitude": 3})
    target_sp_lazy = target_sp_eager.chunk({"time": 2, "latitude": 2, "longitude": 3})

    lazy_kw = _target_kwargs(target, ds_lazy, src_ab, tgt_ab, target_sp_lazy)
    ref = vertical_interpolate(ds_eager, **lazy_kw)

    lock = threading.Lock()
    counts = {"tp": 0, "scalar": 0, "wind": 0, "geop": 0}
    orig_tp = _lazy_blocks._lazy_target_pressures_block
    orig_scalar = _lazy_blocks._lazy_scalar_block
    orig_wind = _lazy_blocks._lazy_wind_pair_block
    orig_geop = _lazy_blocks._lazy_geopotential_block

    def _spy_tp(*args: Any, **kwargs: Any) -> np.ndarray:
        with lock:
            counts["tp"] += 1
        return orig_tp(*args, **kwargs)

    def _spy_scalar(*args: Any, **kwargs: Any) -> np.ndarray:
        with lock:
            counts["scalar"] += 1
        return orig_scalar(*args, **kwargs)

    def _spy_wind(*args: Any, **kwargs: Any) -> np.ndarray:
        with lock:
            counts["wind"] += 1
        return orig_wind(*args, **kwargs)

    def _spy_geop(*args: Any, **kwargs: Any) -> np.ndarray:
        with lock:
            counts["geop"] += 1
        return orig_geop(*args, **kwargs)

    monkeypatch.setattr(_lazy_blocks, "_lazy_target_pressures_block", _spy_tp)
    monkeypatch.setattr(_lazy_blocks, "_lazy_scalar_block", _spy_scalar)
    monkeypatch.setattr(_lazy_blocks, "_lazy_wind_pair_block", _spy_wind)
    monkeypatch.setattr(_lazy_blocks, "_lazy_geopotential_block", _spy_geop)

    lazy_out = vertical_interpolate(ds_lazy, **lazy_kw)
    o3_res = lazy_out["o3"].compute()

    expected_chunks = 8
    assert counts["tp"] == expected_chunks
    assert counts["scalar"] == expected_chunks
    assert counts["wind"] == 0
    assert counts["geop"] == 0
    np.testing.assert_allclose(
        o3_res.values, ref["o3"].values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_mixed_float32_float64_parity_and_geopotential_single_flatten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed f32/f64 datasets preserve per-variable dtypes and avoid double flatten in geopotential."""
    pytest.importorskip("dask.array")
    ds_eager, src_ab, tgt_ab, target_sp_eager = _build_synthetic_state(
        mixed_dtypes=True
    )
    ds_lazy = ds_eager.chunk({"time": 2, "hybrid": 4, "latitude": 2, "longitude": 3})
    target_sp_lazy = target_sp_eager.chunk({"time": 2, "latitude": 2, "longitude": 3})

    eager_kw = _target_kwargs(
        "height_above_sea", ds_eager, src_ab, tgt_ab, target_sp_eager
    )
    lazy_kw = _target_kwargs(
        "height_above_sea", ds_lazy, src_ab, tgt_ab, target_sp_lazy
    )

    ref = vertical_interpolate(ds_eager, **eager_kw)

    lock = threading.Lock()
    geop_tp_calls = 0
    orig_geop = _lazy_blocks._lazy_geopotential_block

    def _spy_geop(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal geop_tp_calls
        assert kwargs.get("has_precomputed_tp") is True
        with lock:
            geop_tp_calls += 1
        return orig_geop(*args, **kwargs)

    monkeypatch.setattr(_lazy_blocks, "_lazy_geopotential_block", _spy_geop)

    lazy_out = vertical_interpolate(ds_lazy, **lazy_kw)
    computed = lazy_out.compute()

    assert geop_tp_calls == 16  # 8 chunks for z + 8 chunks for gh
    assert computed["t"].dtype == np.float32
    assert computed["u"].dtype == np.float32
    assert computed["v"].dtype == np.float32
    assert computed["clwc"].dtype == np.float32
    assert computed["o3"].dtype == np.float64
    for name in ref.data_vars:
        assert computed[name].dtype == ref[name].dtype
        np.testing.assert_allclose(
            computed[name].values,
            ref[name].values,
            rtol=1e-11 if ref[name].dtype == np.float64 else 1e-6,
            atol=1e-12 if ref[name].dtype == np.float64 else 1e-6,
            equal_nan=True,
        )


def test_single_variable_fixed_and_model_level_hybrid_skip_extra_tp_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-variable lazy inputs, fixed pressure, and model_level_hybrid stay on direct path."""
    pytest.importorskip("dask.array")
    ds_eager, src_ab, tgt_ab, _ = _build_synthetic_state()
    ds_lazy = ds_eager.chunk({"time": 2, "hybrid": 4, "latitude": 2, "longitude": 3})

    tp_block_calls = 0
    orig_tp = _lazy_blocks._lazy_target_pressures_block

    def _forbid_tp(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal tp_block_calls
        tp_block_calls += 1
        return orig_tp(*args, **kwargs)

    monkeypatch.setattr(_lazy_blocks, "_lazy_target_pressures_block", _forbid_tp)

    # 1. Single-variable DataArray on eta
    da_out = vertical_interpolate(
        ds_lazy["o3"],
        target="eta",
        levels=[2, 4, 6],
        hybrid_coefficients=src_ab,
        surface_pressure=ds_lazy["sp"],
    ).compute()
    assert da_out.shape == (4, 3, 4, 6)

    # 2. Single-variable Dataset on height_above_sea
    ds_single = vertical_interpolate(
        ds_lazy,
        target="height_above_sea",
        levels=[500.0, 1500.0],
        hybrid_coefficients=src_ab,
        orography_geopotential=ds_lazy["orog"],
        variables=["o3"],
    ).compute()
    assert list(ds_single.data_vars) == ["o3"]

    # 3. Fixed pressure multi-variable Dataset
    ds_fixed = vertical_interpolate(
        ds_lazy,
        target="pressure",
        levels=[30_000.0, 50_000.0, 85_000.0],
        hybrid_coefficients=src_ab,
        variables=["t", "u", "v", "o3"],
    ).compute()
    assert set(ds_fixed.data_vars) == {"t", "u", "v", "o3"}

    # 4. model_level_hybrid (no target_surface_pressure) multi-variable Dataset
    ds_ml = vertical_interpolate(
        ds_lazy,
        target="model_level",
        target_hybrid_coefficients=tgt_ab,
        hybrid_coefficients=src_ab,
        variables=["t", "u", "v", "o3"],
    ).compute()
    assert set(ds_ml.data_vars) == {"t", "u", "v", "o3"}

    assert tp_block_calls == 0


def test_heterogeneous_chunks_empty_chunks_and_unknown_chunks() -> None:
    """Heterogeneous chunks reuse matching grids; empty and unknown (nan) chunks fall back cleanly."""
    da = pytest.importorskip("dask.array")
    ds_eager, src_ab, tgt_ab, target_sp_eager = _build_synthetic_state()

    # 1. Heterogeneous spatial chunking across variables
    ds_het = ds_eager.chunk({"time": 2, "hybrid": 4, "latitude": 2, "longitude": 3})
    ds_het["t"] = ds_eager["t"].chunk(
        {"time": 4, "hybrid": 4, "latitude": 2, "longitude": 3}
    )
    ds_het["q"] = ds_eager["q"].chunk(
        {"time": 4, "hybrid": 4, "latitude": 2, "longitude": 3}
    )
    ref_het = vertical_interpolate(
        ds_eager,
        target="temperature",
        levels=[240.0, 260.0],
        hybrid_coefficients=src_ab,
        variables=["t", "q", "o3", "clwc"],
    )
    out_het = vertical_interpolate(
        ds_het,
        target="temperature",
        levels=[240.0, 260.0],
        hybrid_coefficients=src_ab,
        variables=["t", "q", "o3", "clwc"],
    )
    # o3 and clwc share grid A; t and q share grid B
    o3_tp = {
        d
        for d in out_het["o3"].data.dask.dependencies[out_het["o3"].data.name]
        if "_lazy_target_pressures_block" in d
    }
    clwc_tp = {
        d
        for d in out_het["clwc"].data.dask.dependencies[out_het["clwc"].data.name]
        if "_lazy_target_pressures_block" in d
    }
    t_tp = {
        d
        for d in out_het["t"].data.dask.dependencies[out_het["t"].data.name]
        if "_lazy_target_pressures_block" in d
    }
    q_tp = {
        d
        for d in out_het["q"].data.dask.dependencies[out_het["q"].data.name]
        if "_lazy_target_pressures_block" in d
    }
    assert o3_tp == clwc_tp and len(o3_tp) == 1
    assert t_tp == q_tp and len(t_tp) == 1
    assert o3_tp != t_tp

    comp_het = out_het.compute()
    for name in ("t", "q", "o3", "clwc"):
        np.testing.assert_allclose(
            comp_het[name].values,
            ref_het[name].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # 2. Empty chunks (0-length time axis)
    ds_empty_eager = ds_eager.isel(time=slice(0, 0))
    ds_empty_lazy = ds_empty_eager.chunk(
        {"time": 1, "hybrid": 8, "latitude": 2, "longitude": 3}
    )
    out_empty = vertical_interpolate(
        ds_empty_lazy,
        target="eta",
        levels=[2, 4],
        hybrid_coefficients=src_ab,
        variables=["t", "o3", "clwc"],
    ).compute()
    for name in ("t", "o3", "clwc"):
        assert out_empty[name].shape == (0, 2, 4, 6)

    # 3. Unknown (nan) non-vertical chunks fall back cleanly without invalid rechunk errors
    mask_t = da.from_array(np.array([True, True, True, True]), chunks=(2,))
    idx_unknown = da.nonzero(mask_t)[0]  # shape (nan,)
    ds_nan_vars: dict[str, xr.DataArray] = {}
    for name in ("t", "o3", "clwc"):
        raw = da.from_array(ds_eager[name].values, chunks=(2, 8, 2, 3))[idx_unknown]
        ds_nan_vars[name] = xr.DataArray(
            raw, dims=ds_eager[name].dims, attrs=ds_eager[name].attrs, name=name
        )
    sp_nan = da.from_array(ds_eager["sp"].values, chunks=(2, 2, 3))[idx_unknown]
    ds_nan_vars["sp"] = xr.DataArray(
        sp_nan, dims=ds_eager["sp"].dims, attrs=ds_eager["sp"].attrs, name="sp"
    )
    ds_nan = construct_dataset_nan_safe(xr, ds_nan_vars)
    out_nan = vertical_interpolate(
        ds_nan,
        target="eta",
        levels=[2, 4],
        hybrid_coefficients=src_ab,
        variables=["t", "o3", "clwc"],
    )
    ref_eta = vertical_interpolate(
        ds_eager,
        target="eta",
        levels=[2, 4],
        hybrid_coefficients=src_ab,
        variables=["t", "o3", "clwc"],
    )
    for name in ("t", "o3", "clwc"):
        np.testing.assert_allclose(
            out_nan[name].data.compute(),
            ref_eta[name].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize(
    "dims_order",
    [
        ("hybrid", "time", "latitude", "longitude"),
        ("time", "hybrid", "latitude", "longitude"),
        ("time", "latitude", "hybrid", "longitude"),
        ("time", "latitude", "longitude", "hybrid"),
    ],
)
def test_shared_lazy_target_pressures_non_zero_v_axis_positions(
    dims_order: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared lazy target pressures work identically across all vertical axis positions."""
    pytest.importorskip("dask.array")
    ds_eager, src_ab, _, _ = _build_synthetic_state()
    ds_transposed = ds_eager.transpose(*dims_order, missing_dims="ignore")
    ds_lazy = ds_transposed.chunk(
        {"time": 2, "hybrid": 4, "latitude": 2, "longitude": 3}
    )

    ref = vertical_interpolate(
        ds_transposed,
        target="potential_temperature",
        levels=[295.0, 315.0],
        hybrid_coefficients=src_ab,
        variables=["t", "o3", "clwc"],
    )

    lock = threading.Lock()
    tp_calls = 0
    orig_compute_tp = _lazy_blocks._compute_block_target_pressures

    def _counting_tp(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal tp_calls
        with lock:
            tp_calls += 1
        return orig_compute_tp(*args, **kwargs)

    monkeypatch.setattr(_lazy_blocks, "_compute_block_target_pressures", _counting_tp)

    out = vertical_interpolate(
        ds_lazy,
        target="potential_temperature",
        levels=[295.0, 315.0],
        hybrid_coefficients=src_ab,
        variables=["t", "o3", "clwc"],
    ).compute()

    assert tp_calls == 8
    for name in ("t", "o3", "clwc"):
        assert out[name].dims == ref[name].dims
        np.testing.assert_allclose(
            out[name].values,
            ref[name].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )


def test_shared_lazy_target_pressures_does_not_alias_transposed_square_dims() -> None:
    """Square variables with transposed horizontal dims must not share raw target pressures."""
    pytest.importorskip("dask.array")
    nlev, nlat, nlon = 8, 4, 4
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ak = 18_000.0 * eta * (1.0 - eta)
    bk = eta**2
    ak[0] = ak[-1] = 0.0
    bk[0] = 0.0
    bk[-1] = 1.0
    src_ab = (ak, bk)

    rng = np.random.default_rng(4217)
    eta_f = 0.5 * (eta[:-1] + eta[1:])
    t_vals = (210.0 + 90.0 * eta_f[:, None, None]) + rng.normal(
        0.0, 1.5, (nlev, nlat, nlon)
    )
    o3_vals = 1e-6 * (1.0 + eta_f[:, None, None]) + 1e-7 * rng.random(
        (nlev, nlat, nlon)
    )
    # Deliberately asymmetric surface pressure so transposed (lat, lon) != (lon, lat).
    sp_vals = (
        98_000.0
        + np.linspace(-3_000.0, 3_000.0, nlat)[:, None]
        + np.linspace(-500.0, 500.0, nlon)[None, :]
    )
    coords = {
        "hybrid": np.arange(nlev),
        "latitude": np.linspace(60.0, -60.0, nlat),
        "longitude": np.linspace(0.0, 270.0, nlon),
    }
    ds_eager = xr.Dataset(
        {
            "t": (("hybrid", "latitude", "longitude"), t_vals),
            "o3": (("hybrid", "latitude", "longitude"), o3_vals),
            "o3_T": (
                ("hybrid", "longitude", "latitude"),
                o3_vals.transpose(0, 2, 1).copy(),
            ),
            "sp": (("latitude", "longitude"), sp_vals),
        },
        coords=coords,
    )
    ds_lazy = ds_eager.chunk({"hybrid": 8, "latitude": 2, "longitude": 2})

    ref = vertical_interpolate(
        ds_eager,
        target="potential_temperature",
        levels=[280.0, 300.0],
        hybrid_coefficients=src_ab,
        variables=["t", "o3", "o3_T"],
    )
    out = vertical_interpolate(
        ds_lazy,
        target="potential_temperature",
        levels=[280.0, 300.0],
        hybrid_coefficients=src_ab,
        variables=["t", "o3", "o3_T"],
    ).compute()

    # Verify raw (untransposed) arrays differ, while transposing o3_T matches o3.
    assert not np.allclose(ref["o3"].values, ref["o3_T"].values)
    np.testing.assert_allclose(
        out["o3_T"].transpose(*out["o3"].dims).values,
        out["o3"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    for name in ("t", "o3", "o3_T"):
        assert out[name].dims == ref[name].dims
        np.testing.assert_allclose(
            out[name].values,
            ref[name].values,
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )
