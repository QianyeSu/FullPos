"""Tests for Issue #101 horizontal streaming, ResourceBudget wiring, and Dask laziness."""

from __future__ import annotations

import importlib.util
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from fullpos import _resource_budget as rb_mod
from fullpos._resource_budget import resource_budget
from fullpos.grids import UnstructuredGrid
from fullpos.interpolation import (
    api as interp_api,
    conservative as cons_mod,
    gridbox_stats as gbs_mod,
    horizontal as horiz_mod,
    regridder as reg_mod,
    unstructured as unst_mod,
    vector as vec_mod,
)
from fullpos.interpolation.regridder import DEFAULT_CHUNK_SIZE, Regridder

_HAS_DASK = importlib.util.find_spec("dask") is not None


def _has_native_backend() -> bool:
    try:
        import fullpos._fullpos_rs as rs  # noqa: F401
    except Exception:
        return False
    return hasattr(rs, "csr_apply_batch")


def _toy_unstructured_pair(
    n_src: int, n_tgt: int
) -> tuple[UnstructuredGrid, UnstructuredGrid]:
    src = UnstructuredGrid(
        lats=np.linspace(-10.0, 10.0, n_src),
        lons=np.linspace(0.0, 20.0, n_src),
    )
    tgt = UnstructuredGrid(
        lats=np.linspace(-5.0, 5.0, n_tgt),
        lons=np.linspace(2.0, 18.0, n_tgt),
    )
    return src, tgt


def test_horizontal_default_chunk_size_is_auto_and_constant_preserved() -> None:
    assert DEFAULT_CHUNK_SIZE == 64
    funcs = [
        interp_api.regrid,
        interp_api.regrid_values,
        interp_api.spectral_regrid,
        interp_api.spectral_regrid_values,
        vec_mod.regrid_vector,
        vec_mod.vector_interpolate,
        vec_mod.uv_to_cartesian_3d,
        vec_mod.cartesian_3d_to_uv,
        horiz_mod.horizontal_interpolate,
        cons_mod.conservative_interpolate,
        cons_mod.mass_weighted_conservative_interpolate,
        cons_mod.caas_filter,
        cons_mod.healpix_reorder,
        cons_mod.healpix_interpolate,
        gbs_mod.gridbox_statistics,
        unst_mod.knn_interpolate,
        unst_mod.restructure_interpolate,
        unst_mod.voronoi_interpolate,
        unst_mod.fe_interpolate,
        unst_mod.dispatch_unstructured_method,
    ]
    for fn in funcs:
        sig = inspect.signature(fn)
        assert "chunk_size" in sig.parameters, f"{fn.__name__} missing chunk_size"
        assert sig.parameters["chunk_size"].default == "auto", (
            f"{fn.__name__}.chunk_size default={sig.parameters['chunk_size'].default!r}"
        )


@pytest.mark.parametrize("bad_chunk_size", [0, -1, True, "bad"])
def test_invalid_chunk_size_rejected_eagerly(bad_chunk_size) -> None:
    arr = np.ones((1, 4), dtype=np.float64)
    src_lats = np.array([0.0, 1.0, -1.0, 0.5])
    src_lons = np.array([0.0, 1.0, 2.0, 3.0])
    tgt_lats = np.array([0.0, 0.5])
    tgt_lons = np.array([0.5, 1.5])

    with pytest.raises((TypeError, ValueError)):
        interp_api.regrid_values(
            arr, source_grid="O16", target_grid="O24", chunk_size=bad_chunk_size
        )
    with pytest.raises((TypeError, ValueError)):
        vec_mod.uv_to_cartesian_3d(
            arr, arr, src_lats, src_lons, chunk_size=bad_chunk_size
        )
    with pytest.raises((TypeError, ValueError)):
        vec_mod.cartesian_3d_to_uv(
            arr, arr, arr, src_lats, src_lons, chunk_size=bad_chunk_size
        )
    with pytest.raises((TypeError, ValueError)):
        cons_mod.caas_filter(arr, weights=np.ones(4), chunk_size=bad_chunk_size)
    with pytest.raises((TypeError, ValueError)):
        gbs_mod.gridbox_statistics(
            arr, source_grid="O16", target_grid="O24", chunk_size=bad_chunk_size
        )
    with pytest.raises((TypeError, ValueError)):
        unst_mod.knn_interpolate(
            arr,
            source_lats=src_lats,
            source_lons=src_lons,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            chunk_size=bad_chunk_size,
        )


def test_regrid_csr_numpy_zero_slowdown_and_budget_slabbing(monkeypatch) -> None:
    n_src, n_tgt = 8, 6
    calls: list[tuple[int, int]] = []

    def _fake_load(name: str):
        if name == "csr_apply_batch":

            def _apply(
                values,
                row_ptr,
                col_idx,
                weights,
                n_src_arg,
                src_mask=None,
                missing_mode=None,
            ):
                v2d = np.atleast_2d(values)
                calls.append(v2d.shape)
                res = np.empty((v2d.shape[0], n_tgt), dtype=values.dtype)
                for row_i in range(n_tgt):
                    res[:, row_i] = v2d[:, row_i % n_src] * 2.0
                return res[0] if np.ndim(values) == 1 else res

            return _apply
        if name == "csr_apply_batch_into":

            def _apply_into(
                values,
                row_ptr,
                col_idx,
                weights,
                n_src_arg,
                out,
                src_mask=None,
                missing_mode=None,
            ):
                v2d = np.atleast_2d(values)
                calls.append(v2d.shape)
                for row_i in range(n_tgt):
                    out[:, row_i] = v2d[:, row_i % n_src] * 2.0

            return _apply_into
        raise KeyError(name)

    monkeypatch.setattr(reg_mod, "_load_rs_fn", _fake_load)

    src_grid, tgt_grid = _toy_unstructured_pair(n_src, n_tgt)
    row_ptr = np.arange(n_tgt + 1, dtype=np.int32)
    col_idx = np.arange(n_tgt, dtype=np.int32) % n_src
    weights = np.ones(n_tgt, dtype=np.float64)
    rg = object.__new__(Regridder)
    rg.source_grid = src_grid
    rg.target_grid = tgt_grid
    rg.method = "linear"
    rg.missing_policy = "error"
    rg.missing_value = None
    rg.chunk_size = "auto"
    rg.ntrunc = None
    rg.polar_mode = "legacy"
    rg.nonlinear = None
    rg.method_kwargs = {}
    rg._fpw = SimpleNamespace(
        n_src=n_src,
        is_stencil_monotonic=False,
        row_ptr=row_ptr,
        col_idx=col_idx,
        weights=weights,
    )
    rg.to_csr_buffers = lambda: (row_ptr, col_idx, weights, "unstructured")

    data = np.arange(12 * n_src, dtype=np.float64).reshape((12, n_src))

    # 1. Default contiguous "auto" with no budget: single monolithic call
    calls.clear()
    out_auto = rg._regrid_csr(data, axis=-1, chunk_size="auto")
    assert calls == [(12, n_src)]
    np.testing.assert_allclose(out_auto, data[:, :n_tgt] * 2.0)

    # 2. Explicit int chunk_size slabs strictly into chunks <= 5
    calls.clear()
    out_cs5 = rg._regrid_csr(data, axis=-1, chunk_size=5)
    assert [c[0] for c in calls] == [5, 5, 2]
    np.testing.assert_allclose(out_cs5, out_auto)

    # 3. Tight active ResourceBudget forces slabbing under chunk_size="auto"
    calls.clear()
    with resource_budget(max_mem="256B", slab_min_levels=1, slab_max_levels=3):
        out_budget = rg._regrid_csr(data, axis=-1, chunk_size="auto")
    assert all(c[0] <= 3 for c in calls) and len(calls) > 1
    np.testing.assert_allclose(out_budget, out_auto)


def test_apply_vector_numpy_zero_slowdown_and_slabbing(monkeypatch) -> None:
    n_src, n_tgt = 8, 6
    calls: list[int] = []

    def _fake_load_vec(name: str):
        assert name == "apply_weights_csr_vector"

        def _csr_vec(
            u_flat,
            v_flat,
            row_ptr,
            col_idx,
            weights,
            n_src_arg,
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            **kwargs,
        ):
            u_in = np.atleast_2d(u_flat)
            calls.append(int(u_in.shape[0]))
            u_out = u_in[:, :n_tgt] + 1.0
            v_out = np.atleast_2d(v_flat)[:, :n_tgt] - 1.0
            if np.ndim(u_flat) == 1:
                return u_out[0], v_out[0]
            return u_out, v_out

        return _csr_vec

    monkeypatch.setattr(vec_mod, "_load_vector_fn", _fake_load_vec)

    src_grid, tgt_grid = _toy_unstructured_pair(n_src, n_tgt)
    rg = object.__new__(Regridder)
    rg.source_grid = src_grid
    rg.target_grid = tgt_grid
    rg.method = "bilinear"
    rg.missing_policy = "error"
    rg.missing_value = None
    rg.chunk_size = "auto"
    rg.ntrunc = None
    rg.polar_mode = "legacy"
    rg.nonlinear = None
    rg.method_kwargs = {}
    rg._fpw = None
    rg._is_csr_vector_supported = lambda: True
    rg._effective_csr_missing_mode = lambda: 0
    rg._prepare_vector_mask_arg = lambda *a, **kw: None
    rg._get_vector_latlon_rad = lambda: (
        np.zeros(n_src),
        np.zeros(n_src),
        np.zeros(n_tgt),
        np.zeros(n_tgt),
    )
    rg._get_vector_rot_cos_sin = lambda *a, **kw: (None, None, None, None)
    rg.to_csr_buffers = lambda: (
        np.arange(n_tgt + 1, dtype=np.int32),
        np.arange(n_tgt, dtype=np.int32) % n_src,
        np.ones(n_tgt, dtype=np.float64),
        "unstructured",
    )

    u = np.arange(10 * n_src, dtype=np.float64).reshape((10, n_src))
    v = -u.copy()

    calls.clear()
    u_auto, v_auto = rg._apply_vector_eager(u, v, axis=-1, chunk_size="auto")
    assert calls == [10]

    calls.clear()
    u_cs4, v_cs4 = rg._apply_vector_eager(u, v, axis=-1, chunk_size=4)
    assert calls == [4, 4, 2]
    np.testing.assert_allclose(u_cs4, u_auto)
    np.testing.assert_allclose(v_cs4, v_auto)

    calls.clear()
    with resource_budget(max_mem="256B", slab_min_levels=1, slab_max_levels=3):
        u_bdg, v_bdg = rg._apply_vector_eager(u, v, axis=-1, chunk_size="auto")
    assert all(c <= 3 for c in calls) and len(calls) > 1
    np.testing.assert_allclose(u_bdg, u_auto)
    np.testing.assert_allclose(v_bdg, v_auto)


def test_regrid_and_regrid_vector_forward_streaming_args(monkeypatch) -> None:
    captured_cons: dict[str, object] = {}
    captured_unst: dict[str, object] = {}
    captured_vec: dict[str, object] = {}

    monkeypatch.setattr(rb_mod, "_set_rust_scoped_threads", lambda n: None)

    def _fake_cons(*args, **kwargs):
        captured_cons.update(kwargs)
        return np.zeros((2, 4))

    def _fake_unst(*args, **kwargs):
        captured_unst.update(kwargs)
        return np.zeros((2, 4))

    monkeypatch.setattr(interp_api, "conservative_interpolate", _fake_cons)
    monkeypatch.setattr(interp_api, "dispatch_unstructured_method", _fake_unst)

    arr = np.ones((4, 8), dtype=np.float64)
    interp_api.regrid_values(
        arr,
        source_grid="O16",
        target_grid="O24",
        method="conservative",
        chunk_size=3,
        num_threads=2,
    )
    assert captured_cons["chunk_size"] == 3
    assert captured_cons["num_threads"] == 2

    interp_api.regrid_values(
        arr,
        source_grid="O16",
        target_grid="O24",
        method="knn",
        chunk_size=5,
        num_threads=3,
        source_lats=np.zeros(8),
        source_lons=np.zeros(8),
    )
    assert captured_unst["chunk_size"] == 5
    assert captured_unst["num_threads"] == 3

    class _FakeRegridder:
        def __init__(self, *args, **kwargs):
            captured_vec["init"] = kwargs

        def apply_vector(self, *args, **kwargs):
            captured_vec["apply"] = kwargs
            return (np.zeros((2, 4)), np.zeros((2, 4)))

    monkeypatch.setattr(reg_mod, "Regridder", _FakeRegridder)
    vec_mod.regrid_vector(
        arr,
        arr,
        source_grid="O16",
        target_grid="O24",
        chunk_size=4,
        chunks={"time": 2},
        num_threads=2,
    )
    assert captured_vec["init"]["chunk_size"] == 4
    assert captured_vec["apply"]["chunk_size"] == 4
    assert captured_vec["apply"]["chunks"] == {"time": 2}
    assert captured_vec["apply"]["num_threads"] == 2


def test_gridbox_statistics_caas_and_knn_slabbing_with_mock_native(monkeypatch) -> None:
    gbs_calls: list[int] = []
    caas_calls: list[int] = []
    knn_calls: list[int] = []

    def _fake_cons_native(name: str):
        if name == "caas_filter_batch":

            def _caas(values, **kwargs):
                caas_calls.append(int(np.atleast_2d(values).shape[0]))
                return values * 1.0

            return _caas
        raise KeyError(name)

    def _fake_gbs_native(name: str):
        if name == "gridbox_statistics_batch":

            def _gbs(values, src_spec, tgt_spec, **kwargs):
                v2d = np.atleast_2d(values)
                gbs_calls.append(int(v2d.shape[0]))
                return v2d[:, :2] * 3.0

            return _gbs
        raise KeyError(name)

    def _fake_unst_native(name: str):
        if name == "knn_interpolate_batch":

            def _knn(values, *args, **kwargs):
                knn_calls.append(int(np.atleast_2d(values).shape[0]))
                return np.atleast_2d(values)[:, :3] + 5.0

            return _knn
        raise KeyError(name)

    monkeypatch.setattr(cons_mod, "_load_native_fn", _fake_cons_native)
    monkeypatch.setattr(gbs_mod, "_load_native_fn", _fake_gbs_native)
    monkeypatch.setattr(unst_mod, "_load_native_fn", _fake_unst_native)

    vals = np.arange(10 * 6, dtype=np.float64).reshape((10, 6))
    areas = np.ones(6, dtype=np.float64)

    caas_calls.clear()
    out_auto = cons_mod.caas_filter(
        vals, weights=areas, min_val=0.0, max_val=100.0, chunk_size="auto"
    )
    assert caas_calls == [10]

    caas_calls.clear()
    out_cs4 = cons_mod.caas_filter(
        vals, weights=areas, min_val=0.0, max_val=100.0, chunk_size=4
    )
    assert caas_calls == [4, 4, 2]
    np.testing.assert_allclose(out_cs4, out_auto)

    # gridbox_statistics with toy grid
    src_vals = np.arange(7 * 4, dtype=np.float64).reshape((7, 4))
    monkeypatch.setattr(gbs_mod, "parse_grid", lambda g: g)
    monkeypatch.setattr(gbs_mod, "_resolve_source_for_obj", lambda obj, sg: sg)
    monkeypatch.setattr(gbs_mod, "grid_to_conservative_spec", lambda g: {"name": g})
    monkeypatch.setattr(
        gbs_mod, "_grid_horiz_shape", lambda g: (4,) if g == "toy_src" else (2,)
    )
    monkeypatch.setattr(gbs_mod, "_grid_size", lambda g: 4 if g == "toy_src" else 2)

    gbs_calls.clear()
    out_gbs_auto = gbs_mod.gridbox_statistics(
        src_vals, source_grid="toy_src", target_grid="toy_tgt"
    )
    assert gbs_calls == [7]

    gbs_calls.clear()
    out_gbs_cs3 = gbs_mod.gridbox_statistics(
        src_vals, source_grid="toy_src", target_grid="toy_tgt", chunk_size=3
    )
    assert gbs_calls == [3, 3, 1]
    np.testing.assert_allclose(out_gbs_cs3, out_gbs_auto)

    # knn_interpolate slabbing & zero-slowdown
    src_g, tgt_g = _toy_unstructured_pair(6, 3)
    knn_calls.clear()
    out_knn_auto = unst_mod.knn_interpolate(vals, source_grid=src_g, target_grid=tgt_g)
    assert knn_calls == [10]

    knn_calls.clear()
    out_knn_cs4 = unst_mod.knn_interpolate(
        vals, source_grid=src_g, target_grid=tgt_g, chunk_size=4
    )
    assert knn_calls == [4, 4, 2]
    np.testing.assert_allclose(out_knn_cs4, out_knn_auto)

    knn_calls.clear()
    with resource_budget(max_mem="256B", slab_min_levels=1, slab_max_levels=3):
        out_knn_bdg = unst_mod.knn_interpolate(
            vals, source_grid=src_g, target_grid=tgt_g
        )
    assert all(c <= 3 for c in knn_calls) and len(knn_calls) > 1
    np.testing.assert_allclose(out_knn_bdg, out_knn_auto)


def test_optional_dask_laziness_horizontal_and_cartesian(monkeypatch) -> None:
    if not _HAS_DASK:
        pytest.skip("dask not installed")

    import dask.array as da

    def _fake_unst_native(name: str):
        if name == "knn_interpolate_batch":
            return lambda values, *a, **kw: np.atleast_2d(values)[:, :3] * 2.0
        raise KeyError(name)

    def _fake_vec_native(name: str):
        if name == "uv_to_cartesian_3d":
            return lambda u, v, la, lo: (u + 1.0, v + 2.0, u - v)
        if name == "cartesian_3d_to_uv":
            return lambda vx, vy, vz, la, lo: (vx - 1.0, vy - 2.0)
        raise KeyError(name)

    monkeypatch.setattr(unst_mod, "_load_native_fn", _fake_unst_native)
    monkeypatch.setattr(vec_mod, "_load_vector_fn", _fake_vec_native)

    u_dask = da.from_array(np.ones((4, 6), dtype=np.float64), chunks=(2, 6))
    v_dask = da.from_array(np.full((4, 6), 2.0, dtype=np.float64), chunks=(2, 6))
    lats = np.linspace(-0.5, 0.5, 6)
    lons = np.linspace(0.0, 3.0, 6)

    vx, vy, vz = vec_mod.uv_to_cartesian_3d(
        u_dask, v_dask, lats=lats, lons=lons, chunk_size=2
    )
    assert vec_mod.is_dask_array(vx)
    assert vec_mod.is_dask_array(vy)
    assert vec_mod.is_dask_array(vz)

    u_back, v_back = vec_mod.cartesian_3d_to_uv(vx, vy, vz, lats=lats, lons=lons)
    assert vec_mod.is_dask_array(u_back)
    assert vec_mod.is_dask_array(v_back)
    np.testing.assert_allclose(u_back.compute(), 1.0, atol=1e-12)
    np.testing.assert_allclose(v_back.compute(), 2.0, atol=1e-12)

    da_u = xr.DataArray(
        u_dask,
        dims=("time", "values"),
        coords={"time": np.arange(4), "values": np.arange(6)},
    )
    da_v = xr.DataArray(
        v_dask,
        dims=("time", "values"),
        coords={"time": np.arange(4), "values": np.arange(6)},
    )
    vx_xr, vy_xr, vz_xr = vec_mod.uv_to_cartesian_3d(
        da_u, da_v, lats=lats, lons=lons, chunks={"time": 2}
    )
    assert isinstance(vx_xr, xr.DataArray) and cons_mod.is_dask_xarray(vx_xr)

    src_g, tgt_g = _toy_unstructured_pair(6, 3)
    knn_out = unst_mod.knn_interpolate(
        da_u, source_grid=src_g, target_grid=tgt_g, chunks={"time": 2}
    )
    assert isinstance(knn_out, xr.DataArray) and cons_mod.is_dask_xarray(knn_out)
    np.testing.assert_allclose(knn_out.compute().values, 2.0)


@pytest.mark.skipif(
    not _has_native_backend(), reason="native _fullpos_rs backend not built"
)
def test_native_horizontal_and_regridder_chunk_parity() -> None:
    rng = np.random.default_rng(101)
    rg_auto = Regridder("O4", "O6", method="bilinear", chunk_size="auto")
    src = rng.normal(size=(6, *rg_auto.source_shape)).astype(np.float64)
    out_auto = rg_auto.regrid_values(src)
    out_cs2 = rg_auto.regrid_values(src, chunk_size=2)
    np.testing.assert_allclose(out_cs2, out_auto, rtol=1e-12, atol=1e-12)

    with resource_budget(max_mem="512B", slab_min_levels=1, slab_max_levels=2):
        out_budget = rg_auto.regrid_values(src)
    np.testing.assert_allclose(out_budget, out_auto, rtol=1e-12, atol=1e-12)

    cons_auto = cons_mod.conservative_interpolate(
        src, source_grid="O4", target_grid="O6"
    )
    cons_cs2 = cons_mod.conservative_interpolate(
        src, source_grid="O4", target_grid="O6", chunk_size=2
    )
    np.testing.assert_allclose(cons_cs2, cons_auto, rtol=1e-12, atol=1e-12)
