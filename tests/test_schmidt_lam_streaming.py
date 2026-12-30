"""Tests for bounded field-chunked & Dask-safe Schmidt and LAM spectral streaming."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

import fullpos.schmidt as schmidt_mod
from fullpos import (
    LamSpectralTransform,
    resource_budget,
    runtime_config,
    schmidt_coordinates,
    schmidt_rotate_winds,
    schmidt_spectral_fit,
    schmidt_spectral_regrid,
    schmidt_spectral_regrid_vector,
    schmidt_spectral_synthesis,
)


def _make_scalar_cube(
    shape: tuple[int, ...],
    *,
    dtype: Any = np.float64,
    seed: int = 11,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = 285.0 + 4.0 * rng.standard_normal(shape)
    return base.astype(dtype, copy=False)


def _make_wind_cubes(
    shape: tuple[int, ...],
    *,
    dtype: Any = np.float64,
    seed: int = 23,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = (8.0 * rng.standard_normal(shape)).astype(dtype, copy=False)
    v = (6.0 * rng.standard_normal(shape)).astype(dtype, copy=False)
    return u, v


@contextmanager
def _spy_native_calls(name: str) -> Iterator[list[int]]:
    orig_fn = schmidt_mod._load_native_fn(name)
    calls: list[int] = []

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        first = args[0]
        calls.append(int(first.shape[0]) if first.ndim >= 2 else 1)
        return orig_fn(*args, **kwargs)

    schmidt_mod._NATIVE_FN_CACHE[name] = _wrapped
    try:
        yield calls
    finally:
        schmidt_mod._NATIVE_FN_CACHE[name] = orig_fn


@contextmanager
def _spy_scoped_threads() -> Iterator[list[int | None]]:
    seen: list[int | None] = []
    orig = schmidt_mod.scoped_threads

    @contextmanager
    def _wrapped(num_threads: int | None = None) -> Iterator[None]:
        seen.append(num_threads)
        with orig(num_threads):
            yield

    schmidt_mod.scoped_threads = _wrapped  # type: ignore[assignment]
    try:
        yield seen
    finally:
        schmidt_mod.scoped_threads = orig  # type: ignore[assignment]


@pytest.mark.parametrize(
    "fn",
    [
        schmidt_rotate_winds,
        schmidt_spectral_fit,
        schmidt_spectral_synthesis,
        schmidt_spectral_regrid,
        schmidt_spectral_regrid_vector,
    ],
)
def test_schmidt_public_signatures_expose_chunk_size_and_num_threads(fn: Any) -> None:
    sig = inspect.signature(fn)
    assert "chunk_size" in sig.parameters
    assert sig.parameters["chunk_size"].default == "auto"
    assert "num_threads" in sig.parameters
    assert sig.parameters["num_threads"].default is None


def test_schmidt_invalid_chunk_size_rejected_even_on_single_field() -> None:
    arr = _make_scalar_cube((32, 64))
    with pytest.raises(ValueError, match="chunk_size"):
        schmidt_spectral_fit(arr, grid="F16", chunk_size=0)
    with pytest.raises(ValueError, match="chunk_size"):
        schmidt_spectral_regrid(
            arr, source_grid="F16", target_grid="F16", chunk_size=-2
        )
    with pytest.raises(ValueError, match="chunk_size"):
        schmidt_rotate_winds(arr, arr, grid="F16", chunk_size="bad")  # type: ignore[arg-type]


def test_schmidt_single_field_stays_monolithic_and_honors_scoped_threads() -> None:
    arr2d = _make_scalar_cube((32, 64))
    arr3d_one = arr2d[None, :, :]
    with (
        _spy_scoped_threads() as threads_seen,
        _spy_native_calls("schmidt_spectral_regrid") as calls,
    ):
        out2d = schmidt_spectral_regrid(
            arr2d,
            source_grid="F16",
            target_grid="F16",
            tgt_rstret=1.8,
            tgt_lon_p=15.0,
            tgt_lat_p=55.0,
            chunk_size=1,
            num_threads=2,
        )
        out3d = schmidt_spectral_regrid(
            arr3d_one,
            source_grid="F16",
            target_grid="F16",
            tgt_rstret=1.8,
            tgt_lon_p=15.0,
            tgt_lat_p=55.0,
            chunk_size=1,
            num_threads=1,
        )
    assert out2d.shape == (32, 64)
    assert out3d.shape == (1, 32, 64)
    assert calls == [1, 1]
    assert threads_seen == [2, 1]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("grid_name", ["F16", "O16"])
def test_schmidt_slabbed_parity_fit_synthesis_and_rotate(
    grid_name: str, dtype: Any
) -> None:
    g_coords = schmidt_coordinates(grid_name, rstret=2.0, lon_p=10.0, lat_p=50.0)
    hshape = g_coords["lon_geo"].shape
    shape = (7, *hshape)
    field = _make_scalar_cube(shape, dtype=dtype, seed=31)
    u, v = _make_wind_cubes(shape, dtype=dtype, seed=37)

    with _spy_native_calls("schmidt_rotate_winds") as rot_calls:
        u_ref, v_ref = schmidt_rotate_winds(
            u,
            v,
            grid=grid_name,
            rstret=2.0,
            lon_p=10.0,
            lat_p=50.0,
            scale_by_map_factor=True,
            chunk_size=None,
        )
        u_chk, v_chk = schmidt_rotate_winds(
            u,
            v,
            grid=grid_name,
            rstret=2.0,
            lon_p=10.0,
            lat_p=50.0,
            scale_by_map_factor=True,
            chunk_size=2,
            num_threads=2,
        )
    assert rot_calls == [7, 2, 2, 2, 1]
    np.testing.assert_allclose(
        u_chk, u_ref, rtol=1e-13 if dtype == np.float64 else 1e-6
    )
    np.testing.assert_allclose(
        v_chk, v_ref, rtol=1e-13 if dtype == np.float64 else 1e-6
    )

    # Coordinate mode slabbing
    u_pt_ref, v_pt_ref = schmidt_rotate_winds(
        u,
        v,
        lon=g_coords["lon_comp"],
        lat=g_coords["lat_comp"],
        rstret=2.0,
        lon_p=10.0,
        lat_p=50.0,
        chunk_size=None,
    )
    u_pt_chk, v_pt_chk = schmidt_rotate_winds(
        u,
        v,
        lon=g_coords["lon_comp"],
        lat=g_coords["lat_comp"],
        rstret=2.0,
        lon_p=10.0,
        lat_p=50.0,
        chunk_size=3,
    )
    np.testing.assert_allclose(
        u_pt_chk, u_pt_ref, rtol=1e-13 if dtype == np.float64 else 1e-6
    )
    np.testing.assert_allclose(
        v_pt_chk, v_pt_ref, rtol=1e-13 if dtype == np.float64 else 1e-6
    )

    # Fit + synthesis with map_factor_power=1 and non-trailing axis
    field_nt = np.moveaxis(field, 0, -1)
    with _spy_native_calls("schmidt_spectral_fit") as fit_calls:
        spec_ref = schmidt_spectral_fit(
            field_nt,
            grid=grid_name,
            rstret=2.0,
            lon_p=10.0,
            lat_p=50.0,
            map_factor_power=1,
            axis=(0,) if len(hshape) == 1 else (0, 1),
            chunk_size=None,
        )
        spec_chk = schmidt_spectral_fit(
            field_nt,
            grid=grid_name,
            rstret=2.0,
            lon_p=10.0,
            lat_p=50.0,
            map_factor_power=1,
            axis=(0,) if len(hshape) == 1 else (0, 1),
            chunk_size=3,
        )
    assert fit_calls == [7, 3, 3, 1]
    assert spec_chk.shape == spec_ref.shape
    np.testing.assert_allclose(
        spec_chk,
        spec_ref,
        rtol=1e-12 if dtype == np.float64 else 1e-6,
        atol=1e-13 if dtype == np.float64 else 1e-6,
    )

    with _spy_native_calls("schmidt_spectral_synthesis") as syn_calls:
        gp_ref = schmidt_spectral_synthesis(
            spec_ref,
            grid=grid_name,
            rstret=2.0,
            lon_p=10.0,
            lat_p=50.0,
            map_factor_power=1,
            axis=0,
            chunk_size=None,
        )
        gp_chk = schmidt_spectral_synthesis(
            spec_ref,
            grid=grid_name,
            rstret=2.0,
            lon_p=10.0,
            lat_p=50.0,
            map_factor_power=1,
            axis=0,
            chunk_size=3,
        )
    assert syn_calls == [7, 3, 3, 1]
    assert gp_chk.shape == field_nt.shape
    np.testing.assert_allclose(
        gp_chk,
        gp_ref,
        rtol=1e-12 if dtype == np.float64 else 1e-6,
        atol=1e-13 if dtype == np.float64 else 1e-6,
    )


@pytest.mark.parametrize(
    ("src_cfg", "tgt_cfg"),
    [
        # Tier 0: identical config
        ((1.8, 12.0, 52.0), (1.8, 12.0, 52.0)),
        # Tier 1: shared pole, different stretching
        ((1.0, 0.0, 90.0), (1.9, 0.0, 90.0)),
        # Tier 2: unstretched source -> tilted/stretched target
        ((1.0, 0.0, 90.0), (1.7, 20.0, 50.0)),
        # Tier 3: general tilted/stretched -> tilted/stretched
        ((1.8, 12.0, 52.0), (1.4, -30.0, 70.0)),
    ],
)
def test_schmidt_regrid_scalar_and_vector_4d_slabbed_parity(
    src_cfg: tuple[float, float, float],
    tgt_cfg: tuple[float, float, float],
) -> None:
    arr = _make_scalar_cube((2, 3, 32, 64), dtype=np.float64, seed=41)
    u, v = _make_wind_cubes((2, 3, 32, 64), dtype=np.float64, seed=43)
    c1, lp1, lat1 = src_cfg
    c2, lp2, lat2 = tgt_cfg

    s_ref = schmidt_spectral_regrid(
        arr,
        source_grid="F16",
        target_grid="O16",
        src_rstret=c1,
        src_lon_p=lp1,
        src_lat_p=lat1,
        tgt_rstret=c2,
        tgt_lon_p=lp2,
        tgt_lat_p=lat2,
        chunk_size=None,
    )
    with _spy_native_calls("schmidt_spectral_regrid") as s_calls:
        s_chk = schmidt_spectral_regrid(
            arr,
            source_grid="F16",
            target_grid="O16",
            src_rstret=c1,
            src_lon_p=lp1,
            src_lat_p=lat1,
            tgt_rstret=c2,
            tgt_lon_p=lp2,
            tgt_lat_p=lat2,
            chunk_size=2,
            num_threads=2,
        )
    assert s_calls == [2, 2, 2]
    assert s_chk.shape == s_ref.shape == (2, 3, 1600)
    np.testing.assert_allclose(s_chk, s_ref, rtol=1e-13, atol=1e-13)

    u_ref, v_ref = schmidt_spectral_regrid_vector(
        u,
        v,
        source_grid="F16",
        target_grid="O16",
        src_rstret=c1,
        src_lon_p=lp1,
        src_lat_p=lat1,
        tgt_rstret=c2,
        tgt_lon_p=lp2,
        tgt_lat_p=lat2,
        chunk_size=None,
    )
    with _spy_native_calls("schmidt_spectral_regrid_vector") as v_calls:
        u_chk, v_chk = schmidt_spectral_regrid_vector(
            u,
            v,
            source_grid="F16",
            target_grid="O16",
            src_rstret=c1,
            src_lon_p=lp1,
            src_lat_p=lat1,
            tgt_rstret=c2,
            tgt_lon_p=lp2,
            tgt_lat_p=lat2,
            chunk_size=2,
        )
    assert v_calls == [2, 2, 2]
    assert u_chk.shape == u_ref.shape == (2, 3, 1600)
    np.testing.assert_allclose(u_chk, u_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(v_chk, v_ref, rtol=1e-13, atol=1e-13)


def test_schmidt_tight_resource_budget_triggers_slabbing() -> None:
    arr = _make_scalar_cube((8, 32, 64), dtype=np.float64, seed=51)
    ref = schmidt_spectral_regrid(
        arr,
        source_grid="F16",
        target_grid="F16",
        tgt_rstret=1.6,
        tgt_lon_p=10.0,
        tgt_lat_p=60.0,
        chunk_size=None,
    )
    with (
        resource_budget(
            max_mem="32MiB",
            slab_target_bytes="32KiB",
            slab_min_chunk_bytes="1KiB",
            slab_min_levels=1,
            slab_max_levels=4,
        ),
        _spy_native_calls("schmidt_spectral_regrid") as calls,
    ):
        got = schmidt_spectral_regrid(
            arr,
            source_grid="F16",
            target_grid="F16",
            tgt_rstret=1.6,
            tgt_lon_p=10.0,
            tgt_lat_p=60.0,
            chunk_size="auto",
        )
    assert len(calls) > 1
    assert max(calls) <= 4
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_schmidt_dask_arrays_and_xarray_stay_lazy_across_all_operators() -> None:
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    arr_np = _make_scalar_cube((5, 32, 64), dtype=np.float64, seed=61)
    u_np, v_np = _make_wind_cubes((5, 32, 64), dtype=np.float64, seed=67)

    # Non-trailing horizontal dims in DataArray to verify lazy transpose & restore
    arr_nt = np.moveaxis(arr_np, 0, -1)
    u_nt = np.moveaxis(u_np, 0, -1)
    v_nt = np.moveaxis(v_np, 0, -1)

    da_s = xr.DataArray(
        da.from_array(arr_nt, chunks=(32, 64, 2)),
        dims=("lat", "lon", "lev"),
        coords={"lev": np.arange(5)},
        name="temp",
    )
    da_u = xr.DataArray(
        da.from_array(u_nt, chunks=(32, 64, 2)),
        dims=("lat", "lon", "lev"),
        coords={"lev": np.arange(5)},
        name="u",
    )
    da_v = xr.DataArray(
        da.from_array(v_nt, chunks=(32, 64, 2)),
        dims=("lat", "lon", "lev"),
        coords={"lev": np.arange(5)},
        name="v",
    )

    with _spy_native_calls("schmidt_rotate_winds") as rot_calls:
        u_rot_lazy, v_rot_lazy = schmidt_rotate_winds(
            da_u, da_v, grid="F16", rstret=1.8, lon_p=15.0, lat_p=55.0, chunk_size=2
        )
        assert u_rot_lazy.chunks is not None and v_rot_lazy.chunks is not None
        assert dask.is_dask_collection(u_rot_lazy.data)
        assert rot_calls == []
    u_rot_eager, v_rot_eager = schmidt_rotate_winds(
        u_nt, v_nt, grid="F16", rstret=1.8, lon_p=15.0, lat_p=55.0, axis=(0, 1)
    )
    np.testing.assert_allclose(
        u_rot_lazy.compute().values, u_rot_eager, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        v_rot_lazy.compute().values, v_rot_eager, rtol=1e-13, atol=1e-13
    )

    # Coordinate mode Dask rotation
    coords_f16 = schmidt_coordinates("F16", rstret=1.8, lon_p=15.0, lat_p=55.0)
    u_d_raw = da.from_array(u_np, chunks=(2, 32, 64))
    v_d_raw = da.from_array(v_np, chunks=(2, 32, 64))
    u_pt_lazy, v_pt_lazy = schmidt_rotate_winds(
        u_d_raw,
        v_d_raw,
        lon=coords_f16["lon_comp"],
        lat=coords_f16["lat_comp"],
        rstret=1.8,
        lon_p=15.0,
        lat_p=55.0,
    )
    assert dask.is_dask_collection(u_pt_lazy)
    u_pt_ref, v_pt_ref = schmidt_rotate_winds(
        u_np,
        v_np,
        lon=coords_f16["lon_comp"],
        lat=coords_f16["lat_comp"],
        rstret=1.8,
        lon_p=15.0,
        lat_p=55.0,
    )
    np.testing.assert_allclose(u_pt_lazy.compute(), u_pt_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(v_pt_lazy.compute(), v_pt_ref, rtol=1e-13, atol=1e-13)

    # Fit -> synthesis roundtrip on lazy DataArray
    with _spy_native_calls("schmidt_spectral_fit") as fit_calls:
        spec_lazy = schmidt_spectral_fit(
            da_s, grid="F16", rstret=1.8, lon_p=15.0, lat_p=55.0
        )
        assert spec_lazy.chunks is not None
        assert spec_lazy.dims == ("spectral", "lev")
        assert fit_calls == []
    with _spy_native_calls("schmidt_spectral_synthesis") as syn_calls:
        gp_lazy = schmidt_spectral_synthesis(spec_lazy, grid="F16")
        assert gp_lazy.chunks is not None
        assert gp_lazy.dims == ("y", "x", "lev")
        assert syn_calls == []
    spec_ref = schmidt_spectral_fit(
        arr_nt, grid="F16", rstret=1.8, lon_p=15.0, lat_p=55.0, axis=(0, 1)
    )
    gp_ref = schmidt_spectral_synthesis(
        spec_ref, grid="F16", rstret=1.8, lon_p=15.0, lat_p=55.0, axis=0
    )
    np.testing.assert_allclose(
        spec_lazy.compute().values, spec_ref, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(gp_lazy.compute().values, gp_ref, rtol=1e-13, atol=1e-13)

    # Regrid 2D -> 1D reduced (F16 -> O16) and 1D -> 2D (O16 -> F16) lazily
    with _spy_native_calls("schmidt_spectral_regrid") as reg_calls:
        red_lazy = schmidt_spectral_regrid(
            da_s,
            source_grid="F16",
            target_grid="O16",
            tgt_rstret=1.6,
            tgt_lon_p=20.0,
            tgt_lat_p=60.0,
        )
        assert red_lazy.chunks is not None
        assert red_lazy.dims == ("values", "lev")
        back_lazy = schmidt_spectral_regrid(
            red_lazy,
            source_grid="O16",
            target_grid="F16",
            tgt_rstret=1.0,
            tgt_lon_p=0.0,
            tgt_lat_p=90.0,
        )
        assert back_lazy.chunks is not None
        assert back_lazy.dims == ("latitude", "longitude", "lev")
        assert reg_calls == []

    red_ref = schmidt_spectral_regrid(
        arr_nt,
        source_grid="F16",
        target_grid="O16",
        tgt_rstret=1.6,
        tgt_lon_p=20.0,
        tgt_lat_p=60.0,
        axis=(0, 1),
    )
    np.testing.assert_allclose(
        red_lazy.compute().values, red_ref, rtol=1e-13, atol=1e-13
    )

    # Vector regrid 2D -> 1D lazily
    with _spy_native_calls("schmidt_spectral_regrid_vector") as vec_calls:
        u_o16_lazy, v_o16_lazy = schmidt_spectral_regrid_vector(
            da_u,
            da_v,
            source_grid="F16",
            target_grid="O16",
            tgt_rstret=1.6,
            tgt_lon_p=20.0,
            tgt_lat_p=60.0,
        )
        assert u_o16_lazy.chunks is not None and v_o16_lazy.chunks is not None
        assert u_o16_lazy.dims == ("values", "lev")
        assert vec_calls == []
    u_o16_ref, v_o16_ref = schmidt_spectral_regrid_vector(
        u_nt,
        v_nt,
        source_grid="F16",
        target_grid="O16",
        tgt_rstret=1.6,
        tgt_lon_p=20.0,
        tgt_lat_p=60.0,
        axis=(0, 1),
    )
    np.testing.assert_allclose(
        u_o16_lazy.compute().values, u_o16_ref, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        v_o16_lazy.compute().values, v_o16_ref, rtol=1e-13, atol=1e-13
    )


def test_lam_runtime_config_field_chunking_parity() -> None:
    lam = LamSpectralTransform(nx=24, ny=20, dx=2500.0, dy=2500.0, nmsmax=8, nsmax=6)
    f = _make_scalar_cube((7, 20, 24), dtype=np.float64, seed=71)
    u, v = _make_wind_cubes((7, 20, 24), dtype=np.float64, seed=73)

    with runtime_config(
        max_fields_per_chunk=32, fourier_scratch_bytes=64 * 1024 * 1024
    ):
        sp_ref = lam.fit(f, chunk_size=None)
        gp_ref = lam.synthesis(sp_ref, chunk_size=None)
        dx_ref, dy_ref = lam.derivatives(f, chunk_size=None)
        u_sp_ref = lam.fit(u, chunk_size=None)
        v_sp_ref = lam.fit(v, chunk_size=None)
        vor_ref, div_ref, mu_ref, mv_ref = lam.uv_to_vordiv(u_sp_ref, v_sp_ref)
        u_rec_ref, v_rec_ref = lam.vordiv_to_uv(
            vor_ref, div_ref, mean_u=mu_ref, mean_v=mv_ref
        )
        flt_ref = lam.filter(f, kind="gaussian", strength=0.3, chunk_size=None)
        nrm_ref = lam.norms(sp_ref)

    with runtime_config(max_fields_per_chunk=2, fourier_scratch_bytes=2048):
        sp_chk = lam.fit(f, chunk_size=None)
        gp_chk = lam.synthesis(sp_chk, chunk_size=None)
        dx_chk, dy_chk = lam.derivatives(f, chunk_size=None)
        u_sp_chk = lam.fit(u, chunk_size=None)
        v_sp_chk = lam.fit(v, chunk_size=None)
        vor_chk, div_chk, mu_chk, mv_chk = lam.uv_to_vordiv(u_sp_chk, v_sp_chk)
        u_rec_chk, v_rec_chk = lam.vordiv_to_uv(
            vor_chk, div_chk, mean_u=mu_chk, mean_v=mv_chk
        )
        flt_chk = lam.filter(f, kind="gaussian", strength=0.3, chunk_size=None)
        nrm_chk = lam.norms(sp_chk)

    np.testing.assert_allclose(sp_chk, sp_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gp_chk, gp_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(dx_chk, dx_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(dy_chk, dy_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(vor_chk, vor_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(div_chk, div_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(mu_chk, mu_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(mv_chk, mv_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(u_rec_chk, u_rec_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(v_rec_chk, v_rec_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(flt_chk, flt_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(nrm_chk["rms"], nrm_ref["rms"], rtol=1e-13, atol=1e-13)
