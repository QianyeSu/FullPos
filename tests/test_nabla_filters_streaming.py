"""Streaming slab, ResourceBudget, Dask-safety, and budget-guard tests for Issue #100 (Nabla & Filters)."""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fullpos as fp
from fullpos._resource_budget import ResourceBudget, resource_budget
from fullpos._runtime_config import runtime_config
from fullpos._xarray_compat import is_dask_array
from fullpos.filters import (
    SpectralFilter,
    apply_stretched_filter,
    bandpass_spectral_filter,
    build_stretched_filter_matrix,
    cesaro_summation_filter,
    frame_expand,
    frame_filter,
    generic_spectral_filter,
    level_specific_spectral_filter,
    spectral_filter,
    spectral_filter_fused,
)
from fullpos.grids import parse_grid
from fullpos.operators import (
    nabla_curl,
    nabla_divergence,
    nabla_gradient,
    nabla_laplacian,
)


def _has_native_backend() -> bool:
    try:
        importlib.import_module("fullpos._fullpos_rs")
    except ImportError:
        return False
    return True


_REQUIRES_NATIVE = pytest.mark.skipif(
    not _has_native_backend(),
    reason="compiled fullpos._fullpos_rs extension not available",
)


def _synthetic_gaussian_batch(
    grid_name: str, shape_prefix: tuple[int, ...], *, dtype=np.float64
) -> np.ndarray:
    grid = parse_grid(grid_name)
    rng = np.random.default_rng(100 + grid.n + int(np.prod(shape_prefix)))
    horiz = (grid.size,) if grid.is_reduced else (grid.nlat, grid.work_nlon)
    arr = rng.normal(270.0, 8.0, size=(*shape_prefix, *horiz)).astype(dtype)
    return arr


def test_lazy_imports_and_auto_chunk_signatures() -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)
    )
    code = (
        "import sys\n"
        "import fullpos\n"
        "from fullpos import operators, filters\n"
        "blocked = {'numpy', 'xarray', 'dask', 'pandas', 'fullpos._fullpos_rs'} & set(sys.modules)\n"
        "# importing operators/filters loads numpy, but must never load xarray/dask/native\n"
        "for mod in ('xarray', 'dask', 'pandas', 'fullpos._fullpos_rs'):\n"
        "    assert mod not in sys.modules, mod\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    funcs_with_chunk_and_threads: tuple[Any, ...] = (
        nabla_gradient,
        nabla_divergence,
        nabla_curl,
        nabla_laplacian,
        SpectralFilter.apply,
        SpectralFilter.apply_coefficients,
        spectral_filter,
        spectral_filter_fused,
        generic_spectral_filter,
        level_specific_spectral_filter,
        apply_stretched_filter,
        cesaro_summation_filter,
        bandpass_spectral_filter,
        frame_filter,
        frame_expand,
    )
    for fn in funcs_with_chunk_and_threads:
        sig = inspect.signature(fn)
        assert "chunk_size" in sig.parameters, fn
        assert sig.parameters["chunk_size"].default == "auto", fn
        assert "num_threads" in sig.parameters, fn
        assert sig.parameters["num_threads"].default is None, fn


def test_spectral_filter_apply_routes_through_fused_without_3d_coeffs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos.filters.spectral as fspec

    called_fused = False

    def fake_fused(values, *, grid, ntrunc=None, filter_kind="truncation", **kwargs):
        nonlocal called_fused
        called_fused = True
        assert ntrunc == 7
        assert isinstance(filter_kind, SpectralFilter)
        assert kwargs["chunk_size"] == "auto"
        assert kwargs["num_threads"] == 2
        return np.zeros_like(values)

    monkeypatch.setattr(fspec, "spectral_filter_fused", fake_fused)
    filt = SpectralFilter.gaussian(7, cutoff=5)
    arr = np.ones((4, 16, 32), dtype=np.float64)
    out = filt.apply(arr, grid="F8", num_threads=2)
    assert called_fused is True
    assert out.shape == arr.shape


def test_stretched_filter_budget_guard_blocks_before_rust_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fullpos.filters.spectral as fspec

    calls = 0

    class _SentinelBackend:
        def build_stretched_filter_matrix(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError(
                "Rust backend must not be called when budget overflows"
            )

        def stretched_filter_fused(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError(
                "Rust backend must not be called when budget overflows"
            )

    monkeypatch.setattr(
        fspec, "_import_native_filter_backend", lambda: _SentinelBackend()
    )

    with resource_budget(max_mem="1MiB"):
        with pytest.raises(MemoryError, match="max_mem"):
            build_stretched_filter_matrix(63, rstret=1.5)
        with pytest.raises(MemoryError, match="max_mem"):
            apply_stretched_filter(
                np.ones((2, 32, 64), dtype=np.float64),
                grid="F16",
                nsmax=31,
                rstret=3.0,
            )

    with pytest.raises(MemoryError, match="max_mem"):
        build_stretched_filter_matrix(
            63, rstret=1.5, budget=ResourceBudget(max_mem="1MiB")
        )

    class _TightCfg:
        spectral_cache_max_bytes = 1024 * 1024

    monkeypatch.setattr(fspec, "get_runtime_config", lambda: _TightCfg())
    with pytest.raises(MemoryError, match="spectral_cache_max_bytes"):
        build_stretched_filter_matrix(127, rstret=1.5)

    assert calls == 0


@_REQUIRES_NATIVE
def test_stretched_filter_runtime_config_budget_guard() -> None:
    with runtime_config(spectral_cache_max_bytes="1MiB"):
        with pytest.raises(MemoryError, match="spectral_cache_max_bytes"):
            build_stretched_filter_matrix(127, rstret=1.5)
    with resource_budget(max_mem="64MiB"):
        small = build_stretched_filter_matrix(8, rstret=1.2)
        assert small.nsmax == 8


def test_nabla_and_filters_mocked_slabbing_and_dask_laziness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask_da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    import fullpos._resource_budget as rb
    import fullpos.operators as ops

    if not _has_native_backend():
        monkeypatch.setattr(rb, "_set_rust_scoped_threads", lambda n: None)

    slab_sizes: list[int] = []

    def fake_grad(
        flat, grid_spec, *, src_mask=None, poles_missing_values=False, radius=1.0
    ):
        arr = np.asarray(flat)
        if arr.ndim == 2:
            slab_sizes.append(arr.shape[0])
        else:
            slab_sizes.append(1)
        return arr * 2.0, arr * -3.0

    monkeypatch.setattr(ops, "_load_native_fn", lambda name: fake_grad)

    # Multi-level NumPy with non-trailing horizontal axes forces multi-slab calls without full copy
    arr_noncontig = np.arange(16 * 6 * 32, dtype=np.float64).reshape(16, 6, 32)
    with resource_budget(
        slab_min_chunk_bytes="1KiB",
        slab_target_bytes=12 * 16 * 32 * 8,
        slab_min_levels=1,
        slab_max_levels=2,
    ):
        gx, gy = nabla_gradient(arr_noncontig, grid="F8", axis=(0, 2), num_threads=1)
    assert slab_sizes == [2, 2, 2]
    np.testing.assert_allclose(gx, arr_noncontig * 2.0)
    np.testing.assert_allclose(gy, arr_noncontig * -3.0)

    # Single-level 2D remains monolithic
    slab_sizes.clear()
    gx_2d, _ = nabla_gradient(
        np.ones((16, 32), dtype=np.float64), grid="F8", chunk_size=1, num_threads=1
    )
    assert slab_sizes == [1]
    assert gx_2d.shape == (16, 32)

    # Dask DataArray remains lazy (zero .values eager materialization) and runs 1 task per block
    slab_sizes.clear()
    d_arr = dask_da.from_array(
        np.ones((5, 16, 32), dtype=np.float64), chunks=(2, 8, 16)
    )
    da_dask = xr.DataArray(d_arr, dims=("level", "latitude", "longitude"))
    da_dx, da_dy = nabla_gradient(da_dask, grid="F8", chunk_size="auto", num_threads=1)
    assert is_dask_array(da_dx.data)
    assert is_dask_array(da_dy.data)
    assert slab_sizes == []

    # Invalid chunk_size fails eagerly even for Dask inputs
    with pytest.raises(ValueError, match="chunk_size"):
        nabla_gradient(da_dask, grid="F8", chunk_size=0)


@_REQUIRES_NATIVE
@pytest.mark.parametrize("grid_name", ["F8", "O8"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_nabla_operators_slab_budget_and_dask_parity(
    grid_name: str, dtype: Any
) -> None:
    dask_da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    g = parse_grid(grid_name)
    f = _synthetic_gaussian_batch(grid_name, (2, 5), dtype=dtype)
    u = _synthetic_gaussian_batch(grid_name, (2, 5), dtype=dtype) * 0.1
    v = _synthetic_gaussian_batch(grid_name, (2, 5), dtype=dtype) * -0.1

    ref_gx, ref_gy = nabla_gradient(f, grid=g, chunk_size=None)
    ref_div = nabla_divergence(u, v, grid=g, chunk_size=None)
    ref_curl = nabla_curl(u, v, grid=g, chunk_size=None)
    ref_lap = nabla_laplacian(f, grid=g, chunk_size=None)

    with resource_budget(
        slab_min_chunk_bytes="1KiB",
        slab_target_bytes="4KiB",
        slab_min_levels=1,
        slab_max_levels=3,
    ):
        gx_s, gy_s = nabla_gradient(f, grid=g, chunk_size="auto", num_threads=1)
        div_s = nabla_divergence(u, v, grid=g, chunk_size=3, num_threads=1)
        curl_s = nabla_curl(u, v, grid=g, chunk_size=3, num_threads=1)
        lap_s = nabla_laplacian(f, grid=g, chunk_size="auto", num_threads=1)

    np.testing.assert_array_equal(gx_s, ref_gx)
    np.testing.assert_array_equal(gy_s, ref_gy)
    np.testing.assert_array_equal(div_s, ref_div)
    np.testing.assert_array_equal(curl_s, ref_curl)
    np.testing.assert_array_equal(lap_s, ref_lap)

    # Dask DataArray and bare Dask array stay lazy and match NumPy reference
    hdims = ("values",) if g.is_reduced else ("latitude", "longitude")
    dims = ("time", "level", *hdims)
    chunks = (1, 3, *(1,) * len(hdims))
    da_f = xr.DataArray(dask_da.from_array(f, chunks=chunks), dims=dims)
    da_u = xr.DataArray(dask_da.from_array(u, chunks=chunks), dims=dims)
    da_v = xr.DataArray(dask_da.from_array(v, chunks=chunks), dims=dims)

    # Non-trailing dim order for DataArray
    da_f_t = da_f.transpose(*hdims, "level", "time")
    d_gx, d_gy = nabla_gradient(da_f_t, grid=g, num_threads=1)
    d_div = nabla_divergence(da_u, da_v, grid=g, num_threads=1)
    d_curl = nabla_curl(da_u, da_v, grid=g, num_threads=1)
    d_lap = nabla_laplacian(da_f_t, grid=g, num_threads=1)

    for out in (d_gx, d_gy, d_div, d_curl, d_lap):
        assert is_dask_array(out.data)

    np.testing.assert_array_equal(d_gx.transpose(*dims).compute().values, ref_gx)
    np.testing.assert_array_equal(d_gy.transpose(*dims).compute().values, ref_gy)
    np.testing.assert_array_equal(d_div.compute().values, ref_div)
    np.testing.assert_array_equal(d_curl.compute().values, ref_curl)
    np.testing.assert_array_equal(d_lap.transpose(*dims).compute().values, ref_lap)

    # Bare Dask array with non-trailing axis
    bare_d = dask_da.from_array(
        np.swapaxes(f, 0, -1),
        chunks=(f.shape[-1], 3, 1)
        if g.is_reduced
        else (1, 3, f.shape[-2], f.shape[-1]),
    )
    if not g.is_reduced:
        bare_d = dask_da.from_array(np.transpose(f, (2, 0, 1, 3)), chunks=(8, 1, 3, 16))
        bare_lap = nabla_laplacian(bare_d, grid=g, axis=(0, 3), num_threads=1)
        assert is_dask_array(bare_lap)
        np.testing.assert_array_equal(
            np.transpose(bare_lap.compute(), (1, 2, 0, 3)), ref_lap
        )


@_REQUIRES_NATIVE
@pytest.mark.parametrize("grid_name", ["F8", "O8"])
def test_spectral_filters_slab_fused_and_dask_parity(grid_name: str) -> None:
    dask_da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    g = parse_grid(grid_name)
    ntrunc = 7
    vals = _synthetic_gaussian_batch(grid_name, (6,), dtype=np.float64)
    filt = SpectralFilter.low_pass(ntrunc, cutoff=4)
    sfilt = build_stretched_filter_matrix(ntrunc, rstret=1.2, cutoff=5)

    # Compare SpectralFilter.apply (now fused) against explicit fit -> apply_coefficients -> synthesis
    coeffs = fp.spectral_fit(vals, grid=g, ntrunc=ntrunc, chunk_size=None)
    ref_diag = fp.spectral_synthesis(
        filt.apply_coefficients(coeffs, chunk_size=2, num_threads=1),
        grid=g,
        ntrunc=ntrunc,
    )
    got_diag = filt.apply(vals, grid=g, chunk_size=2, num_threads=1)
    np.testing.assert_allclose(got_diag, ref_diag, rtol=1e-13, atol=1e-13)

    # Compare Cesaro, Bandpass, Stretched across chunk_size modes and tight ResourceBudget
    ref_ces = cesaro_summation_filter(vals, grid=g, ntrunc=ntrunc, chunk_size=None)
    ref_bp = bandpass_spectral_filter(
        vals, grid=g, ntrunc=ntrunc, min_m=1, max_m=4, min_n=1, max_n=5, chunk_size=None
    )
    ref_str = apply_stretched_filter(vals, sfilt, grid=g, chunk_size=None)
    ref_lvl = level_specific_spectral_filter(
        vals, grid=g, ntrunc=ntrunc, cutoffs=[3, 4, 5, 6, None, 4], chunk_size=None
    )

    with resource_budget(
        slab_min_chunk_bytes="1KiB",
        slab_target_bytes="4KiB",
        slab_min_levels=1,
        slab_max_levels=2,
    ):
        got_ces = cesaro_summation_filter(vals, grid=g, ntrunc=ntrunc, num_threads=1)
        got_bp = bandpass_spectral_filter(
            vals,
            grid=g,
            ntrunc=ntrunc,
            min_m=1,
            max_m=4,
            min_n=1,
            max_n=5,
            num_threads=1,
        )
        got_str = apply_stretched_filter(vals, sfilt, grid=g, num_threads=1)
        got_lvl = level_specific_spectral_filter(
            vals, grid=g, ntrunc=ntrunc, cutoffs=[3, 4, 5, 6, None, 4], num_threads=1
        )
        got_str_spec = sfilt.apply_coefficients(coeffs, chunk_size=2, num_threads=1)
        ref_str_spec = apply_stretched_filter(coeffs, sfilt, chunk_size=None)

    np.testing.assert_allclose(got_ces, ref_ces, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(got_bp, ref_bp, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(got_str, ref_str, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(got_lvl, ref_lvl, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(got_str_spec, ref_str_spec, rtol=1e-13, atol=1e-13)

    # Dask laziness for SpectralFilter, spectral_filter, cesaro, bandpass, stretched
    hdims = ("values",) if g.is_reduced else ("latitude", "longitude")
    d_vals = dask_da.from_array(vals, chunks=(3, *(8,) * len(hdims)))
    da_vals = xr.DataArray(d_vals, dims=("level", *hdims))
    d_coeffs = dask_da.from_array(coeffs, chunks=(3, coeffs.shape[-1]))

    lazy_items = (
        filt.apply(d_vals, grid=g, num_threads=1),
        filt.apply_coefficients(d_coeffs, num_threads=1),
        spectral_filter(da_vals, grid=g, ntrunc=ntrunc, num_threads=1),
        spectral_filter_fused(d_vals, grid=g, ntrunc=ntrunc, num_threads=1),
        cesaro_summation_filter(da_vals, grid=g, ntrunc=ntrunc, num_threads=1),
        cesaro_summation_filter(d_coeffs, ntrunc=ntrunc, num_threads=1),
        bandpass_spectral_filter(
            da_vals,
            grid=g,
            ntrunc=ntrunc,
            min_m=1,
            max_m=4,
            min_n=1,
            max_n=5,
            num_threads=1,
        ),
        bandpass_spectral_filter(
            d_coeffs, ntrunc=ntrunc, min_m=1, max_m=4, min_n=1, max_n=5, num_threads=1
        ),
        apply_stretched_filter(d_vals, sfilt, grid=g, num_threads=1),
        apply_stretched_filter(d_coeffs, sfilt, num_threads=1),
    )
    for item in lazy_items:
        arr_data = item.data if hasattr(item, "data") else item
        assert is_dask_array(arr_data)

    np.testing.assert_allclose(
        lazy_items[0].compute(), ref_diag, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        lazy_items[4].compute().values, ref_ces, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        lazy_items[6].compute().values, ref_bp, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(lazy_items[8].compute(), ref_str, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        lazy_items[9].compute(), ref_str_spec, rtol=1e-13, atol=1e-13
    )


@_REQUIRES_NATIVE
@pytest.mark.parametrize("grid_name", ["F8", "O8"])
def test_frame_filter_and_expand_slab_and_dask_lazy(grid_name: str) -> None:
    dask_da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    g = parse_grid(grid_name)
    vals = _synthetic_gaussian_batch(grid_name, (2, 5), dtype=np.float32)
    hdims = ("values",) if g.is_reduced else ("latitude", "longitude")
    dims = ("time", "level", *hdims)
    chunks = (1, 3, *(8,) * len(hdims))

    ref_mask = frame_filter(vals, 2, mode="mask", grid=g, chunk_size=None)
    ref_compact = frame_filter(vals, 2, mode="compact", grid=g, chunk_size=None)
    ref_expand = frame_expand(ref_compact, 2, grid=g, chunk_size=None)

    with resource_budget(
        slab_min_chunk_bytes="1KiB",
        slab_target_bytes="4KiB",
        slab_min_levels=1,
        slab_max_levels=2,
    ):
        np.testing.assert_array_equal(
            frame_filter(vals, 2, mode="mask", grid=g, num_threads=1), ref_mask
        )
        np.testing.assert_array_equal(
            frame_filter(vals, 2, mode="compact", grid=g, num_threads=1), ref_compact
        )
        np.testing.assert_array_equal(
            frame_expand(ref_compact, 2, grid=g, num_threads=1), ref_expand
        )

    da = xr.DataArray(
        dask_da.from_array(vals, chunks=chunks),
        dims=dims,
        attrs={**g.to_grib_attrs(), "GRIB_bitmapPresent": 0},
        name="t",
    )
    # Non-trailing dims + GRIB_bitmapPresent attr must NOT compute Dask eagerly
    da_perm = da.transpose(*hdims, "level", "time")
    masked_da = frame_filter(da_perm, 2, mode="mask", fill_value=0.0, num_threads=1)
    assert is_dask_array(masked_da.data)
    np.testing.assert_array_equal(
        masked_da.transpose(*dims).compute().values,
        frame_filter(vals, 2, mode="mask", fill_value=0.0, grid=g),
    )

    compact_da = frame_filter(da, 2, mode="compact", num_threads=1)
    assert is_dask_array(compact_da.data)
    expanded_da = frame_expand(compact_da, num_threads=1)
    assert is_dask_array(expanded_da.data)
    np.testing.assert_array_equal(compact_da.compute().values, ref_compact)
    np.testing.assert_array_equal(expanded_da.compute().values, ref_expand)

    # Bare Dask arrays
    d_bare = dask_da.from_array(vals, chunks=chunks)
    d_mask = frame_filter(d_bare, 2, mode="mask", grid=g, num_threads=1)
    d_comp = frame_filter(d_bare, 2, mode="compact", grid=g, num_threads=1)
    d_exp = frame_expand(d_comp, 2, grid=g, num_threads=1)
    assert is_dask_array(d_mask) and is_dask_array(d_comp) and is_dask_array(d_exp)
    np.testing.assert_array_equal(d_mask.compute(), ref_mask)
    np.testing.assert_array_equal(d_comp.compute(), ref_compact)
    np.testing.assert_array_equal(d_exp.compute(), ref_expand)
