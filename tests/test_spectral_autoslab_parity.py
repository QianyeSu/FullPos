"""Parity and monolithic auto-slab dispatch tests for spectral transforms, Regridder, filters, and flux divergence."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import fullpos.filters.spectral as filters_spectral_mod
import fullpos.mass_correction as mass_corr_mod
import fullpos.spectral as spectral_mod
from fullpos._resource_budget import resource_budget
from fullpos.filters.spectral import spectral_filter, spectral_filter_fused
from fullpos.grids import parse_grid
from fullpos.interpolation import Regridder
from fullpos.mass_correction import spectral_flux_divergence
from fullpos.spectral import (
    spectral_synthesis,
    spectral_synthesis_chunks,
    spectral_wind_synthesis,
)


def _make_coeffs(
    nfields: int, ntrunc: int, dtype: np.dtype[Any], seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    return rng.normal(scale=0.1, size=(nfields, nspec2)).astype(dtype)


def _make_grid_fields(
    lead_shape: tuple[int, ...],
    grid_name: str,
    dtype: np.dtype[Any],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = parse_grid(grid_name)
    horiz = (grid.size,) if grid.is_reduced else (grid.nlat, grid.work_nlon)
    return rng.normal(scale=1.0, size=(*lead_shape, *horiz)).astype(dtype)


@pytest.mark.parametrize("grid_name", ["F16", "O16"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spectral_synthesis_monolithic_auto_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    grid_name: str,
    dtype: np.dtype[Any],
) -> None:
    grid = parse_grid(grid_name)
    ntrunc = grid.n - 1
    nfields = 12
    coeffs = _make_coeffs(nfields, ntrunc, np.dtype(dtype), seed=101)

    seen_chunks: list[int] = []
    ectrans = spectral_mod._import_native_backend()
    orig_synth = ectrans.synthesis

    def _spy_synth(arr: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        seen_chunks.append(int(arr.shape[0]))
        return orig_synth(arr, *args, **kwargs)

    monkeypatch.setattr(ectrans, "synthesis", _spy_synth)

    ref_chunks = spectral_synthesis_chunks(
        coeffs, grid=grid, ntrunc=ntrunc, chunk_size=None
    )
    seen_chunks.clear()
    auto_chunks = spectral_synthesis_chunks(
        coeffs, grid=grid, ntrunc=ntrunc, chunk_size="auto"
    )
    assert seen_chunks == [nfields]
    np.testing.assert_array_equal(auto_chunks, ref_chunks)

    # Multi-axis spectral_synthesis
    coeffs_3d = coeffs.reshape((3, 4, -1))
    coeffs_mid = np.ascontiguousarray(np.moveaxis(coeffs_3d, -1, 1))
    ref_nd = spectral_synthesis(
        coeffs_mid, grid=grid, ntrunc=ntrunc, axis=1, chunk_size=None
    )
    seen_chunks.clear()
    auto_nd = spectral_synthesis(
        coeffs_mid, grid=grid, ntrunc=ntrunc, axis=1, chunk_size="auto"
    )
    assert seen_chunks == [nfields]
    np.testing.assert_array_equal(auto_nd, ref_nd)

    tol = (
        {"rtol": 1e-11, "atol": 1e-12}
        if np.dtype(dtype) == np.float64
        else {"rtol": 1e-5, "atol": 1e-6}
    )
    # Bounded-memory streaming under explicit ResourceBudget & explicit int chunk_size
    seen_chunks.clear()
    with resource_budget(
        max_mem="16KiB", slab_min_levels=1, slab_min_chunk_bytes="1KiB"
    ):
        budget_out = spectral_synthesis_chunks(
            coeffs, grid=grid, ntrunc=ntrunc, chunk_size="auto"
        )
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(budget_out, ref_chunks, equal_nan=True, **tol)

    seen_chunks.clear()
    int_out = spectral_synthesis_chunks(coeffs, grid=grid, ntrunc=ntrunc, chunk_size=4)
    assert seen_chunks == [4, 4, 4]
    np.testing.assert_allclose(int_out, ref_chunks, equal_nan=True, **tol)


@pytest.mark.parametrize("grid_name", ["F16", "O16"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spectral_wind_synthesis_monolithic_auto_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    grid_name: str,
    dtype: np.dtype[Any],
) -> None:
    grid = parse_grid(grid_name)
    ntrunc = grid.n - 1
    nfields = 10
    vor = _make_coeffs(nfields, ntrunc, np.dtype(dtype), seed=201)
    div = _make_coeffs(nfields, ntrunc, np.dtype(dtype), seed=202)

    seen_chunks: list[int] = []
    ectrans = spectral_mod._import_native_backend()
    orig_vordiv = ectrans.vordiv_synthesis

    def _spy_vordiv(
        v_arr: np.ndarray, d_arr: np.ndarray, *args: Any, **kwargs: Any
    ) -> Any:
        seen_chunks.append(int(v_arr.shape[0]))
        return orig_vordiv(v_arr, d_arr, *args, **kwargs)

    monkeypatch.setattr(ectrans, "vordiv_synthesis", _spy_vordiv)

    ref_u, ref_v = spectral_wind_synthesis(
        vor, div, grid=grid, ntrunc=ntrunc, chunk_size=None
    )
    seen_chunks.clear()
    auto_u, auto_v = spectral_wind_synthesis(
        vor, div, grid=grid, ntrunc=ntrunc, chunk_size="auto"
    )
    assert seen_chunks == [nfields]
    np.testing.assert_array_equal(auto_u, ref_u)
    np.testing.assert_array_equal(auto_v, ref_v)

    rtol = 1e-11 if np.dtype(dtype) == np.float64 else 1e-5
    base_atol = 1e-12 if np.dtype(dtype) == np.float64 else 1e-6
    atol_u = base_atol * max(1.0, float(np.max(np.abs(ref_u))))
    atol_v = base_atol * max(1.0, float(np.max(np.abs(ref_v))))
    seen_chunks.clear()
    with resource_budget(
        max_mem="16KiB", slab_min_levels=1, slab_min_chunk_bytes="1KiB"
    ):
        b_u, b_v = spectral_wind_synthesis(
            vor, div, grid=grid, ntrunc=ntrunc, chunk_size="auto"
        )
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(b_u, ref_u, equal_nan=True, rtol=rtol, atol=atol_u)
    np.testing.assert_allclose(b_v, ref_v, equal_nan=True, rtol=rtol, atol=atol_v)

    seen_chunks.clear()
    i_u, i_v = spectral_wind_synthesis(vor, div, grid=grid, ntrunc=ntrunc, chunk_size=3)
    assert seen_chunks == [3, 3, 3, 1]
    np.testing.assert_allclose(i_u, ref_u, equal_nan=True, rtol=rtol, atol=atol_u)
    np.testing.assert_allclose(i_v, ref_v, equal_nan=True, rtol=rtol, atol=atol_v)


@pytest.mark.parametrize(("src_name", "dst_name"), [("F16", "O16"), ("O16", "F16")])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_regridder_linear_gaussian_monolithic_auto_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    src_name: str,
    dst_name: str,
    dtype: np.dtype[Any],
) -> None:
    nfields = 10
    arr = _make_grid_fields((2, 5), src_name, np.dtype(dtype), seed=301)
    rg = Regridder(src_name, dst_name, method="linear")

    seen_chunks: list[int] = []
    ectrans = spectral_mod._import_native_backend()
    orig_regrid = ectrans.regrid

    def _spy_regrid(a: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        seen_chunks.append(int(a.shape[0]))
        return orig_regrid(a, *args, **kwargs)

    monkeypatch.setattr(ectrans, "regrid", _spy_regrid)

    ref = rg.regrid_values(arr, chunk_size=None)
    seen_chunks.clear()
    auto = rg.regrid_values(arr, chunk_size="auto")
    assert seen_chunks == [nfields]
    np.testing.assert_array_equal(auto, ref)

    tol = (
        {"rtol": 1e-11, "atol": 1e-12}
        if np.dtype(dtype) == np.float64
        else {"rtol": 1e-5, "atol": 1e-6}
    )
    seen_chunks.clear()
    with resource_budget(
        max_mem="16KiB", slab_min_levels=1, slab_min_chunk_bytes="1KiB"
    ):
        budget_out = rg.regrid_values(arr, chunk_size="auto")
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(budget_out, ref, equal_nan=True, **tol)

    seen_chunks.clear()
    int_out = rg.regrid_values(arr, chunk_size=3)
    assert seen_chunks == [3, 3, 3, 1]
    np.testing.assert_allclose(int_out, ref, equal_nan=True, **tol)


@pytest.mark.parametrize("grid_name", ["F16", "O16"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spectral_filters_monolithic_auto_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    grid_name: str,
    dtype: np.dtype[Any],
) -> None:
    grid = parse_grid(grid_name)
    ntrunc = grid.n - 1
    nfields = 10
    arr = _make_grid_fields((2, 5), grid_name, np.dtype(dtype), seed=401)
    weights = np.linspace(1.0, 0.2, ntrunc + 1, dtype=np.float64)

    seen_chunks: list[int] = []
    backend = filters_spectral_mod._import_native_filter_backend()
    orig_fused = backend.spectral_filter_fused

    def _spy_fused(a: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        seen_chunks.append(int(a.shape[0]))
        return orig_fused(a, *args, **kwargs)

    monkeypatch.setattr(backend, "spectral_filter_fused", _spy_fused)

    # spectral_filter
    ref_filt = spectral_filter(arr, grid=grid, ntrunc=ntrunc, chunk_size=None)
    seen_chunks.clear()
    auto_filt = spectral_filter(arr, grid=grid, ntrunc=ntrunc, chunk_size="auto")
    assert seen_chunks == [nfields]
    np.testing.assert_array_equal(auto_filt, ref_filt)

    # spectral_filter_fused
    ref_fused = spectral_filter_fused(
        arr, grid=grid, ntrunc=ntrunc, weights=weights, chunk_size=None
    )
    seen_chunks.clear()
    auto_fused = spectral_filter_fused(
        arr, grid=grid, ntrunc=ntrunc, weights=weights, chunk_size="auto"
    )
    assert seen_chunks == [nfields]
    np.testing.assert_array_equal(auto_fused, ref_fused)

    tol = (
        {"rtol": 1e-11, "atol": 1e-12}
        if np.dtype(dtype) == np.float64
        else {"rtol": 1e-5, "atol": 1e-6}
    )
    # Bounded-memory streaming under ResourceBudget & explicit int chunk_size
    seen_chunks.clear()
    with resource_budget(
        max_mem="16KiB", slab_min_levels=1, slab_min_chunk_bytes="1KiB"
    ):
        budget_fused = spectral_filter_fused(
            arr, grid=grid, ntrunc=ntrunc, weights=weights, chunk_size="auto"
        )
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(budget_fused, ref_fused, equal_nan=True, **tol)

    seen_chunks.clear()
    int_fused = spectral_filter_fused(
        arr, grid=grid, ntrunc=ntrunc, weights=weights, chunk_size=4
    )
    assert seen_chunks == [4, 4, 2]
    np.testing.assert_allclose(int_fused, ref_fused, equal_nan=True, **tol)


@pytest.mark.parametrize("grid_name", ["F16", "O16"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_spectral_flux_divergence_monolithic_auto_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    grid_name: str,
    dtype: np.dtype[Any],
) -> None:
    grid = parse_grid(grid_name)
    nfields = 10
    fx = _make_grid_fields((2, 5), grid_name, np.dtype(dtype), seed=501)
    fy = _make_grid_fields((2, 5), grid_name, np.dtype(dtype), seed=502)

    seen_chunks: list[int] = []
    orig_eval = mass_corr_mod._eval_flux_div_kernel

    def _spy_eval(
        flat_in: dict[str, np.ndarray], *args: Any, **kwargs: Any
    ) -> dict[str, np.ndarray]:
        seen_chunks.append(int(flat_in["primary"].shape[0]))
        return orig_eval(flat_in, *args, **kwargs)

    monkeypatch.setattr(mass_corr_mod, "_eval_flux_div_kernel", _spy_eval)

    ref = spectral_flux_divergence(fx, fy, grid=grid, chunk_size=None)
    seen_chunks.clear()
    auto = spectral_flux_divergence(fx, fy, grid=grid, chunk_size="auto")
    assert seen_chunks == [nfields]
    np.testing.assert_array_equal(auto, ref)

    tol = (
        {"rtol": 1e-11, "atol": 1e-12}
        if np.dtype(dtype) == np.float64
        else {"rtol": 1e-5, "atol": 1e-6}
    )
    seen_chunks.clear()
    with resource_budget(
        max_mem="16KiB", slab_min_levels=1, slab_min_chunk_bytes="1KiB"
    ):
        budget_out = spectral_flux_divergence(fx, fy, grid=grid, chunk_size="auto")
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(budget_out, ref, equal_nan=True, **tol)

    seen_chunks.clear()
    int_out = spectral_flux_divergence(fx, fy, grid=grid, chunk_size=3)
    assert seen_chunks == [3, 3, 3, 1]
    np.testing.assert_allclose(int_out, ref, equal_nan=True, **tol)


def test_dask_streaming_preserved_with_auto() -> None:
    da = pytest.importorskip("dask.array")
    grid = parse_grid("F16")
    arr_np = _make_grid_fields((6,), "F16", np.dtype(np.float64), seed=601)
    arr_da = da.from_array(arr_np, chunks=(2, grid.nlat, grid.work_nlon))

    filt_da = spectral_filter(arr_da, grid=grid, ntrunc=grid.n - 1, chunk_size="auto")
    assert isinstance(filt_da, da.Array)
    np.testing.assert_allclose(
        filt_da.compute(),
        spectral_filter(arr_np, grid=grid, ntrunc=grid.n - 1, chunk_size=None),
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    div_da = spectral_flux_divergence(arr_da, arr_da, grid=grid, chunk_size="auto")
    assert isinstance(div_da, da.Array)
    np.testing.assert_allclose(
        div_da.compute(),
        spectral_flux_divergence(arr_np, arr_np, grid=grid, chunk_size=None),
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    rg = Regridder("F16", "O16", method="linear")
    reg_da = rg.regrid_values(arr_da, chunk_size="auto")
    assert isinstance(reg_da, da.Array)
    np.testing.assert_allclose(
        reg_da.compute(),
        rg.regrid_values(arr_np, chunk_size=None),
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


def test_regridder_data_array_linear_monolithic_auto_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    nfields = 10
    arr = _make_grid_fields((nfields,), "F16", np.dtype(np.float64), seed=701)
    da_in = xr.DataArray(
        arr,
        dims=("level", "lat", "lon"),
        coords={"level": np.arange(nfields)},
    )
    rg = Regridder("F16", "O16", method="linear")

    seen_chunks: list[int] = []
    ectrans = spectral_mod._import_native_backend()
    orig_regrid = ectrans.regrid

    def _spy_regrid(a: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        seen_chunks.append(int(a.shape[0]))
        return orig_regrid(a, *args, **kwargs)

    monkeypatch.setattr(ectrans, "regrid", _spy_regrid)

    ref = rg.regrid_data_array(da_in, chunk_size=None)
    seen_chunks.clear()
    auto = rg.regrid_data_array(da_in, chunk_size="auto")
    assert seen_chunks == [nfields]
    np.testing.assert_array_equal(auto.values, ref.values)

    seen_chunks.clear()
    with resource_budget(
        max_mem="16KiB", slab_min_levels=1, slab_min_chunk_bytes="1KiB"
    ):
        budget_out = rg.regrid_data_array(da_in, chunk_size="auto")
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(
        budget_out.values, ref.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )


def test_slab_overrides_and_low_ram_hardware_snapshot_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    grid = parse_grid("F16")
    nfields = 12
    coeffs = _make_coeffs(nfields, grid.n - 1, np.dtype(np.float64), seed=801)

    seen_chunks: list[int] = []
    ectrans = spectral_mod._import_native_backend()
    orig_synth = ectrans.synthesis

    def _spy_synth(a: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        seen_chunks.append(int(a.shape[0]))
        return orig_synth(a, *args, **kwargs)

    monkeypatch.setattr(ectrans, "synthesis", _spy_synth)

    ref = spectral_synthesis_chunks(
        coeffs, grid=grid, ntrunc=grid.n - 1, chunk_size=None
    )

    # slab_budget_fraction override triggers bounded slabbing
    seen_chunks.clear()
    with resource_budget(
        slab_budget_fraction=1e-6, slab_min_levels=1, slab_min_chunk_bytes="1KiB"
    ):
        frac_out = spectral_synthesis_chunks(
            coeffs, grid=grid, ntrunc=grid.n - 1, chunk_size="auto"
        )
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(frac_out, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    # FULLPOS_MIN_CHUNK_BYTES env override triggers bounded slabbing
    seen_chunks.clear()
    monkeypatch.setenv("FULLPOS_MIN_CHUNK_BYTES", "1KiB")
    with resource_budget(max_mem="16KiB", slab_min_levels=1):
        env_out = spectral_synthesis_chunks(
            coeffs, grid=grid, ntrunc=grid.n - 1, chunk_size="auto"
        )
    monkeypatch.delenv("FULLPOS_MIN_CHUNK_BYTES", raising=False)
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(env_out, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    # Low-RAM HardwareSnapshot fallback (no explicit budget) disables monolithic fast path
    import fullpos._resource_budget as rb_mod

    low_hw = SimpleNamespace(
        per_worker_available_bytes=16 * 1024,
        available_bytes=16 * 1024,
        total_bytes=16 * 1024,
        process_rss_bytes=0,
        logical_cpus=1,
        num_workers=1,
        policy="balanced",
        source="test",
    )
    seen_chunks.clear()
    monkeypatch.setattr(
        spectral_mod, "probe_hardware_snapshot", lambda *_a, **_kw: low_hw
    )
    monkeypatch.setattr(rb_mod, "probe_hardware_snapshot", lambda *_a, **_kw: low_hw)
    low_ram_out = spectral_synthesis_chunks(
        coeffs, grid=grid, ntrunc=grid.n - 1, chunk_size="auto"
    )
    assert len(seen_chunks) > 1
    assert max(seen_chunks) < nfields
    np.testing.assert_allclose(low_ram_out, ref, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_464_run_slabbed_batch_respects_operator_table_budget_and_synthesis_no_full_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from fullpos._resource_budget import OperatorCostProfile

    # 1. Both concrete and callable OperatorCostProfile must include fixed_table_bytes + output_state_bytes
    #    when deciding auto monolithic vs slabbing, and never discard eff_chunk_size.
    nfield = 8
    cols = 16
    itemsize = 8
    arr = np.arange(nfield * cols, dtype=np.float64).reshape((nfield, cols))
    # raw = 1024 B -> raw * 3 = 3072 B
    # avail * 0.5 = 8192 B: raw*3 (3072) <= 8192, but raw*3 + table + state (3072 + 12288 = 15360) > 8192.
    tight_hw = SimpleNamespace(
        per_worker_available_bytes=16384,
        available_bytes=16384,
        total_bytes=16384,
        process_rss_bytes=0,
        logical_cpus=1,
        num_workers=1,
        policy="balanced",
        source="test",
    )
    import fullpos._resource_budget as rb_mod

    monkeypatch.setattr(
        spectral_mod, "probe_hardware_snapshot", lambda *_a, **_kw: tight_hw
    )
    monkeypatch.setattr(rb_mod, "probe_hardware_snapshot", lambda *_a, **_kw: tight_hw)

    op = OperatorCostProfile(
        name="table_heavy",
        fixed_table_bytes=8192,
        scratch_bytes_per_unit=1024,
        output_state_bytes=4096,
        optimal_min_batch=1,
        optimal_max_batch=8,
        batch_axis_kind="level",
    )
    for op_arg in (op, lambda: op):
        seen: list[tuple[int, int]] = []

        def _run_chunk(
            start: int,
            stop: int,
            _seen: list[tuple[int, int]] = seen,
        ) -> np.ndarray:
            _seen.append((start, stop))
            return arr[start:stop] * 2.0

        with resource_budget(slab_min_levels=1, slab_min_chunk_bytes=128):
            out = spectral_mod._run_slabbed_batch(
                nfield,
                cols,
                itemsize,
                n_active_fields=1,
                chunk_size="auto",
                operator=op_arg,
                num_threads=None,
                run_chunk=_run_chunk,
                rust_self_chunked=True,
                input_arrays=(arr,),
                work_dtype=np.dtype(np.float64),
            )
        assert len(seen) > 1, f"expected slabbed dispatch for {op_arg!r}, got {seen}"
        np.testing.assert_array_equal(out, arr * 2.0)

    # 2. spectral_synthesis on non-contiguous input slices slabs without full upfront _ensure_work_contiguous copy.
    grid = parse_grid("F16")
    ntrunc = grid.n - 1
    full_c = _make_coeffs(8, ntrunc, np.dtype(np.float64), seed=901)
    # Create non-contiguous array by placing spectral axis first (moved = moveaxis(..., 0, -1) is non-contiguous).
    non_contig = np.ascontiguousarray(full_c.T)  # (nspec2, 8)
    assert not np.moveaxis(non_contig, 0, -1).flags.c_contiguous

    copy_shapes: list[tuple[int, ...]] = []
    orig_ensure = spectral_mod._ensure_work_contiguous

    def _spy_ensure(a: np.ndarray, work_dtype: np.dtype[Any]) -> np.ndarray:
        if not (a.dtype == work_dtype and a.flags.c_contiguous):
            copy_shapes.append(tuple(int(s) for s in a.shape))
        return orig_ensure(a, work_dtype)

    monkeypatch.setattr(spectral_mod, "_ensure_work_contiguous", _spy_ensure)
    ref_nc = spectral_synthesis(
        non_contig, grid=grid, ntrunc=ntrunc, axis=0, chunk_size=None
    )
    copy_shapes.clear()
    slab_nc = spectral_synthesis(
        non_contig, grid=grid, ntrunc=ntrunc, axis=0, chunk_size=3
    )
    assert copy_shapes
    assert all(s[0] <= 3 for s in copy_shapes), (
        f"unexpected full copy shapes: {copy_shapes}"
    )
    np.testing.assert_allclose(slab_nc, ref_nc, rtol=1e-11, atol=1e-12)
