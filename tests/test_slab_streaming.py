"""Tests for slab-chunked spectral synthesis, Regridder slab iteration, and accumulator streaming."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fullpos as fp
from fullpos._grid_utils import _horizontal_shape as _grid_shape
from fullpos.grids import parse_grid
from fullpos.interpolation.regridder import DEFAULT_CHUNK_SIZE
from fullpos.regridder import DEFAULT_CHUNK_SIZE as REGRIDDER_DEFAULT_CHUNK_SIZE
from fullpos.spectral import (
    iter_spectral_synthesis_slabs,
    iter_spectral_wind_synthesis_slabs,
    spectral_fit,
    spectral_synthesis,
    spectral_wind_synthesis,
)


def _build_hybrid_levels(nlev: int = 10) -> tuple[np.ndarray, np.ndarray]:
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.zeros(nlev + 1, dtype=np.float64)
    for k in range(nlev + 1):
        eta = k / nlev
        if k <= 2:
            ak[k] = 100.0 + eta * 12_000.0
            bk[k] = 0.0
        else:
            sig = (k - 2) / (nlev - 2)
            ak[k] = 2_500.0 * (1.0 - sig)
            bk[k] = 0.5 * sig + 0.5 * sig * sig
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _make_spectral_scalar(
    grid: str, nlev: int, *, ntrunc: int | None = None, dtype: Any = np.float64
) -> np.ndarray:
    g = parse_grid(grid)
    rng = np.random.default_rng(42)
    shape = (nlev, *_grid_shape(g))
    field = rng.normal(250.0, 12.0, size=shape).astype(dtype)
    return spectral_fit(field, grid=g, ntrunc=ntrunc)


def _make_spectral_vordiv(
    grid: str,
    nlev: int,
    *,
    ntrunc: int | None = None,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    g = parse_grid(grid)
    rng = np.random.default_rng(123)
    u = rng.normal(4.0, 6.0, size=(nlev, *_grid_shape(g))).astype(dtype)
    v = rng.normal(-2.0, 4.0, size=(nlev, *_grid_shape(g))).astype(dtype)
    vor, div = fp.spectral_vordiv(u, v, grid=g, ntrunc=ntrunc)
    return vor.astype(dtype), div.astype(dtype)


def test_slab_streaming_exports_and_lazy_import() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'fullpos._fullpos_rs' not in sys.modules\n"
        "for sym in ('resolve_slab_chunk_size', 'iter_spectral_synthesis_slabs', 'iter_spectral_wind_synthesis_slabs'):\n"
        "    assert sym in fullpos.__all__, sym\n"
        "    assert hasattr(fullpos, sym), sym\n"
        "from fullpos import spectral\n"
        "assert 'iter_spectral_synthesis_slabs' in spectral.__all__\n"
        "assert 'iter_spectral_wind_synthesis_slabs' in spectral.__all__\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert REGRIDDER_DEFAULT_CHUNK_SIZE == 64
    assert DEFAULT_CHUNK_SIZE == 64


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("grid", ["F8", "O8"])
def test_iter_spectral_synthesis_slabs_bottom_up_vertical_interp_parity(
    grid: str,
    dtype: Any,
) -> None:
    nlev = 10
    coeffs = _make_spectral_scalar(grid, nlev, dtype=dtype)
    ak, bk = _build_hybrid_levels(nlev)

    g = parse_grid(grid)
    rng = np.random.default_rng(7)
    ps = (100_000.0 + 3_000.0 * rng.normal(size=_grid_shape(g))).astype(np.float64)
    target_pressures = np.array([20_000.0, 50_000.0, 85_000.0], dtype=np.float64)

    # Monolithic baseline
    full_t = spectral_synthesis(coeffs, grid=g, chunk_size=None)
    assert full_t.dtype == np.dtype(dtype)
    acc_mono = fp.StreamingVerticalInterpAccumulator.hybrid(
        "ppt",
        ak,
        bk,
        ps,
        target_pressures,
        input_itemsize=np.dtype(dtype).itemsize,
    )
    acc_mono.update(0, nlev, full_t)
    ref = acc_mono.finalize(consume=True)

    # Bottom-up slab streaming into StreamingVerticalInterpAccumulator
    acc = fp.StreamingVerticalInterpAccumulator.hybrid(
        "ppt",
        ak,
        bk,
        ps,
        target_pressures,
        input_itemsize=np.dtype(dtype).itemsize,
    )
    seen_ranges: list[tuple[int, int]] = []
    for k_start, k_stop, slab in iter_spectral_synthesis_slabs(
        coeffs,
        grid=g,
        chunk_size=3,
        bottom_up=True,
        num_threads=1,
    ):
        assert slab.dtype == np.dtype(dtype)
        assert slab.shape == (k_stop - k_start, *_grid_shape(g))
        seen_ranges.append((k_start, k_stop))
        acc.update(k_start, k_stop, slab)

    assert seen_ranges == [(7, 10), (4, 7), (1, 4), (0, 1)]
    out = acc.finalize(consume=True)
    assert out.dtype == np.dtype(dtype)
    assert out.shape == (g.size, target_pressures.size)
    tol = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("chunk_spec", ["auto", 3, None])
def test_spectral_synthesis_and_wind_chunk_modes_parity(chunk_spec: Any) -> None:
    for grid in ("F8", "O8"):
        coeffs = _make_spectral_scalar(grid, 7, dtype=np.float64)
        ref = spectral_synthesis(coeffs, grid=grid, chunk_size=None)
        got = spectral_synthesis(
            coeffs, grid=grid, chunk_size=chunk_spec, num_threads=1
        )
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

        for dtype in (np.float64, np.float32):
            vor, div = _make_spectral_vordiv(grid, 7, dtype=dtype)
            u_ref, v_ref = spectral_wind_synthesis(vor, div, grid=grid, chunk_size=None)
            u_got, v_got = spectral_wind_synthesis(
                vor,
                div,
                grid=grid,
                chunk_size=chunk_spec,
                num_threads=1,
            )
            assert u_got.dtype == np.dtype(dtype)
            assert v_got.dtype == np.dtype(dtype)
            tol = 1e-13 if dtype == np.float64 else 1e-6
            np.testing.assert_allclose(u_got, u_ref, rtol=tol, atol=tol)
            np.testing.assert_allclose(v_got, v_ref, rtol=tol, atol=tol)


def test_spectral_slab_iterators_axis_and_single_level_edge_cases() -> None:
    # Leading-dim axis != -1: (nspec2, nlev) with axis=0 and (2, nspec2, nlev) with axis=1
    coeffs = _make_spectral_scalar("F8", 5, dtype=np.float32)
    ref = spectral_synthesis(coeffs, grid="F8", chunk_size=None)

    coeffs_t = np.swapaxes(coeffs, 0, 1)  # (nspec2, nlev)
    slabs_t = list(
        iter_spectral_synthesis_slabs(
            coeffs_t, grid="F8", axis=0, chunk_size=2, bottom_up=False
        )
    )
    assert [(s, e) for s, e, _ in slabs_t] == [(0, 2), (2, 4), (4, 5)]
    recon_t = np.concatenate([slab for _, _, slab in slabs_t], axis=0)
    assert recon_t.dtype == np.float32
    np.testing.assert_allclose(recon_t, ref, rtol=1e-6, atol=1e-6)

    coeffs_3d = np.stack([coeffs, coeffs * 0.5], axis=0)  # (2, 5, nspec2)
    coeffs_3d_mid = np.swapaxes(coeffs_3d, 1, 2)  # (2, nspec2, 5)
    ref_3d = spectral_synthesis(coeffs_3d_mid, grid="F8", axis=1, chunk_size=None)
    slabs_3d = list(
        iter_spectral_synthesis_slabs(coeffs_3d_mid, grid="F8", axis=1, chunk_size=1)
    )
    assert [(s, e) for s, e, _ in slabs_3d] == [(0, 1), (1, 2)]
    recon_3d = np.concatenate([slab for _, _, slab in slabs_3d], axis=0)
    # Note: axis=1 was moved to trailing -> leading is (time=2, nlev=5); match reordered ref
    np.testing.assert_allclose(recon_3d, ref_3d, rtol=1e-6, atol=1e-6)

    # nlev == 1 and 1D single-vector
    single_2d = coeffs[:1]
    single_slabs = list(
        iter_spectral_synthesis_slabs(single_2d, grid="F8", chunk_size="auto")
    )
    assert len(single_slabs) == 1
    assert single_slabs[0][:2] == (0, 1)
    assert single_slabs[0][2].shape == (1, *_grid_shape(parse_grid("F8")))

    single_1d = coeffs[0]
    slabs_1d = list(
        iter_spectral_synthesis_slabs(single_1d, grid="F8", chunk_size="auto")
    )
    assert len(slabs_1d) == 1
    assert slabs_1d[0][:2] == (0, 1)
    assert slabs_1d[0][2].shape == _grid_shape(parse_grid("F8"))

    # Wind iterator axis=0 & nlev==1
    vor, div = _make_spectral_vordiv("O8", 5, dtype=np.float32)
    u_ref, v_ref = spectral_wind_synthesis(vor, div, grid="O8", chunk_size=None)
    wind_slabs = list(
        iter_spectral_wind_synthesis_slabs(
            vor.T,
            div.T,
            grid="O8",
            axis=0,
            chunk_size=2,
            bottom_up=True,
        )
    )
    assert [(s, e) for s, e, _, _ in wind_slabs] == [(3, 5), (1, 3), (0, 1)]
    u_recon = np.concatenate([u for _, _, u, _ in reversed(wind_slabs)], axis=0)
    v_recon = np.concatenate([v for _, _, _, v in reversed(wind_slabs)], axis=0)
    np.testing.assert_allclose(u_recon, u_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(v_recon, v_ref, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="same shape"):
        iter_spectral_wind_synthesis_slabs(vor, div[:4], grid="O8")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["linear", "bilinear"])
def test_wind_slabs_plus_regridder_slabs_into_ivt_accumulator_parity(
    method: str,
    dtype: Any,
    tmp_path: Path,
) -> None:
    nlev = 9
    src_grid = "O8"
    tgt_grid = "F16"
    g_src = parse_grid(src_grid)
    g_tgt = parse_grid(tgt_grid)
    ak, bk = _build_hybrid_levels(nlev)

    vor, div = _make_spectral_vordiv(src_grid, nlev, dtype=dtype)
    q_coeffs = _make_spectral_scalar(src_grid, nlev, dtype=dtype)
    q_src = (
        np.abs(spectral_synthesis(q_coeffs, grid=g_src, chunk_size=None)).astype(dtype)
        * 1e-4
    )

    rng = np.random.default_rng(99)
    ps = (99_000.0 + 2_000.0 * rng.normal(size=_grid_shape(g_tgt))).astype(np.float64)

    rg = fp.Regridder(g_src, g_tgt, method=method)
    assert rg.chunk_size == "auto"

    # Monolithic baseline
    u_src_full, v_src_full = spectral_wind_synthesis(
        vor, div, grid=g_src, chunk_size=None
    )
    u_tgt_full = rg.regrid_values(u_src_full, chunk_size=None)
    v_tgt_full = rg.regrid_values(v_src_full, chunk_size=None)
    q_tgt_full = rg.regrid_values(q_src, chunk_size=None)
    ref_uq, ref_vq, ref_ivt = fp.diagnose_ivt(
        q_tgt_full,
        u_tgt_full,
        v_tgt_full,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
    )

    # Zero-3D-intermediate chained slab streaming:
    # iter_spectral_wind_synthesis_slabs -> Regridder.iter_regrid_slabs -> StreamingColumnIntegralAccumulator
    acc = fp.StreamingColumnIntegralAccumulator.hybrid(
        "ivt",
        ak,
        bk,
        ps,
        input_itemsize=u_tgt_full.dtype.itemsize,
    )
    wind_iter = iter_spectral_wind_synthesis_slabs(vor, div, grid=g_src, chunk_size=4)
    q_iter = rg.iter_regrid_slabs(q_src, chunk_size=4)
    for (k0, k1, u_slab, v_slab), (qk0, qk1, q_slab) in zip(
        wind_iter, q_iter, strict=True
    ):
        assert (k0, k1) == (qk0, qk1)
        assert u_slab.dtype == np.dtype(dtype)
        assert v_slab.dtype == np.dtype(dtype)
        u_regrid = rg.regrid_values(u_slab, chunk_size=None)
        v_regrid = rg.regrid_values(v_slab, chunk_size=None)
        assert u_regrid.dtype == u_tgt_full.dtype
        assert v_regrid.dtype == v_tgt_full.dtype
        assert q_slab.dtype == q_tgt_full.dtype
        acc.update_ivt(k0, k1, q_slab, u_regrid, v_regrid)

    got_uq, got_vq, got_ivt = acc.finalize(consume=True)
    tol = 1e-11 if u_tgt_full.dtype == np.float64 else 1e-4
    tgt_shape = _grid_shape(g_tgt)
    np.testing.assert_allclose(got_uq.reshape(tgt_shape), ref_uq, rtol=tol, atol=tol)
    np.testing.assert_allclose(got_vq.reshape(tgt_shape), ref_vq, rtol=tol, atol=tol)
    np.testing.assert_allclose(got_ivt.reshape(tgt_shape), ref_ivt, rtol=tol, atol=tol)

    # Also verify preloaded .fpw CSR mmap Regridder.iter_regrid_slabs
    if method == "bilinear":
        fpw_path = tmp_path / "weights.fpw"
        rg.save_weights(fpw_path)
        rg_fpw = fp.Regridder.from_weights(fpw_path)
        assert rg_fpw.chunk_size == "auto"
        fpw_slabs = list(rg_fpw.iter_regrid_slabs(q_src, chunk_size=3, bottom_up=True))
        assert [(s, e) for s, e, _ in fpw_slabs] == [(6, 9), (3, 6), (0, 3)]
        q_fpw_recon = np.concatenate([s for _, _, s in reversed(fpw_slabs)], axis=0)
        np.testing.assert_allclose(q_fpw_recon, q_tgt_full, rtol=tol, atol=tol)
        rg_fpw.close()


def test_regridder_iter_regrid_slabs_axis_and_xarray() -> None:
    xr = pytest.importorskip("xarray")
    g_src = parse_grid("F8")
    g_tgt = parse_grid("F12")
    rng = np.random.default_rng(17)
    arr_3d = rng.normal(size=(5, *_grid_shape(g_src))).astype(np.float32)

    rg = fp.Regridder(g_src, g_tgt, method="bilinear")
    ref = rg.regrid_values(arr_3d, chunk_size=None)

    # Leading dim at last axis: (nlat, nlon, nlev) with axis=(0, 1)
    arr_lat_lon_lev = np.moveaxis(arr_3d, 0, -1)
    slabs = list(
        rg.iter_regrid_slabs(arr_lat_lon_lev, axis=(0, 1), chunk_size=2, num_threads=1)
    )
    assert [(s, e) for s, e, _ in slabs] == [(0, 2), (2, 4), (4, 5)]
    recon = np.concatenate([slab for _, _, slab in slabs], axis=0)
    assert recon.dtype == np.float32
    np.testing.assert_allclose(recon, ref, rtol=1e-6, atol=1e-6)

    # Single level (nlev == 1) and empty leading dim
    slabs_1 = list(rg.iter_regrid_slabs(arr_3d[:1], chunk_size="auto"))
    assert len(slabs_1) == 1 and slabs_1[0][:2] == (0, 1)
    np.testing.assert_allclose(slabs_1[0][2], ref[:1], rtol=1e-6, atol=1e-6)
    assert list(rg.iter_regrid_slabs(arr_3d[:0])) == []

    # xarray.DataArray with transposed horizontal dims
    lats = fp.grid_latitudes(g_src)
    lons = fp.grid_longitudes(g_src)
    da = xr.DataArray(
        arr_lat_lon_lev,
        dims=("latitude", "longitude", "level"),
        coords={"latitude": lats, "longitude": lons, "level": np.arange(5)},
    )
    da_slabs = list(rg.iter_regrid_slabs(da, chunk_size=2))
    assert [(s, e) for s, e, _ in da_slabs] == [(0, 2), (2, 4), (4, 5)]
    np.testing.assert_allclose(
        np.concatenate([slab for _, _, slab in da_slabs], axis=0),
        ref,
        rtol=1e-6,
        atol=1e-6,
    )


def test_stream_regrid_chunk_size_auto_and_accumulator_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    monkeypatch.delenv("FULLPOS_SLAB_LEVELS", raising=False)
    monkeypatch.delenv("FULLPOS_SLAB_TARGET_BYTES", raising=False)
    monkeypatch.delenv("FULLPOS_MIN_CHUNK_BYTES", raising=False)

    nlev = 12
    g_src = parse_grid("F8")
    g_tgt = parse_grid("F12")
    ak, bk = _build_hybrid_levels(nlev)
    rng = np.random.default_rng(31)
    q = np.abs(rng.normal(0.005, 0.001, size=(nlev, *_grid_shape(g_src)))).astype(
        np.float64
    )
    ps = np.full(_grid_shape(g_tgt), 100_000.0, dtype=np.float64)

    da = xr.DataArray(
        q,
        dims=("level", "latitude", "longitude"),
        coords={
            "level": np.arange(nlev),
            "latitude": fp.grid_latitudes(g_src),
            "longitude": fp.grid_longitudes(g_src),
        },
        name="q",
    )

    acc_plan = fp.StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps)
    # Force slab policy to chunk even small grids via slab_min_chunk_bytes=1 and slab_min_levels=2, slab_max_levels=4
    with fp.resource_budget(
        slab_min_chunk_bytes=1,
        slab_target_bytes=8 * 1024,
        slab_min_levels=2,
        slab_max_levels=4,
    ):
        plan = fp.plan_stream_regrid(
            da,
            target_grid=g_tgt,
            method="bilinear",
            accumulator=acc_plan,
            chunk_size="auto",
        )
        assert plan.vertical_chunk_levels is not None
        assert 1 <= plan.vertical_chunk_levels <= 4
        assert plan.batch_sizes["level"] <= 4

    seen_batches: list[int] = []
    acc_run = fp.StreamingColumnIntegralAccumulator.hybrid("tcwv", ak, bk, ps)
    cursor = [0]

    def _vfn(chunk_da: Any) -> Any:
        cl = int(chunk_da.sizes["level"])
        seen_batches.append(cl)
        k0 = cursor[0]
        k1 = k0 + cl
        cursor[0] = k1
        acc_run.update_scalar(k0, k1, np.asarray(chunk_da.values))
        return chunk_da

    with fp.resource_budget(
        slab_min_chunk_bytes=1,
        slab_target_bytes=8 * 1024,
        slab_min_levels=2,
        slab_max_levels=4,
    ):
        out_auto = fp.stream_regrid(
            da,
            target_grid=g_tgt,
            method="bilinear",
            accumulator=acc_run,
            chunk_size="auto",
            vertical_fn=_vfn,
        )

    assert all(1 <= b <= 4 for b in seen_batches)
    assert sum(seen_batches) == nlev

    out_mono = fp.stream_regrid(
        da, target_grid=g_tgt, method="bilinear", chunk_size=None
    )
    out_int = fp.stream_regrid(da, target_grid=g_tgt, method="bilinear", chunk_size=3)
    np.testing.assert_allclose(out_auto.values, out_mono.values, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(out_int.values, out_mono.values, rtol=1e-13, atol=1e-13)

    ref_tcwv = fp.diagnose_tcwv(
        out_mono.values,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
    )
    np.testing.assert_allclose(
        acc_run.finalize(consume=True).reshape(_grid_shape(g_tgt)), ref_tcwv, rtol=1e-12
    )
