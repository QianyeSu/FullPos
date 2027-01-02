"""Deterministic small-grid streaming memory and budget scaling regression tests."""

from __future__ import annotations

import gc
import math
import sys
import tracemalloc

import numpy as np

sys.dont_write_bytecode = True


def _measure_tracemalloc_peak_bytes(fn) -> tuple[object, int]:
    """Run ``fn()`` under tracemalloc after GC and return ``(result, peak_bytes)``."""
    gc.collect()
    tracemalloc.start()
    try:
        result = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        gc.collect()
    return result, peak


def test_resolve_slab_chunk_size_scales_monotonically_with_budget() -> None:
    from fullpos._resource_budget import (
        PlannerPolicy,
        ResourceBudget,
        resolve_slab_chunk_size,
    )

    policy = PlannerPolicy(
        slab_min_chunk_bytes=1,
        slab_target_bytes=512 * 1024 * 1024,
        slab_budget_fraction=0.25,
        slab_min_levels=1,
        slab_max_levels=64,
    )
    ncol = 1_843_200
    nlev = 137

    k_by_mem = [
        resolve_slab_chunk_size(
            nlev,
            ncol,
            8,
            budget=ResourceBudget(max_mem=limit, policy=policy),
        )
        for limit in ("4 GiB", "2 GiB", "512 MiB", "128 MiB")
    ]
    assert all(1 <= k <= 64 for k in k_by_mem)
    assert k_by_mem[0] >= k_by_mem[1] >= k_by_mem[2] >= k_by_mem[3]
    assert k_by_mem[0] > k_by_mem[-1]

    # Doubling active fields per level cuts permissible slab depth by ~half.
    k_scalar = resolve_slab_chunk_size(
        nlev,
        ncol,
        8,
        n_active_fields=1,
        budget=ResourceBudget(max_mem="1 GiB", policy=policy),
    )
    k_vector = resolve_slab_chunk_size(
        nlev,
        ncol,
        8,
        n_active_fields=2,
        budget=ResourceBudget(max_mem="1 GiB", policy=policy),
    )
    assert k_vector <= max(1, k_scalar // 2)

    # Bound check against explicit slab_min_levels / slab_max_levels.
    bounded = PlannerPolicy(
        slab_min_chunk_bytes=1,
        slab_target_bytes=512 * 1024 * 1024,
        slab_budget_fraction=0.25,
        slab_min_levels=4,
        slab_max_levels=16,
    )
    k_clamped_low = resolve_slab_chunk_size(
        nlev,
        ncol,
        8,
        budget=ResourceBudget(max_mem="64 MiB", policy=bounded),
    )
    k_clamped_high = resolve_slab_chunk_size(
        nlev,
        ncol,
        8,
        budget=ResourceBudget(max_mem="16 GiB", policy=bounded),
    )
    assert 1 <= k_clamped_low <= k_clamped_high <= 16


def test_plan_vertical_chunk_levels_shrinks_working_set_under_tight_budget() -> None:
    from fullpos._vertical.streaming import plan_vertical_chunk_levels

    estimate = {
        "nlev": 137,
        "state_bytes": 16 * 1024 * 1024,
        "per_level_input_bytes": 128 * 1024 * 1024,
        "tile_scratch_bytes": 8 * 1024 * 1024,
    }
    mem_override = {
        "total_bytes": 128 * 1024**3,
        "available_bytes": 64 * 1024**3,
        "logical_cpus": 8,
    }

    plans = [
        plan_vertical_chunk_levels(
            None,
            task_count=1,
            threads_per_worker=2,
            max_mem=limit,
            prefetch_buffers=1,
            clamp_low_ram=False,
            mem_info_override=mem_override,
            _memory_estimate=estimate,
        )
        for limit in ("8 GiB", "2 GiB", "512 MiB")
    ]
    levels = [int(p.vertical_chunk_levels or 1) for p in plans]
    rss_est = [int(p.estimated_total_rss_bytes) for p in plans]

    assert levels[0] >= levels[1] >= levels[2]
    assert levels[0] > levels[2]
    assert rss_est[0] >= rss_est[1] >= rss_est[2]
    assert rss_est[0] > rss_est[2]


def test_spectral_slab_iterator_bounds_per_slab_and_tracemalloc_peak() -> None:
    import fullpos as fp

    ntrunc = 15
    nspec2 = (ntrunc + 1) * (ntrunc + 2)
    nfld = 48
    rng = np.random.default_rng(126)
    coeffs = rng.normal(0.0, 1.0, size=(nfld, nspec2)).astype(np.float64) * 1e-3

    def _run_slabs(chunk_size: int) -> tuple[float, int, list[int]]:
        total_sq = 0.0
        max_bytes = 0
        depths: list[int] = []
        for k_start, k_stop, slab in fp.iter_spectral_synthesis_slabs(
            coeffs,
            grid="O32",
            ntrunc=ntrunc,
            axis=-1,
            chunk_size=chunk_size,
            reuse_buffer=True,
            num_threads=1,
        ):
            depths.append(k_stop - k_start)
            assert slab.shape[0] == k_stop - k_start
            max_bytes = max(max_bytes, int(slab.nbytes))
            total_sq += float(np.sum(slab * slab))
        return total_sq, max_bytes, depths

    (sum_small, bytes_small, depths_small), peak_small = (
        _measure_tracemalloc_peak_bytes(lambda: _run_slabs(4))
    )
    (sum_large, bytes_large, depths_large), peak_large = (
        _measure_tracemalloc_peak_bytes(lambda: _run_slabs(24))
    )

    assert math.isclose(sum_small, sum_large, rel_tol=1e-12, abs_tol=1e-12)
    assert all(d <= 4 for d in depths_small)
    assert max(depths_large) == 24
    assert bytes_small <= bytes_large // 4
    assert peak_small < peak_large


def test_streaming_column_integral_chunked_bounds_peak_and_matches_monolithic() -> None:
    import fullpos as fp

    nlev = 48
    ncol = 4096
    ak = np.linspace(0.0, 10_000.0, nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64) ** 1.4
    ps = np.full(ncol, 101_325.0, dtype=np.float64)

    col_phase = np.linspace(0.0, 2.0 * math.pi, ncol, dtype=np.float64)
    lev_phase = np.linspace(0.1, 1.7, nlev, dtype=np.float64)

    def _run_monolithic() -> np.ndarray:
        full_field = np.sin(col_phase[None, :] + lev_phase[:, None]) + 2.0
        return fp.column_integral(
            full_field,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            axis=0,
            num_threads=1,
        )

    full_field_nbytes = nlev * ncol * 8
    chunk_depth = 4

    def _run_chunked() -> tuple[np.ndarray, int]:
        acc = fp.StreamingColumnIntegralAccumulator.hybrid(
            "generic", ak, bk, ps, vertical_axis=0
        )
        max_chunk_nbytes = 0
        for k_start in range(0, nlev, chunk_depth):
            k_stop = min(nlev, k_start + chunk_depth)
            chunk = np.sin(col_phase[None, :] + lev_phase[k_start:k_stop, None]) + 2.0
            max_chunk_nbytes = max(max_chunk_nbytes, int(chunk.nbytes))
            acc.update_scalar(k_start, k_stop, chunk)
            del chunk
        return acc.finalize(), max_chunk_nbytes

    ref_out, mono_peak = _measure_tracemalloc_peak_bytes(_run_monolithic)
    (stream_out, max_chunk_bytes), stream_peak = _measure_tracemalloc_peak_bytes(
        _run_chunked
    )

    np.testing.assert_allclose(stream_out, ref_out, rtol=1e-12, atol=1e-12)
    assert max_chunk_bytes <= full_field_nbytes // (nlev // chunk_depth)
    assert stream_peak < mono_peak


def test_ptype_auto_streams_under_tight_resource_budget_via_planner(
    monkeypatch,
) -> None:
    import importlib

    import pytest

    xr = pytest.importorskip("xarray")
    from fullpos._resource_budget import PlannerPolicy, ResourceBudget, resource_budget

    vs = importlib.import_module("fullpos._vertical.streaming")
    vw = importlib.import_module("fullpos._vertical.weather")

    nlev, ny, nx = 16, 4, 4
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    t_3d = np.full((nlev, ny, nx), 270.0, dtype=np.float64)
    sp_2d = np.full((ny, nx), 100_000.0, dtype=np.float64)
    t_da = xr.DataArray(t_3d, dims=("hybrid", "y", "x"))
    sp_da = xr.DataArray(sp_2d, dims=("y", "x"))

    assert not vw._resolve_eager_streaming_plan(
        t_3d.shape,
        axis=0,
        itemsize=8,
        chunks=None,
        auto_stream=None,
        n_3d_fields=1,
        name="diagnose_precipitation_type",
    )[0]
    assert not vw._resolve_vertical_streaming_plan(
        t_da,
        vdim="hybrid",
        chunks=None,
        auto_stream=None,
        n_3d_fields=1,
        name="diagnose_precipitation_type",
    )[0]

    calls: list[str] = []

    class _FakeAcc:
        @classmethod
        def hybrid(cls, *args, **kwargs):
            return cls()

    def _fake_fn(arr, *a, axis=0, **kw):
        norm_ax = axis % arr.ndim
        return np.zeros(arr.shape[:norm_ax] + arr.shape[norm_ax + 1 :], dtype=np.int32)

    monkeypatch.setattr(vw, "_native_fn", lambda name: _fake_fn)
    monkeypatch.setattr(vs, "StreamingPrecipitationTypeAccumulator", _FakeAcc)

    def _fake_stream(acc, *, nlev: int, **kwargs):
        calls.append("stream")
        return np.ones(ny * nx, dtype=np.float64)

    monkeypatch.setattr(vw, "_run_early_exit_hybrid_stream", _fake_stream)

    tight = ResourceBudget(
        max_mem=4096,
        policy=PlannerPolicy(
            slab_min_chunk_bytes=1, slab_budget_fraction=0.25, high_watermark_ratio=0.25
        ),
    )
    with resource_budget(tight):
        out_np = vw.diagnose_precipitation_type(
            t_3d, ak=ak, bk=bk, surface_pressure=sp_2d, axis=0, use_wet_bulb=False
        )
        out_xr = vw.diagnose_precipitation_type(
            t_da,
            hybrid_coefficients=(ak, bk),
            surface_pressure=sp_da,
            use_wet_bulb=False,
        )
        out_off = vw.diagnose_precipitation_type(
            t_3d,
            ak=ak,
            bk=bk,
            surface_pressure=sp_2d,
            axis=0,
            auto_stream=False,
            use_wet_bulb=False,
        )

    assert calls == ["stream", "stream"]
    assert np.all(out_np == 1) and np.all(out_xr.values == 1) and np.all(out_off == 0)


def test_wind_gust_3d_broadcasts_scalar_surface_options(monkeypatch) -> None:
    import importlib

    import pytest

    xr = pytest.importorskip("xarray")

    vs = importlib.import_module("fullpos._vertical.streaming")
    vw = importlib.import_module("fullpos._vertical.weather")

    captured: list[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ] = []

    class _FakeGustAcc:
        @classmethod
        def hybrid(cls, ak, bk, ps, u10, v10, **kwargs):
            captured.append(
                (
                    ps,
                    u10,
                    kwargs.get("roughness_length"),
                    kwargs.get("convective_precip"),
                )
            )
            return cls()

    monkeypatch.setattr(vw, "_native_fn", lambda name: lambda *a, **kw: None)
    monkeypatch.setattr(vs, "StreamingWindGustAccumulator", _FakeGustAcc)
    monkeypatch.setattr(
        vw, "_run_early_exit_hybrid_stream", lambda acc, **kw: np.full(12, 9.0)
    )

    nlev, ny, nx = 4, 3, 4
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    u = np.full((nlev, ny, nx), 10.0, dtype=np.float64)
    v = np.full((nlev, ny, nx), 2.0, dtype=np.float64)
    sp = np.full((ny, nx), 100_000.0, dtype=np.float64)
    u10 = np.full((ny, nx), 6.0, dtype=np.float64)

    out_np = vw.diagnose_wind_gust(
        u10,
        u=u,
        v=v,
        ak=ak,
        bk=bk,
        surface_pressure=sp,
        axis=0,
        roughness_length=0.05,
        convective_precip=5e-4,
        auto_stream=True,
    )
    ds = xr.Dataset(
        {
            "u": xr.DataArray(u, dims=("hybrid", "y", "x")),
            "v": xr.DataArray(v, dims=("hybrid", "y", "x")),
            "u10": xr.DataArray(u10, dims=("y", "x")),
            "sp": xr.DataArray(sp, dims=("y", "x")),
            "hyai": xr.DataArray(ak, dims=("nhalf",)),
            "hybi": xr.DataArray(bk, dims=("nhalf",)),
        }
    )
    out_xr = vw.diagnose_wind_gust(
        ds, roughness_length=0.05, convective_precip=5e-4, auto_stream=True
    )

    assert out_np.shape == (ny, nx) and out_xr.shape == (ny, nx)
    assert len(captured) == 2
    for ps_f, u10_f, z0_f, cp_f in captured:
        assert ps_f.shape == (ny * nx,) and u10_f.shape == (ny * nx,)
        assert z0_f is not None and z0_f.shape == (ny * nx,) and np.allclose(z0_f, 0.05)
        assert cp_f is not None and cp_f.shape == (ny * nx,) and np.allclose(cp_f, 5e-4)


def test_tropopause_auto_streams_under_tight_resource_budget_via_planner(
    monkeypatch,
) -> None:
    import importlib

    import pytest

    xr = pytest.importorskip("xarray")
    from fullpos._resource_budget import PlannerPolicy, ResourceBudget, resource_budget

    vs = importlib.import_module("fullpos._vertical.streaming")
    vt = importlib.import_module("fullpos._vertical.thermodynamics")

    nlev, ny, nx = 16, 4, 4
    ncol = ny * nx
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    t_da = xr.DataArray(
        np.full((nlev, ny, nx), 240.0, dtype=np.float64), dims=("hybrid", "y", "x")
    )
    q_da = xr.DataArray(
        np.full((nlev, ny, nx), 1e-4, dtype=np.float64), dims=("hybrid", "y", "x")
    )
    sp_da = xr.DataArray(
        np.full((ny, nx), 100_000.0, dtype=np.float64), dims=("y", "x")
    )
    orog_da = xr.DataArray(np.full((ny, nx), 500.0, dtype=np.float64), dims=("y", "x"))

    assert not vt._resolve_vertical_streaming_plan(
        t_da,
        vdim="hybrid",
        chunks=None,
        auto_stream=None,
        n_3d_fields=1,
        name="diagnose_tropopause",
    )[0]

    seen: list[tuple[int, bool, bool]] = []

    class _FakeTropoAcc:
        @classmethod
        def hybrid(cls, ak_a, bk_a, ps_a, **kwargs):
            seen.append(
                (
                    int(kwargs["mode"]),
                    kwargs.get("orog") is not None,
                    kwargs.get("config") is not None,
                )
            )
            return cls()

    def _fake_mono(t_flat, *a, **kw):
        b_ncol = t_flat.size // nlev
        return (
            np.zeros(b_ncol, dtype=np.int32),
            np.full(b_ncol, 25_000.0),
            np.full(b_ncol, 215.0),
            np.full(b_ncol, 100_000.0),
        )

    def _fake_stream(acc, *, nlev: int, **kwargs):
        return {
            "level_index": np.full(ncol, 5, dtype=np.int32),
            "pressure": np.full(ncol, 20_000.0),
            "temperature": np.full(ncol, 210.0),
            "geopotential": np.full(ncol, 110_000.0),
        }

    monkeypatch.setattr(vt, "_native_vertical_fn", lambda name: _fake_mono)
    monkeypatch.setattr(vs, "StreamingTropopauseAccumulator", _FakeTropoAcc)
    monkeypatch.setattr(vt, "_run_early_exit_hybrid_stream", _fake_stream)

    tight = ResourceBudget(
        max_mem=4096,
        policy=PlannerPolicy(
            slab_min_chunk_bytes=1, slab_budget_fraction=0.25, high_watermark_ratio=0.25
        ),
    )
    with resource_budget(tight):
        ds_wmo = vt.diagnose_tropopause(
            t_da,
            surface_pressure=sp_da,
            hybrid_coefficients=(ak, bk),
            orography_geopotential=orog_da,
            method="wmo",
            config={"wmo_lapse_rate": 0.0025},
        )
        ds_hum = vt.diagnose_tropopause(
            t_da,
            specific_humidity=q_da,
            surface_pressure=sp_da,
            hybrid_coefficients=(ak, bk),
            method="humidity",
        )
        ds_off = vt.diagnose_tropopause(
            t_da,
            surface_pressure=sp_da,
            hybrid_coefficients=(ak, bk),
            method="troplev",
            auto_stream=False,
        )

    assert seen == [(2, True, True), (1, False, False)]
    assert np.all(ds_wmo["level_index"].values == 5) and "geopotential" in ds_wmo
    assert np.all(ds_hum["level_index"].values == 5)
    assert np.all(ds_off["level_index"].values == 0)


def test_mixed_precision_streaming_chunk_update_avoids_whole_chunk_f64_copy() -> None:
    """Mixed f32/f64 chunk updates avoid whole-chunk Vec<f64> copies and match f64."""
    import os
    import subprocess

    nlev, nlat, nlon = 32, 128, 128
    ncol = nlat * nlon
    ak = np.linspace(0.0, 10_000.0, nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64) ** 1.4
    ps = np.full(ncol, 101_325.0, dtype=np.float64)
    phis = np.full(ncol, 120.0, dtype=np.float64)

    rng = np.random.default_rng(77)
    u32 = rng.normal(5.0, 4.0, size=(nlat, nlev, nlon)).astype(np.float32)
    v32 = rng.normal(-2.0, 3.0, size=(nlat, nlev, nlon)).astype(np.float32)
    q32 = rng.uniform(1e-4, 0.01, size=(nlat, nlev, nlon)).astype(np.float32)
    t32 = rng.uniform(220.0, 295.0, size=(nlat, nlev, nlon)).astype(np.float32)
    phi32 = rng.uniform(1_000.0, 120_000.0, size=(nlat, nlev, nlon)).astype(np.float32)
    t64 = t32.astype(np.float64)

    import fullpos as fp

    acc_mix = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, phis=phis)
    acc_mix.update(0, nlev, u32, v32, q32, t64, phi=phi32)
    mom_mix = acc_mix.finalize()

    acc_ref = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, phis=phis)
    acc_ref.update(
        0,
        nlev,
        u32.astype(np.float64),
        v32.astype(np.float64),
        q32.astype(np.float64),
        t64,
        phi=phi32.astype(np.float64),
    )
    mom_ref = acc_ref.finalize()
    for key in ("m_dry", "m_q", "m_h", "f_h_u", "f_ku"):
        np.testing.assert_allclose(
            mom_mix[key], mom_ref[key], rtol=1e-11, atol=1e-12, equal_nan=True
        )

    # On Linux, measure native Rust heap peak (VmHWM) in isolated subprocesses so
    # a single 32-level mixed chunk cannot hide whole-chunk Vec<f64> copies
    # (4 * 32 * 256 * 256 * 8 = 64 MiB if widened via as_f64_cow).
    if os.path.exists("/proc/self/status"):
        probe = (
            "import sys, numpy as np, fullpos as fp\n"
            "mode = sys.argv[1]\n"
            "nlev, nlat, nlon = 32, 256, 256\n"
            "ncol = nlat * nlon\n"
            "ak = np.linspace(0.0, 10000.0, nlev + 1, dtype=np.float64)\n"
            "bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64) ** 1.4\n"
            "ps = np.full(ncol, 101325.0, dtype=np.float64)\n"
            "u32 = np.ones((nlat, nlev, nlon), dtype=np.float32)\n"
            "v32 = np.ones((nlat, nlev, nlon), dtype=np.float32)\n"
            "q32 = np.full((nlat, nlev, nlon), 0.005, dtype=np.float32)\n"
            "t_arr = np.full((nlat, nlev, nlon), 270.0, dtype=np.float64 if mode == 'mixed' else np.float32)\n"
            "phi32 = np.full((nlat, nlev, nlon), 5000.0, dtype=np.float32)\n"
            "acc = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps)\n"
            "def hwm_kb():\n"
            "    with open('/proc/self/status', encoding='utf-8') as f:\n"
            "        for line in f:\n"
            "            if line.startswith('VmHWM:'):\n"
            "                return int(line.split()[1])\n"
            "    return 0\n"
            "before = hwm_kb()\n"
            "acc.update(0, nlev, u32, v32, q32, t_arr, phi=phi32)\n"
            "after = hwm_kb()\n"
            "print(after - before)\n"
        )
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "RAYON_NUM_THREADS": "1"}
        delta_f32_kb = int(
            subprocess.check_output(
                [sys.executable, "-B", "-c", probe, "f32"], text=True, env=env
            ).strip()
        )
        delta_mix_kb = int(
            subprocess.check_output(
                [sys.executable, "-B", "-c", probe, "mixed"], text=True, env=env
            ).strip()
        )
        # Whole-chunk Vec<f64> copy of 4 f32 fields would add ~65,536 KiB (64 MiB).
        # Zero-copy FloatSliceIn keeps mixed-precision delta well under 16 MiB above f32.
        assert delta_mix_kb - delta_f32_kb < 16 * 1024, (
            f"unexpected mixed-precision native heap growth: "
            f"mixed={delta_mix_kb} KiB vs f32={delta_f32_kb} KiB"
        )
