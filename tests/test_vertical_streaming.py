"""Tests for stateful cross-chunk vertical streaming accumulators (QianyeSu/FullPos#66)."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import numpy as np
import pytest

import fullpos as fp
from fullpos import _fullpos_rs as rs


def _build_hybrid_levels(nlev: int = 20) -> tuple[np.ndarray, np.ndarray]:
    ak = np.zeros(nlev + 1, dtype=np.float64)
    bk = np.zeros(nlev + 1, dtype=np.float64)
    for k in range(nlev + 1):
        eta = k / nlev
        if k <= 4:
            ak[k] = 100.0 + eta * 12_000.0
            bk[k] = 0.0
        else:
            sig = (k - 4) / (nlev - 4)
            ak[k] = 2_500.0 * (1.0 - sig)
            bk[k] = 0.5 * sig + 0.5 * sig * sig
    ak[0] = 0.0
    bk[0] = 0.0
    ak[-1] = 0.0
    bk[-1] = 1.0
    return ak, bk


def _synthetic_atmosphere(ncol: int = 8, nlev: int = 20) -> dict[str, np.ndarray]:
    ak, bk = _build_hybrid_levels(nlev)
    j = np.arange(ncol, dtype=np.float64)
    ps = 96_000.0 + 4_500.0 * np.sin(0.7 * j)
    orog = 1_500.0 + 800.0 * np.cos(0.4 * j)
    p_half = ak[None, :] + bk[None, :] * ps[:, None]
    p_mid = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
    sig = np.clip(p_mid / ps[:, None], 1e-3, 1.0)
    t = np.where(
        sig > 0.22,
        218.0 + 70.0 * (sig - 0.22) + 3.0 * np.sin(0.3 * j[:, None] + 4.0 * sig),
        218.0 + 18.0 * (0.22 - sig),
    )
    q = 0.015 * (sig**3) * (1.0 + 0.1 * np.cos(0.5 * j[:, None]))
    u = (
        5.0
        + 25.0 * (1.0 - sig)
        + 3.0 * np.sin(0.2 * np.arange(nlev)[None, :] + j[:, None])
    )
    v = -3.0 + 12.0 * (1.0 - sig) * np.cos(0.4 * j[:, None])
    return {
        "ak": ak,
        "bk": bk,
        "ps": ps,
        "orog": orog,
        "p_half": p_half,
        "p_mid": p_mid,
        "t": t,
        "q": q,
        "u": u,
        "v": v,
    }


def _bottom_up_ranges(nlev: int, cl: int) -> list[tuple[int, int]]:
    ranges = []
    stop = nlev
    while stop > 0:
        start = max(0, stop - cl)
        ranges.append((start, stop))
        stop = start
    return ranges


def test_lazy_imports_and_public_exports() -> None:
    code = (
        "import sys\n"
        "import fullpos\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'fullpos._fullpos_rs' not in sys.modules\n"
        "for sym in (\n"
        "    'StreamingMemoryEstimate', 'HydrostaticStreamState', 'ChunkSeamState',\n"
        "    'StreamingColumnIntegralAccumulator', 'StreamingBudgetAccumulator',\n"
        "    'finalize_budget', 'StreamingConservativeRemapAccumulator',\n"
        "    'StreamingVerticalInterpAccumulator', 'StreamingOceanVerticalAccumulator',\n"
        "    'StreamingFreezingLevelAccumulator', 'StreamingCloudBaseAccumulator',\n"
        "    'StreamingSrhAccumulator', 'StreamingWindGustAccumulator',\n"
        "    'StreamingPrecipitationTypeAccumulator', 'StreamingCapeCinAccumulator',\n"
        "    'StreamingTropopauseAccumulator', 'plan_vertical_chunk_levels',\n"
        "):\n"
        "    assert hasattr(fullpos, sym), sym\n"
        "    assert hasattr(fullpos.vertical, sym), sym\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("chunk_levels", [1, 4, 16, 20])
def test_column_integral_and_budget_streaming_parity(chunk_levels: int) -> None:
    d = _synthetic_atmosphere(ncol=8, nlev=20)
    ak, bk, ps, orog = d["ak"], d["bk"], d["ps"], d["orog"]
    t, q, u, v = d["t"], d["q"], d["u"], d["v"]
    nlev = ak.size - 1
    custom_tc = fp.ThermodynamicConstants(
        rd=287.058, rv=461.5, g=9.81, cp_dry=1004.7, lv=2.501e6
    )
    tc_dict = custom_tc.to_dict()

    # Baselines via fullpos.vertical full-column APIs
    ref_tcwv = fp.diagnose_tcwv(
        q,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=1,
        constants=custom_tc,
    )
    ref_uq, ref_vq, ref_ivt = fp.diagnose_ivt(
        q,
        u,
        v,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=1,
        constants=custom_tc,
    )
    ref_ce = fp.diagnose_column_energy(
        t,
        specific_humidity=q,
        u=u,
        v=v,
        orography_geopotential=orog,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=1,
        constants=custom_tc,
    )

    acc_tcwv = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", ak, bk, ps, constants=custom_tc, input_itemsize=8
    )
    # Default ThermodynamicConstants() / equivalent dict must coerce cleanly without AttributeError
    acc_default_tc = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", ak, bk, ps, constants=fp.ThermodynamicConstants(), input_itemsize=8
    )
    acc_eq_dict = fp.StreamingBudgetAccumulator.hybrid(
        ak, bk, ps, constants={"g": 9.80665}
    )
    assert acc_default_tc.ncol == 8 and acc_eq_dict.ncol == 8
    acc_ivt = fp.StreamingColumnIntegralAccumulator.hybrid(
        "ivt", ak, bk, ps, constants=custom_tc, input_itemsize=8
    )
    acc_ce = fp.StreamingColumnIntegralAccumulator.hybrid(
        "column_energy",
        ak,
        bk,
        ps,
        phis=orog,
        constants=custom_tc,
        has_q=True,
        has_ke=True,
        input_itemsize=8,
    )

    for ks, ke in _bottom_up_ranges(nlev, chunk_levels):
        acc_tcwv.update_scalar(ks, ke, q[:, ks:ke])
        acc_ivt.update_ivt(ks, ke, q[:, ks:ke], u[:, ks:ke], v[:, ks:ke])
        acc_ce.update_energy(
            ks, ke, t[:, ks:ke], q=q[:, ks:ke], u=u[:, ks:ke], v=v[:, ks:ke]
        )

    np.testing.assert_allclose(acc_tcwv.finalize(), ref_tcwv, rtol=1e-12, atol=1e-12)
    got_uq, got_vq, got_ivt = acc_ivt.finalize()
    np.testing.assert_allclose(got_uq, ref_uq, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_vq, ref_vq, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_ivt, ref_ivt, rtol=1e-12, atol=1e-12)
    got_ce = acc_ce.finalize()
    ref_dse, ref_mse, ref_ke = ref_ce
    np.testing.assert_allclose(got_ce["dse"], ref_dse, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(got_ce["mse"], ref_mse, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(got_ce["ke"], ref_ke, rtol=1e-12, atol=1e-6)

    # Native f32 StreamingBudgetAccumulator + closed-form (du, dv) vs explicit (u + du, v + dv) baseline
    du = 0.45 - 0.1 * np.arange(8, dtype=np.float64)
    dv = -0.3 + 0.05 * np.arange(8, dtype=np.float64)
    u32 = u.astype(np.float32)
    v32 = v.astype(np.float32)
    q32 = q.astype(np.float32)
    t32 = t.astype(np.float32)

    ref_b = fp.StreamingBudgetAccumulator.hybrid(
        ak, bk, ps, phis=orog, constants=custom_tc
    )
    ref_b.update(
        0,
        nlev,
        u32.astype(np.float64) + du[:, None],
        v32.astype(np.float64) + dv[:, None],
        q32.astype(np.float64),
        t32.astype(np.float64),
    )
    ref_m = ref_b.finalize()
    ref_fin = fp.finalize_budget(ref_m, np.zeros(8), np.zeros(8))

    b = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, phis=orog, constants=custom_tc)
    est = b.estimate_memory_bytes(chunk_levels)
    assert est.chunk_levels == chunk_levels
    assert est.ncol == 8 and est.nlev == nlev
    if chunk_levels < nlev:
        assert est.per_chunk_input_bytes < nlev * est.per_level_input_bytes

    for ks, ke in _bottom_up_ranges(nlev, chunk_levels):
        uc = np.ascontiguousarray(u32[:, ks:ke])
        vc = np.ascontiguousarray(v32[:, ks:ke])
        qc = np.ascontiguousarray(q32[:, ks:ke])
        tc_arr = np.ascontiguousarray(t32[:, ks:ke])
        assert uc.dtype == np.float32
        b.update(ks, ke, uc, vc, qc, tc_arr)

    got_m = b.finalize()
    got_fin = b.finalize_budget(du, dv)
    got_fin_fn = fp.finalize_budget(got_m, du, dv)
    for k in ("m_dry", "m_q", "m_lq", "m_h", "m_h_storage"):
        np.testing.assert_allclose(got_m[k], ref_m[k], rtol=1e-12, atol=1e-3, err_msg=k)
    for k in (
        "f_dry_u",
        "f_dry_v",
        "f_q_u",
        "f_q_v",
        "f_lq_u",
        "f_lq_v",
        "f_h_u",
        "f_h_v",
        "m_k",
        "f_ku",
        "f_kv",
        "f_total_u",
        "f_total_v",
        "m_total_storage",
    ):
        np.testing.assert_allclose(
            got_fin[k], ref_fin[k], rtol=1e-12, atol=1e-2, err_msg=k
        )
        np.testing.assert_allclose(
            got_fin_fn[k], ref_fin[k], rtol=1e-12, atol=1e-2, err_msg=k
        )

    # Pure-pressure mode with explicit p_half chunks
    bp = fp.StreamingBudgetAccumulator.pressure(
        8, nlev, reversed=False, phis=orog, constants=tc_dict
    )
    p_half = d["p_half"]
    for ks, ke in _bottom_up_ranges(nlev, chunk_levels):
        bp.update(
            ks,
            ke,
            u32[:, ks:ke],
            v32[:, ks:ke],
            q32[:, ks:ke],
            t32[:, ks:ke],
            p_half=p_half[:, ks : ke + 1],
        )
    got_bp = bp.finalize_budget(du, dv)
    np.testing.assert_allclose(got_bp["f_h_u"], got_fin["f_h_u"], rtol=1e-12, atol=1e-2)
    bp.reset()
    assert bp.levels_accumulated == 0 and not bp.is_complete


@pytest.mark.parametrize("chunk_levels", [1, 4, 16, 20])
def test_remap_and_interp_streaming_parity(chunk_levels: int) -> None:
    d = _synthetic_atmosphere(ncol=6, nlev=20)
    ak, bk, ps, orog = d["ak"], d["bk"], d["ps"], d["orog"]
    t, q, u, v = d["t"], d["q"], d["u"], d["v"]
    nlev = ak.size - 1

    # 1. Conservative remapping PPM
    tgt_half = np.array([0.0, 5_000.0, 20_000.0, 50_000.0, 80_000.0, 105_000.0])
    ref_cr = fp.vertical_conservative_remap(
        q,
        target_half_pressures=tgt_half,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=1,
        method="ppm",
        out_of_bounds="nan",
    )
    acc_cr = fp.StreamingConservativeRemapAccumulator.hybrid_to_pressures(
        ak, bk, ps, tgt_half, method="ppm", out_of_bounds="nan"
    )
    for ks in range(0, nlev, chunk_levels):
        ke = min(nlev, ks + chunk_levels)
        acc_cr.update(ks, ke, q[:, ks:ke])
    np.testing.assert_allclose(acc_cr.finalize(), ref_cr, rtol=1e-12, atol=1e-12)

    # 2. Vertical interpolation (PPQ, PPT, PPUV, PPGEOP including below-surface)
    tgt_p = np.array([25_000.0, 50_000.0, 85_000.0, 102_000.0])
    for mode, f0, f1 in [
        ("ppq", q, None),
        ("ppt", t, None),
        ("ppuv", u, v),
        ("ppgeop", t, None),
    ]:
        acc_v = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode, ak, bk, ps, tgt_p, orog=orog if mode == "ppgeop" else None
        )
        for ks, ke in _bottom_up_ranges(nlev, chunk_levels):
            acc_v.update(ks, ke, f0[:, ks:ke], f1[:, ks:ke] if f1 is not None else None)
        out = acc_v.finalize()
        if chunk_levels == 1:
            # Cross-compare full-column against chunk_levels=1
            acc_full = fp.StreamingVerticalInterpAccumulator.hybrid(
                mode, ak, bk, ps, tgt_p, orog=orog if mode == "ppgeop" else None
            )
            acc_full.update(0, nlev, f0, f1)
            ref = acc_full.finalize()
            if isinstance(out, tuple):
                np.testing.assert_allclose(out[0], ref[0], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(out[1], ref[1], rtol=1e-12, atol=1e-12)
            else:
                np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-9)


def test_ocean_and_weather_early_exit_streaming() -> None:
    # Ocean streaming depth PCHIP & conservative
    nz = 12
    ncol = 4
    z_half = np.linspace(0.0, 1200.0, nz + 1)
    z_mid = 0.5 * (z_half[:-1] + z_half[1:])
    dst_mid = np.array([125.0, 425.0, 900.0])
    vals = np.linspace(20.0, 4.0, nz)[None, :] + np.arange(ncol)[:, None]
    bdepth = np.full(ncol, 1150.0)
    ref_pchip = fp.ocean_vertical_interpolate(
        vals,
        target="depth",
        source_depth=z_mid,
        levels=dst_mid,
        method="pchip",
        bathymetry=bdepth,
        axis=1,
    )
    acc_oc = fp.StreamingOceanVerticalAccumulator.create(
        "depth", ncol, nz, dst_mid, bottom_depth=bdepth, method="pchip"
    )
    for ks in range(0, nz, 3):
        ke = min(nz, ks + 3)
        acc_oc.update(ks, ke, vals[:, ks:ke], z_mid[ks:ke])
    np.testing.assert_allclose(acc_oc.finalize(), ref_pchip, rtol=1e-12, atol=1e-12)

    # Early exit on FreezingLevel(lowest) & CloudBase
    d = _synthetic_atmosphere(ncol=4, nlev=20)
    ak, bk, ps = d["ak"], d["bk"], d["ps"]
    zs = d["orog"] / 9.80665
    t, q, u, v = d["t"], d["q"], d["u"], d["v"]
    cc = np.full_like(t, 0.05)
    cc[:, -3] = 0.9

    ref_cb = fp.diagnose_cloud_base(
        cc,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        temperature=t,
        specific_humidity=q,
        z_sfc=zs,
        base_threshold=0.5,
        ceiling_threshold=0.5,
        axis=1,
    )
    cb_acc = fp.StreamingCloudBaseAccumulator.hybrid(
        ak, bk, ps, z_sfc=zs, base_threshold=0.5, ceiling_threshold=0.5
    )
    fed = 0
    for ks, ke in _bottom_up_ranges(20, 1):
        fed += 1
        if cb_acc.update(ks, ke, cc[:, ks:ke], t[:, ks:ke], q[:, ks:ke]):
            break
    assert fed < 20  # early exit skipped upper atmospheric levels
    got_cb = cb_acc.finalize()
    np.testing.assert_allclose(
        got_cb["cloud_base"], ref_cb["cloud_base"], rtol=1e-12, atol=1e-6
    )

    # Weather chunk invariance on freezing_level, srh, wind_gust, ptype, cape_cin, tropopause
    t_fz = t + np.array([12.0, 12.0, 0.0, 0.0])[:, None]
    fz_ref = fp.diagnose_freezing_level(
        t_fz,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        specific_humidity=q,
        z_sfc=zs,
        crossing_mode="lowest",
        axis=1,
    )
    fz_acc = fp.StreamingFreezingLevelAccumulator.hybrid(
        ak, bk, ps, z_sfc=zs, crossing_mode="lowest"
    )
    for ks, ke in _bottom_up_ranges(20, 4):
        if fz_acc.update(ks, ke, t_fz[:, ks:ke], q[:, ks:ke]):
            break
    np.testing.assert_allclose(
        fz_acc.finalize()["height"], fz_ref["height"], rtol=1e-12, atol=1e-6
    )

    for AccCls, extra_args, fn_call in [
        (
            fp.StreamingSrhAccumulator,
            (ak, bk, ps, np.full(4, 2.0), np.full(4, 1.0)),
            lambda a, ks, ke: a.update(
                ks, ke, u[:, ks:ke], v[:, ks:ke], t[:, ks:ke], q[:, ks:ke]
            ),
        ),
        (
            fp.StreamingWindGustAccumulator,
            (ak, bk, ps, np.full(4, 8.0), np.full(4, 2.0)),
            lambda a, ks, ke: a.update(ks, ke, u[:, ks:ke], v[:, ks:ke]),
        ),
        (
            fp.StreamingPrecipitationTypeAccumulator,
            (ak, bk, ps),
            lambda a, ks, ke: a.update(ks, ke, t[:, ks:ke]),
        ),
        (
            fp.StreamingCapeCinAccumulator,
            (ak, bk, ps),
            lambda a, ks, ke: a.update(ks, ke, t[:, ks:ke], q[:, ks:ke]),
        ),
        (
            fp.StreamingTropopauseAccumulator,
            (ak, bk, ps),
            lambda a, ks, ke: a.update(ks, ke, t[:, ks:ke]),
        ),
    ]:
        a1 = AccCls.hybrid(*extra_args)
        a4 = AccCls.hybrid(*extra_args)
        for ks, ke in _bottom_up_ranges(20, 1):
            if fn_call(a1, ks, ke):
                break
        for ks, ke in _bottom_up_ranges(20, 4):
            if fn_call(a4, ks, ke):
                break
        f1, f4 = a1.finalize(), a4.finalize()
        if isinstance(f1, dict):
            for k in f1:
                np.testing.assert_allclose(
                    f1[k], f4[k], rtol=1e-12, atol=1e-12, err_msg=k
                )
        else:
            np.testing.assert_allclose(f1, f4, rtol=1e-12, atol=1e-12)


def test_planner_personal_pc_cosizing_and_fullpos_num_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mib = 1024 * 1024
    gib = 1024 * mib
    d = _synthetic_atmosphere(ncol=16, nlev=137)
    acc = fp.StreamingBudgetAccumulator.hybrid(d["ak"], d["bk"], d["ps"])
    est = acc.estimate_memory_bytes(1)

    # Personal PC (8, 16, 32 GiB): clamped to num_workers=1 and vertical_chunk_levels sized from budget
    monkeypatch.setenv("FULLPOS_NUM_WORKERS", "8")
    for ram_gib in (8, 16, 32):
        laptop = {
            "total_bytes": ram_gib * gib,
            "available_bytes": (ram_gib // 2) * gib,
            "process_rss_bytes": 256 * mib,
            "cgroup_limit_bytes": None,
            "cgroup_usage_bytes": None,
            "scheduler_limit_bytes": None,
            "logical_cpus": 12,
            "probe_source": "macos_mach_vm",
        }
        plan = fp.plan_vertical_chunk_levels(
            acc, task_count=16, mem_info_override=laptop
        )
        assert plan.num_workers == 1
        assert plan.low_ram_clamped is True
        assert plan.vertical_chunk_levels == 137
        working_set = (
            2 * est.state_bytes
            + est.tile_scratch_bytes
            + plan.vertical_chunk_levels * est.per_level_input_bytes
        )
        assert working_set <= plan.per_worker_budget_bytes

    # High-RAM HPC honors FULLPOS_NUM_WORKERS when max_workers is omitted
    hpc = {
        "total_bytes": 256 * gib,
        "available_bytes": 192 * gib,
        "process_rss_bytes": 256 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 64,
        "probe_source": "linux_proc_meminfo",
    }
    hp = fp.plan_worker_pool(
        task_count=16,
        total_levels=137,
        per_level_bytes=256 * mib,
        mem_info_override=hpc,
    )
    assert hp.num_workers == 8

    # plan_streaming_rechunk exposes vertical_chunk_levels & folds extra_private_bytes
    raw_sr = rs.plan_streaming_rechunk(
        [137, 8],
        1024,
        [1024],
        4,
        4,
        None,
        None,
        None,
        None,
        None,
        True,
        True,
        False,
        hpc,
        None,
        est.state_bytes + est.tile_scratch_bytes,
        137,
        256 * mib,
    )
    assert raw_sr["vertical_chunk_levels"] is not None
    assert 1 <= raw_sr["vertical_chunk_levels"] <= 137

    # adjust_batch_window clamps batch down to >= 1 under RSS pressure
    adj = rs.adjust_batch_window(
        [16, 4],
        [1, 1],
        [137, 8],
        256 * mib,
        1024 * mib,
        1536 * mib,
        512 * mib,
        512 * mib,
        False,
        None,
        4,
        est.state_bytes + est.tile_scratch_bytes,
    )
    assert isinstance(adj, dict)
    assert all(b >= 1 for b in adj["next_batch"])
    assert adj["effective_budget_bytes"] < 512 * mib


def test_xarray_accessor_streaming_and_flat_rss() -> None:
    xr = pytest.importorskip("xarray")
    fp.register_xarray_accessor()
    d = _synthetic_atmosphere(ncol=64, nlev=40)
    ak, bk, ps = d["ak"], d["bk"], d["ps"]
    ds = xr.Dataset(
        {
            "t": (("col", "hybrid"), d["t"].astype(np.float32)),
            "q": (("col", "hybrid"), d["q"].astype(np.float32)),
            "u": (("col", "hybrid"), d["u"].astype(np.float32)),
            "v": (("col", "hybrid"), d["v"].astype(np.float32)),
        },
        coords={"col": np.arange(64), "hybrid": np.arange(40)},
    )
    ci_da = ds["q"].fp.streaming_column_integral(
        ak=ak, bk=bk, surface_pressure=ps, chunk_levels=4
    )
    ref_ci = ds["q"].fp.column_integral(
        hybrid_coefficients=(ak, bk), surface_pressure=ps
    )
    np.testing.assert_allclose(ci_da.values, ref_ci.values, rtol=1e-6, atol=1e-6)

    du = xr.DataArray(np.full(64, 0.25), dims=("col",), coords={"col": np.arange(64)})
    dv = xr.DataArray(np.full(64, -0.15), dims=("col",), coords={"col": np.arange(64)})
    bud = ds.fp.streaming_budget(
        ak=ak, bk=bk, surface_pressure=ps, chunk_levels=4, du=du, dv=dv
    )
    assert isinstance(bud, xr.Dataset)
    assert set(("f_h_u", "f_h_v", "m_k", "f_total_u")).issubset(bud.data_vars)

    # Verify flat RSS envelope during chunked streaming iteration
    rss_before = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if resource is not None
        else None
    )
    acc = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    for ks, ke in _bottom_up_ranges(40, 2):
        acc.update(
            ks,
            ke,
            d["u"][:, ks:ke].astype(np.float32),
            d["v"][:, ks:ke].astype(np.float32),
            d["q"][:, ks:ke].astype(np.float32),
            d["t"][:, ks:ke].astype(np.float32),
        )
    _ = acc.finalize()
    if resource is not None and rss_before is not None:
        rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        assert rss_after >= rss_before
        # Zero scratch explosion across small chunks
        assert (
            rss_after - rss_before
        ) < 64 * 1024  # KiB on Linux / bytes on macOS (<64 MiB)


def test_adaptive_vertical_chunker_contracts_and_honors_storage_alignment() -> None:
    mib = 1024**2
    gib = 1024**3
    samples = iter(
        [
            {"process_rss_bytes": 4 * gib + 512 * mib, "available_bytes": 16 * gib},
            {"process_rss_bytes": 4 * gib + 512 * mib, "available_bytes": 16 * gib},
            {"process_rss_bytes": 8 * gib, "available_bytes": 512 * mib},
        ]
    )
    chunker = fp.AdaptiveVerticalChunker(
        total_levels=32,
        per_level_bytes=256 * mib,
        initial_chunk_levels=16,
        budget_bytes=4 * gib,
        storage_chunk_levels=16,
        prefetch_buffers=2,
        baseline_rss_bytes=256 * mib,
        probe_fn=lambda: next(
            samples, {"process_rss_bytes": 8 * gib, "available_bytes": 512 * mib}
        ),
    )
    ranges = list(chunker)
    assert ranges[0] == (0, 16)
    assert ranges[1] == (16, 24)  # contracted 16 -> 8 honoring storage_chunk_levels=16
    assert ranges[-1][1] == 32
    assert len(chunker.history) >= 1
    assert all(b - a >= 1 for a, b in ranges)


def test_lazy_chunked_dataarray_vertical_streaming_bridge() -> None:
    xr = pytest.importorskip("xarray")

    d = _synthetic_atmosphere(ncol=64, nlev=24)
    ak, bk, ps_2d = d["ak"], d["bk"], d["ps"]
    # Reshape horizontal to (8, 8) regular grid so vertical_velocity/mass_streamfunction work cleanly
    coords = {
        "level": np.arange(24),
        "latitude": np.linspace(70.0, -70.0, 8),
        "longitude": np.linspace(0.0, 315.0, 8),
    }
    grid = fp.regular_latlon_grid(
        latitudes=coords["latitude"], longitudes=coords["longitude"]
    )
    ps = ps_2d.reshape(8, 8)
    q = d["q"].T.reshape(24, 8, 8).astype(np.float64)
    v = d["v"].T.reshape(24, 8, 8).astype(np.float64)
    div = (d["u"].T.reshape(24, 8, 8) * 1e-6).astype(np.float64)
    q_eager = xr.DataArray(q, dims=("level", "latitude", "longitude"), coords=coords)
    v_eager = xr.DataArray(v, dims=("level", "latitude", "longitude"), coords=coords)
    div_eager = xr.DataArray(
        div, dims=("level", "latitude", "longitude"), coords=coords
    )
    p_full = np.linspace(5_000.0, 95_000.0, 24)
    p_tgt = np.linspace(10_000.0, 90_000.0, 6)

    # Simulate chunked/lazy DataArrays (with dask if available, and explicit chunks={"level": 4} + non-in-memory var)
    try:
        import dask  # noqa: F401

        q_src = q_eager.chunk({"level": 6})
        v_src = v_eager.chunk({"level": 6})
        div_src = div_eager.chunk({"level": 6})
    except ImportError:
        q_src = q_eager
        v_src = v_eager
        div_src = div_eager

    # 1. column_integral parity
    ref_ci = fp.column_integral(
        q_eager, hybrid_coefficients=(ak, bk), surface_pressure=ps
    )
    str_ci = fp.column_integral(
        q_src, hybrid_coefficients=(ak, bk), surface_pressure=ps, chunks={"level": 6}
    )
    np.testing.assert_allclose(str_ci.values, ref_ci.values, rtol=1e-12, atol=1e-12)
    # Integer chunks=5 shorthand + auto_stream=True
    str_ci2 = fp.column_integral(
        q_eager,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        chunks=5,
        auto_stream=True,
    )
    np.testing.assert_allclose(str_ci2.values, ref_ci.values, rtol=1e-12, atol=1e-12)

    # 2. column_cumsum parity (top_down & bottom_up, full & half)
    for direction in ("top_down", "bottom_up"):
        for loc in ("full", "half"):
            ref_cs = fp.column_cumsum(
                q_eager,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                direction=direction,
                level_location=loc,
            )
            str_cs = fp.column_cumsum(
                q_src,
                hybrid_coefficients=(ak, bk),
                surface_pressure=ps,
                direction=direction,
                level_location=loc,
                chunks={"level": 6},
                auto_stream=True,
            )
            np.testing.assert_allclose(
                str_cs.values, ref_cs.values, rtol=1e-12, atol=1e-12
            )

    # 3. mass_streamfunction parity (both pressure and hybrid)
    ref_msf = fp.mass_streamfunction(
        v_eager, grid=grid, pressure=p_full, surface_pressure=ps, target_pressures=p_tgt
    )
    str_msf = fp.mass_streamfunction(
        v_src,
        grid=grid,
        pressure=p_full,
        surface_pressure=ps,
        target_pressures=p_tgt,
        chunks={"level": 6},
        auto_stream=True,
    )
    np.testing.assert_allclose(str_msf.values, ref_msf.values, rtol=1e-12, atol=1e-12)

    # 4. vertical_velocity parity
    ref_vv = fp.vertical_velocity(
        div_eager, hybrid_coefficients=(ak, bk), surface_pressure=ps
    )
    str_vv = fp.vertical_velocity(
        div_src,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        chunks={"level": 6},
        auto_stream=True,
    )
    np.testing.assert_allclose(str_vv.values, ref_vv.values, rtol=1e-12, atol=1e-12)


def test_column_integral_3d_pressure_streaming_lazy_and_chunked_accumulators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xr = pytest.importorskip("xarray")
    d = _synthetic_atmosphere(ncol=16, nlev=12)
    ak, bk, ps_flat = d["ak"], d["bk"], d["ps"]
    ph_col_lev = ak[None, :] + bk[None, :] * ps_flat[:, None]
    # Use evenly spaced column-varying full-level pressures whose extrapolated bottom
    # edge exceeds ps_pf so surface_pressure actively clips the bottom layer identically
    # in both eager and FullPressuresChunked modes.
    col_off = 150.0 * np.arange(16, dtype=np.float64)[:, None]
    pf_col_lev = np.linspace(5_000.0, 95_000.0, 12, dtype=np.float64)[None, :] + col_off
    ps_pf_flat = 96_000.0 + col_off[:, 0]
    ps_ph_flat = 0.96 * ps_flat

    nlev = 12
    q_3d = d["q"].T.reshape(nlev, 4, 4).astype(np.float64)
    pf_3d_arr = pf_col_lev.T.reshape(nlev, 4, 4).astype(np.float64)
    ph_3d_arr = ph_col_lev.T.reshape(nlev + 1, 4, 4).astype(np.float64)
    ps_pf_2d = ps_pf_flat.reshape(4, 4).astype(np.float64)
    ps_ph_2d = ps_ph_flat.reshape(4, 4).astype(np.float64)

    lat = np.linspace(45.0, -45.0, 4)
    lon = np.linspace(0.0, 270.0, 4)
    q_da = xr.DataArray(
        q_3d,
        dims=("level", "latitude", "longitude"),
        coords={"level": np.arange(nlev), "latitude": lat, "longitude": lon},
    )
    p_3d = xr.DataArray(
        pf_3d_arr,
        dims=("level", "latitude", "longitude"),
        coords={"level": np.arange(nlev), "latitude": lat, "longitude": lon},
    )
    ph_3d = xr.DataArray(
        ph_3d_arr,
        dims=("half_level", "latitude", "longitude"),
        coords={"half_level": np.arange(nlev + 1), "latitude": lat, "longitude": lon},
    )
    ps_pf_da = xr.DataArray(
        ps_pf_2d,
        dims=("latitude", "longitude"),
        coords={"latitude": lat, "longitude": lon},
    )
    ps_ph_da = xr.DataArray(
        ps_ph_2d,
        dims=("latitude", "longitude"),
        coords={"latitude": lat, "longitude": lon},
    )

    ref_pf_nops = fp.column_integral(q_da, pressure=p_3d, auto_stream=False)
    ref_pf_ps = fp.column_integral(
        q_da, pressure=p_3d, surface_pressure=ps_pf_da, auto_stream=False
    )
    assert not np.allclose(ref_pf_ps.values, ref_pf_nops.values)
    ref_ph_nops = fp.column_integral(q_da, half_pressures=ph_3d, auto_stream=False)
    ref_ph_ps = fp.column_integral(
        q_da, half_pressures=ph_3d, surface_pressure=ps_ph_da, auto_stream=False
    )
    assert not np.allclose(ref_ph_ps.values, ref_ph_nops.values)

    orig_asarray = np.asarray
    full_3d_calls: list[tuple[Any, ...]] = []

    def spy_asarray(a: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if a is p_3d or a is ph_3d or a is pf_3d_arr or a is ph_3d_arr:
            full_3d_calls.append((type(a).__name__, getattr(a, "shape", None)))
        return orig_asarray(a, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", spy_asarray)

    got_pf_nops = fp.column_integral(
        q_da, pressure=p_3d, chunks={"level": 4}, auto_stream=True
    )
    assert full_3d_calls == []
    got_pf_ps = fp.column_integral(
        q_da,
        pressure=p_3d,
        surface_pressure=ps_pf_da,
        chunks={"level": 4},
        auto_stream=True,
    )
    assert full_3d_calls == []
    got_ph_nops = fp.column_integral(
        q_da, half_pressures=ph_3d, chunks={"level": 4}, auto_stream=True
    )
    assert full_3d_calls == []
    got_ph_ps = fp.column_integral(
        q_da,
        half_pressures=ph_3d,
        surface_pressure=ps_ph_da,
        chunks={"level": 4},
        auto_stream=True,
    )
    assert full_3d_calls == []

    monkeypatch.undo()

    np.testing.assert_allclose(
        got_pf_nops.values, ref_pf_nops.values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        got_pf_ps.values, ref_pf_ps.values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        got_ph_nops.values, ref_ph_nops.values, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        got_ph_ps.values, ref_ph_ps.values, rtol=1e-12, atol=1e-12
    )

    q_col_lev = d["q"]
    for ps_pf_arg, ps_ph_arg, ref_pf, ref_ph in (
        (None, None, ref_pf_nops.values.reshape(16), ref_ph_nops.values.reshape(16)),
        (
            ps_pf_flat,
            ps_ph_flat,
            ref_pf_ps.values.reshape(16),
            ref_ph_ps.values.reshape(16),
        ),
    ):
        acc_pf = fp.StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "generic",
            16,
            nlev,
            direction="top_down",
            ps=ps_pf_arg,
        )
        acc_ph = fp.StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic",
            16,
            nlev,
            reversed=False,
            ps=ps_ph_arg,
        )
        for ks, ke in ((0, 4), (4, 8), (8, 12)):
            acc_pf.update_scalar(
                ks, ke, q_col_lev[:, ks:ke], p_chunk=pf_col_lev[:, ks:ke]
            )
            acc_ph.update_scalar(
                ks, ke, q_col_lev[:, ks:ke], p_chunk=ph_col_lev[:, ks : ke + 1]
            )
        np.testing.assert_allclose(acc_pf.finalize(), ref_pf, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(acc_ph.finalize(), ref_ph, rtol=1e-12, atol=1e-12)


def _analytical_budget_reference(
    u: np.ndarray,
    v: np.ndarray,
    q: np.ndarray,
    t: np.ndarray,
    p_half: np.ndarray,
    *,
    formulation: str,
    constants: fp.ThermodynamicConstants | None = None,
    enthalpy_reference_temp: float = 0.0,
    phis: np.ndarray | None = None,
    phi: np.ndarray | None = None,
    du: np.ndarray | None = None,
    dv: np.ndarray | None = None,
    has_zero_top: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Closed-form NumPy analytical reference for all 18 moments and finalized budgets."""
    tc = constants if constants is not None else fp.ThermodynamicConstants()
    u64 = np.asarray(u, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    t64 = np.asarray(t, dtype=np.float64)
    ph64 = np.asarray(p_half, dtype=np.float64)
    ncol, nlev = u64.shape

    dp = ph64[:, 1:] - ph64[:, :-1]
    if phi is not None:
        phi64 = np.asarray(phi, dtype=np.float64)
    else:
        phi64 = np.empty_like(t64)
        phi_b = (
            np.zeros(ncol, dtype=np.float64)
            if phis is None
            else np.asarray(phis, dtype=np.float64).copy()
        )
        for k in range(nlev - 1, -1, -1):
            pt = ph64[:, k]
            pb = ph64[:, k + 1]
            if k == 0 and has_zero_top and np.all(pt <= 0.1):
                lnpr = np.log(pb / 0.1)
                alph = np.full(ncol, np.log(2.0), dtype=np.float64)
            else:
                lnpr = np.log(pb / pt)
                alph = 1.0 - (pt / (pb - pt)) * lnpr
            rt = tc.rd * (1.0 + tc.retv * q64[:, k]) * t64[:, k]
            phi64[:, k] = phi_b + alph * rt
            phi_b = phi_b + rt * lnpr

    dry = 1.0 - q64
    dt_h = t64 - float(enthalpy_reference_temp)
    norm = formulation.strip().lower()
    if norm == "coupled":
        lv_t = tc.lv + (tc.cp_vapor - tc.c_liquid) * (t64 - tc.t_ref)
        cp_eff = dry * tc.cp_dry + q64 * tc.c_liquid
    elif norm == "atmospheric":
        lv_t = tc.lv + (tc.cp_vapor - tc.c_liquid) * (t64 - tc.t_ref)
        cp_eff = dry * tc.cp_dry
    elif norm == "classic":
        lv_t = np.full_like(t64, tc.lv)
        cp_eff = np.full_like(t64, tc.cp_dry)
    else:
        raise ValueError(f"Unknown formulation {formulation!r}")

    retv_explicit = tc.retv != (tc.rv / tc.rd - 1.0)
    r_storage = (
        tc.rd * (1.0 + tc.retv * q64)
        if retv_explicit
        else tc.rd + (tc.rv - tc.rd) * q64
    )
    lq = lv_t * q64
    h = cp_eff * dt_h + phi64
    h_storage = h - r_storage * t64
    ke = 0.5 * (u64 * u64 + v64 * v64)
    inv_g = 1.0 / tc.g

    moments = {
        "m_dry": np.sum(dry * dp, axis=1) * inv_g,
        "m_q": np.sum(q64 * dp, axis=1) * inv_g,
        "m_lq": np.sum(lq * dp, axis=1) * inv_g,
        "m_h": np.sum(h * dp, axis=1) * inv_g,
        "m_h_storage": np.sum(h_storage * dp, axis=1) * inv_g,
        "f_dry_u": np.sum(dry * u64 * dp, axis=1) * inv_g,
        "f_dry_v": np.sum(dry * v64 * dp, axis=1) * inv_g,
        "f_q_u": np.sum(q64 * u64 * dp, axis=1) * inv_g,
        "f_q_v": np.sum(q64 * v64 * dp, axis=1) * inv_g,
        "f_lq_u": np.sum(lq * u64 * dp, axis=1) * inv_g,
        "f_lq_v": np.sum(lq * v64 * dp, axis=1) * inv_g,
        "f_h_u": np.sum(h * u64 * dp, axis=1) * inv_g,
        "f_h_v": np.sum(h * v64 * dp, axis=1) * inv_g,
        "m_uu": np.sum(u64 * u64 * dp, axis=1) * inv_g,
        "m_uv": np.sum(u64 * v64 * dp, axis=1) * inv_g,
        "m_vv": np.sum(v64 * v64 * dp, axis=1) * inv_g,
        "f_ku": np.sum(ke * u64 * dp, axis=1) * inv_g,
        "f_kv": np.sum(ke * v64 * dp, axis=1) * inv_g,
    }
    if du is None or dv is None:
        return moments, None

    du64 = np.asarray(du, dtype=np.float64)[:, None]
    dv64 = np.asarray(dv, dtype=np.float64)[:, None]
    ua = u64 + du64
    va = v64 + dv64
    kea = 0.5 * (ua * ua + va * va)
    fhu = np.sum(h * ua * dp, axis=1) * inv_g
    fhv = np.sum(h * va * dp, axis=1) * inv_g
    flqu = np.sum(lq * ua * dp, axis=1) * inv_g
    flqv = np.sum(lq * va * dp, axis=1) * inv_g
    fku = np.sum(kea * ua * dp, axis=1) * inv_g
    fkv = np.sum(kea * va * dp, axis=1) * inv_g
    m_k = np.sum(kea * dp, axis=1) * inv_g
    finalized = {
        "f_dry_u": np.sum(dry * ua * dp, axis=1) * inv_g,
        "f_dry_v": np.sum(dry * va * dp, axis=1) * inv_g,
        "f_q_u": np.sum(q64 * ua * dp, axis=1) * inv_g,
        "f_q_v": np.sum(q64 * va * dp, axis=1) * inv_g,
        "f_lq_u": flqu,
        "f_lq_v": flqv,
        "f_h_u": fhu,
        "f_h_v": fhv,
        "m_k": m_k,
        "f_ku": fku,
        "f_kv": fkv,
        "f_total_u": fhu + flqu + fku,
        "f_total_v": fhv + flqv + fkv,
        "m_total_storage": moments["m_h_storage"] + moments["m_lq"] + m_k,
    }
    return moments, finalized


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("formulation", ["coupled", "atmospheric", "classic"])
def test_budget_formulation_analytical_parity_and_deltas(
    dtype: Any, formulation: str
) -> None:
    d = _synthetic_atmosphere(ncol=8, nlev=16)
    ak, bk, ps, orog, p_half = d["ak"], d["bk"], d["ps"], d["orog"], d["p_half"]
    nlev = ak.size - 1
    u = d["u"].astype(dtype)
    v = d["v"].astype(dtype)
    q = d["q"].astype(dtype)
    t = d["t"].astype(dtype)
    du = 0.35 - 0.08 * np.arange(8, dtype=np.float64)
    dv = -0.25 + 0.04 * np.arange(8, dtype=np.float64)
    t_ref_0 = 273.15
    custom_tc = fp.ThermodynamicConstants(
        rd=287.058,
        rv=461.5,
        g=9.81,
        cp_dry=1004.7,
        cp_vapor=1860.0,
        c_liquid=4190.0,
        lv=2.5008e6,
        t_ref=273.15,
    )

    ref_mom, ref_fin = _analytical_budget_reference(
        u,
        v,
        q,
        t,
        p_half,
        formulation=formulation,
        constants=custom_tc,
        enthalpy_reference_temp=t_ref_0,
        phis=orog,
        du=du,
        dv=dv,
    )
    assert ref_fin is not None

    # Default formulation must be "coupled"
    default_acc = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps)
    assert default_acc.formulation == "coupled"

    acc_hyb = fp.StreamingBudgetAccumulator.hybrid(
        ak,
        bk,
        ps,
        phis=orog,
        constants=custom_tc,
        enthalpy_reference_temp=t_ref_0,
        formulation=formulation,
    )
    assert acc_hyb.formulation == formulation

    acc_pres = fp.StreamingBudgetAccumulator.pressure(
        8,
        nlev,
        reversed=False,
        phis=orog,
        constants=custom_tc,
        enthalpy_reference_temp=t_ref_0,
        formulation=formulation,
    )
    assert acc_pres.formulation == formulation

    # Also test strided 3D (n_outer=2, chunk_levels, n_inner=4) path
    acc_strided = fp.StreamingBudgetAccumulator.hybrid(
        ak,
        bk,
        ps,
        phis=orog,
        constants=custom_tc,
        enthalpy_reference_temp=t_ref_0,
        formulation=formulation,
        vertical_axis=1,
    )
    u3 = np.ascontiguousarray(np.swapaxes(u.reshape(2, 4, nlev), 1, 2))
    v3 = np.ascontiguousarray(np.swapaxes(v.reshape(2, 4, nlev), 1, 2))
    q3 = np.ascontiguousarray(np.swapaxes(q.reshape(2, 4, nlev), 1, 2))
    t3 = np.ascontiguousarray(np.swapaxes(t.reshape(2, 4, nlev), 1, 2))

    for ks, ke in _bottom_up_ranges(nlev, 5):
        acc_hyb.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke])
        acc_pres.update(
            ks,
            ke,
            u[:, ks:ke],
            v[:, ks:ke],
            q[:, ks:ke],
            t[:, ks:ke],
            p_half=p_half[:, ks : ke + 1],
        )
        acc_strided.update(
            ks, ke, u3[:, ks:ke, :], v3[:, ks:ke, :], q3[:, ks:ke, :], t3[:, ks:ke, :]
        )

    got_hyb_m = acc_hyb.finalize()
    got_hyb_b = acc_hyb.finalize_budget(du, dv)
    got_pres_m = acc_pres.finalize()
    got_pres_b = acc_pres.finalize_budget(du, dv)
    got_strided_b = acc_strided.finalize_budget(du, dv)

    for k, expected in ref_mom.items():
        np.testing.assert_allclose(
            got_hyb_m[k], expected, rtol=1e-12, atol=1e-6, err_msg=f"hybrid {k}"
        )
        np.testing.assert_allclose(
            got_pres_m[k], expected, rtol=1e-12, atol=1e-6, err_msg=f"pressure {k}"
        )
    for k, expected in ref_fin.items():
        np.testing.assert_allclose(
            got_hyb_b[k], expected, rtol=1e-12, atol=1e-5, err_msg=f"hybrid budget {k}"
        )
        np.testing.assert_allclose(
            got_pres_b[k],
            expected,
            rtol=1e-12,
            atol=1e-5,
            err_msg=f"pressure budget {k}",
        )
        np.testing.assert_allclose(
            got_strided_b[k],
            expected,
            rtol=1e-12,
            atol=1e-5,
            err_msg=f"strided budget {k}",
        )


def test_budget_formulation_physical_differences_and_contracts() -> None:
    d = _synthetic_atmosphere(ncol=6, nlev=12)
    ak, bk, ps, orog, p_half = d["ak"], d["bk"], d["ps"], d["orog"], d["p_half"]
    u, v, q, t = d["u"], d["v"], d["q"], d["t"]
    nlev = ak.size - 1
    du = np.full(6, 0.2, dtype=np.float64)
    dv = np.full(6, -0.15, dtype=np.float64)
    t_ref_0 = 273.15
    tc = fp.ThermodynamicConstants()
    dp = p_half[:, 1:] - p_half[:, :-1]

    res_m: dict[str, dict[str, np.ndarray]] = {}
    res_b: dict[str, dict[str, np.ndarray]] = {}
    for form in ("coupled", "atmospheric", "classic"):
        acc = fp.StreamingBudgetAccumulator.hybrid(
            ak,
            bk,
            ps,
            phis=orog,
            constants=tc,
            enthalpy_reference_temp=t_ref_0,
            formulation=form,
        )
        acc.update(0, nlev, u, v, q, t)
        res_m[form] = acc.finalize()
        res_b[form] = acc.finalize_budget(du, dv)

    # Exact delta between "coupled" and "atmospheric" equals integral of q * c_liquid * (T - T_0)
    expected_dm_h = np.sum(q * tc.c_liquid * (t - t_ref_0) * dp, axis=1) / tc.g
    expected_df_hu = (
        np.sum(q * tc.c_liquid * (t - t_ref_0) * (u + du[:, None]) * dp, axis=1) / tc.g
    )
    expected_df_hv = (
        np.sum(q * tc.c_liquid * (t - t_ref_0) * (v + dv[:, None]) * dp, axis=1) / tc.g
    )

    np.testing.assert_allclose(
        res_m["coupled"]["m_h"] - res_m["atmospheric"]["m_h"],
        expected_dm_h,
        rtol=1e-11,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        res_b["coupled"]["f_h_u"] - res_b["atmospheric"]["f_h_u"],
        expected_df_hu,
        rtol=1e-11,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        res_b["coupled"]["f_h_v"] - res_b["atmospheric"]["f_h_v"],
        expected_df_hv,
        rtol=1e-11,
        atol=1e-5,
    )

    # f_lq and m_lq are identical between "coupled" and "atmospheric"
    np.testing.assert_array_equal(
        res_m["coupled"]["m_lq"], res_m["atmospheric"]["m_lq"]
    )
    np.testing.assert_array_equal(
        res_b["coupled"]["f_lq_u"], res_b["atmospheric"]["f_lq_u"]
    )
    np.testing.assert_array_equal(
        res_b["coupled"]["f_lq_v"], res_b["atmospheric"]["f_lq_v"]
    )

    # "classic" uses constant lv at t_ref
    expected_classic_mlq = np.sum(tc.lv * q * dp, axis=1) / tc.g
    expected_classic_flqu = np.sum(tc.lv * q * (u + du[:, None]) * dp, axis=1) / tc.g
    np.testing.assert_allclose(
        res_m["classic"]["m_lq"], expected_classic_mlq, rtol=1e-12, atol=1e-10
    )
    np.testing.assert_allclose(
        res_b["classic"]["f_lq_u"], expected_classic_flqu, rtol=1e-12, atol=1e-10
    )
    assert not np.allclose(res_m["classic"]["m_lq"], res_m["coupled"]["m_lq"])

    # Case-insensitive parsing, reset() preservation, invalid ValueError, and merge() guard
    acc_ci = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, formulation="Atmospheric")
    assert acc_ci.formulation == "atmospheric"
    acc_ci.update(0, nlev, u, v, q, t)
    acc_ci.reset()
    assert acc_ci.levels_accumulated == 0
    assert acc_ci.formulation == "atmospheric"

    acc_pres_ci = fp.StreamingBudgetAccumulator.pressure(
        6, nlev, formulation="  CLASSIC "
    )
    assert acc_pres_ci.formulation == "classic"
    acc_pres_ci.reset()
    assert acc_pres_ci.formulation == "classic"

    with pytest.raises(ValueError, match="formulation"):
        fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, formulation="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="formulation"):
        fp.StreamingBudgetAccumulator.pressure(6, nlev, formulation="invalid_mode")  # type: ignore[arg-type]

    # Mismatched formulations cannot merge; matching formulations merge cleanly
    phi_explicit = np.full_like(t, 5_000.0)
    m_c1 = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, formulation="coupled")
    m_c2 = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, formulation="coupled")
    m_a = fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, formulation="atmospheric")
    m_c1.update(0, 6, u[:, :6], v[:, :6], q[:, :6], t[:, :6], phi=phi_explicit[:, :6])
    m_c2.update(
        6, nlev, u[:, 6:], v[:, 6:], q[:, 6:], t[:, 6:], phi=phi_explicit[:, 6:]
    )
    m_a.update(6, nlev, u[:, 6:], v[:, 6:], q[:, 6:], t[:, 6:], phi=phi_explicit[:, 6:])

    with pytest.raises(ValueError, match="mismatched"):
        m_c1.merge(m_a)
    m_c1.merge(m_c2)
    assert m_c1.is_complete


def test_xarray_accessor_streaming_budget_formulation() -> None:
    xr = pytest.importorskip("xarray")
    fp.register_xarray_accessor()
    d = _synthetic_atmosphere(ncol=16, nlev=16)
    ak, bk, ps, p_half = d["ak"], d["bk"], d["ps"], d["p_half"]
    ds = xr.Dataset(
        {
            "u": (("col", "hybrid"), d["u"].astype(np.float64)),
            "v": (("col", "hybrid"), d["v"].astype(np.float64)),
            "q": (("col", "hybrid"), d["q"].astype(np.float64)),
            "t": (("col", "hybrid"), d["t"].astype(np.float64)),
        },
        coords={"col": np.arange(16), "hybrid": np.arange(16)},
    )
    du = xr.DataArray(np.full(16, 0.3), dims=("col",), coords={"col": np.arange(16)})
    dv = xr.DataArray(np.full(16, -0.2), dims=("col",), coords={"col": np.arange(16)})
    t_ref_0 = 273.15

    got_ds = ds.fp.streaming_budget(
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        chunk_levels=4,
        du=du,
        dv=dv,
        formulation="atmospheric",
        enthalpy_reference_temp=t_ref_0,
    )
    _, ref_fin = _analytical_budget_reference(
        d["u"],
        d["v"],
        d["q"],
        d["t"],
        p_half,
        formulation="atmospheric",
        enthalpy_reference_temp=t_ref_0,
        du=du.values,
        dv=dv.values,
    )
    assert ref_fin is not None
    for k, expected in ref_fin.items():
        np.testing.assert_allclose(
            got_ds[k].values, expected, rtol=1e-12, atol=1e-6, err_msg=k
        )

    # Also verify pressure-coordinate accessor path with formulation="classic"
    ph_da = xr.DataArray(
        p_half,
        dims=("col", "half_level"),
        coords={"col": np.arange(16), "half_level": np.arange(17)},
    )
    got_pres_ds = ds.fp.streaming_budget(
        half_pressures=ph_da,
        chunk_levels=4,
        formulation="classic",
        enthalpy_reference_temp=t_ref_0,
    )
    ref_mom_classic, _ = _analytical_budget_reference(
        d["u"],
        d["v"],
        d["q"],
        d["t"],
        p_half,
        formulation="classic",
        enthalpy_reference_temp=t_ref_0,
    )
    for k, expected in ref_mom_classic.items():
        np.testing.assert_allclose(
            got_pres_ds[k].values, expected, rtol=1e-12, atol=1e-6, err_msg=k
        )

    with pytest.raises(ValueError, match="formulation"):
        ds.fp.streaming_budget(
            ak=ak, bk=bk, surface_pressure=ps, formulation="bad_mode"
        )


def _build_strided_3d_atmos(
    ny: int = 64, nx: int = 64, nlev: int = 20
) -> dict[str, Any]:
    ncol = ny * nx
    d = _synthetic_atmosphere(ncol=ncol, nlev=nlev)
    return {
        "ny": ny,
        "nx": nx,
        "ncol": ncol,
        "nlev": nlev,
        "ak": d["ak"],
        "bk": d["bk"],
        "ps": d["ps"].reshape(ny, nx),
        "orog": d["orog"].reshape(ny, nx),
        "zs": (d["orog"] / 9.80665).reshape(ny, nx),
        "t": np.ascontiguousarray(d["t"].T.reshape(nlev, ny, nx)),
        "q": np.ascontiguousarray(d["q"].T.reshape(nlev, ny, nx)),
        "u": np.ascontiguousarray(d["u"].T.reshape(nlev, ny, nx)),
        "v": np.ascontiguousarray(d["v"].T.reshape(nlev, ny, nx)),
    }


def test_multitile_strided_chunk_levels_ny_nx_parity() -> None:
    d = _build_strided_3d_atmos(ny=64, nx=64, nlev=20)
    ny, nx, ncol, nlev = d["ny"], d["nx"], d["ncol"], d["nlev"]
    ak, bk, ps, orog, zs = d["ak"], d["bk"], d["ps"], d["orog"], d["zs"]
    t, q, u, v = d["t"], d["q"], d["u"], d["v"]
    cl = 7

    # 1. Column integral (generic, tcwv, ivt, column_energy) on (chunk_levels, ny, nx)
    ref_gen = fp.column_integral(
        q, hybrid_coefficients=(ak, bk), surface_pressure=ps, axis=0
    )
    ref_tcwv = fp.diagnose_tcwv(
        q, hybrid_coefficients=(ak, bk), surface_pressure=ps, axis=0
    )
    ref_uq, ref_vq, ref_ivt = fp.diagnose_ivt(
        q, u, v, hybrid_coefficients=(ak, bk), surface_pressure=ps, axis=0
    )
    ref_dse, ref_mse, ref_ke = fp.diagnose_column_energy(
        t,
        specific_humidity=q,
        u=u,
        v=v,
        orography_geopotential=orog,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
    )

    acc_gen = fp.StreamingColumnIntegralAccumulator.hybrid(
        "generic", ak, bk, ps, vertical_axis=0
    )
    acc_tcwv = fp.StreamingColumnIntegralAccumulator.hybrid(
        "tcwv", ak, bk, ps, vertical_axis=0
    )
    acc_ivt = fp.StreamingColumnIntegralAccumulator.hybrid(
        "ivt", ak, bk, ps, vertical_axis=0
    )
    acc_ce = fp.StreamingColumnIntegralAccumulator.hybrid(
        "column_energy", ak, bk, ps, phis=orog, has_q=True, has_ke=True, vertical_axis=0
    )
    for ks, ke in _bottom_up_ranges(nlev, cl):
        acc_gen.update_scalar(ks, ke, q[ks:ke])
        acc_tcwv.update_scalar(ks, ke, q[ks:ke])
        acc_ivt.update_ivt(ks, ke, q[ks:ke], u[ks:ke], v[ks:ke])
        acc_ce.update_energy(ks, ke, t[ks:ke], q=q[ks:ke], u=u[ks:ke], v=v[ks:ke])

    np.testing.assert_allclose(acc_gen.finalize(), ref_gen, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(acc_tcwv.finalize(), ref_tcwv, rtol=1e-12, atol=1e-12)
    gu, gv, gm = acc_ivt.finalize()
    np.testing.assert_allclose(gu, ref_uq, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gv, ref_vq, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gm, ref_ivt, rtol=1e-12, atol=1e-12)
    ce = acc_ce.finalize()
    np.testing.assert_allclose(ce["dse"], ref_dse, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(ce["mse"], ref_mse, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(ce["ke"], ref_ke, rtol=1e-12, atol=1e-6)

    # 2. Conservative remap (PPM) on (chunk_levels, ny, nx)
    tgt_half = np.array([0.0, 5_000.0, 20_000.0, 50_000.0, 80_000.0, 105_000.0])
    ref_cr = (
        fp.vertical_conservative_remap(
            q,
            target_half_pressures=tgt_half,
            hybrid_coefficients=(ak, bk),
            surface_pressure=ps,
            axis=0,
            method="ppm",
            out_of_bounds="nan",
        )
        .transpose(1, 2, 0)
        .reshape(ncol, tgt_half.size - 1)
    )
    acc_cr = fp.StreamingConservativeRemapAccumulator.hybrid_to_pressures(
        ak, bk, ps, tgt_half, method="ppm", out_of_bounds="nan"
    )
    for ks in range(0, nlev, cl):
        ke = min(nlev, ks + cl)
        acc_cr.update(ks, ke, q[ks:ke])
    np.testing.assert_allclose(acc_cr.finalize(), ref_cr, rtol=1e-12, atol=1e-12)

    # 3. Vertical interp (ppq, ppt, ppuv, ppgeop) on (chunk_levels, ny, nx) with edge-case targets
    tgt_edge = np.array([85_000.0, 200.0, 50_000.0, 105_000.0, 50_000.0, 10.0])
    for mode, f0, f1 in [
        ("ppq", q, None),
        ("ppt", t, None),
        ("ppuv", u, v),
        ("ppgeop", t, None),
    ]:
        acc_mono = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode, ak, bk, ps, tgt_edge, orog=orog if mode == "ppgeop" else None
        )
        acc_mono.update(0, nlev, f0, f1)
        ref = acc_mono.finalize()

        acc_7 = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode, ak, bk, ps, tgt_edge, orog=orog if mode == "ppgeop" else None
        )
        acc_1 = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode, ak, bk, ps, tgt_edge, orog=orog if mode == "ppgeop" else None
        )
        for ks, ke in _bottom_up_ranges(nlev, cl):
            acc_7.update(ks, ke, f0[ks:ke], f1[ks:ke] if f1 is not None else None)
        for ks, ke in _bottom_up_ranges(nlev, 1):
            acc_1.update(ks, ke, f0[ks:ke], f1[ks:ke] if f1 is not None else None)
        out7 = acc_7.finalize()
        out1 = acc_1.finalize()
        if isinstance(ref, tuple):
            np.testing.assert_allclose(out7[0], ref[0], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out7[1], ref[1], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out1[0], ref[0], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out1[1], ref[1], rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_allclose(out7, ref, rtol=1e-12, atol=1e-9)
            np.testing.assert_allclose(out1, ref, rtol=1e-12, atol=1e-9)

    # 4. Ocean vertical streaming on (chunk_levels, ny, nx)
    nz = 12
    z_half = np.linspace(0.0, 1200.0, nz + 1)
    z_mid = 0.5 * (z_half[:-1] + z_half[1:])
    dst_mid = np.array([125.0, 425.0, 900.0])
    oz_vals = np.linspace(20.0, 4.0, nz)[:, None, None] + 0.01 * (
        np.arange(ncol) % 37
    ).reshape(1, ny, nx)
    bdepth = np.full((ny, nx), 1150.0)
    ref_pchip = (
        fp.ocean_vertical_interpolate(
            oz_vals,
            target="depth",
            source_depth=z_mid,
            levels=dst_mid,
            method="pchip",
            bathymetry=bdepth,
            axis=0,
        )
        .transpose(1, 2, 0)
        .reshape(ncol, dst_mid.size)
    )
    acc_oz = fp.StreamingOceanVerticalAccumulator.create(
        "depth", ncol, nz, dst_mid, bottom_depth=bdepth, method="pchip"
    )
    for ks in range(0, nz, 5):
        ke = min(nz, ks + 5)
        acc_oz.update(ks, ke, oz_vals[ks:ke], z_mid[ks:ke])
    np.testing.assert_allclose(acc_oz.finalize(), ref_pchip, rtol=1e-12, atol=1e-12)

    # 5. Weather accumulators on (chunk_levels, ny, nx)
    cc = np.full_like(t, 0.05)
    cc[-3, :, :] = 0.9
    for AccCls, pos_args, kw_args, fn_call in [
        (
            fp.StreamingFreezingLevelAccumulator,
            (ak, bk, ps),
            {"z_sfc": zs},
            lambda a, ks, ke: a.update(ks, ke, t[ks:ke], q[ks:ke]),
        ),
        (
            fp.StreamingCloudBaseAccumulator,
            (ak, bk, ps),
            {"z_sfc": zs},
            lambda a, ks, ke: a.update(ks, ke, cc[ks:ke], t[ks:ke], q[ks:ke]),
        ),
        (
            fp.StreamingSrhAccumulator,
            (ak, bk, ps, np.full((ny, nx), 2.0), np.full((ny, nx), 1.0)),
            {"orog": orog},
            lambda a, ks, ke: a.update(ks, ke, u[ks:ke], v[ks:ke], t[ks:ke], q[ks:ke]),
        ),
        (
            fp.StreamingWindGustAccumulator,
            (ak, bk, ps, np.full((ny, nx), 8.0), np.full((ny, nx), 2.0)),
            {},
            lambda a, ks, ke: a.update(ks, ke, u[ks:ke], v[ks:ke]),
        ),
        (
            fp.StreamingPrecipitationTypeAccumulator,
            (ak, bk, ps),
            {},
            lambda a, ks, ke: a.update(ks, ke, t[ks:ke]),
        ),
        (
            fp.StreamingCapeCinAccumulator,
            (ak, bk, ps),
            {"orog": orog},
            lambda a, ks, ke: a.update(ks, ke, t[ks:ke], q[ks:ke]),
        ),
        (
            fp.StreamingTropopauseAccumulator,
            (ak, bk, ps),
            {},
            lambda a, ks, ke: a.update(ks, ke, t[ks:ke]),
        ),
    ]:
        a_mono = AccCls.hybrid(*pos_args, **kw_args)
        a_7 = AccCls.hybrid(*pos_args, **kw_args)
        fn_call(a_mono, 0, nlev)
        for ks, ke in _bottom_up_ranges(nlev, cl):
            if fn_call(a_7, ks, ke):
                break
        f_mono, f_7 = a_mono.finalize(), a_7.finalize()
        if isinstance(f_mono, dict):
            for k in f_mono:
                np.testing.assert_allclose(
                    f_7[k], f_mono[k], rtol=1e-12, atol=1e-12, err_msg=k
                )
        else:
            np.testing.assert_allclose(f_7, f_mono, rtol=1e-12, atol=1e-12)

    # 6. StreamingVerticalVelocityAccumulator on (chunk_levels, ny, nx)
    div_3d = (u - 15.0) * 1.0e-6
    ug_3d = v * 5.0e-7
    dt_2d = np.full((ny, nx), 1.0e-6)
    ref_vv = fp.vertical_velocity(
        div_3d,
        u_grad_lnps=ug_3d,
        dlnps_dt=dt_2d,
        temperature=t,
        specific_humidity=q,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
        output="w",
        level_location="full",
    )
    vv_acc = fp.StreamingVerticalVelocityAccumulator(
        div_3d.shape,
        axis=0,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        dlnps_dt=dt_2d,
        output="w",
        level_location="full",
    )
    vv_pieces = []
    for ks in range(0, nlev, cl):
        ke = min(nlev, ks + cl)
        vv_pieces.append(
            vv_acc.update(
                div_3d[ks:ke],
                u_grad_lnps_chunk=ug_3d[ks:ke],
                temperature_chunk=t[ks:ke],
                specific_humidity_chunk=q[ks:ke],
                k_start=ks,
                k_stop=ke,
            )
        )
    np.testing.assert_allclose(
        np.concatenate(vv_pieces, axis=0), ref_vv, rtol=1e-12, atol=1e-10
    )


def test_vertical_interp_hybrid_float32_input_itemsize4() -> None:
    d = _build_strided_3d_atmos(ny=64, nx=64, nlev=20)
    nlev = d["nlev"]
    ncol = d["ncol"]
    ak, bk, ps, orog = d["ak"], d["bk"], d["ps"], d["orog"]
    t64, q64, u64, v64 = d["t"], d["q"], d["u"], d["v"]
    t32 = t64.astype(np.float32)
    q32 = q64.astype(np.float32)
    u32 = u64.astype(np.float32)
    v32 = v64.astype(np.float32)

    tgt_p = np.array(
        [85_000.0, 200.0, 50_000.0, 105_000.0, 50_000.0, 10.0], dtype=np.float64
    )
    cl = 7

    for mode, f0_64, f1_64, f0_32, f1_32, atol in [
        ("ppq", q64, None, q32, None, 1e-6),
        ("ppt", t64, None, t32, None, 1e-3),
        ("ppuv", u64, v64, u32, v32, 1e-4),
        ("ppgeop", t64, None, t32, None, 1e-1),
    ]:
        acc64 = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak,
            bk,
            ps,
            tgt_p,
            orog=orog if mode == "ppgeop" else None,
            input_itemsize=8,
        )
        acc32 = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak,
            bk,
            ps,
            tgt_p,
            orog=orog if mode == "ppgeop" else None,
            input_itemsize=4,
        )
        est64 = acc64.estimate_memory_bytes(cl)
        est32 = acc32.estimate_memory_bytes(cl)
        assert est32.state_bytes == est64.state_bytes
        assert est32.per_level_input_bytes < est64.per_level_input_bytes

        for ks, ke in _bottom_up_ranges(nlev, cl):
            acc64.update(
                ks, ke, f0_64[ks:ke], f1_64[ks:ke] if f1_64 is not None else None
            )
            acc32.update(
                ks, ke, f0_32[ks:ke], f1_32[ks:ke] if f1_32 is not None else None
            )

        out64 = acc64.finalize(consume=True)
        out32 = acc32.finalize(consume=True)
        if mode == "ppuv":
            assert isinstance(out32, tuple) and len(out32) == 2
            assert isinstance(out64, tuple) and len(out64) == 2
            assert out32[0].dtype == np.float32 and out32[1].dtype == np.float32
            assert out64[0].dtype == np.float64 and out64[1].dtype == np.float64
            assert out32[0].shape == (ncol, tgt_p.size)
            assert out32[1].shape == (ncol, tgt_p.size)
            np.testing.assert_allclose(out32[0], out64[0], rtol=1e-5, atol=atol)
            np.testing.assert_allclose(out32[1], out64[1], rtol=1e-5, atol=atol)
        else:
            assert isinstance(out32, np.ndarray)
            assert isinstance(out64, np.ndarray)
            assert out32.dtype == np.float32
            assert out64.dtype == np.float64
            assert out32.shape == (ncol, tgt_p.size)
            np.testing.assert_allclose(out32, out64, rtol=1e-5, atol=atol)


def test_tropopause_streaming_parity_all_modes_and_inversion() -> None:
    xr = pytest.importorskip("xarray")

    nlev, ny, nx = 28, 2, 2
    ncol = ny * nx
    eta = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    p_ref = 1000.0 * (101_325.0 / 1000.0) ** eta
    bk = eta**2
    ak = p_ref * (1.0 - bk)
    ak[0] = 0.0
    bk[0] = 0.0

    ps = np.array([[101_000.0, 99_000.0], [100_000.0, 96_000.0]], dtype=np.float64)
    orog = np.array([[0.0, 2000.0], [1000.0, 4500.0]], dtype=np.float64)
    pf = 0.5 * (
        ak[:-1, None, None]
        + bk[:-1, None, None] * ps[None, :, :]
        + ak[1:, None, None]
        + bk[1:, None, None] * ps[None, :, :]
    )
    p_hpa = pf / 100.0

    t = np.empty_like(pf)
    q = np.empty_like(pf)
    # Col (0,0): tropical high trop (~95 hPa)
    t[:, 0, 0] = np.where(
        p_hpa[:, 0, 0] >= 95.0,
        200.0 + (p_hpa[:, 0, 0] - 95.0) * 0.10,
        200.0 + (95.0 - p_hpa[:, 0, 0]) * 0.25,
    )
    # Col (0,1): shallow tropospheric inversion 430-370 hPa (fails 2km check), true trop at ~220 hPa
    p01 = p_hpa[:, 0, 1]
    t[:, 0, 1] = np.where(
        p01 > 430.0,
        245.0 + (p01 - 430.0) * 0.07,
        np.where(
            p01 > 370.0,
            245.0 + (430.0 - p01) * 0.01,
            np.where(
                p01 > 220.0, 245.6 - (370.0 - p01) * 0.14, 224.6 + (220.0 - p01) * 0.08
            ),
        ),
    )
    # Col (1,0): steep profile (no WMO crossing -> TROPLEV fallback)
    t[:, 1, 0] = 190.0 + 110.0 * (p_hpa[:, 1, 0] / 1000.0) ** 0.286
    # Col (1,1): mid-latitude (~260 hPa)
    p11 = p_hpa[:, 1, 1]
    t[:, 1, 1] = np.where(
        p11 > 260.0, 218.0 + (p11 - 260.0) * 0.08, 218.0 + (260.0 - p11) * 0.04
    )
    q[:] = np.where(p_hpa > 250.0, 1.5e-3, 1.5e-6)

    t_da = xr.DataArray(t, dims=("hybrid", "y", "x"))
    q_da = xr.DataArray(q, dims=("hybrid", "y", "x"))
    sp_da = xr.DataArray(ps, dims=("y", "x"))
    orog_da = xr.DataArray(orog, dims=("y", "x"))

    for method in ("wmo", "troplev", "humidity"):
        cfg = {"wmo_lapse_rate": 0.0022} if method == "wmo" else None
        ref = fp.diagnose_tropopause(
            t_da,
            specific_humidity=q_da,
            surface_pressure=sp_da,
            hybrid_coefficients=(ak, bk),
            orography_geopotential=orog_da,
            method=method,
            config=cfg,
            auto_stream=False,
        )
        got = fp.diagnose_tropopause(
            t_da,
            specific_humidity=q_da,
            surface_pressure=sp_da,
            hybrid_coefficients=(ak, bk),
            orography_geopotential=orog_da,
            method=method,
            config=cfg,
            chunks={"hybrid": 4},
            auto_stream=True,
        )
        np.testing.assert_array_equal(
            got["level_index"].values, ref["level_index"].values, err_msg=method
        )
        for v in ("pressure", "temperature", "geopotential"):
            np.testing.assert_allclose(
                got[v].values,
                ref[v].values,
                rtol=1e-10,
                atol=1e-7,
                err_msg=f"{method}:{v}",
            )

    # Direct accumulator with mode + orog + config + q
    acc = fp.StreamingTropopauseAccumulator.hybrid(
        ak, bk, ps, mode="humidity", orog=orog
    )
    assert acc.ncol == ncol
    for ks, ke in _bottom_up_ranges(nlev, 5):
        if acc.update(ks, ke, t[ks:ke], q[ks:ke]):
            break
    out = acc.finalize(consume=True)
    assert "geopotential" in out and out["geopotential"].shape == (ncol,)


def test_budget_column_storage_moments_and_legacy_dict_compat() -> None:
    d = _synthetic_atmosphere(ncol=8, nlev=20)
    ak, bk, ps, orog = d["ak"], d["bk"], d["ps"], d["orog"]
    t, q, u, v, p_half = d["t"], d["q"], d["u"], d["v"], d["p_half"]
    nlev = ak.size - 1
    du = 0.25 - 0.05 * np.arange(8, dtype=np.float64)
    dv = -0.15 + 0.03 * np.arange(8, dtype=np.float64)
    tc = fp.ThermodynamicConstants(
        rd=287.058,
        rv=461.5,
        retv=461.5 / 287.058 - 1.0,
        g=9.80665,
        cp_dry=1004.7,
        cp_vapor=1846.1,
        c_liquid=4218.0,
        lv=2_500_800.0,
        t_ref=273.15,
    )
    t_ref_h = 273.15
    dp = p_half[:, 1:] - p_half[:, :-1]
    w = dp / tc.g

    for form in ("coupled", "atmospheric", "classic"):
        if form == "coupled":
            cp_eff = (1.0 - q) * tc.cp_dry + q * tc.c_liquid
        elif form == "atmospheric":
            cp_eff = (1.0 - q) * tc.cp_dry
        else:
            cp_eff = np.full_like(q, tc.cp_dry)

        # Reconstruct exact hydrostatic full-level geopotential from surface phis
        r_moist = tc.rd + (tc.rv - tc.rd) * q
        phi_half = orog.copy()
        phi_full = np.empty_like(t)
        for k in range(nlev - 1, -1, -1):
            p0 = p_half[:, k]
            p1 = p_half[:, k + 1]
            dp_k = p1 - p0
            if k == 0:
                alpha_k = np.full_like(p1, np.log(2.0))
                ln_r = alpha_k
            else:
                ln_r = np.log(p1 / p0)
                alpha_k = 1.0 - (p0 / dp_k) * ln_r
            rt_k = r_moist[:, k] * t[:, k]
            phi_full[:, k] = phi_half + alpha_k * rt_k
            phi_half = phi_half + ln_r * rt_k

        expected_h_storage = np.sum(
            w * (cp_eff * (t - t_ref_h) + phi_full - r_moist * t), axis=1
        )
        expected_rm_t = np.sum(w * r_moist * t, axis=1)
        # Hydrostatic telescoping with zero-top (ak[0] == 0):
        # integral(Phi - R_m * T) dp/g == Phi_s * M_tot + (ln(2) - 1) * p_{1/2} * R_m,0 * T_0 / g
        expected_telescoped = (
            np.sum(w * (cp_eff * (t - t_ref_h) + orog[:, None]), axis=1)
            + (np.log(2.0) - 1.0) * p_half[:, 1] * r_moist[:, 0] * t[:, 0] / tc.g
        )

        acc_h = fp.StreamingBudgetAccumulator.hybrid(
            ak,
            bk,
            ps,
            phis=orog,
            constants=tc,
            enthalpy_reference_temp=t_ref_h,
            formulation=form,
        )
        acc_p = fp.StreamingBudgetAccumulator.pressure(
            8,
            nlev,
            reversed=False,
            phis=orog,
            constants=tc,
            enthalpy_reference_temp=t_ref_h,
            formulation=form,
        )
        for ks, ke in _bottom_up_ranges(nlev, 5):
            acc_h.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke])
            acc_p.update(
                ks,
                ke,
                u[:, ks:ke],
                v[:, ks:ke],
                q[:, ks:ke],
                t[:, ks:ke],
                p_half=p_half[:, ks : ke + 1],
            )

        mom_h = acc_h.finalize(consume=False)
        mom_p = acc_p.finalize(consume=False)
        np.testing.assert_allclose(
            mom_h["m_h_storage"],
            expected_h_storage,
            rtol=1e-12,
            atol=1e-9,
            err_msg=form,
        )
        np.testing.assert_allclose(
            mom_p["m_h_storage"],
            expected_h_storage,
            rtol=1e-12,
            atol=1e-9,
            err_msg=form,
        )
        np.testing.assert_allclose(
            mom_h["m_h_storage"],
            expected_telescoped,
            rtol=1e-12,
            atol=1e-9,
            err_msg=form,
        )
        np.testing.assert_allclose(
            mom_h["m_h"] - mom_h["m_h_storage"],
            expected_rm_t,
            rtol=1e-12,
            atol=1e-9,
            err_msg=form,
        )
        np.testing.assert_allclose(
            mom_p["m_h"] - mom_p["m_h_storage"],
            expected_rm_t,
            rtol=1e-12,
            atol=1e-9,
            err_msg=form,
        )
        assert np.all(mom_h["m_h_storage"] < mom_h["m_h"])

        fin_h = acc_h.finalize_budget(du, dv, consume=True)
        fin_fn = fp.finalize_budget(mom_h, du, dv)
        expected_total = expected_h_storage + mom_h["m_lq"] + fin_h["m_k"]
        np.testing.assert_allclose(
            fin_h["m_total_storage"],
            expected_total,
            rtol=1e-14,
            atol=1e-9,
            err_msg=form,
        )
        np.testing.assert_allclose(
            fin_fn["m_total_storage"],
            expected_total,
            rtol=1e-14,
            atol=1e-9,
            err_msg=form,
        )

        # Two-T_ref invariance: shifting T_0 shifts m_h_storage and m_h identically;
        # for Atmospheric this equals -cp_dry * T_0 * m_dry (cancelling under dry-mass continuity).
        acc_t0 = fp.StreamingBudgetAccumulator.hybrid(
            ak,
            bk,
            ps,
            phis=orog,
            constants=tc,
            enthalpy_reference_temp=0.0,
            formulation=form,
        )
        for ks, ke in _bottom_up_ranges(nlev, 5):
            acc_t0.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke])
        mom_t0 = acc_t0.finalize()
        np.testing.assert_allclose(
            mom_h["m_h_storage"] - mom_t0["m_h_storage"],
            mom_h["m_h"] - mom_t0["m_h"],
            rtol=1e-12,
            atol=1e-6,
            err_msg=form,
        )
        if form == "atmospheric":
            np.testing.assert_allclose(
                mom_h["m_h_storage"] - mom_t0["m_h_storage"],
                -tc.cp_dry * t_ref_h * mom_t0["m_dry"],
                rtol=1e-12,
                atol=1e-6,
            )

        # Shifting phis shifts m_h_storage by delta_phis * (m_dry + m_q)
        acc_zero = fp.StreamingBudgetAccumulator.hybrid(
            ak,
            bk,
            ps,
            phis=None,
            constants=tc,
            enthalpy_reference_temp=t_ref_h,
            formulation=form,
        )
        for ks, ke in _bottom_up_ranges(nlev, 5):
            acc_zero.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke])
        mom_zero = acc_zero.finalize()
        np.testing.assert_allclose(
            mom_h["m_h_storage"] - mom_zero["m_h_storage"],
            orog * (mom_zero["m_dry"] + mom_zero["m_q"]),
            rtol=1e-12,
            atol=1e-9,
        )

    # Truncated column (p_top > 0) hydrostatic parity and explicit retv override
    ak_trunc = ak.copy()
    ak_trunc[0] = 500.0
    p_half_trunc = ak_trunc[None, :] + bk[None, :] * ps[:, None]
    dp_trunc = p_half_trunc[:, 1:] - p_half_trunc[:, :-1]
    tc_retv = fp.ThermodynamicConstants(
        rd=tc.rd,
        rv=tc.rv,
        retv=0.62,
        g=tc.g,
        cp_dry=tc.cp_dry,
        cp_vapor=tc.cp_vapor,
        c_liquid=tc.c_liquid,
        lv=tc.lv,
        t_ref=tc.t_ref,
    )
    acc_trunc = fp.StreamingBudgetAccumulator.hybrid(
        ak_trunc,
        bk,
        ps,
        phis=orog,
        constants=tc_retv,
        enthalpy_reference_temp=t_ref_h,
        formulation="atmospheric",
    )
    for ks, ke in _bottom_up_ranges(nlev, 5):
        acc_trunc.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke])
    mom_trunc = acc_trunc.finalize()
    r_moist_retv = tc_retv.rd * (1.0 + tc_retv.retv * q)
    phi_top = orog.copy()
    for k in range(nlev - 1, -1, -1):
        phi_top = phi_top + r_moist_retv[:, k] * t[:, k] * np.log(
            p_half_trunc[:, k + 1] / p_half_trunc[:, k]
        )
    expected_trunc_rm_t = np.sum((dp_trunc / tc_retv.g) * r_moist_retv * t, axis=1)
    expected_trunc_storage = (
        np.sum(
            (dp_trunc / tc_retv.g)
            * ((1.0 - q) * tc_retv.cp_dry * (t - t_ref_h) + orog[:, None]),
            axis=1,
        )
        - p_half_trunc[:, 0] * (phi_top - orog) / tc_retv.g
    )
    np.testing.assert_allclose(
        mom_trunc["m_h"] - mom_trunc["m_h_storage"],
        expected_trunc_rm_t,
        rtol=1e-12,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        mom_trunc["m_h_storage"],
        expected_trunc_storage,
        rtol=1e-12,
        atol=1e-8,
    )

    # Scaling g=1.0 scales m_h_storage and m_total_storage by tc.g
    tc_g1 = fp.ThermodynamicConstants(
        rd=tc.rd,
        rv=tc.rv,
        retv=tc.retv,
        g=1.0,
        cp_dry=tc.cp_dry,
        cp_vapor=tc.cp_vapor,
        c_liquid=tc.c_liquid,
        lv=tc.lv,
        t_ref=tc.t_ref,
    )
    acc_g1 = fp.StreamingBudgetAccumulator.hybrid(
        ak,
        bk,
        ps,
        phis=orog,
        constants=tc_g1,
        enthalpy_reference_temp=t_ref_h,
        formulation="classic",
    )
    for ks, ke in _bottom_up_ranges(nlev, 5):
        acc_g1.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke])
    mom_g1 = acc_g1.finalize(consume=False)
    fin_g1 = acc_g1.finalize_budget(du, dv, consume=True)
    np.testing.assert_allclose(
        mom_g1["m_h_storage"], mom_h["m_h_storage"] * tc.g, rtol=1e-12, atol=1e-6
    )
    np.testing.assert_allclose(
        fin_g1["m_total_storage"],
        fin_h["m_total_storage"] * tc.g,
        rtol=1e-12,
        atol=1e-6,
    )

    # reversed=True matches reversed=False on m_h_storage and m_total_storage
    acc_rev = fp.StreamingBudgetAccumulator.pressure(
        8,
        nlev,
        reversed=True,
        phis=orog,
        constants=tc,
        enthalpy_reference_temp=t_ref_h,
        formulation="classic",
    )
    u_rev = np.ascontiguousarray(u[:, ::-1])
    v_rev = np.ascontiguousarray(v[:, ::-1])
    q_rev = np.ascontiguousarray(q[:, ::-1])
    t_rev = np.ascontiguousarray(t[:, ::-1])
    ph_rev = np.ascontiguousarray(p_half[:, ::-1])
    for ks in range(0, nlev, 5):
        ke = min(nlev, ks + 5)
        acc_rev.update(
            ks,
            ke,
            u_rev[:, ks:ke],
            v_rev[:, ks:ke],
            q_rev[:, ks:ke],
            t_rev[:, ks:ke],
            p_half=ph_rev[:, ks : ke + 1],
        )
    mom_rev = acc_rev.finalize(consume=False)
    fin_rev = acc_rev.finalize_budget(du, dv, consume=True)
    np.testing.assert_allclose(
        mom_rev["m_h_storage"], mom_p["m_h_storage"], rtol=1e-12, atol=1e-6
    )
    np.testing.assert_allclose(
        fin_rev["m_total_storage"], fin_h["m_total_storage"], rtol=1e-12, atol=1e-6
    )

    # skipna=False propagates NaN into m_h_storage and m_total_storage for affected column only;
    # skipna=True skips the single NaN layer and yields finite outputs.
    t_nan = t.copy()
    t_nan[2, 3] = np.nan
    acc_nan = fp.StreamingBudgetAccumulator.hybrid(
        ak,
        bk,
        ps,
        phis=orog,
        constants=tc,
        enthalpy_reference_temp=t_ref_h,
        formulation="classic",
        skipna=False,
    )
    acc_skip = fp.StreamingBudgetAccumulator.hybrid(
        ak,
        bk,
        ps,
        phis=orog,
        constants=tc,
        enthalpy_reference_temp=t_ref_h,
        formulation="classic",
        skipna=True,
    )
    for ks, ke in _bottom_up_ranges(nlev, 5):
        acc_nan.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t_nan[:, ks:ke])
        acc_skip.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t_nan[:, ks:ke])
    mom_nan = acc_nan.finalize(consume=False)
    fin_nan = acc_nan.finalize_budget(du, dv, consume=True)
    assert np.isnan(mom_nan["m_h_storage"][2])
    assert np.isnan(fin_nan["m_total_storage"][2])
    assert np.all(np.isfinite(np.delete(mom_nan["m_h_storage"], 2)))
    assert np.all(np.isfinite(np.delete(fin_nan["m_total_storage"], 2)))
    mom_skip = acc_skip.finalize(consume=False)
    fin_skip = acc_skip.finalize_budget(du, dv, consume=True)
    assert np.all(np.isfinite(mom_skip["m_h_storage"]))
    assert np.all(np.isfinite(fin_skip["m_total_storage"]))

    # Legacy 17-moment dicts omit m_h_storage and remain supported without m_total_storage
    legacy_moments = {k: v for k, v in mom_h.items() if k != "m_h_storage"}
    legacy_fin = fp.finalize_budget(legacy_moments, du, dv)
    assert "m_total_storage" not in legacy_fin
    assert set(legacy_fin) == {
        "f_dry_u",
        "f_dry_v",
        "f_q_u",
        "f_q_v",
        "f_lq_u",
        "f_lq_v",
        "f_h_u",
        "f_h_v",
        "m_k",
        "f_ku",
        "f_kv",
        "f_total_u",
        "f_total_v",
    }

    # Empty grid retains m_h_storage and m_total_storage keys with shape (0,)
    empty_acc = fp.StreamingBudgetAccumulator.pressure(0, nlev)
    empty_mom = empty_acc.finalize()
    assert empty_mom["m_h_storage"].shape == (0,)
    empty_fin = empty_acc.finalize_budget(np.zeros(0), np.zeros(0))
    assert empty_fin["m_total_storage"].shape == (0,)


def test_streaming_budget_skipna_hydrostatic_nan_gaps_parity() -> None:
    """skipna=True hydrostatic NaN gaps match StreamingColumnIntegralAccumulator & monolithic."""
    nlev, n_outer, n_inner = 6, 2, 3
    ncol = n_outer * n_inner
    ak = np.array(
        [0.0, 12_000.0, 28_000.0, 48_000.0, 68_000.0, 86_000.0, 0.0], dtype=np.float64
    )
    bk = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    ps = np.array(
        [100_000.0, 99_500.0, 101_000.0, 98_500.0, 100_500.0, 100_000.0],
        dtype=np.float64,
    )
    phis = np.array([0.0, 1_200.0, 500.0, 2_400.0, 800.0, 300.0], dtype=np.float64)

    # Shape (nlev, ncol) top-to-bottom covering bottom single/multi, interior cross-chunk,
    # top-most, combined bottom+interior, and all-NaN columns.
    base_t = np.array([210.0, 228.0, 246.0, 264.0, 280.0, 294.0], dtype=np.float64)
    t = base_t[:, None] + np.arange(ncol, dtype=np.float64)[None, :] * 1.3
    t[5, 0] = np.nan
    t[4:, 1] = np.nan
    t[2:4, 2] = np.nan
    t[0, 3] = np.nan
    t[5, 4] = np.nan
    t[2, 4] = np.nan
    t[:, 5] = np.nan

    q = np.zeros_like(t)
    u = (
        4.0
        + np.arange(nlev, dtype=np.float64)[:, None] * 0.7
        - np.arange(ncol)[None, :] * 0.5
    )
    v = (
        -2.0
        + np.arange(nlev, dtype=np.float64)[:, None] * 0.3
        + np.arange(ncol)[None, :] * 0.2
    )

    # Reference 1: monolithic diagnose_column_energy (skipna=True)
    dse_raw, _mse_raw = fp.diagnose_column_energy(
        t,
        q,
        orography_geopotential=phis,
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
        skipna=True,
        auto_stream=False,
    )
    dse_mono = np.asarray(dse_raw, dtype=np.float64)

    # Reference 2: StreamingColumnIntegralAccumulator (column_energy, skipna=True)
    c_acc = fp.StreamingColumnIntegralAccumulator.hybrid(
        "column_energy", ak, bk, ps, phis=phis, has_q=True, skipna=True, vertical_axis=0
    )
    c_acc.update_energy(0, nlev, t, q=q)
    dse_stream = np.asarray(c_acc.finalize()["dse"], dtype=np.float64)
    np.testing.assert_allclose(
        dse_stream, dse_mono, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    assert np.isnan(dse_mono[5])
    assert np.all(np.isfinite(dse_mono[:5]))

    # Single-chunk StreamingBudgetAccumulator (hybrid)
    b_single = fp.StreamingBudgetAccumulator.hybrid(
        ak,
        bk,
        ps,
        phis=phis,
        skipna=True,
        enthalpy_reference_temp=0.0,
        formulation="classic",
        vertical_axis=0,
    )
    b_single.update(0, nlev, u, v, q, t)
    ref_mom = b_single.finalize()
    np.testing.assert_allclose(
        ref_mom["m_h"], dse_mono, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        ref_mom["m_h"], dse_stream, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Chunked hybrid (chunk_levels=1 and 3) in both 1D (nlev, ncol) and strided (n_outer, nlev, n_inner)
    u3 = np.ascontiguousarray(u.T.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1))
    v3 = np.ascontiguousarray(v.T.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1))
    q3 = np.ascontiguousarray(q.T.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1))
    t3 = np.ascontiguousarray(t.T.reshape(n_outer, n_inner, nlev).transpose(0, 2, 1))
    ps2 = ps.reshape(n_outer, n_inner)
    phis2 = phis.reshape(n_outer, n_inner)

    for cl in (1, 3):
        b_1d = fp.StreamingBudgetAccumulator.hybrid(
            ak,
            bk,
            ps,
            phis=phis,
            skipna=True,
            enthalpy_reference_temp=None,
            formulation="classic",
            vertical_axis=0,
        )
        b_3d = fp.StreamingBudgetAccumulator.hybrid(
            ak,
            bk,
            ps2,
            phis=phis2,
            skipna=True,
            enthalpy_reference_temp=None,
            formulation="classic",
            vertical_axis=1,
        )
        for ks, ke in _bottom_up_ranges(nlev, cl):
            b_1d.update(ks, ke, u[ks:ke], v[ks:ke], q[ks:ke], t[ks:ke])
            b_3d.update(
                ks,
                ke,
                u3[:, ks:ke, :],
                v3[:, ks:ke, :],
                q3[:, ks:ke, :],
                t3[:, ks:ke, :],
            )
        m_1d = b_1d.finalize()
        m_3d = b_3d.finalize()
        for key in ("m_h", "m_h_storage", "f_h_u", "f_h_v"):
            np.testing.assert_allclose(
                m_1d[key], ref_mom[key], rtol=1e-12, atol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                m_3d[key].reshape(-1),
                ref_mom[key],
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )

    # Pressure mode (reversed=False and reversed=True) with chunk_levels=1 and 3
    p_half = ak[:, None] + bk[:, None] * ps[None, :]
    p_half_rev = np.ascontiguousarray(p_half[::-1, :])
    u_rev = np.ascontiguousarray(u[::-1, :])
    v_rev = np.ascontiguousarray(v[::-1, :])
    q_rev = np.ascontiguousarray(q[::-1, :])
    t_rev = np.ascontiguousarray(t[::-1, :])
    for reversed_flag in (False, True):
        us, vs, qs, ts, phs = (
            (u_rev, v_rev, q_rev, t_rev, p_half_rev)
            if reversed_flag
            else (u, v, q, t, p_half)
        )
        for cl in (1, 3):
            bp = fp.StreamingBudgetAccumulator.pressure(
                ncol,
                nlev,
                reversed=reversed_flag,
                phis=phis,
                skipna=True,
                enthalpy_reference_temp=None,
                formulation="classic",
                vertical_axis=0,
            )
            ranges = (
                [(ks, min(nlev, ks + cl)) for ks in range(0, nlev, cl)]
                if reversed_flag
                else _bottom_up_ranges(nlev, cl)
            )
            for ks, ke in ranges:
                bp.update(
                    ks,
                    ke,
                    us[ks:ke],
                    vs[ks:ke],
                    qs[ks:ke],
                    ts[ks:ke],
                    p_half=phs[ks : ke + 1],
                )
            mp = bp.finalize()
            np.testing.assert_allclose(
                mp["m_h"], dse_mono, rtol=1e-11, atol=1e-12, equal_nan=True
            )
            np.testing.assert_allclose(
                mp["m_h_storage"],
                ref_mom["m_h_storage"],
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                mp["f_h_u"], ref_mom["f_h_u"], rtol=1e-12, atol=1e-12, equal_nan=True
            )


def test_streaming_budget_ref_temp_none_merge_memory_and_empty_finalize() -> None:
    """Validate enthalpy_reference_temp=None, merge None vs 0.0, pressure p_half memory, and empty finalize."""
    xr = pytest.importorskip("xarray")
    import fullpos._fullpos_rs as rs

    nlev, ncol = 4, 3
    ak = np.array([0.0, 20_000.0, 50_000.0, 80_000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    ps = np.array([100_000.0, 98_000.0, 96_000.0], dtype=np.float64)
    phis = np.array([0.0, 400.0, 1_000.0], dtype=np.float64)
    p_half_1d = np.array(
        [0.0, 20_000.0, 50_000.0, 80_000.0, 100_000.0], dtype=np.float64
    )

    u = np.full((nlev, ncol), 6.0, dtype=np.float64)
    v = np.full((nlev, ncol), -3.0, dtype=np.float64)
    q = np.full((nlev, ncol), 0.005, dtype=np.float64)
    t = (
        np.array([[220.0], [250.0], [275.0], [290.0]], dtype=np.float64)
        + np.arange(ncol)[None, :]
    )
    phi = np.array(
        [[120_000.0], [60_000.0], [25_000.0], [5_000.0]], dtype=np.float64
    ) + np.zeros((1, ncol))

    # 1. enthalpy_reference_temp=None accepted across Python wrapper, native class, and xarray accessor
    b_none = fp.StreamingBudgetAccumulator.hybrid(
        ak, bk, ps, phis=phis, enthalpy_reference_temp=None, vertical_axis=0
    )
    b_zero = fp.StreamingBudgetAccumulator.hybrid(
        ak, bk, ps, phis=phis, enthalpy_reference_temp=0.0, vertical_axis=0
    )
    b_none.update(0, nlev, u, v, q, t)
    b_zero.update(0, nlev, u, v, q, t)
    m_none = b_none.finalize()
    m_zero = b_zero.finalize()
    for key in ("m_h", "m_h_storage", "f_h_u"):
        np.testing.assert_allclose(m_none[key], m_zero[key], rtol=1e-15, atol=0.0)

    # Native Rust bindings accept None and reject NaN/inf/bool
    rs_h_none = rs.StreamingBudgetAccumulator.hybrid(
        ak, bk, ps, enthalpy_reference_temp=None
    )
    rs_p_none = rs.StreamingBudgetAccumulator.pressure(
        ncol, nlev, enthalpy_reference_temp=None
    )
    assert rs_h_none.levels_accumulated == 0 and rs_p_none.levels_accumulated == 0
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            fp.StreamingBudgetAccumulator.hybrid(
                ak, bk, ps, enthalpy_reference_temp=bad_val
            )
        with pytest.raises(ValueError):
            fp.StreamingBudgetAccumulator.pressure(
                ncol, nlev, enthalpy_reference_temp=bad_val
            )
    with pytest.raises(TypeError):
        fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps, enthalpy_reference_temp=True)

    # xarray accessor accepts enthalpy_reference_temp=None cleanly
    ds = xr.Dataset(
        {
            "u": (("level", "col"), u),
            "v": (("level", "col"), v),
            "q": (("level", "col"), q),
            "t": (("level", "col"), t),
            "sp": (("col",), ps),
        }
    )
    out_none = ds.fp.streaming_budget(
        hybrid_coefficients=(ak, bk),
        surface_pressure="sp",
        enthalpy_reference_temp=None,
    )
    out_zero = ds.fp.streaming_budget(
        hybrid_coefficients=(ak, bk), surface_pressure="sp", enthalpy_reference_temp=0.0
    )
    np.testing.assert_allclose(
        out_none["m_h"].values, out_zero["m_h"].values, rtol=1e-15, atol=0.0
    )

    # 2. merge() with enthalpy_reference_temp=None vs 0.0 matches unsplit accumulation
    p_unsplit = fp.StreamingBudgetAccumulator.pressure(
        ncol, nlev, phis=phis, enthalpy_reference_temp=None, vertical_axis=0
    )
    p_unsplit.update(0, nlev, u, v, q, t, phi=phi, p_half=p_half_1d)
    p_ref = p_unsplit.finalize()

    p_a = fp.StreamingBudgetAccumulator.pressure(
        ncol, nlev, phis=phis, enthalpy_reference_temp=None, vertical_axis=0
    )
    p_b = fp.StreamingBudgetAccumulator.pressure(
        ncol, nlev, phis=phis, enthalpy_reference_temp=0.0, vertical_axis=0
    )
    p_a.update(0, 2, u[:2], v[:2], q[:2], t[:2], phi=phi[:2], p_half=p_half_1d[:3])
    p_b.update(2, 4, u[2:], v[2:], q[2:], t[2:], phi=phi[2:], p_half=p_half_1d[2:])
    p_a.merge(p_b)
    p_got = p_a.finalize()
    for key in ("m_dry", "m_h", "m_h_storage", "f_h_u"):
        np.testing.assert_allclose(p_got[key], p_ref[key], rtol=1e-12, atol=1e-12)

    p_diff = fp.StreamingBudgetAccumulator.pressure(
        ncol, nlev, phis=phis, enthalpy_reference_temp=273.15, vertical_axis=0
    )
    with pytest.raises(ValueError):
        p_a.merge(p_diff)

    # 3. Pressure-mode estimate_memory_bytes accounts for p_half (+1 input per level vs hybrid)
    est_hyb = fp.StreamingBudgetAccumulator.hybrid(
        ak, bk, ps, phis=phis
    ).estimate_memory_bytes(2)
    est_pres = fp.StreamingBudgetAccumulator.pressure(
        ncol, nlev, phis=phis
    ).estimate_memory_bytes(2)
    assert est_pres.per_level_input_bytes == 5 * ncol * 4
    assert est_hyb.per_level_input_bytes == 4 * ncol * 4
    assert est_pres.per_level_input_bytes > est_hyb.per_level_input_bytes

    # 4. Empty finalize() (levels_accumulated == 0) consistently emits 0.0 for skipna=False and skipna=True
    for skipna in (False, True):
        h_empty = fp.StreamingBudgetAccumulator.hybrid(
            ak, bk, ps, phis=phis, skipna=skipna
        )
        p_empty = fp.StreamingBudgetAccumulator.pressure(
            ncol, nlev, phis=phis, skipna=skipna
        )
        for mom in (h_empty.finalize(), p_empty.finalize()):
            np.testing.assert_array_equal(
                mom["m_dry"], np.zeros(ncol, dtype=np.float64)
            )
            np.testing.assert_array_equal(mom["m_h"], np.zeros(ncol, dtype=np.float64))
            np.testing.assert_array_equal(
                mom["m_h_storage"], np.zeros(ncol, dtype=np.float64)
            )
        fin_empty = p_empty.finalize_budget(np.ones(ncol), -np.ones(ncol))
        np.testing.assert_array_equal(
            fin_empty["m_total_storage"], np.zeros(ncol, dtype=np.float64)
        )

        # After ingesting all-NaN layers, both skipna=False and skipna=True still emit NaN
        all_nan = fp.StreamingBudgetAccumulator.hybrid(
            ak, bk, ps, phis=phis, skipna=skipna, vertical_axis=0
        )
        all_nan.update(0, nlev, u, v, q, np.full_like(t, np.nan))
        nan_mom = all_nan.finalize()
        assert np.all(np.isnan(nan_mom["m_h"]))
        assert np.all(np.isnan(nan_mom["m_h_storage"]))


def test_streaming_vertical_interp_promotes_f32_accumulator_on_f64_chunks() -> None:
    nlev, ny, nx = 20, 2, 3
    ak, bk = _build_hybrid_levels(nlev)
    ps = np.linspace(96_000.0, 101_500.0, ny * nx, dtype=np.float64).reshape(ny, nx)
    orog = np.linspace(100.0, 1200.0, ny * nx, dtype=np.float64).reshape(ny, nx)
    pf = 0.5 * (
        ak[:-1, None, None]
        + bk[:-1, None, None] * ps[None, :, :]
        + ak[1:, None, None]
        + bk[1:, None, None] * ps[None, :, :]
    )
    sig = np.clip(pf / ps[None, :, :], 1e-3, 1.0)
    q64 = 1.000000123456789 + 0.01 * sig**2
    t64 = 220.000000123456 + 65.0 * sig
    u64 = 10.000000123456 + 15.0 * (1.0 - sig)
    v64 = -5.000000123456 + 8.0 * sig
    tgt_p = np.array([92_000.0, 70_000.0, 45_000.0, 20_000.0], dtype=np.float64)

    for mode, f0_64, f1_64 in [
        ("ppq", q64, None),
        ("ppt", t64, None),
        ("ppuv", u64, v64),
        ("ppgeop", t64, None),
    ]:
        acc64 = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak,
            bk,
            ps,
            tgt_p,
            orog=orog if mode == "ppgeop" else None,
            input_itemsize=8,
        )
        acc_prom = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak,
            bk,
            ps,
            tgt_p,
            orog=orog if mode == "ppgeop" else None,
            input_itemsize=4,
        )
        for ks, ke in _bottom_up_ranges(nlev, 6):
            c1 = f1_64[ks:ke] if f1_64 is not None else None
            acc64.update(ks, ke, f0_64[ks:ke], c1)
            acc_prom.update(ks, ke, f0_64[ks:ke], c1)

        ref = acc64.finalize(consume=True)
        got = acc_prom.finalize(consume=False)
        if mode == "ppuv":
            assert isinstance(got, tuple) and isinstance(ref, tuple)
            assert got[0].dtype == np.float64 and got[1].dtype == np.float64
            np.testing.assert_allclose(got[0], ref[0], rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(got[1], ref[1], rtol=1e-14, atol=1e-14)
        else:
            assert isinstance(got, np.ndarray) and isinstance(ref, np.ndarray)
            assert got.dtype == np.float64
            np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)

        # Verify reset() reuse remains float64 and accurate
        acc_prom.reset()
        for ks, ke in _bottom_up_ranges(nlev, 10):
            c1 = f1_64[ks:ke] if f1_64 is not None else None
            acc_prom.update(ks, ke, f0_64[ks:ke], c1)
        got_reused = acc_prom.finalize(consume=True)
        if mode == "ppuv":
            assert isinstance(got_reused, tuple) and isinstance(ref, tuple)
            assert (
                got_reused[0].dtype == np.float64 and got_reused[1].dtype == np.float64
            )
            np.testing.assert_allclose(got_reused[0], ref[0], rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(got_reused[1], ref[1], rtol=1e-14, atol=1e-14)
        else:
            assert isinstance(got_reused, np.ndarray) and isinstance(ref, np.ndarray)
            assert got_reused.dtype == np.float64
            np.testing.assert_allclose(got_reused, ref, rtol=1e-14, atol=1e-14)

    # Mixed f32 then f64 chunks on input_itemsize=4 accumulator across all modes
    q32 = q64.astype(np.float32)
    t32 = t64.astype(np.float32)
    u32 = u64.astype(np.float32)
    v32 = v64.astype(np.float32)
    ranges = _bottom_up_ranges(nlev, 7)
    for mode, f0_32, f1_32, f0_64, f1_64 in [
        ("ppq", q32, None, q64, None),
        ("ppt", t32, None, t64, None),
        ("ppuv", u32, v32, u64, v64),
        ("ppgeop", t32, None, t64, None),
    ]:
        acc_mixed = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak,
            bk,
            ps,
            tgt_p,
            orog=orog if mode == "ppgeop" else None,
            input_itemsize=4,
        )
        acc_ref = fp.StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak,
            bk,
            ps,
            tgt_p,
            orog=orog if mode == "ppgeop" else None,
            input_itemsize=8,
        )
        for idx, (ks, ke) in enumerate(ranges):
            if idx == 0:
                c0 = f0_32[ks:ke]
                c1 = f1_32[ks:ke] if f1_32 is not None else None
            else:
                c0 = f0_64[ks:ke]
                c1 = f1_64[ks:ke] if f1_64 is not None else None
            acc_mixed.update(ks, ke, c0, c1)
            acc_ref.update(ks, ke, c0, c1)

        out_mixed = acc_mixed.finalize(consume=True)
        out_ref = acc_ref.finalize(consume=True)
        if mode == "ppuv":
            assert isinstance(out_mixed, tuple) and isinstance(out_ref, tuple)
            assert out_mixed[0].dtype == np.float64 and out_mixed[1].dtype == np.float64
            np.testing.assert_allclose(out_mixed[0], out_ref[0], rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(out_mixed[1], out_ref[1], rtol=1e-14, atol=1e-14)
        else:
            assert isinstance(out_mixed, np.ndarray) and isinstance(out_ref, np.ndarray)
            assert out_mixed.dtype == np.float64
            np.testing.assert_allclose(out_mixed, out_ref, rtol=1e-14, atol=1e-14)


def test_streaming_column_integral_empty_finalize_and_post_consume_guards() -> None:
    """Uniform ValueError on 0-level finalize and RuntimeError after consume."""
    nlev, ncol = 4, 2
    ak = np.array([0.0, 20_000.0, 50_000.0, 80_000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    ps = np.array([100_000.0, 98_000.0], dtype=np.float64)
    p_half_1d = np.array(
        [0.0, 20_000.0, 50_000.0, 80_000.0, 100_000.0], dtype=np.float64
    )
    p_full_1d = np.array([10_000.0, 35_000.0, 65_000.0, 90_000.0], dtype=np.float64)

    empty_accs = [
        fp.StreamingColumnIntegralAccumulator.hybrid("generic", ak, bk, ps),
        fp.StreamingColumnIntegralAccumulator.half_pressure_1d(
            "generic", ncol, p_half_1d
        ),
        fp.StreamingColumnIntegralAccumulator.full_pressure_1d(
            "generic", ncol, p_full_1d
        ),
        fp.StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic", ncol, nlev
        ),
        fp.StreamingColumnIntegralAccumulator.full_pressure_chunked(
            "generic", ncol, nlev
        ),
    ]
    for acc in empty_accs:
        with pytest.raises(ValueError, match="no|any vertical levels|ingested"):
            acc.finalize()
        with pytest.raises(ValueError, match="no|any vertical levels|ingested"):
            acc.finalize(consume=True)

    cumsum = fp.StreamingColumnCumsumAccumulator(
        (nlev, ncol),
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
    )
    cumsum.update(np.ones((nlev, ncol), dtype=np.float64), k_start=0, k_stop=nlev)
    _ = cumsum.finalize(consume=True)
    with pytest.raises(RuntimeError, match="consumed"):
        cumsum.finalize()
    cumsum.reset()
    assert cumsum.finalize().shape == (ncol,)

    vvel = fp.StreamingVerticalVelocityAccumulator(
        (nlev, ncol),
        hybrid_coefficients=(ak, bk),
        surface_pressure=ps,
        axis=0,
    )
    vvel.update(
        div_chunk=np.full((nlev, ncol), 1.0e-5, dtype=np.float64),
        k_start=0,
        k_stop=nlev,
    )
    _ = vvel.finalize(consume=True)
    with pytest.raises(RuntimeError, match="consumed"):
        vvel.finalize()
    vvel.reset()
    assert vvel.finalize().shape == (ncol,)


@pytest.mark.parametrize(
    ("ncol", "nout"),
    [(0, 1), (2, 0), (0, 0)],
)
@pytest.mark.parametrize(
    ("input_itemsize", "dtype"),
    [(4, np.float32), (8, np.float64)],
)
def test_streaming_vertical_interp_ppuv_zero_size_returns_tuple(
    ncol: int, nout: int, input_itemsize: int, dtype: type[np.floating[Any]]
) -> None:
    """Ppuv finalize must always return a 2-tuple of (ncol, nout) arrays even when empty."""
    ak = np.array([0.0, 20_000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    nlev = ak.size - 1
    ps = np.full(ncol, 100_000.0, dtype=np.float64)
    target_p = np.full(nout, 50_000.0, dtype=np.float64)
    u_chunk = np.zeros((ncol, nlev), dtype=dtype)
    v_chunk = np.zeros((ncol, nlev), dtype=dtype)

    acc = fp.StreamingVerticalInterpAccumulator.hybrid(
        "ppuv",
        ak,
        bk,
        ps,
        target_p,
        input_itemsize=input_itemsize,
    )
    acc.update(0, nlev, u_chunk, v_chunk)

    expected = np.empty((ncol, nout), dtype=dtype)

    out_nc = acc.finalize(consume=False)
    assert isinstance(out_nc, tuple) and len(out_nc) == 2
    u_nc, v_nc = out_nc
    assert u_nc.shape == (ncol, nout) and v_nc.shape == (ncol, nout)
    assert u_nc.dtype == dtype and v_nc.dtype == dtype
    np.testing.assert_array_equal(u_nc, expected)
    np.testing.assert_array_equal(v_nc, expected)

    out_c = acc.finalize(consume=True)
    assert isinstance(out_c, tuple) and len(out_c) == 2
    u_c, v_c = out_c
    assert u_c.shape == (ncol, nout) and v_c.shape == (ncol, nout)
    assert u_c.dtype == dtype and v_c.dtype == dtype
    np.testing.assert_array_equal(u_c, expected)
    np.testing.assert_array_equal(v_c, expected)

    with pytest.raises(RuntimeError, match="consumed"):
        acc.finalize()

    # Reset and re-run on zero-size Ppuv accumulator
    acc.reset()
    acc.update(0, nlev, u_chunk, v_chunk)
    out_reset = acc.finalize(consume=True)
    assert isinstance(out_reset, tuple) and len(out_reset) == 2
    u_r, v_r = out_reset
    assert u_r.shape == (ncol, nout) and v_r.shape == (ncol, nout)
    assert u_r.dtype == dtype and v_r.dtype == dtype
    np.testing.assert_array_equal(u_r, expected)
    np.testing.assert_array_equal(v_r, expected)

    # Single-output modes still return a single ndarray
    acc_q = fp.StreamingVerticalInterpAccumulator.hybrid(
        "ppq",
        ak,
        bk,
        ps,
        target_p,
        input_itemsize=input_itemsize,
    )
    acc_q.update(0, nlev, u_chunk)
    q_nc = acc_q.finalize(consume=False)
    assert isinstance(q_nc, np.ndarray)
    assert q_nc.shape == (ncol, nout) and q_nc.dtype == dtype
    np.testing.assert_array_equal(q_nc, expected)
    q_c = acc_q.finalize(consume=True)
    assert isinstance(q_c, np.ndarray)
    assert q_c.shape == (ncol, nout) and q_c.dtype == dtype
    np.testing.assert_array_equal(q_c, expected)


def test_mixed_precision_streaming_accumulators_match_f64_reference() -> None:
    """Mixed f32/f64 chunks match all-f64 references across every streaming accumulator."""
    nlev, nlat, nlon = 12, 3, 4
    ncol = nlat * nlon
    ak = np.linspace(0.0, 20_000.0, nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64) ** 1.5
    ps = np.linspace(97_000.0, 102_000.0, ncol, dtype=np.float64)
    phis = np.linspace(0.0, 2_500.0, ncol, dtype=np.float64)
    z_sfc = phis / 9.80665

    rng = np.random.default_rng(2026)
    shape = (nlat, nlev, nlon)
    lev_frac = np.linspace(0.0, 1.0, nlev, dtype=np.float32)[None, :, None]
    t32 = (210.0 + 85.0 * lev_frac + rng.normal(0.0, 1.5, size=shape)).astype(
        np.float32
    )
    q32 = (0.0005 + 0.012 * (lev_frac**2) + rng.uniform(0.0, 0.001, size=shape)).astype(
        np.float32
    )
    u32 = rng.normal(8.0, 6.0, size=shape).astype(np.float32)
    v32 = rng.normal(-3.0, 5.0, size=shape).astype(np.float32)
    cc32 = np.clip(
        lev_frac * 0.8 + rng.uniform(-0.1, 0.2, size=shape), 0.0, 1.0
    ).astype(np.float32)
    phi32 = np.broadcast_to(
        ((1.0 - lev_frac) * 140_000.0 + 1_000.0).astype(np.float32), shape
    ).copy()
    p_half_1d_32 = np.linspace(1_000.0, 101_000.0, nlev + 1, dtype=np.float32)
    p_half_3d_32 = np.broadcast_to(
        p_half_1d_32[None, :, None], (nlat, nlev + 1, nlon)
    ).copy()

    # Include a NaN in one column for NaN/skipna parity on column/budget accumulators.
    q32_nan = q32.copy()
    q32_nan[0, 3, 1] = np.float32(np.nan)

    t64 = t32.astype(np.float64)
    q64 = q32.astype(np.float64)
    q64_nan = q32_nan.astype(np.float64)
    u64 = u32.astype(np.float64)
    v64 = v32.astype(np.float64)
    cc64 = cc32.astype(np.float64)
    phi64 = phi32.astype(np.float64)
    p_half_1d_64 = p_half_1d_32.astype(np.float64)
    p_half_3d_64 = p_half_3d_32.astype(np.float64)

    rtol, atol = 1e-11, 1e-12
    chunks = [(0, 4), (4, 8), (8, 12)]

    # 1. StreamingColumnIntegralAccumulator: scalar (chunked pressure), IVT, energy
    for skipna in (False, True):
        sc_mix = rs.StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic", ncol, nlev, skipna=skipna
        )
        sc_ref = rs.StreamingColumnIntegralAccumulator.half_pressure_chunked(
            "generic", ncol, nlev, skipna=skipna
        )
        for ks, ke in chunks:
            sc_mix.update_scalar(
                ks, ke, q32_nan[:, ks:ke, :], p_half_3d_64[:, ks : ke + 1, :]
            )
            sc_ref.update_scalar(
                ks, ke, q64_nan[:, ks:ke, :], p_half_3d_64[:, ks : ke + 1, :]
            )
        np.testing.assert_allclose(
            sc_mix.finalize(), sc_ref.finalize(), rtol=rtol, atol=atol, equal_nan=True
        )

        ivt_mix = rs.StreamingColumnIntegralAccumulator.hybrid(
            "ivt", ak, bk, ps, skipna=skipna
        )
        ivt_ref = rs.StreamingColumnIntegralAccumulator.hybrid(
            "ivt", ak, bk, ps, skipna=skipna
        )
        for ks, ke in chunks:
            ivt_mix.update_ivt(
                ks, ke, q64_nan[:, ks:ke, :], u32[:, ks:ke, :], v32[:, ks:ke, :]
            )
            ivt_ref.update_ivt(
                ks, ke, q64_nan[:, ks:ke, :], u64[:, ks:ke, :], v64[:, ks:ke, :]
            )
        for a, b in zip(ivt_mix.finalize(), ivt_ref.finalize(), strict=True):
            np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)

        en_mix = rs.StreamingColumnIntegralAccumulator.hybrid(
            "energy", ak, bk, ps, has_q=True, has_ke=True, skipna=skipna
        )
        en_ref = rs.StreamingColumnIntegralAccumulator.hybrid(
            "energy", ak, bk, ps, has_q=True, has_ke=True, skipna=skipna
        )
        for ks, ke in chunks:
            en_mix.update_energy(
                ks,
                ke,
                t64[:, ks:ke, :],
                q=q32_nan[:, ks:ke, :],
                phi=phi32[:, ks:ke, :],
                u=u32[:, ks:ke, :],
                v=v64[:, ks:ke, :],
            )
            en_ref.update_energy(
                ks,
                ke,
                t64[:, ks:ke, :],
                q=q64_nan[:, ks:ke, :],
                phi=phi64[:, ks:ke, :],
                u=u64[:, ks:ke, :],
                v=v64[:, ks:ke, :],
            )
        res_en_mix = en_mix.finalize()
        res_en_ref = en_ref.finalize()
        for k in res_en_ref:
            np.testing.assert_allclose(
                res_en_mix[k], res_en_ref[k], rtol=rtol, atol=atol, equal_nan=True
            )

        # 2. StreamingBudgetAccumulator: hybrid and pressure (1D & 3D p_half)
        bh_mix = rs.StreamingBudgetAccumulator.hybrid(
            ak, bk, ps, phis=phis, skipna=skipna
        )
        bh_ref = rs.StreamingBudgetAccumulator.hybrid(
            ak, bk, ps, phis=phis, skipna=skipna
        )
        bp_mix = rs.StreamingBudgetAccumulator.pressure(
            ncol, nlev, phis=phis, skipna=skipna
        )
        bp_ref = rs.StreamingBudgetAccumulator.pressure(
            ncol, nlev, phis=phis, skipna=skipna
        )
        for ks, ke in chunks:
            bh_mix.update(
                ks,
                ke,
                u32[:, ks:ke, :],
                v32[:, ks:ke, :],
                q32_nan[:, ks:ke, :],
                t64[:, ks:ke, :],
                phi=phi32[:, ks:ke, :],
            )
            bh_ref.update(
                ks,
                ke,
                u64[:, ks:ke, :],
                v64[:, ks:ke, :],
                q64_nan[:, ks:ke, :],
                t64[:, ks:ke, :],
                phi=phi64[:, ks:ke, :],
            )
            bp_mix.update(
                ks,
                ke,
                u32[:, ks:ke, :],
                v64[:, ks:ke, :],
                q32_nan[:, ks:ke, :],
                t32[:, ks:ke, :],
                phi=phi64[:, ks:ke, :],
                p_half=p_half_3d_32[:, ks : ke + 1, :],
            )
            bp_ref.update(
                ks,
                ke,
                u64[:, ks:ke, :],
                v64[:, ks:ke, :],
                q64_nan[:, ks:ke, :],
                t64[:, ks:ke, :],
                phi=phi64[:, ks:ke, :],
                p_half=p_half_3d_64[:, ks : ke + 1, :],
            )
        for mix_m, ref_m in (
            (bh_mix.finalize(), bh_ref.finalize()),
            (bp_mix.finalize(), bp_ref.finalize()),
        ):
            for k in ref_m:
                np.testing.assert_allclose(
                    mix_m[k], ref_m[k], rtol=rtol, atol=atol, equal_nan=True
                )

    # 3. StreamingConservativeRemapAccumulator
    dst_p_half = np.array([1_000.0, 30_000.0, 70_000.0, 101_000.0], dtype=np.float64)
    rm_mix = rs.StreamingConservativeRemapAccumulator.pressures(
        ncol, nlev, dst_p_half, method="ppm"
    )
    rm_ref = rs.StreamingConservativeRemapAccumulator.pressures(
        ncol, nlev, dst_p_half, method="ppm"
    )
    for ks, ke in chunks:
        rm_mix.update(ks, ke, q32[:, ks:ke, :], p_half_1d_64[ks : ke + 1])
        rm_ref.update(ks, ke, q64[:, ks:ke, :], p_half_1d_64[ks : ke + 1])
    np.testing.assert_allclose(
        rm_mix.finalize(), rm_ref.finalize(), rtol=rtol, atol=atol, equal_nan=True
    )

    # 4. StreamingVerticalInterpAccumulator (ppuv mixed f32/f64 promotes output to f64)
    tgt_p = np.array([30_000.0, 60_000.0, 85_000.0], dtype=np.float64)
    vi_mix = rs.StreamingVerticalInterpAccumulator.hybrid(
        "ppuv", ak, bk, ps, tgt_p, input_itemsize=4
    )
    vi_ref = rs.StreamingVerticalInterpAccumulator.hybrid(
        "ppuv", ak, bk, ps, tgt_p, input_itemsize=8
    )
    vi_f32 = rs.StreamingVerticalInterpAccumulator.hybrid(
        "ppuv", ak, bk, ps, tgt_p, input_itemsize=4
    )
    for ks, ke in reversed(chunks):
        vi_mix.update(ks, ke, u32[:, ks:ke, :], v64[:, ks:ke, :])
        vi_ref.update(ks, ke, u64[:, ks:ke, :], v64[:, ks:ke, :])
        vi_f32.update(ks, ke, u32[:, ks:ke, :], v32[:, ks:ke, :])
    u_mix_out, v_mix_out = vi_mix.finalize()
    u_ref_out, v_ref_out = vi_ref.finalize()
    u_f32_out, v_f32_out = vi_f32.finalize()
    assert u_mix_out.dtype == np.float64 and v_mix_out.dtype == np.float64
    assert u_f32_out.dtype == np.float32 and v_f32_out.dtype == np.float32
    np.testing.assert_allclose(
        u_mix_out, u_ref_out, rtol=rtol, atol=atol, equal_nan=True
    )
    np.testing.assert_allclose(
        v_mix_out, v_ref_out, rtol=rtol, atol=atol, equal_nan=True
    )

    # 5. StreamingOceanVerticalAccumulator (depth & isopycnal)
    z_src_32 = np.linspace(5.0, 1_105.0, nlev, dtype=np.float32)
    z_src_64 = z_src_32.astype(np.float64)
    z_dst = np.array([50.0, 250.0, 700.0], dtype=np.float64)
    oc_mix = rs.StreamingOceanVerticalAccumulator.create("depth", ncol, nlev, z_dst)
    oc_ref = rs.StreamingOceanVerticalAccumulator.create("depth", ncol, nlev, z_dst)
    for ks, ke in chunks:
        oc_mix.update(ks, ke, t32[:, ks:ke, :], z_src_64[ks:ke])
        oc_ref.update(ks, ke, t64[:, ks:ke, :], z_src_64[ks:ke])
    np.testing.assert_allclose(
        oc_mix.finalize(), oc_ref.finalize(), rtol=rtol, atol=atol, equal_nan=True
    )

    oc_t32 = (22.0 - 15.0 * lev_frac + np.zeros(shape, dtype=np.float32)).astype(
        np.float32
    )
    oc_s32 = (34.5 + 1.0 * lev_frac + np.zeros(shape, dtype=np.float32)).astype(
        np.float32
    )
    oc_t64 = oc_t32.astype(np.float64)
    oc_s64 = oc_s32.astype(np.float64)
    iso_dst = np.array([1025.0, 1026.5, 1027.5], dtype=np.float64)
    iso_mix = rs.StreamingOceanVerticalAccumulator.create(
        "isopycnal", ncol, nlev, iso_dst
    )
    iso_ref = rs.StreamingOceanVerticalAccumulator.create(
        "isopycnal", ncol, nlev, iso_dst
    )
    for ks, ke in chunks:
        iso_mix.update(
            ks,
            ke,
            u32[:, ks:ke, :],
            z_src_32[ks:ke],
            temp=oc_t64[:, ks:ke, :],
            sal=oc_s32[:, ks:ke, :],
        )
        iso_ref.update(
            ks,
            ke,
            u64[:, ks:ke, :],
            z_src_64[ks:ke],
            temp=oc_t64[:, ks:ke, :],
            sal=oc_s64[:, ks:ke, :],
        )
    np.testing.assert_allclose(
        iso_mix.finalize(), iso_ref.finalize(), rtol=rtol, atol=atol, equal_nan=True
    )

    # 6. All seven bottom-up weather streaming accumulators
    storm_u = np.full(ncol, 5.0, dtype=np.float64)
    storm_v = np.full(ncol, 2.0, dtype=np.float64)
    u10 = np.full(ncol, 4.0, dtype=np.float64)
    v10 = np.full(ncol, -1.0, dtype=np.float64)
    precip = np.full(ncol, 1e-4, dtype=np.float64)

    weather_pairs = [
        (
            rs.StreamingFreezingLevelAccumulator.hybrid(ak, bk, ps, z_sfc=z_sfc),
            rs.StreamingFreezingLevelAccumulator.hybrid(ak, bk, ps, z_sfc=z_sfc),
            lambda acc, ks, ke, mix: acc.update(
                ks,
                ke,
                t32[:, ks:ke, :] if mix else t64[:, ks:ke, :],
                q=q64[:, ks:ke, :],
            ),
        ),
        (
            rs.StreamingCloudBaseAccumulator.hybrid(ak, bk, ps, z_sfc=z_sfc),
            rs.StreamingCloudBaseAccumulator.hybrid(ak, bk, ps, z_sfc=z_sfc),
            lambda acc, ks, ke, mix: acc.update(
                ks,
                ke,
                cc32[:, ks:ke, :] if mix else cc64[:, ks:ke, :],
                t64[:, ks:ke, :],
                q=q32[:, ks:ke, :] if mix else q64[:, ks:ke, :],
            ),
        ),
        (
            rs.StreamingSrhAccumulator.hybrid(ak, bk, ps, storm_u, storm_v, orog=phis),
            rs.StreamingSrhAccumulator.hybrid(ak, bk, ps, storm_u, storm_v, orog=phis),
            lambda acc, ks, ke, mix: acc.update(
                ks,
                ke,
                u32[:, ks:ke, :] if mix else u64[:, ks:ke, :],
                v64[:, ks:ke, :],
                t32[:, ks:ke, :] if mix else t64[:, ks:ke, :],
                q=q32[:, ks:ke, :] if mix else q64[:, ks:ke, :],
            ),
        ),
        (
            rs.StreamingWindGustAccumulator.hybrid(ak, bk, ps, u10, v10),
            rs.StreamingWindGustAccumulator.hybrid(ak, bk, ps, u10, v10),
            lambda acc, ks, ke, mix: acc.update(
                ks,
                ke,
                u32[:, ks:ke, :] if mix else u64[:, ks:ke, :],
                v64[:, ks:ke, :],
            ),
        ),
        (
            rs.StreamingPrecipitationTypeAccumulator.hybrid(
                ak, bk, ps, use_wet_bulb=True
            ),
            rs.StreamingPrecipitationTypeAccumulator.hybrid(
                ak, bk, ps, use_wet_bulb=True
            ),
            lambda acc, ks, ke, mix: acc.update(
                ks,
                ke,
                t32[:, ks:ke, :] if mix else t64[:, ks:ke, :],
                precip=precip,
                q=q64[:, ks:ke, :],
            ),
        ),
        (
            rs.StreamingCapeCinAccumulator.hybrid(ak, bk, ps, orog=phis),
            rs.StreamingCapeCinAccumulator.hybrid(ak, bk, ps, orog=phis),
            lambda acc, ks, ke, mix: acc.update(
                ks,
                ke,
                t32[:, ks:ke, :] if mix else t64[:, ks:ke, :],
                q64[:, ks:ke, :],
            ),
        ),
        (
            rs.StreamingTropopauseAccumulator.hybrid(ak, bk, ps, mode=1),
            rs.StreamingTropopauseAccumulator.hybrid(ak, bk, ps, mode=1),
            lambda acc, ks, ke, mix: acc.update(
                ks,
                ke,
                t32[:, ks:ke, :] if mix else t64[:, ks:ke, :],
                q=q64[:, ks:ke, :],
            ),
        ),
    ]

    for acc_mix, acc_ref, step_fn in weather_pairs:
        for ks, ke in reversed(chunks):
            d_mix = step_fn(acc_mix, ks, ke, True)
            d_ref = step_fn(acc_ref, ks, ke, False)
            assert d_mix == d_ref
            if d_mix:
                break
        out_mix = acc_mix.finalize()
        out_ref = acc_ref.finalize()
        if isinstance(out_ref, dict):
            for k in out_ref:
                if out_ref[k] is None:
                    assert out_mix[k] is None
                else:
                    np.testing.assert_allclose(
                        out_mix[k], out_ref[k], rtol=rtol, atol=atol, equal_nan=True
                    )
        else:
            np.testing.assert_allclose(
                out_mix, out_ref, rtol=rtol, atol=atol, equal_nan=True
            )
