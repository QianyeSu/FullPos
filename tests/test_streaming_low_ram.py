"""Tests for ultra-low-RAM planner (<= 4 GiB) and zero-copy consuming finalize(consume=True)
across all Streaming*Accumulator classes (QianyeSu/FullPos#74).
"""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp


def _build_hybrid_levels(nlev: int = 16) -> tuple[np.ndarray, np.ndarray]:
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


def _synthetic_atmosphere(ncol: int = 8, nlev: int = 16) -> dict[str, np.ndarray]:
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
    cc = np.full_like(t, 0.05)
    cc[:, max(0, nlev - 3)] = 0.9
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
        "cc": cc,
    }


def _bottom_up_ranges(nlev: int, cl: int = 4) -> list[tuple[int, int]]:
    out = []
    stop = nlev
    while stop > 0:
        start = max(0, stop - cl)
        out.append((start, stop))
        stop = start
    return out


def _top_down_ranges(nlev: int, cl: int = 4) -> list[tuple[int, int]]:
    return [(ks, min(nlev, ks + cl)) for ks in range(0, nlev, cl)]


def _assert_bit_exact(a, b) -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict)
        assert set(a.keys()) == set(b.keys())
        for k in a:
            _assert_bit_exact(a[k], b[k])
    elif isinstance(a, tuple):
        assert isinstance(b, tuple)
        assert len(a) == len(b)
        for xa, xb in zip(a, b, strict=False):
            _assert_bit_exact(xa, xb)
    elif a is None:
        assert b is None
    else:
        aa = np.asarray(a)
        bb = np.asarray(b)
        assert aa.shape == bb.shape
        assert aa.dtype == bb.dtype
        np.testing.assert_array_equal(aa, bb)
        finite = np.isfinite(aa)
        if np.any(finite):
            assert float(np.max(np.abs(aa[finite] - bb[finite]))) == 0.0


def test_ultra_low_ram_planner_chunk_levels_1_and_realistic_rss() -> None:
    mib = 1024 * 1024
    gib = 1024 * mib

    # 1. Realistic F480 x 137L StreamingBudgetAccumulator parameters at 1.5 GiB available
    #    (ncol = 960 * 1920 = 1,843,200; state_bytes ~ 285 MiB; per_level ~ 30 MiB)
    f480_state = 285 * mib
    f480_per_level = 30 * mib
    f480_tile = 8 * mib
    low_1_5g = {
        "total_bytes": 4 * gib,
        "available_bytes": int(1.5 * gib),
        "process_rss_bytes": 128 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 8,
        "physical_cpus": 4,
        "numa_nodes": 1,
        "probe_source": "linux_cgroup_v2",
    }
    plan = fp.plan_worker_pool(
        task_count=4,
        total_levels=137,
        state_bytes=f480_state,
        per_level_input_bytes=f480_per_level,
        tile_scratch_bytes=f480_tile,
        mem_info_override=low_1_5g,
    )
    assert plan.num_workers == 1
    assert plan.low_ram_clamped is True
    assert plan.vertical_chunk_levels == 1
    # Realistic RSS: baseline (128 MiB) + state (285 MiB) + tile (8 MiB) + 1 * 30 MiB = 451 MiB
    expected_rss = 128 * mib + f480_state + f480_tile + 1 * f480_per_level
    assert plan.estimated_total_rss_bytes == expected_rss
    assert plan.estimated_total_rss_bytes < 512 * mib

    # At 4 GiB available on a 16 GiB laptop, vertical_chunk_levels is sized strictly from budget
    # (safe_pool = 2048 MiB, budget = 1755 MiB, headroom = 578 MiB -> 1177 // 30 = 39 levels)
    at_4g = {**low_1_5g, "total_bytes": 16 * gib, "available_bytes": 4 * gib}
    plan_4g = fp.plan_worker_pool(
        task_count=4,
        total_levels=137,
        state_bytes=f480_state,
        per_level_input_bytes=f480_per_level,
        tile_scratch_bytes=f480_tile,
        mem_info_override=at_4g,
    )
    assert plan_4g.num_workers == 1
    assert plan_4g.low_ram_clamped is True
    assert plan_4g.vertical_chunk_levels == 39
    assert (
        2 * f480_state + f480_tile + plan_4g.vertical_chunk_levels * f480_per_level
        <= plan_4g.per_worker_budget_bytes
    )

    # 2. > 4 GiB available, but state + chunk_levels * per_level + finalize headroom > per_worker_budget
    tight_5g = {**low_1_5g, "total_bytes": 16 * gib, "available_bytes": 5 * gib}
    # safe_pool = 2.5 GiB; state = 1.1 GiB -> per_worker_budget = 1.4 GiB
    # state (1.1 GiB) + finalize headroom (1.1 GiB) > 1.4 GiB -> tightens smoothly down to 1
    plan_tight = fp.plan_worker_pool(
        total_levels=137,
        state_bytes=int(1.1 * gib),
        per_level_input_bytes=128 * mib,
        tile_scratch_bytes=8 * mib,
        mem_info_override=tight_5g,
    )
    assert plan_tight.vertical_chunk_levels == 1

    # Intermediate tightening: available = 8 GiB (safe = 4 GiB), state = 1.0 GiB -> budget = 3.0 GiB
    # state + finalize headroom = 2.0 GiB, leaving 1.0 GiB -> 4 * 320 MiB > 1.0 GiB, 3 * 320 MiB <= 1.0 GiB
    mid_8g = {**low_1_5g, "total_bytes": 16 * gib, "available_bytes": 8 * gib}
    plan_mid = fp.plan_worker_pool(
        total_levels=137,
        state_bytes=1 * gib,
        per_level_input_bytes=320 * mib,
        tile_scratch_bytes=0,
        mem_info_override=mid_8g,
    )
    assert plan_mid.vertical_chunk_levels == 3

    # 3. plan_worker_pool(..., accumulator=acc) + plan_vertical_chunk_levels(acc)
    #    Small 16-column accumulator fits all 137 levels inside the 1.5 GiB available budget.
    d = _synthetic_atmosphere(ncol=16, nlev=137)
    acc = fp.StreamingBudgetAccumulator.hybrid(d["ak"], d["bk"], d["ps"])
    acc_plan = fp.plan_worker_pool(accumulator=acc, mem_info_override=low_1_5g)
    assert acc_plan.num_workers == 1
    assert acc_plan.low_ram_clamped is True
    assert acc_plan.vertical_chunk_levels == 137
    est = acc.estimate_memory_bytes(137)
    assert acc_plan.estimated_total_rss_bytes == (
        128 * mib
        + est.state_bytes
        + est.tile_scratch_bytes
        + 137 * est.per_level_input_bytes
    )

    v_plan = fp.plan_vertical_chunk_levels(acc, mem_info_override=low_1_5g)
    assert v_plan.vertical_chunk_levels == 137
    assert v_plan.estimated_total_rss_bytes == acc_plan.estimated_total_rss_bytes

    # 4. clamp_low_ram=False escape hatch bypasses ultra-low-RAM clamping
    unclamped = fp.plan_worker_pool(
        max_workers=2,
        total_levels=32,
        per_level_bytes=32 * mib,
        clamp_low_ram=False,
        mem_info_override=low_1_5g,
    )
    assert unclamped.low_ram_clamped is False
    assert (
        unclamped.vertical_chunk_levels is not None
        and unclamped.vertical_chunk_levels > 1
    )

    # 5. >= 64 GiB workstation/HPC defaults remain completely unchanged
    hpc = {
        "total_bytes": 256 * gib,
        "available_bytes": 192 * gib,
        "process_rss_bytes": 256 * mib,
        "cgroup_limit_bytes": None,
        "cgroup_usage_bytes": None,
        "scheduler_limit_bytes": None,
        "logical_cpus": 64,
        "physical_cpus": 64,
        "numa_nodes": 1,
        "probe_source": "linux_proc_meminfo",
    }
    hp = fp.plan_worker_pool(
        task_count=24,
        per_worker_base_bytes=512 * mib,
        extra_private_bytes=256 * mib,
        max_workers=16,
        total_levels=137,
        per_level_bytes=256 * mib,
        mem_info_override=hpc,
    )
    assert hp.num_workers == 12
    assert hp.vertical_chunk_levels == 29
    assert hp.low_ram_clamped is False


def test_consuming_finalize_parity_guard_and_reset_all_accumulators() -> None:
    d = _synthetic_atmosphere(ncol=8, nlev=16)
    ak, bk, ps, orog = d["ak"], d["bk"], d["ps"], d["orog"]
    t, q, u, v, cc = d["t"], d["q"], d["u"], d["v"], d["cc"]
    nlev = 16

    def verify_lifecycle(make_acc, feed_fn, extra_finalize_check=None) -> None:
        acc_ref = make_acc()
        feed_fn(acc_ref)
        ref = acc_ref.finalize(consume=False)
        # Non-consuming finalize allows immediate second finalize
        ref2 = acc_ref.finalize(consume=False)
        _assert_bit_exact(ref, ref2)

        acc = make_acc()
        feed_fn(acc)
        got = acc.finalize(consume=True)
        _assert_bit_exact(ref, got)

        # Post-consume lifecycle guard raises RuntimeError on finalize & update
        with pytest.raises(RuntimeError, match="consumed"):
            acc.finalize()
        with pytest.raises(RuntimeError, match="consumed"):
            acc.finalize(consume=True)
        with pytest.raises(RuntimeError, match="consumed"):
            feed_fn(acc)

        # reset() cleanly reallocates and restores full functionality
        acc.reset()
        feed_fn(acc)
        reused = acc.finalize(consume=False)
        _assert_bit_exact(ref, reused)

        if extra_finalize_check is not None:
            extra_finalize_check(make_acc, feed_fn)

    # 1. StreamingColumnIntegralAccumulator (generic, ivt, column_energy)
    for mode, feed in [
        (
            "generic",
            lambda a: [
                a.update(ks, ke, q[:, ks:ke]) for ks, ke in _top_down_ranges(nlev)
            ],
        ),
        (
            "ivt",
            lambda a: [
                a.update(ks, ke, q[:, ks:ke], u[:, ks:ke], v[:, ks:ke])
                for ks, ke in _top_down_ranges(nlev)
            ],
        ),
        (
            "column_energy",
            lambda a: [
                a.update(
                    ks, ke, t[:, ks:ke], q=q[:, ks:ke], u=u[:, ks:ke], v=v[:, ks:ke]
                )
                for ks, ke in _bottom_up_ranges(nlev)
            ],
        ),
    ]:
        verify_lifecycle(
            lambda m=mode: fp.StreamingColumnIntegralAccumulator.hybrid(
                m, ak, bk, ps, orog * 1.0, has_ke=True
            ),
            feed,
        )

    # 2. StreamingBudgetAccumulator (finalize & finalize_budget)
    du = np.full(8, 0.25)
    dv = np.full(8, -0.15)

    def check_budget_finalize_budget(make_acc, feed_fn) -> None:
        a_ref = make_acc()
        feed_fn(a_ref)
        ref_b = a_ref.finalize_budget(du, dv, consume=False)

        a_c = make_acc()
        feed_fn(a_c)
        got_b = a_c.finalize_budget(du, dv, consume=True)
        _assert_bit_exact(ref_b, got_b)
        with pytest.raises(RuntimeError, match="consumed"):
            a_c.finalize_budget(du, dv)
        a_c.reset()
        feed_fn(a_c)
        _assert_bit_exact(ref_b, a_c.finalize_budget(du, dv, consume=False))

    verify_lifecycle(
        lambda: fp.StreamingBudgetAccumulator.hybrid(ak, bk, ps),
        lambda a: [
            a.update(ks, ke, u[:, ks:ke], v[:, ks:ke], q[:, ks:ke], t[:, ks:ke])
            for ks, ke in _bottom_up_ranges(nlev)
        ],
        extra_finalize_check=check_budget_finalize_budget,
    )

    # 3. StreamingConservativeRemapAccumulator (ppm, reversed target edges)
    tgt_edges = np.array([100_000.0, 70_000.0, 40_000.0, 10_000.0])
    verify_lifecycle(
        lambda: fp.StreamingConservativeRemapAccumulator.hybrid_to_pressures(
            ak,
            bk,
            ps,
            tgt_edges,
            method="ppm",
            out_of_bounds="clamp",
            positive_definite=True,
        ),
        lambda a: [a.update(ks, ke, q[:, ks:ke]) for ks, ke in _top_down_ranges(nlev)],
    )

    # 4. StreamingVerticalInterpAccumulator (ppt & ppuv)
    tgt_p = np.array([25_000.0, 50_000.0, 85_000.0])
    verify_lifecycle(
        lambda: fp.StreamingVerticalInterpAccumulator.hybrid("ppt", ak, bk, ps, tgt_p),
        lambda a: [a.update(ks, ke, t[:, ks:ke]) for ks, ke in _bottom_up_ranges(nlev)],
    )
    verify_lifecycle(
        lambda: fp.StreamingVerticalInterpAccumulator.hybrid("ppuv", ak, bk, ps, tgt_p),
        lambda a: [
            a.update(ks, ke, u[:, ks:ke], v[:, ks:ke])
            for ks, ke in _bottom_up_ranges(nlev)
        ],
    )

    # 5. StreamingOceanVerticalAccumulator (conservative_depth & pchip)
    nz = 12
    z_half = np.linspace(0.0, 1200.0, nz + 1)
    z_mid = 0.5 * (z_half[:-1] + z_half[1:])
    dst_edges = np.array([0.0, 400.0, 900.0])
    dst_mid = np.array([150.0, 450.0, 900.0])
    oc_vals = np.linspace(20.0, 4.0, nz)[None, :] + np.arange(8)[:, None]
    verify_lifecycle(
        lambda: fp.StreamingOceanVerticalAccumulator.create(
            "conservative_depth", 8, nz, dst_edges
        ),
        lambda a: [
            a.update(
                ks,
                min(nz, ks + 4),
                oc_vals[:, ks : min(nz, ks + 4)],
                z_half[ks : min(nz, ks + 4) + 1],
            )
            for ks in range(0, nz, 4)
        ],
    )
    verify_lifecycle(
        lambda: fp.StreamingOceanVerticalAccumulator.create(
            "depth", 8, nz, dst_mid, method="pchip"
        ),
        lambda a: [
            a.update(
                ks,
                min(nz, ks + 4),
                oc_vals[:, ks : min(nz, ks + 4)],
                z_mid[ks : min(nz, ks + 4)],
            )
            for ks in range(0, nz, 4)
        ],
    )

    # 6. StreamingFreezingLevelAccumulator
    zs = orog / 9.80665
    t_fz = t + 10.0
    verify_lifecycle(
        lambda: fp.StreamingFreezingLevelAccumulator.hybrid(
            ak, bk, ps, z_sfc=zs, crossing_mode="lowest", subfreezing_mode="surface"
        ),
        lambda a: [
            a.update(ks, ke, t_fz[:, ks:ke], q[:, ks:ke])
            for ks, ke in _bottom_up_ranges(nlev)
        ],
    )

    # 7. StreamingCloudBaseAccumulator
    verify_lifecycle(
        lambda: fp.StreamingCloudBaseAccumulator.hybrid(
            ak, bk, ps, z_sfc=zs, base_threshold=0.5
        ),
        lambda a: [
            a.update(ks, ke, cc[:, ks:ke], t[:, ks:ke], q[:, ks:ke])
            for ks, ke in _bottom_up_ranges(nlev)
        ],
    )

    # 8. StreamingSrhAccumulator
    verify_lifecycle(
        lambda: fp.StreamingSrhAccumulator.hybrid(
            ak, bk, ps, np.full(8, 2.0), np.full(8, 1.0)
        ),
        lambda a: [
            a.update(ks, ke, u[:, ks:ke], v[:, ks:ke], t[:, ks:ke], q[:, ks:ke])
            for ks, ke in _bottom_up_ranges(nlev)
        ],
    )

    # 9. StreamingWindGustAccumulator
    verify_lifecycle(
        lambda: fp.StreamingWindGustAccumulator.hybrid(
            ak, bk, ps, np.full(8, 6.0), np.full(8, 2.0)
        ),
        lambda a: [
            a.update(ks, ke, u[:, ks:ke], v[:, ks:ke])
            for ks, ke in _bottom_up_ranges(nlev)
        ],
    )

    # 10. StreamingPrecipitationTypeAccumulator
    verify_lifecycle(
        lambda: fp.StreamingPrecipitationTypeAccumulator.hybrid(ak, bk, ps),
        lambda a: [a.update(ks, ke, t[:, ks:ke]) for ks, ke in _bottom_up_ranges(nlev)],
    )

    # 11. StreamingCapeCinAccumulator
    verify_lifecycle(
        lambda: fp.StreamingCapeCinAccumulator.hybrid(ak, bk, ps, orog=orog),
        lambda a: [
            a.update(ks, ke, t[:, ks:ke], q[:, ks:ke])
            for ks, ke in _bottom_up_ranges(nlev)
        ],
    )

    # 12. StreamingTropopauseAccumulator
    verify_lifecycle(
        lambda: fp.StreamingTropopauseAccumulator.hybrid(ak, bk, ps),
        lambda a: [a.update(ks, ke, t[:, ks:ke]) for ks, ke in _bottom_up_ranges(nlev)],
    )

    # 13. StreamingColumnCumsumAccumulator (float32 and float64)
    for dt in (np.float32, np.float64):
        vals_cs = q.T.reshape(1, nlev, 8).astype(dt)
        ps_cs = ps.reshape(1, 8)
        verify_lifecycle(
            lambda dtp=dt, sh=vals_cs.shape, psc=ps_cs: (
                fp.StreamingColumnCumsumAccumulator(
                    sh,
                    axis=1,
                    hybrid_coefficients=(ak, bk),
                    surface_pressure=psc,
                    dtype=dtp,
                )
            ),
            lambda a, v=vals_cs: [
                a.update(v[:, ks:ke, :], k_start=ks, k_stop=ke)
                for ks, ke in _top_down_ranges(nlev)
            ],
        )

    # 14. StreamingMassStreamfunctionAccumulator (with barotropic_wind)
    grid = fp.regular_latlon_grid(resolution=30.0)
    npts = grid.size
    ak_m, bk_m = _build_hybrid_levels(nlev)
    ps_m = np.full((1, npts), 100_000.0)
    wind_m = np.ones((1, nlev, npts), dtype=np.float64) * 2.5
    bw_m = np.full((1, npts), 0.3)
    targets_m = np.array([25_000.0, 50_000.0, 85_000.0])

    def verify_msf() -> None:
        acc_ref = fp.StreamingMassStreamfunctionAccumulator(
            wind_m.shape,
            grid=grid,
            target_pressures=targets_m,
            hybrid_coefficients=(ak_m, bk_m),
            surface_pressure=ps_m,
        )
        for ks, ke in _top_down_ranges(nlev):
            acc_ref.update(wind_m[:, ks:ke, :], k_start=ks, k_stop=ke)
        ref = acc_ref.finalize(consume=False, barotropic_wind=bw_m)

        acc = fp.StreamingMassStreamfunctionAccumulator(
            wind_m.shape,
            grid=grid,
            target_pressures=targets_m,
            hybrid_coefficients=(ak_m, bk_m),
            surface_pressure=ps_m,
        )
        for ks, ke in _top_down_ranges(nlev):
            acc.update(wind_m[:, ks:ke, :], k_start=ks, k_stop=ke)
        got = acc.finalize(consume=True, barotropic_wind=bw_m)
        _assert_bit_exact(ref, got)
        with pytest.raises(RuntimeError, match="consumed"):
            acc.finalize(barotropic_wind=bw_m)
        with pytest.raises(RuntimeError, match="consumed"):
            acc.update(wind_m[:, 0:4, :], k_start=0, k_stop=4)
        acc.reset()
        for ks, ke in _top_down_ranges(nlev):
            acc.update(wind_m[:, ks:ke, :], k_start=ks, k_stop=ke)
        _assert_bit_exact(ref, acc.finalize(consume=False, barotropic_wind=bw_m))

    verify_msf()

    # 15. StreamingVerticalVelocityAccumulator
    div_vv = (u * 1e-6).T.reshape(1, nlev, 8)
    ps_vv = ps.reshape(1, 8)
    verify_lifecycle(
        lambda: fp.StreamingVerticalVelocityAccumulator(
            div_vv.shape, axis=1, hybrid_coefficients=(ak, bk), surface_pressure=ps_vv
        ),
        lambda a: [
            a.update(div_vv[:, ks:ke, :], k_start=ks, k_stop=ke)
            for ks, ke in _top_down_ranges(nlev)
        ],
    )


def test_budget_driven_low_ram_slab_passes_alignment_and_f64_parity() -> None:
    mib = 1024 * 1024
    gib = 1024 * mib
    nlev = 137

    f480_state = 285 * mib
    f480_per_level = 30 * mib
    f480_tile = 8 * mib

    hosts = [
        (
            "container_4g",
            {
                "total_bytes": 4 * gib,
                "available_bytes": 4 * gib,
                "process_rss_bytes": 128 * mib,
                "cgroup_limit_bytes": 4 * gib,
                "cgroup_usage_bytes": 128 * mib,
                "scheduler_limit_bytes": None,
                "logical_cpus": 4,
                "physical_cpus": 4,
                "numa_nodes": 1,
                "probe_source": "linux_cgroup_v2",
            },
        ),
        (
            "laptop_16g",
            {
                "total_bytes": 16 * gib,
                "available_bytes": 8 * gib,
                "process_rss_bytes": 128 * mib,
                "cgroup_limit_bytes": None,
                "cgroup_usage_bytes": None,
                "scheduler_limit_bytes": None,
                "logical_cpus": 8,
                "physical_cpus": 8,
                "numa_nodes": 1,
                "probe_source": "linux_proc_meminfo",
            },
        ),
    ]

    # Build a 137-level f64 atmosphere (including a NaN-masked column for equal_nan parity).
    d = _synthetic_atmosphere(ncol=12, nlev=nlev)
    t = d["t"].copy()
    q = d["q"].copy()
    u = d["u"].copy()
    v = d["v"].copy()
    t[0, :] = np.nan
    q[0, :] = np.nan

    ref_acc = fp.StreamingBudgetAccumulator.hybrid(
        d["ak"], d["bk"], d["ps"], phis=d["orog"]
    )
    ref_acc.update(0, nlev, u, v, q, t)
    ref_out = ref_acc.finalize()

    for _label, mem in hosts:
        for sc in (16, 32):
            plan = fp.plan_worker_pool(
                task_count=4,
                total_levels=nlev,
                storage_chunk_levels=sc,
                state_bytes=f480_state,
                per_level_input_bytes=f480_per_level,
                tile_scratch_bytes=f480_tile,
                mem_info_override=mem,
            )
            assert plan.num_workers == 1
            assert plan.low_ram_clamped is True
            vcl = plan.vertical_chunk_levels
            assert vcl is not None
            # Slab passes drop from 35..137 down to 1..18.
            passes = (nlev + vcl - 1) // vcl
            assert 1 <= passes <= 18
            # Never straddle Zarr storage chunks.
            assert vcl == nlev or vcl % sc == 0 or sc % vcl == 0
            # Working set strictly respects per_worker_budget_bytes.
            working_set = 2 * f480_state + f480_tile + vcl * f480_per_level
            assert working_set <= plan.per_worker_budget_bytes

            # Verify f64 numerical parity when streaming with the planned vertical_chunk_levels.
            acc = fp.StreamingBudgetAccumulator.hybrid(
                d["ak"], d["bk"], d["ps"], phis=d["orog"]
            )
            for ks, ke in _bottom_up_ranges(nlev, cl=vcl):
                acc.update(
                    ks,
                    ke,
                    u[:, ks:ke],
                    v[:, ks:ke],
                    q[:, ks:ke],
                    t[:, ks:ke],
                )
            got_out = acc.finalize()
            assert set(got_out.keys()) == set(ref_out.keys())
            for key in ref_out:
                np.testing.assert_allclose(
                    got_out[key],
                    ref_out[key],
                    rtol=1e-11,
                    atol=1e-12,
                    equal_nan=True,
                )
