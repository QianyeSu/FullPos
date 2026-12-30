"""Tests for Issue #106 3-pillar Hardware x Operator x Data dynamic batch planner."""

from __future__ import annotations

import builtins
import types
from dataclasses import FrozenInstanceError

import pytest

import fullpos._resource_budget as rb
from fullpos._resource_budget import (
    DataFootprint,
    HardwareSnapshot,
    OperatorCostProfile,
    PlannerPolicy,
    ResourceBudget,
    plan_dynamic_batch_size,
    probe_hardware_snapshot,
    resolve_slab_chunk_size,
    resource_budget,
)

KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB

F480_COLS = 960 * 1920  # 1,843,200 cols (~14.06 MiB/level in f64)
O1280_COLS = 6_599_680  # ~50.35 MiB/level in f64


@pytest.fixture(autouse=True)
def _clean_planner_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "FULLPOS_MIN_CHUNK_BYTES",
        "FULLPOS_SLAB_TARGET_BYTES",
        "FULLPOS_SLAB_LEVELS",
        "FULLPOS_MAX_MEM_BYTES",
        "FULLPOS_NUM_THREADS",
        "SKYBORN_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)


def _make_spectral_op(
    table_mib: int = 808, scratch_per_lvl: int = 0
) -> OperatorCostProfile:
    return OperatorCostProfile(
        name="spectral_synthesis",
        fixed_table_bytes=table_mib * MIB,
        scratch_bytes_per_unit=scratch_per_lvl,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _make_hw(
    avail_gib: float, *, num_workers: int = 1, headroom_ratio: float = 0.70
) -> HardwareSnapshot:
    avail = int(avail_gib * GIB)
    per_worker = max(1, int(avail * headroom_ratio) // num_workers)
    return HardwareSnapshot(
        total_bytes=max(avail, 64 * GIB),
        available_bytes=avail,
        process_rss_bytes=256 * MIB,
        cpu_count=32,
        num_workers=num_workers,
        per_worker_available_bytes=per_worker,
        source="mock_hw",
    )


def test_resource_budget_all_exports_and_frozen_dataclasses() -> None:
    for name in (
        "HardwareSnapshot",
        "OperatorCostProfile",
        "DataFootprint",
        "probe_hardware_snapshot",
        "plan_dynamic_batch_size",
        "resolve_slab_chunk_size",
    ):
        assert name in rb.__all__
        assert hasattr(rb, name)

    hw = _make_hw(32.0)
    op = _make_spectral_op()
    data = DataFootprint(n_units=137, cols_per_unit=F480_COLS, itemsize=8)

    with pytest.raises(FrozenInstanceError):
        hw.cpu_count = 1  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        op.fixed_table_bytes = 0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        data.n_units = 10  # type: ignore[misc]

    with pytest.raises(ValueError, match="OperatorCostProfile.name"):
        OperatorCostProfile(name="   ")
    with pytest.raises(ValueError, match="optimal_max_batch"):
        OperatorCostProfile(name="op", optimal_min_batch=32, optimal_max_batch=16)
    with pytest.raises(ValueError, match="batch_axis_kind"):
        OperatorCostProfile(name="op", batch_axis_kind="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="DataFootprint.n_units"):
        DataFootprint(n_units=0, cols_per_unit=100, itemsize=8)
    with pytest.raises(ValueError, match="HardwareSnapshot.source"):
        HardwareSnapshot(
            total_bytes=None,
            available_bytes=None,
            process_rss_bytes=None,
            cpu_count=4,
            num_workers=1,
            per_worker_available_bytes=None,
            source="",
        )


def test_probe_hardware_snapshot_native_budget_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rs = types.SimpleNamespace(
        probe_system_memory=lambda: {
            "total_bytes": 64 * GIB,
            "available_bytes": 40 * GIB,
            "process_rss_bytes": 512 * MIB,
            "logical_cpus": 48,
            "probe_source": "mock_proc_meminfo",
        }
    )
    monkeypatch.setattr("fullpos._fullpos_rs", fake_rs, raising=False)

    snap = probe_hardware_snapshot()
    assert snap.total_bytes == 64 * GIB
    assert snap.available_bytes == 40 * GIB
    assert snap.process_rss_bytes == 512 * MIB
    assert snap.cpu_count == 48
    assert snap.num_workers == 1
    assert snap.per_worker_available_bytes == int(40 * GIB * 0.70)
    assert snap.source == "mock_proc_meminfo"

    # Multi-worker + tighter budget.max_mem incorporates _resolve_per_worker_budget_bytes.
    tight = ResourceBudget(max_mem="4GiB", num_workers=2)
    snap_tight = probe_hardware_snapshot(tight)
    assert snap_tight.num_workers == 2
    assert snap_tight.per_worker_available_bytes == 2 * GIB

    # Looser max_mem never exceeds host headroom per worker.
    loose = ResourceBudget(max_mem="512GiB", num_workers=4)
    snap_loose = probe_hardware_snapshot(
        loose, policy=PlannerPolicy(node_headroom_ratio=0.5)
    )
    assert snap_loose.per_worker_available_bytes == (40 * GIB * 0.5) // 4

    # Fallback when _fullpos_rs import/probe fails -> uses _probe_available_bytes + os.cpu_count().
    orig_import = builtins.__import__

    def _fail_rs_import(name: str, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[no-untyped-def]
        if name == "_fullpos_rs" or (fromlist and "_fullpos_rs" in fromlist):
            raise ImportError("no native extension")
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fail_rs_import)
    monkeypatch.setattr(rb, "_probe_available_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(rb.os, "cpu_count", lambda: 12)

    snap_fb = probe_hardware_snapshot()
    assert snap_fb.total_bytes is None
    assert snap_fb.available_bytes == 16 * GIB
    assert snap_fb.process_rss_bytes is None
    assert snap_fb.cpu_count == 12
    assert snap_fb.per_worker_available_bytes == int(16 * GIB * 0.70)
    assert snap_fb.source == "python_probe_fallback"

    # Fallback when _probe_available_bytes also fails -> available_bytes is None cleanly.
    def _fail_avail() -> int:
        raise RuntimeError("probe unavailable")

    monkeypatch.setattr(rb, "_probe_available_bytes", _fail_avail)
    snap_none = probe_hardware_snapshot()
    assert snap_none.available_bytes is None
    assert snap_none.per_worker_available_bytes is None
    assert snap_none.source == "python_cpu_only"


def test_large_ram_f480_f64_reaches_sweet_spot_k32() -> None:
    op = _make_spectral_op(table_mib=808)
    op_with_scratch = _make_spectral_op(table_mib=808, scratch_per_lvl=2 * MIB)
    hw_large = _make_hw(32.0)  # 22.4 GiB per worker headroom
    hw_16g_worker = HardwareSnapshot(
        total_bytes=32 * GIB,
        available_bytes=24 * GIB,
        process_rss_bytes=256 * MIB,
        cpu_count=24,
        num_workers=1,
        per_worker_available_bytes=16 * GIB,
        source="mock_16g_free",
    )

    data = DataFootprint(n_units=137, cols_per_unit=F480_COLS, itemsize=8)
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_large) == 32
    assert (
        plan_dynamic_batch_size(data, operator=op_with_scratch, hardware=hw_large) == 32
    )
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_16g_worker) == 32

    k_via_resolve = resolve_slab_chunk_size(
        137,
        F480_COLS,
        8,
        operator=op,
        hardware=hw_large,
    )
    assert k_via_resolve == 32

    # O1280 f64 (~50 MiB/lvl) shrinks gracefully below 32.
    o1280_data = DataFootprint(n_units=137, cols_per_unit=O1280_COLS, itemsize=8)
    k_o1280 = plan_dynamic_batch_size(o1280_data, operator=op, hardware=hw_large)
    assert k_o1280 in (8, 16)
    assert k_o1280 < 32


def test_tight_max_mem_2gib_and_small_8gib_host_shrink_k() -> None:
    op = _make_spectral_op(table_mib=808)
    data = DataFootprint(n_units=137, cols_per_unit=F480_COLS, itemsize=8)

    # Tight max_mem=2GiB overrides even a 64 GiB hardware snapshot -> K <= 16.
    hw_64g = _make_hw(64.0)
    with resource_budget(max_mem="2GiB"):
        k_2g = plan_dynamic_batch_size(data, operator=op, hardware=hw_64g)
        assert 4 <= k_2g <= 16

    # O1280 f64 under 2 GiB shrinks further to <= 8 (typically 4).
    o1280_data = DataFootprint(n_units=137, cols_per_unit=O1280_COLS, itemsize=8)
    with resource_budget(max_mem="2GiB"):
        k_o1280_2g = plan_dynamic_batch_size(o1280_data, operator=op, hardware=hw_64g)
        assert k_o1280_2g <= 8

    # Small 8 GiB host probe shrinks K below the large-RAM sweet spot of 32.
    hw_8g = _make_hw(8.0)  # 5.6 GiB per worker headroom
    k_8g = plan_dynamic_batch_size(data, operator=op, hardware=hw_8g)
    assert 4 <= k_8g <= 16
    assert k_8g < 32

    # Even if available_bytes=8 GiB without 0.70 haircut, K still shrinks below 32.
    hw_8g_direct = HardwareSnapshot(
        total_bytes=8 * GIB,
        available_bytes=8 * GIB,
        process_rss_bytes=256 * MIB,
        cpu_count=8,
        num_workers=1,
        per_worker_available_bytes=8 * GIB,
        source="mock_8g_direct",
    )
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_8g_direct) < 32


def test_zarr_storage_chunk_units_alignment_and_k_mem_cap() -> None:
    op = _make_spectral_op(table_mib=808)
    hw_large = _make_hw(32.0)

    # Unconstrained K=32 aligns to multiple of storage_chunk_units=12 -> 24.
    d12 = DataFootprint(
        n_units=137,
        cols_per_unit=F480_COLS,
        itemsize=8,
        storage_chunk_units=12,
    )
    assert plan_dynamic_batch_size(d12, operator=op, hardware=hw_large) == 24

    # Exact divisor storage_chunk_units=16 keeps K=32.
    d16 = DataFootprint(
        n_units=137,
        cols_per_unit=F480_COLS,
        itemsize=8,
        storage_chunk_units=16,
    )
    assert plan_dynamic_batch_size(d16, operator=op, hardware=hw_large) == 32

    # When storage_chunk_units > k_mem (e.g. 64 under tight budget), pick a safe divisor <= k_mem.
    d64 = DataFootprint(
        n_units=137,
        cols_per_unit=F480_COLS,
        itemsize=8,
        storage_chunk_units=64,
    )
    with resource_budget(max_mem="2GiB"):
        k_aligned = resolve_slab_chunk_size(
            137,
            F480_COLS,
            8,
            operator=op,
            storage_chunk_levels=64,
            hardware=hw_large,
        )
        assert k_aligned <= 16
        assert 64 % k_aligned == 0
    assert plan_dynamic_batch_size(d64, operator=op, hardware=hw_large) == 32

    # Prime storage_chunk_units (17) > k_pow2 does not collapse K down to 1.
    d17 = DataFootprint(
        n_units=137,
        cols_per_unit=F480_COLS,
        itemsize=8,
        storage_chunk_units=17,
    )
    with resource_budget(max_mem="2GiB"):
        assert plan_dynamic_batch_size(d17, operator=op, hardware=hw_large) >= 4

    # storage_chunk_levels without operator also aligns cleanly.
    assert (
        resolve_slab_chunk_size(
            137,
            F480_COLS,
            8,
            storage_chunk_levels=12,
            hardware=hw_large,
        )
        == 12
    )


def test_precedence_contiguity_and_small_field_table_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    op = _make_spectral_op(table_mib=808)
    hw_large = _make_hw(32.0)
    data = DataFootprint(n_units=137, cols_per_unit=F480_COLS, itemsize=8)

    # 1. explicit int > None > explicit slab_target_bytes > FULLPOS_SLAB_LEVELS > 3-pillar solver.
    monkeypatch.setenv("FULLPOS_SLAB_LEVELS", "10")
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_large) == 10

    monkeypatch.setenv("FULLPOS_SLAB_TARGET_BYTES", "128MiB")
    assert plan_dynamic_batch_size(data, operator=op, hardware=hw_large) == 8

    with resource_budget(slab_target_bytes="64MiB"):
        assert plan_dynamic_batch_size(data, operator=op, hardware=hw_large) == 4
        assert (
            plan_dynamic_batch_size(
                data,
                operator=op,
                policy=PlannerPolicy(slab_target_bytes=128 * MIB),
                hardware=hw_large,
            )
            == 8
        )
        assert (
            plan_dynamic_batch_size(
                data, operator=op, chunk_size=None, hardware=hw_large
            )
            == 137
        )
        assert (
            plan_dynamic_batch_size(data, operator=op, chunk_size=20, hardware=hw_large)
            == 20
        )

    # Custom policy changing non-target knob (node_headroom_ratio) still uses 3-pillar solver.
    monkeypatch.delenv("FULLPOS_SLAB_LEVELS")
    monkeypatch.delenv("FULLPOS_SLAB_TARGET_BYTES")
    assert (
        plan_dynamic_batch_size(
            data,
            operator=op,
            policy=PlannerPolicy(node_headroom_ratio=0.65),
            hardware=hw_large,
        )
        == 32
    )

    # Non-contiguous copy overhead and shared_grid_fields reduce per-batch depth safely.
    k_noncontig = plan_dynamic_batch_size(
        DataFootprint(
            n_units=137, cols_per_unit=F480_COLS, itemsize=8, is_contiguous=False
        ),
        operator=op,
        hardware=hw_large,
    )
    k_shared3 = plan_dynamic_batch_size(
        DataFootprint(
            n_units=137, cols_per_unit=F480_COLS, itemsize=8, shared_grid_fields=3
        ),
        operator=op,
        hardware=hw_large,
    )
    assert k_noncontig < 32
    assert k_shared3 < 32

    # Multi-field light-table horizontal regridding (e.g. N320->F480 [u, v, q], ~15 MiB table)
    # on a large-RAM node (>= 16 GiB/worker) reaches optimal_min_batch=16 instead of K=4.
    regrid_op = OperatorCostProfile(
        name="horizontal_bilinear",
        fixed_table_bytes=15 * MIB,
        scratch_bytes_per_unit=15 * MIB,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )
    hw_125g = _make_hw(125.0)
    assert (
        resolve_slab_chunk_size(
            137,
            F480_COLS,
            8,
            n_active_fields=3,
            operator=regrid_op,
            hardware=hw_125g,
        )
        == 16
    )
    with resource_budget(max_mem="2GiB"):
        assert (
            resolve_slab_chunk_size(
                137,
                F480_COLS,
                8,
                n_active_fields=3,
                operator=regrid_op,
                hardware=hw_125g,
            )
            <= 8
        )

    # Small field (<= slab_min_chunk_bytes=256MiB) stays monolithic on large RAM,
    # but slabs when tight max_mem cannot hold field + fixed_table_bytes + output_state_bytes.
    small_data = DataFootprint(
        n_units=16, cols_per_unit=600_000, itemsize=8
    )  # ~73 MiB total
    assert plan_dynamic_batch_size(small_data, operator=op, hardware=hw_large) == 16
    with resource_budget(max_mem="512MiB"):
        # 512 MiB * 0.25 = 128 MiB < 73 MiB + 808 MiB -> must slab (< 16).
        k_tight_small = plan_dynamic_batch_size(
            small_data, operator=op, hardware=hw_large
        )
        assert k_tight_small < 16


def test_tight_budget_respected_when_operator_is_none() -> None:
    tight = ResourceBudget(max_mem="32KiB")
    assert (
        resolve_slab_chunk_size(64, 1000, 8, storage_chunk_levels=4, budget=tight) < 64
    )
    assert (
        plan_dynamic_batch_size(DataFootprint(64, 1000, 8), operator=None, budget=tight)
        < 64
    )

    # Non-contiguous copy overhead doubles working bytes past eff_avail * eff_budget_fraction.
    noncontig = DataFootprint(16, 100, 8, is_contiguous=False)
    mid = ResourceBudget(max_mem="64KiB")
    assert plan_dynamic_batch_size(noncontig, operator=None, budget=mid) < 16

    # Generous explicit budget keeps small footprints monolithic.
    generous = ResourceBudget(max_mem="256MiB")
    assert (
        resolve_slab_chunk_size(64, 1000, 8, storage_chunk_levels=4, budget=generous)
        == 64
    )
    assert (
        plan_dynamic_batch_size(
            DataFootprint(64, 1000, 8), operator=None, budget=generous
        )
        == 64
    )

    # Hardware snapshot without operator or storage_chunk_levels is honored by resolve_slab_chunk_size.
    tiny_hw = HardwareSnapshot(
        total_bytes=128 * KIB,
        available_bytes=64 * KIB,
        process_rss_bytes=8 * KIB,
        cpu_count=2,
        num_workers=1,
        per_worker_available_bytes=32 * KIB,
        source="mock_tiny",
    )
    assert resolve_slab_chunk_size(64, 1000, 8, hardware=tiny_hw) < 64
