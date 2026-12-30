"""Tests for slab-chunking policy fields and ``resolve_slab_chunk_size``."""

from __future__ import annotations

import pytest

from fullpos._resource_budget import (
    PlannerPolicy,
    ResourceBudget,
    coerce_planner_policy,
    get_active_resource_budget,
    resolve_slab_chunk_size,
    resource_budget,
)


@pytest.fixture(autouse=True)
def _clean_slab_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate slab-policy tests from ambient environment overrides."""
    for var in (
        "FULLPOS_MIN_CHUNK_BYTES",
        "FULLPOS_SLAB_TARGET_BYTES",
        "FULLPOS_SLAB_LEVELS",
        "FULLPOS_MAX_MEM_BYTES",
        "FULLPOS_NUM_THREADS",
        "SKYBORN_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)


def test_planner_policy_slab_defaults_coercion_and_validation() -> None:
    pol = PlannerPolicy()
    assert pol.slab_min_chunk_bytes == 256 * 1024 * 1024
    assert pol.slab_target_bytes == 256 * 1024 * 1024
    assert pol.slab_budget_fraction == pytest.approx(0.25)
    assert pol.slab_min_levels == 4
    assert pol.slab_max_levels == 64

    # to_dict() must keep matching fullpos_core::planner::PlannerPolicy fields.
    rust_dict = pol.to_dict()
    assert "slab_min_chunk_bytes" not in rust_dict
    assert "slab_target_bytes" not in rust_dict
    assert "slab_budget_fraction" not in rust_dict
    assert "slab_min_levels" not in rust_dict
    assert "slab_max_levels" not in rust_dict

    coerced = coerce_planner_policy(
        {
            "slab_min_chunk_bytes": "128MiB",
            "slab_target_bytes": "64MiB",
            "slab_budget_fraction": 0.5,
            "slab_min_levels": 2,
            "slab_max_levels": 32,
        }
    )
    assert coerced is not None
    assert coerced.slab_min_chunk_bytes == 128 * 1024**2
    assert coerced.slab_target_bytes == 64 * 1024**2
    assert coerced.slab_budget_fraction == pytest.approx(0.5)
    assert coerced.slab_min_levels == 2
    assert coerced.slab_max_levels == 32

    with pytest.raises(ValueError, match="slab_min_chunk_bytes"):
        PlannerPolicy(slab_min_chunk_bytes=0)
    with pytest.raises(ValueError, match="slab_target_bytes"):
        PlannerPolicy(slab_target_bytes=0)
    with pytest.raises(ValueError, match="slab_budget_fraction"):
        PlannerPolicy(slab_budget_fraction=1.5)
    with pytest.raises(ValueError, match="slab_min_levels"):
        PlannerPolicy(slab_min_levels=0)
    with pytest.raises(ValueError, match="slab_max_levels"):
        PlannerPolicy(slab_min_levels=16, slab_max_levels=8)


def test_resolve_slab_chunk_size_default_grid_profiles() -> None:
    # CMIP6 small field (19L, 1 deg x 1 deg = 180 x 360 = 64800 cols, f32 -> ~4.7 MiB -> nlev)
    cmip6_cols = 180 * 360
    assert resolve_slab_chunk_size(19, cmip6_cols, 4) == 19

    # F480 f64: 137L, 960 x 1920 = 1,843,200 cols, 8 B -> ~1.88 GiB -> K = 16
    f480_cols = 1_843_200
    assert resolve_slab_chunk_size(137, f480_cols, 8) == 16

    # F480 f32: 137L, 1,843,200 cols, 4 B -> ~0.94 GiB -> K = 32
    assert resolve_slab_chunk_size(137, f480_cols, 4) == 32

    # Wind synthesis pairs (u, v) double active bytes per level -> F480 f64 -> 8, f32 -> 16
    assert resolve_slab_chunk_size(137, f480_cols, 8, n_active_fields=2) == 8
    assert resolve_slab_chunk_size(137, f480_cols, 4, n_active_fields=2) == 16

    # O1280 f64: ~6.5M cols (6,599,680 cols), 8 B -> K = 4
    o1280_cols = 6_599_680
    assert resolve_slab_chunk_size(137, o1280_cols, 8) == 4


def test_resolve_slab_chunk_size_monolithic_and_explicit_overrides() -> None:
    f480_cols = 1_843_200

    # chunk_size=None forces monolithic execution (nlev) even for large 3D fields.
    assert resolve_slab_chunk_size(137, f480_cols, 8, chunk_size=None) == 137

    # Explicit int overrides chunk_size="auto", active budget, and env vars.
    with resource_budget(max_mem="64MiB", slab_target_bytes="16MiB"):
        assert resolve_slab_chunk_size(137, f480_cols, 8, chunk_size=12) == 12
        assert resolve_slab_chunk_size(137, f480_cols, 8, chunk_size=None) == 137

    # Case-insensitive "auto" behaves like default "auto".
    assert resolve_slab_chunk_size(137, f480_cols, 8, chunk_size="AUTO") == 16  # type: ignore[arg-type]

    # Boundary: nlev smaller than slab_min_levels clamps cleanly to [1, nlev].
    assert resolve_slab_chunk_size(2, 200_000_000, 8) == 2

    # Boundary: total_bytes == eff_min_chunk_bytes remains monolithic.
    assert resolve_slab_chunk_size(8, 32 * 1024 * 1024 // 8, 8) == 8


def test_resolve_slab_chunk_size_tight_max_mem_budget_clamping() -> None:
    f480_cols = 1_843_200

    # max_mem="256MiB" * 0.25 = 64 MiB -> 64 MiB / 14.75 MB = 4.55 -> pow2 = 4.
    with resource_budget(max_mem="256MiB"):
        assert resolve_slab_chunk_size(137, f480_cols, 8) == 4
        assert resolve_slab_chunk_size(137, f480_cols, 4) == 8

    # Extremely tight max_mem="64MiB" * 0.25 = 16 MiB -> budget holds 1 level; the
    # slab_min_levels floor never exceeds what the budget can hold.
    with resource_budget(max_mem="64MiB"):
        assert resolve_slab_chunk_size(137, f480_cols, 8) == 1

    # Multi-worker division reduces per_worker_budget proportionally.
    with resource_budget(max_mem="512MiB", num_workers=2):
        # per_worker_budget = 256 MiB -> eff_target = 64 MiB -> f32 gives 8
        assert resolve_slab_chunk_size(137, f480_cols, 4) == 8

    # Direct ResourceBudget argument overrides no active context.
    tight_budget = ResourceBudget(
        max_mem="128MiB", slab_min_levels=2, slab_max_levels=32
    )
    assert resolve_slab_chunk_size(137, f480_cols, 8, budget=tight_budget) == 2


def test_resolve_slab_chunk_size_env_vars_and_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cmip6_cols = 180 * 360
    f480_cols = 1_843_200

    # FULLPOS_MIN_CHUNK_BYTES lowers threshold so medium arrays trigger slab chunking.
    monkeypatch.setenv("FULLPOS_MIN_CHUNK_BYTES", "1MiB")
    monkeypatch.setenv("FULLPOS_SLAB_TARGET_BYTES", "2MiB")
    # 19L * 64800 * 4 = 4,924,800 B (> 1 MiB); level = 259,200 B; 2 MiB // 259200 = 8
    assert resolve_slab_chunk_size(19, cmip6_cols, 4) == 8

    # FULLPOS_SLAB_LEVELS sets exact fixed slab depth when total_bytes > eff_min_chunk_bytes.
    monkeypatch.setenv("FULLPOS_SLAB_LEVELS", "12")
    assert resolve_slab_chunk_size(137, f480_cols, 8) == 12
    # Still monolithic when below eff_min_chunk_bytes:
    monkeypatch.setenv("FULLPOS_MIN_CHUNK_BYTES", "256MiB")
    assert resolve_slab_chunk_size(19, cmip6_cols, 4) == 19

    # Active resource_budget overrides env vars.
    monkeypatch.setenv("FULLPOS_MIN_CHUNK_BYTES", "1MiB")
    monkeypatch.setenv("FULLPOS_SLAB_TARGET_BYTES", "32MiB")
    monkeypatch.setenv("FULLPOS_SLAB_LEVELS", "12")
    with resource_budget(
        slab_target_bytes="128MiB", slab_min_levels=4, slab_max_levels=64
    ):
        assert resolve_slab_chunk_size(137, f480_cols, 8) == 8
        # Active nested budget preserves outer settings unless overridden.
        with resource_budget(slab_target_bytes="256MiB"):
            cur = get_active_resource_budget()
            assert cur is not None and cur.slab_target_bytes == 256 * 1024 * 1024
            assert resolve_slab_chunk_size(137, f480_cols, 8) == 16

    # Explicit PlannerPolicy overrides both env vars and active resource_budget.
    custom_policy = PlannerPolicy(
        slab_min_chunk_bytes=1024 * 1024,
        slab_target_bytes=64 * 1024 * 1024,
        slab_min_levels=2,
        slab_max_levels=16,
    )
    with resource_budget(
        slab_target_bytes="256MiB", slab_min_levels=4, slab_max_levels=64
    ):
        assert resolve_slab_chunk_size(137, f480_cols, 8, policy=custom_policy) == 4


def test_resolve_slab_chunk_size_invalid_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for bad in (0, -4, True, "invalid", 3.5):
        with pytest.raises(ValueError):
            resolve_slab_chunk_size(137, 1000, 8, chunk_size=bad)  # type: ignore[arg-type]

    monkeypatch.setenv("FULLPOS_MIN_CHUNK_BYTES", "0MB")
    with pytest.raises(ValueError):
        resolve_slab_chunk_size(137, 1000, 8)
    monkeypatch.delenv("FULLPOS_MIN_CHUNK_BYTES")

    monkeypatch.setenv("FULLPOS_SLAB_LEVELS", "not-an-int")
    with pytest.raises(ValueError, match="FULLPOS_SLAB_LEVELS"):
        resolve_slab_chunk_size(137, 1_843_200, 8)
