"""Regression tests for FFI bool safety, point-axis planner, unified auto-slab, and column batch dispatch.

Covers Issues #401, #408, #409, and #410.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

import fullpos as fp
from fullpos import _fullpos_rs as rs
from fullpos._physics import _column_batch
from fullpos._physics._dispatch import run_pointwise_slabbed
from fullpos._resource_budget import (
    DataFootprint,
    HardwareSnapshot,
    OperatorCostProfile,
    PlannerPolicy,
    ResourceBudget,
    can_monolithic_auto_slab,
    has_explicit_slab_override,
    plan_dynamic_batch_size,
)
from fullpos._vertical._stream_dispatch import resolve_column_slab_size
from fullpos._vertical.column_integral import _resolve_col_batch_size
from fullpos.interpolation._weights import _resolve_fpw_stream_chunk_bytes
from fullpos.interpolation.conservative import _resolve_horiz_slab_size
from fullpos.interpolation.weights_io import _resolve_coo_stream_chunk_links
from fullpos.lam_ezone import _run_ezone_slabbed
from fullpos.schmidt import _resolve_schmidt_chunk_size


@pytest.fixture(autouse=True)
def _clean_slab_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "FULLPOS_MIN_CHUNK_BYTES",
        "FULLPOS_SLAB_TARGET_BYTES",
        "FULLPOS_SLAB_LEVELS",
        "FULLPOS_MAX_MEM_BYTES",
        "FULLPOS_NUM_THREADS",
        "SKYBORN_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# Issue #401: Non-{0, 1} NumPy bool_ bytes & sound FFI copies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "v_axis,layout", [(0, "lev_col"), (1, "lev_col"), (2, "col_lev")]
)
def test_ffi_bool_pack_unpack_normalizes_non_canonical_bytes(
    v_axis: int, layout: str
) -> None:
    raw = np.frombuffer(b"\x02\x03\x00\xff" * 4, dtype=np.bool_).reshape(2, 2, 4)
    expected_bool = np.asarray(raw, dtype=np.bool_)

    packed = rs.pack_vertical_to_2d(raw, v_axis, layout=layout)
    assert set(packed.view(np.uint8).ravel().tolist()).issubset({0, 1})

    spatial_shape = [s for i, s in enumerate(raw.shape) if i != v_axis]
    unpacked = rs.unpack_2d_to_vertical(packed, spatial_shape, v_axis, layout=layout)
    assert set(unpacked.view(np.uint8).ravel().tolist()).issubset({0, 1})
    np.testing.assert_array_equal(unpacked, expected_bool)


def test_ffi_bool_noncontiguous_and_direct_unpack_normalize_bytes() -> None:
    raw_2d = np.frombuffer(b"\x02\x03\x00\xff" * 2, dtype=np.bool_).reshape(2, 4)
    for v_axis in (0, 1):
        unpacked = rs.unpack_2d_to_vertical(raw_2d, [2, 2], v_axis)
        assert set(unpacked.view(np.uint8).ravel().tolist()).issubset({0, 1})
        expected_unpacked = (
            raw_2d.reshape(2, 2, 2)
            if v_axis == 0
            else np.moveaxis(raw_2d.reshape(2, 2, 2), 0, 1)
        )
        np.testing.assert_array_equal(unpacked, expected_unpacked)

    raw_3d = np.frombuffer(b"\x05\x00\xfe\x01" * 4, dtype=np.bool_).reshape(2, 2, 4)
    strided = raw_3d.transpose(2, 0, 1)
    packed_strided = rs.pack_vertical_to_2d(strided, 1)
    assert set(packed_strided.view(np.uint8).ravel().tolist()).issubset({0, 1})
    unpacked_strided = rs.unpack_2d_to_vertical(packed_strided, [4, 2], 1)
    assert set(unpacked_strided.view(np.uint8).ravel().tolist()).issubset({0, 1})
    np.testing.assert_array_equal(unpacked_strided, strided)

    # U8 values must NOT be collapsed to {0, 1}
    u8_arr = np.frombuffer(b"\x02\x03\x00\xff" * 4, dtype=np.uint8).reshape(2, 2, 4)
    u8_packed = rs.pack_vertical_to_2d(u8_arr, 1)
    u8_unpacked = rs.unpack_2d_to_vertical(u8_packed, [2, 4], 1)
    np.testing.assert_array_equal(u8_unpacked, u8_arr)


def test_ffi_strided_bool_mask_and_negative_strides_via_copy_nd() -> None:
    # Exercises copy_bool_bytes_strided, can_borrow_contiguous, and empty unaligned handling in ffi.rs
    from fullpos.grids import parse_grid

    src = parse_grid("F4")
    tgt = parse_grid("F4")
    nlat, nlon = src.nlat, src.work_nlon
    raw = np.frombuffer(
        b"\x02\x00\x03\xff" * ((nlat * nlon) // 4), dtype=np.bool_
    ).reshape(nlon, nlat)
    strided_mask = raw.T[:, ::-1]
    assert not strided_mask.flags.c_contiguous
    assert strided_mask.shape == (nlat, nlon)
    canonical_strided = np.ascontiguousarray(strided_mask != 0)
    data = np.arange(1, nlat * nlon + 1, dtype=np.float64).reshape(nlat, nlon)

    ref_strided = fp.conservative_interpolate(
        data, source_grid=src, target_grid=tgt, source_mask=canonical_strided
    )
    got_strided = fp.conservative_interpolate(
        data, source_grid=src, target_grid=tgt, source_mask=strided_mask
    )
    np.testing.assert_allclose(
        got_strided, ref_strided, rtol=0.0, atol=0.0, equal_nan=True
    )

    # C-contiguous non-{0, 1} bool mask via borrow_optional_bool_mask_* / finish_bool_mask_*
    raw_c = np.frombuffer(
        b"\x02\x00\x03\xff" * ((nlat * nlon) // 4), dtype=np.bool_
    ).reshape(nlat, nlon)
    assert raw_c.flags.c_contiguous
    canonical_c = np.ascontiguousarray(raw_c != 0)
    ref_c = fp.conservative_interpolate(
        data, source_grid=src, target_grid=tgt, source_mask=canonical_c
    )
    got_c = fp.conservative_interpolate(
        data, source_grid=src, target_grid=tgt, source_mask=raw_c
    )
    np.testing.assert_allclose(got_c, ref_c, rtol=0.0, atol=0.0, equal_nan=True)

    # Also exercise positive-stride non-contiguous bool array and empty unaligned slice
    raw_1d = np.frombuffer(b"\x02\x00\x03\xff" * 32, dtype=np.bool_)[::2]
    assert not raw_1d.flags.c_contiguous
    packed_1d = rs.pack_vertical_to_2d(raw_1d.reshape(8, 8)[::2, :], 0)
    assert set(packed_1d.view(np.uint8).ravel().tolist()).issubset({0, 1})

    raw_unaligned = (
        np.zeros(1 + 4 * 8, dtype=np.uint8)[1:].view(np.float64).reshape(1, 4)
    )
    assert not raw_unaligned.flags.aligned
    empty_unaligned = raw_unaligned[:0, :]
    assert empty_unaligned.ctypes.data % 8 != 0
    empty_packed = rs.pack_vertical_to_2d(empty_unaligned, 1)
    assert empty_packed.shape == (4, 0)
    empty_max = fp.diagnose_sim_ref_max(
        empty_unaligned, geopotential=empty_unaligned, axis=1
    )
    assert empty_max.shape == (0,)


# ---------------------------------------------------------------------------
# Issue #408: Point-axis planner not clamped by vertical slab_max_levels=64
# ---------------------------------------------------------------------------


def test_point_axis_callers_ignore_default_vertical_max_levels_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with fp.resource_budget(max_mem="4 GiB"):
        vfe_cols = resolve_column_slab_size(
            ncol=819_200,
            nlev=137,
            itemsize=8,
            name="verderfe",
            n_fields=2,
            chunk_size="auto",
        )
        fpw_bytes = _resolve_fpw_stream_chunk_bytes(
            total_payload_bytes=512 * 1024 * 1024
        )
        coo_links = _resolve_coo_stream_chunk_links(n_links=5_000_000, n_tgt=1000)
        col_batch = _resolve_col_batch_size(
            ncol=4096,
            nlev=16,
            itemsize=8,
            name="column_integral",
        )
        lsm_op = OperatorCostProfile(
            name="land_sea_mask_to_grid",
            fixed_table_bytes=1024 * 1024,
            scratch_bytes_per_unit=16_384 * 8,
            output_state_bytes=100_000,
            optimal_min_batch=1,
            optimal_max_batch=128,
            batch_axis_kind="point",
        )
        lsm_units = plan_dynamic_batch_size(
            DataFootprint(
                n_units=128, cols_per_unit=16_384, itemsize=8, n_active_fields=1
            ),
            operator=lsm_op,
            chunk_size="auto",
        )

    assert vfe_cols > 64
    assert fpw_bytes >= 1024 * 1024
    assert coo_links > 64 * 16_384
    assert col_batch > 64
    assert lsm_units == 128

    # FULLPOS_SLAB_LEVELS must NOT clamp point-axis operators to 8
    monkeypatch.setenv("FULLPOS_SLAB_LEVELS", "8")
    with fp.resource_budget(max_mem="4 GiB"):
        assert (
            resolve_column_slab_size(
                ncol=819_200,
                nlev=137,
                itemsize=8,
                name="verderfe",
                n_fields=2,
                chunk_size="auto",
            )
            > 64
        )
        assert (
            _resolve_fpw_stream_chunk_bytes(total_payload_bytes=512 * 1024 * 1024)
            >= 1024 * 1024
        )
    monkeypatch.delenv("FULLPOS_SLAB_LEVELS")

    # Explicit slab_max_levels on ResourceBudget / PlannerPolicy is still respected
    with fp.resource_budget(max_mem="4 GiB", slab_max_levels=32):
        assert (
            resolve_column_slab_size(
                ncol=819_200,
                nlev=137,
                itemsize=8,
                name="verderfe",
                n_fields=2,
                chunk_size="auto",
            )
            <= 32
        )

    # High-RAM column_integral shortcut works without PlannerPolicy workaround
    hw_high = HardwareSnapshot(
        total_bytes=256 * 1024**3,
        available_bytes=200 * 1024**3,
        process_rss_bytes=128 * 1024**2,
        cpu_count=16,
        num_workers=1,
        per_worker_available_bytes=140 * 1024**3,
        source="mock_high",
    )
    with patch(
        "fullpos._resource_budget.probe_hardware_snapshot", return_value=hw_high
    ):
        assert (
            _resolve_col_batch_size(ncol=4096, nlev=16, itemsize=8, name="col_int")
            == 4096
        )


# ---------------------------------------------------------------------------
# Issue #410: Unified auto-slab monolithic eligibility across modules
# ---------------------------------------------------------------------------


def _low_hw(avail_bytes: int = 256 * 1024) -> HardwareSnapshot:
    return HardwareSnapshot(
        total_bytes=1024 * 1024,
        available_bytes=avail_bytes,
        process_rss_bytes=64 * 1024,
        cpu_count=4,
        num_workers=1,
        per_worker_available_bytes=avail_bytes,
        source="mock_low",
    )


def test_unified_auto_slab_overrides_and_low_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arr = np.ones((8, 16, 16), dtype=np.float64)
    assert has_explicit_slab_override() is False
    assert (
        can_monolithic_auto_slab(arr, nfield=8, work_dtype=arr.dtype, chunk_size="auto")
        is True
    )

    with fp.resource_budget(slab_min_chunk_bytes=1024):
        assert has_explicit_slab_override() is True
        assert (
            can_monolithic_auto_slab(
                arr, nfield=8, work_dtype=arr.dtype, chunk_size="auto"
            )
            is False
        )

    assert (
        has_explicit_slab_override(policy=PlannerPolicy(slab_target_bytes=4096)) is True
    )
    assert (
        can_monolithic_auto_slab(
            arr,
            nfield=8,
            work_dtype=arr.dtype,
            chunk_size="auto",
            policy=PlannerPolicy(slab_target_bytes=4096),
        )
        is False
    )

    for env_name, env_val in (
        ("FULLPOS_MAX_MEM_BYTES", str(1024 * 1024)),
        ("FULLPOS_MIN_CHUNK_BYTES", "1024"),
        ("FULLPOS_SLAB_TARGET_BYTES", "4096"),
        ("FULLPOS_SLAB_LEVELS", "2"),
    ):
        monkeypatch.setenv(env_name, env_val)
        assert has_explicit_slab_override() is True
        assert (
            can_monolithic_auto_slab(
                arr, nfield=8, work_dtype=arr.dtype, chunk_size="auto"
            )
            is False
        )
        monkeypatch.delenv(env_name)

    with patch(
        "fullpos._resource_budget.probe_hardware_snapshot", return_value=_low_hw(8192)
    ):
        assert (
            can_monolithic_auto_slab(
                arr, nfield=8, work_dtype=arr.dtype, chunk_size="auto"
            )
            is False
        )


def test_surface_reflectivity_and_sim_ref_max_honor_budgets_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shape = (12, 16, 16)
    rng = np.random.default_rng(410)
    t = 265.0 + rng.uniform(-10.0, 10.0, size=shape)
    p = np.broadcast_to(np.linspace(20000.0, 100000.0, 12)[:, None, None], shape).copy()
    q = rng.uniform(1e-4, 2e-3, size=shape)

    ref_refl = fp.diagnose_simulated_reflectivity(
        t, p, specific_humidity=q, rain=q, chunk_size=None
    )

    # 1. Active resource_budget triggers _run_dict_slabbed
    calls = 0
    import fullpos.surface as surf_mod

    orig_dict_slabbed = surf_mod._run_dict_slabbed

    def spy_dict_slabbed(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_dict_slabbed(*args, **kwargs)

    with patch.object(surf_mod, "_run_dict_slabbed", side_effect=spy_dict_slabbed):
        with fp.resource_budget(max_mem="128 KiB"):
            got_ctx = fp.diagnose_simulated_reflectivity(
                t, p, specific_humidity=q, rain=q, chunk_size="auto"
            )
        got_pol = fp.diagnose_simulated_reflectivity(
            t,
            p,
            specific_humidity=q,
            rain=q,
            chunk_size="auto",
            policy=PlannerPolicy(
                slab_target_bytes=4096, slab_min_chunk_bytes=1024, slab_min_levels=1
            ),
        )
        monkeypatch.setenv("FULLPOS_SLAB_LEVELS", "3")
        got_env = fp.diagnose_simulated_reflectivity(
            t, p, specific_humidity=q, rain=q, chunk_size="auto"
        )
        monkeypatch.delenv("FULLPOS_SLAB_LEVELS")
        with patch(
            "fullpos._resource_budget.probe_hardware_snapshot",
            return_value=_low_hw(4096),
        ):
            got_low = fp.diagnose_simulated_reflectivity(
                t, p, specific_humidity=q, rain=q, chunk_size="auto"
            )

    assert calls == 4
    for got in (got_ctx, got_pol, got_env, got_low):
        for k in ref_refl:
            np.testing.assert_allclose(
                got[k], ref_refl[k], rtol=1e-11, atol=1e-12, equal_nan=True
            )

    # 2. diagnose_sim_ref_max(axis=0 and axis=1) honor budget, policy, env, and low RAM
    refl = rng.uniform(0.0, 30.0, size=shape)
    geom = np.broadcast_to(
        np.linspace(120000.0, 1000.0, 12)[:, None, None], shape
    ).copy()
    for ax in (0, 1):
        ref_max = fp.diagnose_sim_ref_max(
            refl, geopotential=geom, axis=ax, chunk_size=None
        )
        plan_calls = 0
        import fullpos._resource_budget as rb_mod

        orig_plan = rb_mod.plan_dynamic_batch_size

        def spy_plan(*args, _orig_plan=orig_plan, **kwargs):
            nonlocal plan_calls
            plan_calls += 1
            return _orig_plan(*args, **kwargs)

        with patch.object(rb_mod, "plan_dynamic_batch_size", side_effect=spy_plan):
            got_b = fp.diagnose_sim_ref_max(
                refl,
                geopotential=geom,
                axis=ax,
                chunk_size="auto",
                budget=ResourceBudget(max_mem="128 KiB"),
            )
            with fp.resource_budget(max_mem="128 KiB"):
                got_c = fp.diagnose_sim_ref_max(
                    refl, geopotential=geom, axis=ax, chunk_size="auto"
                )
            got_p = fp.diagnose_sim_ref_max(
                refl,
                geopotential=geom,
                axis=ax,
                chunk_size="auto",
                policy=PlannerPolicy(
                    slab_target_bytes=4096, slab_min_chunk_bytes=1024, slab_min_levels=1
                ),
            )
            with patch(
                "fullpos._resource_budget.probe_hardware_snapshot",
                return_value=_low_hw(4096),
            ):
                got_l = fp.diagnose_sim_ref_max(
                    refl, geopotential=geom, axis=ax, chunk_size="auto"
                )

        assert plan_calls == 4
        for got in (got_b, got_c, got_p, got_l):
            np.testing.assert_allclose(
                got, ref_max, rtol=1e-11, atol=1e-12, equal_nan=True
            )


def test_schmidt_ezone_and_conservative_honor_overrides_and_low_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. schmidt
    op = OperatorCostProfile(
        name="schmidt", scratch_bytes_per_unit=8 * 100_000, batch_axis_kind="level"
    )
    with patch.dict(os.environ, {"FULLPOS_MAX_MEM_BYTES": str(1024 * 1024)}):
        cs_env = _resolve_schmidt_chunk_size(
            64,
            ncol=100_000,
            itemsize=8,
            n_active_fields=2,
            chunk_size="auto",
            operator=op,
            already_contiguous=True,
        )
    assert cs_env < 64
    with patch(
        "fullpos._resource_budget.probe_hardware_snapshot",
        return_value=_low_hw(1024 * 1024),
    ):
        cs_low = _resolve_schmidt_chunk_size(
            64,
            ncol=100_000,
            itemsize=8,
            n_active_fields=2,
            chunk_size="auto",
            operator=op,
            already_contiguous=True,
        )
    assert cs_low < 64

    # 2. lam_ezone
    arr = np.arange(8 * 16 * 16, dtype=np.float64).reshape(8, 16, 16)
    calls: list[int] = []

    def _kernel(x: np.ndarray) -> np.ndarray:
        calls.append(x.shape[0])
        return x * 2.0

    ref = _run_ezone_slabbed(
        arr,
        out_shape_2d=(16, 16),
        op_shape_2d=(16, 16),
        chunk_size=None,
        num_threads=1,
        op_name="ezone_test",
        kernel_fn=_kernel,
    )
    calls.clear()
    monkeypatch.setenv("FULLPOS_MIN_CHUNK_BYTES", "1024")
    monkeypatch.setenv("FULLPOS_SLAB_LEVELS", "2")
    got = _run_ezone_slabbed(
        arr,
        out_shape_2d=(16, 16),
        op_shape_2d=(16, 16),
        chunk_size="auto",
        num_threads=1,
        op_name="ezone_test",
        kernel_fn=_kernel,
    )
    assert calls == [2, 2, 2, 2]
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    calls.clear()
    monkeypatch.delenv("FULLPOS_MIN_CHUNK_BYTES")
    monkeypatch.delenv("FULLPOS_SLAB_LEVELS")
    with patch(
        "fullpos._resource_budget.probe_hardware_snapshot", return_value=_low_hw(8192)
    ):
        got_low = _run_ezone_slabbed(
            arr,
            out_shape_2d=(16, 16),
            op_shape_2d=(16, 16),
            chunk_size="auto",
            num_threads=1,
            op_name="ezone_test",
            kernel_fn=_kernel,
        )
    assert len(calls) > 1
    np.testing.assert_allclose(got_low, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

    # 3. conservative horizontal
    with fp.resource_budget(
        slab_min_chunk_bytes=1024,
        slab_target_bytes=4096,
        slab_min_levels=1,
        slab_max_levels=4,
    ):
        cs_horiz = _resolve_horiz_slab_size(
            16,
            n_src=1024,
            n_tgt=1024,
            itemsize=8,
            chunk_size="auto",
            fixed_table_bytes=0,
            rust_self_chunked=True,
        )
    assert cs_horiz <= 4
    with patch(
        "fullpos._resource_budget.probe_hardware_snapshot", return_value=_low_hw(8192)
    ):
        cs_horiz_low = _resolve_horiz_slab_size(
            16,
            n_src=1024,
            n_tgt=1024,
            itemsize=8,
            chunk_size="auto",
            fixed_table_bytes=0,
            rust_self_chunked=True,
        )
    assert cs_horiz_low < 16


# ---------------------------------------------------------------------------
# Issue #409: run_multi_field_column_op & run_pointwise_slabbed dispatch
# ---------------------------------------------------------------------------


def test_column_batch_validation_integer_chunks_and_numpy_slabbing_parity() -> None:
    nlev, ny, nx = 6, 12, 8
    rng = np.random.default_rng(409)
    u = rng.uniform(-15.0, 15.0, size=(nlev, ny, nx))
    v = rng.uniform(-15.0, 15.0, size=(nlev, ny, nx))
    du = rng.uniform(-1e-3, 1e-3, size=(nlev, ny, nx))
    dv = rng.uniform(-1e-3, 1e-3, size=(nlev, ny, nx))
    gwu = rng.uniform(-1e-3, 1e-3, size=(nlev, ny, nx))
    gwv = rng.uniform(-1e-3, 1e-3, size=(nlev, ny, nx))
    diss = rng.uniform(0.0, 1e-3, size=(nlev, ny, nx))

    with pytest.raises(ValueError, match="positive"):
        fp.physics.diagnose_upper_level_edr(
            u, v, du, dv, gwu, gwv, diss, axis=0, chunks=-5
        )
    with pytest.raises(ValueError, match="positive"):
        fp.physics.diagnose_upper_level_edr(
            u, v, du, dv, gwu, gwv, diss, axis=0, chunks=0
        )
    with pytest.raises(TypeError, match="DataArray"):
        fp.physics.diagnose_upper_level_edr(
            u, v, du, dv, gwu, gwv, diss, axis=0, chunks={"lat": 4}
        )

    da_args = [
        xr.DataArray(x, dims=("hybrid", "lat", "lon"))
        for x in (u, v, du, dv, gwu, gwv, diss)
    ]

    orig_extract = _column_batch._extract_eager_column_item

    def count_slabs(fn_call):
        seen: list[tuple[int, ...]] = []

        def spy(*a, **kw):
            seen.append(a[0].shape)
            return orig_extract(*a, **kw)

        with patch.object(_column_batch, "_extract_eager_column_item", side_effect=spy):
            res = fn_call()
        return len(seen) // 7, res

    n_da_mono, ref_da = count_slabs(
        lambda: fp.physics.diagnose_upper_level_edr(*da_args, chunks=None)
    )
    n_da_int, got_da_int = count_slabs(
        lambda: fp.physics.diagnose_upper_level_edr(*da_args, chunks=3)
    )
    n_da_dict, got_da_dict = count_slabs(
        lambda: fp.physics.diagnose_upper_level_edr(*da_args, chunks={"lat": 3})
    )
    assert n_da_mono == 1
    assert n_da_int == 4
    assert n_da_dict == 4

    n_np_mono, ref_np = count_slabs(
        lambda: fp.physics.diagnose_upper_level_edr(
            u, v, du, dv, gwu, gwv, diss, axis=0, chunks=None
        )
    )
    n_np_int, got_np_int = count_slabs(
        lambda: fp.physics.diagnose_upper_level_edr(
            u, v, du, dv, gwu, gwv, diss, axis=0, chunks=3
        )
    )
    n_np_tight, got_np_tight = count_slabs(
        lambda: fp.physics.diagnose_upper_level_edr(
            u,
            v,
            du,
            dv,
            gwu,
            gwv,
            diss,
            axis=0,
            budget=ResourceBudget(max_mem="1 KiB"),
        )
    )
    with fp.resource_budget(max_mem="1 KiB"):
        n_np_ctx, got_np_ctx = count_slabs(
            lambda: fp.physics.diagnose_upper_level_edr(
                u, v, du, dv, gwu, gwv, diss, axis=0
            )
        )

    assert n_np_mono == 1
    assert n_np_int == 4
    assert n_np_tight > 1
    assert n_np_ctx > 1

    for key in ref_da:
        np.testing.assert_allclose(
            got_da_int[key], ref_da[key], rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got_da_dict[key], ref_da[key], rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got_np_int[key], ref_np[key], rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got_np_tight[key], ref_np[key], rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got_np_ctx[key], ref_np[key], rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_column_batch_numpy_slabbing_with_half_and_sfc_outputs() -> None:
    # Verify half-level + surface inputs/outputs stitch identically on NumPy slabbing
    nlev, ny, nx = 6, 8, 6
    rng = np.random.default_rng(4091)
    p = np.broadcast_to(
        np.linspace(20000.0, 100000.0, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    p_h = np.broadcast_to(
        np.linspace(15000.0, 101325.0, nlev + 1)[:, None, None], (nlev + 1, ny, nx)
    ).copy()
    t = (
        290.0
        - 10.0 * np.arange(nlev)[:, None, None]
        + rng.uniform(-1.0, 1.0, size=(nlev, ny, nx))
    )
    u = rng.uniform(-10.0, 10.0, size=(nlev, ny, nx))
    v = rng.uniform(-10.0, 10.0, size=(nlev, ny, nx))
    geom = np.broadcast_to(
        np.linspace(120000.0, 500.0, nlev)[:, None, None], (nlev, ny, nx)
    ).copy()
    phstd = rng.uniform(50.0, 500.0, size=(ny, nx))
    pgamma = rng.uniform(0.1, 0.9, size=(ny, nx))
    ptheta = rng.uniform(-1.5, 1.5, size=(ny, nx))
    psig = rng.uniform(0.01, 0.1, size=(ny, nx))

    ref = fp.physics.diagnose_sso_setup(
        t, u, v, p, p_h, geom, phstd, pgamma, ptheta, psig, axis=0, chunks=None
    )
    got = fp.physics.diagnose_sso_setup(
        t, u, v, p, p_h, geom, phstd, pgamma, ptheta, psig, axis=0, chunks=2
    )
    assert set(got) == set(ref)
    for k in ref:
        assert got[k].shape == ref[k].shape
        assert got[k].dtype == ref[k].dtype
        np.testing.assert_allclose(
            got[k], ref[k], rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_run_pointwise_slabbed_list_input_with_dataarray_template() -> None:
    arr = np.arange(24, dtype=np.float64).reshape(4, 6)
    da = xr.DataArray(arr, dims=("lat", "lon"))
    py_list = (arr * 2.0).tolist()

    ref = run_pointwise_slabbed(
        da,
        extra_inputs=(da * 2.0,),
        kernel=lambda a, b: a + b,
        operator="test_pointwise",
        history_op="test_pointwise()",
        chunks={"lat": 2},
    )
    got = run_pointwise_slabbed(
        py_list,
        extra_inputs=(da,),
        kernel=lambda a, b: b + a,
        operator="test_pointwise",
        history_op="test_pointwise()",
        chunks={"lat": 2},
    )
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_surface_to_column_op_honors_chunks_and_budget_on_numpy_and_dataarray() -> None:
    import fullpos._vertical.hybrid_dynamics as hd_mod

    nlev, ny, nx = 6, 12, 8
    rng = np.random.default_rng(4092)
    ak = np.sin(np.linspace(0.0, np.pi, nlev + 1, dtype=np.float64)) * 15000.0
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ps_np = rng.uniform(95000.0, 102000.0, size=(ny, nx))
    prel_np = rng.uniform(-1e-3, 1e-3, size=(ny, nx))
    prem_np = rng.uniform(-1e-3, 1e-3, size=(ny, nx))
    ps_da = xr.DataArray(ps_np, dims=("lat", "lon"))

    # Validation parity on NumPy and DataArray
    for bad in (-5, 0):
        with pytest.raises(ValueError, match="positive"):
            fp.diagnose_gphpre_extended(ps_np, ak=ak, bk=bk, chunks=bad)
        with pytest.raises(ValueError, match="positive"):
            fp.diagnose_gphpre_extended(ps_da, ak=ak, bk=bk, chunks=bad)
    with pytest.raises(TypeError, match="DataArray"):
        fp.diagnose_gphpre_extended(ps_np, ak=ak, bk=bk, chunks={"lat": 3})

    orig_sfc = hd_mod._extract_eager_column_sfc

    def count_gphpre_slabs(fn_call):
        seen: list[tuple[int, ...]] = []

        def spy(item, sel, *, is_da, spatial_dims):
            out = orig_sfc(item, sel, is_da=is_da, spatial_dims=spatial_dims)
            seen.append(np.asarray(out).shape)
            return out

        with patch.object(hd_mod, "_extract_eager_column_sfc", side_effect=spy):
            res = fn_call()
        return len(seen), res

    # DataArray: integer chunks=3, dict chunks={"lat": 3}, chunks="auto" + tight resource_budget
    n_da_mono, ref_da = count_gphpre_slabs(
        lambda: fp.diagnose_gphpre_extended(ps_da, ak=ak, bk=bk, chunks=None)
    )
    n_da_int, got_da_int = count_gphpre_slabs(
        lambda: fp.diagnose_gphpre_extended(ps_da, ak=ak, bk=bk, chunks=3)
    )
    n_da_dict, got_da_dict = count_gphpre_slabs(
        lambda: fp.diagnose_gphpre_extended(ps_da, ak=ak, bk=bk, chunks={"lat": 3})
    )
    with fp.resource_budget(max_mem="1 KiB"):
        n_da_auto, got_da_auto = count_gphpre_slabs(
            lambda: fp.diagnose_gphpre_extended(ps_da, ak=ak, bk=bk, chunks="auto")
        )
    assert n_da_mono == 1
    assert n_da_int == 4
    assert n_da_dict == 4
    assert n_da_auto > 1

    # NumPy: axis=0 and axis=-1 with integer chunks=3, max_mem="1 KiB", and resource_budget
    for ax in (0, -1):
        n_np_mono, ref_np = count_gphpre_slabs(
            lambda _ax=ax: fp.diagnose_gphpre_extended(
                ps_np, ak=ak, bk=bk, axis=_ax, chunks=None
            )
        )
        n_np_int, got_np_int = count_gphpre_slabs(
            lambda _ax=ax: fp.diagnose_gphpre_extended(
                ps_np, ak=ak, bk=bk, axis=_ax, chunks=3
            )
        )
        n_np_mem, got_np_mem = count_gphpre_slabs(
            lambda _ax=ax: fp.diagnose_gphpre_extended(
                ps_np, ak=ak, bk=bk, axis=_ax, max_mem="1 KiB"
            )
        )
        with fp.resource_budget(max_mem="1 KiB"):
            n_np_ctx, got_np_ctx = count_gphpre_slabs(
                lambda _ax=ax: fp.diagnose_gphpre_extended(
                    ps_np, ak=ak, bk=bk, axis=_ax, chunks="auto"
                )
            )
        assert n_np_mono == 1
        assert n_np_int == 4
        assert n_np_mem > 1
        assert n_np_ctx > 1
        for k in ref_np:
            np.testing.assert_allclose(
                got_np_int[k], ref_np[k], rtol=0.0, atol=0.0, equal_nan=True
            )
            np.testing.assert_allclose(
                got_np_mem[k], ref_np[k], rtol=0.0, atol=0.0, equal_nan=True
            )
            np.testing.assert_allclose(
                got_np_ctx[k], ref_np[k], rtol=0.0, atol=0.0, equal_nan=True
            )

    for k in ref_da:
        np.testing.assert_allclose(
            got_da_int[k], ref_da[k], rtol=0.0, atol=0.0, equal_nan=True
        )
        np.testing.assert_allclose(
            got_da_dict[k], ref_da[k], rtol=0.0, atol=0.0, equal_nan=True
        )
        np.testing.assert_allclose(
            got_da_auto[k], ref_da[k], rtol=0.0, atol=0.0, equal_nan=True
        )

    # Extra sfc inputs (diagnose_gpgrxyb) on NumPy under tight resource_budget and integer chunks
    xyb_calls: list[int] = []

    def spy_xyb(item, sel, *, is_da, spatial_dims):
        out = orig_sfc(item, sel, is_da=is_da, spatial_dims=spatial_dims)
        xyb_calls.append(1)
        return out

    ref_xyb = fp.diagnose_gpgrxyb(
        ps_np, prel_np, prem_np, ak=ak, bk=bk, axis=0, chunks=None
    )
    with patch.object(hd_mod, "_extract_eager_column_sfc", side_effect=spy_xyb):
        got_xyb_int = fp.diagnose_gpgrxyb(
            ps_np, prel_np, prem_np, ak=ak, bk=bk, axis=0, chunks=3
        )
    assert len(xyb_calls) == 12  # 4 slabs * 3 sfc inputs

    xyb_calls.clear()
    with fp.resource_budget(max_mem="1 KiB"):
        with patch.object(hd_mod, "_extract_eager_column_sfc", side_effect=spy_xyb):
            got_xyb_ctx = fp.diagnose_gpgrxyb(
                ps_np, prel_np, prem_np, ak=ak, bk=bk, axis=0
            )
    assert len(xyb_calls) > 3

    for k in ref_xyb:
        np.testing.assert_allclose(
            got_xyb_int[k], ref_xyb[k], rtol=0.0, atol=0.0, equal_nan=True
        )
        np.testing.assert_allclose(
            got_xyb_ctx[k], ref_xyb[k], rtol=0.0, atol=0.0, equal_nan=True
        )
