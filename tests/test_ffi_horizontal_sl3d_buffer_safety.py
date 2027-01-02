"""Regression tests for byte-span disjointness across horizontal and SL3D FFI entrypoints."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from fullpos import FullposArgumentError, _fullpos_rs as rs

_NLOEN_I64 = np.array([8, 8], dtype=np.int64)
_NLOEN_I32 = np.array([4, 4, 4, 4], dtype=np.int32)
_SL3D_SRC_LATS = np.linspace(0.6, -0.6, 4, dtype=np.float64)
_SL3D_LEVELS = np.array([200.0, 500.0, 850.0, 1000.0], dtype=np.float64)
_SL3D_AK = np.array([0.0, 10000.0, 20000.0, 10000.0, 0.0], dtype=np.float64)
_SL3D_BK = np.array([0.0, 0.1, 0.4, 0.75, 1.0], dtype=np.float64)
_SL3D_QLAT = np.array([0.3, 0.1, -0.1, -0.3], dtype=np.float64)
_SL3D_QLON = np.array([0.2, 1.0, 2.0, 3.0], dtype=np.float64)
_SL3D_QLEV = np.array([350.0, 550.0, 750.0, 900.0], dtype=np.float64)
_SL3D_QLEV_HYB = np.array([30000.0, 50000.0, 70000.0, 85000.0], dtype=np.float64)


def _mv_view(
    raw: bytearray,
    byte_offset: int,
    shape: tuple[int, ...],
    dtype: Any,
) -> np.ndarray:
    """Create a NumPy view backed by an independent memoryview over `raw`."""
    dt = np.dtype(dtype)
    count = int(np.prod(shape))
    nbytes = count * dt.itemsize
    mv = memoryview(raw)[byte_offset : byte_offset + nbytes]
    arr = np.frombuffer(mv, dtype=dt).reshape(shape)
    assert arr.flags.c_contiguous
    assert arr.flags.writeable
    assert arr.ctypes.data % dt.alignment == 0
    return arr


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_horizontal_regular_batch_field_major_into_rejects_aliased_views(
    dtype: type[np.floating],
) -> None:
    src_lats = np.array([0.2, -0.2], dtype=np.float64)
    tgt_lats = np.array([0.0, 0.1], dtype=np.float64)
    tgt_lons = np.array([0.0, 0.5], dtype=np.float64)

    # Distinct memoryviews over a shared bytearray for `values` and `out`.
    raw = bytearray(1024)
    vals = _mv_view(raw, 0, (2, 16), dtype)
    vals[:] = np.arange(32, dtype=dtype).reshape(2, 16)
    out_alias = _mv_view(raw, 16, (2, 2), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.horizontal_regular_kernel_batch_field_major_into(
            vals, _NLOEN_I64, src_lats, tgt_lats, tgt_lons, out_alias
        )

    # Cross-dtype overlap: `out` (f32/f64) overlaps `target_lats` (f64).
    raw_aux = bytearray(256)
    tgt_lats_alias = _mv_view(raw_aux, 0, (2,), np.float64)
    tgt_lats_alias[:] = tgt_lats
    out_aux_alias = _mv_view(raw_aux, 0, (2, 2), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.horizontal_regular_kernel_batch_field_major_into(
            vals, _NLOEN_I64, src_lats, tgt_lats_alias, tgt_lons, out_aux_alias
        )

    # Valid disjoint call matches allocating entrypoint.
    expected = rs.horizontal_regular_kernel_batch_field_major(
        vals, _NLOEN_I64, src_lats, tgt_lats, tgt_lons
    )
    out_ok = np.empty((2, 2), dtype=dtype)
    rs.horizontal_regular_kernel_batch_field_major_into(
        vals, _NLOEN_I64, src_lats, tgt_lats, tgt_lons, out_ok
    )
    assert np.array_equal(out_ok, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_csr_apply_batch_into_rejects_aliased_views_1d_and_2d(
    dtype: type[np.floating],
) -> None:
    row_ptr = np.array([0, 2, 4, 6, 8], dtype=np.uint64)
    col_idx = np.array([0, 1, 1, 2, 2, 3, 0, 3], dtype=np.uint32)
    weights = np.array([0.5, 0.5, 0.25, 0.75, 0.4, 0.6, 0.3, 0.7], dtype=np.float64)
    n_src = 4

    # 1D branch: values <-> out shared bytearray via distinct memoryviews.
    raw = bytearray(512)
    vals_1d = _mv_view(raw, 0, (n_src,), dtype)
    vals_1d[:] = [1.0, 2.0, 3.0, 4.0]
    out_1d_alias = _mv_view(raw, 0, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.csr_apply_batch_into(vals_1d, row_ptr, col_idx, weights, n_src, out_1d_alias)

    # 1D cross-dtype overlap: out overlaps weights (f64), row_ptr (u64), col_idx (u32), src_mask (bool).
    raw_w = bytearray(256)
    weights_alias = _mv_view(raw_w, 0, (8,), np.float64)
    weights_alias[:] = weights
    out_w_alias = _mv_view(raw_w, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.csr_apply_batch_into(
            vals_1d, row_ptr, col_idx, weights_alias, n_src, out_w_alias
        )

    raw_rp = bytearray(256)
    rp_alias = _mv_view(raw_rp, 0, (5,), np.uint64)
    rp_alias[:] = row_ptr
    out_rp_alias = _mv_view(raw_rp, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.csr_apply_batch_into(
            vals_1d, rp_alias, col_idx, weights, n_src, out_rp_alias
        )

    raw_ci = bytearray(256)
    ci_alias = _mv_view(raw_ci, 0, (8,), np.uint32)
    ci_alias[:] = col_idx
    out_ci_alias = _mv_view(raw_ci, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.csr_apply_batch_into(
            vals_1d, row_ptr, ci_alias, weights, n_src, out_ci_alias
        )

    raw_mask = bytearray(256)
    mask_alias = _mv_view(raw_mask, 0, (n_src,), np.bool_)
    mask_alias[:] = True
    out_mask_alias = _mv_view(raw_mask, 0, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.csr_apply_batch_into(
            vals_1d, row_ptr, col_idx, weights, n_src, out_mask_alias, mask_alias
        )

    # 2D branch: values <-> out shared bytearray via distinct memoryviews.
    raw_2d = bytearray(512)
    vals_2d = _mv_view(raw_2d, 0, (2, n_src), dtype)
    vals_2d[:] = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    out_2d_alias = _mv_view(raw_2d, 8, (2, 4), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.csr_apply_batch_into(vals_2d, row_ptr, col_idx, weights, n_src, out_2d_alias)

    # Valid disjoint 1D and 2D calls match allocating csr_apply_batch.
    out_1d_ok = np.empty((4,), dtype=dtype)
    rs.csr_apply_batch_into(vals_1d, row_ptr, col_idx, weights, n_src, out_1d_ok)
    assert np.array_equal(
        out_1d_ok, rs.csr_apply_batch(vals_1d, row_ptr, col_idx, weights, n_src)
    )

    out_2d_ok = np.empty((2, 4), dtype=dtype)
    rs.csr_apply_batch_into(vals_2d, row_ptr, col_idx, weights, n_src, out_2d_ok)
    assert np.array_equal(
        out_2d_ok, rs.csr_apply_batch(vals_2d, row_ptr, col_idx, weights, n_src)
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sl3d_plan_apply_rejects_aliased_views(dtype: type[np.floating]) -> None:
    plan = rs.Sl3dPlan.from_pressure(
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_LEVELS,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV,
        method="linear",
    )

    raw = bytearray(1024)
    data = _mv_view(raw, 0, (4, 16), dtype)
    data[:] = np.linspace(1.0, 64.0, 64, dtype=dtype).reshape(4, 16)
    out_alias = _mv_view(raw, 16, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        plan.apply(data, out=out_alias)

    # Cross-dtype overlap between `out` and `vetah` (float64).
    raw_v = bytearray(256)
    vetah_alias = _mv_view(raw_v, 0, (5,), np.float64)
    vetah_alias[:] = [0.0, 0.25, 0.5, 0.75, 1.0]
    out_v_alias = _mv_view(raw_v, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        plan.apply(data, vetah=vetah_alias, out=out_v_alias)

    # Valid disjoint call matches allocating apply.
    expected = plan.apply(data)
    out_ok = np.empty((4,), dtype=dtype)
    plan.apply(data, out=out_ok)
    assert np.array_equal(out_ok, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sl3d_pressure_and_many_reject_aliased_views(
    dtype: type[np.floating],
) -> None:
    raw = bytearray(2048)
    data = _mv_view(raw, 0, (4, 16), dtype)
    data[:] = np.linspace(1.0, 64.0, 64, dtype=dtype).reshape(4, 16)
    out_alias = _mv_view(raw, 32, (4,), dtype)

    # Single-field pressure: data <-> out overlap.
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_pressure(
            data,
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_LEVELS,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV,
            method="linear",
            out=out_alias,
        )

    # Single-field pressure: cross-dtype overlap with levels (f64) and stddis_u (f64).
    raw_aux = bytearray(256)
    levels_alias = _mv_view(raw_aux, 0, (4,), np.float64)
    levels_alias[:] = _SL3D_LEVELS
    out_aux_alias = _mv_view(raw_aux, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_pressure(
            data,
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            levels_alias,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV,
            method="linear",
            out=out_aux_alias,
        )

    stddis_alias = _mv_view(raw_aux, 0, (4,), np.float64)
    stddis_alias[:] = 1.0
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_pressure(
            data,
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_LEVELS,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV,
            method="cubic",
            comad=True,
            stddis_u=stddis_alias,
            out=out_aux_alias,
        )

    # Multi-field pressure_many: fields <-> out overlap and pairwise out[0] <-> out[1] overlap.
    f0 = data.copy()
    f1 = (data * 2.0).astype(dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_pressure_many(
            [data, f1],
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_LEVELS,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV,
            method="linear",
            out=[np.empty((4,), dtype=dtype), out_alias],
        )

    raw_outs = bytearray(256)
    out0 = _mv_view(raw_outs, 0, (4,), dtype)
    out1 = _mv_view(raw_outs, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_pressure_many(
            [f0, f1],
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_LEVELS,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV,
            method="linear",
            out=[out0, out1],
        )

    # Valid disjoint single and many calls match allocating entrypoints.
    out_single = np.empty((4,), dtype=dtype)
    rs.sl3d_interpolate_pressure(
        f0,
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_LEVELS,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV,
        method="linear",
        out=out_single,
    )
    expected_single = rs.sl3d_interpolate_pressure(
        f0,
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_LEVELS,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV,
        method="linear",
    )
    assert np.array_equal(out_single, expected_single)

    out_many = [np.empty((4,), dtype=dtype), np.empty((4,), dtype=dtype)]
    rs.sl3d_interpolate_pressure_many(
        [f0, f1],
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_LEVELS,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV,
        method="linear",
        out=out_many,
    )
    expected_many = rs.sl3d_interpolate_pressure_many(
        [f0, f1],
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_LEVELS,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV,
        method="linear",
    )
    for got, exp in zip(out_many, expected_many, strict=True):
        assert np.array_equal(got, exp)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sl3d_hybrid_and_many_reject_aliased_views(
    dtype: type[np.floating],
) -> None:
    raw = bytearray(2048)
    data = _mv_view(raw, 0, (4, 16), dtype)
    data[:] = np.linspace(1.0, 64.0, 64, dtype=dtype).reshape(4, 16)
    out_alias = _mv_view(raw, 32, (4,), dtype)
    sp = np.full((16,), 101325.0, dtype=dtype)

    # Single-field hybrid: data <-> out overlap.
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_hybrid(
            data,
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_AK,
            _SL3D_BK,
            sp,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV_HYB,
            method="linear",
            out=out_alias,
        )

    # Single-field hybrid: sp <-> out overlap.
    raw_sp = bytearray(512)
    sp_alias = _mv_view(raw_sp, 0, (16,), dtype)
    sp_alias[:] = 101325.0
    out_sp_alias = _mv_view(raw_sp, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_hybrid(
            data,
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_AK,
            _SL3D_BK,
            sp_alias,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV_HYB,
            method="linear",
            out=out_sp_alias,
        )

    # Single-field hybrid: cross-dtype overlap with ak (f64).
    raw_ak = bytearray(256)
    ak_alias = _mv_view(raw_ak, 0, (5,), np.float64)
    ak_alias[:] = _SL3D_AK
    out_ak_alias = _mv_view(raw_ak, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_hybrid(
            data,
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            ak_alias,
            _SL3D_BK,
            sp,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV_HYB,
            method="linear",
            out=out_ak_alias,
        )

    # Multi-field hybrid_many: fields <-> out, sp <-> out, and pairwise out[0] <-> out[1].
    f0 = data.copy()
    f1 = (data * 2.0).astype(dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_hybrid_many(
            [data, f1],
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_AK,
            _SL3D_BK,
            sp,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV_HYB,
            method="linear",
            out=[out_alias, np.empty((4,), dtype=dtype)],
        )

    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_hybrid_many(
            [f0, f1],
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_AK,
            _SL3D_BK,
            sp_alias,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV_HYB,
            method="linear",
            out=[np.empty((4,), dtype=dtype), out_sp_alias],
        )

    raw_outs = bytearray(256)
    out0 = _mv_view(raw_outs, 0, (4,), dtype)
    out1 = _mv_view(raw_outs, 8, (4,), dtype)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.sl3d_interpolate_hybrid_many(
            [f0, f1],
            _NLOEN_I32,
            _SL3D_SRC_LATS,
            0.0,
            False,
            _SL3D_AK,
            _SL3D_BK,
            sp,
            _SL3D_QLAT,
            _SL3D_QLON,
            _SL3D_QLEV_HYB,
            method="linear",
            out=[out0, out1],
        )

    # Valid disjoint single and many calls match allocating entrypoints.
    out_single = np.empty((4,), dtype=dtype)
    rs.sl3d_interpolate_hybrid(
        f0,
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_AK,
        _SL3D_BK,
        sp,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV_HYB,
        method="linear",
        out=out_single,
    )
    expected_single = rs.sl3d_interpolate_hybrid(
        f0,
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_AK,
        _SL3D_BK,
        sp,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV_HYB,
        method="linear",
    )
    assert np.array_equal(out_single, expected_single)

    out_many = [np.empty((4,), dtype=dtype), np.empty((4,), dtype=dtype)]
    rs.sl3d_interpolate_hybrid_many(
        [f0, f1],
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_AK,
        _SL3D_BK,
        sp,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV_HYB,
        method="linear",
        out=out_many,
    )
    expected_many = rs.sl3d_interpolate_hybrid_many(
        [f0, f1],
        _NLOEN_I32,
        _SL3D_SRC_LATS,
        0.0,
        False,
        _SL3D_AK,
        _SL3D_BK,
        sp,
        _SL3D_QLAT,
        _SL3D_QLON,
        _SL3D_QLEV_HYB,
        method="linear",
    )
    for got, exp in zip(out_many, expected_many, strict=True):
        assert np.array_equal(got, exp)
