"""Parity and layout tests for Rayon-parallel vertical pack/unpack and slab stitching."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos._fullpos_rs import (
    active_rayon_threads,
    pack_vertical_to_2d,
    stitch_slab_into,
    unpack_2d_to_vertical,
)
from fullpos._physics._dispatch import _stitch_target_into
from fullpos._physics.pbl import _pack_vertical_2d
from fullpos._resource_budget import scoped_threads
from fullpos.physics import diagnose_cloud_cover, diagnose_pbl_height


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.bool_])
@pytest.mark.parametrize("layout", ["lev_col", "col_lev"])
@pytest.mark.parametrize(
    "shape,v_axis",
    [
        ((17,), 0),
        ((17, 13), 0),
        ((17, 13), -1),
        ((5, 7, 19), 0),
        ((5, 7, 19), 1),
        ((5, 7, 19), -1),
        ((3, 4, 5, 11), 2),
        ((20, 30, 37), -1),
        ((37, 20, 30), 0),
        ((0, 5, 4), 0),
        ((5, 0, 4), 1),
    ],
)
def test_pack_unpack_roundtrip_and_zero_copy(
    dtype: type[np.generic],
    layout: str,
    shape: tuple[int, ...],
    v_axis: int,
) -> None:
    rng = np.random.default_rng(42)
    nelem = int(np.prod(shape))
    if dtype is np.bool_:
        arr = (rng.integers(0, 2, size=nelem) == 1).reshape(shape)
    elif dtype is np.int32:
        arr = rng.integers(-100, 100, size=nelem, dtype=np.int32).reshape(shape)
    else:
        arr = rng.standard_normal(nelem).astype(dtype).reshape(shape)
        if nelem > 3:
            arr.flat[1] = np.nan

    norm_ax = v_axis + arr.ndim if v_axis < 0 else v_axis
    expected_moved = (
        np.moveaxis(arr, norm_ax, 0)
        if layout == "lev_col"
        else np.moveaxis(arr, norm_ax, -1)
    )
    nlev = arr.shape[norm_ax]
    spatial_shape = tuple(s for i, s in enumerate(shape) if i != norm_ax)
    ncol = int(np.prod(spatial_shape))
    expected_2d_shape = (nlev, ncol) if layout == "lev_col" else (ncol, nlev)
    expected_2d = np.ascontiguousarray(expected_moved).reshape(expected_2d_shape)

    with scoped_threads(4):
        packed = pack_vertical_to_2d(arr, v_axis, np.dtype(dtype), layout)
    assert packed.flags.c_contiguous
    assert packed.dtype == np.dtype(dtype)
    assert packed.shape == expected_2d.shape
    np.testing.assert_array_equal(packed, expected_2d)

    expect_zero_copy = (layout == "lev_col" and norm_ax == 0) or (
        layout == "col_lev" and norm_ax == arr.ndim - 1
    )
    if arr.size > 0:
        assert np.shares_memory(arr, packed) is expect_zero_copy
        if expect_zero_copy:
            assert not packed.flags.writeable

    with scoped_threads(4):
        unpacked = unpack_2d_to_vertical(packed, spatial_shape, v_axis, layout)
    assert unpacked.flags.c_contiguous
    assert unpacked.dtype == np.dtype(dtype)
    assert unpacked.shape == shape
    np.testing.assert_array_equal(unpacked, arr)


@pytest.mark.parametrize("layout", ["lev_col", "col_lev"])
def test_pack_strided_and_mixed_precision(layout: str) -> None:
    rng = np.random.default_rng(7)
    base = rng.standard_normal((24, 30, 19)).astype(np.float64)
    base[2, 3, 4] = np.nan
    strided = base[::2, 1::3, ::-1]
    assert not strided.flags.c_contiguous

    packed_f32 = pack_vertical_to_2d(strided, -1, np.dtype(np.float32), layout)
    moved = np.moveaxis(strided, -1, 0 if layout == "lev_col" else -1)
    nlev = strided.shape[-1]
    ncol = strided.size // nlev
    expected = np.ascontiguousarray(moved, dtype=np.float32).reshape(
        (nlev, ncol) if layout == "lev_col" else (ncol, nlev)
    )
    assert packed_f32.flags.c_contiguous
    assert packed_f32.dtype == np.float32
    np.testing.assert_array_equal(packed_f32, expected)

    # Also test F-contiguous unpack
    f_2d = np.asfortranarray(packed_f32)
    unpacked = unpack_2d_to_vertical(f_2d, strided.shape[:-1], -1, layout)
    assert unpacked.flags.c_contiguous
    np.testing.assert_array_equal(unpacked, strided.astype(np.float32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.bool_])
def test_stitch_slab_into_leading_and_middle(dtype: type[np.generic]) -> None:
    rng = np.random.default_rng(123)
    dst_full = np.zeros((16, 20, 11), dtype=dtype)
    ref = np.zeros((16, 20, 11), dtype=dtype)

    if dtype is np.bool_:
        slab1 = rng.integers(0, 2, size=(6, 20, 11)) == 1
        slab2 = rng.integers(0, 2, size=(16, 7, 11)) == 1
    elif dtype is np.int32:
        slab1 = rng.integers(-50, 50, size=(6, 20, 11), dtype=np.int32)
        slab2 = rng.integers(-50, 50, size=(16, 7, 11), dtype=np.int32)
    else:
        slab1 = rng.standard_normal((6, 20, 11)).astype(dtype)
        slab2 = rng.standard_normal((16, 7, 11)).astype(dtype)

    with scoped_threads(4):
        stitch_slab_into(dst_full, slab1, [4, 0, 0])
    ref[4:10, :, :] = slab1
    np.testing.assert_array_equal(dst_full, ref)

    with scoped_threads(4):
        stitch_slab_into(dst_full, slab2, [0, 5, 0])
    ref[:, 5:12, :] = slab2
    np.testing.assert_array_equal(dst_full, ref)


def test_pbl_height_and_cloud_cover_axis_and_stream_parity() -> None:
    rng = np.random.default_rng(99)
    nlat, nlon, nlev = 16, 24, 31
    u = rng.standard_normal((nlat, nlon, nlev)).astype(np.float32) * 5.0
    v = rng.standard_normal((nlat, nlon, nlev)).astype(np.float32) * 5.0
    t = np.linspace(220.0, 295.0, nlev, dtype=np.float32)[None, None, :] + rng.uniform(
        -1.0, 1.0, size=(nlat, nlon, nlev)
    ).astype(np.float32)
    q = np.full((nlat, nlon, nlev), 0.005, dtype=np.float32)
    geom = np.linspace(15000.0, 100.0, nlev, dtype=np.float32)[None, None, :] * 9.80665
    geom = np.broadcast_to(geom, (nlat, nlon, nlev)).copy()

    blh_auto = diagnose_pbl_height(
        u, v, t, q, geom, axis=-1, auto_stream=True, num_threads=2
    )
    blh_mono = diagnose_pbl_height(
        u, v, t, q, geom, axis=-1, auto_stream=False, num_threads=2
    )
    blh_ax0 = diagnose_pbl_height(
        np.ascontiguousarray(np.moveaxis(u, -1, 0)),
        np.ascontiguousarray(np.moveaxis(v, -1, 0)),
        np.ascontiguousarray(np.moveaxis(t, -1, 0)),
        np.ascontiguousarray(np.moveaxis(q, -1, 0)),
        np.ascontiguousarray(np.moveaxis(geom, -1, 0)),
        axis=0,
        auto_stream=False,
        num_threads=2,
    )
    np.testing.assert_allclose(blh_auto, blh_mono, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(blh_auto, blh_ax0, rtol=1e-6, atol=1e-6)

    p_half = np.linspace(1000.0, 101325.0, nlev + 1, dtype=np.float32)[None, None, :]
    p_half = np.broadcast_to(p_half, (nlat, nlon, nlev + 1)).copy()
    cc = rng.uniform(0.0, 1.0, size=(nlat, nlon, nlev)).astype(np.float32)
    cc_auto = diagnose_cloud_cover(p_half, cc, axis=-1, auto_stream=True, num_threads=2)
    cc_mono = diagnose_cloud_cover(
        p_half, cc, axis=-1, auto_stream=False, num_threads=2
    )
    for k in cc_auto:
        np.testing.assert_allclose(cc_auto[k], cc_mono[k], rtol=1e-6, atol=1e-6)


def test_edge_cases_unaligned_overlap_0d_zerolevel_and_scoped_1t() -> None:
    # 1. Unaligned C-contiguous view (1-byte offset)
    raw = np.zeros(1 + 4 * 60, dtype=np.uint8)
    unaligned = np.ndarray((4, 5, 3), dtype=np.float32, buffer=raw[1:])
    unaligned[:] = np.arange(60, dtype=np.float32).reshape((4, 5, 3))
    assert unaligned.flags.c_contiguous
    packed = pack_vertical_to_2d(unaligned, -1, np.dtype(np.float32), "lev_col")
    assert packed.shape == (3, 20)
    np.testing.assert_array_equal(
        packed, np.moveaxis(unaligned, -1, 0).reshape((3, 20))
    )

    unpacked = unpack_2d_to_vertical(packed, (4, 5), -1, "lev_col")
    np.testing.assert_array_equal(unpacked, unaligned)

    # 2. Overlapping stitch_slab_into rejection
    buf = np.arange(24, dtype=np.float32).reshape((4, 6))
    with pytest.raises(ValueError, match="overlapping"):
        stitch_slab_into(buf, buf[1:3, :], [0, 0])

    # 3. 0-D stitch_slab_into scalar copy & self-overlap rejection
    dst_0d = np.array(0.0, dtype=np.float32)
    src_0d = np.array(3.5, dtype=np.float32)
    stitch_slab_into(dst_0d, src_0d, [])
    assert float(dst_0d) == 3.5
    with pytest.raises(ValueError, match="overlapping"):
        stitch_slab_into(dst_0d, dst_0d, [])

    # 4. (0, 5, 4) zero-level fallback (int64 forces Python fallback)
    zero_i64 = np.empty((0, 5, 4), dtype=np.int64)
    packed_zero = _pack_vertical_2d(zero_i64, 0, np.dtype(np.int64), "lev_col")
    assert packed_zero.shape == (0, 20)

    # 5. int64 -> float32 on 0-size raises ValueError consistently
    with pytest.raises(ValueError, match="unsupported dtype"):
        pack_vertical_to_2d(zero_i64, 0, np.dtype(np.float32), "lev_col")
    with pytest.raises(ValueError, match="unsupported dtype"):
        pack_vertical_to_2d(
            np.empty((5, 0, 4), dtype=np.int64), 1, np.dtype(np.float32), "lev_col"
        )

    # 6. Negative slice starts in _stitch_target_into fall back cleanly
    dst_neg = np.zeros((6, 4), dtype=np.float32)
    src_neg = np.ones((2, 4), dtype=np.float32)
    _stitch_target_into(dst_neg, src_neg, (slice(-2, None), slice(None)))
    np.testing.assert_array_equal(dst_neg[4:, :], src_neg)

    # 7. scoped_threads(1) enforcement
    with scoped_threads(1):
        assert active_rayon_threads() == 1
        big = np.ones((10, 20, 60), dtype=np.float32)
        p1 = pack_vertical_to_2d(big, -1, np.dtype(np.float32), "lev_col")
        u1 = unpack_2d_to_vertical(p1, (10, 20), -1, "lev_col")
        assert u1.shape == big.shape
