"""Parity and layout tests for Rayon-parallel vertical pack/unpack and slab stitching."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import fullpos._column_layout as _column_layout
from fullpos._fullpos_rs import (
    active_rayon_threads,
    pack_vertical_to_2d,
    stitch_slab_into,
    unpack_2d_to_vertical,
)
from fullpos._physics._dispatch import _stitch_target_into
from fullpos._physics.pbl import _pack_vertical_2d
from fullpos._resource_budget import scoped_threads
from fullpos._vertical._lazy_blocks import (
    _flatten_block_vertical,
    _unflatten_block_vertical,
)
from fullpos._vertical._stream_dispatch import (
    flatten_hybrid_columns,
    unflatten_output_columns,
)
from fullpos._vertical.diagnostics import _flatten_hybrid_array
from fullpos.physics import diagnose_cloud_cover, diagnose_pbl_height
from fullpos.vertical import vertical_interpolate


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


@pytest.mark.parametrize("src_dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "dims,shape",
    [
        (("hybrid", "col"), (7, 13)),
        (("col", "hybrid"), (13, 7)),
        (("hybrid", "lat", "lon"), (5, 7, 11)),
        (("lat", "hybrid", "lon"), (7, 5, 11)),
        (("lat", "lon", "hybrid"), (7, 11, 5)),
        (("time", "hybrid", "lat", "lon"), (2, 5, 3, 4)),
        (("time", "lat", "lon", "hybrid"), (2, 3, 4, 5)),
        (("hybrid", "lat", "lon"), (0, 5, 4)),
        (("lat", "hybrid", "lon"), (5, 0, 4)),
    ],
)
def test_vertical_helpers_roundtrip_and_mixed_precision_parity(
    src_dtype: type[np.floating],
    dims: tuple[str, ...],
    shape: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(101)
    nelem = int(np.prod(shape))
    data = rng.standard_normal(nelem).astype(src_dtype).reshape(shape)
    if nelem > 3:
        data.flat[2] = np.nan
    da = xr.DataArray(data, dims=dims)
    h_axis = dims.index("hybrid")
    nlev = shape[h_axis]

    # 1. Same-dtype pack/unpack via flatten_hybrid_columns & unflatten_output_columns
    flat_same = flatten_hybrid_columns(da, "hybrid", dtype=src_dtype)
    assert flat_same.dtype == np.dtype(src_dtype)
    assert flat_same.flags.c_contiguous
    if nelem > 0 and h_axis == len(shape) - 1:
        assert np.shares_memory(data, flat_same)
        assert not flat_same.flags.writeable
    rt_same = unflatten_output_columns(flat_same, da, "hybrid", nlev)
    assert rt_same.flags.c_contiguous
    assert rt_same.shape == shape
    np.testing.assert_array_equal(rt_same, data)

    # 2. Mixed-precision float32 -> float64 pack & float64 unpack
    flat_f64 = flatten_hybrid_columns(da, "hybrid", dtype=np.float64)
    assert flat_f64.dtype == np.float64
    assert flat_f64.flags.c_contiguous
    rt_f64 = unflatten_output_columns(flat_f64, da, "hybrid", nlev)
    assert rt_f64.flags.c_contiguous
    np.testing.assert_allclose(
        rt_f64, data.astype(np.float64), rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # 3. Lazy-block helpers & diagnostics _flatten_hybrid_array
    blk_flat = _flatten_block_vertical(data, h_axis, np.dtype(src_dtype))
    assert blk_flat.flags.c_contiguous
    np.testing.assert_array_equal(blk_flat, flat_same)
    blk_rt = _unflatten_block_vertical(blk_flat, shape, h_axis, nlev)
    assert blk_rt.flags.c_contiguous
    np.testing.assert_array_equal(blk_rt, data)

    diag_flat = _flatten_hybrid_array(data, h_axis, dtype=np.dtype(np.float64))
    assert diag_flat.flags.c_contiguous
    np.testing.assert_array_equal(diag_flat, flat_f64)


def test_vertical_helpers_non_contiguous_and_unsupported_dtype_fallback() -> None:
    rng = np.random.default_rng(202)
    base = rng.standard_normal((12, 10, 8)).astype(np.float64)
    base[2, 4, 6] = np.nan
    strided = base[::2, ::-1, 1::2]
    assert not strided.flags.c_contiguous
    da = xr.DataArray(strided, dims=("hybrid", "lat", "lon"))

    flat = flatten_hybrid_columns(da, "hybrid", dtype=np.float64)
    assert flat.flags.c_contiguous
    rt = unflatten_output_columns(flat, da, "hybrid", strided.shape[0])
    assert rt.flags.c_contiguous
    np.testing.assert_array_equal(rt, strided)

    # Unsupported dtype (int64) falls back cleanly to NumPy
    arr_i64 = rng.integers(-50, 50, size=(5, 4, 3), dtype=np.int64)
    da_i64 = xr.DataArray(arr_i64, dims=("hybrid", "lat", "lon"))
    flat_i64 = flatten_hybrid_columns(da_i64, "hybrid", dtype=np.dtype(np.int64))
    assert flat_i64.dtype == np.int64
    assert flat_i64.flags.c_contiguous
    rt_i64 = unflatten_output_columns(flat_i64, da_i64, "hybrid", 5)
    assert rt_i64.dtype == np.int64
    np.testing.assert_array_equal(rt_i64, arr_i64)


def test_vertical_helpers_delegate_to_native_parallel_transpose_and_stitch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {"pack": 0, "unpack": 0, "stitch": 0}
    real_pack = _column_layout._get_pack_vertical_2d()
    real_unpack = _column_layout._get_unpack_vertical_2d()
    real_stitch = _column_layout._get_stitch_slab_into()

    def counted_pack(*args: object, **kwargs: object) -> np.ndarray:
        counts["pack"] += 1
        return real_pack(*args, **kwargs)

    def counted_unpack(*args: object, **kwargs: object) -> np.ndarray:
        counts["unpack"] += 1
        return real_unpack(*args, **kwargs)

    def counted_stitch(*args: object, **kwargs: object) -> None:
        counts["stitch"] += 1
        real_stitch(*args, **kwargs)

    monkeypatch.setattr(_column_layout, "_get_pack_vertical_2d", lambda: counted_pack)
    monkeypatch.setattr(
        _column_layout, "_get_unpack_vertical_2d", lambda: counted_unpack
    )
    monkeypatch.setattr(_column_layout, "_get_stitch_slab_into", lambda: counted_stitch)

    rng = np.random.default_rng(303)
    nlev, nlat, nlon = 6, 8, 5
    arr = rng.standard_normal((nlev, nlat, nlon)).astype(np.float64)
    da = xr.DataArray(arr, dims=("hybrid", "lat", "lon"))

    # Direct helper delegation checks
    flat_sd = flatten_hybrid_columns(da, "hybrid", dtype=np.float64)
    rt_sd = unflatten_output_columns(flat_sd, da, "hybrid", nlev)
    np.testing.assert_array_equal(rt_sd, arr)

    flat_lb = _flatten_block_vertical(arr, 0, np.dtype(np.float64))
    rt_lb = _unflatten_block_vertical(flat_lb, arr.shape, 0, nlev)
    np.testing.assert_array_equal(rt_lb, arr)

    flat_diag = _flatten_hybrid_array(arr, 0, dtype=np.dtype(np.float64))
    np.testing.assert_array_equal(flat_diag, flat_sd)

    assert counts["pack"] == 3
    assert counts["unpack"] == 2

    # Multi-chunk pressure & model_level interpolation delegation checks (stitch_slab_into)
    ak = np.linspace(0.0, 0.0, nlev + 1, dtype=np.float64)
    bk = np.linspace(0.0, 1.0, nlev + 1, dtype=np.float64)
    ps = xr.DataArray(
        np.full((nlat, nlon), 101325.0, dtype=np.float64), dims=("lat", "lon")
    )
    temp = xr.DataArray(
        np.linspace(220.0, 290.0, nlev, dtype=np.float64)[:, None, None]
        + rng.uniform(-0.5, 0.5, size=(nlev, nlat, nlon)),
        dims=("hybrid", "lat", "lon"),
    )
    target_p = np.array([30000.0, 50000.0, 85000.0], dtype=np.float64)

    res_mono = vertical_interpolate(
        temp,
        target="pressure",
        levels=target_p,
        surface_pressure=ps,
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    counts["stitch"] = 0
    res_chunked = vertical_interpolate(
        temp,
        target="pressure",
        levels=target_p,
        surface_pressure=ps,
        hybrid_coefficients=(ak, bk),
        chunks={"lat": 3},
        auto_stream=False,
    )
    assert counts["stitch"] >= 3
    np.testing.assert_allclose(
        res_chunked.values, res_mono.values, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Multi-chunk coupled APACHE pressure & model_level dataset writebacks
    ds = xr.Dataset(
        {
            "t": temp,
            "q": xr.DataArray(
                np.full((nlev, nlat, nlon), 0.004, dtype=np.float64),
                dims=("hybrid", "lat", "lon"),
            ),
        }
    )
    counts["stitch"] = 0
    ds_p_mono = vertical_interpolate(
        ds,
        target="pressure",
        levels=target_p,
        surface_pressure=ps,
        hybrid_coefficients=(ak, bk),
        auto_stream=False,
    )
    ds_p_chunked = vertical_interpolate(
        ds,
        target="pressure",
        levels=target_p,
        surface_pressure=ps,
        hybrid_coefficients=(ak, bk),
        chunks={"lat": 3},
        auto_stream=False,
    )
    assert counts["stitch"] >= 6
    np.testing.assert_allclose(
        ds_p_chunked["t"].values,
        ds_p_mono["t"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    target_bk = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    target_ak = np.zeros_like(target_bk)
    counts["stitch"] = 0
    ds_ml_mono = vertical_interpolate(
        ds,
        target="model_level",
        surface_pressure=ps,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(target_ak, target_bk),
        auto_stream=False,
    )
    ds_ml_chunked = vertical_interpolate(
        ds,
        target="model_level",
        surface_pressure=ps,
        hybrid_coefficients=(ak, bk),
        target_hybrid_coefficients=(target_ak, target_bk),
        chunks={"lat": 3},
        auto_stream=False,
    )
    assert counts["stitch"] >= 6
    np.testing.assert_allclose(
        ds_ml_chunked["t"].values,
        ds_ml_mono["t"].values,
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )


def test_stitch_target_into_matches_numpy_slice_and_dtype_contracts() -> None:
    """stitch_target_into must match ``dst[target] = src`` for stop bounds, broadcasting, object dtypes, and empty slabs."""
    # 1. Stop shorter than src length raises ValueError without corrupting rows outside stop
    dst_short_stop = np.zeros((4, 4), dtype=np.float64)
    src_two = np.ones((2, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        _column_layout.stitch_target_into(
            dst_short_stop, src_two, (slice(0, 1), slice(None))
        )
    np.testing.assert_array_equal(dst_short_stop, np.zeros((4, 4), dtype=np.float64))

    # 2. Broadcasting unit source axis across wider target slice matches NumPy
    dst_bcast = np.zeros((4, 4), dtype=np.float64)
    ref_bcast = np.zeros((4, 4), dtype=np.float64)
    src_row = np.ones((1, 4), dtype=np.float64)
    _column_layout.stitch_target_into(dst_bcast, src_row, (slice(0, 3), slice(None)))
    ref_bcast[0:3, :] = src_row
    np.testing.assert_array_equal(dst_bcast, ref_bcast)

    # 3. Negative stop bound mismatch raises ValueError without mutating destination
    dst_neg_stop = np.zeros((4, 4), dtype=np.float64)
    src_full = np.ones((4, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        _column_layout.stitch_target_into(
            dst_neg_stop, src_full, (slice(0, -1), slice(None))
        )
    np.testing.assert_array_equal(dst_neg_stop, np.zeros((4, 4), dtype=np.float64))

    # 4. Shorter target tuple matches NumPy leading-axis indexing
    dst_short_tgt = np.zeros((4, 4), dtype=np.float64)
    ref_short_tgt = np.zeros((4, 4), dtype=np.float64)
    _column_layout.stitch_target_into(dst_short_tgt, src_two, (slice(0, 2),))
    ref_short_tgt[0:2] = src_two
    np.testing.assert_array_equal(dst_short_tgt, ref_short_tgt)

    # 5. Object dtype falls back cleanly to NumPy
    dst_obj = np.empty((4, 4), dtype=object)
    dst_obj[:] = None
    ref_obj = dst_obj.copy()
    src_obj = np.full((2, 4), "tag", dtype=object)
    _column_layout.stitch_target_into(dst_obj, src_obj, (slice(0, 2), slice(None)))
    ref_obj[0:2, :] = src_obj
    np.testing.assert_array_equal(dst_obj, ref_obj)

    # 6. Empty slice past array end is a no-op matching NumPy
    dst_empty = np.zeros((4, 4), dtype=np.float64)
    src_empty = np.empty((0, 4), dtype=np.float64)
    _column_layout.stitch_target_into(dst_empty, src_empty, (slice(5, 5), slice(None)))
    np.testing.assert_array_equal(dst_empty, np.zeros((4, 4), dtype=np.float64))

    # 7. Read-only dst and 0-D scalar dst preserve NumPy contracts
    dst_ro = np.zeros((4, 4), dtype=np.float64)
    dst_ro.flags.writeable = False
    with pytest.raises(ValueError):
        _column_layout.stitch_target_into(dst_ro, src_two, (slice(0, 2), slice(None)))

    dst_0d = np.array(0.0, dtype=np.float64)
    _column_layout.stitch_target_into(dst_0d, np.array(4.5, dtype=np.float64), ())
    assert float(dst_0d) == 4.5


@pytest.mark.parametrize("fallback_dtype", [np.int64, np.float16, np.complex128])
def test_pack_unpack_fallback_dtypes_reject_invalid_layout(
    fallback_dtype: type[np.generic],
) -> None:
    """Non-native fallback dtypes must reject invalid layout names identically to native dtypes."""
    dt = np.dtype(fallback_dtype)
    arr = np.zeros((3, 4), dtype=dt)
    arr_2d = np.zeros((4, 3), dtype=dt)

    with pytest.raises(ValueError, match="unsupported column layout"):
        _column_layout.pack_vertical_2d(arr, 0, dt, "bogus")
    with pytest.raises(ValueError, match="unsupported column layout"):
        _column_layout.unpack_vertical_2d(arr_2d, (4,), 0, "bogus")


@pytest.mark.parametrize("n_outer", [1, 2, 4, 32])
@pytest.mark.parametrize("layout", ["col_lev", "lev_col"])
@pytest.mark.parametrize(
    "dtype",
    [np.float64, np.float32, np.int32, np.uint32, np.uint8, np.bool_],
)
def test_multi_outer_parallel_pack_unpack_all_dtypes_parity(
    n_outer: int,
    layout: str,
    dtype: type[np.generic],
) -> None:
    """4D/multi-outer pack and unpack match NumPy bit-for-bit above parallel threshold across all native dtypes."""
    rng = np.random.default_rng(20260417)
    # Keep total >= PAR_WORK_THRESHOLD (16_384) even when n_outer == 1 while staying lightweight
    nlev = 17
    nlat = 32
    nlon = 33 if n_outer == 1 else max(8, 36 // max(1, n_outer // 4))
    shape = (n_outer, nlev, nlat, nlon)
    nelem = int(np.prod(shape))
    if dtype is np.bool_:
        arr = (rng.integers(0, 2, size=nelem) == 1).reshape(shape)
    elif dtype in (np.uint8, np.uint32):
        arr = rng.integers(0, 200, size=nelem, dtype=dtype).reshape(shape)
    elif dtype is np.int32:
        arr = rng.integers(-1000, 1000, size=nelem, dtype=np.int32).reshape(shape)
    else:
        arr = rng.standard_normal(nelem).astype(dtype).reshape(shape)
        arr[0, 1, 2, 3] = np.nan
        arr[-1, -1, 0, -1] = -0.0

    moved = np.moveaxis(arr, 1, 0 if layout == "lev_col" else -1)
    ncol = n_outer * nlat * nlon
    expected_2d = np.ascontiguousarray(moved).reshape(
        (nlev, ncol) if layout == "lev_col" else (ncol, nlev)
    )

    with scoped_threads(4):
        packed = pack_vertical_to_2d(arr, 1, np.dtype(dtype), layout)
        unpacked = unpack_2d_to_vertical(packed, (n_outer, nlat, nlon), 1, layout)

    assert packed.flags.c_contiguous
    assert packed.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(packed, expected_2d)
    assert unpacked.flags.c_contiguous
    assert unpacked.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(unpacked, arr)


@pytest.mark.parametrize("layout", ["col_lev", "lev_col"])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 19, 16, 32),
        (2, 1, 32, 32),
        (2, 19, 1, 1),
        (2, 0, 8, 8),
        (0, 5, 8, 8),
    ],
)
def test_multi_outer_mixed_precision_and_singleton_edges(
    layout: str,
    shape: tuple[int, int, int, int],
) -> None:
    """Verify f64 <-> f32 pack casts, singleton nlev/n_inner, and zero-sized edges for n_outer != 1."""
    rng = np.random.default_rng(20260418)
    n_outer, nlev, nlat, nlon = shape
    nelem = int(np.prod(shape))
    arr_f64 = rng.standard_normal(nelem).astype(np.float64).reshape(shape)
    arr_f32 = arr_f64.astype(np.float32)
    if nelem > 4:
        arr_f64.flat[3] = np.nan
        arr_f32.flat[3] = np.nan

    for src, dst_dt in ((arr_f64, np.float32), (arr_f32, np.float64)):
        moved = np.moveaxis(src, 1, 0 if layout == "lev_col" else -1)
        ncol = n_outer * nlat * nlon
        expected_2d = np.ascontiguousarray(moved, dtype=dst_dt).reshape(
            (nlev, ncol) if layout == "lev_col" else (ncol, nlev)
        )
        with scoped_threads(4):
            packed = pack_vertical_to_2d(src, 1, np.dtype(dst_dt), layout)
            unpacked = unpack_2d_to_vertical(packed, (n_outer, nlat, nlon), 1, layout)
        assert packed.dtype == np.dtype(dst_dt)
        np.testing.assert_array_equal(packed, expected_2d)
        assert unpacked.dtype == np.dtype(dst_dt)
        np.testing.assert_array_equal(unpacked, src.astype(dst_dt))
