"""FFI soundness regression tests for object-dtype guards, unaligned views,
sub-element structured byte strides, and uncanonical bool byte normalization.

Covers Issues #421 and #424 (item 5).
"""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp
from fullpos import _fullpos_rs as rs


def _make_unaligned(vals: np.ndarray) -> np.ndarray:
    """Create a C-contiguous view whose base pointer is deliberately offset by +1 byte."""
    raw_bytes = np.ascontiguousarray(vals).tobytes()
    buf = np.zeros(len(raw_bytes) + 1, dtype=np.uint8)
    view = buf[1 : 1 + len(raw_bytes)].view(vals.dtype).reshape(vals.shape)
    assert not view.flags.aligned
    view[...] = vals
    return view


def _make_padded_field(vals: np.ndarray, field_name: str = "x") -> np.ndarray:
    """Create a structured-array field view with non-multiple byte stride (itemsize + 1)."""
    dt = np.dtype([(field_name, vals.dtype), ("pad", np.uint8)])
    buf = np.zeros(vals.shape, dtype=dt)
    buf[field_name] = vals
    view = buf[field_name]
    assert view.dtype == vals.dtype
    assert view.shape == vals.shape
    return view


# ---------------------------------------------------------------------------
# 1. stitch_slab_into object-dtype guard
# ---------------------------------------------------------------------------


def test_stitch_slab_into_rejects_object_and_structured_object_dtypes() -> None:
    dst_obj = np.empty((4,), dtype=object)
    src_obj = np.array([object(), object()], dtype=object)
    with pytest.raises(ValueError, match="object"):
        rs.stitch_slab_into(dst_obj, src_obj, [0])

    struct_obj_dt = np.dtype([("x", object), ("y", np.float64)])
    dst_struct_obj = np.empty((3,), dtype=struct_obj_dt)
    src_struct_obj = np.empty((2,), dtype=struct_obj_dt)
    src_struct_obj["x"] = [object(), object()]
    src_struct_obj["y"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="object"):
        rs.stitch_slab_into(dst_struct_obj, src_struct_obj, [1])

    # Pure POD structured dtype without object fields remains supported.
    pod_dt = np.dtype([("x", np.float64), ("pad", np.uint8)])
    dst_pod = np.zeros((2, 4), dtype=pod_dt)
    src_pod = np.zeros((1, 2), dtype=pod_dt)
    src_pod["x"] = [[3.5, 4.5]]
    src_pod["pad"] = [[7, 9]]
    rs.stitch_slab_into(dst_pod, src_pod, [1, 1])
    np.testing.assert_array_equal(dst_pod["x"][1, 1:3], [3.5, 4.5])
    np.testing.assert_array_equal(dst_pod["pad"][1, 1:3], [7, 9])


# ---------------------------------------------------------------------------
# 2. Sub-element structured byte strides (9,) / (-9,) / (5,) / (-5,)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_structured_sub_element_byte_strides_ocean_interp_parity(
    dtype: np.dtype,
) -> None:
    rng = np.random.default_rng(2026)
    n_outer, nlev, n_inner = 3, 6, 5
    vals = (10.0 + rng.normal(0.0, 2.0, size=(n_outer, nlev, n_inner))).astype(dtype)
    src_z = np.broadcast_to(
        np.linspace(5.0, 1000.0, nlev, dtype=dtype)[None, :, None],
        (n_outer, nlev, n_inner),
    ).copy()
    dst_z = np.linspace(50.0, 800.0, 4, dtype=dtype)

    vals_padded = _make_padded_field(vals)
    src_z_padded = _make_padded_field(src_z)
    dst_z_padded = _make_padded_field(dst_z)

    expected_stride = np.dtype(dtype).itemsize + 1
    assert dst_z_padded.strides == (expected_stride,)
    assert vals_padded.strides[-1] == expected_stride

    ref = fp.ocean_vertical_interpolate(
        vals,
        source_depth=src_z,
        target_depth=dst_z,
        axis=1,
        chunk_size=None,
    )
    got = fp.ocean_vertical_interpolate(
        vals_padded,
        source_depth=src_z_padded,
        target_depth=dst_z_padded,
        axis=1,
        chunk_size=None,
    )
    np.testing.assert_array_equal(got, ref)

    # Negative sub-element stride (-9,) / (-5,)
    vals_rev = vals_padded[:, :, ::-1]
    src_z_rev = src_z_padded[:, :, ::-1]
    assert vals_rev.strides[-1] == -expected_stride
    ref_rev = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(vals_rev),
        source_depth=np.ascontiguousarray(src_z_rev),
        target_depth=dst_z_padded[::-1],
        axis=1,
        chunk_size=None,
    )
    got_rev = fp.ocean_vertical_interpolate(
        vals_rev,
        source_depth=src_z_rev,
        target_depth=dst_z_padded[::-1],
        axis=1,
        chunk_size=None,
    )
    np.testing.assert_array_equal(got_rev, ref_rev)

    # Single-element length-1 axis with structured stride must also match
    single_v = _make_padded_field(np.array([[12.0, 14.0, 16.0]], dtype=dtype))
    single_sz = _make_padded_field(np.array([[10.0, 20.0, 30.0]], dtype=dtype))
    single_dz = _make_padded_field(np.array([15.0], dtype=dtype))
    ref_single = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(single_v),
        source_depth=np.ascontiguousarray(single_sz),
        target_depth=np.ascontiguousarray(single_dz),
        axis=1,
        chunk_size=None,
    )
    got_single = fp.ocean_vertical_interpolate(
        single_v,
        source_depth=single_sz,
        target_depth=single_dz,
        axis=1,
        chunk_size=None,
    )
    np.testing.assert_array_equal(got_single, ref_single)


# ---------------------------------------------------------------------------
# 3. vertical_io bound extraction (0D / 1D / 2D unaligned & sub-element stride)
# ---------------------------------------------------------------------------


def test_column_integral_bound_unaligned_and_sub_element_strides() -> None:
    n_outer, nlev, n_inner = 2, 4, 3
    ncol = n_outer * n_inner
    vals_3d = np.arange(1, n_outer * nlev * n_inner + 1, dtype=np.float64).reshape(
        n_outer, nlev, n_inner
    )
    p_half_3d = np.broadcast_to(
        np.linspace(10000.0, 100000.0, nlev + 1, dtype=np.float64)[None, :, None],
        (n_outer, nlev + 1, n_inner),
    ).copy()
    vals_2d = np.moveaxis(vals_3d, 1, -1).reshape(ncol, nlev)
    p_half_2d = np.moveaxis(p_half_3d, 1, -1).reshape(ncol, nlev + 1)

    p_top_0d = np.array(25000.0, dtype=np.float64)
    p_top_0d_unaligned = _make_unaligned(p_top_0d)
    p_bot_1d = np.linspace(85000.0, 95000.0, ncol, dtype=np.float64)
    p_bot_1d_unaligned = _make_unaligned(p_bot_1d)
    p_bot_1d_padded = _make_padded_field(p_bot_1d)
    p_bot_1d_rev = _make_padded_field(p_bot_1d)[::-1]

    ref_2d = rs.column_integral(
        vals_2d,
        p_half=p_half_2d,
        p_top=p_top_0d,
        p_bottom=p_bot_1d,
    )
    got_unaligned = rs.column_integral(
        vals_2d,
        p_half=p_half_2d,
        p_top=p_top_0d_unaligned,
        p_bottom=p_bot_1d_unaligned,
    )
    got_padded = rs.column_integral(
        vals_2d,
        p_half=p_half_2d,
        p_top=p_top_0d_unaligned,
        p_bottom=p_bot_1d_padded,
    )
    np.testing.assert_array_equal(got_unaligned, ref_2d)
    np.testing.assert_array_equal(got_padded, ref_2d)

    ref_rev = rs.column_integral(
        vals_2d,
        p_half=p_half_2d,
        p_top=p_top_0d,
        p_bottom=np.ascontiguousarray(p_bot_1d_rev),
    )
    got_rev = rs.column_integral(
        vals_2d,
        p_half=p_half_2d,
        p_top=p_top_0d_unaligned,
        p_bottom=p_bot_1d_rev,
    )
    np.testing.assert_array_equal(got_rev, ref_rev)

    # 2D bound on 3D values: unaligned C-contiguous and structured-stride 2D
    p_top_2d = np.full((n_outer, n_inner), 22000.0, dtype=np.float64)
    p_bot_2d = np.linspace(80000.0, 96000.0, ncol, dtype=np.float64).reshape(
        n_outer, n_inner
    )
    ref_3d = rs.column_integral(
        vals_3d,
        p_half=p_half_3d,
        p_top=p_top_2d,
        p_bottom=p_bot_2d,
    )
    got_3d = rs.column_integral(
        vals_3d,
        p_half=p_half_3d,
        p_top=_make_unaligned(p_top_2d),
        p_bottom=_make_padded_field(p_bot_2d),
    )
    np.testing.assert_array_equal(got_3d, ref_3d)


# ---------------------------------------------------------------------------
# 4. streaming.rs extractors with unaligned & sub-element structured strides
# ---------------------------------------------------------------------------


def test_streaming_accumulators_unaligned_and_sub_element_strides() -> None:
    # 4a. StreamingOceanVerticalAccumulator (1D/2D/3D coords & chunks)
    n_outer, nlev, n_inner = 2, 5, 3
    ncol = n_outer * n_inner
    src_z_3d = np.broadcast_to(
        np.linspace(10.0, 500.0, nlev, dtype=np.float64)[None, :, None],
        (n_outer, nlev, n_inner),
    ).copy()
    vals_3d = np.arange(1, n_outer * nlev * n_inner + 1, dtype=np.float64).reshape(
        n_outer, nlev, n_inner
    )
    dst_z_1d = np.array([50.0, 200.0, 400.0], dtype=np.float64)
    bottom_1d = np.full((ncol,), 450.0, dtype=np.float64)

    acc_ref = rs.StreamingOceanVerticalAccumulator.create(
        "depth",
        ncol=ncol,
        nlev=nlev,
        dst_coords=dst_z_1d,
        bottom_depth=bottom_1d,
    )
    acc_ref.update(0, 3, vals_3d[:, :3, :], src_z_3d[:, :3, :])
    acc_ref.update(3, 5, vals_3d[:, 3:, :], src_z_3d[:, 3:, :])
    ref_out = acc_ref.finalize(consume=True)

    acc_got = rs.StreamingOceanVerticalAccumulator.create(
        "depth",
        ncol=ncol,
        nlev=nlev,
        dst_coords=_make_padded_field(dst_z_1d),
        bottom_depth=_make_unaligned(bottom_1d),
    )
    acc_got.update(
        0,
        3,
        _make_padded_field(vals_3d[:, :3, :]),
        _make_unaligned(src_z_3d[:, :3, :]),
    )
    acc_got.update(
        3,
        5,
        _make_unaligned(vals_3d[:, 3:, :]),
        _make_padded_field(src_z_3d[:, 3:, :]),
    )
    got_out = acc_got.finalize(consume=True)
    np.testing.assert_array_equal(got_out, ref_out)

    # 2D streaming chunks & 2D dst_coords with unaligned + padded strides
    vals_2d = np.moveaxis(vals_3d, 1, -1).reshape(ncol, nlev)
    src_z_2d = np.moveaxis(src_z_3d, 1, -1).reshape(ncol, nlev)
    dst_z_2d = np.broadcast_to(dst_z_1d[None, :], (ncol, len(dst_z_1d))).copy()

    acc2_ref = rs.StreamingOceanVerticalAccumulator.create(
        "depth",
        ncol=ncol,
        nlev=nlev,
        dst_coords=dst_z_2d,
        bottom_depth=bottom_1d,
    )
    acc2_ref.update(0, nlev, vals_2d, src_z_2d)
    ref2_out = acc2_ref.finalize(consume=True)

    acc2_got = rs.StreamingOceanVerticalAccumulator.create(
        "depth",
        ncol=ncol,
        nlev=nlev,
        dst_coords=_make_padded_field(dst_z_2d),
        bottom_depth=_make_padded_field(bottom_1d),
    )
    acc2_got.update(0, nlev, _make_unaligned(vals_2d), _make_padded_field(src_z_2d))
    got2_out = acc2_got.finalize(consume=True)
    np.testing.assert_array_equal(got2_out, ref2_out)

    # 4b. StreamingVerticalInterpAccumulator.hybrid (ak, bk, ps, target_pressures)
    ak = np.array([0.0, 5000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    ps = np.linspace(98000.0, 101000.0, ncol, dtype=np.float64)
    p_tgt = np.array([30000.0, 70000.0, 90000.0], dtype=np.float64)
    t_chunk = np.linspace(210.0, 290.0, ncol * 3, dtype=np.float64).reshape(ncol, 3)

    hyb_ref = rs.StreamingVerticalInterpAccumulator.hybrid("ppq", ak, bk, ps, p_tgt)
    hyb_ref.update(0, 3, t_chunk)
    ref_hyb = hyb_ref.finalize(consume=True)

    hyb_got = rs.StreamingVerticalInterpAccumulator.hybrid(
        "ppq",
        _make_padded_field(ak),
        _make_unaligned(bk),
        _make_padded_field(ps),
        _make_unaligned(p_tgt),
    )
    hyb_got.update(0, 3, _make_padded_field(t_chunk))
    got_hyb = hyb_got.finalize(consume=True)
    np.testing.assert_array_equal(got_hyb, ref_hyb)


# ---------------------------------------------------------------------------
# 5. ffi.rs borrow_nonneg_usize_1d & extract_grid_spec
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("int_dtype", [np.int32, np.int64, np.uint64])
def test_nonneg_usize_1d_and_grid_spec_unaligned_and_sub_element_strides(
    int_dtype: np.dtype,
) -> None:
    # 5a. borrow_nonneg_usize_1d via gather_indexed_1d
    values = np.arange(20, dtype=np.float64).reshape(2, 10)
    indices = np.array([0, 3, 7, 2, 9], dtype=int_dtype)
    ref_idx = rs.gather_indexed_1d(values, 10, indices)
    got_unaligned = rs.gather_indexed_1d(values, 10, _make_unaligned(indices))
    got_padded = rs.gather_indexed_1d(values, 10, _make_padded_field(indices))
    got_rev = rs.gather_indexed_1d(values, 10, _make_padded_field(indices)[::-1])
    np.testing.assert_array_equal(got_unaligned, ref_idx)
    np.testing.assert_array_equal(got_padded, ref_idx)
    np.testing.assert_array_equal(got_rev, ref_idx[:, ::-1])

    # 5b. extract_grid_spec via rs.fit & borrow_nonneg_usize_1d via crop_reduced_gaussian
    pl = np.array([4, 8, 8, 4], dtype=int_dtype)
    ring_lats = np.array([60.0, 20.0, -20.0, -60.0], dtype=np.float64)
    rg_vals = np.arange(int(pl.sum()), dtype=np.float64)
    ref_crop = rs.crop_reduced_gaussian(rg_vals, ring_lats, pl, 70.0, 0.0, -70.0, 180.0)
    for pl_view in (_make_unaligned(pl), _make_padded_field(pl)):
        got_crop = rs.crop_reduced_gaussian(
            rg_vals, ring_lats, pl_view, 70.0, 0.0, -70.0, 180.0
        )
        np.testing.assert_array_equal(got_crop[0], ref_crop[0])
        np.testing.assert_array_equal(got_crop[1], ref_crop[1])

    spec_pl = np.full(8, 16, dtype=int_dtype)
    spec_vals = np.sin(np.linspace(0.0, np.pi, int(spec_pl.sum()), dtype=np.float64))
    ref_fit = rs.fit(spec_vals, spec_pl, 3)
    np.testing.assert_array_equal(
        rs.fit(spec_vals, _make_unaligned(spec_pl), 3), ref_fit
    )
    np.testing.assert_array_equal(
        rs.fit(spec_vals, _make_padded_field(spec_pl), 3), ref_fit
    )


# ---------------------------------------------------------------------------
# 6. horizontal.rs borrow_index_1d / borrow_index_2d_cols
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("idx_dtype", [np.uint32, np.int32, np.int64])
def test_horizontal_fe_index_unaligned_and_sub_element_strides(
    idx_dtype: np.dtype,
) -> None:
    # Simple 2-triangle square mesh on [0, 1] rad x [0, 1] rad
    src_lats = np.deg2rad([0.0, 0.0, 10.0, 10.0]).astype(np.float64)
    src_lons = np.deg2rad([0.0, 10.0, 10.0, 0.0]).astype(np.float64)
    tgt_lats = np.deg2rad([2.5, 7.5]).astype(np.float64)
    tgt_lons = np.deg2rad([2.5, 7.5]).astype(np.float64)
    vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=idx_dtype)
    ref_tri = rs.fe_interpolate_batch(
        vals, src_lats, src_lons, tgt_lats, tgt_lons, triangles=tris
    )
    got_tri_unaligned = rs.fe_interpolate_batch(
        vals,
        src_lats,
        src_lons,
        tgt_lats,
        tgt_lons,
        triangles=_make_unaligned(tris),
    )
    got_tri_padded = rs.fe_interpolate_batch(
        vals,
        src_lats,
        src_lons,
        tgt_lats,
        tgt_lons,
        triangles=_make_padded_field(tris),
    )
    np.testing.assert_array_equal(got_tri_unaligned, ref_tri)
    np.testing.assert_array_equal(got_tri_padded, ref_tri)

    # CSR cell_offsets / cell_vertices (borrow_index_1d)
    offsets = np.array([0, 3, 6], dtype=idx_dtype)
    vertices = np.array([0, 1, 2, 0, 2, 3], dtype=idx_dtype)
    ref_csr = rs.fe_interpolate_batch(
        vals,
        src_lats,
        src_lons,
        tgt_lats,
        tgt_lons,
        cell_offsets=offsets,
        cell_vertices=vertices,
    )
    got_csr_unaligned = rs.fe_interpolate_batch(
        vals,
        src_lats,
        src_lons,
        tgt_lats,
        tgt_lons,
        cell_offsets=_make_unaligned(offsets),
        cell_vertices=_make_unaligned(vertices),
    )
    got_csr_padded = rs.fe_interpolate_batch(
        vals,
        src_lats,
        src_lons,
        tgt_lats,
        tgt_lons,
        cell_offsets=_make_padded_field(offsets),
        cell_vertices=_make_padded_field(vertices),
    )
    np.testing.assert_array_equal(got_csr_unaligned, ref_csr)
    np.testing.assert_array_equal(got_csr_padded, ref_csr)


# ---------------------------------------------------------------------------
# 7. area.rs gather_2d_bbox uncanonical bool mask & negative strides
# ---------------------------------------------------------------------------


def test_gather_2d_bbox_uncanonical_and_strided_bool_mask() -> None:
    vals = np.arange(1, 13, dtype=np.float64).reshape(3, 4)
    raw_bytes = np.array([2, 0, 255, 0, 3, 0], dtype=np.uint8)
    raw_mask = raw_bytes.view(np.bool_)
    canonical_mask = np.ascontiguousarray(raw_mask != 0)

    ref = rs.gather_2d_bbox(
        vals,
        ny=3,
        nx=4,
        row_start=0,
        row_end=2,
        col_runs=[(1, 3)],
        inside_mask=canonical_mask,
        mask_outside=True,
    )
    got = rs.gather_2d_bbox(
        vals,
        ny=3,
        nx=4,
        row_start=0,
        row_end=2,
        col_runs=[(1, 3)],
        inside_mask=raw_mask,
        mask_outside=True,
    )
    np.testing.assert_array_equal(got, ref)

    rev_raw = raw_mask[::-1]
    ref_rev = rs.gather_2d_bbox(
        vals,
        ny=3,
        nx=4,
        row_start=0,
        row_end=2,
        col_runs=[(1, 3)],
        inside_mask=np.ascontiguousarray(rev_raw != 0),
        mask_outside=True,
    )
    got_rev = rs.gather_2d_bbox(
        vals,
        ny=3,
        nx=4,
        row_start=0,
        row_end=2,
        col_runs=[(1, 3)],
        inside_mask=rev_raw,
        mask_outside=True,
    )
    np.testing.assert_array_equal(got_rev, ref_rev)


# ---------------------------------------------------------------------------
# 8. Zero-size shape overflow guards & uint64 CSR row_ptr validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape_2d,spatial_shape,v_axis,layout,dtype",
    [
        ((2, 0), [0, 10**9, 10**9], 1, "lev_col", np.float64),
        ((3, 0), [0, 10**9, 10**9], 1, "lev_col", np.float32),
        ((2, 0), [0, 10**9, 10**9], 0, "lev_col", np.float64),
        ((0, 2), [0, 10**9, 10**9], 1, "col_lev", np.float64),
        ((0, 2), [0, 10**9, 10**9], 3, "col_lev", np.float64),
        ((2, 0), [0, 10**10, 10**10], 1, "lev_col", np.float32),
        ((2, 0), [10**10, 10**10, 0], 0, "lev_col", np.float32),
    ],
)
def test_unpack_2d_to_vertical_zero_size_overflow_raises_value_error(
    shape_2d: tuple[int, int],
    spatial_shape: list[int],
    v_axis: int,
    layout: str,
    dtype: type[np.generic],
) -> None:
    arr_2d = np.empty(shape_2d, dtype=dtype)
    with pytest.raises(ValueError):
        rs.unpack_2d_to_vertical(arr_2d, spatial_shape, v_axis, layout)


def test_pack_vertical_to_2d_zero_size_overflow_raises_value_error() -> None:
    huge_f32_bcast = np.broadcast_to(
        np.empty((2, 0, 1, 1), dtype=np.float32),
        (2, 0, 10**9, 10**9),
    )
    # When the zero dimension is folded into ncol, the 2D shape is (2, 0), which is valid.
    packed_ok = rs.pack_vertical_to_2d(
        huge_f32_bcast, 0, np.dtype(np.float64), "lev_col"
    )
    assert packed_ok.shape == (2, 0)
    assert packed_ok.dtype == np.float64

    # When v_axis=1 puts the zero on nlev, ncol=2e18 overflows isize::MAX bytes in float64.
    with pytest.raises(ValueError):
        rs.pack_vertical_to_2d(huge_f32_bcast, 1, np.dtype(np.float64), "lev_col")

    # Small valid zero-size unpack still works
    ok_2d = np.empty((2, 0), dtype=np.float64)
    out_ok = rs.unpack_2d_to_vertical(ok_2d, [0, 5, 4], 1, "lev_col")
    assert out_ok.shape == (0, 2, 5, 4)
    assert out_ok.dtype == np.float64


def test_csr_row_ptr_uint64_rejects_floats_bools_and_negative_ints() -> None:
    vals = np.array([10.0, 20.0], dtype=np.float64)
    u_vals = np.array([1.0, 2.0], dtype=np.float64)
    v_vals = np.array([0.5, -0.5], dtype=np.float64)
    col_idx = np.array([0], dtype=np.uint32)
    weights = np.array([1.0], dtype=np.float64)
    slat = np.array([0.0, 0.1], dtype=np.float64)
    slon = np.array([0.0, 0.1], dtype=np.float64)
    tlat = np.array([0.05], dtype=np.float64)
    tlon = np.array([0.05], dtype=np.float64)

    bad_float = np.array([0.0, 1.9], dtype=np.float64)
    bad_float_empty = np.array([], dtype=np.float64)
    bad_bool = np.array([False, True], dtype=np.bool_)
    bad_bool_empty = np.array([], dtype=np.bool_)
    bad_neg = np.array([0, -1], dtype=np.int64)
    col_idx_2 = np.array([0, 1], dtype=np.uint32)
    weights_2 = np.array([0.5, 0.5], dtype=np.float64)

    for bad_type_rp in (bad_float, bad_float_empty, bad_bool, bad_bool_empty):
        with pytest.raises(TypeError):
            rs.csr_apply_batch(vals, bad_type_rp, col_idx, weights, 2, None)
        out_buf = np.empty((1,), dtype=np.float64)
        with pytest.raises(TypeError):
            rs.csr_apply_batch_into(
                vals, bad_type_rp, col_idx, weights, 2, out_buf, None
            )
        with pytest.raises(TypeError):
            rs.apply_weights_csr_vector(
                u_vals, v_vals, bad_type_rp, col_idx, weights, 2, slat, slon, tlat, tlon
            )
        with pytest.raises(TypeError):
            rs.csr_to_coo_1based(bad_type_rp, col_idx, 2)

    with pytest.raises(ValueError):
        rs.csr_apply_batch(vals, bad_neg, col_idx_2, weights_2, 2, None)
    out_buf = np.empty((1,), dtype=np.float64)
    with pytest.raises(ValueError):
        rs.csr_apply_batch_into(vals, bad_neg, col_idx_2, weights_2, 2, out_buf, None)
    with pytest.raises(ValueError):
        rs.apply_weights_csr_vector(
            u_vals, v_vals, bad_neg, col_idx_2, weights_2, 2, slat, slon, tlat, tlon
        )
    with pytest.raises(ValueError):
        rs.csr_to_coo_1based(bad_neg, col_idx_2, 2)

    # Valid uint64 (including non-contiguous & non-native endian) and non-negative int64 work
    rp_noncontig = np.array([0, 99, 1, 99], dtype=np.uint64)[::2]
    rp_be = np.array([0, 1], dtype=">u8")
    rp_i64 = np.array([0, 1], dtype=np.int64)
    for good_rp in (rp_noncontig, rp_be, rp_i64):
        got = rs.csr_apply_batch(vals, good_rp, col_idx, weights, 2, None)
        np.testing.assert_allclose(got, [10.0])

        out_into = np.empty((1,), dtype=np.float64)
        rs.csr_apply_batch_into(vals, good_rp, col_idx, weights, 2, out_into, None)
        np.testing.assert_allclose(out_into, [10.0])

        u_out, v_out = rs.apply_weights_csr_vector(
            u_vals, v_vals, good_rp, col_idx, weights, 2, slat, slon, tlat, tlon
        )
        assert u_out.shape == (1,) and v_out.shape == (1,)

        r1, c1 = rs.csr_to_coo_1based(good_rp, col_idx, 2)
        np.testing.assert_array_equal(r1, [1])
        np.testing.assert_array_equal(c1, [1])
