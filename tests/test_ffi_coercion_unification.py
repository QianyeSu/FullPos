"""Regression tests for unified FFI coercion across streaming, area, runtime config,
circulation, and nabla native entrypoints.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fullpos import _fullpos_rs as rs
from fullpos.errors import (
    FullposArgumentError,
    FullposDimensionError,
    FullposTypeError,
)


def _make_unaligned(vals: np.ndarray) -> np.ndarray:
    """Create a C-contiguous view whose base pointer is offset by +1 byte."""
    raw_bytes = np.ascontiguousarray(vals).tobytes()
    buf = np.zeros(len(raw_bytes) + 1, dtype=np.uint8)
    view = buf[1 : 1 + len(raw_bytes)].view(vals.dtype).reshape(vals.shape)
    assert not view.flags.aligned
    view[...] = vals
    return view


# ---------------------------------------------------------------------------
# 1. Runtime configuration 0-d integer scalar extraction (ffi.rs)
# ---------------------------------------------------------------------------


def test_runtime_config_accepts_0d_dataarray_and_ndarray_integers() -> None:
    rs.reset_runtime_config()
    try:
        updated = rs.set_runtime_config(
            {
                "vertical_tile_cols": xr.DataArray(64),
                "schmidt_tier3_max_trunc": xr.DataArray(np.uint64(256)),
                "fourier_scratch_bytes": xr.DataArray(np.int64(16 * 1024 * 1024)),
            }
        )
        assert updated["vertical_tile_cols"] == 64
        assert updated["schmidt_tier3_max_trunc"] == 256
        assert updated["fourier_scratch_bytes"] == 16 * 1024 * 1024

        updated_np = rs.set_runtime_config(
            {
                "vertical_tile_cols": np.array(128, dtype=np.int32),
                "schmidt_tier3_max_trunc": np.array(0, dtype=np.int64),
                "fourier_scratch_bytes": np.array(8 * 1024 * 1024, dtype=np.uint64),
            }
        )
        assert updated_np["vertical_tile_cols"] == 128
        assert updated_np["schmidt_tier3_max_trunc"] == 0
        assert updated_np["fourier_scratch_bytes"] == 8 * 1024 * 1024
    finally:
        rs.reset_runtime_config()


@pytest.mark.parametrize(
    "field",
    ["vertical_tile_cols", "schmidt_tier3_max_trunc", "fourier_scratch_bytes"],
)
@pytest.mark.parametrize(
    "bad_val",
    [
        True,
        False,
        np.bool_(True),
        xr.DataArray(True),
        xr.DataArray(64.5),
        xr.DataArray(64.0),
        xr.DataArray([64]),
        np.array([64], dtype=np.int64),
        64.5,
    ],
)
def test_runtime_config_rejects_bool_float_and_1d_array_likes(
    field: str,
    bad_val: object,
) -> None:
    with pytest.raises(FullposTypeError):
        rs.set_runtime_config({field: bad_val})


def test_runtime_config_rejects_out_of_range_0d_dataarray() -> None:
    with pytest.raises(FullposArgumentError):
        rs.set_runtime_config({"vertical_tile_cols": xr.DataArray(0)})
    with pytest.raises(FullposArgumentError):
        rs.set_runtime_config({"vertical_tile_cols": xr.DataArray(-4)})
    with pytest.raises(FullposArgumentError):
        rs.set_runtime_config({"schmidt_tier3_max_trunc": xr.DataArray(-1)})
    with pytest.raises(FullposArgumentError):
        rs.set_runtime_config({"fourier_scratch_bytes": xr.DataArray(-8)})


# ---------------------------------------------------------------------------
# 2. Streaming vertical interpolation & chunk coercion (streaming.rs)
# ---------------------------------------------------------------------------


def _hybrid_column_fixture() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    ak = np.array([0.0, 5000.0, 10000.0, 0.0], dtype=np.float64)
    bk = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    ps = np.array([100000.0, 98000.0, 101000.0, 95000.0], dtype=np.float64)
    target = np.array([20000.0, 50000.0, 85000.0], dtype=np.float64)
    field = np.array(
        [
            [220.0, 250.0, 285.0],
            [218.0, 248.0, 282.0],
            [222.0, 252.0, 288.0],
            [215.0, 245.0, 279.0],
        ],
        dtype=np.float64,
    )
    return ak, bk, ps, target, field


def test_streaming_vertical_interp_hybrid_accepts_f32_lists_and_dataarrays() -> None:
    ak, bk, ps, target, field = _hybrid_column_fixture()

    ref_acc = rs.StreamingVerticalInterpAccumulator.hybrid("ppt", ak, bk, ps, target)
    ref_acc.update(0, 3, field)
    ref = ref_acc.finalize()

    # float32 arrays (aligned C-contiguous fast path for chunks)
    f32_acc = rs.StreamingVerticalInterpAccumulator.hybrid(
        "ppt",
        ak.astype(np.float32),
        bk.astype(np.float32),
        ps.astype(np.float32),
        target.astype(np.float32),
        input_itemsize=4,
    )
    f32_acc.update(0, 3, field.astype(np.float32))
    got_f32 = f32_acc.finalize()
    assert got_f32.dtype == np.float32
    np.testing.assert_allclose(got_f32, ref, rtol=1e-5, atol=1e-4)

    # Python lists for ak, bk, ps, target, and chunk values
    list_acc = rs.StreamingVerticalInterpAccumulator.hybrid(
        "ppt", ak.tolist(), bk.tolist(), ps.tolist(), target.tolist()
    )
    list_acc.update(0, 3, field.tolist())
    got_list = list_acc.finalize()
    assert got_list.dtype == np.float64
    np.testing.assert_allclose(got_list, ref, rtol=1e-12, atol=1e-12)

    # xarray.DataArray inputs preserving float32 dispatch on chunks
    da_acc = rs.StreamingVerticalInterpAccumulator.hybrid(
        "ppt",
        xr.DataArray(ak.astype(np.float32), dims=("half_level",)),
        xr.DataArray(bk.astype(np.float32), dims=("half_level",)),
        xr.DataArray(ps.astype(np.float32), dims=("col",)),
        xr.DataArray(target.astype(np.float32), dims=("plev",)),
        input_itemsize=4,
    )
    da_acc.update(
        0,
        3,
        xr.DataArray(field.astype(np.float32), dims=("col", "level")),
    )
    got_da = da_acc.finalize()
    assert got_da.dtype == np.float32
    np.testing.assert_allclose(got_da, got_f32, rtol=1e-6, atol=1e-6)

    # Non-contiguous strided 3D chunk view (n_outer=2, cl=3, n_inner=2)
    field_3d = field.reshape(2, 2, 3).transpose(0, 2, 1)
    assert not field_3d.flags.c_contiguous
    strided_acc = rs.StreamingVerticalInterpAccumulator.hybrid(
        "ppt", ak, bk, ps, target
    )
    strided_acc.update(0, 3, field_3d)
    got_strided = strided_acc.finalize()
    np.testing.assert_allclose(got_strided, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "bad_target",
    [
        np.array(50000.0, dtype=np.float64),
        np.array(50000.0, dtype=np.float32),
        xr.DataArray(50000.0),
        xr.DataArray(np.float32(50000.0)),
        50000.0,
        50000,
    ],
)
def test_streaming_vertical_interp_rejects_0d_target_with_dimension_error(
    bad_target: object,
) -> None:
    ak, bk, ps, _, _ = _hybrid_column_fixture()
    with pytest.raises(FullposDimensionError):
        rs.StreamingVerticalInterpAccumulator.hybrid("ppt", ak, bk, ps, bad_target)


def test_streaming_vertical_interp_rejects_bool_inputs() -> None:
    ak, bk, ps, target, field = _hybrid_column_fixture()
    with pytest.raises(FullposTypeError):
        rs.StreamingVerticalInterpAccumulator.hybrid(
            "ppt", np.array([True, False, True, False]), bk, ps, target
        )
    with pytest.raises(FullposTypeError):
        rs.StreamingVerticalInterpAccumulator.hybrid(
            "ppt", ak, bk, ps, [True, False, True]
        )

    acc = rs.StreamingVerticalInterpAccumulator.hybrid("ppt", ak, bk, ps, target)
    with pytest.raises(FullposTypeError):
        acc.update(0, 3, np.ones_like(field, dtype=bool))


def test_streaming_conservative_remap_coord_chunk_coercion() -> None:
    ak, bk, ps, _, field = _hybrid_column_fixture()
    ncol, nlev = field.shape
    p_half = ak[None, :] + bk[None, :] * ps[:, None]

    ref_acc = rs.StreamingConservativeRemapAccumulator.pressures_to_hybrid(
        ncol, nlev, ak, bk, ps
    )
    ref_acc.update(0, nlev, field, p_half)
    ref = ref_acc.finalize()

    # float32 xarray.DataArray values + coord chunk
    da_acc = rs.StreamingConservativeRemapAccumulator.pressures_to_hybrid(
        ncol, nlev, ak, bk, ps, input_itemsize=4
    )
    da_acc.update(
        0,
        nlev,
        xr.DataArray(field.astype(np.float32), dims=("col", "level")),
        xr.DataArray(p_half.astype(np.float32), dims=("col", "half_level")),
    )
    got_da = da_acc.finalize()
    np.testing.assert_allclose(got_da, ref, rtol=1e-5, atol=1e-4)

    # Python nested list values + coord chunk
    list_acc = rs.StreamingConservativeRemapAccumulator.pressures_to_hybrid(
        ncol, nlev, ak.tolist(), bk.tolist(), ps.tolist()
    )
    list_acc.update(0, nlev, field.tolist(), p_half.tolist())
    got_list = list_acc.finalize()
    np.testing.assert_allclose(got_list, ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. gather_2d_bbox boolean mask coercion & validation (area.rs)
# ---------------------------------------------------------------------------


def test_gather_2d_bbox_accepts_list_dataarray_and_strided_bool_masks() -> None:
    ny, nx = 3, 4
    vals = np.arange(1, ny * nx + 1, dtype=np.float64).reshape(ny, nx)
    mask_arr = np.array([True, False, True, False, True, True], dtype=bool)

    ref = rs.gather_2d_bbox(vals, ny, nx, 1, 3, [(3, 1), (0, 2)], mask_arr, True)
    expected = np.array([[8.0, np.nan, 6.0], [np.nan, 9.0, 10.0]], dtype=np.float64)
    np.testing.assert_array_equal(ref, expected)

    # Python list[bool]
    got_list = rs.gather_2d_bbox(
        vals, ny, nx, 1, 3, [(3, 1), (0, 2)], mask_arr.tolist(), True
    )
    np.testing.assert_array_equal(got_list, ref)

    # xarray.DataArray bool mask
    got_da = rs.gather_2d_bbox(
        vals, ny, nx, 1, 3, [(3, 1), (0, 2)], xr.DataArray(mask_arr), True
    )
    np.testing.assert_array_equal(got_da, ref)

    # Strided ndarray bool mask
    padded = np.empty(mask_arr.size * 2, dtype=bool)
    padded[0::2] = mask_arr
    padded[1::2] = ~mask_arr
    strided = padded[::2]
    assert not strided.flags.c_contiguous
    got_strided = rs.gather_2d_bbox(vals, ny, nx, 1, 3, [(3, 1), (0, 2)], strided, True)
    np.testing.assert_array_equal(got_strided, ref)

    # mask_outside=False with valid inside_mask leaves output unmasked
    got_unmasked = rs.gather_2d_bbox(
        vals, ny, nx, 1, 3, [(3, 1), (0, 2)], mask_arr.tolist(), False
    )
    np.testing.assert_array_equal(
        got_unmasked, np.array([[8.0, 5.0, 6.0], [12.0, 9.0, 10.0]], dtype=np.float64)
    )


def test_gather_2d_bbox_rejects_invalid_masks_with_domain_errors() -> None:
    ny, nx = 3, 4
    vals = np.arange(1, ny * nx + 1, dtype=np.float64).reshape(ny, nx)

    # Non-binary integer mask -> FullposArgumentError
    with pytest.raises(FullposArgumentError):
        rs.gather_2d_bbox(
            vals, ny, nx, 1, 3, [(3, 1), (0, 2)], [0, 1, 2, 0, 1, 0], True
        )

    # Float mask -> FullposTypeError
    with pytest.raises(FullposTypeError):
        rs.gather_2d_bbox(
            vals,
            ny,
            nx,
            1,
            3,
            [(3, 1), (0, 2)],
            np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float64),
            True,
        )

    # Invalid mask is still validated even when mask_outside=False
    with pytest.raises(FullposTypeError):
        rs.gather_2d_bbox(
            vals,
            ny,
            nx,
            1,
            3,
            [(3, 1), (0, 2)],
            np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float64),
            False,
        )

    # Wrong length -> FullposDimensionError
    with pytest.raises(FullposDimensionError):
        rs.gather_2d_bbox(vals, ny, nx, 1, 3, [(3, 1), (0, 2)], [True, False], True)


# ---------------------------------------------------------------------------
# 4. Unaligned uint32 connectivity views (circulation.rs & nabla.rs)
# ---------------------------------------------------------------------------


def _unstructured_tri_and_quad_meshes() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    # 4 points forming a small spherical patch (2 triangles or 1 quad)
    lats = np.deg2rad(np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64))
    lons = np.deg2rad(np.array([0.0, 10.0, 10.0, 0.0], dtype=np.float64))
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    quads = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    field = np.sin(lats) + 0.5 * np.cos(lons)
    return lats, lons, tris, quads, field


def test_mesh_cell_areas_sr_and_nabla_gradient_unaligned_u32_views() -> None:
    lats, lons, tris, quads, field = _unstructured_tri_and_quad_meshes()
    tris_unaligned = _make_unaligned(tris)
    quads_unaligned = _make_unaligned(quads)

    # Triangles: mesh_cell_areas_sr
    spec_tri_ref = {
        "kind": "unstructured",
        "lats_rad": lats,
        "lons_rad": lons,
        "triangles": tris,
    }
    spec_tri_unaligned = {
        "kind": "unstructured",
        "lats_rad": lats,
        "lons_rad": lons,
        "triangles": tris_unaligned,
    }
    areas_tri_ref = rs.mesh_cell_areas_sr(spec_tri_ref)
    areas_tri_got = rs.mesh_cell_areas_sr(spec_tri_unaligned)
    np.testing.assert_array_equal(areas_tri_got, areas_tri_ref)

    # Quads: mesh_cell_areas_sr
    spec_quad_ref = {
        "kind": "unstructured",
        "lats_rad": lats,
        "lons_rad": lons,
        "quads": quads,
    }
    spec_quad_unaligned = {
        "kind": "unstructured",
        "lats_rad": lats,
        "lons_rad": lons,
        "quads": quads_unaligned,
    }
    areas_quad_ref = rs.mesh_cell_areas_sr(spec_quad_ref)
    areas_quad_got = rs.mesh_cell_areas_sr(spec_quad_unaligned)
    np.testing.assert_array_equal(areas_quad_got, areas_quad_ref)

    # Triangles: nabla_gradient_batch
    gx_tri_ref, gy_tri_ref = rs.nabla_gradient_batch(field, spec_tri_ref)
    gx_tri_got, gy_tri_got = rs.nabla_gradient_batch(field, spec_tri_unaligned)
    np.testing.assert_array_equal(gx_tri_got, gx_tri_ref)
    np.testing.assert_array_equal(gy_tri_got, gy_tri_ref)

    # Quads: nabla_gradient_batch
    gx_quad_ref, gy_quad_ref = rs.nabla_gradient_batch(field, spec_quad_ref)
    gx_quad_got, gy_quad_got = rs.nabla_gradient_batch(field, spec_quad_unaligned)
    np.testing.assert_array_equal(gx_quad_got, gx_quad_ref)
    np.testing.assert_array_equal(gy_quad_got, gy_quad_ref)

    # Invalid column count -> FullposDimensionError
    bad_tris = np.array([[0, 1], [1, 2]], dtype=np.uint32)
    with pytest.raises(FullposDimensionError):
        rs.mesh_cell_areas_sr(
            {
                "kind": "unstructured",
                "lats_rad": lats,
                "lons_rad": lons,
                "triangles": bad_tris,
            }
        )
    with pytest.raises(FullposDimensionError):
        rs.nabla_gradient_batch(
            field,
            {
                "kind": "unstructured",
                "lats_rad": lats,
                "lons_rad": lons,
                "triangles": bad_tris,
            },
        )

    # Boolean connectivity -> FullposTypeError
    with pytest.raises(FullposTypeError):
        rs.nabla_gradient_batch(
            field,
            {
                "kind": "unstructured",
                "lats_rad": lats,
                "lons_rad": lons,
                "triangles": np.ones((2, 3), dtype=bool),
            },
        )
