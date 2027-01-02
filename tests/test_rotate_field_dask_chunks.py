from __future__ import annotations

import numpy as np
import pytest

from fullpos.interpolation.horizontal import rotate_tensor_field, rotate_vector_field


def _reference_vector(
    u: np.ndarray,
    v: np.ndarray,
    cos_a: np.ndarray,
    sin_a: np.ndarray,
    *,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    sgn = -1.0 if inverse else 1.0
    s = sgn * sin_a
    return u * cos_a + v * s, -u * s + v * cos_a


def _reference_tensor(
    t11: np.ndarray,
    t12: np.ndarray,
    t22: np.ndarray,
    cos_a: np.ndarray,
    sin_a: np.ndarray,
    *,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sgn = -1.0 if inverse else 1.0
    s = sgn * sin_a
    c2 = cos_a * cos_a
    s2 = s * s
    cs = cos_a * s
    r11 = c2 * t11 + 2.0 * cs * t12 + s2 * t22
    r12 = (c2 - s2) * t12 + cs * (t22 - t11)
    r22 = s2 * t11 - 2.0 * cs * t12 + c2 * t22
    return r11, r12, r22


@pytest.mark.parametrize("inverse", [False, True])
def test_rotate_full_shape_dask_arrays_preserve_chunks(inverse: bool) -> None:
    da = pytest.importorskip("dask.array")

    rng = np.random.default_rng(101)
    shape = (8, 8, 8)
    chunks = (2, 4, 4)  # 4 * 2 * 2 = 16 partitions
    expected_chunks = ((2, 2, 2, 2), (4, 4), (4, 4))

    u_np = rng.standard_normal(shape)
    v_np = rng.standard_normal(shape)
    t11_np = rng.standard_normal(shape)
    t12_np = rng.standard_normal(shape)
    t22_np = rng.standard_normal(shape)
    ang = rng.uniform(-np.pi, np.pi, size=shape)
    c_np, s_np = np.cos(ang), np.sin(ang)

    u_da = da.from_array(u_np, chunks=chunks)
    v_da = da.from_array(v_np, chunks=chunks)
    c_da = da.from_array(c_np, chunks=(4, 4, 8))
    s_da = da.from_array(s_np, chunks=(4, 8, 4))

    ur, vr = rotate_vector_field(u_da, v_da, c_da, s_da, inverse=inverse)
    assert ur.chunks == expected_chunks
    assert vr.chunks == expected_chunks
    assert ur.npartitions == 16
    assert vr.npartitions == 16

    ur_ref, vr_ref = rotate_vector_field(u_np, v_np, c_np, s_np, inverse=inverse)
    np.testing.assert_allclose(ur.compute(), ur_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vr.compute(), vr_ref, rtol=1e-13, atol=1e-14)

    r11, r12, r22 = rotate_tensor_field(
        da.from_array(t11_np, chunks=chunks),
        da.from_array(t12_np, chunks=chunks),
        da.from_array(t22_np, chunks=chunks),
        c_da,
        s_da,
        inverse=inverse,
    )
    for out in (r11, r12, r22):
        assert out.chunks == expected_chunks
        assert out.npartitions == 16

    t11_ref, t12_ref, t22_ref = rotate_tensor_field(
        t11_np, t12_np, t22_np, c_np, s_np, inverse=inverse
    )
    np.testing.assert_allclose(r11.compute(), t11_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(r12.compute(), t12_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(r22.compute(), t22_ref, rtol=1e-13, atol=1e-14)


def test_rotate_full_shape_xarray_dataarrays_preserve_chunks() -> None:
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    rng = np.random.default_rng(102)
    shape = (8, 8, 8)
    chunks = (2, 4, 4)
    expected_chunks = ((2, 2, 2, 2), (4, 4), (4, 4))
    dims = ("z", "y", "x")
    coords = {"z": np.arange(8), "y": np.arange(8), "x": np.arange(8)}

    u_np = rng.standard_normal(shape)
    v_np = rng.standard_normal(shape)
    t11_np = rng.standard_normal(shape)
    t12_np = rng.standard_normal(shape)
    t22_np = rng.standard_normal(shape)
    ang = rng.uniform(-np.pi, np.pi, size=shape)
    c_np, s_np = np.cos(ang), np.sin(ang)

    u_xr = xr.DataArray(
        da.from_array(u_np, chunks=chunks),
        dims=dims,
        coords=coords,
        name="u",
        attrs={"units": "m s-1"},
    )
    v_xr = xr.DataArray(
        da.from_array(v_np, chunks=chunks),
        dims=dims,
        coords=coords,
        name="v",
        attrs={"units": "m s-1"},
    )
    c_xr = xr.DataArray(da.from_array(c_np, chunks=chunks), dims=dims, coords=coords)
    s_xr = xr.DataArray(da.from_array(s_np, chunks=chunks), dims=dims, coords=coords)

    ur, vr = rotate_vector_field(u_xr, v_xr, c_xr, s_xr)
    assert ur.dims == dims and vr.dims == dims
    assert ur.attrs == {"units": "m s-1"}
    assert ur.chunks == expected_chunks
    assert vr.chunks == expected_chunks
    assert ur.data.npartitions == 16
    assert vr.data.npartitions == 16

    ur_ref, vr_ref = rotate_vector_field(u_np, v_np, c_np, s_np)
    np.testing.assert_allclose(ur.compute().values, ur_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vr.compute().values, vr_ref, rtol=1e-13, atol=1e-14)

    r11, r12, r22 = rotate_tensor_field(
        xr.DataArray(da.from_array(t11_np, chunks=chunks), dims=dims, coords=coords),
        xr.DataArray(da.from_array(t12_np, chunks=chunks), dims=dims, coords=coords),
        xr.DataArray(da.from_array(t22_np, chunks=chunks), dims=dims, coords=coords),
        c_xr,
        s_xr,
    )
    for out in (r11, r12, r22):
        assert out.dims == dims
        assert out.chunks == expected_chunks
        assert out.data.npartitions == 16

    t11_ref, t12_ref, t22_ref = rotate_tensor_field(t11_np, t12_np, t22_np, c_np, s_np)
    np.testing.assert_allclose(r11.compute().values, t11_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(r12.compute().values, t12_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(r22.compute().values, t22_ref, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("factor_is_dask", [True, False])
def test_rotate_same_ndim_broadcastable_factors_preserve_chunks(
    factor_is_dask: bool,
) -> None:
    da = pytest.importorskip("dask.array")

    rng = np.random.default_rng(103)
    shape = (8, 8, 8)
    chunks = (2, 4, 4)
    expected_chunks = ((2, 2, 2, 2), (4, 4), (4, 4))

    u_np = rng.standard_normal(shape)
    v_np = rng.standard_normal(shape)
    t11_np = rng.standard_normal(shape)
    t12_np = rng.standard_normal(shape)
    t22_np = rng.standard_normal(shape)
    ang = rng.uniform(-np.pi, np.pi, size=(8, 1, 1))
    c_np, s_np = np.cos(ang), np.sin(ang)

    c_in = da.from_array(c_np, chunks=(4, 1, 1)) if factor_is_dask else c_np
    s_in = da.from_array(s_np, chunks=(4, 1, 1)) if factor_is_dask else s_np

    ur, vr = rotate_vector_field(
        da.from_array(u_np, chunks=chunks),
        da.from_array(v_np, chunks=chunks),
        c_in,
        s_in,
    )
    assert ur.chunks == expected_chunks
    assert vr.chunks == expected_chunks
    assert ur.npartitions == 16

    ur_ref, vr_ref = _reference_vector(u_np, v_np, c_np, s_np)
    np.testing.assert_allclose(ur.compute(), ur_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vr.compute(), vr_ref, rtol=1e-13, atol=1e-14)

    r11, r12, r22 = rotate_tensor_field(
        da.from_array(t11_np, chunks=chunks),
        da.from_array(t12_np, chunks=chunks),
        da.from_array(t22_np, chunks=chunks),
        c_in,
        s_in,
    )
    for out in (r11, r12, r22):
        assert out.chunks == expected_chunks
        assert out.npartitions == 16

    t11_ref, t12_ref, t22_ref = _reference_tensor(t11_np, t12_np, t22_np, c_np, s_np)
    np.testing.assert_allclose(r11.compute(), t11_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(r12.compute(), t12_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(r22.compute(), t22_ref, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("factor_dim", ["z", "y", "x"])
@pytest.mark.parametrize("factor_is_dask", [True, False])
def test_rotate_1d_named_factors_preserve_chunks(
    factor_dim: str, factor_is_dask: bool
) -> None:
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    rng = np.random.default_rng(104)
    shape = (8, 8, 8)
    chunks = (2, 4, 4)
    expected_chunks = ((2, 2, 2, 2), (4, 4), (4, 4))
    dims = ("z", "y", "x")

    u_np = rng.standard_normal(shape)
    v_np = rng.standard_normal(shape)
    t11_np = rng.standard_normal(shape)
    t12_np = rng.standard_normal(shape)
    t22_np = rng.standard_normal(shape)
    ang_1d = rng.uniform(-np.pi, np.pi, size=(8,))
    c_1d, s_1d = np.cos(ang_1d), np.sin(ang_1d)

    u_xr = xr.DataArray(da.from_array(u_np, chunks=chunks), dims=dims)
    v_xr = xr.DataArray(da.from_array(v_np, chunks=chunks), dims=dims)
    c_xr = xr.DataArray(
        da.from_array(c_1d, chunks=(4,)) if factor_is_dask else c_1d,
        dims=(factor_dim,),
    )
    s_xr = xr.DataArray(
        da.from_array(s_1d, chunks=(4,)) if factor_is_dask else s_1d,
        dims=(factor_dim,),
    )

    ur, vr = rotate_vector_field(u_xr, v_xr, c_xr, s_xr)
    assert ur.chunks == expected_chunks
    assert vr.chunks == expected_chunks
    assert ur.data.npartitions == 16

    ur_ref, vr_ref = rotate_vector_field(
        xr.DataArray(u_np, dims=dims),
        xr.DataArray(v_np, dims=dims),
        xr.DataArray(c_1d, dims=(factor_dim,)),
        xr.DataArray(s_1d, dims=(factor_dim,)),
    )
    np.testing.assert_allclose(
        ur.compute().values, ur_ref.values, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        vr.compute().values, vr_ref.values, rtol=1e-13, atol=1e-14
    )

    r11, r12, r22 = rotate_tensor_field(
        xr.DataArray(da.from_array(t11_np, chunks=chunks), dims=dims),
        xr.DataArray(da.from_array(t12_np, chunks=chunks), dims=dims),
        xr.DataArray(da.from_array(t22_np, chunks=chunks), dims=dims),
        c_xr,
        s_xr,
    )
    for out in (r11, r12, r22):
        assert out.chunks == expected_chunks
        assert out.data.npartitions == 16

    t11_ref, t12_ref, t22_ref = rotate_tensor_field(
        xr.DataArray(t11_np, dims=dims),
        xr.DataArray(t12_np, dims=dims),
        xr.DataArray(t22_np, dims=dims),
        xr.DataArray(c_1d, dims=(factor_dim,)),
        xr.DataArray(s_1d, dims=(factor_dim,)),
    )
    np.testing.assert_allclose(
        r11.compute().values, t11_ref.values, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        r12.compute().values, t12_ref.values, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        r22.compute().values, t22_ref.values, rtol=1e-13, atol=1e-14
    )


def test_rotate_numpy_and_flattened_factors_on_dask_fields_preserve_chunks() -> None:
    da = pytest.importorskip("dask.array")

    rng = np.random.default_rng(105)
    shape = (8, 8, 8)
    chunks = (2, 4, 4)
    expected_chunks = ((2, 2, 2, 2), (4, 4), (4, 4))

    u_np = rng.standard_normal(shape)
    v_np = rng.standard_normal(shape)
    t11_np = rng.standard_normal(shape)
    t12_np = rng.standard_normal(shape)
    t22_np = rng.standard_normal(shape)
    ang = rng.uniform(-np.pi, np.pi, size=(8, 8))
    c_2d, s_2d = np.cos(ang), np.sin(ang)

    ur_ref, vr_ref = rotate_vector_field(u_np, v_np, c_2d, s_2d)
    t11_ref, t12_ref, t22_ref = rotate_tensor_field(t11_np, t12_np, t22_np, c_2d, s_2d)

    u_da = da.from_array(u_np, chunks=chunks)
    v_da = da.from_array(v_np, chunks=chunks)
    t11_da = da.from_array(t11_np, chunks=chunks)
    t12_da = da.from_array(t12_np, chunks=chunks)
    t22_da = da.from_array(t22_np, chunks=chunks)

    factor_cases = [
        (c_2d, s_2d),
        (c_2d.ravel(), s_2d.ravel()),
        (
            da.from_array(c_2d.ravel(), chunks=(20,)),
            da.from_array(s_2d.ravel(), chunks=(20,)),
        ),
        (np.broadcast_to(c_2d, shape).copy(), np.broadcast_to(s_2d, shape).copy()),
    ]
    for c_in, s_in in factor_cases:
        ur, vr = rotate_vector_field(u_da, v_da, c_in, s_in)
        assert ur.chunks == expected_chunks
        assert vr.chunks == expected_chunks
        assert ur.npartitions == 16
        np.testing.assert_allclose(ur.compute(), ur_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(vr.compute(), vr_ref, rtol=1e-13, atol=1e-14)

        r11, r12, r22 = rotate_tensor_field(t11_da, t12_da, t22_da, c_in, s_in)
        for out in (r11, r12, r22):
            assert out.chunks == expected_chunks
            assert out.npartitions == 16
        np.testing.assert_allclose(r11.compute(), t11_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(r12.compute(), t12_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(r22.compute(), t22_ref, rtol=1e-13, atol=1e-14)


def test_rotate_scalar_factors_and_edge_cases_preserve_chunks() -> None:
    da = pytest.importorskip("dask.array")

    rng = np.random.default_rng(106)
    shape = (8, 8, 8)
    chunks = (2, 4, 4)
    expected_chunks = ((2, 2, 2, 2), (4, 4), (4, 4))

    u_np = rng.standard_normal(shape)
    v_np = rng.standard_normal(shape)
    ang = 0.7
    c_scalar = float(np.cos(ang))
    s_scalar = float(np.sin(ang))
    ur_ref, vr_ref = _reference_vector(
        u_np, v_np, np.asarray(c_scalar), np.asarray(s_scalar)
    )

    u_da = da.from_array(u_np, chunks=chunks)
    v_da = da.from_array(v_np, chunks=chunks)

    # 1) 0-d scalar factors (Python float, 0-d Dask, and mixed scalar + array)
    for c_in, s_in in [
        (c_scalar, s_scalar),
        (da.asarray(np.asarray(c_scalar)), da.asarray(np.asarray(s_scalar))),
        (c_scalar, np.full((8, 8), s_scalar)),
        (da.full((8, 8), c_scalar, chunks=(4, 4)), s_scalar),
    ]:
        ur, vr = rotate_vector_field(u_da, v_da, c_in, s_in)
        assert ur.chunks == expected_chunks
        assert vr.chunks == expected_chunks
        assert ur.npartitions == 16
        np.testing.assert_allclose(ur.compute(), ur_ref, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(vr.compute(), vr_ref, rtol=1e-13, atol=1e-14)

    # 2) Empty blocks (zero-length chunk along axis 0) and zero-sized array
    empty_chunks = ((0, 4, 4), (4, 4), (4, 4))
    u_empty_blk = da.from_array(u_np, chunks=empty_chunks)
    v_empty_blk = da.from_array(v_np, chunks=empty_chunks)
    assert u_empty_blk.chunks == empty_chunks
    c_2d = np.full((8, 8), c_scalar)
    s_2d = np.full((8, 8), s_scalar)
    ur_e, vr_e = rotate_vector_field(u_empty_blk, v_empty_blk, c_2d, s_2d)
    assert ur_e.chunks == empty_chunks
    assert vr_e.chunks == empty_chunks
    np.testing.assert_allclose(ur_e.compute(), ur_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vr_e.compute(), vr_ref, rtol=1e-13, atol=1e-14)

    u_zero = da.empty((0, 8, 8), chunks=(0, 4, 4))
    v_zero = da.empty((0, 8, 8), chunks=(0, 4, 4))
    ur_z, vr_z = rotate_vector_field(u_zero, v_zero, c_2d, s_2d)
    assert ur_z.chunks == ((0,), (4, 4), (4, 4))
    assert ur_z.compute().shape == (0, 8, 8)
    assert vr_z.compute().shape == (0, 8, 8)

    # 3) Mismatched input chunk grids align to first component's chunk grid without collapsing
    u_mis = da.from_array(u_np, chunks=(2, 4, 4))
    v_mis = da.from_array(v_np, chunks=(4, 8, 2))
    ur_m, vr_m = rotate_vector_field(u_mis, v_mis, c_2d, s_2d)
    assert ur_m.chunks == expected_chunks
    assert vr_m.chunks == expected_chunks
    assert ur_m.npartitions == 16
    np.testing.assert_allclose(ur_m.compute(), ur_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(vr_m.compute(), vr_ref, rtol=1e-13, atol=1e-14)

    # 4) Mixed float32 / float64 promotes to float64; all-float32 preserves float32
    ur_mix, vr_mix = rotate_vector_field(
        da.from_array(u_np.astype(np.float32), chunks=chunks),
        da.from_array(v_np.astype(np.float64), chunks=chunks),
        c_2d,
        s_2d,
    )
    assert ur_mix.dtype == np.float64 and vr_mix.dtype == np.float64
    assert ur_mix.chunks == expected_chunks
    np.testing.assert_allclose(
        ur_mix.compute(),
        rotate_vector_field(u_np.astype(np.float32), v_np, c_2d, s_2d)[0],
        rtol=1e-13,
        atol=1e-14,
    )

    ur_32, vr_32 = rotate_vector_field(
        da.from_array(u_np.astype(np.float32), chunks=chunks),
        da.from_array(v_np.astype(np.float32), chunks=chunks),
        c_2d.astype(np.float32),
        s_2d.astype(np.float32),
    )
    assert ur_32.dtype == np.float32 and vr_32.dtype == np.float32
    assert ur_32.chunks == expected_chunks
    np.testing.assert_allclose(
        ur_32.compute(),
        rotate_vector_field(
            u_np.astype(np.float32),
            v_np.astype(np.float32),
            c_2d.astype(np.float32),
            s_2d.astype(np.float32),
        )[0],
        rtol=1e-6,
        atol=1e-6,
    )

    # 5) Invalid non-broadcastable factor shape raises ValueError
    with pytest.raises(ValueError, match="not broadcastable"):
        rotate_vector_field(u_da, v_da, np.ones((5,)), np.zeros((5,)))
