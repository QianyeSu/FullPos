"""Bit-exact parity tests for non-C-contiguous FFI array borrowing."""

from __future__ import annotations

import numpy as np
import pytest

import fullpos as fp


def _assert_equal(got: object, ref: object) -> None:
    if isinstance(ref, dict):
        assert isinstance(got, dict)
        assert set(got.keys()) == set(ref.keys())
        for k in ref:
            _assert_equal(got[k], ref[k])
        return
    assert isinstance(got, np.ndarray) and isinstance(ref, np.ndarray)
    assert got.dtype == ref.dtype
    assert got.shape == ref.shape
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_threads", [1, 4])
def test_diagnose_simulated_reflectivity_noncontiguous_parity(
    dtype: np.dtype, num_threads: int
) -> None:
    rng = np.random.default_rng(42)
    nlat, nlon, nlev = 40, 50, 35
    # Build in (nlev, nlat, nlon) then transpose to (nlat, nlon, nlev) -> s1 == 1
    t_base = (250.0 + 40.0 * rng.random((nlev, nlat, nlon))).astype(dtype)
    p_base = np.broadcast_to(
        np.linspace(5000.0, 100000.0, nlev, dtype=dtype)[:, None, None],
        (nlev, nlat, nlon),
    ).copy()

    t_nc = np.transpose(t_base, (1, 2, 0))
    p_nc = np.transpose(p_base, (1, 2, 0))
    assert not t_nc.flags.c_contiguous
    assert not p_nc.flags.c_contiguous

    t_c = np.ascontiguousarray(t_nc)
    p_c = np.ascontiguousarray(p_nc)

    ref = fp.diagnose_simulated_reflectivity(t_c, p_c, num_threads=num_threads)
    got = fp.diagnose_simulated_reflectivity(t_nc, p_nc, num_threads=num_threads)
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k])

    # Broadcast view (zero strides)
    t_bcast = np.broadcast_to(
        np.linspace(230.0, 290.0, nlev, dtype=dtype)[None, None, :],
        (nlat, nlon, nlev),
    )
    assert not t_bcast.flags.c_contiguous
    ref_b = fp.diagnose_simulated_reflectivity(
        np.ascontiguousarray(t_bcast), p_c, num_threads=num_threads
    )
    got_b = fp.diagnose_simulated_reflectivity(t_bcast, p_c, num_threads=num_threads)
    for k in ref_b:
        np.testing.assert_array_equal(got_b[k], ref_b[k])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ocean_vertical_interpolate_layouts_and_edge_cases(dtype: np.dtype) -> None:
    rng = np.random.default_rng(7)
    nlev, nlat, nlon = 30, 48, 52  # 74,880 > PAR_COPY_THRESHOLD (65,536)
    n_dst = 12

    # (nlat, nlon, nlev) transposed from (nlev, nlat, nlon)
    vals_src = rng.normal(10.0, 3.0, size=(nlev, nlat, nlon)).astype(dtype)
    vals_src[0, 1, 2] = np.nan
    vals_nc = np.transpose(vals_src, (1, 2, 0))
    vals_c = np.ascontiguousarray(vals_nc)

    src_z = np.broadcast_to(
        np.linspace(5.0, 5000.0, nlev, dtype=dtype)[None, None, :],
        (nlat, nlon, nlev),
    )
    dst_z = np.broadcast_to(
        np.linspace(20.0, 4500.0, n_dst, dtype=dtype)[None, None, :],
        (nlat, nlon, n_dst),
    )
    assert not vals_nc.flags.c_contiguous
    assert not src_z.flags.c_contiguous

    ref = fp.ocean_vertical_interpolate(
        vals_c,
        source_depth=np.ascontiguousarray(src_z),
        target_depth=np.ascontiguousarray(dst_z),
        chunk_size=None,
        num_threads=4,
    )
    got = fp.ocean_vertical_interpolate(
        vals_nc,
        source_depth=src_z,
        target_depth=dst_z,
        chunk_size=None,
        num_threads=4,
    )
    _assert_equal(got, ref)

    # Negative-strided view
    vals_neg = vals_c[::-1, :, ::-1]
    src_neg = np.ascontiguousarray(src_z)[:, :, ::-1]
    assert not vals_neg.flags.c_contiguous
    ref_neg = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(vals_neg),
        source_depth=np.ascontiguousarray(src_neg),
        target_depth=np.ascontiguousarray(dst_z),
        chunk_size=None,
        num_threads=2,
    )
    got_neg = fp.ocean_vertical_interpolate(
        vals_neg,
        source_depth=src_neg,
        target_depth=dst_z,
        chunk_size=None,
        num_threads=2,
    )
    _assert_equal(got_neg, ref_neg)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nd_shapes_2d_4d_5d_fortran_and_empty(dtype: np.dtype) -> None:
    rng = np.random.default_rng(99)

    # 2D Fortran-contiguous > 65,536 elements
    v2_f = np.asfortranarray(rng.normal(280.0, 5.0, size=(300, 260)).astype(dtype))
    z2_f = np.asfortranarray(
        np.broadcast_to(np.linspace(10.0, 1000.0, 260, dtype=dtype), (300, 260))
    )
    d2 = np.asfortranarray(
        np.broadcast_to(np.linspace(50.0, 900.0, 8, dtype=dtype), (300, 8))
    )
    ref2 = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(v2_f),
        source_depth=np.ascontiguousarray(z2_f),
        target_depth=np.ascontiguousarray(d2),
        chunk_size=None,
        num_threads=4,
    )
    got2 = fp.ocean_vertical_interpolate(
        v2_f, source_depth=z2_f, target_depth=d2, chunk_size=None, num_threads=4
    )
    _assert_equal(got2, ref2)

    # 4D transposed > 65,536 elements
    v4_base = rng.normal(12.0, 2.0, size=(3, 16, 40, 40)).astype(dtype)
    v4_nc = np.transpose(v4_base, (0, 2, 3, 1))
    z4 = np.broadcast_to(
        np.linspace(1.0, 100.0, 16, dtype=dtype)[None, None, None, :],
        v4_nc.shape,
    )
    d4 = np.broadcast_to(
        np.linspace(5.0, 95.0, 5, dtype=dtype)[None, None, None, :],
        (3, 40, 40, 5),
    )
    ref4 = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(v4_nc),
        source_depth=np.ascontiguousarray(z4),
        target_depth=np.ascontiguousarray(d4),
        chunk_size=None,
        num_threads=4,
    )
    got4 = fp.ocean_vertical_interpolate(
        v4_nc, source_depth=z4, target_depth=d4, chunk_size=None, num_threads=4
    )
    _assert_equal(got4, ref4)

    # 5D transposed > 65,536 elements
    v5_base = rng.normal(5.0, 1.0, size=(2, 3, 12, 32, 32)).astype(dtype)
    v5_nc = np.transpose(v5_base, (0, 1, 3, 4, 2))
    z5 = np.broadcast_to(
        np.linspace(1.0, 50.0, 12, dtype=dtype)[None, None, None, None, :],
        v5_nc.shape,
    )
    d5 = np.broadcast_to(
        np.linspace(2.0, 48.0, 4, dtype=dtype)[None, None, None, None, :],
        (2, 3, 32, 32, 4),
    )
    ref5 = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(v5_nc),
        source_depth=np.ascontiguousarray(z5),
        target_depth=np.ascontiguousarray(d5),
        chunk_size=None,
        num_threads=4,
    )
    got5 = fp.ocean_vertical_interpolate(
        v5_nc, source_depth=z5, target_depth=d5, chunk_size=None, num_threads=4
    )
    _assert_equal(got5, ref5)

    # Empty non-C-contiguous array: borrow_nd_c succeeds with empty Vec, then kernel validates non-zero dims
    v_empty = np.empty((0, 10, 5), dtype=dtype).transpose(1, 0, 2)
    z_empty = np.empty((10, 0, 5), dtype=dtype)
    d_empty = np.empty((10, 0, 3), dtype=dtype)
    try:
        fp.ocean_vertical_interpolate(
            v_empty,
            source_depth=z_empty,
            target_depth=d_empty,
            chunk_size=None,
            num_threads=2,
        )
    except ValueError as exc:
        assert "non-zero" in str(exc)
    else:
        raise AssertionError("expected ValueError for empty ocean_vertical_interpolate")


def test_scoped_threads_respected_on_noncontiguous_copy() -> None:
    rng = np.random.default_rng(123)
    t_nc = np.transpose(
        (260.0 + 20.0 * rng.random((20, 40, 90))).astype(np.float32), (1, 2, 0)
    )
    p_c = np.ascontiguousarray(
        np.broadcast_to(
            np.linspace(1000.0, 100000.0, 20, dtype=np.float32)[None, None, :],
            t_nc.shape,
        )
    )
    ref = fp.diagnose_simulated_reflectivity(np.ascontiguousarray(t_nc), p_c)
    with fp.scoped_threads(1):
        got_1t = fp.diagnose_simulated_reflectivity(t_nc, p_c)
    for k in ref:
        np.testing.assert_array_equal(got_1t[k], ref[k])
    with fp.scoped_threads(2):
        got_2t = fp.diagnose_simulated_reflectivity(t_nc, p_c)
    for k in ref:
        np.testing.assert_array_equal(got_2t[k], ref[k])


def test_unaligned_2d_3d_4d_parity() -> None:
    rng = np.random.default_rng(321)

    def _make_unaligned(shape: tuple[int, ...], vals: np.ndarray) -> np.ndarray:
        nbytes = vals.size * 8
        raw = np.zeros(nbytes + 1, dtype=np.uint8)
        view = raw[1 : 1 + nbytes].view(np.float64).reshape(shape)
        assert not view.flags.aligned
        view[...] = vals
        return view

    # 2D unaligned Fortran-ordered
    v2 = _make_unaligned((260, 300), rng.normal(10.0, 2.0, size=(260, 300))).T
    z2 = np.broadcast_to(np.linspace(1.0, 500.0, 260, dtype=np.float64), (300, 260))
    d2 = np.broadcast_to(np.linspace(10.0, 450.0, 6, dtype=np.float64), (300, 6))
    ref2 = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(v2),
        source_depth=np.ascontiguousarray(z2),
        target_depth=np.ascontiguousarray(d2),
        chunk_size=None,
        num_threads=4,
    )
    got2 = fp.ocean_vertical_interpolate(
        v2, source_depth=z2, target_depth=d2, chunk_size=None, num_threads=4
    )
    np.testing.assert_array_equal(got2, ref2)

    # 3D unaligned transposed
    v3 = _make_unaligned((35, 42, 48), rng.normal(10.0, 2.0, size=(35, 42, 48))).transpose(
        1, 2, 0
    )
    z3 = np.broadcast_to(
        np.linspace(1.0, 500.0, 35, dtype=np.float64)[None, None, :], v3.shape
    )
    d3 = np.broadcast_to(
        np.linspace(10.0, 450.0, 5, dtype=np.float64)[None, None, :], (42, 48, 5)
    )
    ref3 = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(v3),
        source_depth=np.ascontiguousarray(z3),
        target_depth=np.ascontiguousarray(d3),
        chunk_size=None,
        num_threads=4,
    )
    got3 = fp.ocean_vertical_interpolate(
        v3, source_depth=z3, target_depth=d3, chunk_size=None, num_threads=4
    )
    np.testing.assert_array_equal(got3, ref3)

    # 4D unaligned transposed
    v4 = _make_unaligned(
        (3, 15, 40, 40), rng.normal(10.0, 2.0, size=(3, 15, 40, 40))
    ).transpose(0, 2, 3, 1)
    z4 = np.broadcast_to(
        np.linspace(1.0, 500.0, 15, dtype=np.float64)[None, None, None, :], v4.shape
    )
    d4 = np.broadcast_to(
        np.linspace(10.0, 450.0, 4, dtype=np.float64)[None, None, None, :],
        (3, 40, 40, 4),
    )
    ref4 = fp.ocean_vertical_interpolate(
        np.ascontiguousarray(v4),
        source_depth=np.ascontiguousarray(z4),
        target_depth=np.ascontiguousarray(d4),
        chunk_size=None,
        num_threads=4,
    )
    got4 = fp.ocean_vertical_interpolate(
        v4, source_depth=z4, target_depth=d4, chunk_size=None, num_threads=4
    )
    np.testing.assert_array_equal(got4, ref4)
