"""Regression tests for aligned mutable FFI borrows and spectral buffer safety."""

from __future__ import annotations

import numpy as np
import pytest

from fullpos import (
    FullposArgumentError,
    FullposDimensionError,
    _fullpos_rs as rs,
)

_PL = np.array([12, 20, 20, 12], dtype=np.int64)
_TRUNC = 3
_NSPEC2 = (_TRUNC + 1) * (_TRUNC + 2)
_NPOINTS = int(_PL.sum())


def _unaligned_writable(shape: tuple[int, ...], dtype: type[np.floating]) -> np.ndarray:
    dt = np.dtype(dtype)
    count = int(np.prod(shape))
    raw = bytearray(count * dt.itemsize + 1)
    view = np.frombuffer(raw, dtype=dt, count=count, offset=1).reshape(shape)
    assert view.flags.c_contiguous
    assert view.flags.writeable
    assert view.ctypes.data % dt.alignment != 0
    return view


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_synthesis_into_rejects_unaligned_output(dtype: type[np.floating]) -> None:
    coeffs = np.zeros(_NSPEC2, dtype=dtype)
    out = _unaligned_writable((_NPOINTS,), dtype)
    with pytest.raises(FullposArgumentError, match="aligned"):
        rs.synthesis_into(coeffs, _PL, _TRUNC, out)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vordiv_synthesis_into_rejects_unaligned_outputs(
    dtype: type[np.floating],
) -> None:
    vor = np.zeros((2, _NSPEC2), dtype=dtype)
    div = np.zeros((2, _NSPEC2), dtype=dtype)
    ok_u = np.zeros((2, _NPOINTS), dtype=dtype)
    ok_v = np.zeros((2, _NPOINTS), dtype=dtype)
    bad_u = _unaligned_writable((2, _NPOINTS), dtype)
    bad_v = _unaligned_writable((2, _NPOINTS), dtype)
    with pytest.raises(FullposArgumentError, match="aligned"):
        rs.vordiv_synthesis_into(vor, div, _PL, _TRUNC, bad_u, ok_v)
    with pytest.raises(FullposArgumentError, match="aligned"):
        rs.vordiv_synthesis_into(vor, div, _PL, _TRUNC, ok_u, bad_v)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_horizontal_batch_into_rejects_unaligned_output(
    dtype: type[np.floating],
) -> None:
    nloen = np.array([8, 8], dtype=np.int64)
    src_lats = np.array([0.2, -0.2], dtype=np.float64)
    tgt_lats = np.array([0.0, 0.1], dtype=np.float64)
    tgt_lons = np.array([0.0, 0.5], dtype=np.float64)
    vals = np.ones((2, 16), dtype=dtype)
    out = _unaligned_writable((2, 2), dtype)
    with pytest.raises(FullposArgumentError, match="aligned"):
        rs.horizontal_regular_kernel_batch_field_major_into(
            vals, nloen, src_lats, tgt_lats, tgt_lons, out
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_synthesis_into_rejects_rank_and_shape_mismatches(
    dtype: type[np.floating],
) -> None:
    coeffs_1d = np.zeros(_NSPEC2, dtype=dtype)
    coeffs_2d = np.zeros((2, _NSPEC2), dtype=dtype)
    with pytest.raises(FullposDimensionError, match="shape"):
        rs.synthesis_into(coeffs_1d, _PL, _TRUNC, np.zeros((1, _NPOINTS), dtype=dtype))
    with pytest.raises(FullposDimensionError, match="shape"):
        rs.synthesis_into(coeffs_2d, _PL, _TRUNC, np.zeros(2 * _NPOINTS, dtype=dtype))
    with pytest.raises(FullposDimensionError, match="shape"):
        rs.synthesis_into(
            coeffs_2d, _PL, _TRUNC, np.zeros((1, 2, _NPOINTS), dtype=dtype)
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vordiv_synthesis_into_rejects_rank_and_shape_mismatches(
    dtype: type[np.floating],
) -> None:
    vor_1d = np.zeros(_NSPEC2, dtype=dtype)
    div_1d = np.zeros(_NSPEC2, dtype=dtype)
    with pytest.raises(FullposDimensionError, match="shape"):
        rs.vordiv_synthesis_into(
            vor_1d,
            div_1d,
            _PL,
            _TRUNC,
            np.zeros((1, _NPOINTS), dtype=dtype),
            np.zeros((1, _NPOINTS), dtype=dtype),
        )

    vor_2d = np.zeros((2, _NSPEC2), dtype=dtype)
    div_2d = np.zeros((2, _NSPEC2), dtype=dtype)
    ok = np.zeros((2, _NPOINTS), dtype=dtype)
    for bad_shape in ((2 * _NPOINTS,), (1, 2, _NPOINTS), (1, 2 * _NPOINTS)):
        bad = np.zeros(bad_shape, dtype=dtype)
        with pytest.raises(FullposDimensionError, match="shape"):
            rs.vordiv_synthesis_into(vor_2d, div_2d, _PL, _TRUNC, bad, ok)
        with pytest.raises(FullposDimensionError, match="shape"):
            rs.vordiv_synthesis_into(vor_2d, div_2d, _PL, _TRUNC, ok, bad)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_synthesis_and_vordiv_into_reject_overlapping_buffers(
    dtype: type[np.floating],
) -> None:
    backing = np.zeros(3 * _NPOINTS, dtype=dtype)
    coeffs_alias = backing[:_NSPEC2]
    out_alias = backing[4 : 4 + _NPOINTS]
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.synthesis_into(coeffs_alias, _PL, _TRUNC, out_alias)

    vor = backing[:_NSPEC2]
    div = backing[_NSPEC2 : 2 * _NSPEC2]
    u_ok = np.zeros(_NPOINTS, dtype=dtype)
    v_ok = np.zeros(_NPOINTS, dtype=dtype)
    u_ov = backing[:_NPOINTS]
    v_ov = backing[1 : 1 + _NPOINTS]

    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.vordiv_synthesis_into(vor, div, _PL, _TRUNC, u_ov, v_ok)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.vordiv_synthesis_into(vor, div, _PL, _TRUNC, u_ok, v_ov)
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.vordiv_synthesis_into(
            np.zeros(_NSPEC2, dtype=dtype),
            np.zeros(_NSPEC2, dtype=dtype),
            _PL,
            _TRUNC,
            u_ov,
            v_ov,
        )

    # Distinct memoryview objects over a shared bytearray bypass rust-numpy's
    # base-object alias check and must still be rejected by byte-span checks.
    itemsize = np.dtype(dtype).itemsize
    raw = bytearray(3 * _NPOINTS * itemsize)
    mv_in = memoryview(raw)[: _NSPEC2 * itemsize]
    mv_out = memoryview(raw)[4 * itemsize : (4 + _NPOINTS) * itemsize]
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.synthesis_into(
            np.frombuffer(mv_in, dtype=dtype),
            _PL,
            _TRUNC,
            np.frombuffer(mv_out, dtype=dtype),
        )

    mv_u = memoryview(raw)[: _NPOINTS * itemsize]
    mv_v = memoryview(raw)[itemsize : (1 + _NPOINTS) * itemsize]
    with pytest.raises(FullposArgumentError, match="overlap"):
        rs.vordiv_synthesis_into(
            np.zeros(_NSPEC2, dtype=dtype),
            np.zeros(_NSPEC2, dtype=dtype),
            _PL,
            _TRUNC,
            np.frombuffer(mv_u, dtype=dtype),
            np.frombuffer(mv_v, dtype=dtype),
        )


def test_vordiv_synthesis_rejects_mixed_f32_f64_dtypes() -> None:
    vor_f32 = np.zeros((1, _NSPEC2), dtype=np.float32)
    div_f64 = np.zeros((1, _NSPEC2), dtype=np.float64)
    vor_f64 = np.zeros((1, _NSPEC2), dtype=np.float64)
    div_f32 = np.zeros((1, _NSPEC2), dtype=np.float32)
    u_out = np.zeros((1, _NPOINTS), dtype=np.float64)
    v_out = np.zeros((1, _NPOINTS), dtype=np.float64)

    with pytest.raises(FullposArgumentError, match="matching float32 or float64"):
        rs.vordiv_synthesis(vor_f32, div_f64, _PL, _TRUNC)
    with pytest.raises(FullposArgumentError, match="matching float32 or float64"):
        rs.vordiv_synthesis(vor_f64, div_f32, _PL, _TRUNC)
    with pytest.raises(FullposArgumentError, match="matching float32 or float64"):
        rs.vordiv_synthesis_into(vor_f32, div_f64, _PL, _TRUNC, u_out, v_out)
    with pytest.raises(FullposArgumentError, match="matching float32 or float64"):
        rs.vordiv_synthesis_into(vor_f64, div_f32, _PL, _TRUNC, u_out, v_out)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_synthesis_and_vordiv_into_valid_aligned_disjoint_match_allocating(
    dtype: type[np.floating],
) -> None:
    rng = np.random.default_rng(17)
    coeffs = rng.standard_normal((2, _NSPEC2)).astype(dtype)
    expected = rs.synthesis(coeffs, _PL, _TRUNC)
    out = np.empty((2, _NPOINTS), dtype=dtype)
    rs.synthesis_into(coeffs, _PL, _TRUNC, out)
    assert np.array_equal(out, expected)

    vor = rng.standard_normal((2, _NSPEC2)).astype(dtype)
    div = rng.standard_normal((2, _NSPEC2)).astype(dtype)
    uv_expected = rs.vordiv_synthesis(vor, div, _PL, _TRUNC)
    u_out = np.empty((2, _NPOINTS), dtype=dtype)
    v_out = np.empty((2, _NPOINTS), dtype=dtype)
    rs.vordiv_synthesis_into(vor, div, _PL, _TRUNC, u_out, v_out)
    assert np.array_equal(u_out, uv_expected[:2])
    assert np.array_equal(v_out, uv_expected[2:])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_length_outputs_enforce_alignment_and_avoid_panic(
    dtype: type[np.floating],
) -> None:
    dt = np.dtype(dtype)
    raw = bytearray(16)
    unaligned_empty = np.frombuffer(raw, dtype=dt, count=0, offset=1).reshape(
        (0, _NPOINTS)
    )
    assert unaligned_empty.flags.c_contiguous
    assert unaligned_empty.flags.writeable
    assert unaligned_empty.ctypes.data % dt.alignment != 0

    coeffs_empty = np.zeros((0, _NSPEC2), dtype=dtype)
    with pytest.raises(FullposArgumentError, match="aligned"):
        rs.synthesis_into(coeffs_empty, _PL, _TRUNC, unaligned_empty)

    aligned_empty = np.zeros((0, _NPOINTS), dtype=dtype)
    out = rs.synthesis_into(coeffs_empty, _PL, _TRUNC, aligned_empty)
    assert out.shape == (0, _NPOINTS)

    with pytest.raises(ValueError, match="at least one"):
        rs.vordiv_synthesis_into(
            coeffs_empty, coeffs_empty, _PL, _TRUNC, aligned_empty, aligned_empty
        )
