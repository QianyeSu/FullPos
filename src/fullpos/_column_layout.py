"""Shared vertical 2D pack/unpack and slab-stitching helpers backed by native Rayon routines."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from .errors import (
    FullposArgumentError,
    FullposDimensionError,
    FullposTypeError,
)
from .native import load_native_fn

_RUST_PACK_DTYPES = frozenset(
    (
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.int32),
        np.dtype(np.bool_),
        np.dtype(np.uint8),
        np.dtype(np.uint32),
    )
)
_RUST_FLOAT_DTYPES = frozenset((np.dtype(np.float32), np.dtype(np.float64)))


def _normalize_axis(axis: int, ndim: int) -> int:
    if ndim == 0:
        raise FullposDimensionError(
            "column diagnostics require at least 1D input",
            hint="Pass a 1D or higher-dimensional array with a vertical level axis.",
        )
    ax = int(axis) + ndim if int(axis) < 0 else int(axis)
    if ax < 0 or ax >= ndim:
        raise FullposArgumentError(
            f"axis {axis} is out of bounds for {ndim}D input",
            hint=f"Pass an axis in range [{-ndim}, {ndim - 1}].",
        )
    return ax


def _validate_integer_cast(arr: np.ndarray, target_dtype: np.dtype[Any]) -> None:
    if target_dtype.kind not in ("u", "i") or arr.dtype == target_dtype:
        return
    if arr.dtype.kind == "b" or arr.dtype.kind not in ("i", "u"):
        raise FullposTypeError(
            f"expected integer values for {target_dtype}, got dtype {arr.dtype}",
            hint=f"Cast the array explicitly to an integer dtype such as np.{target_dtype}.",
        )
    if arr.size > 0:
        arr_min = int(np.min(arr))
        arr_max = int(np.max(arr))
        info = np.iinfo(target_dtype)
        if arr_min < int(info.min) or arr_max > int(info.max):
            raise FullposArgumentError(
                f"{target_dtype} values must be in {int(info.min)}..={int(info.max)}, "
                f"got range {arr_min}..={arr_max}",
                hint=f"Clip or rescale values into [{int(info.min)}, {int(info.max)}].",
            )


@lru_cache(maxsize=1)
def _get_pack_vertical_2d() -> Any:
    return load_native_fn("pack_vertical_to_2d")


@lru_cache(maxsize=1)
def _get_unpack_vertical_2d() -> Any:
    return load_native_fn("unpack_2d_to_vertical")


@lru_cache(maxsize=1)
def _get_stitch_slab_into() -> Any:
    return load_native_fn("stitch_slab_into")


def _validate_layout(layout: str) -> None:
    if layout not in ("col_lev", "lev_col"):
        raise FullposArgumentError(
            f"unsupported column layout {layout!r}; expected 'lev_col' or 'col_lev'",
            hint="Pass layout='lev_col' or layout='col_lev'.",
        )


def pack_vertical_2d(
    arr: np.ndarray,
    v_axis: int,
    dtype: np.dtype[Any] | type[Any],
    layout: str = "col_lev",
) -> np.ndarray:
    """Pack an N-D array along ``v_axis`` into C-contiguous 2-D ``(ncol, nlev)`` or ``(nlev, ncol)``."""
    _validate_layout(layout)
    dt = np.dtype(dtype)
    src_arr = np.asarray(arr)
    ax = _normalize_axis(v_axis, src_arr.ndim)
    _validate_integer_cast(src_arr, dt)
    if dt in _RUST_PACK_DTYPES:
        src = src_arr
        if src.dtype != dt and not (
            src.dtype in _RUST_FLOAT_DTYPES and dt in _RUST_FLOAT_DTYPES
        ):
            src = np.asarray(src, dtype=dt)
        return _get_pack_vertical_2d()(src, ax, dt, layout)
    target_ax = -1 if layout == "col_lev" else 0
    norm_target = src_arr.ndim - 1 if target_ax < 0 else target_ax
    moved = src_arr if ax == norm_target else np.moveaxis(src_arr, ax, target_ax)
    nlev_c = moved.shape[target_ax]
    ncol_c = int(math.prod(s for i, s in enumerate(src_arr.shape) if i != ax))
    contig = (
        moved
        if (moved.dtype == dt and moved.flags.c_contiguous)
        else np.ascontiguousarray(moved, dtype=dt)
    )
    out_shape = (ncol_c, nlev_c) if layout == "col_lev" else (nlev_c, ncol_c)
    return contig.reshape(out_shape)


def unpack_vertical_2d(
    arr_2d: np.ndarray,
    spatial_shape: tuple[int, ...],
    v_axis: int,
    layout: str = "col_lev",
) -> np.ndarray:
    """Restore a 2-D ``(ncol, nlev)`` or ``(nlev, ncol)`` array to N-D with vertical axis ``v_axis``."""
    _validate_layout(layout)
    arr = arr_2d if isinstance(arr_2d, np.ndarray) else np.asarray(arr_2d)
    if arr.dtype in _RUST_PACK_DTYPES:
        return _get_unpack_vertical_2d()(arr, spatial_shape, v_axis, layout)
    out_ndim = len(spatial_shape) + 1
    ax = _normalize_axis(v_axis, out_ndim)
    if layout == "col_lev":
        nlev_c = arr.shape[1]
        reshaped = arr.reshape((*spatial_shape, nlev_c))
        return reshaped if ax == out_ndim - 1 else np.moveaxis(reshaped, -1, ax)
    nlev_c = arr.shape[0]
    reshaped = arr.reshape((nlev_c, *spatial_shape))
    return reshaped if ax == 0 else np.moveaxis(reshaped, 0, ax)


def stitch_target_into(
    dst: np.ndarray,
    src: Any,
    target: tuple[slice, ...],
) -> None:
    """Write C-contiguous ``src`` slab into ``dst[target]`` using native parallel stitching when eligible."""
    if (
        isinstance(dst, np.ndarray)
        and isinstance(src, np.ndarray)
        and dst.ndim > 0
        and src.size > 0
        and dst.flags.c_contiguous
        and dst.flags.writeable
        and src.flags.c_contiguous
        and not dst.dtype.hasobject
        and not src.dtype.hasobject
        and dst.dtype == src.dtype
        and dst.ndim == src.ndim
        and isinstance(target, tuple)
        and len(target) == dst.ndim
        and not np.shares_memory(dst, src)
    ):
        starts: list[int] = []
        eligible = True
        for axis_slice, src_len, dst_len in zip(
            target, src.shape, dst.shape, strict=True
        ):
            if not isinstance(axis_slice, slice) or axis_slice.step is not None:
                eligible = False
                break
            start, stop, _ = axis_slice.indices(dst_len)
            if stop - start != src_len or start + src_len > dst_len:
                eligible = False
                break
            starts.append(start)
        if eligible:
            _get_stitch_slab_into()(dst, src, starts)
            return
    dst[target] = src
