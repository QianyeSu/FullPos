"""NaN-safe dimension, shape, and Dask chunk equality helpers for vertical dispatchers.

Pure Python standard library only so importing this module never triggers heavy
``numpy``, ``xarray``, or ``dask`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any


def is_unknown_size(size: Any) -> bool:
    """Return ``True`` when a Dask dimension or chunk size is unknown (``nan``)."""
    return isinstance(size, float) and math.isnan(size)


def dim_sizes_equal(a: Any, b: Any) -> bool:
    """Compare two dimension/chunk sizes, treating ``(nan, nan)`` as equal."""
    a_unk = is_unknown_size(a)
    b_unk = is_unknown_size(b)
    if a_unk and b_unk:
        return True
    if a_unk or b_unk:
        return False
    return bool(a == b)


def shapes_equal(shape_a: Sequence[Any], shape_b: Sequence[Any]) -> bool:
    """Compare two array shapes safely when unknown (``nan``) Dask dimensions exist."""
    return len(shape_a) == len(shape_b) and all(
        dim_sizes_equal(a, b) for a, b in zip(shape_a, shape_b)
    )


def chunk_axis_equal(ax_a: Sequence[Any], ax_b: Sequence[Any]) -> bool:
    """Compare two single-axis Dask chunk tuples safely when ``nan`` chunks exist."""
    return len(ax_a) == len(ax_b) and all(
        dim_sizes_equal(a, b) for a, b in zip(ax_a, ax_b)
    )


def chunks_equal(
    chunks_a: Sequence[Sequence[Any]],
    chunks_b: Sequence[Sequence[Any]],
) -> bool:
    """Compare two multi-axis Dask chunk tuples safely when ``nan`` chunks exist."""
    return len(chunks_a) == len(chunks_b) and all(
        chunk_axis_equal(ax_a, ax_b) for ax_a, ax_b in zip(chunks_a, chunks_b)
    )


def axis_has_unknown_chunks(ax: Sequence[Any]) -> bool:
    """Return ``True`` if any block size along a chunk axis is unknown (``nan``)."""
    return any(is_unknown_size(c) for c in ax)


def shape_has_unknown(shape: Sequence[Any]) -> bool:
    """Return ``True`` if any dimension size in ``shape`` is unknown (``nan``)."""
    return any(is_unknown_size(s) for s in shape)


__all__ = [
    "axis_has_unknown_chunks",
    "chunk_axis_equal",
    "chunks_equal",
    "dim_sizes_equal",
    "is_unknown_size",
    "shape_has_unknown",
    "shapes_equal",
]
