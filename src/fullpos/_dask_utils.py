"""Zero-cost NaN-safe Dask shape, size, and chunk alignment helpers.

This module intentionally avoids top-level ``dask``, ``xarray``, ``pandas``,
and ``numpy`` imports so pure-NumPy code paths pay zero import overhead.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any


def is_unknown_size(size: Any) -> bool:
    """Return ``True`` when a Dask dimension or chunk size is unknown (``nan``)."""
    if isinstance(size, (int, bool)):
        return False
    try:
        return math.isnan(size)
    except TypeError:
        return False


def has_unknown_size(sizes: Sequence[Any]) -> bool:
    """Return ``True`` if any entry in a 1-D shape or chunk sequence is unknown (``nan``)."""
    return any(is_unknown_size(s) for s in sizes)


def chunks_have_unknown(chunks: Sequence[Sequence[Any]]) -> bool:
    """Return ``True`` if any chunk size in a nested chunks tuple is unknown (``nan``)."""
    return any(is_unknown_size(c) for ax in chunks for c in ax)


def dim_sizes_equal(a: Any, b: Any) -> bool:
    """Compare two dimension or chunk sizes, treating ``(nan, nan)`` as equal."""
    a_unk = is_unknown_size(a)
    b_unk = is_unknown_size(b)
    if a_unk and b_unk:
        return True
    if a_unk or b_unk:
        return False
    return bool(a == b)


def shapes_equal(shape_a: Sequence[Any], shape_b: Sequence[Any]) -> bool:
    """Compare two shapes safely when unknown (``nan``) Dask dimensions are present."""
    return len(shape_a) == len(shape_b) and all(
        dim_sizes_equal(a, b) for a, b in zip(shape_a, shape_b)
    )


def chunks_equal(
    chunks_a: Sequence[Sequence[Any]],
    chunks_b: Sequence[Sequence[Any]],
) -> bool:
    """Compare two Dask chunk tuples safely when unknown (``nan``) chunks are present."""
    if len(chunks_a) != len(chunks_b):
        return False
    return all(
        len(ax_a) == len(ax_b) and all(dim_sizes_equal(x, y) for x, y in zip(ax_a, ax_b))
        for ax_a, ax_b in zip(chunks_a, chunks_b)
    )


def require_known_size(size: Any, *, label: str = "dimension") -> int:
    """Convert ``size`` to ``int``, raising a clear ``ValueError`` if unknown (``nan``)."""
    if is_unknown_size(size):
        raise ValueError(
            f"{label} size is unknown (NaN); compute chunk sizes or rechunk with a known size along this axis"
        )
    return int(size)


def safe_int_size(
    size: Any,
    *,
    allow_unknown: bool = False,
    label: str = "dimension",
) -> int | float:
    """Convert ``size`` to ``int``, optionally preserving ``float('nan')`` on non-operator axes."""
    if is_unknown_size(size):
        if allow_unknown:
            return float("nan")
        raise ValueError(
            f"{label} size is unknown (NaN); compute chunk sizes or rechunk with a known size along this axis"
        )
    return int(size)


def safe_shape(shape: Sequence[Any]) -> tuple[int | float, ...]:
    """Convert known dimensions in ``shape`` to ``int`` while preserving ``nan`` entries."""
    return tuple(float("nan") if is_unknown_size(s) else int(s) for s in shape)


def safe_prod(shape: Sequence[Any]) -> int | None:
    """Return ``math.prod(shape)`` as ``int`` if all dimensions are known, else ``None``."""
    if has_unknown_size(shape):
        return None
    return int(math.prod(int(s) for s in shape))


def safe_first_chunk(axis_chunks: Sequence[Any]) -> int | None:
    """Return the first chunk size of an axis as ``int`` if present and known, else ``None``."""
    if not axis_chunks or is_unknown_size(axis_chunks[0]):
        return None
    return int(axis_chunks[0])


def safe_max_chunk(axis_chunks: Sequence[Any]) -> int | None:
    """Return the maximum chunk size of an axis as ``int`` if non-empty and all known, else ``None``."""
    if not axis_chunks or has_unknown_size(axis_chunks):
        return None
    return max(int(c) for c in axis_chunks)


def rechunk_matching(arr: Any, target_chunks: Sequence[Any]) -> Any:
    """Rechunk a Dask array ``arr`` to match ``target_chunks`` without passing ``nan`` tuples.

    Each entry in ``target_chunks`` may be an ``int`` (such as ``-1``) or a per-axis
    chunk-size tuple (possibly containing ``nan``). Axes whose chunk structure already
    matches ``arr.chunks`` (with ``(nan, nan)`` treated as matching) are left untouched.
    """
    src_chunks = arr.chunks
    if len(src_chunks) != len(target_chunks):
        raise ValueError(
            f"cannot align chunks across different dimensions: {len(src_chunks)} vs {len(target_chunks)}"
        )

    spec: dict[int, int | tuple[int, ...]] = {}
    for ax, (src_ax, tgt_ax) in enumerate(zip(src_chunks, target_chunks)):
        if isinstance(tgt_ax, int):
            if tgt_ax == -1:
                if len(src_ax) > 1:
                    spec[ax] = -1
            else:
                spec[ax] = tgt_ax
            continue

        if len(src_ax) == len(tgt_ax) and all(
            dim_sizes_equal(x, y) for x, y in zip(src_ax, tgt_ax)
        ):
            continue

        if has_unknown_size(tgt_ax):
            if len(tgt_ax) == 1:
                if len(src_ax) > 1:
                    spec[ax] = -1
            else:
                raise ValueError(
                    f"cannot rechunk axis {ax} to match multiple unknown (NaN) chunks {tgt_ax!r}"
                )
        else:
            if len(tgt_ax) == 1 and has_unknown_size(src_ax):
                if len(src_ax) > 1:
                    spec[ax] = -1
            else:
                spec[ax] = tuple(int(c) for c in tgt_ax)

    return arr.rechunk(spec) if spec else arr


def from_array_matching_chunks(arr: Any, target_chunks: Sequence[Any]) -> Any:
    """Wrap an eager array in a Dask array matching ``target_chunks`` without passing ``nan`` tuples."""
    import dask.array as da
    import numpy as np

    np_arr = np.asarray(arr)
    safe_chunks: list[int | str | tuple[int, ...]] = []
    for tgt_ax in target_chunks:
        if isinstance(tgt_ax, int):
            safe_chunks.append(tgt_ax)
        elif has_unknown_size(tgt_ax):
            safe_chunks.append(-1 if len(tgt_ax) == 1 else "auto")
        else:
            safe_chunks.append(tuple(int(c) for c in tgt_ax))
    return da.from_array(np_arr, chunks=tuple(safe_chunks))
