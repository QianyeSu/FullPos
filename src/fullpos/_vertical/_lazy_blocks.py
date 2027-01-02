"""Pure, pickleable lazy block execution helpers for vertical dispatchers.

All ``dask`` imports happen strictly inside the orchestrator functions so that
pure-NumPy and in-memory xarray workloads never import ``dask``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._column_layout import pack_vertical_2d, unpack_vertical_2d
from .._resource_budget import (
    active_num_threads,
    map_blocks_with_context,
    scoped_threads,
)
from .._units import is_pint_quantity
from .._xarray_compat import is_dask_array, is_dask_xarray, is_dataarray
from ..errors import FullposDimensionError
from ..native import get_native_module, load_native_fn
from ._common import align_labeled_dataarray
from ._hybrid import (
    compute_target_full_level_pressures_tolerant,
    validate_half_levels_1d,
    validate_hybrid_ab_tolerant,
    validate_positive_finite_1d,
)
from ._shape_utils import (
    axis_has_unknown_chunks,
    chunk_axis_equal,
    is_unknown_size,
)
from .constants import coerce_constants

SHAREABLE_LAZY_TP_KINDS: frozenset[str] = frozenset(
    {
        "eta",
        "model_level_column",
        "height",
        "temperature",
        "potential_temperature",
        "potential_vorticity",
    }
)


@dataclass(frozen=True, slots=True)
class TargetPressureSpec:
    """Pickleable specification for computing target pressures inside lazy blocks."""

    kind: str
    levels: np.ndarray | None = None
    target_ak: np.ndarray | None = None
    target_bk: np.ndarray | None = None
    target_name: str | None = None
    constants_dict: dict[str, float] | None = None
    has_aux_q: bool = False


def _array_cache_key(
    arr: np.ndarray | None,
) -> tuple[tuple[int, ...], str, bytes] | None:
    if arr is None:
        return None
    contiguous = np.ascontiguousarray(arr)
    return (contiguous.shape, str(contiguous.dtype), contiguous.tobytes())


def lazy_target_pressure_spec_key(spec: TargetPressureSpec) -> tuple[Any, ...]:
    """Return a hashable cache key capturing target-pressure geometry and constants."""
    const_key = (
        None
        if spec.constants_dict is None
        else tuple(sorted(spec.constants_dict.items()))
    )
    return (
        spec.kind,
        spec.target_name,
        spec.has_aux_q,
        _array_cache_key(spec.levels),
        _array_cache_key(spec.target_ak),
        _array_cache_key(spec.target_bk),
        const_key,
    )


def infer_lazy_non_v_chunks(
    primary_obj: Any,
    v_axis: int,
    aux_items: Sequence[tuple[Any, bool]],
) -> tuple[tuple[int, ...], ...] | None:
    """Infer a concrete integer non-vertical chunk grid for shared lazy target pressures.

    Returns ``None`` when any non-vertical chunk size is unknown (``nan``), when the
    vertical axis has multiple unknown chunks (delegating error handling to
    ``_align_lazy_inputs``), or when an eager primary cannot inherit known chunks.
    """
    primary_raw = _extract_raw_data(primary_obj)
    non_v_chunks: tuple[tuple[Any, ...], ...] | None
    if is_dask_array(primary_raw):
        if len(primary_raw.chunks[v_axis]) > 1 and axis_has_unknown_chunks(
            primary_raw.chunks[v_axis]
        ):
            return None
        non_v_chunks = primary_raw.chunks[:v_axis] + primary_raw.chunks[v_axis + 1 :]
    else:
        aligned_raws: list[tuple[Any, bool]] = [
            (
                _extract_raw_data(_align_labeled_aux(item, primary_obj, v_axis, has_v)),
                has_v,
            )
            for item, has_v in aux_items
        ]
        non_v_chunks = _inherit_non_v_chunks_for_eager_primary(
            np.asarray(primary_raw).shape, v_axis, aligned_raws
        )
        if non_v_chunks is None:
            return None
    if any(axis_has_unknown_chunks(ax) for ax in non_v_chunks):
        return None
    return tuple(tuple(int(c) for c in ax) for ax in non_v_chunks)


def serialize_constants(constants: Any) -> dict[str, float] | None:
    """Convert optional ThermodynamicConstants into a pickleable dict."""
    if constants is None:
        return None
    if isinstance(constants, dict):
        return dict(constants)
    to_dict = getattr(constants, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    tc = coerce_constants(constants)
    return None if tc is None else dict(tc.to_dict())


def has_lazy_input(*objs: Any) -> bool:
    """Return True if any argument is Dask-backed (including Pint-wrapped Dask) without importing dask or pint."""
    for obj in objs:
        if obj is None:
            continue
        if is_dask_array(obj) or is_dask_xarray(obj):
            return True
        if is_pint_quantity(obj) and is_dask_array(obj.magnitude):
            return True
    return False


def _extract_raw_data(obj: Any) -> Any:
    """Unwrap an xarray DataArray and/or Pint Quantity to its underlying NumPy or Dask array."""
    raw = obj.data if is_dataarray(obj) else obj
    if is_pint_quantity(raw):
        return raw.magnitude
    return raw


def _block_float_dtype(arr: np.ndarray) -> np.dtype[Any]:
    """Preserve float32 for zero-copy FFI column widening; promote other dtypes to float64."""
    return np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)


def _flatten_block_vertical(
    arr: np.ndarray, v_axis: int, dtype: np.dtype[Any]
) -> np.ndarray:
    """Pack an N-D block with vertical axis ``v_axis`` into 2-D C-contiguous ``(ncol, nlev)``."""
    return pack_vertical_2d(arr, v_axis, dtype, "col_lev")


def _flatten_block_surface(arr: np.ndarray) -> np.ndarray:
    """Pack a surface block (with size-1 vertical axis) into 1-D C-contiguous float64."""
    if arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)


def _unflatten_block_vertical(
    native: np.ndarray,
    ref_shape: tuple[int, ...],
    v_axis: int,
    nout: int,
) -> np.ndarray:
    """Restore a 2-D ``(ncol, nout)`` native result to the N-D block shape."""
    ax = v_axis + len(ref_shape) if v_axis < 0 else v_axis
    shape_other = tuple(s for i, s in enumerate(ref_shape) if i != ax)
    arr = native if isinstance(native, np.ndarray) else np.asarray(native)
    if arr.ndim != 2 or arr.shape[1] != nout:
        arr = arr.reshape((math.prod(shape_other), nout))
    return unpack_vertical_2d(arr, shape_other, ax, "col_lev")


def _align_labeled_aux(
    item: Any,
    primary_obj: Any,
    v_axis: int,
    has_v: bool,
) -> Any:
    """Align coordinates, broadcast, and transpose a labeled auxiliary DataArray to match ``primary_obj``."""
    if not (is_dataarray(primary_obj) and is_dataarray(item)):
        return item
    if item.ndim == 0:
        return item

    primary_dims = tuple(str(d) for d in primary_obj.dims)
    item_dims = tuple(str(d) for d in item.dims)
    v_dim = primary_dims[v_axis]
    non_v_dims = primary_dims[:v_axis] + primary_dims[v_axis + 1 :]
    aux_name = str(getattr(item, "name", None) or "auxiliary")

    if has_v:
        if v_dim in item_dims:
            item_vdim = v_dim
        else:
            extra_dims = [d for d in item_dims if d not in non_v_dims]
            if len(extra_dims) != 1:
                return item
            item_vdim = extra_dims[0]
        target_dims = primary_dims[:v_axis] + (item_vdim,) + primary_dims[v_axis + 1 :]
        if set(item_dims).issubset(set(target_dims)):
            return align_labeled_dataarray(
                primary_obj,
                item,
                target_dims=target_dims,
                name=aux_name,
                allow_broadcast=True,
                align_dims=non_v_dims,
            )
        return item

    if set(item_dims).issubset(set(non_v_dims)):
        return align_labeled_dataarray(
            primary_obj,
            item,
            target_dims=non_v_dims,
            name=aux_name,
            allow_broadcast=True,
        )
    return item


def _inherit_non_v_chunks_for_eager_primary(
    primary_shape: tuple[int, ...],
    v_axis: int,
    aux_raws: Sequence[tuple[Any, bool]],
) -> tuple[tuple[int, ...], ...] | None:
    """Inherit non-vertical chunks from the first compatible lazy auxiliary input."""
    expected_non_v_shape = primary_shape[:v_axis] + primary_shape[v_axis + 1 :]
    for raw, has_v in aux_raws:
        if not is_dask_array(raw):
            continue
        cand = raw.chunks[:v_axis] + raw.chunks[v_axis + 1 :] if has_v else raw.chunks
        if len(cand) != len(expected_non_v_shape):
            continue
        if any(is_unknown_size(c) for ax in cand for c in ax):
            continue
        if tuple(sum(int(c) for c in ax) for ax in cand) == expected_non_v_shape:
            return cand
    return None


def _rechunk_lazy_axiswise(
    arr: Any,
    target_chunks: tuple[tuple[Any, ...], ...],
    *,
    v_axis_to_merge: int | None,
) -> Any:
    """Rechunk only axes whose chunk tuples differ, rejecting unknown-chunk rechunks cleanly."""
    if len(arr.chunks) != len(target_chunks):
        raise FullposDimensionError(
            f"cannot align lazy auxiliary with {len(arr.chunks)} dims to target with {len(target_chunks)} dims"
        )
    rechunk_map: dict[int, Any] = {}
    for ax, (cur_ax, tgt_ax) in enumerate(zip(arr.chunks, target_chunks, strict=False)):
        if v_axis_to_merge is not None and ax == v_axis_to_merge:
            if len(cur_ax) > 1:
                if axis_has_unknown_chunks(cur_ax):
                    raise FullposDimensionError(
                        "cannot rechunk auxiliary vertical axis with unknown (nan) Dask chunk "
                        "sizes; call .compute_chunk_sizes() on the input first"
                    )
                rechunk_map[ax] = -1
            continue
        if chunk_axis_equal(cur_ax, tgt_ax):
            continue
        if axis_has_unknown_chunks(cur_ax) or axis_has_unknown_chunks(tgt_ax):
            raise FullposDimensionError(
                f"cannot rechunk axis {ax} across unknown (nan) Dask chunk sizes "
                f"({cur_ax!r} vs {tgt_ax!r}); call .compute_chunk_sizes() on inputs with "
                "unknown chunks before running lazy vertical operations"
            )
        rechunk_map[ax] = tgt_ax
    return arr.rechunk(rechunk_map) if rechunk_map else arr


def _align_lazy_inputs(
    primary_obj: Any,
    v_axis: int,
    aux_items: Sequence[tuple[Any, bool]],
) -> tuple[Any, list[Any], tuple[tuple[Any, ...], ...]]:
    """Rechunk ``primary`` to a single vertical chunk and align all auxiliary arrays.

    Each entry in ``aux_items`` is ``(array_or_dataarray, has_vertical_axis)``.
    Xarray auxiliary inputs are transposed/broadcast to match ``primary_obj``
    dimensions before unwrapping ``.data``. Surface arrays
    (``has_vertical_axis=False``) are expanded with a size-1 axis at ``v_axis``
    so every input to ``dask.array.map_blocks`` shares identical ``ndim`` and
    block-grid structure across arbitrary ``v_axis`` positions.
    """
    import dask.array as da

    aligned_raws: list[tuple[Any, bool]] = [
        (_extract_raw_data(_align_labeled_aux(item, primary_obj, v_axis, has_v)), has_v)
        for item, has_v in aux_items
    ]

    primary_raw = _extract_raw_data(primary_obj)
    if is_dask_array(primary_raw):
        primary = primary_raw
    else:
        primary_np = np.asarray(primary_raw)
        inherited_non_v = _inherit_non_v_chunks_for_eager_primary(
            primary_np.shape, v_axis, aligned_raws
        )
        if inherited_non_v is not None:
            primary_chunks = inherited_non_v[:v_axis] + (-1,) + inherited_non_v[v_axis:]
            primary = da.from_array(primary_np, chunks=primary_chunks)
        else:
            primary = da.from_array(primary_np, chunks="auto")

    if len(primary.chunks[v_axis]) > 1:
        if axis_has_unknown_chunks(primary.chunks[v_axis]):
            raise FullposDimensionError(
                "cannot rechunk vertical axis with unknown (nan) Dask chunk sizes; "
                "call .compute_chunk_sizes() on the input first"
            )
        primary = primary.rechunk({v_axis: -1})

    non_v_chunks = primary.chunks[:v_axis] + primary.chunks[v_axis + 1 :]
    has_unknown_non_v = any(axis_has_unknown_chunks(ax) for ax in non_v_chunks)
    full_target_chunks = (
        non_v_chunks[:v_axis] + (primary.chunks[v_axis],) + non_v_chunks[v_axis:]
    )
    aligned_aux: list[Any] = []
    for raw, has_v in aligned_raws:
        if has_v:
            if is_dask_array(raw):
                arr = _rechunk_lazy_axiswise(
                    raw,
                    full_target_chunks,
                    v_axis_to_merge=v_axis,
                )
            else:
                np_arr = np.asarray(raw)
                if has_unknown_non_v:
                    raise FullposDimensionError(
                        "cannot align eager auxiliary array against a Dask input with unknown "
                        "(nan) non-vertical chunk sizes; call .compute_chunk_sizes() on the "
                        "Dask input first"
                    )
                target_chunks = non_v_chunks[:v_axis] + (-1,) + non_v_chunks[v_axis:]
                arr = da.from_array(np_arr, chunks=target_chunks)
        else:
            if is_dask_array(raw):
                arr = _rechunk_lazy_axiswise(
                    raw,
                    non_v_chunks,
                    v_axis_to_merge=None,
                )
                arr = arr[(slice(None),) * v_axis + (None,)]
            else:
                np_arr = np.asarray(raw)
                if not non_v_chunks:
                    if np_arr.ndim > 0:
                        np_arr = np_arr.reshape(())
                    arr = da.from_array(np_arr, chunks=non_v_chunks)
                    arr = arr[(slice(None),) * v_axis + (None,)]
                elif np_arr.ndim == 0:
                    if has_unknown_non_v:
                        surf_ref = primary[(slice(None),) * v_axis + (slice(0, 1),)]
                        arr = da.full_like(surf_ref, np_arr.item(), dtype=np_arr.dtype)
                    else:
                        target_shape = tuple(
                            sum(int(c) for c in ax) for ax in non_v_chunks
                        )
                        arr = da.from_array(
                            np.broadcast_to(np_arr, target_shape),
                            chunks=non_v_chunks,
                        )
                        arr = arr[(slice(None),) * v_axis + (None,)]
                else:
                    if has_unknown_non_v:
                        raise FullposDimensionError(
                            "cannot align eager surface auxiliary array against a Dask input "
                            "with unknown (nan) non-vertical chunk sizes; call "
                            ".compute_chunk_sizes() on the Dask input first"
                        )
                    arr = da.from_array(np_arr, chunks=non_v_chunks)
                    arr = arr[(slice(None),) * v_axis + (None,)]
        aligned_aux.append(arr)

    return primary, aligned_aux, non_v_chunks


def _compute_block_target_pressures(
    spec: TargetPressureSpec,
    ak: np.ndarray,
    bk: np.ndarray,
    ps_flat: np.ndarray,
    aux_blocks: tuple[np.ndarray, ...],
    v_axis: int,
) -> np.ndarray:
    """Evaluate target pressures for one NumPy block from a pickleable TargetPressureSpec."""
    kind = spec.kind
    if kind == "fixed":
        assert spec.levels is not None
        return spec.levels

    native = get_native_module()
    if kind == "eta":
        assert spec.levels is not None
        return native.eta_pressures(ak, bk, ps_flat, spec.levels.astype(np.float64))

    if kind == "model_level_column":
        assert spec.target_ak is not None and spec.target_bk is not None
        tps_flat = _flatten_block_surface(aux_blocks[0])
        return compute_target_full_level_pressures_tolerant(
            spec.target_ak, spec.target_bk, tps_flat
        )

    tc = (
        coerce_constants(spec.constants_dict)
        if spec.constants_dict is not None
        else None
    )
    if kind == "height":
        assert spec.levels is not None
        temp_flat = _flatten_block_vertical(
            aux_blocks[0], v_axis, _block_float_dtype(aux_blocks[0])
        )
        orog_flat = _flatten_block_surface(aux_blocks[1])
        q_flat = (
            _flatten_block_vertical(
                aux_blocks[2], v_axis, _block_float_dtype(aux_blocks[2])
            )
            if spec.has_aux_q
            else None
        )
        pressure_func = (
            native.height_above_sea_pressures
            if spec.target_name in {"height_above_sea", "flight_level"}
            else native.height_above_orography_pressures
        )
        return pressure_func(
            temp_flat,
            q_flat,
            ak,
            bk,
            ps_flat,
            orog_flat,
            spec.levels,
            constants=tc,
        )

    if kind == "temperature":
        assert spec.levels is not None
        temp_flat = _flatten_block_vertical(
            aux_blocks[0], v_axis, _block_float_dtype(aux_blocks[0])
        )
        return native.temperature_pressures(
            temp_flat, ak, bk, ps_flat, spec.levels, constants=tc
        )

    if kind == "potential_temperature":
        assert spec.levels is not None
        temp_flat = _flatten_block_vertical(
            aux_blocks[0], v_axis, _block_float_dtype(aux_blocks[0])
        )
        if spec.has_aux_q:
            q_flat = _flatten_block_vertical(
                aux_blocks[1], v_axis, _block_float_dtype(aux_blocks[1])
            )
            return native.theta_pressures(
                temp_flat, ak, bk, ps_flat, spec.levels, q_flat, constants=tc
            )
        return native.theta_pressures(
            temp_flat, ak, bk, ps_flat, spec.levels, constants=tc
        )

    if kind == "potential_vorticity":
        assert spec.levels is not None
        pv_flat = _flatten_block_vertical(
            aux_blocks[0], v_axis, _block_float_dtype(aux_blocks[0])
        )
        corio_flat = _flatten_block_surface(aux_blocks[1])
        return native.potential_vorticity_pressures(
            pv_flat, ak, bk, ps_flat, corio_flat, spec.levels
        )

    raise ValueError(f"unsupported lazy target pressure spec kind: {kind!r}")


def _validate_lazy_hybrid_geometry(
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    ps_block: np.ndarray | None,
    *,
    nlev: int | None = None,
    min_nlev: int = 2,
    nout: int | None = None,
    spec: TargetPressureSpec | None = None,
    target_ak: np.ndarray | None = None,
    target_bk: np.ndarray | None = None,
    target_ps_block: np.ndarray | None = None,
    pressure_levels: np.ndarray | None = None,
    aux_blocks: tuple[np.ndarray, ...] = (),
) -> None:
    """Validate hybrid coefficients and level geometry even when a Dask chunk is empty."""
    if nlev is not None and nlev < min_nlev:
        raise ValueError(
            f"vertical hybrid operation requires nlev >= {min_nlev}, got {nlev}"
        )
    if nout is not None and nout < 1:
        raise ValueError(f"vertical hybrid operation requires nout >= 1, got {nout}")
    ps_flat = (
        np.empty(0, dtype=np.float64)
        if ps_block is None
        else _flatten_block_surface(ps_block)
    )
    if ak is not None and bk is not None:
        validate_hybrid_ab_tolerant(ak, bk, ps_flat)
    if spec is not None:
        if spec.kind == "fixed" and spec.levels is not None:
            validate_positive_finite_1d(spec.levels, label="target pressure levels")
        elif spec.kind in {"model_level_hybrid", "model_level_column"}:
            assert spec.target_ak is not None and spec.target_bk is not None
            t_ps_flat = (
                _flatten_block_surface(aux_blocks[0])
                if (spec.kind == "model_level_column" and aux_blocks)
                else ps_flat
            )
            validate_hybrid_ab_tolerant(spec.target_ak, spec.target_bk, t_ps_flat)
    if target_ak is not None and target_bk is not None:
        t_ps_flat = (
            ps_flat
            if target_ps_block is None
            else _flatten_block_surface(target_ps_block)
        )
        validate_hybrid_ab_tolerant(target_ak, target_bk, t_ps_flat)
    if pressure_levels is not None:
        validate_positive_finite_1d(pressure_levels, label="target pressure levels")


def _has_zero_chunk_axis(arr: Any) -> bool:
    return any(len(ax) == 0 for ax in getattr(arr, "chunks", ()))


def _lazy_target_pressures_block(
    ps_block: np.ndarray,
    *aux_blocks: np.ndarray,
    v_axis: int,
    nout: int,
    ak: np.ndarray,
    bk: np.ndarray,
    spec: TargetPressureSpec,
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback computing shared float64 target pressures."""
    out_shape = ps_block.shape[:v_axis] + (nout,) + ps_block.shape[v_axis + 1 :]
    if ps_block.size == 0 or nout < 1:
        nlev = int(ak.size - 1) if ak.ndim == 1 and ak.size >= 1 else None
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            ps_block,
            nlev=nlev,
            nout=nout,
            spec=spec,
            aux_blocks=aux_blocks,
        )
        return np.empty(out_shape, dtype=np.float64)
    with scoped_threads(num_threads):
        ps_flat = _flatten_block_surface(ps_block)
        tp_2d = _compute_block_target_pressures(
            spec, ak, bk, ps_flat, aux_blocks, v_axis
        )
    return _unflatten_block_vertical(
        np.asarray(tp_2d, dtype=np.float64), ps_block.shape, v_axis, nout
    )


def _lazy_scalar_block(
    val_block: np.ndarray,
    ps_block: np.ndarray,
    *aux_blocks: np.ndarray,
    v_axis: int,
    nout: int,
    ak: np.ndarray,
    bk: np.ndarray,
    work_dtype: np.dtype[Any],
    kernel_name: str,
    spec: TargetPressureSpec,
    constants_dict: dict[str, float] | None,
    num_threads: int | None,
    has_precomputed_tp: bool = False,
) -> np.ndarray:
    """Pure, pickleable block callback for scalar vertical interpolation."""
    out_shape = val_block.shape[:v_axis] + (nout,) + val_block.shape[v_axis + 1 :]
    if val_block.size == 0 or nout < 1:
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            ps_block,
            nlev=val_block.shape[v_axis],
            nout=nout,
            spec=None if has_precomputed_tp else spec,
            aux_blocks=() if has_precomputed_tp else aux_blocks,
        )
        return np.empty(out_shape, dtype=work_dtype)
    with scoped_threads(num_threads):
        flat = _flatten_block_vertical(val_block, v_axis, work_dtype)
        ps_flat = _flatten_block_surface(ps_block)
        kernel = load_native_fn(kernel_name)
        tc = coerce_constants(constants_dict) if constants_dict is not None else None
        if spec.kind == "model_level_hybrid":
            assert spec.target_ak is not None and spec.target_bk is not None
            if tc is not None:
                native_out = kernel(
                    flat, ak, bk, ps_flat, spec.target_ak, spec.target_bk, constants=tc
                )
            else:
                native_out = kernel(
                    flat, ak, bk, ps_flat, spec.target_ak, spec.target_bk
                )
        else:
            if has_precomputed_tp:
                tp = _flatten_block_vertical(
                    aux_blocks[0], v_axis, np.dtype(np.float64)
                )
            else:
                tp = _compute_block_target_pressures(
                    spec, ak, bk, ps_flat, aux_blocks, v_axis
                )
            if tc is not None:
                native_out = kernel(flat, ak, bk, ps_flat, tp, constants=tc)
            else:
                native_out = kernel(flat, ak, bk, ps_flat, tp)
    return _unflatten_block_vertical(native_out, val_block.shape, v_axis, nout)


def _lazy_wind_pair_block(
    u_block: np.ndarray,
    v_block: np.ndarray,
    ps_block: np.ndarray,
    *aux_blocks: np.ndarray,
    v_axis: int,
    nout: int,
    ak: np.ndarray,
    bk: np.ndarray,
    work_dtype: np.dtype[Any],
    kernel_name: str,
    spec: TargetPressureSpec,
    num_threads: int | None,
    has_precomputed_tp: bool = False,
) -> np.ndarray:
    """Pure, pickleable block callback evaluating coupled PPUV once per chunk."""
    out_shape = u_block.shape[:v_axis] + (nout,) + u_block.shape[v_axis + 1 :]
    if u_block.size == 0 or nout < 1:
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            ps_block,
            nlev=u_block.shape[v_axis],
            nout=nout,
            spec=None if has_precomputed_tp else spec,
            aux_blocks=() if has_precomputed_tp else aux_blocks,
        )
        return np.empty((2, *out_shape), dtype=work_dtype)
    with scoped_threads(num_threads):
        u_flat = _flatten_block_vertical(u_block, v_axis, work_dtype)
        v_flat = _flatten_block_vertical(v_block, v_axis, work_dtype)
        ps_flat = _flatten_block_surface(ps_block)
        kernel = load_native_fn(kernel_name)
        if spec.kind == "model_level_hybrid":
            assert spec.target_ak is not None and spec.target_bk is not None
            u_nat, v_nat = kernel(
                u_flat, v_flat, ak, bk, ps_flat, spec.target_ak, spec.target_bk
            )
        else:
            if has_precomputed_tp:
                tp = _flatten_block_vertical(
                    aux_blocks[0], v_axis, np.dtype(np.float64)
                )
            else:
                tp = _compute_block_target_pressures(
                    spec, ak, bk, ps_flat, aux_blocks, v_axis
                )
            u_nat, v_nat = kernel(u_flat, v_flat, ak, bk, ps_flat, tp)
    u_out = _unflatten_block_vertical(u_nat, u_block.shape, v_axis, nout)
    v_out = _unflatten_block_vertical(v_nat, v_block.shape, v_axis, nout)
    return np.stack((u_out, v_out), axis=0)


def _lazy_geopotential_block(
    t_block: np.ndarray,
    ps_block: np.ndarray,
    orog_block: np.ndarray,
    *rest_blocks: np.ndarray,
    has_q: bool,
    v_axis: int,
    nout: int,
    ak: np.ndarray,
    bk: np.ndarray,
    height: bool,
    out_dtype: np.dtype[Any],
    kernel_name: str,
    spec: TargetPressureSpec,
    constants_dict: dict[str, float] | None,
    extrap_config: dict[str, Any] | None,
    num_threads: int | None,
    has_precomputed_tp: bool = False,
) -> np.ndarray:
    """Pure, pickleable block callback for PPGEOP vertical interpolation."""
    q_block = rest_blocks[0] if has_q else None
    aux_blocks = rest_blocks[1:] if has_q else rest_blocks
    out_shape = t_block.shape[:v_axis] + (nout,) + t_block.shape[v_axis + 1 :]
    if t_block.size == 0 or nout < 1:
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            ps_block,
            nlev=t_block.shape[v_axis],
            nout=nout,
            spec=None if has_precomputed_tp else spec,
            aux_blocks=() if has_precomputed_tp else aux_blocks,
        )
        return np.empty(out_shape, dtype=out_dtype)
    with scoped_threads(num_threads):
        t_flat = _flatten_block_vertical(t_block, v_axis, out_dtype)
        q_flat = (
            None
            if q_block is None
            else _flatten_block_vertical(q_block, v_axis, out_dtype)
        )
        ps_flat = _flatten_block_surface(ps_block)
        orog_flat = _flatten_block_surface(orog_block)
        if has_precomputed_tp:
            tp = _flatten_block_vertical(aux_blocks[0], v_axis, np.dtype(np.float64))
        else:
            tp = _compute_block_target_pressures(
                spec, ak, bk, ps_flat, aux_blocks, v_axis
            )
        kernel = load_native_fn(kernel_name)
        tc = coerce_constants(constants_dict) if constants_dict is not None else None
        extrap_kw = (
            {"extrap_config": extrap_config} if extrap_config is not None else {}
        )
        native_out = kernel(
            t_flat,
            ak,
            bk,
            ps_flat,
            orog_flat,
            tp,
            q_flat,
            bool(height),
            constants=tc,
            **extrap_kw,
        )
    return _unflatten_block_vertical(native_out, t_block.shape, v_axis, nout)


def _lazy_apache_block(
    t_block: np.ndarray,
    ps_block: np.ndarray,
    *rest_blocks: np.ndarray,
    v_axis: int,
    nout: int,
    has_uv: bool,
    has_q: bool,
    n_tracers: int,
    has_target_ps: bool,
    has_oro1: bool,
    has_oro2: bool,
    ak: np.ndarray,
    bk: np.ndarray,
    target_levels: np.ndarray | None,
    target_ak: np.ndarray | None,
    target_bk: np.ndarray | None,
    work_dtype: np.dtype[Any],
    lescale: bool,
    pdpblc: float,
    use_ctstar: bool,
    constants_dict: dict[str, float] | None,
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for coupled APACHE/927 interpolation."""
    idx = 0
    u_blk = rest_blocks[idx] if has_uv else None
    if has_uv:
        idx += 1
    v_blk = rest_blocks[idx] if has_uv else None
    if has_uv:
        idx += 1
    q_blk = rest_blocks[idx] if has_q else None
    if has_q:
        idx += 1
    tracer_blks = rest_blocks[idx : idx + n_tracers]
    idx += n_tracers
    tps_blk = rest_blocks[idx] if has_target_ps else None
    if has_target_ps:
        idx += 1
    oro1_blk = rest_blocks[idx] if has_oro1 else None
    if has_oro1:
        idx += 1
    oro2_blk = rest_blocks[idx] if has_oro2 else None

    n_out = 1 + (2 if has_uv else 0) + (1 if has_q else 0) + n_tracers
    out_shape = t_block.shape[:v_axis] + (nout,) + t_block.shape[v_axis + 1 :]
    if t_block.size == 0 or nout < 1:
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            ps_block,
            nlev=t_block.shape[v_axis],
            nout=nout,
            target_ak=target_ak,
            target_bk=target_bk,
            target_ps_block=tps_blk,
            pressure_levels=target_levels,
        )
        return np.empty((n_out, *out_shape), dtype=work_dtype)

    with scoped_threads(num_threads):
        t_flat = _flatten_block_vertical(t_block, v_axis, work_dtype)
        ps_flat = _flatten_block_surface(ps_block)
        tps_flat = ps_flat if tps_blk is None else _flatten_block_surface(tps_blk)
        oro1_flat = None if oro1_blk is None else _flatten_block_surface(oro1_blk)
        oro2_flat = None if oro2_blk is None else _flatten_block_surface(oro2_blk)
        u_flat = (
            None
            if u_blk is None
            else _flatten_block_vertical(u_blk, v_axis, work_dtype)
        )
        v_flat = (
            None
            if v_blk is None
            else _flatten_block_vertical(v_blk, v_axis, work_dtype)
        )
        q_flat = (
            None
            if q_blk is None
            else _flatten_block_vertical(q_blk, v_axis, work_dtype)
        )
        tr_flats = (
            [_flatten_block_vertical(tb, v_axis, work_dtype) for tb in tracer_blks]
            if n_tracers > 0
            else None
        )
        tc = coerce_constants(constants_dict) if constants_dict is not None else None
        native = get_native_module()
        kwargs: dict[str, Any] = {
            "u": u_flat,
            "v": v_flat,
            "q": q_flat,
            "tracers": tr_flats,
            "target_ps": tps_flat,
            "source_orography": oro1_flat,
            "target_orography": oro2_flat,
            "enable_lescale": bool(lescale),
            "pdpblc": float(pdpblc),
            "use_ctstar": bool(use_ctstar),
            "constants": tc,
        }
        if target_levels is not None:
            kwargs["target_levels"] = target_levels
        else:
            kwargs["target_ak"] = target_ak
            kwargs["target_bk"] = target_bk
        nt, nu, nv, nq, ntrs = native.apache_remap_927(
            t_flat, ak, bk, ps_flat, **kwargs
        )

    out_arrays = [_unflatten_block_vertical(nt, t_block.shape, v_axis, nout)]
    if has_uv:
        assert nu is not None and nv is not None
        out_arrays.append(_unflatten_block_vertical(nu, t_block.shape, v_axis, nout))
        out_arrays.append(_unflatten_block_vertical(nv, t_block.shape, v_axis, nout))
    if has_q:
        assert nq is not None
        out_arrays.append(_unflatten_block_vertical(nq, t_block.shape, v_axis, nout))
    for tr_arr in ntrs:
        out_arrays.append(
            _unflatten_block_vertical(tr_arr, t_block.shape, v_axis, nout)
        )
    return np.stack(out_arrays, axis=0)


def _lazy_identity_block(
    val_block: np.ndarray,
    ps_block: np.ndarray,
    *,
    ak: np.ndarray,
    bk: np.ndarray,
    out_dtype: np.dtype[Any] | None = None,
) -> np.ndarray:
    """Pure, pickleable block callback for CDCONF='M' identity model-level copy."""
    ps_vals = np.asarray(ps_block, dtype=np.float64)
    invalid = validate_hybrid_ab_tolerant(ak, bk, ps_vals)
    target_dtype = (
        _block_float_dtype(val_block) if out_dtype is None else np.dtype(out_dtype)
    )
    out = np.array(val_block, dtype=target_dtype, copy=True)
    if out.size > 0 and np.any(invalid):
        np.copyto(out, np.nan, where=invalid)
    return out


def _view_block_strided_3d(
    arr: np.ndarray, v_axis: int, dtype: np.dtype[Any]
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    outer_shape = arr.shape[:v_axis]
    nlev = arr.shape[v_axis]
    inner_shape = arr.shape[v_axis + 1 :]
    n_outer = 1
    for d in outer_shape:
        n_outer *= int(d)
    n_inner = 1
    for d in inner_shape:
        n_inner *= int(d)
    contig = (
        arr
        if (arr.dtype == dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=dtype)
    )
    return contig.reshape((n_outer, nlev, n_inner)), outer_shape, inner_shape


def _validate_conservative_lazy_geometry(
    *,
    nlev: int,
    nout: int,
    src_mode: str,
    ak_src: np.ndarray | None,
    bk_src: np.ndarray | None,
    ps_src_blk: np.ndarray | None,
    p_src_1d: np.ndarray | None,
    tgt_mode: str,
    ak_tgt: np.ndarray | None,
    bk_tgt: np.ndarray | None,
    ps_tgt_blk: np.ndarray | None,
    p_tgt_1d: np.ndarray | None,
) -> None:
    if nlev < 1 or nout < 1:
        raise ValueError(
            f"conservative_remap requires positive dimensions, got nlev={nlev}, nout={nout}"
        )
    if src_mode == "hybrid":
        _validate_lazy_hybrid_geometry(ak_src, bk_src, ps_src_blk, min_nlev=1)
    elif p_src_1d is not None:
        validate_half_levels_1d(p_src_1d, "p_half_src", "half-level pressures")
    if tgt_mode == "hybrid":
        t_ps = ps_tgt_blk if ps_tgt_blk is not None else ps_src_blk
        _validate_lazy_hybrid_geometry(ak_tgt, bk_tgt, t_ps, min_nlev=1)
    elif p_tgt_1d is not None:
        validate_half_levels_1d(p_tgt_1d, "p_half_tgt", "half-level pressures")


def _lazy_conservative_block(
    val_block: np.ndarray,
    *aux_blocks: np.ndarray,
    v_axis: int,
    nout: int,
    out_dtype: np.dtype[Any],
    kernel_name: str,
    src_mode: str,
    ak_src: np.ndarray | None,
    bk_src: np.ndarray | None,
    p_src_1d: np.ndarray | None,
    has_ps_src: bool,
    has_p_src_nd: bool,
    has_p_src_1d_lazy: bool,
    tgt_mode: str,
    ak_tgt: np.ndarray | None,
    bk_tgt: np.ndarray | None,
    p_tgt_1d: np.ndarray | None,
    has_ps_tgt: bool,
    has_p_tgt_nd: bool,
    has_p_tgt_1d_lazy: bool,
    canonical_method: str,
    out_of_bounds: str,
    positive_definite: bool,
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for conservative vertical remapping."""
    idx = 0
    ps_src_blk = aux_blocks[idx] if has_ps_src else None
    if has_ps_src:
        idx += 1
    p_src_nd_blk = aux_blocks[idx] if has_p_src_nd else None
    if has_p_src_nd:
        idx += 1
    p_src_1d_blk = aux_blocks[idx] if has_p_src_1d_lazy else None
    if has_p_src_1d_lazy:
        idx += 1
    ps_tgt_blk = aux_blocks[idx] if has_ps_tgt else None
    if has_ps_tgt:
        idx += 1
    p_tgt_nd_blk = aux_blocks[idx] if has_p_tgt_nd else None
    if has_p_tgt_nd:
        idx += 1
    p_tgt_1d_blk = aux_blocks[idx] if has_p_tgt_1d_lazy else None

    out_shape = val_block.shape[:v_axis] + (nout,) + val_block.shape[v_axis + 1 :]
    if val_block.size == 0 or nout < 1:
        _validate_conservative_lazy_geometry(
            nlev=val_block.shape[v_axis],
            nout=nout,
            src_mode=src_mode,
            ak_src=ak_src,
            bk_src=bk_src,
            ps_src_blk=ps_src_blk,
            p_src_1d=p_src_1d,
            tgt_mode=tgt_mode,
            ak_tgt=ak_tgt,
            bk_tgt=bk_tgt,
            ps_tgt_blk=ps_tgt_blk,
            p_tgt_1d=p_tgt_1d,
        )
        return np.empty(out_shape, dtype=out_dtype)

    with scoped_threads(num_threads):
        vals_3d, outer_shape, inner_shape = _view_block_strided_3d(
            val_block, v_axis, out_dtype
        )
        if src_mode == "hybrid":
            assert ps_src_blk is not None
            src_args: tuple[Any, ...] = (
                ak_src,
                bk_src,
                _flatten_block_surface(ps_src_blk),
            )
        elif p_src_nd_blk is not None:
            p_dt = (
                np.dtype(np.float32)
                if p_src_nd_blk.dtype == np.float32
                else np.dtype(np.float64)
            )
            src_args = (_view_block_strided_3d(p_src_nd_blk, v_axis, p_dt)[0],)
        elif p_src_1d_blk is not None:
            p_dt = (
                np.dtype(np.float32)
                if p_src_1d_blk.dtype == np.float32
                else np.dtype(np.float64)
            )
            src_args = (np.ascontiguousarray(p_src_1d_blk.reshape(-1), dtype=p_dt),)
        else:
            src_args = (p_src_1d,)

        if tgt_mode == "hybrid":
            ps_t_flat = (
                None if ps_tgt_blk is None else _flatten_block_surface(ps_tgt_blk)
            )
            tgt_args: tuple[Any, ...] = (ak_tgt, bk_tgt, ps_t_flat)
        elif p_tgt_nd_blk is not None:
            p_dt = (
                np.dtype(np.float32)
                if p_tgt_nd_blk.dtype == np.float32
                else np.dtype(np.float64)
            )
            tgt_args = (_view_block_strided_3d(p_tgt_nd_blk, v_axis, p_dt)[0],)
        elif p_tgt_1d_blk is not None:
            p_dt = (
                np.dtype(np.float32)
                if p_tgt_1d_blk.dtype == np.float32
                else np.dtype(np.float64)
            )
            tgt_args = (np.ascontiguousarray(p_tgt_1d_blk.reshape(-1), dtype=p_dt),)
        else:
            tgt_args = (p_tgt_1d,)

        fn = load_native_fn(kernel_name)
        native_out = fn(
            vals_3d,
            *src_args,
            *tgt_args,
            canonical_method,
            out_of_bounds,
            positive_definite,
        )
    return native_out.reshape(outer_shape + (nout,) + inner_shape)


def map_lazy_target_pressures(
    *,
    reference_obj: Any,
    v_axis: int,
    surface_pressure: Any,
    ak: np.ndarray,
    bk: np.ndarray,
    nout: int,
    spec: TargetPressureSpec,
    aux_items: Sequence[tuple[Any, bool]] = (),
) -> Any:
    """Build one shared lazy float64 Dask target-pressure array via ``map_blocks``."""
    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(
        reference_obj, v_axis, ((surface_pressure, False), *aux_items)
    )
    if _has_zero_chunk_axis(aligned_aux[0]):
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            None,
            nlev=int(primary.shape[v_axis]),
            nout=int(nout),
            spec=spec,
        )
    out_chunks = non_v_chunks[:v_axis] + ((int(nout),),) + non_v_chunks[v_axis:]
    return map_blocks_with_context(
        _lazy_target_pressures_block,
        *aligned_aux,
        v_axis=v_axis,
        nout=int(nout),
        ak=ak,
        bk=bk,
        spec=spec,
        num_threads=active_num_threads(),
        dtype=np.dtype(np.float64),
        chunks=out_chunks,
        meta=np.empty((), dtype=np.float64),
    )


def map_lazy_scalar_interp(
    obj: Any,
    *,
    v_axis: int,
    surface_pressure: Any,
    ak: np.ndarray,
    bk: np.ndarray,
    nout: int,
    work_dtype: np.dtype[Any],
    kernel_name: str,
    spec: TargetPressureSpec,
    aux_items: Sequence[tuple[Any, bool]] = (),
    constants: Any = None,
    target_pressures: Any = None,
) -> Any:
    """Build a lazy Dask array for scalar vertical interpolation via ``map_blocks``."""
    has_precomputed_tp = target_pressures is not None
    align_items: Sequence[tuple[Any, bool]] = (
        ((surface_pressure, False), (target_pressures, True))
        if has_precomputed_tp
        else ((surface_pressure, False), *aux_items)
    )
    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(obj, v_axis, align_items)
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            None,
            nlev=int(primary.shape[v_axis]),
            nout=int(nout),
            spec=None if has_precomputed_tp else spec,
        )
    out_chunks = non_v_chunks[:v_axis] + ((int(nout),),) + non_v_chunks[v_axis:]
    return map_blocks_with_context(
        _lazy_scalar_block,
        primary,
        *aligned_aux,
        v_axis=v_axis,
        nout=int(nout),
        ak=ak,
        bk=bk,
        work_dtype=work_dtype,
        kernel_name=kernel_name,
        spec=spec,
        constants_dict=serialize_constants(constants),
        num_threads=active_num_threads(),
        has_precomputed_tp=has_precomputed_tp,
        dtype=work_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=work_dtype),
    )


def map_lazy_wind_pair_interp(
    u: Any,
    v: Any,
    *,
    v_axis: int,
    surface_pressure: Any,
    ak: np.ndarray,
    bk: np.ndarray,
    nout: int,
    work_dtype: np.dtype[Any],
    kernel_name: str,
    spec: TargetPressureSpec,
    aux_items: Sequence[tuple[Any, bool]] = (),
    target_pressures: Any = None,
) -> tuple[Any, Any]:
    """Build two lazy Dask arrays sharing a single coupled ``PPUV`` block graph."""
    has_precomputed_tp = target_pressures is not None
    align_items: Sequence[tuple[Any, bool]] = (
        ((v, True), (surface_pressure, False), (target_pressures, True))
        if has_precomputed_tp
        else ((v, True), (surface_pressure, False), *aux_items)
    )
    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(u, v_axis, align_items)
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            None,
            nlev=int(primary.shape[v_axis]),
            nout=int(nout),
            spec=None if has_precomputed_tp else spec,
        )
    out_chunks = non_v_chunks[:v_axis] + ((int(nout),),) + non_v_chunks[v_axis:]
    stacked = map_blocks_with_context(
        _lazy_wind_pair_block,
        primary,
        *aligned_aux,
        v_axis=v_axis,
        nout=int(nout),
        ak=ak,
        bk=bk,
        work_dtype=work_dtype,
        kernel_name=kernel_name,
        spec=spec,
        num_threads=active_num_threads(),
        has_precomputed_tp=has_precomputed_tp,
        dtype=work_dtype,
        chunks=((2,), *out_chunks),
        new_axis=0,
        meta=np.empty((), dtype=work_dtype),
    )
    return stacked[0], stacked[1]


def map_lazy_geopotential_interp(
    temperature: Any,
    *,
    specific_humidity: Any | None,
    surface_pressure: Any,
    orography_geopotential: Any,
    v_axis: int,
    ak: np.ndarray,
    bk: np.ndarray,
    nout: int,
    height: bool,
    out_dtype: np.dtype[Any],
    kernel_name: str,
    spec: TargetPressureSpec,
    aux_items: Sequence[tuple[Any, bool]] = (),
    constants: Any = None,
    extrap_config: dict[str, Any] | None = None,
    target_pressures: Any = None,
) -> Any:
    """Build a lazy Dask array for ``PPGEOP`` geopotential/height interpolation."""
    has_precomputed_tp = target_pressures is not None
    items: list[tuple[Any, bool]] = [
        (surface_pressure, False),
        (orography_geopotential, False),
    ]
    has_q = specific_humidity is not None
    if has_q:
        items.append((specific_humidity, True))
    if has_precomputed_tp:
        items.append((target_pressures, True))
    else:
        items.extend(aux_items)

    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(temperature, v_axis, items)
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            None,
            nlev=int(primary.shape[v_axis]),
            nout=int(nout),
            spec=None if has_precomputed_tp else spec,
        )
    out_chunks = non_v_chunks[:v_axis] + ((int(nout),),) + non_v_chunks[v_axis:]
    return map_blocks_with_context(
        _lazy_geopotential_block,
        primary,
        *aligned_aux,
        has_q=has_q,
        v_axis=v_axis,
        nout=int(nout),
        ak=ak,
        bk=bk,
        height=bool(height),
        out_dtype=out_dtype,
        kernel_name=kernel_name,
        spec=spec,
        constants_dict=serialize_constants(constants),
        extrap_config=extrap_config,
        num_threads=active_num_threads(),
        has_precomputed_tp=has_precomputed_tp,
        dtype=out_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=out_dtype),
    )


def map_lazy_apache_coupled(
    t: Any,
    *,
    v_axis: int,
    u: Any | None,
    v: Any | None,
    q: Any | None,
    tracers: Sequence[Any],
    surface_pressure: Any,
    target_surface_pressure: Any | None,
    source_orography: Any | None,
    target_orography: Any | None,
    ak: np.ndarray,
    bk: np.ndarray,
    nout: int,
    work_dtype: np.dtype[Any],
    target_levels: np.ndarray | None = None,
    target_ak: np.ndarray | None = None,
    target_bk: np.ndarray | None = None,
    lescale: bool = False,
    pdpblc: float = 0.0,
    use_ctstar: bool = False,
    constants: Any = None,
) -> list[Any]:
    """Build lazy Dask arrays for coupled APACHE/927 interpolation evaluated once per chunk."""
    has_uv = u is not None and v is not None
    has_q = q is not None
    has_target_ps = target_surface_pressure is not None
    has_oro1 = source_orography is not None
    has_oro2 = target_orography is not None

    items: list[tuple[Any, bool]] = [(surface_pressure, False)]
    if has_uv:
        items.append((u, True))
        items.append((v, True))
    if has_q:
        items.append((q, True))
    for tr in tracers:
        items.append((tr, True))
    if has_target_ps:
        items.append((target_surface_pressure, False))
    if has_oro1:
        items.append((source_orography, False))
    if has_oro2:
        items.append((target_orography, False))

    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(t, v_axis, items)
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            None,
            nlev=int(primary.shape[v_axis]),
            nout=int(nout),
            target_ak=target_ak,
            target_bk=target_bk,
            pressure_levels=target_levels,
        )
    out_chunks = non_v_chunks[:v_axis] + ((int(nout),),) + non_v_chunks[v_axis:]
    n_out = 1 + (2 if has_uv else 0) + (1 if has_q else 0) + len(tracers)
    stacked = map_blocks_with_context(
        _lazy_apache_block,
        primary,
        *aligned_aux,
        v_axis=v_axis,
        nout=int(nout),
        has_uv=has_uv,
        has_q=has_q,
        n_tracers=len(tracers),
        has_target_ps=has_target_ps,
        has_oro1=has_oro1,
        has_oro2=has_oro2,
        ak=ak,
        bk=bk,
        target_levels=target_levels,
        target_ak=target_ak,
        target_bk=target_bk,
        work_dtype=work_dtype,
        lescale=bool(lescale),
        pdpblc=float(pdpblc),
        use_ctstar=bool(use_ctstar),
        constants_dict=serialize_constants(constants),
        num_threads=active_num_threads(),
        dtype=work_dtype,
        chunks=((n_out,), *out_chunks),
        new_axis=0,
        meta=np.empty((), dtype=work_dtype),
    )
    return [stacked[i] for i in range(n_out)]


def map_lazy_model_level_identity(
    obj: Any,
    *,
    v_axis: int,
    surface_pressure: Any,
    ak: np.ndarray,
    bk: np.ndarray,
    work_dtype: np.dtype[Any] | None = None,
) -> Any:
    """Build a lazy Dask array for CDCONF='M' identity copy with per-block validation."""
    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(
        obj, v_axis, ((surface_pressure, False),)
    )
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(ak, bk, None, min_nlev=1)
    target_dtype = (
        _block_float_dtype(primary) if work_dtype is None else np.dtype(work_dtype)
    )
    out_chunks = (
        non_v_chunks[:v_axis] + (primary.chunks[v_axis],) + non_v_chunks[v_axis:]
    )
    return map_blocks_with_context(
        _lazy_identity_block,
        primary,
        aligned_aux[0],
        ak=ak,
        bk=bk,
        out_dtype=target_dtype,
        dtype=target_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=target_dtype),
    )


def map_lazy_conservative_remap(
    values: Any,
    *,
    v_axis: int,
    nout: int,
    out_dtype: np.dtype[Any],
    kernel_name: str,
    src_mode: str,
    ak_src: np.ndarray | None,
    bk_src: np.ndarray | None,
    ps_src: Any | None,
    p_src_1d: bool,
    p_src_obj: Any | None,
    tgt_mode: str,
    ak_tgt: np.ndarray | None,
    bk_tgt: np.ndarray | None,
    ps_tgt: Any | None,
    p_tgt_1d: bool,
    p_tgt_obj: Any | None,
    canonical_method: str,
    out_of_bounds: str,
    positive_definite: bool,
) -> Any:
    """Build a lazy Dask array for conservative vertical remapping via ``map_blocks``."""
    items: list[tuple[Any, bool]] = []
    has_ps_src = src_mode == "hybrid" and ps_src is not None
    if has_ps_src:
        items.append((ps_src, False))
    has_p_src_nd = src_mode == "pressures" and not p_src_1d and p_src_obj is not None
    if has_p_src_nd:
        items.append((p_src_obj, True))
    has_p_src_1d_lazy = (
        src_mode == "pressures"
        and p_src_1d
        and p_src_obj is not None
        and has_lazy_input(p_src_obj)
    )
    has_ps_tgt = tgt_mode == "hybrid" and ps_tgt is not None
    if has_ps_tgt:
        items.append((ps_tgt, False))
    has_p_tgt_nd = tgt_mode == "pressures" and not p_tgt_1d and p_tgt_obj is not None
    if has_p_tgt_nd:
        items.append((p_tgt_obj, True))
    has_p_tgt_1d_lazy = (
        tgt_mode == "pressures"
        and p_tgt_1d
        and p_tgt_obj is not None
        and has_lazy_input(p_tgt_obj)
    )

    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(values, v_axis, items)

    def _broadcast_1d_lazy(p_obj: Any) -> Any:
        raw = _extract_raw_data(p_obj)
        if len(raw.chunks[0]) > 1:
            raw = raw.rechunk({0: -1})
        if primary.ndim == 1:
            return raw
        return raw[
            tuple(slice(None) if i == v_axis else None for i in range(primary.ndim))
        ]

    ordered_aux: list[Any] = []
    idx = 0
    if has_ps_src:
        ordered_aux.append(aligned_aux[idx])
        idx += 1
    if has_p_src_nd:
        ordered_aux.append(aligned_aux[idx])
        idx += 1
    if has_p_src_1d_lazy:
        ordered_aux.append(_broadcast_1d_lazy(p_src_obj))
    if has_ps_tgt:
        ordered_aux.append(aligned_aux[idx])
        idx += 1
    if has_p_tgt_nd:
        ordered_aux.append(aligned_aux[idx])
        idx += 1
    if has_p_tgt_1d_lazy:
        ordered_aux.append(_broadcast_1d_lazy(p_tgt_obj))

    out_chunks = non_v_chunks[:v_axis] + ((int(nout),),) + non_v_chunks[v_axis:]
    if _has_zero_chunk_axis(primary):
        _validate_conservative_lazy_geometry(
            nlev=int(primary.shape[v_axis]),
            nout=int(nout),
            src_mode=src_mode,
            ak_src=ak_src,
            bk_src=bk_src,
            ps_src_blk=None,
            p_src_1d=(
                p_src_obj
                if (src_mode == "pressures" and p_src_1d and not has_p_src_1d_lazy)
                else None
            ),
            tgt_mode=tgt_mode,
            ak_tgt=ak_tgt,
            bk_tgt=bk_tgt,
            ps_tgt_blk=None,
            p_tgt_1d=(
                p_tgt_obj
                if (tgt_mode == "pressures" and p_tgt_1d and not has_p_tgt_1d_lazy)
                else None
            ),
        )
    return map_blocks_with_context(
        _lazy_conservative_block,
        primary,
        *ordered_aux,
        v_axis=v_axis,
        nout=int(nout),
        out_dtype=out_dtype,
        kernel_name=kernel_name,
        src_mode=src_mode,
        ak_src=ak_src,
        bk_src=bk_src,
        p_src_1d=(
            p_src_obj
            if (src_mode == "pressures" and p_src_1d and not has_p_src_1d_lazy)
            else None
        ),
        has_ps_src=has_ps_src,
        has_p_src_nd=has_p_src_nd,
        has_p_src_1d_lazy=has_p_src_1d_lazy,
        tgt_mode=tgt_mode,
        ak_tgt=ak_tgt,
        bk_tgt=bk_tgt,
        p_tgt_1d=(
            p_tgt_obj
            if (tgt_mode == "pressures" and p_tgt_1d and not has_p_tgt_1d_lazy)
            else None
        ),
        has_ps_tgt=has_ps_tgt,
        has_p_tgt_nd=has_p_tgt_nd,
        has_p_tgt_1d_lazy=has_p_tgt_1d_lazy,
        canonical_method=canonical_method,
        out_of_bounds=out_of_bounds,
        positive_definite=bool(positive_definite),
        num_threads=active_num_threads(),
        dtype=out_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=out_dtype),
    )


def _lazy_rh_block(
    t_block: np.ndarray,
    q_block: np.ndarray,
    *aux_blocks: np.ndarray,
    v_axis: int,
    out_dtype: np.dtype[Any],
    has_p_nd: bool,
    has_ps: bool,
    p_1d: np.ndarray | None,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    water_only: bool,
    clip: bool,
    rh_min: float,
    rh_max: float,
    constants_dict: dict[str, float] | None,
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for ``GPRH`` relative humidity diagnostics."""
    if t_block.size == 0:
        if has_ps:
            _validate_lazy_hybrid_geometry(
                ak, bk, aux_blocks[0], nlev=t_block.shape[v_axis], min_nlev=1
            )
        elif not has_p_nd and p_1d is not None:
            validate_positive_finite_1d(p_1d, label="pressure levels")
        return np.empty(t_block.shape, dtype=out_dtype)
    nlev = t_block.shape[v_axis]
    with scoped_threads(num_threads):
        t_flat = _flatten_block_vertical(t_block, v_axis, out_dtype)
        q_flat = _flatten_block_vertical(q_block, v_axis, out_dtype)
        tc = coerce_constants(constants_dict) if constants_dict is not None else None
        rh_fn = load_native_fn("diagnose_relative_humidity")
        if has_p_nd:
            p_arg: Any = _flatten_block_vertical(
                aux_blocks[0], v_axis, np.dtype(np.float64)
            )
            ak_arg = None
            bk_arg = None
            ps_arg = None
        elif has_ps:
            p_arg = None
            ak_arg = ak
            bk_arg = bk
            ps_arg = _flatten_block_surface(aux_blocks[0])
        else:
            p_arg = p_1d
            ak_arg = None
            bk_arg = None
            ps_arg = None
        native_out = rh_fn(
            t_flat,
            q_flat,
            p_arg,
            ak_arg,
            bk_arg,
            ps_arg,
            bool(water_only),
            bool(clip),
            float(rh_min),
            float(rh_max),
            constants=tc,
        )
    return _unflatten_block_vertical(native_out, t_block.shape, v_axis, nlev)


def map_lazy_relative_humidity(
    temperature: Any,
    specific_humidity: Any,
    *,
    v_axis: int,
    out_dtype: np.dtype[Any],
    water_only: bool,
    clip: bool,
    rh_min: float,
    rh_max: float,
    constants: Any = None,
    p_1d: np.ndarray | None = None,
    p_nd: Any | None = None,
    ak: np.ndarray | None = None,
    bk: np.ndarray | None = None,
    ps: Any | None = None,
) -> Any:
    """Build a lazy Dask array for ``GPRH`` relative humidity via ``map_blocks``."""
    has_p_nd = p_nd is not None
    has_ps = ps is not None and not has_p_nd
    items: list[tuple[Any, bool]] = [(specific_humidity, True)]
    if has_p_nd:
        items.append((p_nd, True))
    elif has_ps:
        items.append((ps, False))

    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(temperature, v_axis, items)
    if _has_zero_chunk_axis(primary):
        if has_ps:
            _validate_lazy_hybrid_geometry(
                ak, bk, None, nlev=int(primary.shape[v_axis]), min_nlev=1
            )
        elif not has_p_nd and p_1d is not None:
            validate_positive_finite_1d(p_1d, label="pressure levels")
    out_chunks = (
        non_v_chunks[:v_axis] + (primary.chunks[v_axis],) + non_v_chunks[v_axis:]
    )
    return map_blocks_with_context(
        _lazy_rh_block,
        primary,
        *aligned_aux,
        v_axis=v_axis,
        out_dtype=out_dtype,
        has_p_nd=has_p_nd,
        has_ps=has_ps,
        p_1d=p_1d,
        ak=ak,
        bk=bk,
        water_only=bool(water_only),
        clip=bool(clip),
        rh_min=float(rh_min),
        rh_max=float(rh_max),
        constants_dict=serialize_constants(constants),
        num_threads=active_num_threads(),
        dtype=out_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=out_dtype),
    )


def _lazy_fpps_terrain_ps_block(
    t_block: np.ndarray,
    ps_block: np.ndarray,
    oro1_block: np.ndarray,
    oro2_block: np.ndarray,
    *rest_blocks: np.ndarray,
    v_axis: int,
    has_q: bool,
    ak: np.ndarray,
    bk: np.ndarray,
    constants_dict: dict[str, float] | None,
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for ``fpps_terrain_ps`` target surface pressure."""
    out_shape = t_block.shape[:v_axis] + t_block.shape[v_axis + 1 :]
    if t_block.size == 0:
        _validate_lazy_hybrid_geometry(ak, bk, ps_block, nlev=t_block.shape[v_axis])
        return np.empty(out_shape, dtype=np.float64)
    q_block = rest_blocks[0] if has_q else None
    in_dtype = (
        np.dtype(np.float32)
        if t_block.dtype == np.float32
        and (q_block is None or q_block.dtype == np.float32)
        else np.dtype(np.float64)
    )
    with scoped_threads(num_threads):
        t_flat = _flatten_block_vertical(t_block, v_axis, in_dtype)
        q_flat = (
            None
            if q_block is None
            else _flatten_block_vertical(q_block, v_axis, in_dtype)
        )
        ps_flat = _flatten_block_surface(ps_block)
        oro1_flat = _flatten_block_surface(oro1_block)
        oro2_flat = _flatten_block_surface(oro2_block)
        tc = coerce_constants(constants_dict) if constants_dict is not None else None
        ps_out = get_native_module().fpps_terrain_ps(
            t_flat,
            ak,
            bk,
            ps_flat,
            oro1_flat,
            oro2_flat,
            q=q_flat,
            constants=tc,
        )
    return np.asarray(ps_out, dtype=np.float64).reshape(out_shape)


def map_lazy_fpps_terrain_ps(
    temperature: Any,
    *,
    v_axis: int,
    q: Any | None,
    surface_pressure: Any,
    source_orography: Any,
    target_orography: Any,
    ak: np.ndarray,
    bk: np.ndarray,
    constants: Any = None,
) -> Any:
    """Build a lazy Dask surface-pressure array for changed-orography 927 ``fpps_terrain_ps``."""
    has_q = q is not None
    items: list[tuple[Any, bool]] = [
        (surface_pressure, False),
        (source_orography, False),
        (target_orography, False),
    ]
    if has_q:
        items.append((q, True))

    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(temperature, v_axis, items)
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(ak, bk, None, nlev=int(primary.shape[v_axis]))
    return map_blocks_with_context(
        _lazy_fpps_terrain_ps_block,
        primary,
        *aligned_aux,
        v_axis=v_axis,
        has_q=has_q,
        ak=ak,
        bk=bk,
        constants_dict=serialize_constants(constants),
        num_threads=active_num_threads(),
        drop_axis=v_axis,
        dtype=np.float64,
        chunks=non_v_chunks,
        meta=np.empty((), dtype=np.float64),
    )


def _map_vertical_blocks(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke ``dask.array.map_blocks`` through centralized context capture when available."""
    from .. import _resource_budget as rb

    mapper = getattr(rb, "map_blocks_with_context", None)
    if mapper is not None:
        return mapper(func, *args, **kwargs)
    import dask.array as da

    return da.map_blocks(func, *args, **kwargs)


def _lazy_ppvvel_block(
    vv_block: np.ndarray,
    ps_block: np.ndarray,
    *,
    v_axis: int,
    ak: np.ndarray,
    bk: np.ndarray,
    norm_levels: np.ndarray,
    omega_over_p: bool,
    out_dtype: np.dtype[Any],
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for ``pressure_ppvvel``."""
    nout = int(norm_levels.size)
    if vv_block.size == 0 or nout < 1:
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            ps_block,
            nlev=vv_block.shape[v_axis],
            nout=nout,
            pressure_levels=norm_levels,
        )
        out_shape = vv_block.shape[:v_axis] + (nout,) + vv_block.shape[v_axis + 1 :]
        return np.empty(out_shape, dtype=out_dtype)
    with scoped_threads(num_threads):
        v_flat = _flatten_block_vertical(vv_block, v_axis, out_dtype)
        ps_flat = _flatten_block_surface(ps_block)
        native = get_native_module().pressure_ppvvel(
            v_flat, ak, bk, ps_flat, norm_levels, bool(omega_over_p)
        )
    return _unflatten_block_vertical(
        np.asarray(native, dtype=out_dtype), vv_block.shape, v_axis, nout
    )


def map_lazy_ppvvel(
    vertical_velocity: Any,
    *,
    v_axis: int,
    surface_pressure: Any,
    ak: np.ndarray,
    bk: np.ndarray,
    norm_levels: np.ndarray,
    omega_over_p: bool,
    out_dtype: np.dtype[Any],
) -> Any:
    """Build a lazy Dask array for ``diagnose_vertical_velocity`` PPVVEL interpolation."""
    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(
        vertical_velocity, v_axis, [(surface_pressure, False)]
    )
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            None,
            nlev=int(primary.shape[v_axis]),
            nout=int(norm_levels.size),
            pressure_levels=norm_levels,
        )
    out_chunks = (
        non_v_chunks[:v_axis] + ((int(norm_levels.size),),) + non_v_chunks[v_axis:]
    )
    return _map_vertical_blocks(
        _lazy_ppvvel_block,
        primary,
        aligned_aux[0],
        v_axis=v_axis,
        ak=ak,
        bk=bk,
        norm_levels=norm_levels,
        omega_over_p=bool(omega_over_p),
        out_dtype=out_dtype,
        num_threads=active_num_threads(),
        dtype=out_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=out_dtype),
    )


def _lazy_convert_vertical_velocity_block(
    v_block: np.ndarray,
    t_block: np.ndarray,
    *rest_blocks: np.ndarray,
    v_axis: int,
    has_q: bool,
    mode: str,
    p_1d: np.ndarray | None,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    to_w: bool,
    out_dtype: np.dtype[Any],
    constants_dict: dict[str, float] | None,
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for hydrostatic ``omega <-> w`` conversion."""
    idx = 0
    q_block = rest_blocks[idx] if has_q else None
    if has_q:
        idx += 1
    ps_block = rest_blocks[idx] if mode == "hybrid" else None
    p_nd_block = rest_blocks[idx] if mode == "pressure_nd" else None
    if v_block.size == 0:
        if mode == "hybrid":
            _validate_lazy_hybrid_geometry(
                ak, bk, ps_block, nlev=v_block.shape[v_axis], min_nlev=1
            )
        elif mode == "pressure_1d" and p_1d is not None:
            validate_positive_finite_1d(p_1d, label="pressure levels")
        return np.empty(v_block.shape, dtype=out_dtype)

    with scoped_threads(num_threads):
        v_flat = _flatten_block_vertical(v_block, v_axis, out_dtype)
        t_flat = _flatten_block_vertical(t_block, v_axis, out_dtype)
        q_flat = (
            None
            if q_block is None
            else _flatten_block_vertical(q_block, v_axis, out_dtype)
        )
        tc = coerce_constants(constants_dict) if constants_dict is not None else None
        conv_fn = get_native_module().convert_vertical_velocity
        if mode == "hybrid":
            assert ps_block is not None
            native = conv_fn(
                v_flat,
                t_flat,
                q_flat,
                None,
                ak,
                bk,
                _flatten_block_surface(ps_block),
                bool(to_w),
                constants=tc,
            )
        else:
            p_arg = (
                p_1d
                if mode == "pressure_1d"
                else _flatten_block_vertical(
                    p_nd_block,  # type: ignore[arg-type]
                    v_axis,
                    np.dtype(np.float64),
                )
            )
            native = conv_fn(
                v_flat,
                t_flat,
                q_flat,
                p_arg,
                None,
                None,
                None,
                bool(to_w),
                constants=tc,
            )
    return _unflatten_block_vertical(
        np.asarray(native, dtype=out_dtype),
        v_block.shape,
        v_axis,
        v_block.shape[v_axis],
    )


def map_lazy_convert_vertical_velocity(
    vertical_velocity: Any,
    temperature: Any,
    *,
    v_axis: int,
    out_dtype: np.dtype[Any],
    to_w: bool,
    specific_humidity: Any | None = None,
    p_1d: np.ndarray | None = None,
    p_nd: Any | None = None,
    ak: np.ndarray | None = None,
    bk: np.ndarray | None = None,
    ps: Any | None = None,
    constants: Any = None,
) -> Any:
    """Build a lazy Dask array for hydrostatic ``omega <-> w`` conversion."""
    has_q = specific_humidity is not None
    if ps is not None:
        mode = "hybrid"
    elif p_nd is not None:
        mode = "pressure_nd"
    else:
        mode = "pressure_1d"

    items: list[tuple[Any, bool]] = [(temperature, True)]
    if has_q:
        items.append((specific_humidity, True))
    if mode == "hybrid":
        items.append((ps, False))
    elif mode == "pressure_nd":
        items.append((p_nd, True))

    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(
        vertical_velocity, v_axis, items
    )
    if _has_zero_chunk_axis(primary):
        if mode == "hybrid":
            _validate_lazy_hybrid_geometry(
                ak, bk, None, nlev=int(primary.shape[v_axis]), min_nlev=1
            )
        elif mode == "pressure_1d" and p_1d is not None:
            validate_positive_finite_1d(p_1d, label="pressure levels")
    out_chunks = (
        non_v_chunks[:v_axis] + (primary.chunks[v_axis],) + non_v_chunks[v_axis:]
    )
    return _map_vertical_blocks(
        _lazy_convert_vertical_velocity_block,
        primary,
        *aligned_aux,
        v_axis=v_axis,
        has_q=has_q,
        mode=mode,
        p_1d=p_1d,
        ak=ak,
        bk=bk,
        to_w=bool(to_w),
        out_dtype=out_dtype,
        constants_dict=serialize_constants(constants),
        num_threads=active_num_threads(),
        dtype=out_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=out_dtype),
    )


def _lazy_pp2dint_block(
    v_block: np.ndarray,
    ps_block: np.ndarray,
    *,
    v_axis: int,
    ak: np.ndarray,
    bk: np.ndarray,
    levels: np.ndarray,
    log_pressure: bool,
    out_dtype: np.dtype[Any],
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for ``pressure_pp2dint`` constant levels."""
    nout = int(levels.size)
    if v_block.size == 0 or nout < 1:
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            ps_block,
            nlev=v_block.shape[v_axis],
            nout=nout,
            pressure_levels=levels,
        )
        out_shape = v_block.shape[:v_axis] + (nout,) + v_block.shape[v_axis + 1 :]
        return np.empty(out_shape, dtype=out_dtype)
    with scoped_threads(num_threads):
        v_flat = _flatten_block_vertical(v_block, v_axis, out_dtype)
        ps_flat = _flatten_block_surface(ps_block)
        native = get_native_module().pressure_pp2dint(
            v_flat, ak, bk, ps_flat, levels, bool(log_pressure)
        )
    return _unflatten_block_vertical(
        np.asarray(native, dtype=out_dtype), v_block.shape, v_axis, nout
    )


def map_lazy_pp2dint(
    values: Any,
    *,
    v_axis: int,
    surface_pressure: Any,
    ak: np.ndarray,
    bk: np.ndarray,
    levels: np.ndarray,
    log_pressure: bool,
    out_dtype: np.dtype[Any],
) -> Any:
    """Build a lazy Dask array for ``pressure_pp2dint`` with constant ``levels``."""
    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(
        values, v_axis, [(surface_pressure, False)]
    )
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            None,
            nlev=int(primary.shape[v_axis]),
            nout=int(levels.size),
            pressure_levels=levels,
        )
    out_chunks = non_v_chunks[:v_axis] + ((int(levels.size),),) + non_v_chunks[v_axis:]
    return _map_vertical_blocks(
        _lazy_pp2dint_block,
        primary,
        aligned_aux[0],
        v_axis=v_axis,
        ak=ak,
        bk=bk,
        levels=levels,
        log_pressure=bool(log_pressure),
        out_dtype=out_dtype,
        num_threads=active_num_threads(),
        dtype=out_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=out_dtype),
    )


def _lazy_column_pp2dint_block(
    v_block: np.ndarray,
    ps_block: np.ndarray,
    tgt_block: np.ndarray,
    *,
    ak: np.ndarray,
    bk: np.ndarray,
    log_pressure: bool,
    out_dtype: np.dtype[Any],
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for ``column_pressure_pp2dint``."""
    nout = tgt_block.shape[-1]
    out_shape = v_block.shape[:-1] + (nout,)
    if v_block.size == 0 or tgt_block.size == 0 or nout < 1:
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            ps_block,
            nlev=v_block.shape[-1],
            nout=nout,
        )
        return np.empty(out_shape, dtype=out_dtype)
    with scoped_threads(num_threads):
        v_flat = _flatten_block_vertical(v_block, v_block.ndim - 1, out_dtype)
        ps_flat = _flatten_block_surface(ps_block)
        t_flat = _flatten_block_vertical(
            tgt_block, tgt_block.ndim - 1, np.dtype(np.float64)
        )
        native = get_native_module().column_pressure_pp2dint(
            v_flat, ak, bk, ps_flat, t_flat, bool(log_pressure)
        )
    return np.asarray(native, dtype=out_dtype).reshape(out_shape)


def map_lazy_column_pp2dint(
    values: Any,
    target_pressures: Any,
    *,
    v_axis: int,
    surface_pressure: Any,
    ak: np.ndarray,
    bk: np.ndarray,
    log_pressure: bool,
    out_dtype: np.dtype[Any],
) -> Any:
    """Build a lazy Dask array for ``pressure_pp2dint`` with per-column ``target_pressures``.

    The returned array always places the target pressure dimension last (``lead + (nout,)``).
    """
    import dask.array as da

    if is_dataarray(values):
        v_dim = values.dims[v_axis]
        lead_dims = tuple(d for d in values.dims if d != v_dim)
        values_last = (
            values if v_axis == values.ndim - 1 else values.transpose(*lead_dims, v_dim)
        )
    else:
        raw_values = _extract_raw_data(values)
        if v_axis == raw_values.ndim - 1:
            values_last = raw_values
        elif is_dask_array(raw_values):
            values_last = da.moveaxis(raw_values, v_axis, -1)
        else:
            values_last = np.moveaxis(raw_values, v_axis, -1)

    last_axis = values_last.ndim - 1
    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(
        values_last, last_axis, [(surface_pressure, False), (target_pressures, True)]
    )
    ps_aligned, tgt_aligned = aligned_aux
    if _has_zero_chunk_axis(primary) or _has_zero_chunk_axis(tgt_aligned):
        _validate_lazy_hybrid_geometry(
            ak,
            bk,
            None,
            nlev=int(primary.shape[last_axis]),
            nout=int(tgt_aligned.shape[-1]),
        )
    out_chunks = non_v_chunks + (tgt_aligned.chunks[-1],)
    return _map_vertical_blocks(
        _lazy_column_pp2dint_block,
        primary,
        ps_aligned,
        tgt_aligned,
        ak=ak,
        bk=bk,
        log_pressure=bool(log_pressure),
        out_dtype=out_dtype,
        num_threads=active_num_threads(),
        dtype=out_dtype,
        chunks=out_chunks,
        meta=np.empty((), dtype=out_dtype),
    )


def _lazy_srh_block(
    u_block: np.ndarray,
    v_block: np.ndarray,
    orog_block: np.ndarray,
    *rest_blocks: np.ndarray,
    v_axis: int,
    use_geop: bool,
    has_q: bool,
    has_p: bool,
    has_dp: bool,
    has_su: bool,
    has_sv: bool,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    top_height: float,
    resolved_motion: str,
    storm_motion_height: float,
    storm_deviation: float,
    bunkers_config: dict[str, Any] | None,
    out_dtype: np.dtype[Any],
    constants_dict: dict[str, float] | None,
    num_threads: int | None,
) -> np.ndarray:
    """Pure, pickleable block callback for ``diagnose_srh``."""
    idx = 0
    t_block = None
    q_block = None
    ps_block = None
    g_block = None
    p_block = None
    dp_block = None
    if not use_geop:
        t_block = rest_blocks[idx]
        idx += 1
        if has_q:
            q_block = rest_blocks[idx]
            idx += 1
        ps_block = rest_blocks[idx]
        idx += 1
    else:
        g_block = rest_blocks[idx]
        idx += 1
        if has_p:
            p_block = rest_blocks[idx]
            idx += 1
        if has_dp:
            dp_block = rest_blocks[idx]
            idx += 1
    su_block = rest_blocks[idx] if has_su else None
    if has_su:
        idx += 1
    sv_block = rest_blocks[idx] if has_sv else None

    out_shape = u_block.shape[:v_axis] + u_block.shape[v_axis + 1 :]
    if u_block.size == 0:
        if not use_geop:
            _validate_lazy_hybrid_geometry(ak, bk, ps_block, nlev=u_block.shape[v_axis])
        else:
            _validate_lazy_hybrid_geometry(None, None, None, nlev=u_block.shape[v_axis])
        return np.empty((3, *out_shape), dtype=out_dtype)

    with scoped_threads(num_threads):
        orog_flat = _flatten_block_surface(orog_block)
        su_flat = None if su_block is None else _flatten_block_surface(su_block)
        sv_flat = None if sv_block is None else _flatten_block_surface(sv_block)
        tc = coerce_constants(constants_dict) if constants_dict is not None else None
        fn = load_native_fn("diagnose_srh")
        if not use_geop:
            u_flat = _flatten_block_vertical(u_block, v_axis, out_dtype)
            v_flat = _flatten_block_vertical(v_block, v_axis, out_dtype)
            assert t_block is not None and ps_block is not None
            srh_r, su_r, sv_r = fn(
                u_flat,
                v_flat,
                orog_flat,
                _flatten_block_vertical(t_block, v_axis, out_dtype),
                None
                if q_block is None
                else _flatten_block_vertical(q_block, v_axis, out_dtype),
                ak,
                bk,
                _flatten_block_surface(ps_block),
                None,
                None,
                None,
                float(top_height),
                resolved_motion,
                float(storm_motion_height),
                su_flat,
                sv_flat,
                constants=tc,
                storm_deviation=float(storm_deviation),
                bunkers_config=bunkers_config,
            )
        else:
            assert g_block is not None
            u_flat = _flatten_block_vertical(
                u_block, v_axis, _block_float_dtype(u_block)
            )
            v_flat = _flatten_block_vertical(
                v_block, v_axis, _block_float_dtype(v_block)
            )
            srh_r, su_r, sv_r = fn(
                u_flat,
                v_flat,
                orog_flat,
                None,
                None,
                None,
                None,
                None,
                _flatten_block_vertical(g_block, v_axis, _block_float_dtype(g_block)),
                None
                if p_block is None
                else _flatten_block_vertical(
                    p_block, v_axis, _block_float_dtype(p_block)
                ),
                None
                if dp_block is None
                else _flatten_block_vertical(
                    dp_block, v_axis, _block_float_dtype(dp_block)
                ),
                float(top_height),
                resolved_motion,
                float(storm_motion_height),
                su_flat,
                sv_flat,
                constants=tc,
                storm_deviation=float(storm_deviation),
                bunkers_config=bunkers_config,
            )
    return np.stack(
        (
            np.asarray(srh_r, dtype=out_dtype).reshape(out_shape),
            np.asarray(su_r, dtype=out_dtype).reshape(out_shape),
            np.asarray(sv_r, dtype=out_dtype).reshape(out_shape),
        ),
        axis=0,
    )


def map_lazy_srh(
    u: Any,
    v: Any,
    *,
    v_axis: int,
    orography: Any,
    use_geop: bool,
    out_dtype: np.dtype[Any],
    top_height: float,
    resolved_motion: str,
    storm_motion_height: float,
    storm_deviation: float,
    bunkers_config: dict[str, Any] | None,
    constants: Any = None,
    temperature: Any | None = None,
    specific_humidity: Any | None = None,
    ak: np.ndarray | None = None,
    bk: np.ndarray | None = None,
    ps: Any | None = None,
    geopotential: Any | None = None,
    pressure: Any | None = None,
    delp_neg: Any | None = None,
    storm_u: Any | None = None,
    storm_v: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Build lazy Dask surface arrays ``(srh, storm_u, storm_v)`` for ``diagnose_srh``."""
    items: list[tuple[Any, bool]] = [(v, True), (orography, False)]
    has_q = specific_humidity is not None and not use_geop
    has_p = pressure is not None and use_geop
    has_dp = delp_neg is not None and use_geop
    has_su = storm_u is not None
    has_sv = storm_v is not None
    if not use_geop:
        assert temperature is not None and ps is not None
        items.append((temperature, True))
        if has_q:
            items.append((specific_humidity, True))
        items.append((ps, False))
    else:
        assert geopotential is not None
        items.append((geopotential, True))
        if has_p:
            items.append((pressure, True))
        if has_dp:
            items.append((delp_neg, True))
    if has_su:
        items.append((storm_u, False))
    if has_sv:
        items.append((storm_v, False))

    primary, aligned_aux, non_v_chunks = _align_lazy_inputs(u, v_axis, items)
    if _has_zero_chunk_axis(primary):
        _validate_lazy_hybrid_geometry(
            ak if not use_geop else None,
            bk if not use_geop else None,
            None,
            nlev=int(primary.shape[v_axis]),
        )
    stacked = map_blocks_with_context(
        _lazy_srh_block,
        primary,
        *aligned_aux,
        v_axis=v_axis,
        use_geop=bool(use_geop),
        has_q=has_q,
        has_p=has_p,
        has_dp=has_dp,
        has_su=has_su,
        has_sv=has_sv,
        ak=ak,
        bk=bk,
        top_height=float(top_height),
        resolved_motion=resolved_motion,
        storm_motion_height=float(storm_motion_height),
        storm_deviation=float(storm_deviation),
        bunkers_config=bunkers_config,
        out_dtype=out_dtype,
        constants_dict=serialize_constants(constants),
        num_threads=active_num_threads(),
        drop_axis=v_axis,
        new_axis=0,
        dtype=out_dtype,
        chunks=(3,) + non_v_chunks,
        meta=np.empty((), dtype=out_dtype),
    )
    return stacked[0], stacked[1], stacked[2]


__all__ = [
    "SHAREABLE_LAZY_TP_KINDS",
    "TargetPressureSpec",
    "has_lazy_input",
    "infer_lazy_non_v_chunks",
    "lazy_target_pressure_spec_key",
    "map_lazy_apache_coupled",
    "map_lazy_column_pp2dint",
    "map_lazy_conservative_remap",
    "map_lazy_convert_vertical_velocity",
    "map_lazy_fpps_terrain_ps",
    "map_lazy_geopotential_interp",
    "map_lazy_model_level_identity",
    "map_lazy_pp2dint",
    "map_lazy_ppvvel",
    "map_lazy_relative_humidity",
    "map_lazy_scalar_interp",
    "map_lazy_srh",
    "map_lazy_target_pressures",
    "map_lazy_wind_pair_interp",
    "serialize_constants",
]
