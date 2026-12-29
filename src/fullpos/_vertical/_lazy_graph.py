"""Vertical-chunk-preserving lazy task graph builders for vertical streaming operators.

Constructs deferred Dask task graphs without rechunking the vertical axis to a single
chunk and without importing ``dask``, ``xarray``, or ``pandas`` at module import time.
Each horizontal slab executes inside one worker task that streams vertical chunks
one-at-a-time into a native Rust ``Streaming*Accumulator`` and releases each chunk
immediately after ``acc.update(...)``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import active_num_threads, scoped_threads
from .._xarray_compat import is_dask_array, is_dataarray

if TYPE_CHECKING:
    import xarray as xr


class _DeferredRef:
    """Opaque picklable container holding a lazy array or DataArray without Dask unpacking.

    By intentionally omitting ``__dask_graph__`` and ``__dask_keys__``, ``dask.delayed``
    passes this reference straight into the slab worker task instead of eagerly
    materializing the full 3D column block before the task starts.
    """

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


def _prod(dims: Sequence[int]) -> int:
    out = 1
    for d in dims:
        out *= int(d)
    return out


def _eval_sync(obj: Any) -> Any:
    """Evaluate a lazy DataArray or Dask array synchronously inside a worker task."""
    if obj is None:
        return None
    if is_dataarray(obj):
        data = obj.data
        if is_dask_array(data):
            import dask

            return dask.compute(data, scheduler="synchronous")[0]
        return np.asarray(data)
    if is_dask_array(obj):
        import dask

        return dask.compute(obj, scheduler="synchronous")[0]
    return np.asarray(obj)


def _eval_pair_sync(a: Any, b: Any) -> tuple[Any, Any]:
    """Evaluate one or two lazy arrays together synchronously inside a worker task."""
    a_data = a.data if is_dataarray(a) else a
    b_data = b.data if (b is not None and is_dataarray(b)) else b
    a_lazy = a_data is not None and is_dask_array(a_data)
    b_lazy = b_data is not None and is_dask_array(b_data)
    if a_lazy and b_lazy:
        import dask

        ra, rb = dask.compute(a_data, b_data, scheduler="synchronous")
        return ra, rb
    return (
        _eval_sync(a_data) if a_data is not None else None,
        _eval_sync(b_data) if b_data is not None else None,
    )


def _reshape_chunk_strided(
    raw: np.ndarray,
    v_axis: int,
    dtype: np.dtype[Any],
    *,
    reverse_vertical: bool = False,
) -> np.ndarray:
    """Pack a raw vertical chunk into ``(n_outer, cl, n_inner)`` or ``(ncol, cl)``."""
    arr = np.asarray(raw)
    if reverse_vertical:
        arr = np.flip(arr, axis=v_axis)
    outer = _prod(arr.shape[:v_axis])
    inner = _prod(arr.shape[v_axis + 1 :])
    cl = arr.shape[v_axis]
    contig = (
        arr
        if (arr.dtype == dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=dtype)
    )
    if inner == 1:
        return contig.reshape((outer, cl))
    return contig.reshape((outer, cl, inner))


def _unflatten_output(
    native: np.ndarray,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    nout: int,
    out_dtype: np.dtype[Any],
) -> np.ndarray:
    """Restore ``(ncol, nout)`` native output to ``outer_shape + (nout,) + inner_shape``."""
    arr = (
        native
        if (isinstance(native, np.ndarray) and native.dtype == out_dtype)
        else np.asarray(native, dtype=out_dtype)
    )
    n_outer = _prod(outer_shape)
    n_inner = _prod(inner_shape)
    if n_inner == 1:
        return arr.reshape(outer_shape + (nout,) + inner_shape)
    moved = np.moveaxis(arr.reshape((n_outer, n_inner, nout)), -1, 1)
    return moved.reshape(outer_shape + (nout,) + inner_shape)


def _split_axis_chunks(size: int, step: int) -> tuple[int, ...]:
    if size == 0:
        return (0,)
    if step >= size:
        return (size,)
    full, rem = divmod(size, step)
    return (step,) * full + ((rem,) if rem else ())


def _chunk_bounds(chunk_sizes: Sequence[int]) -> tuple[tuple[int, int], ...]:
    bounds: list[tuple[int, int]] = []
    pos = 0
    for sz in chunk_sizes:
        end = pos + int(sz)
        bounds.append((pos, end))
        pos = end
    return tuple(bounds)


def _extract_dim_chunks(
    arrays: Sequence[Any],
    dim: str,
    size: int,
    lead_chunks: Mapping[str, int] | None,
) -> tuple[int, ...]:
    """Resolve output chunk sizes along one non-vertical dimension."""
    if lead_chunks is not None and dim in lead_chunks:
        raw_step = lead_chunks[dim]
        if raw_step is not None and raw_step != -1:
            return _split_axis_chunks(size, int(raw_step))
    for arr in arrays:
        if arr is None or not is_dataarray(arr):
            continue
        if dim not in arr.dims:
            continue
        da_chunks = getattr(arr, "chunks", None)
        if da_chunks is not None:
            c_tuple = tuple(int(c) for c in da_chunks[arr.dims.index(dim)])
            if c_tuple and sum(c_tuple) == size:
                return c_tuple
    return (size,)


def _extract_vertical_chunks(
    arrays: Sequence[Any],
    vdim: str,
    nlev: int,
    v_chunk_levels: int | None,
) -> tuple[int, ...]:
    """Resolve vertical chunk sizes aligned to storage chunks without vertical rechunking."""
    base_chunks: tuple[int, ...] | None = None
    for arr in arrays:
        if arr is None:
            continue
        if is_dataarray(arr) and vdim in arr.dims:
            da_chunks = getattr(arr, "chunks", None)
            if da_chunks is not None:
                c_tuple = tuple(int(c) for c in da_chunks[arr.dims.index(vdim)])
                if c_tuple and sum(c_tuple) == nlev:
                    base_chunks = c_tuple
                    break
        elif is_dask_array(arr):
            # Raw array caller passes axis separately; handled by caller.
            pass
    if base_chunks is None:
        if v_chunk_levels is not None and 0 < int(v_chunk_levels) < nlev:
            return _split_axis_chunks(nlev, int(v_chunk_levels))
        return (nlev,)
    if v_chunk_levels is not None and 0 < int(v_chunk_levels) < nlev:
        step = int(v_chunk_levels)
        refined: list[int] = []
        for sz in base_chunks:
            if sz > step:
                refined.extend(_split_axis_chunks(sz, step))
            else:
                refined.append(sz)
        return tuple(refined)
    return base_chunks


def _build_slab_specs(
    dims: tuple[str, ...],
    shape: tuple[int, ...],
    v_axis: int,
    non_v_chunks: list[tuple[int, ...]],
) -> tuple[tuple[int, ...], list[tuple[tuple[int, ...], dict[str, slice], tuple[int, ...], tuple[int, ...]]]]:
    """Build slab grid shape and per-slab ``(grid_idx, selection, outer_shape, inner_shape)``."""
    non_v_dims = [d for i, d in enumerate(dims) if i != v_axis]
    non_v_bounds = [_chunk_bounds(c) for c in non_v_chunks]
    grid_shape = tuple(len(c) for c in non_v_chunks)
    specs: list[tuple[tuple[int, ...], dict[str, slice], tuple[int, ...], tuple[int, ...]]] = []
    indices = list(np.ndindex(*grid_shape)) if grid_shape else [()]
    for nv_idx in indices:
        sel: dict[str, slice] = {}
        nv_shape: list[int] = []
        for d_i, dim_name in enumerate(non_v_dims):
            start, stop = non_v_bounds[d_i][nv_idx[d_i]]
            if not (start == 0 and stop == shape[d_i if d_i < v_axis else d_i + 1]):
                sel[dim_name] = slice(start, stop)
            nv_shape.append(stop - start)
        outer_shape = tuple(nv_shape[:v_axis])
        inner_shape = tuple(nv_shape[v_axis:])
        full_grid_idx = nv_idx[:v_axis] + (0,) + nv_idx[v_axis:]
        specs.append((full_grid_idx, sel, outer_shape, inner_shape))
    full_grid_shape = grid_shape[:v_axis] + (1,) + grid_shape[v_axis:]
    return full_grid_shape, specs


def _assemble_delayed_grid(grid: np.ndarray) -> Any:
    """Assemble an N-D object grid of delayed ``dask.array.Array`` tiles via ``da.block``."""
    import dask.array as da

    if grid.size == 1:
        return grid.reshape(-1)[0]
    return da.block(grid.tolist())


def _slice_lazy_da(obj: Any, selection: dict[str, slice]) -> Any:
    if obj is None or not selection or not is_dataarray(obj):
        return obj
    sub = {d: s for d, s in selection.items() if d in obj.dims}
    return obj.isel(sub) if sub else obj


def _slice_raw_array(arr: Any, non_v_slices: tuple[slice, ...], v_axis: int) -> Any:
    if arr is None:
        return None
    full_sl = non_v_slices[:v_axis] + (slice(None),) + non_v_slices[v_axis:]
    return arr[full_sl]


def _effective_hybrid_coeffs(
    ak: np.ndarray,
    bk: np.ndarray,
    *,
    is_rev: bool,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    ak_eff = np.asarray(ak[::-1] if is_rev else ak, dtype=np.float64)
    bk_eff = np.asarray(bk[::-1] if is_rev else bk, dtype=np.float64)
    if (
        mode != "ppgeop"
        and ak_eff.size > 0
        and float(ak_eff[0]) <= 0.0
        and float(bk_eff[0]) == 0.0
    ):
        ak_eff = ak_eff.copy()
        ak_eff[0] = 0.1
        if ak_eff.size > 1 and float(bk_eff[1]) == 0.0 and 0.0 < float(ak_eff[1]) <= ak_eff[0]:
            ak_eff[0] = 0.5 * float(ak_eff[1])
    return ak_eff, bk_eff


def _stream_pointwise_slab_worker(
    *,
    mode: str,
    ak: np.ndarray,
    bk: np.ndarray,
    is_rev_hint: bool,
    f0_ref: _DeferredRef,
    f1_ref: _DeferredRef | None,
    ps_ref: _DeferredRef,
    orog_ref: _DeferredRef | None,
    hybrid_dim: str,
    v_axis: int,
    nlev: int,
    nout: int,
    v_bounds: tuple[tuple[int, int], ...],
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    work_dtype: np.dtype[Any],
    selection: dict[str, slice],
    target_pressures_fn: Callable[..., np.ndarray],
    is_geop: bool,
    height: bool,
    g_val: float,
    constants: Any,
    extrap_config: dict[str, Any] | None,
    num_threads: int | None,
) -> Any:
    """Worker task: stream one horizontal slab's vertical chunks bottom-up one at a time."""
    from ._level_order import hybrid_levels_reversed
    from .streaming import StreamingVerticalInterpAccumulator

    ctx = scoped_threads(num_threads) if num_threads is not None else nullcontext()
    with ctx:
        ps_block = ps_ref.value
        ps_raw = _eval_sync(ps_block)
        ps_flat = np.ascontiguousarray(ps_raw, dtype=np.float64).reshape(-1)

        orog_block = None if orog_ref is None else orog_ref.value
        orog_flat = (
            None
            if orog_block is None
            else np.ascontiguousarray(_eval_sync(orog_block), dtype=np.float64).reshape(-1)
        )

        # Validate ordering against materialized slab surface pressure; uses graph-time hint otherwise.
        is_rev = hybrid_levels_reversed(ak, bk, ps_flat)
        _ = is_rev_hint
        ak_eff, bk_eff = _effective_hybrid_coeffs(ak, bk, is_rev=is_rev, mode=mode)

        f0_slab = f0_ref.value
        f1_slab = None if f1_ref is None else f1_ref.value
        if is_geop:
            tgt_p = target_pressures_fn(selection, f0_slab, ps_block, f1_slab, orog_block)
        else:
            tgt_p = target_pressures_fn(selection, ps_block, ps_flat)

        acc_kw: dict[str, Any] = {
            "orog": orog_flat,
            "extrapolate": True,
            "constants": constants,
            "input_itemsize": work_dtype.itemsize,
        }
        if extrap_config is not None:
            acc_kw["extrap_config"] = extrap_config
        acc = StreamingVerticalInterpAccumulator.hybrid(
            mode,
            ak_eff,
            bk_eff,
            ps_flat,
            tgt_p,
            **acc_kw,
        )

        # Iterate storage vertical chunks strictly bottom-up in accumulator coordinates,
        # holding at most one vertical chunk in memory at a time.
        ordered_bounds = v_bounds if is_rev else tuple(reversed(v_bounds))
        for raw_start, raw_stop in ordered_bounds:
            acc_ks = (nlev - raw_stop) if is_rev else raw_start
            acc_ke = (nlev - raw_start) if is_rev else raw_stop
            sub_sel = {hybrid_dim: slice(raw_start, raw_stop)}
            sub0 = f0_slab.isel(sub_sel)
            sub1 = None if f1_slab is None else f1_slab.isel(sub_sel)
            raw0, raw1 = _eval_pair_sync(sub0, sub1)
            b0 = _reshape_chunk_strided(raw0, v_axis, work_dtype, reverse_vertical=is_rev)
            b1 = (
                None
                if raw1 is None
                else _reshape_chunk_strided(raw1, v_axis, work_dtype, reverse_vertical=is_rev)
            )
            acc.update(acc_ks, acc_ke, b0, b1)
            del raw0, raw1, b0, b1

        native = acc.finalize(consume=True)
        if mode == "ppuv":
            u_nat, v_nat = native
            return (
                _unflatten_output(u_nat, outer_shape, inner_shape, nout, work_dtype),
                _unflatten_output(v_nat, outer_shape, inner_shape, nout, work_dtype),
            )
        if is_geop and height:
            native = (np.asarray(native, dtype=np.float64) / g_val).astype(work_dtype, copy=False)
        return _unflatten_output(native, outer_shape, inner_shape, nout, work_dtype)


def build_lazy_scalar_interp(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    nout: int,
    mode: str,
    target_pressures_fn: Callable[[dict[str, slice], xr.DataArray, np.ndarray], np.ndarray],
    work_dtype: np.dtype[Any],
    lead_chunks: Mapping[str, int] | None,
    v_chunk_levels: int | None,
    constants: Any = None,
    extra_arrays: Sequence[Any] = (),
) -> Any:
    """Build a vertical-chunk-preserving lazy Dask array for scalar vertical interpolation."""
    import dask
    import dask.array as da

    from ._level_order import hybrid_levels_reversed

    dims = tuple(str(d) for d in obj.dims)
    shape = tuple(int(s) for s in obj.shape)
    v_axis = dims.index(hybrid_dim)
    nlev = shape[v_axis]
    out_shape = tuple(nout if i == v_axis else shape[i] for i in range(len(dims)))

    probe_arrays = (obj, surface_pressure, *extra_arrays)
    non_v_chunks = [
        _extract_dim_chunks(probe_arrays, dims[i], shape[i], lead_chunks)
        for i in range(len(dims))
        if i != v_axis
    ]
    out_chunks = tuple(non_v_chunks[:v_axis]) + ((nout,),) + tuple(non_v_chunks[v_axis:])
    if any(s == 0 for s in out_shape):
        return da.empty(out_shape, chunks=out_chunks, dtype=work_dtype)

    v_chunks = _extract_vertical_chunks((obj, *extra_arrays), hybrid_dim, nlev, v_chunk_levels)
    v_bounds = _chunk_bounds(v_chunks)
    is_rev_hint = hybrid_levels_reversed(ak, bk, None)
    threads = active_num_threads()

    grid_shape, specs = _build_slab_specs(dims, shape, v_axis, non_v_chunks)
    grid = np.empty(grid_shape, dtype=object)
    meta = np.empty((0,) * len(dims), dtype=work_dtype)

    for grid_idx, sel, outer_shape, inner_shape in specs:
        tile_shape = outer_shape + (nout,) + inner_shape
        f0_slab = obj.isel(sel) if sel else obj
        ps_slab = _slice_lazy_da(surface_pressure, sel)
        delayed_tile = dask.delayed(_stream_pointwise_slab_worker)(
            mode=mode,
            ak=ak,
            bk=bk,
            is_rev_hint=is_rev_hint,
            f0_ref=_DeferredRef(f0_slab),
            f1_ref=None,
            ps_ref=_DeferredRef(ps_slab),
            orog_ref=None,
            hybrid_dim=hybrid_dim,
            v_axis=v_axis,
            nlev=nlev,
            nout=nout,
            v_bounds=v_bounds,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            work_dtype=work_dtype,
            selection=sel,
            target_pressures_fn=target_pressures_fn,
            is_geop=False,
            height=False,
            g_val=1.0,
            constants=constants,
            extrap_config=None,
            num_threads=threads,
        )
        grid[grid_idx] = da.from_delayed(delayed_tile, shape=tile_shape, dtype=work_dtype, meta=meta)

    return _assemble_delayed_grid(grid)


def build_lazy_wind_pair_interp(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    nout: int,
    target_pressures_fn: Callable[[dict[str, slice], xr.DataArray, np.ndarray], np.ndarray],
    work_dtype: np.dtype[Any],
    lead_chunks: Mapping[str, int] | None,
    v_chunk_levels: int | None,
    extra_arrays: Sequence[Any] = (),
) -> tuple[Any, Any]:
    """Build vertical-chunk-preserving lazy Dask arrays for paired ``(u, v)`` interpolation."""
    import dask
    import dask.array as da

    from ._level_order import hybrid_levels_reversed

    dims = tuple(str(d) for d in u.dims)
    shape = tuple(int(s) for s in u.shape)
    v_axis = dims.index(hybrid_dim)
    nlev = shape[v_axis]
    out_shape = tuple(nout if i == v_axis else shape[i] for i in range(len(dims)))

    probe_arrays = (u, v, surface_pressure, *extra_arrays)
    non_v_chunks = [
        _extract_dim_chunks(probe_arrays, dims[i], shape[i], lead_chunks)
        for i in range(len(dims))
        if i != v_axis
    ]
    out_chunks = tuple(non_v_chunks[:v_axis]) + ((nout,),) + tuple(non_v_chunks[v_axis:])
    if any(s == 0 for s in out_shape):
        empty_u = da.empty(out_shape, chunks=out_chunks, dtype=work_dtype)
        empty_v = da.empty(out_shape, chunks=out_chunks, dtype=work_dtype)
        return empty_u, empty_v

    v_chunks = _extract_vertical_chunks((u, v, *extra_arrays), hybrid_dim, nlev, v_chunk_levels)
    v_bounds = _chunk_bounds(v_chunks)
    is_rev_hint = hybrid_levels_reversed(ak, bk, None)
    threads = active_num_threads()

    grid_shape, specs = _build_slab_specs(dims, shape, v_axis, non_v_chunks)
    u_grid = np.empty(grid_shape, dtype=object)
    v_grid = np.empty(grid_shape, dtype=object)
    meta = np.empty((0,) * len(dims), dtype=work_dtype)

    for grid_idx, sel, outer_shape, inner_shape in specs:
        tile_shape = outer_shape + (nout,) + inner_shape
        u_slab = u.isel(sel) if sel else u
        v_slab = v.isel(sel) if sel else v
        ps_slab = _slice_lazy_da(surface_pressure, sel)
        d_u, d_v = dask.delayed(_stream_pointwise_slab_worker, nout=2)(
            mode="ppuv",
            ak=ak,
            bk=bk,
            is_rev_hint=is_rev_hint,
            f0_ref=_DeferredRef(u_slab),
            f1_ref=_DeferredRef(v_slab),
            ps_ref=_DeferredRef(ps_slab),
            orog_ref=None,
            hybrid_dim=hybrid_dim,
            v_axis=v_axis,
            nlev=nlev,
            nout=nout,
            v_bounds=v_bounds,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            work_dtype=work_dtype,
            selection=sel,
            target_pressures_fn=target_pressures_fn,
            is_geop=False,
            height=False,
            g_val=1.0,
            constants=None,
            extrap_config=None,
            num_threads=threads,
        )
        u_grid[grid_idx] = da.from_delayed(d_u, shape=tile_shape, dtype=work_dtype, meta=meta)
        v_grid[grid_idx] = da.from_delayed(d_v, shape=tile_shape, dtype=work_dtype, meta=meta)

    return _assemble_delayed_grid(u_grid), _assemble_delayed_grid(v_grid)


def build_lazy_geopotential_interp(
    temperature: xr.DataArray,
    *,
    specific_humidity: xr.DataArray | None,
    surface_pressure: xr.DataArray,
    orography_geopotential: xr.DataArray,
    ak: np.ndarray,
    bk: np.ndarray,
    hybrid_dim: str,
    nout: int,
    height: bool,
    g_val: float,
    out_dtype: np.dtype[Any],
    target_pressures_fn: Callable[..., np.ndarray],
    lead_chunks: Mapping[str, int] | None,
    v_chunk_levels: int | None,
    constants: Any = None,
    extrap_config: dict[str, Any] | None = None,
) -> Any:
    """Build a vertical-chunk-preserving lazy Dask array for ``PPGEOP`` geopotential."""
    import dask
    import dask.array as da

    from ._level_order import hybrid_levels_reversed

    dims = tuple(str(d) for d in temperature.dims)
    shape = tuple(int(s) for s in temperature.shape)
    v_axis = dims.index(hybrid_dim)
    nlev = shape[v_axis]
    out_shape = tuple(nout if i == v_axis else shape[i] for i in range(len(dims)))

    probe_arrays = (temperature, specific_humidity, surface_pressure, orography_geopotential)
    non_v_chunks = [
        _extract_dim_chunks(probe_arrays, dims[i], shape[i], lead_chunks)
        for i in range(len(dims))
        if i != v_axis
    ]
    out_chunks = tuple(non_v_chunks[:v_axis]) + ((nout,),) + tuple(non_v_chunks[v_axis:])
    if any(s == 0 for s in out_shape):
        return da.empty(out_shape, chunks=out_chunks, dtype=out_dtype)

    v_chunks = _extract_vertical_chunks(
        (temperature, specific_humidity), hybrid_dim, nlev, v_chunk_levels
    )
    v_bounds = _chunk_bounds(v_chunks)
    is_rev_hint = hybrid_levels_reversed(ak, bk, None)
    threads = active_num_threads()

    grid_shape, specs = _build_slab_specs(dims, shape, v_axis, non_v_chunks)
    grid = np.empty(grid_shape, dtype=object)
    meta = np.empty((0,) * len(dims), dtype=out_dtype)

    for grid_idx, sel, outer_shape, inner_shape in specs:
        tile_shape = outer_shape + (nout,) + inner_shape
        t_slab = temperature.isel(sel) if sel else temperature
        q_slab = (
            (specific_humidity.isel(sel) if sel else specific_humidity)
            if specific_humidity is not None
            else None
        )
        ps_slab = _slice_lazy_da(surface_pressure, sel)
        orog_slab = _slice_lazy_da(orography_geopotential, sel)
        delayed_tile = dask.delayed(_stream_pointwise_slab_worker)(
            mode="ppgeop",
            ak=ak,
            bk=bk,
            is_rev_hint=is_rev_hint,
            f0_ref=_DeferredRef(t_slab),
            f1_ref=None if q_slab is None else _DeferredRef(q_slab),
            ps_ref=_DeferredRef(ps_slab),
            orog_ref=_DeferredRef(orog_slab),
            hybrid_dim=hybrid_dim,
            v_axis=v_axis,
            nlev=nlev,
            nout=nout,
            v_bounds=v_bounds,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            work_dtype=out_dtype,
            selection=sel,
            target_pressures_fn=target_pressures_fn,
            is_geop=True,
            height=height,
            g_val=g_val,
            constants=constants,
            extrap_config=extrap_config,
            num_threads=threads,
        )
        grid[grid_idx] = da.from_delayed(delayed_tile, shape=tile_shape, dtype=out_dtype, meta=meta)

    return _assemble_delayed_grid(grid)


def _stream_conservative_slab_worker(
    *,
    val_ref: _DeferredRef,
    p_src_ref: _DeferredRef | None,
    ps_src_ref: _DeferredRef | None,
    ps_tgt_ref: _DeferredRef | None,
    p_tgt_ref: _DeferredRef | None,
    vertical_dim: str | None,
    p_src_vdim: str | None,
    v_axis: int,
    nlev: int,
    nout: int,
    v_bounds: tuple[tuple[int, int], ...],
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    out_dtype: np.dtype[Any],
    p_src_dtype: np.dtype[Any],
    canonical_method: str,
    out_of_bounds: str,
    positive_definite: bool,
    src_mode: str,
    ak_src: np.ndarray | None,
    bk_src: np.ndarray | None,
    p_src_1d: bool,
    tgt_mode: str,
    ak_tgt: np.ndarray | None,
    bk_tgt: np.ndarray | None,
    p_tgt_1d: bool,
    num_threads: int | None,
) -> np.ndarray:
    """Worker task: stream one horizontal slab top-down into ``StreamingConservativeRemapAccumulator``."""
    from .conservative import (
        _HalfPressureChunkValidator,
        _check_half_levels_1d,
        _check_hybrid_over_ps_range,
    )
    from .streaming import StreamingConservativeRemapAccumulator

    ctx = scoped_threads(num_threads) if num_threads is not None else nullcontext()
    with ctx:
        n_outer = _prod(outer_shape)
        n_inner = _prod(inner_shape)
        ncol = n_outer * n_inner
        acc_method = "pwc" if canonical_method == "conservative" else "ppm"

        ps_s_flat = (
            None
            if ps_src_ref is None
            else np.ascontiguousarray(_eval_sync(ps_src_ref.value), dtype=np.float64).reshape(-1)
        )
        ps_t_flat = (
            None
            if ps_tgt_ref is None
            else np.ascontiguousarray(_eval_sync(ps_tgt_ref.value), dtype=np.float64).reshape(-1)
        )
        p_s_1d_arr = (
            None
            if (not p_src_1d or p_src_ref is None)
            else np.ascontiguousarray(_eval_sync(p_src_ref.value), dtype=np.float64).reshape(-1)
        )

        if src_mode == "hybrid":
            assert ak_src is not None and bk_src is not None and ps_s_flat is not None
            _check_hybrid_over_ps_range(ak_src, bk_src, ps_s_flat, "source hybrid", "ps_src")
        elif p_src_1d:
            assert p_s_1d_arr is not None
            _check_half_levels_1d(p_s_1d_arr, "p_half_src", "half-level pressures")

        if tgt_mode == "hybrid":
            assert ak_tgt is not None and bk_tgt is not None
            eff_ps_t = ps_s_flat if ps_t_flat is None else ps_t_flat
            assert eff_ps_t is not None
            _check_hybrid_over_ps_range(
                ak_tgt,
                bk_tgt,
                eff_ps_t,
                "target hybrid",
                "ps_src" if ps_t_flat is None else "ps_tgt",
            )
            if src_mode == "hybrid":
                assert ak_src is not None and bk_src is not None and ps_s_flat is not None
                acc = StreamingConservativeRemapAccumulator.hybrid_to_hybrid(
                    ak_src,
                    bk_src,
                    ps_s_flat,
                    ak_tgt,
                    bk_tgt,
                    ps_tgt=ps_t_flat,
                    method=acc_method,
                    out_of_bounds=out_of_bounds,
                    positive_definite=positive_definite,
                    input_itemsize=out_dtype.itemsize,
                )
            else:
                acc = StreamingConservativeRemapAccumulator.pressures_to_hybrid(
                    ncol,
                    nlev,
                    ak_tgt,
                    bk_tgt,
                    eff_ps_t,
                    src_p_half_1d=p_s_1d_arr,
                    method=acc_method,
                    out_of_bounds=out_of_bounds,
                    positive_definite=positive_definite,
                    input_itemsize=out_dtype.itemsize,
                )
        else:
            assert p_tgt_ref is not None
            p_t_raw = np.asarray(_eval_sync(p_tgt_ref.value), dtype=np.float64)
            tgt_p_half: np.ndarray[Any, np.dtype[np.float64]]
            if p_tgt_1d:
                tgt_p_half = np.ascontiguousarray(p_t_raw, dtype=np.float64).reshape(-1)
            else:
                # p_t_raw has vertical interfaces on axis v_axis
                p_t_3d = p_t_raw.reshape((n_outer, nout + 1, n_inner))
                tgt_p_half = np.ascontiguousarray(
                    np.moveaxis(p_t_3d, 1, -1), dtype=np.float64
                ).reshape((ncol, nout + 1))

            if src_mode == "hybrid":
                assert ak_src is not None and bk_src is not None and ps_s_flat is not None
                acc = StreamingConservativeRemapAccumulator.hybrid_to_pressures(
                    ak_src,
                    bk_src,
                    ps_s_flat,
                    tgt_p_half,
                    method=acc_method,
                    out_of_bounds=out_of_bounds,
                    positive_definite=positive_definite,
                    input_itemsize=out_dtype.itemsize,
                )
            else:
                acc = StreamingConservativeRemapAccumulator.pressures(
                    ncol,
                    nlev,
                    tgt_p_half,
                    src_p_half_1d=p_s_1d_arr,
                    method=acc_method,
                    out_of_bounds=out_of_bounds,
                    positive_definite=positive_definite,
                    input_itemsize=out_dtype.itemsize,
                )

        val_slab = val_ref.value
        p_src_slab = None if (p_src_1d or p_src_ref is None) else p_src_ref.value
        p_checker = (
            _HalfPressureChunkValidator(nlev)
            if (src_mode == "pressures" and not p_src_1d)
            else None
        )
        is_da = is_dataarray(val_slab)
        p_is_da = p_src_slab is not None and is_dataarray(p_src_slab)

        for ks, ke in v_bounds:
            if is_da:
                assert vertical_dim is not None
                sub_v = val_slab.isel({vertical_dim: slice(ks, ke)})
            else:
                v_sl = (slice(None),) * v_axis + (slice(ks, ke),) + (slice(None),) * (len(inner_shape))
                sub_v = val_slab[v_sl]

            if p_src_slab is None:
                sub_p = None
            elif p_is_da:
                assert p_src_vdim is not None
                sub_p = p_src_slab.isel({p_src_vdim: slice(ks, ke + 1)})
            else:
                p_sl = (slice(None),) * v_axis + (slice(ks, ke + 1),) + (slice(None),) * (len(inner_shape))
                sub_p = p_src_slab[p_sl]

            raw_v, raw_p = _eval_pair_sync(sub_v, sub_p)
            val_chunk = _reshape_chunk_strided(raw_v, v_axis, out_dtype)
            p_chunk = (
                None
                if raw_p is None
                else _reshape_chunk_strided(raw_p, v_axis, p_src_dtype)
            )
            if p_checker is not None and p_chunk is not None:
                p_checker.check(ks, p_chunk)
            acc.update(ks, ke, val_chunk, src_p_half=p_chunk)
            del raw_v, raw_p, val_chunk, p_chunk

        native = acc.finalize(consume=True)
        return _unflatten_output(native, outer_shape, inner_shape, nout, out_dtype)


def build_lazy_conservative_remap(
    obj: Any,
    *,
    vertical_dim: str | None,
    v_axis: int,
    nout: int,
    out_dtype: np.dtype[Any],
    canonical_method: str,
    out_of_bounds: str,
    positive_definite: bool,
    src_mode: str,
    ak_src: np.ndarray | None,
    bk_src: np.ndarray | None,
    ps_src: Any,
    p_src_1d: bool,
    p_src_obj: Any,
    p_src_vdim: str | None,
    tgt_mode: str,
    ak_tgt: np.ndarray | None,
    bk_tgt: np.ndarray | None,
    ps_tgt: Any,
    p_tgt_1d: bool,
    p_tgt_obj: Any,
    lead_chunks: Mapping[str, int] | None,
    v_chunk_levels: int | None,
) -> Any:
    """Build a vertical-chunk-preserving lazy Dask array for conservative vertical remapping."""
    import dask
    import dask.array as da

    is_da = is_dataarray(obj)
    shape = tuple(int(s) for s in obj.shape)
    ndim = len(shape)
    nlev = shape[v_axis]
    out_shape = tuple(nout if i == v_axis else shape[i] for i in range(ndim))
    dims = tuple(str(d) for d in obj.dims) if is_da else tuple(str(i) for i in range(ndim))

    if is_da:
        probe_arrays = (
            obj,
            ps_src,
            ps_tgt,
            None if p_src_1d else p_src_obj,
            None if p_tgt_1d else p_tgt_obj,
        )
        non_v_chunks = [
            _extract_dim_chunks(probe_arrays, dims[i], shape[i], lead_chunks)
            for i in range(ndim)
            if i != v_axis
        ]
        assert vertical_dim is not None
        v_chunks = _extract_vertical_chunks((obj,), vertical_dim, nlev, v_chunk_levels)
    else:
        # Raw Dask array (or mixed raw arrays)
        non_v_chunks = []
        raw_cands = (
            obj,
            None if p_src_1d else p_src_obj,
            None if p_tgt_1d else p_tgt_obj,
        )
        for i in range(ndim):
            if i == v_axis:
                continue
            resolved_c: tuple[int, ...] | None = None
            if lead_chunks is not None and dims[i] in lead_chunks:
                raw_step = lead_chunks[dims[i]]
                if raw_step is not None and raw_step != -1:
                    resolved_c = _split_axis_chunks(shape[i], int(raw_step))
            if resolved_c is None:
                for cand in raw_cands:
                    if cand is not None and is_dask_array(cand) and cand.ndim == ndim:
                        resolved_c = tuple(int(c) for c in cand.chunks[i])
                        break
            if resolved_c is None:
                # Check surface pressure raw Dask arrays (ndim - 1)
                nv_pos = i if i < v_axis else i - 1
                for s_cand in (ps_src, ps_tgt):
                    if s_cand is not None and is_dask_array(s_cand) and s_cand.ndim == ndim - 1:
                        resolved_c = tuple(int(c) for c in s_cand.chunks[nv_pos])
                        break
            non_v_chunks.append(resolved_c if resolved_c is not None else (shape[i],))

        if is_dask_array(obj):
            base_v = tuple(int(c) for c in obj.chunks[v_axis])
            if v_chunk_levels is not None and 0 < int(v_chunk_levels) < nlev:
                step = int(v_chunk_levels)
                ref_v: list[int] = []
                for sz in base_v:
                    ref_v.extend(_split_axis_chunks(sz, step) if sz > step else (sz,))
                v_chunks = tuple(ref_v)
            else:
                v_chunks = base_v
        elif v_chunk_levels is not None and 0 < int(v_chunk_levels) < nlev:
            v_chunks = _split_axis_chunks(nlev, int(v_chunk_levels))
        else:
            v_chunks = (nlev,)

    out_chunks = tuple(non_v_chunks[:v_axis]) + ((nout,),) + tuple(non_v_chunks[v_axis:])
    if any(s == 0 for s in out_shape):
        return da.empty(out_shape, chunks=out_chunks, dtype=out_dtype)

    v_bounds = _chunk_bounds(v_chunks)
    p_src_dtype = (
        np.dtype(np.float32)
        if (p_src_obj is not None and getattr(p_src_obj, "dtype", None) == np.float32)
        else np.dtype(np.float64)
    )
    threads = active_num_threads()

    grid_shape, specs = _build_slab_specs(dims, shape, v_axis, non_v_chunks)
    grid = np.empty(grid_shape, dtype=object)
    meta = np.empty((0,) * ndim, dtype=out_dtype)

    non_v_dims = [d for i, d in enumerate(dims) if i != v_axis]
    for grid_idx, sel, outer_shape, inner_shape in specs:
        tile_shape = outer_shape + (nout,) + inner_shape
        if is_da:
            val_slab = obj.isel(sel) if sel else obj
            ps_s_slab = _slice_lazy_da(ps_src, sel) if (src_mode == "hybrid" and ps_src is not None) else None
            ps_t_slab = _slice_lazy_da(ps_tgt, sel) if ps_tgt is not None else None
            p_s_slab = p_src_obj if p_src_1d else (_slice_lazy_da(p_src_obj, sel) if p_src_obj is not None else None)
            p_t_slab = p_tgt_obj if p_tgt_1d else (_slice_lazy_da(p_tgt_obj, sel) if p_tgt_obj is not None else None)
        else:
            nv_slices = tuple(sel.get(d, slice(None)) for d in non_v_dims)
            val_slab = _slice_raw_array(obj, nv_slices, v_axis)
            ps_s_slab = None if (src_mode != "hybrid" or ps_src is None) else (ps_src[nv_slices] if getattr(ps_src, "ndim", 0) > 0 else ps_src)
            ps_t_slab = None if ps_tgt is None else (ps_tgt[nv_slices] if getattr(ps_tgt, "ndim", 0) > 0 else ps_tgt)
            p_s_slab = p_src_obj if p_src_1d else _slice_raw_array(p_src_obj, nv_slices, v_axis)
            p_t_slab = p_tgt_obj if p_tgt_1d else _slice_raw_array(p_tgt_obj, nv_slices, v_axis)

        delayed_tile = dask.delayed(_stream_conservative_slab_worker)(
            val_ref=_DeferredRef(val_slab),
            p_src_ref=None if p_s_slab is None else _DeferredRef(p_s_slab),
            ps_src_ref=None if ps_s_slab is None else _DeferredRef(ps_s_slab),
            ps_tgt_ref=None if ps_t_slab is None else _DeferredRef(ps_t_slab),
            p_tgt_ref=None if p_t_slab is None else _DeferredRef(p_t_slab),
            vertical_dim=vertical_dim,
            p_src_vdim=p_src_vdim,
            v_axis=v_axis,
            nlev=nlev,
            nout=nout,
            v_bounds=v_bounds,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            out_dtype=out_dtype,
            p_src_dtype=p_src_dtype,
            canonical_method=canonical_method,
            out_of_bounds=out_of_bounds,
            positive_definite=positive_definite,
            src_mode=src_mode,
            ak_src=ak_src,
            bk_src=bk_src,
            p_src_1d=p_src_1d,
            tgt_mode=tgt_mode,
            ak_tgt=ak_tgt,
            bk_tgt=bk_tgt,
            p_tgt_1d=p_tgt_1d,
            num_threads=threads,
        )
        grid[grid_idx] = da.from_delayed(delayed_tile, shape=tile_shape, dtype=out_dtype, meta=meta)

    return _assemble_delayed_grid(grid)


def _coupled_apache_slab_worker(
    *,
    t_ref: _DeferredRef,
    u_ref: _DeferredRef | None,
    v_ref: _DeferredRef | None,
    q_ref: _DeferredRef | None,
    tracer_refs: tuple[_DeferredRef, ...],
    ps_ref: _DeferredRef,
    tps_ref: _DeferredRef | None,
    oro1_ref: _DeferredRef | None,
    oro2_ref: _DeferredRef | None,
    ak: np.ndarray,
    bk: np.ndarray,
    levels: np.ndarray,
    v_axis: int,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    work_dtype: np.dtype[Any],
    lescale: bool,
    pdpblc: float,
    use_ctstar: bool,
    constants: Any,
    num_threads: int | None,
) -> tuple[np.ndarray, ...]:
    """Worker task: run native APACHE for one horizontal slab lazily at compute time."""
    from ..native import get_native_module

    def _pack_hybrid(raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw)
        moved = arr if v_axis == arr.ndim - 1 else np.moveaxis(arr, v_axis, -1)
        nlev_local = arr.shape[v_axis]
        if moved.dtype == work_dtype and moved.flags.c_contiguous:
            return moved.reshape((-1, nlev_local))
        return np.ascontiguousarray(moved, dtype=work_dtype).reshape((-1, nlev_local))

    ctx = scoped_threads(num_threads) if num_threads is not None else nullcontext()
    with ctx:
        native_mod = get_native_module()
        t_flat = _pack_hybrid(_eval_sync(t_ref.value))
        u_flat = None if u_ref is None else _pack_hybrid(_eval_sync(u_ref.value))
        v_flat = None if v_ref is None else _pack_hybrid(_eval_sync(v_ref.value))
        q_flat = None if q_ref is None else _pack_hybrid(_eval_sync(q_ref.value))
        tr_flats = [_pack_hybrid(_eval_sync(r.value)) for r in tracer_refs] or None
        ps_flat = np.ascontiguousarray(_eval_sync(ps_ref.value), dtype=np.float64).reshape(-1)
        tps_flat = (
            ps_flat
            if tps_ref is None
            else np.ascontiguousarray(_eval_sync(tps_ref.value), dtype=np.float64).reshape(-1)
        )
        oro1_flat = (
            None
            if oro1_ref is None
            else np.ascontiguousarray(_eval_sync(oro1_ref.value), dtype=np.float64).reshape(-1)
        )
        oro2_flat = (
            None
            if oro2_ref is None
            else np.ascontiguousarray(_eval_sync(oro2_ref.value), dtype=np.float64).reshape(-1)
        )

        nt, nu, nv, nq, ntrs = native_mod.apache_remap_927(
            t_flat,
            ak,
            bk,
            ps_flat,
            u=u_flat,
            v=v_flat,
            q=q_flat,
            tracers=tr_flats,
            target_levels=levels,
            target_ps=tps_flat,
            source_orography=oro1_flat,
            target_orography=oro2_flat,
            enable_lescale=bool(lescale),
            pdpblc=float(pdpblc),
            use_ctstar=bool(use_ctstar),
            constants=constants,
        )
        nout = int(levels.size)
        raw_outs: list[np.ndarray] = [nt]
        if u_ref is not None and v_ref is not None and nu is not None and nv is not None:
            raw_outs.extend((nu, nv))
        if q_ref is not None and nq is not None:
            raw_outs.append(nq)
        raw_outs.extend(ntrs)
        return tuple(
            _unflatten_output(arr, outer_shape, inner_shape, nout, work_dtype) for arr in raw_outs
        )


def build_lazy_coupled_apache(
    *,
    t: xr.DataArray,
    u: xr.DataArray | None,
    v: xr.DataArray | None,
    q: xr.DataArray | None,
    tracers: Sequence[xr.DataArray],
    out_names: Sequence[str],
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    levels: np.ndarray,
    source_ps: xr.DataArray,
    target_ps: xr.DataArray,
    same_target_ps: bool,
    oro1: xr.DataArray | None,
    oro2: xr.DataArray | None,
    lescale: bool,
    pdpblc: float,
    use_ctstar: bool | None,
    work_dtype: np.dtype[Any],
    lead_chunks: Mapping[str, int] | None,
    constants: Any,
) -> dict[str, Any]:
    """Build lazy Dask output arrays for coupled APACHE pressure interpolation."""
    import dask
    import dask.array as da

    dims = tuple(str(d) for d in t.dims)
    shape = tuple(int(s) for s in t.shape)
    v_axis = dims.index(hybrid_dim)
    nout = int(levels.size)
    out_shape = tuple(nout if i == v_axis else shape[i] for i in range(len(dims)))

    probe = (t, u, v, q, *tracers, source_ps, target_ps, oro1, oro2)
    non_v_chunks = [
        _extract_dim_chunks(probe, dims[i], shape[i], lead_chunks)
        for i in range(len(dims))
        if i != v_axis
    ]
    out_chunks = tuple(non_v_chunks[:v_axis]) + ((nout,),) + tuple(non_v_chunks[v_axis:])
    if any(s == 0 for s in out_shape):
        return {name: da.empty(out_shape, chunks=out_chunks, dtype=work_dtype) for name in out_names}

    threads = active_num_threads()
    grid_shape, specs = _build_slab_specs(dims, shape, v_axis, non_v_chunks)
    grids = {name: np.empty(grid_shape, dtype=object) for name in out_names}
    meta = np.empty((0,) * len(dims), dtype=work_dtype)
    eff_use_ctstar = bool(use_ctstar) if use_ctstar is not None else (oro1 is not None or oro2 is not None)
    eff_pdpblc = float(pdpblc) if (oro1 is not None or oro2 is not None or float(pdpblc) != 0.0) else 0.0

    for grid_idx, sel, outer_shape, inner_shape in specs:
        tile_shape = outer_shape + (nout,) + inner_shape
        d_outs = dask.delayed(_coupled_apache_slab_worker, nout=len(out_names))(
            t_ref=_DeferredRef(t.isel(sel) if sel else t),
            u_ref=None if u is None else _DeferredRef(u.isel(sel) if sel else u),
            v_ref=None if v is None else _DeferredRef(v.isel(sel) if sel else v),
            q_ref=None if q is None else _DeferredRef(q.isel(sel) if sel else q),
            tracer_refs=tuple(_DeferredRef(tr.isel(sel) if sel else tr) for tr in tracers),
            ps_ref=_DeferredRef(_slice_lazy_da(source_ps, sel)),
            tps_ref=None if same_target_ps else _DeferredRef(_slice_lazy_da(target_ps, sel)),
            oro1_ref=None if oro1 is None else _DeferredRef(_slice_lazy_da(oro1, sel)),
            oro2_ref=None if oro2 is None else _DeferredRef(_slice_lazy_da(oro2, sel)),
            ak=ak,
            bk=bk,
            levels=levels,
            v_axis=v_axis,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            work_dtype=work_dtype,
            lescale=lescale,
            pdpblc=eff_pdpblc,
            use_ctstar=eff_use_ctstar,
            constants=constants,
            num_threads=threads,
        )
        for name, d_tile in zip(out_names, d_outs):
            grids[name][grid_idx] = da.from_delayed(d_tile, shape=tile_shape, dtype=work_dtype, meta=meta)

    return {name: _assemble_delayed_grid(g) for name, g in grids.items()}


def _rh_chunk_worker(
    *,
    t_ref: _DeferredRef,
    q_ref: _DeferredRef,
    p_nd_ref: _DeferredRef | None,
    ps_ref: _DeferredRef | None,
    p_1d_slice: np.ndarray | None,
    ak_slice: np.ndarray | None,
    bk_slice: np.ndarray | None,
    v_axis: int,
    out_dtype: np.dtype[Any],
    rh_fn: Any,
    water_only: bool,
    clip: bool,
    rh_min: float,
    rh_max: float,
    constants: Any,
    num_threads: int | None,
) -> np.ndarray:
    """Worker task: compute ``GPRH`` on one vertical+horizontal chunk lazily."""
    ctx = scoped_threads(num_threads) if num_threads is not None else nullcontext()
    with ctx:
        raw_t, raw_q = _eval_pair_sync(t_ref.value, q_ref.value)
        arr_t = np.asarray(raw_t)
        arr_q = np.asarray(raw_q)
        cl = arr_t.shape[v_axis]
        shape_other = tuple(s for i, s in enumerate(arr_t.shape) if i != v_axis)

        def _flat(arr: np.ndarray, dt: np.dtype[Any]) -> np.ndarray:
            moved = arr if v_axis == arr.ndim - 1 else np.moveaxis(arr, v_axis, -1)
            if moved.dtype == dt and moved.flags.c_contiguous:
                return moved.reshape((-1, cl))
            return np.ascontiguousarray(moved, dtype=dt).reshape((-1, cl))

        t_f = _flat(arr_t, out_dtype)
        q_f = _flat(arr_q, out_dtype)
        if p_nd_ref is not None:
            p_arg = _flat(np.asarray(_eval_sync(p_nd_ref.value)), np.dtype(np.float64))
        elif p_1d_slice is not None:
            p_arg = np.ascontiguousarray(p_1d_slice, dtype=np.float64)
        else:
            assert ak_slice is not None and bk_slice is not None and ps_ref is not None
            ps_flat = np.ascontiguousarray(_eval_sync(ps_ref.value), dtype=np.float64).reshape(-1)
            ak_mid = 0.5 * (ak_slice[:-1] + ak_slice[1:])
            bk_mid = 0.5 * (bk_slice[:-1] + bk_slice[1:])
            p_arg = np.ascontiguousarray(
                ak_mid[None, :] + ps_flat[:, None] * bk_mid[None, :], dtype=np.float64
            )

        native = rh_fn(
            t_f,
            q_f,
            p_arg,
            None,
            None,
            None,
            bool(water_only),
            bool(clip),
            float(rh_min),
            float(rh_max),
            constants=constants,
        )
        out = np.asarray(native, dtype=out_dtype).reshape(shape_other + (cl,))
        return out if v_axis == arr_t.ndim - 1 else np.moveaxis(out, -1, v_axis)


def build_lazy_rh(
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    *,
    vert_dim: str,
    out_dtype: np.dtype[Any],
    rh_fn: Any,
    water_only: bool,
    clip: bool,
    rh_min: float,
    rh_max: float,
    constants: Any,
    lead_chunks: Mapping[str, int] | None,
    v_chunk_levels: int | None,
    p_1d: np.ndarray | None = None,
    p_nd: xr.DataArray | None = None,
    ak: np.ndarray | None = None,
    bk: np.ndarray | None = None,
    ps: xr.DataArray | None = None,
) -> Any:
    """Build a vertical-chunk-preserving lazy Dask array for ``GPRH`` relative humidity."""
    import dask
    import dask.array as da

    dims = tuple(str(d) for d in temperature.dims)
    shape = tuple(int(s) for s in temperature.shape)
    v_axis = dims.index(vert_dim)
    nlev = shape[v_axis]

    probe = (temperature, specific_humidity, p_nd, ps)
    non_v_chunks = [
        _extract_dim_chunks(probe, dims[i], shape[i], lead_chunks)
        for i in range(len(dims))
        if i != v_axis
    ]
    v_chunks = _extract_vertical_chunks(
        (temperature, specific_humidity, p_nd), vert_dim, nlev, v_chunk_levels
    )
    out_chunks = tuple(non_v_chunks[:v_axis]) + (v_chunks,) + tuple(non_v_chunks[v_axis:])
    if any(s == 0 for s in shape):
        return da.empty(shape, chunks=out_chunks, dtype=out_dtype)

    v_bounds = _chunk_bounds(v_chunks)
    threads = active_num_threads()
    nv_grid_shape, specs = _build_slab_specs(dims, shape, v_axis, non_v_chunks)
    full_grid_shape = nv_grid_shape[:v_axis] + (len(v_bounds),) + nv_grid_shape[v_axis + 1 :]
    grid = np.empty(full_grid_shape, dtype=object)
    meta = np.empty((0,) * len(dims), dtype=out_dtype)

    for grid_idx, sel, outer_shape, inner_shape in specs:
        t_slab = temperature.isel(sel) if sel else temperature
        q_slab = specific_humidity.isel(sel) if sel else specific_humidity
        p_nd_slab = _slice_lazy_da(p_nd, sel) if p_nd is not None else None
        ps_slab = _slice_lazy_da(ps, sel) if ps is not None else None
        for kb, (ks, ke) in enumerate(v_bounds):
            cl = ke - ks
            tile_shape = outer_shape + (cl,) + inner_shape
            v_sel = {vert_dim: slice(ks, ke)}
            full_idx = grid_idx[:v_axis] + (kb,) + grid_idx[v_axis + 1 :]
            delayed_tile = dask.delayed(_rh_chunk_worker)(
                t_ref=_DeferredRef(t_slab.isel(v_sel)),
                q_ref=_DeferredRef(q_slab.isel(v_sel)),
                p_nd_ref=None if p_nd_slab is None else _DeferredRef(p_nd_slab.isel(v_sel)),
                ps_ref=None if ps_slab is None else _DeferredRef(ps_slab),
                p_1d_slice=None if p_1d is None else p_1d[ks:ke],
                ak_slice=None if ak is None else ak[ks : ke + 1],
                bk_slice=None if bk is None else bk[ks : ke + 1],
                v_axis=v_axis,
                out_dtype=out_dtype,
                rh_fn=rh_fn,
                water_only=water_only,
                clip=clip,
                rh_min=rh_min,
                rh_max=rh_max,
                constants=constants,
                num_threads=threads,
            )
            grid[full_idx] = da.from_delayed(delayed_tile, shape=tile_shape, dtype=out_dtype, meta=meta)

    return _assemble_delayed_grid(grid)


__all__ = [
    "build_lazy_conservative_remap",
    "build_lazy_coupled_apache",
    "build_lazy_geopotential_interp",
    "build_lazy_rh",
    "build_lazy_scalar_interp",
    "build_lazy_wind_pair_interp",
]
