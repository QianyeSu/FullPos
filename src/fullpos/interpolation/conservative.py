"""ECMWF MIR 1st/2nd-order area-weighted conservative regridding, mass-weighted tracers, and HEALPix helpers."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

import numpy as np

from .._dataset_dispatch import (
    dispatch_dataset_variables,
    project_chunks_for_var,
    resolve_named_chunks,
    validate_dataset_chunks,
)
from .._grid_utils import (
    _IDENTITY_ORIENT,
    RegularGridOrient,
    _apply_regular_grid_orient,
    _apply_regular_grid_orient_to_mask,
    _effective_dataset_var_source_grid,
    _infer_dataset_source_grid_fallback,
    _is_invalid_grid_metadata,
    _leading_coords,
    _move_horizontal_axes_to_end,
    _move_horizontal_to_end_inv_perm,
    _referenced_grid_mapping_names,
    _resolve_horizontal_axes,
    _resolve_input_horiz_shape,
    _resolve_mask_orient,
    _resolve_regular_grid_orient,
    _restore_horizontal_order,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._mask_validation import coerce_bool_mask
from .._option_coercion import get_opt_float, get_opt_str
from .._resource_budget import (
    OperatorCostProfile,
    _validate_chunk_size_arg,
    can_monolithic_auto_slab,
    has_explicit_slab_override,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from .._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
    is_xarray,
)
from ..errors import FullposBackendError, FullposFallbackWarning, _external_stacklevel
from ..grids import (
    CubedSphereGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    _cached_healpix_latlon_rad,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _packed_latlon_rad_2pi_ro,
    _regular_latlon_axes_ro,
    parse_grid,
    parse_healpix_grid,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    infer_source_grid,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from ..native import load_native_fn
from ._geom_cache import get_active_prepared_geom
from ._grid_utils import (
    _apply_var_attrs_patch,
    _build_grid_attr_patch,
    _extract_da_horiz_dims,
    _finalize_dataset_coords_and_attrs,
    _grid_horiz_shape,
    _grid_size,
    _move_horiz_to_end,
    _prepare_horiz_batch_mask as _prepare_conservative_mask,
    _restore_horiz_axes,
    _target_horiz_coords,
    _target_horiz_vars,
)
from ._policy import normalize_nonlinear_policy

if TYPE_CHECKING:
    import xarray as xr


_TArray = TypeVar("_TArray", "xr.DataArray", "np.ndarray[Any, Any]")


def _load_native_fn(name: str):
    """Delegate native symbol lookup to :func:`fullpos.native.load_native_fn`."""
    return load_native_fn(name)


def _ensure_contiguous_typed(arr: np.ndarray) -> tuple[np.ndarray, np.dtype]:
    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    if arr.dtype == work_dtype and arr.flags.c_contiguous:
        return arr, work_dtype
    return np.ascontiguousarray(arr, dtype=work_dtype), work_dtype


ChunkSizeSpec = int | Literal["auto"] | None


_has_explicit_horiz_budget_override = has_explicit_slab_override


def _normalize_horiz_footprint_method(name: str) -> str:
    """Normalize a descriptive horizontal operator label to a canonical footprint method."""
    norm = str(name).strip().lower().replace("-", "_")
    if norm.startswith("horizontal_"):
        return norm[len("horizontal_") :]
    if norm.startswith("regridder_vector_"):
        return norm[len("regridder_vector_") :]
    if norm == "mass_weighted_conservative":
        return "conservative"
    if norm == "mass_weighted_conservative_2nd":
        return "conservative_2nd"
    if norm.startswith("gridbox:"):
        return "conservative"
    if norm.startswith("healpix_") and norm != "healpix_reorder":
        return "healpix"
    if norm.startswith("voronoi:"):
        return "voronoi"
    return norm


def _build_horiz_operator_profile(
    name: str,
    *,
    n_src: int,
    n_tgt: int,
    itemsize: int,
    n_active_fields: int = 1,
    fixed_table_bytes: int | None = None,
    scratch_multiplier: int = 1,
) -> OperatorCostProfile:
    eff_src = max(1, int(n_src))
    eff_tgt = max(1, int(n_tgt))
    eff_item = max(1, int(itemsize))
    eff_fields = max(1, int(n_active_fields))
    if fixed_table_bytes is None:
        probe_method = _normalize_horiz_footprint_method(name)
        fallback_reason: str | None = None
        table_bytes_opt: int | None = None
        try:
            probe_fn = _load_native_fn("horizontal_plan_footprint_bytes")
        except (ImportError, AttributeError, KeyError, FullposBackendError) as exc:
            probe_fn = None
            fallback_reason = (
                f"Native 'horizontal_plan_footprint_bytes' is unavailable "
                f"({type(exc).__name__}: {exc})"
            )
        if probe_fn is not None:
            try:
                table_bytes_opt = int(probe_fn(eff_src, eff_tgt, probe_method))
            except Exception as exc:
                table_bytes_opt = None
                fallback_reason = (
                    f"Native 'horizontal_plan_footprint_bytes' raised "
                    f"{type(exc).__name__}: {exc}"
                )
        if table_bytes_opt is None:
            warnings.warn(
                f"{fallback_reason or 'Native horizontal_plan_footprint_bytes is unavailable'}; "
                "falling back to heuristic horizontal footprint estimate.",
                FullposFallbackWarning,
                stacklevel=_external_stacklevel(),
            )
            table_bytes = max(eff_tgt * 48, eff_src * 8)
        else:
            table_bytes = table_bytes_opt
    else:
        table_bytes = max(0, int(fixed_table_bytes))
    scratch_per_unit = max(
        1,
        max(eff_src, eff_tgt) * eff_item * eff_fields * max(1, int(scratch_multiplier)),
    )
    return OperatorCostProfile(
        name=str(name),
        fixed_table_bytes=max(0, table_bytes),
        scratch_bytes_per_unit=scratch_per_unit,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _resolve_horiz_slab_size(
    n_fields: int,
    *,
    n_src: int,
    n_tgt: int,
    itemsize: int,
    chunk_size: ChunkSizeSpec = "auto",
    operator_name: str = "bilinear",
    n_active_fields: int = 1,
    fixed_table_bytes: int | None = None,
    scratch_multiplier: int = 1,
    inputs_contiguous: bool = True,
    rust_self_chunked: bool = False,
) -> int:
    eff_n = max(1, int(n_fields))
    validated = _validate_chunk_size_arg(chunk_size, eff_n)
    if n_fields <= 1:
        return eff_n
    if validated is not None:
        return max(1, min(eff_n, validated))

    if rust_self_chunked and can_monolithic_auto_slab(
        nfield=eff_n,
        chunk_size=chunk_size,
        work_mult=max(1, int(scratch_multiplier)),
        extra_bytes=max(0, int(fixed_table_bytes or 0)),
        inputs_contiguous=inputs_contiguous,
        est_input_bytes=(
            eff_n
            * max(1, int(n_src), int(n_tgt))
            * max(1, int(itemsize))
            * max(1, int(n_active_fields))
        ),
    ):
        return eff_n

    op_profile = _build_horiz_operator_profile(
        operator_name,
        n_src=n_src,
        n_tgt=n_tgt,
        itemsize=itemsize,
        n_active_fields=n_active_fields,
        fixed_table_bytes=fixed_table_bytes,
        scratch_multiplier=scratch_multiplier,
    )
    resolved = resolve_slab_chunk_size(
        eff_n,
        max(1, int(n_src), int(n_tgt)),
        max(1, int(itemsize)),
        n_active_fields=max(1, int(n_active_fields)),
        chunk_size=chunk_size,
        operator=op_profile,
    )
    return max(1, min(eff_n, resolved))


def _slice_per_field_arg(
    arg: np.ndarray | None,
    *,
    n_fields: int,
    start: int,
    stop: int,
) -> np.ndarray | None:
    if arg is None:
        return None
    if arg.ndim >= 2 and arg.shape[0] == n_fields:
        sub = arg[start:stop]
        return sub if sub.flags.c_contiguous else np.ascontiguousarray(sub)
    return arg


def _extract_contiguous_slab_flat(
    moved: np.ndarray,
    leading_shape: tuple[int, ...],
    n_src: int,
    work_dtype: np.dtype[Any],
    start: int,
    stop: int,
) -> np.ndarray:
    if moved.flags.c_contiguous and moved.dtype == work_dtype:
        return moved.reshape((-1, n_src))[start:stop]
    if len(leading_shape) == 1:
        sub = moved[start:stop]
    else:
        sub = moved[np.unravel_index(np.arange(start, stop), leading_shape)]
    if sub.dtype != work_dtype or not sub.flags.c_contiguous:
        sub = np.ascontiguousarray(sub, dtype=work_dtype)
    return sub.reshape((stop - start, n_src))


def _run_horiz_slabbed_moved(
    moved: np.ndarray,
    *,
    leading_shape: tuple[int, ...],
    horiz_shape: tuple[int, ...],
    tgt_shape: tuple[int, ...],
    work_dtype: np.dtype[Any],
    out_dtype: np.dtype[Any] | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    num_threads: int | None = None,
    operator_name: str,
    run_slab: Callable[..., Any],
    mask_arg: np.ndarray | None = None,
    aux_arrays: tuple[np.ndarray | None, ...] = (),
    n_active_fields: int = 1,
    fixed_table_bytes: int | None = None,
    scratch_multiplier: int = 1,
    rust_self_chunked: bool = False,
) -> np.ndarray:
    """Execute a horizontal batch kernel monolithically or slabbed along leading axes."""
    n_src = max(1, math.prod(horiz_shape))
    n_tgt = max(1, math.prod(tgt_shape))
    eff_out_dtype = work_dtype if out_dtype is None else np.dtype(out_dtype)

    if leading_shape and 0 in leading_shape:
        _validate_chunk_size_arg(chunk_size, 1)
        return np.empty(leading_shape + tgt_shape, dtype=eff_out_dtype)

    if not leading_shape:
        _validate_chunk_size_arg(chunk_size, 1)
        moved_c = (
            moved
            if (moved.dtype == work_dtype and moved.flags.c_contiguous)
            else np.ascontiguousarray(moved, dtype=work_dtype)
        )
        flat = moved_c.reshape((n_src,))
        with scoped_threads(num_threads):
            out_raw = np.asarray(run_slab(flat, mask_arg, *aux_arrays))
        return out_raw.reshape(tgt_shape)

    n_fields = math.prod(leading_shape)
    inputs_contig = bool(moved.flags.c_contiguous and moved.dtype == work_dtype)
    eff_k = _resolve_horiz_slab_size(
        n_fields,
        n_src=n_src,
        n_tgt=n_tgt,
        itemsize=work_dtype.itemsize,
        chunk_size=chunk_size,
        operator_name=operator_name,
        n_active_fields=n_active_fields,
        fixed_table_bytes=fixed_table_bytes,
        scratch_multiplier=scratch_multiplier,
        inputs_contiguous=inputs_contig,
        rust_self_chunked=rust_self_chunked,
    )
    with scoped_threads(num_threads):
        if eff_k >= n_fields:
            moved_c = (
                moved
                if inputs_contig
                else np.ascontiguousarray(moved, dtype=work_dtype)
            )
            flat_2d = moved_c.reshape((n_fields, n_src))
            out_raw = np.asarray(run_slab(flat_2d, mask_arg, *aux_arrays))
            return out_raw.reshape(leading_shape + tgt_shape)

        out_buf: np.ndarray | None = None
        for start in range(0, n_fields, eff_k):
            stop = min(n_fields, start + eff_k)
            sub_flat = _extract_contiguous_slab_flat(
                moved, leading_shape, n_src, work_dtype, start, stop
            )
            sub_mask = _slice_per_field_arg(
                mask_arg, n_fields=n_fields, start=start, stop=stop
            )
            sub_aux = tuple(
                _slice_per_field_arg(a, n_fields=n_fields, start=start, stop=stop)
                for a in aux_arrays
            )
            slab_raw = np.asarray(run_slab(sub_flat, sub_mask, *sub_aux))
            if out_buf is None:
                buf_dtype = out_dtype if out_dtype is not None else slab_raw.dtype
                out_buf = np.empty((n_fields, *tgt_shape), dtype=buf_dtype)
            out_buf[start:stop] = slab_raw.reshape((stop - start, *tgt_shape))
        assert out_buf is not None
        return out_buf.reshape(leading_shape + tgt_shape)


def _lazy_horiz_block(
    block: np.ndarray,
    *aux_blocks: np.ndarray,
    n_hdims: int,
    tgt_shape: tuple[int, ...],
    out_dtype: np.dtype[Any],
    run_block: Callable[..., np.ndarray],
) -> np.ndarray:
    """Execute one Dask horizontal chunk inside ``dask.array.map_blocks``."""
    leading_shape = block.shape[: block.ndim - n_hdims]
    if block.size == 0 or (leading_shape and 0 in leading_shape):
        return np.empty(leading_shape + tgt_shape, dtype=out_dtype)
    return np.asarray(run_block(block, *aux_blocks)).reshape(leading_shape + tgt_shape)


def _run_horiz_lazy_array(
    arr: Any,
    *,
    horiz_shape: tuple[int, ...],
    tgt_shape: tuple[int, ...],
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: Any = None,
    num_threads: int | None = None,
    out_dtype_override: np.dtype[Any] | None = None,
    aux_leading_arrays: tuple[Any, ...] = (),
    aux_spatial_arrays: tuple[Any, ...] = (),
    preserve_axis_order: bool = False,
    run_block: Callable[..., np.ndarray],
) -> Any:
    """Lazily map a horizontal kernel over a Dask array via ``dask.array.map_blocks``."""
    import dask.array as da

    _validate_chunk_size_arg(chunk_size, 1)
    moved, _, axes, inv_perm = _move_horizontal_axes_to_end(arr, horiz_shape, axis)
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
    perm = leading_axes + axes

    horiz_ndim = len(horiz_shape)
    horiz_start = moved.ndim - horiz_ndim
    rechunk_spec: dict[int, int] = {
        ax: -1 for ax in range(horiz_start, moved.ndim) if len(moved.chunks[ax]) > 1
    }
    if isinstance(chunks, Mapping) and leading_axes:
        for ax_idx, orig_ax in enumerate(leading_axes):
            if orig_ax in chunks:
                cval = int(chunks[orig_ax])
                if cval <= 0:
                    raise ValueError("chunk sizes must be positive")
                rechunk_spec[ax_idx] = cval
    if rechunk_spec:
        moved = moved.rechunk(rechunk_spec)

    work_dtype = (
        np.dtype(np.float32)
        if np.dtype(moved.dtype) == np.float32
        else np.dtype(np.float64)
    )
    out_dtype = (
        work_dtype if out_dtype_override is None else np.dtype(out_dtype_override)
    )
    target_ndim = len(tgt_shape)
    leading_chunks = moved.chunks[:horiz_start]
    out_chunks = leading_chunks + tuple((int(dim),) for dim in tgt_shape)
    drop_axis = list(range(horiz_start, moved.ndim))
    new_axis = list(range(horiz_start, horiz_start + target_ndim))

    aligned_aux: list[Any] = []
    for aux in aux_leading_arrays:
        if aux is None:
            continue
        if is_dask_array(aux):
            aux_da = aux if inv_perm is None else aux.transpose(perm)
        else:
            aux_np = np.asarray(aux)
            if inv_perm is not None:
                aux_np = aux_np.transpose(perm)
            aux_chunks = leading_chunks + tuple(
                (int(s),) for s in aux_np.shape[horiz_start:]
            )
            aux_da = da.from_array(aux_np, chunks=aux_chunks)
        aux_target_chunks = leading_chunks + tuple(
            (int(s),) for s in aux_da.shape[horiz_start:]
        )
        if aux_da.chunks != aux_target_chunks:
            aux_da = aux_da.rechunk(aux_target_chunks)
        aligned_aux.append(aux_da)

    for s_aux in aux_spatial_arrays:
        if s_aux is None:
            continue
        if is_dask_array(s_aux):
            if s_aux.ndim == 0:
                s_flat = s_aux.reshape((1,))
            else:
                rechunk_all = {
                    i: -1 for i in range(s_aux.ndim) if len(s_aux.chunks[i]) > 1
                }
                s_single = s_aux.rechunk(rechunk_all) if rechunk_all else s_aux
                s_flat = s_single.reshape((int(math.prod(s_single.shape)),))
        else:
            s_np = np.asarray(s_aux).reshape((-1,))
            s_flat = da.from_array(s_np, chunks=(s_np.size,))
        s_exp = s_flat[
            (None,) * horiz_start + (slice(None),) + (None,) * max(0, horiz_ndim - 1)
        ]
        aligned_aux.append(s_exp)

    def _wrapped_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
        with scoped_threads(num_threads):
            return _lazy_horiz_block(
                blk,
                *aux_blks,
                n_hdims=horiz_ndim,
                tgt_shape=tgt_shape,
                out_dtype=out_dtype,
                run_block=run_block,
            )

    out = map_blocks_with_context(
        _wrapped_block,
        moved,
        *aligned_aux,
        context_num_threads=num_threads,
        dtype=out_dtype,
        chunks=out_chunks,
        drop_axis=drop_axis,
        new_axis=new_axis,
        meta=np.empty((), dtype=out_dtype),
    )
    if inv_perm is None:
        return out
    if preserve_axis_order:
        return out.transpose(inv_perm)
    output_order = _restore_horizontal_order(
        len(leading_axes), target_ndim, axes, horiz_ndim
    )
    return out.transpose(output_order)


def _apply_lazy_da_named_chunks(
    da_in: xr.DataArray,
    leading_dims: list[str] | tuple[str, ...],
    hdims: tuple[str, ...],
    chunks: dict[str, int] | None,
) -> xr.DataArray:
    rechunk_map: dict[str, int] = {}
    if chunks is not None:
        resolved = resolve_named_chunks(da_in, leading_dims, chunks)
        if resolved is not None:
            for d, csz in zip(leading_dims, resolved, strict=False):
                if d in chunks:
                    rechunk_map[d] = csz
    if da_in.chunks is not None:
        for h in hdims:
            if len(da_in.chunksizes[h]) > 1:
                rechunk_map[h] = -1
    return da_in.chunk(rechunk_map) if rechunk_map else da_in


def _iter_leading_box_slices(
    leading_shape: tuple[int, ...],
    chunk_sizes: tuple[int, ...],
) -> list[tuple[slice, ...]]:
    from .zarr_io import _iter_dim_slices

    return list(_iter_dim_slices(leading_shape, chunk_sizes))


def _execute_da_chunks_or_slabs(
    transposed: xr.DataArray,
    *,
    leading_dims: list[str],
    hdims: tuple[str, ...],
    tgt_shape: tuple[int, ...],
    chunks: dict[str, int] | None,
    chunk_size: ChunkSizeSpec,
    num_threads: int | None,
    operator_name: str,
    run_eager_slab: Callable[
        [np.ndarray, tuple[int, ...], tuple[slice, ...] | None], np.ndarray
    ],
    run_dask_block: Callable[[np.ndarray], np.ndarray] | None = None,
    out_dtype_override: np.dtype[Any] | None = None,
) -> Any:
    """Dispatch an already-transposed ``(*leading_dims, *hdims)`` DataArray lazily or slabbed."""
    _validate_chunk_size_arg(chunk_size, 1)
    if is_dask_xarray(transposed):
        if run_dask_block is None:
            raise RuntimeError(f"{operator_name} does not support Dask blocks")
        aligned = _apply_lazy_da_named_chunks(transposed, leading_dims, hdims, chunks)
        horiz_shape = tuple(int(aligned.sizes[d]) for d in hdims)
        return _run_horiz_lazy_array(
            aligned.data,
            horiz_shape=horiz_shape,
            tgt_shape=tgt_shape,
            axis=-1,
            chunk_size=chunk_size,
            num_threads=num_threads,
            out_dtype_override=out_dtype_override,
            run_block=run_dask_block,
        )

    leading_shape = tuple(int(transposed.sizes[d]) for d in leading_dims)
    raw_data = np.asarray(transposed.data)
    work_dtype = (
        np.dtype(np.float32) if raw_data.dtype == np.float32 else np.dtype(np.float64)
    )
    eff_out_dtype = (
        work_dtype if out_dtype_override is None else np.dtype(out_dtype_override)
    )
    if leading_shape and 0 in leading_shape:
        return np.empty(leading_shape + tgt_shape, dtype=eff_out_dtype)

    chunk_sizes = resolve_named_chunks(transposed, leading_dims, chunks)
    if chunk_sizes is None or not leading_dims:
        return run_eager_slab(raw_data, leading_shape, None)

    slices = _iter_leading_box_slices(leading_shape, chunk_sizes)
    if len(slices) == 1:
        return run_eager_slab(raw_data, leading_shape, slices[0])

    n_hdims = len(hdims)
    trailing_slices = (slice(None),) * n_hdims
    tgt_slices = (slice(None),) * len(tgt_shape)
    out_buf = np.empty(leading_shape + tgt_shape, dtype=eff_out_dtype)
    for lead_slice in slices:
        sub = raw_data[lead_slice + trailing_slices]
        sub_lead = tuple(s.stop - s.start for s in lead_slice)
        out_buf[lead_slice + tgt_slices] = run_eager_slab(sub, sub_lead, lead_slice)
    return out_buf


def grid_to_conservative_spec(grid) -> dict[str, Any]:
    """Convert any supported Gaussian, RegularLatLon, HEALPix, or CubedSphere grid to a native spec dict."""
    if isinstance(grid, Mapping) and "kind" in grid:
        return dict(grid)
    parsed = parse_grid(grid)
    if isinstance(parsed, (HealpixGrid, CubedSphereGrid)):
        return parsed.to_conservative_spec()
    if isinstance(parsed, GaussianGrid):
        lats_rad = np.deg2rad(_gaussian_latitudes_ecmwf_ro(parsed.nlat))
        nloen = (
            np.asarray(parsed.pl, dtype=np.int64)
            if parsed.is_reduced
            else np.full(parsed.nlat, parsed.work_nlon, dtype=np.int64)
        )
        return {
            "kind": "gaussian",
            "lats_rad": lats_rad,
            "nloen": nloen,
            "lon0_rad": 0.0,
            "use_gaussian_weights": True,
        }
    if isinstance(parsed, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(parsed)
        return {
            "kind": "regular_ll",
            "lats_rad": np.deg2rad(lats_deg),
            "lons_rad": np.deg2rad(lons_deg),
        }
    raise ValueError(
        "conservative regridding supports Gaussian (F/O/N), RegularLatLon (LL), "
        f"HealpixGrid (H/HN), and CubedSphereGrid (C*), got {type(parsed).__name__}"
    )


def grid_cell_areas(grid) -> np.ndarray:
    """Return exact spherical cell solid angles [steradians] (sum = ``4*pi`` on global grids)."""
    if not isinstance(grid, Mapping):
        parsed = parse_grid(grid)
        if isinstance(parsed, CubedSphereGrid):
            return parsed.cell_areas_sr()
    spec = grid_to_conservative_spec(grid)
    if spec.get("kind") == "cubed_sphere":
        fn = _load_native_fn("cubed_sphere_cell_areas_sr")
        return np.asarray(
            fn(
                int(spec["n"]),
                layout=get_opt_str(spec, "layout", "equiangular"),
                earth_radius=get_opt_float(spec, "earth_radius", 6_371_229.0),
            ),
            dtype=np.float64,
        )
    fn = _load_native_fn("grid_cell_areas")
    return np.asarray(fn(spec), dtype=np.float64)


def _grid_packed_latlon_rad(grid) -> tuple[np.ndarray, np.ndarray]:
    """Return target ``(lats_rad, lons_rad)`` applying ``deg2rad`` on 1D axes before meshgrid."""
    if isinstance(grid, CubedSphereGrid):
        return grid.latlon_rad()
    if isinstance(grid, HealpixGrid):
        return _cached_healpix_latlon_rad(grid.nside, grid.order)
    if isinstance(grid, GaussianGrid):
        if grid.is_reduced:
            return _packed_latlon_rad_2pi_ro(grid)
        lats_1d = np.deg2rad(_gaussian_latitudes_ecmwf_ro(grid.nlat))
        lons_1d = np.arange(grid.work_nlon, dtype=np.float64) * (
            2.0 * np.pi / grid.work_nlon
        )
        return np.meshgrid(lats_1d, lons_1d, indexing="ij")
    if isinstance(grid, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(grid)
        lats_1d = np.deg2rad(lats_deg)
        lons_1d = np.deg2rad(lons_deg)
        return np.meshgrid(lats_1d, lons_1d, indexing="ij")
    if isinstance(grid, ProjectedGrid):
        lats_deg, lons_deg, _, _, _ = grid.latlon_and_rotation()
        return np.deg2rad(lats_deg), np.deg2rad(lons_deg)
    raise ValueError(f"unsupported grid type: {type(grid).__name__}")


def _wrap_da_target(
    out_arr: np.ndarray,
    source_da: xr.DataArray,
    leading_dims: list[str],
    source_grid,
    target_grid,
    *,
    method: str,
    keep_attrs: bool,
) -> xr.DataArray:
    coords = _leading_coords(source_da, leading_dims)
    attrs = dict(source_da.attrs) if keep_attrs else {}
    if isinstance(source_grid, GaussianGrid):
        attrs = preserve_source_grid_attrs(attrs, source_grid)

    hdims, hcoords = _target_horiz_coords(target_grid)
    dims = tuple(leading_dims) + hdims
    coords.update(hcoords)

    attrs = update_target_grid_attrs(attrs, target_grid)
    attrs["fullpos_regrid_method"] = method
    attrs = append_history(
        attrs,
        format_regrid_history(
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            chunk_size=None,
        ),
    )
    xr = import_xarray()
    return xr.DataArray(
        out_arr, dims=dims, coords=coords, name=source_da.name, attrs=attrs
    )


def _resolve_source_for_obj(obj, source_grid):
    if source_grid is not None:
        return parse_grid(source_grid)
    if is_xarray(obj):
        inferred = infer_source_grid(obj)
        return parse_grid(inferred)
    raise ValueError("source_grid is required for NumPy array inputs")


def _normalize_conservative_order_and_limiter(
    order: int | None,
    limiter: str | None,
) -> tuple[int, str]:
    resolved_order = 1 if order is None else int(order)
    if resolved_order not in (1, 2):
        raise ValueError(f"conservative order must be 1 or 2, got {order!r}")
    if limiter is None:
        return resolved_order, "none"
    if not isinstance(limiter, str):
        raise ValueError(
            f"limiter must be 'barth_jespersen', 'none', or None, got {limiter!r}"
        )
    key = limiter.strip().lower().replace("-", "_")
    if key in {"barth_jespersen", "bj", "monotone"}:
        return resolved_order, "barth_jespersen"
    if key in {"none", "off", "unlimited"}:
        return resolved_order, "none"
    raise ValueError(
        f"unknown conservative_2nd limiter={limiter!r}; expected 'barth_jespersen' or 'none'"
    )


def _normalize_property_preservation(
    property_preservation: str | None,
    bounds: str,
    min_val: float | None,
    max_val: float | None,
) -> tuple[str | None, str, float | None, float | None]:
    if property_preservation is None:
        norm_pp: str | None = None
    elif isinstance(property_preservation, str):
        key = property_preservation.strip().lower().replace("-", "_")
        if key in {"none", "off"}:
            norm_pp = None
        elif key in {"caas", "clip_and_assured_sum"}:
            norm_pp = "caas"
        elif key in {"fct", "flux_corrected_transport", "zalesak"}:
            norm_pp = "fct"
        else:
            raise ValueError(
                f"unknown property_preservation={property_preservation!r}; "
                "expected None, 'caas', or 'fct'"
            )
    else:
        raise ValueError(
            f"property_preservation must be None, 'caas', or 'fct', got {property_preservation!r}"
        )

    if not isinstance(bounds, str):
        raise ValueError(f"bounds must be 'local' or 'global', got {bounds!r}")
    b_key = bounds.strip().lower().replace("-", "_")
    if b_key in {"local", "stencil"}:
        norm_bounds = "local"
    elif b_key == "global":
        norm_bounds = "global"
    else:
        raise ValueError(f"unknown bounds={bounds!r}; expected 'local' or 'global'")

    mn = None if min_val is None else float(min_val)
    mx = None if max_val is None else float(max_val)
    if mn is not None and not np.isfinite(mn):
        raise ValueError(f"min_val must be finite, got {min_val!r}")
    if mx is not None and not np.isfinite(mx):
        raise ValueError(f"max_val must be finite, got {max_val!r}")
    if mn is not None and mx is not None and mn > mx:
        raise ValueError(f"min_val ({mn}) must be <= max_val ({mx})")
    return norm_pp, norm_bounds, mn, mx


def _call_conservative_native(
    flat: np.ndarray,
    src_spec: dict[str, object],
    tgt_spec: dict[str, object],
    *,
    order: int,
    limiter: str,
    src_mask: np.ndarray | None,
    missing_mode: str,
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
) -> np.ndarray:
    if src_spec.get("kind") == "cubed_sphere" or tgt_spec.get("kind") == "cubed_sphere":
        if order != 1:
            raise ValueError(
                "second-order conservative remapping is not supported for CubedSphereGrid; use order=1"
            )
        if property_preservation is not None:
            raise ValueError(
                f"property_preservation={property_preservation!r} is not supported for CubedSphereGrid; use caas_filter() post-remapping"
            )
        fn = _load_native_fn("apply_cubed_sphere_conservative_batch")
        return np.asarray(
            fn(flat, src_spec, tgt_spec, src_mask=src_mask, missing_mode=missing_mode)
        )
    if property_preservation is not None or (flat.ndim >= 2 and flat.shape[0] == 0):
        fn = _load_native_fn("apply_conservative_fct_batch")
        return np.asarray(
            fn(
                flat,
                src_spec,
                tgt_spec,
                order=int(order),
                limiter=limiter,
                property_preservation=property_preservation,
                bounds=bounds,
                min_val=min_val,
                max_val=max_val,
                src_mask=src_mask,
                missing_mode=missing_mode,
            )
        )
    if order == 1:
        fn = _load_native_fn("apply_conservative_batch")
        return np.asarray(
            fn(flat, src_spec, tgt_spec, src_mask=src_mask, missing_mode=missing_mode)
        )
    fn = _load_native_fn("apply_conservative_2nd_batch")
    return np.asarray(
        fn(
            flat,
            src_spec,
            tgt_spec,
            limiter=limiter,
            src_mask=src_mask,
            missing_mode=missing_mode,
        )
    )


def _slice_box_mask(
    mask_arg: np.ndarray | None,
    leading_shape: tuple[int, ...],
    lead_slice: tuple[slice, ...] | None,
    n_pts: int,
) -> np.ndarray | None:
    if (
        mask_arg is None
        or mask_arg.ndim == 1
        or lead_slice is None
        or not leading_shape
    ):
        return mask_arg
    sub = mask_arg.reshape((*leading_shape, n_pts))[lead_slice]
    return np.ascontiguousarray(sub.reshape((-1, n_pts)))


def _run_masked_da_arrays(
    da: xr.DataArray,
    *,
    src_shape: tuple[int, ...],
    n_src: int,
    tgt_shape: tuple[int, ...],
    hdims: tuple[str, ...],
    leading_dims: list[str],
    raw_mask: Any,
    chunks: dict[str, int] | None,
    chunk_size: ChunkSizeSpec,
    num_threads: int | None,
    operator_name: str,
    run_moved: Callable[[np.ndarray, tuple[int, ...], np.ndarray | None], np.ndarray],
    src_parsed: Any = None,
) -> Any:
    """Execute a DataArray lazily (Dask) or slabbed (eager) with optional 1D/2D source mask."""
    target_dims = (*leading_dims, *hdims)
    transposed = da if da.dims == target_dims else da.transpose(*target_dims)
    leading_shape = transposed.shape[: len(leading_dims)]
    orient = (
        _resolve_regular_grid_orient(transposed, hdims, src_parsed)
        if src_parsed is not None
        else _IDENTITY_ORIENT
    )
    has_orient = not orient.is_identity
    mask_orient = (
        _resolve_mask_orient(raw_mask, hdims, src_parsed, fallback_orient=orient)
        if src_parsed is not None
        else _IDENTITY_ORIENT
    )
    has_mask_orient = not mask_orient.is_identity

    if is_dask_xarray(transposed):
        if raw_mask is not None and (
            is_dask_xarray(raw_mask) or is_dask_array(raw_mask)
        ):
            raise ValueError(
                "Dask-backed src_mask is not supported; pass NumPy/eager mask"
            )
        mask_arg = _prepare_conservative_mask(
            raw_mask,
            src_shape=src_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            da_dims=tuple(str(d) for d in da.dims),
            leading_dims=leading_dims,
            hdims=hdims,
            grid=src_parsed,
        )
        if mask_arg is not None and has_mask_orient:
            mask_arg = _apply_regular_grid_orient_to_mask(
                mask_arg, mask_orient, horiz_shape=src_shape
            )
        aligned = _apply_lazy_da_named_chunks(transposed, leading_dims, hdims, chunks)
        aux_lead: tuple[Any, ...] = (
            (mask_arg.reshape((*leading_shape, *src_shape)),)
            if (mask_arg is not None and mask_arg.ndim >= 2)
            else ()
        )

        def _lazy_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
            blk_lead = blk.shape[: blk.ndim - len(hdims)]
            blk_in = _apply_regular_grid_orient(blk, orient) if has_orient else blk
            blk_mask = (
                aux_blks[0].reshape((-1, n_src)).astype(bool, copy=False)
                if aux_blks
                else mask_arg
            )
            return run_moved(blk_in, blk_lead, blk_mask)

        return _run_horiz_lazy_array(
            aligned.data,
            horiz_shape=src_shape,
            tgt_shape=tgt_shape,
            axis=-1,
            chunk_size=chunk_size,
            num_threads=num_threads,
            aux_leading_arrays=aux_lead,
            run_block=_lazy_block,
        )

    mask_arg = _prepare_conservative_mask(
        raw_mask,
        src_shape=src_shape,
        leading_shape=leading_shape,
        n_src=n_src,
        da_dims=tuple(str(d) for d in da.dims),
        leading_dims=leading_dims,
        hdims=hdims,
        grid=src_parsed,
    )
    if mask_arg is not None and has_mask_orient:
        mask_arg = _apply_regular_grid_orient_to_mask(
            mask_arg, mask_orient, horiz_shape=src_shape
        )
    return _execute_da_chunks_or_slabs(
        transposed,
        leading_dims=leading_dims,
        hdims=hdims,
        tgt_shape=tgt_shape,
        chunks=chunks,
        chunk_size=chunk_size,
        num_threads=num_threads,
        operator_name=operator_name,
        run_eager_slab=lambda sub_data, sub_lead, lead_slice: run_moved(
            _apply_regular_grid_orient(sub_data, orient) if has_orient else sub_data,
            sub_lead,
            _slice_box_mask(mask_arg, leading_shape, lead_slice, n_src),
        ),
    )


def _dispatch_horiz_masked_values(
    values: Any,
    *,
    src_parsed: Any,
    src_shape: tuple[int, ...],
    n_src: int,
    tgt_shape: tuple[int, ...],
    raw_mask: Any,
    axis: int | tuple[int, ...],
    chunk_size: ChunkSizeSpec,
    chunks: dict[str, int] | None,
    num_threads: int | None,
    operator_name: str,
    run_moved: Callable[
        [np.ndarray, tuple[int, ...], tuple[int, ...], np.ndarray | None], np.ndarray
    ],
    wrap_da: Callable[[Any, xr.DataArray, list[str]], xr.DataArray],
    pre_hdims: tuple[tuple[str, ...], list[str]] | None = None,
) -> Any:
    """Unified DataArray, lazy Dask array, and eager NumPy array horizontal dispatch."""
    if is_dataarray(values):
        if pre_hdims is not None:
            hdims, leading_dims = pre_hdims
        else:
            hdims, leading_dims = _extract_da_horiz_dims(values, src_parsed)
        eff_src_shape = tuple(int(values.sizes[d]) for d in hdims)
        out_arr = _run_masked_da_arrays(
            values,
            src_shape=eff_src_shape,
            n_src=n_src,
            tgt_shape=tgt_shape,
            hdims=hdims,
            leading_dims=leading_dims,
            raw_mask=raw_mask,
            chunks=chunks,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=operator_name,
            run_moved=lambda blk, blk_lead, blk_mask: run_moved(
                blk, blk_lead, eff_src_shape, blk_mask
            ),
            src_parsed=src_parsed,
        )
        return wrap_da(out_arr, values, leading_dims)

    if is_dask_array(values):
        if raw_mask is not None and (
            is_dask_xarray(raw_mask) or is_dask_array(raw_mask)
        ):
            raise ValueError(
                "Dask-backed src_mask is not supported; pass NumPy/eager mask"
            )
        eff_src_shape = _resolve_input_horiz_shape(
            values.shape, src_shape, src_parsed, axis
        )
        axes = _resolve_horizontal_axes(values, eff_src_shape, axis)
        leading_axes = tuple(i for i in range(values.ndim) if i not in axes)
        leading_shape = tuple(int(values.shape[i]) for i in leading_axes)
        mask_arg = _prepare_conservative_mask(
            raw_mask,
            src_shape=eff_src_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            axis=axis,
            grid=src_parsed,
        )
        aux_lead: tuple[Any, ...] = ()
        if mask_arg is not None and mask_arg.ndim >= 2:
            perm = leading_axes + axes
            mask_moved = mask_arg.reshape((*leading_shape, *eff_src_shape))
            if perm != tuple(range(values.ndim)):
                inv_perm = tuple(perm.index(i) for i in range(values.ndim))
                mask_aux = mask_moved.transpose(inv_perm)
            else:
                mask_aux = mask_moved
            aux_lead = (mask_aux,)

        def _lazy_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
            blk_lead = blk.shape[: blk.ndim - len(eff_src_shape)]
            blk_mask = (
                aux_blks[0].reshape((-1, n_src)).astype(bool, copy=False)
                if aux_blks
                else mask_arg
            )
            return run_moved(blk, blk_lead, eff_src_shape, blk_mask)

        return _run_horiz_lazy_array(
            values,
            horiz_shape=eff_src_shape,
            tgt_shape=tgt_shape,
            axis=axis,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            aux_leading_arrays=aux_lead,
            run_block=_lazy_block,
        )

    arr = np.asarray(values)
    eff_src_shape = _resolve_input_horiz_shape(arr.shape, src_shape, src_parsed, axis)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, eff_src_shape, axis)
    mask_arg = _prepare_conservative_mask(
        raw_mask,
        src_shape=eff_src_shape,
        leading_shape=leading_shape,
        n_src=n_src,
        axis=axis,
        grid=src_parsed,
    )
    result = run_moved(moved, leading_shape, eff_src_shape, mask_arg)
    return _restore_horiz_axes(result, tgt_shape, orig_axes, len(eff_src_shape))


def _copy_untransformed_dataset_vars(
    values: xr.Dataset,
    *,
    data_vars: dict[str, Any],
    used_dims: set[str],
    variables: Any,
    skip_non_horizontal: bool,
) -> set[str] | None:
    ds_refs = _referenced_grid_mapping_names(values)
    if variables is None and skip_non_horizontal:
        for name, da in values.data_vars.items():
            name_s = str(name)
            if name_s not in data_vars:
                if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                    continue
                cleaned = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
                data_vars[name_s] = cleaned.variable
                used_dims.update(str(d) for d in cleaned.dims)
    return ds_refs


def _run_conservative_dataset(
    values: xr.Dataset,
    *,
    source_grid: Any,
    tgt_parsed: Any,
    method_label: str,
    variables: Any,
    skip_non_horizontal: bool,
    keep_attrs: bool,
    run_da_arrays: Callable[
        [xr.DataArray, Any, dict[str, object], tuple[str, ...], list[str]], Any
    ],
    chunks: Mapping[str, int] | None = None,
    parse_grid_fn: Callable[[Any], Any] = parse_grid,
    resolve_source_fn: Callable[[Any, Any], Any] = _resolve_source_for_obj,
    to_spec_fn: Callable[[Any], dict[str, object]] = grid_to_conservative_spec,
) -> xr.Dataset:
    """Shared Dataset driver for conservative regridding and gridbox statistics."""
    xr = import_xarray()
    selected = (
        list(values.data_vars) if variables is None else [str(v) for v in variables]
    )
    missing = [name for name in selected if name not in values.data_vars]
    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")
    validate_dataset_chunks(values, chunks)

    data_vars: dict[str, Any] = {}
    used_dims: set[str] = set()
    replaced_hdims: set[str] = set()
    ds_coords: dict[str, Any] = {}
    src_spec_cache: dict[object, dict[str, object]] = {}
    var_patch_cache: dict[object, tuple[dict[str, Any], str]] = {}
    explicit_src = parse_grid_fn(source_grid) if source_grid is not None else None
    ds_source_grid = _infer_dataset_source_grid_fallback(
        values, explicit_src, parse_fn=parse_grid_fn
    )
    tgt_horiz_dims, tgt_horiz_vars = _target_horiz_vars(xr, tgt_parsed)
    tgt_patch = update_target_grid_attrs({}, tgt_parsed)
    any_transformed = False

    for name in selected:
        da = values[name]
        try:
            eff_src = _effective_dataset_var_source_grid(
                da, explicit_src, ds_source_grid
            )
            src_parsed = eff_src if eff_src is not None else resolve_source_fn(da, None)
            hdims, leading_dims = _extract_da_horiz_dims(da, src_parsed)
        except ValueError:
            if (
                variables is None
                and skip_non_horizontal
                and not _is_invalid_grid_metadata(da)
            ):
                continue
            raise
        src_spec = src_spec_cache.get(src_parsed)
        if src_spec is None:
            src_spec = to_spec_fn(src_parsed)
            src_spec_cache[src_parsed] = src_spec
        meta_entry = var_patch_cache.get(src_parsed)
        if meta_entry is None:
            meta_entry = _build_grid_attr_patch(
                src_parsed,
                tgt_parsed,
                tgt_patch=tgt_patch,
                method_label=method_label,
            )
            var_patch_cache[src_parsed] = meta_entry
        grid_patch, history_line = meta_entry
        out_arr = run_da_arrays(da, src_parsed, src_spec, hdims, leading_dims)
        out_dims = (*leading_dims, *tgt_horiz_dims)
        var_attrs = _apply_var_attrs_patch(
            da.attrs,
            grid_patch=grid_patch,
            history_line=history_line,
            keep_attrs=keep_attrs,
        )
        data_vars[str(name)] = xr.Variable(out_dims, out_arr, var_attrs)
        used_dims.update(out_dims)
        replaced_hdims.update(hdims)
        any_transformed = True

    ds_refs = _copy_untransformed_dataset_vars(
        values,
        data_vars=data_vars,
        used_dims=used_dims,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
    )
    if any_transformed:
        ds_coords.update(tgt_horiz_vars)

    ds_attrs = _finalize_dataset_coords_and_attrs(
        values,
        data_vars=data_vars,
        used_dims=used_dims,
        replaced_hdims=replaced_hdims,
        ds_coords=ds_coords,
        ds_refs=ds_refs,
        source_grid=source_grid,
        tgt_parsed=tgt_parsed,
        method_label=method_label,
        keep_attrs=keep_attrs,
    )
    return xr.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)


@overload
def conservative_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    stat: str | None = None,
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def conservative_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    stat: str | None = None,
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def conservative_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    stat: str | None = None,
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def conservative_interpolate(
    values,
    *,
    source_grid=None,
    target_grid,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    stat: str | None = None,
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask=None,
    source_mask=None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """Area-weighted conservative regridding (`order=1` MIR ``gridbox`` or `order=2` monotone/FCT/CAAS).

    Supports Regular/Reduced Gaussian (``F``/``O``/``N``), Regular Lat-Lon (``LL``),
    and HEALPix (``H<N>`` / ``HN<N>``) source and target grids, with optional boolean
    ``src_mask``/``source_mask`` and automatic NaN weight renormalization.
    Optional ``property_preservation="caas" | "fct"`` enforces strict ``bounds="local" | "global"``
    intersected with ``min_val``/``max_val`` while conserving global integral mass to ``< 1e-13``.
    When ``stat`` is provided (e.g. ``"max"``, ``"min"``, ``"stddev"``, ``"median"``,
    ``"quantile"``), delegates to :func:`gridbox_statistics` over ``order=1`` cell overlaps.
    Preserves native ``float32`` and ``float64`` dtypes without silent upcasting.
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    _validate_chunk_size_arg(chunk_size, 1)
    resolved_order, norm_limiter = _normalize_conservative_order_and_limiter(
        order, limiter
    )
    norm_pp, norm_bounds, mn_val, mx_val = _normalize_property_preservation(
        property_preservation, bounds, min_val, max_val
    )
    if stat is not None or quantile is not None:
        if norm_pp is not None:
            raise ValueError(
                "property_preservation is not supported with stat/quantile gridbox_statistics"
            )
        if resolved_order != 1:
            raise ValueError(
                "conservative_interpolate with stat/quantile only supports order=1"
            )
        from .gridbox_stats import gridbox_statistics

        return gridbox_statistics(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            stat=stat,
            quantile=quantile,
            weighted_quantile=weighted_quantile,
            disambiguate_max=disambiguate_max,
            src_mask=src_mask,
            source_mask=source_mask,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    tgt_parsed = parse_grid(target_grid)
    geom_cache = get_active_prepared_geom()
    cached_tgt_spec = (
        geom_cache.get_conservative_target_spec(tgt_parsed)
        if geom_cache is not None
        else None
    )
    tgt_spec = (
        cached_tgt_spec
        if cached_tgt_spec is not None
        else grid_to_conservative_spec(tgt_parsed)
    )
    tgt_shape = _grid_horiz_shape(tgt_parsed)
    method_label = "conservative" if resolved_order == 1 else "conservative_2nd"

    def _run_moved(
        moved: np.ndarray,
        leading_shape: tuple[int, ...],
        src_shape: tuple[int, ...],
        src_spec: dict[str, object],
        mask_arg: np.ndarray | None,
    ) -> np.ndarray:
        work_dtype = (
            np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
        )
        return _run_horiz_slabbed_moved(
            moved,
            leading_shape=leading_shape,
            horiz_shape=src_shape,
            tgt_shape=tgt_shape,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=method_label,
            mask_arg=mask_arg,
            rust_self_chunked=(norm_pp is None),
            run_slab=lambda flat_slab, m_slab: _call_conservative_native(
                flat_slab,
                src_spec,
                tgt_spec,
                order=resolved_order,
                limiter=norm_limiter,
                src_mask=m_slab,
                missing_mode=policy,
                property_preservation=norm_pp,
                bounds=norm_bounds,
                min_val=mn_val,
                max_val=mx_val,
            ),
        )

    def _run_da_arrays(
        da: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
    ) -> Any:
        src_shape = tuple(int(da.sizes[d]) for d in hdims)
        return _run_masked_da_arrays(
            da,
            src_shape=src_shape,
            n_src=_grid_size(src_parsed),
            tgt_shape=tgt_shape,
            hdims=hdims,
            leading_dims=leading_dims,
            raw_mask=raw_mask,
            chunks=project_chunks_for_var(da, chunks),
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=method_label,
            run_moved=lambda blk, blk_lead, blk_mask: _run_moved(
                blk, blk_lead, src_shape, src_spec, blk_mask
            ),
            src_parsed=src_parsed,
        )

    if is_dataset(values):
        return _run_conservative_dataset(
            values,
            source_grid=source_grid,
            tgt_parsed=tgt_parsed,
            method_label=method_label,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
            run_da_arrays=_run_da_arrays,
            chunks=chunks,
        )

    src_parsed = _resolve_source_for_obj(values, source_grid)
    cached_src_spec = (
        geom_cache.get_conservative_source_spec(src_parsed)
        if geom_cache is not None
        else None
    )
    src_spec = (
        cached_src_spec
        if cached_src_spec is not None
        else grid_to_conservative_spec(src_parsed)
    )
    return _dispatch_horiz_masked_values(
        values,
        src_parsed=src_parsed,
        src_shape=_grid_horiz_shape(src_parsed),
        n_src=_grid_size(src_parsed),
        tgt_shape=tgt_shape,
        raw_mask=raw_mask,
        axis=axis,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        operator_name=method_label,
        run_moved=lambda moved, lead, s_shape, mask_arg: _run_moved(
            moved, lead, s_shape, src_spec, mask_arg
        ),
        wrap_da=lambda out_arr, da_in, lead_dims: _wrap_da_target(
            out_arr,
            da_in,
            lead_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=keep_attrs,
        ),
    )


def _resolve_hybrid_ab_for_mass_weighted(
    *,
    nlev: int,
    hybrid_coefficients=None,
    a=None,
    b=None,
    da=None,
    hybrid_dim: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if a is not None or b is not None:
        if a is None or b is None:
            raise ValueError("pass both `a` and `b` hybrid half-level coefficients")
        if hybrid_coefficients is not None:
            raise ValueError("pass either hybrid_coefficients or (a, b), not both")
        ak = np.asarray(a, dtype=np.float64).reshape(-1)
        bk = np.asarray(b, dtype=np.float64).reshape(-1)
    elif hybrid_coefficients is not None:
        from .._vertical.pressure import _coefficients_from_source

        ak, bk = _coefficients_from_source(
            hybrid_coefficients, expected_half_levels=nlev + 1
        )
    elif da is not None and da.attrs.get("GRIB_pv") is not None:
        from .._vertical.pressure import _coefficients_from_grib_pv

        ak, bk = _coefficients_from_grib_pv(da.attrs["GRIB_pv"])
    else:
        raise ValueError(
            "dp or (surface_pressure/sp + hybrid_coefficients/(a, b) or GRIB_pv) is required"
        )

    expected_half = nlev + 1
    if (
        da is not None
        and hybrid_dim is not None
        and (ak.size != expected_half or bk.size != expected_half)
    ):
        from .._vertical.pressure import _select_hybrid_coefficients_for_levels

        ak, bk = _select_hybrid_coefficients_for_levels(
            da,
            hybrid_dim=hybrid_dim,
            ak=ak,
            bk=bk,
            expected_half_levels=expected_half,
        )
    if ak.size != expected_half or bk.size != expected_half:
        raise ValueError(
            f"hybrid half-level coefficients must have length {expected_half} for {nlev} levels, "
            f"got {ak.size} and {bk.size}"
        )
    return ak, bk


def _resolve_empty_dp_mode(empty_dp: str | float) -> tuple[str, float]:
    if isinstance(empty_dp, str):
        key = empty_dp.strip().lower()
        if key == "nan":
            return "fill", float("nan")
        if key == "zero":
            return "fill", 0.0
        if key == "error":
            return "error", 0.0
        raise ValueError(
            f"unknown empty_dp={empty_dp!r}; expected 'nan', 'zero', 'error', or float"
        )
    return "fill", float(empty_dp)


def _mass_weighted_core(
    flat_q: np.ndarray,
    work_dtype: np.dtype,
    src_spec: dict[str, object],
    tgt_spec: dict[str, object],
    *,
    dp: np.ndarray | None = None,
    sp: np.ndarray | None = None,
    da: np.ndarray | None = None,
    db: np.ndarray | None = None,
    nlev: int = 1,
    inner_stride: int = 1,
    order: int,
    limiter: str,
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    mask_arg: np.ndarray | None,
    policy: str,
    empty_mode: str,
    empty_fill: float,
    return_dp: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    dp_in = None if dp is None else np.asarray(dp, dtype=work_dtype)
    if dp_in is not None and not dp_in.flags.c_contiguous:
        dp_in = np.ascontiguousarray(dp_in, dtype=work_dtype)
    sp_in = None if sp is None else np.asarray(sp, dtype=work_dtype)
    if sp_in is not None and not sp_in.flags.c_contiguous:
        sp_in = np.ascontiguousarray(sp_in, dtype=work_dtype)
    da_in = None if da is None else np.ascontiguousarray(da, dtype=np.float64)
    db_in = None if db is None else np.ascontiguousarray(db, dtype=np.float64)

    if property_preservation is not None or (flat_q.ndim >= 2 and flat_q.shape[0] == 0):
        fn = _load_native_fn("conservative_mass_weighted_fct_batch")
        res = fn(
            flat_q,
            src_spec,
            tgt_spec,
            dp=dp_in,
            sp=sp_in,
            da=da_in,
            db=db_in,
            nlev=int(nlev),
            inner_stride=int(inner_stride),
            order=int(order),
            limiter=limiter,
            property_preservation=property_preservation,
            bounds=bounds,
            min_val=min_val,
            max_val=max_val,
            src_mask=mask_arg,
            missing_mode=policy,
            empty_error=(empty_mode == "error"),
            empty_fill=float(empty_fill),
            return_dp=bool(return_dp),
        )
    else:
        fn = _load_native_fn("conservative_mass_weighted_batch")
        res = fn(
            flat_q,
            src_spec,
            tgt_spec,
            dp=dp_in,
            sp=sp_in,
            da=da_in,
            db=db_in,
            nlev=int(nlev),
            inner_stride=int(inner_stride),
            order=int(order),
            limiter=limiter,
            src_mask=mask_arg,
            missing_mode=policy,
            empty_error=(empty_mode == "error"),
            empty_fill=float(empty_fill),
            return_dp=bool(return_dp),
        )
    if return_dp:
        q_tgt, dp_tgt = res
        return q_tgt, dp_tgt
    return res, None


def _align_labeled_surface_pressure(
    sp_obj: Any,
    *,
    src_shape: tuple[int, ...],
    grid: Any,
    transposed: Any = None,
    hdims: tuple[str, ...] | None = None,
    hdim: str | None = None,
) -> np.ndarray:
    """Normalize and align a 2D or N-D surface pressure DataArray or ndarray."""
    if not is_dataarray(sp_obj):
        return np.asarray(sp_obj)
    from .._vertical.pressure import _normalize_surface_pressure

    sp_norm = _normalize_surface_pressure(sp_obj)
    if transposed is not None and hdims is not None:
        if hdim is not None and hdim in sp_norm.dims:
            raise ValueError(f"surface_pressure must not contain hybrid dim {hdim!r}")
        non_lev_dims = tuple(d for d in transposed.dims if d != hdim)
        if set(sp_norm.dims) == set(hdims):
            sp_t = (
                sp_norm if tuple(sp_norm.dims) == hdims else sp_norm.transpose(*hdims)
            )
            return np.asarray(sp_t.values)
        if set(sp_norm.dims).issubset(non_lev_dims):
            sp_order = tuple(d for d in non_lev_dims if d in sp_norm.dims)
            sp_t = (
                sp_norm
                if tuple(sp_norm.dims) == sp_order
                else sp_norm.transpose(*sp_order)
            )
            for d in non_lev_dims:
                if d not in sp_t.dims:
                    sp_t = sp_t.expand_dims(
                        {
                            d: transposed.coords[d]
                            if d in transposed.coords
                            else transposed.sizes[d]
                        }
                    )
            sp_t = sp_t.transpose(*non_lev_dims)
            return np.asarray(sp_t.values)
        raise ValueError(
            f"surface_pressure dims {sp_norm.dims} are incompatible with {transposed.dims}"
        )

    n_src = int(np.prod(src_shape))
    if sp_norm.ndim == 1 and sp_norm.size == n_src:
        return np.asarray(sp_norm.values)
    try:
        sp_hdims, sp_lead = _extract_da_horiz_dims(
            sp_norm, grid=grid, expected_shape=src_shape
        )
    except ValueError:
        return np.asarray(sp_norm.values)
    sp_order = (*sp_lead, *sp_hdims)
    sp_aligned = (
        sp_norm if tuple(sp_norm.dims) == sp_order else sp_norm.transpose(*sp_order)
    )
    return np.asarray(sp_aligned.values)


def _prepare_raw_dp(
    dp: Any,
    *,
    values_shape: tuple[int, ...],
    leading_shape: tuple[int, ...],
    src_shape: tuple[int, ...],
    n_src: int,
    axis: int | tuple[int, ...],
    grid: Any,
) -> tuple[np.ndarray, bool]:
    """Align ``dp`` for raw NumPy/Dask paths, returning ``(dp_aligned, is_spatial_only)``."""
    dp_da_aligned = False
    if is_dataarray(dp):
        try:
            dp_hdims, dp_lead = _extract_da_horiz_dims(dp, grid)
        except ValueError:
            dp_np = np.asarray(dp.values)
        else:
            dp_order = (*dp_lead, *dp_hdims)
            dp_aligned = dp if tuple(dp.dims) == dp_order else dp.transpose(*dp_order)
            dp_np = np.asarray(dp_aligned.values)
            dp_da_aligned = True
    else:
        dp_np = np.asarray(dp)

    if dp_np.shape == src_shape or dp_np.shape == (n_src,):
        return dp_np.reshape((n_src,)), True
    if not dp_da_aligned and dp_np.shape == values_shape:
        dp_moved, _, _ = _move_horiz_to_end(dp_np, src_shape, axis)
        return dp_moved, False
    if (
        leading_shape
        and dp_np.ndim >= len(src_shape)
        and dp_np.shape[-len(src_shape) :] == src_shape
    ):
        return np.broadcast_to(dp_np, leading_shape + src_shape), False
    raise ValueError(
        f"dp shape {dp_np.shape} is incompatible with values shape {values_shape} and source shape {src_shape}"
    )


def _prepare_raw_surface_pressure(
    raw_sp: Any,
    *,
    values_shape: tuple[int, ...],
    src_shape: tuple[int, ...],
    n_src: int,
    grid: Any,
    orig_axes: tuple[int, ...] | None,
    orig_lev_ax: int | None,
) -> np.ndarray:
    """Align surface pressure for raw NumPy/Dask mass-weighted conservative paths."""
    sp_is_da = is_dataarray(raw_sp)
    sp_val = _align_labeled_surface_pressure(
        raw_sp,
        src_shape=src_shape,
        grid=grid,
    )
    arr_no_lev_shape = tuple(
        values_shape[i] for i in range(len(values_shape)) if i != orig_lev_ax
    )
    if (
        not sp_is_da
        and orig_axes is not None
        and sp_val.shape != src_shape
        and sp_val.shape != (n_src,)
        and sp_val.shape == arr_no_lev_shape
    ):
        sp_axes = tuple(
            a - 1 if (orig_lev_ax is not None and orig_lev_ax < a) else a
            for a in orig_axes
        )
        sp_moved, _, _ = _move_horiz_to_end(sp_val, src_shape, sp_axes)
        return sp_moved
    return sp_val


def _expand_sp_for_lazy_aux(
    sp_flat: np.ndarray,
    *,
    leading_shape: tuple[int, ...],
    src_shape: tuple[int, ...],
    lev_ax: int | None,
) -> np.ndarray:
    """Expand 2D ``(n_outer_inner, n_src)`` surface pressure to ``(*leading_shape, *src_shape)``."""
    outer_inner_shape = (
        leading_shape
        if lev_ax is None
        else leading_shape[:lev_ax] + leading_shape[lev_ax + 1 :]
    )
    sp_nd = sp_flat.reshape((*outer_inner_shape, *src_shape))
    if lev_ax is not None:
        return np.broadcast_to(
            np.expand_dims(sp_nd, axis=lev_ax), (*leading_shape, *src_shape)
        )
    return sp_nd


def _resolve_hybrid_sp_layout(
    sp_vals: np.ndarray,
    *,
    ak: np.ndarray,
    bk: np.ndarray,
    leading_shape: tuple[int, ...],
    horiz_ndim: int,
    lev_pos: int | None,
    src_shape: tuple[int, ...],
    n_src: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    if lev_pos is None:
        if leading_shape:
            lev_pos = len(leading_shape) - 1
        elif ak.size != 2:
            raise ValueError(
                f"2D input with no leading level axis requires 2 half-level coefficients, got {ak.size}"
            )
    else:
        ax = lev_pos + len(leading_shape) + horiz_ndim if lev_pos < 0 else lev_pos
        if ax < 0 or ax >= len(leading_shape):
            raise ValueError(
                f"level_axis={lev_pos!r} does not lie in leading dimensions {leading_shape}"
            )
        lev_pos = ax

    da = np.diff(ak).astype(np.float64, copy=False)
    db = np.diff(bk).astype(np.float64, copy=False)
    if lev_pos is None:
        nlev = 1
        inner_stride = 1
        outer_inner_shape: tuple[int, ...] = ()
    else:
        nlev = int(leading_shape[lev_pos])
        if da.size != nlev:
            raise ValueError(
                f"level axis size {nlev} does not match hybrid layer count {da.size}"
            )
        inner_stride = (
            int(np.prod(leading_shape[lev_pos + 1 :]))
            if lev_pos + 1 < len(leading_shape)
            else 1
        )
        outer_inner_shape = leading_shape[:lev_pos] + leading_shape[lev_pos + 1 :]

    if sp_vals.shape == src_shape or sp_vals.shape == (n_src,):
        sp_flat = sp_vals.reshape((n_src,))
    else:
        expected_shape = outer_inner_shape + src_shape
        sp_b = (
            sp_vals
            if sp_vals.shape == expected_shape
            else np.broadcast_to(sp_vals, expected_shape)
        )
        sp_flat = sp_b.reshape((-1, n_src))
    return sp_flat, da, db, nlev, inner_stride


def _resolve_level_axis_in_leading(
    ndim: int,
    leading_axes: list[int] | tuple[int, ...],
    leading_shape: tuple[int, ...],
    level_axis: int | None,
) -> tuple[int | None, int | None, int]:
    """Resolve hybrid level axis in original and leading-only coordinates."""
    if level_axis is None:
        if not leading_shape:
            return None, None, 1
        return int(leading_axes[-1]), len(leading_shape) - 1, int(leading_shape[-1])
    ax = int(level_axis) + ndim if int(level_axis) < 0 else int(level_axis)
    if ax < 0 or ax >= ndim:
        raise ValueError(f"level_axis={level_axis!r} is out of bounds for ndim={ndim}")
    if ax not in leading_axes:
        raise ValueError(f"level_axis={level_axis!r} overlaps horizontal axis")
    mapped_ax = list(leading_axes).index(ax)
    return ax, mapped_ax, int(leading_shape[mapped_ax])


def _block_hybrid_layout(
    blk_lead: tuple[int, ...],
    lev_ax: int | None,
    has_dp: bool,
) -> tuple[int, int]:
    """Compute ``(nlev, inner_stride)`` for a Dask block with leading shape ``blk_lead``."""
    if has_dp or lev_ax is None:
        return 1, 1
    blk_nlev = int(blk_lead[lev_ax])
    blk_inner_stride = (
        math.prod(blk_lead[lev_ax + 1 :]) if lev_ax + 1 < len(blk_lead) else 1
    )
    return blk_nlev, blk_inner_stride


@overload
def mass_weighted_conservative_interpolate(
    values: _TArray,
    *,
    source_grid: Any = None,
    target_grid: Any,
    dp: Any = None,
    surface_pressure: Any = None,
    sp: Any = None,
    hybrid_coefficients: Any = None,
    a: Any = None,
    b: Any = None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    return_dp: Literal[False] = False,
) -> _TArray: ...


@overload
def mass_weighted_conservative_interpolate(
    values: _TArray,
    *,
    source_grid: Any = None,
    target_grid: Any,
    dp: Any = None,
    surface_pressure: Any = None,
    sp: Any = None,
    hybrid_coefficients: Any = None,
    a: Any = None,
    b: Any = None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    return_dp: Literal[True],
) -> tuple[_TArray, _TArray]: ...


@overload
def mass_weighted_conservative_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any,
    dp: Any = None,
    surface_pressure: Any = None,
    sp: Any = None,
    hybrid_coefficients: Any = None,
    a: Any = None,
    b: Any = None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    return_dp: bool = False,
) -> xr.Dataset | tuple[xr.Dataset, xr.DataArray | dict[str, xr.DataArray]]: ...


def mass_weighted_conservative_interpolate(
    values,
    *,
    source_grid=None,
    target_grid,
    dp=None,
    surface_pressure=None,
    sp=None,
    hybrid_coefficients=None,
    a=None,
    b=None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask=None,
    source_mask=None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    return_dp: bool = False,
):
    """Mass-weighted conservative remapping of mixing-ratio/tracer fields ``q`` over layer thickness ``dp``.

    Conservatively remaps tracer mass ``q * dp`` and layer pressure thickness ``dp`` using shared
    conservative overlap weights (``order=1`` or ``order=2``), then divides safely
    (``where dp_tgt > 0``) so 3D column tracer mass ``sum(A_i * q_i * dp_i)`` is strictly conserved.
    Optional ``property_preservation="caas" | "fct"`` enforces strict ``bounds="local" | "global"``
    intersected with ``min_val``/``max_val`` over mass weights ``A_j * dp_tgt_j``.

    Source ``dp`` can be given explicitly via ``dp=`` or computed from ``surface_pressure``/``sp``
    and hybrid half-level coefficients (``hybrid_coefficients=(ak, bk)`` / ``a=..., b=...`` /
    ``GRIB_pv``). Accepts NumPy arrays, lazy Dask arrays, ``xarray.DataArray``, and ``xarray.Dataset``.
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    if surface_pressure is not None and sp is not None:
        raise ValueError("pass either surface_pressure or sp, not both")
    _validate_chunk_size_arg(chunk_size, 1)
    raw_sp = surface_pressure if surface_pressure is not None else sp
    if dp is not None and (
        raw_sp is not None
        or hybrid_coefficients is not None
        or a is not None
        or b is not None
    ):
        raise ValueError(
            "pass either dp or surface_pressure/hybrid_coefficients, not both"
        )

    resolved_order, norm_limiter = _normalize_conservative_order_and_limiter(
        order, limiter
    )
    norm_pp, norm_bounds, mn_val, mx_val = _normalize_property_preservation(
        property_preservation, bounds, min_val, max_val
    )
    empty_mode, empty_fill = _resolve_empty_dp_mode(empty_dp)
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    tgt_parsed = parse_grid(target_grid)
    tgt_spec = grid_to_conservative_spec(tgt_parsed)
    tgt_shape = _grid_horiz_shape(tgt_parsed)
    n_tgt = math.prod(tgt_shape)
    method_label = (
        "mass_weighted_conservative"
        if resolved_order == 1
        else "mass_weighted_conservative_2nd"
    )

    def _run_mw_moved(
        moved_q: np.ndarray,
        leading_shape: tuple[int, ...],
        src_shape: tuple[int, ...],
        n_src: int,
        src_spec: dict[str, object],
        *,
        flat_dp: np.ndarray | None,
        sp_flat: np.ndarray | None,
        da_c: np.ndarray | None,
        db_c: np.ndarray | None,
        nlev: int,
        inner_stride: int,
        mask_arg: np.ndarray | None,
        orient: RegularGridOrient = _IDENTITY_ORIENT,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        work_dtype = (
            np.dtype(np.float32)
            if moved_q.dtype == np.float32
            else np.dtype(np.float64)
        )
        if leading_shape and 0 in leading_shape:
            empty_q = np.empty(leading_shape + tgt_shape, dtype=work_dtype)
            empty_dp = (
                np.empty(leading_shape + tgt_shape, dtype=work_dtype)
                if return_dp
                else None
            )
            return empty_q, empty_dp

        def _call_mw(
            q_slab: np.ndarray,
            m_slab: np.ndarray | None,
            dp_slab: np.ndarray | None,
            sp_slab: np.ndarray | None,
            da_slab: np.ndarray | None,
            db_slab: np.ndarray | None,
            slab_nlev: int,
        ) -> tuple[np.ndarray, np.ndarray | None]:
            return _mass_weighted_core(
                q_slab,
                work_dtype,
                src_spec,
                tgt_spec,
                dp=dp_slab,
                sp=sp_slab,
                da=da_slab,
                db=db_slab,
                nlev=slab_nlev,
                inner_stride=inner_stride,
                order=resolved_order,
                limiter=norm_limiter,
                property_preservation=norm_pp,
                bounds=norm_bounds,
                min_val=mn_val,
                max_val=mx_val,
                mask_arg=m_slab,
                policy=policy,
                empty_mode=empty_mode,
                empty_fill=empty_fill,
                return_dp=return_dp,
            )

        if not leading_shape:
            if not orient.is_identity:
                q_c = orient.to_canonical_into(
                    moved_q, np.empty(src_shape, dtype=work_dtype)
                )
            else:
                q_c = (
                    moved_q
                    if (moved_q.dtype == work_dtype and moved_q.flags.c_contiguous)
                    else np.ascontiguousarray(moved_q, dtype=work_dtype)
                )
            with scoped_threads(num_threads):
                q_raw, dp_raw = _call_mw(
                    q_c.reshape((n_src,)), mask_arg, flat_dp, sp_flat, da_c, db_c, nlev
                )
            return q_raw.reshape(tgt_shape), (
                None if dp_raw is None else dp_raw.reshape(tgt_shape)
            )

        n_fields = math.prod(leading_shape)
        inputs_contig = bool(
            orient.is_identity
            and moved_q.flags.c_contiguous
            and moved_q.dtype == work_dtype
        )
        eff_k = _resolve_horiz_slab_size(
            n_fields,
            n_src=n_src,
            n_tgt=n_tgt,
            itemsize=work_dtype.itemsize,
            chunk_size=chunk_size,
            operator_name=method_label,
            n_active_fields=2,
            scratch_multiplier=2,
            inputs_contiguous=inputs_contig,
            rust_self_chunked=False,
        )
        with scoped_threads(num_threads):
            if eff_k >= n_fields:
                if not orient.is_identity:
                    q_c = orient.to_canonical_into(
                        moved_q,
                        np.empty((*leading_shape, *src_shape), dtype=work_dtype),
                    )
                else:
                    q_c = (
                        moved_q
                        if inputs_contig
                        else np.ascontiguousarray(moved_q, dtype=work_dtype)
                    )
                q_raw, dp_raw = _call_mw(
                    q_c.reshape((n_fields, n_src)),
                    mask_arg,
                    flat_dp,
                    sp_flat,
                    da_c,
                    db_c,
                    nlev,
                )
                return (
                    q_raw.reshape(leading_shape + tgt_shape),
                    None
                    if dp_raw is None
                    else dp_raw.reshape(leading_shape + tgt_shape),
                )

            def _extract_q_slab(
                q_scratch: np.ndarray | None, s0: int, s1: int
            ) -> np.ndarray:
                if q_scratch is not None:
                    return orient.extract_slab_into(
                        moved_q,
                        s0,
                        s1,
                        lead_shape=leading_shape,
                        out=q_scratch[: s1 - s0],
                    ).reshape((s1 - s0, n_src))
                return _extract_contiguous_slab_flat(
                    moved_q, leading_shape, n_src, work_dtype, s0, s1
                )

            if flat_dp is not None or nlev == 1:
                q_buf = np.empty((n_fields, *tgt_shape), dtype=work_dtype)
                dp_buf = (
                    np.empty((n_fields, *tgt_shape), dtype=work_dtype)
                    if return_dp
                    else None
                )
                q_scratch = (
                    None
                    if orient.is_identity
                    else np.empty((eff_k, *src_shape), dtype=work_dtype)
                )
                for start in range(0, n_fields, eff_k):
                    stop = min(n_fields, start + eff_k)
                    q_slab = _extract_q_slab(q_scratch, start, stop)
                    m_slab = _slice_per_field_arg(
                        mask_arg, n_fields=n_fields, start=start, stop=stop
                    )
                    dp_slab = _slice_per_field_arg(
                        flat_dp, n_fields=n_fields, start=start, stop=stop
                    )
                    sp_slab = _slice_per_field_arg(
                        sp_flat, n_fields=n_fields, start=start, stop=stop
                    )
                    q_s, dp_s = _call_mw(
                        q_slab, m_slab, dp_slab, sp_slab, da_c, db_c, 1
                    )
                    q_buf[start:stop] = np.asarray(q_s).reshape(
                        (stop - start, *tgt_shape)
                    )
                    if dp_buf is not None and dp_s is not None:
                        dp_buf[start:stop] = np.asarray(dp_s).reshape(
                            (stop - start, *tgt_shape)
                        )
                return (
                    q_buf.reshape(leading_shape + tgt_shape),
                    None
                    if dp_buf is None
                    else dp_buf.reshape(leading_shape + tgt_shape),
                )

            if inner_stride == 1 and len(leading_shape) == 1:
                q_buf = np.empty((n_fields, *tgt_shape), dtype=work_dtype)
                dp_buf = (
                    np.empty((n_fields, *tgt_shape), dtype=work_dtype)
                    if return_dp
                    else None
                )
                q_scratch = (
                    None
                    if orient.is_identity
                    else np.empty((eff_k, *src_shape), dtype=work_dtype)
                )
                assert da_c is not None and db_c is not None
                for start in range(0, n_fields, eff_k):
                    stop = min(n_fields, start + eff_k)
                    q_slab = _extract_q_slab(q_scratch, start, stop)
                    m_slab = _slice_per_field_arg(
                        mask_arg, n_fields=n_fields, start=start, stop=stop
                    )
                    q_s, dp_s = _call_mw(
                        q_slab,
                        m_slab,
                        None,
                        sp_flat,
                        da_c[start:stop],
                        db_c[start:stop],
                        stop - start,
                    )
                    q_buf[start:stop] = np.asarray(q_s).reshape(
                        (stop - start, *tgt_shape)
                    )
                    if dp_buf is not None and dp_s is not None:
                        dp_buf[start:stop] = np.asarray(dp_s).reshape(
                            (stop - start, *tgt_shape)
                        )
                return (
                    q_buf.reshape(leading_shape + tgt_shape),
                    None
                    if dp_buf is None
                    else dp_buf.reshape(leading_shape + tgt_shape),
                )

            if inner_stride == 1 and len(leading_shape) >= 2:
                n_outer = n_fields // nlev
                outer_k = max(1, eff_k // nlev)
                if outer_k < n_outer:
                    q_buf = np.empty((n_fields, *tgt_shape), dtype=work_dtype)
                    dp_buf = (
                        np.empty((n_fields, *tgt_shape), dtype=work_dtype)
                        if return_dp
                        else None
                    )
                    q_scratch = (
                        None
                        if orient.is_identity
                        else np.empty((outer_k * nlev, *src_shape), dtype=work_dtype)
                    )
                    for o0 in range(0, n_outer, outer_k):
                        o1 = min(n_outer, o0 + outer_k)
                        f0, f1 = o0 * nlev, o1 * nlev
                        q_slab = _extract_q_slab(q_scratch, f0, f1)
                        m_slab = _slice_per_field_arg(
                            mask_arg, n_fields=n_fields, start=f0, stop=f1
                        )
                        sp_slab = _slice_per_field_arg(
                            sp_flat, n_fields=n_outer, start=o0, stop=o1
                        )
                        q_s, dp_s = _call_mw(
                            q_slab, m_slab, None, sp_slab, da_c, db_c, nlev
                        )
                        q_buf[f0:f1] = np.asarray(q_s).reshape((f1 - f0, *tgt_shape))
                        if dp_buf is not None and dp_s is not None:
                            dp_buf[f0:f1] = np.asarray(dp_s).reshape(
                                (f1 - f0, *tgt_shape)
                            )
                    return (
                        q_buf.reshape(leading_shape + tgt_shape),
                        None
                        if dp_buf is None
                        else dp_buf.reshape(leading_shape + tgt_shape),
                    )

            if not orient.is_identity:
                q_c = orient.to_canonical_into(
                    moved_q, np.empty((*leading_shape, *src_shape), dtype=work_dtype)
                )
            else:
                q_c = (
                    moved_q
                    if inputs_contig
                    else np.ascontiguousarray(moved_q, dtype=work_dtype)
                )
            q_raw, dp_raw = _call_mw(
                q_c.reshape((n_fields, n_src)),
                mask_arg,
                flat_dp,
                sp_flat,
                da_c,
                db_c,
                nlev,
            )
            return (
                q_raw.reshape(leading_shape + tgt_shape),
                None if dp_raw is None else dp_raw.reshape(leading_shape + tgt_shape),
            )

    def _run_da_arrays(
        da_in: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
        sp_override=None,
    ) -> tuple[Any, Any]:
        from .._vertical.pressure import _find_hybrid_dim

        src_shape = _grid_horiz_shape(src_parsed)
        target_dims = (*leading_dims, *hdims)
        transposed = (
            da_in if da_in.dims == target_dims else da_in.transpose(*target_dims)
        )
        leading_shape = transposed.shape[: len(leading_dims)]
        actual_hshape = tuple(int(transposed.sizes[d]) for d in hdims)
        n_src = _grid_size(src_parsed)
        orient = _resolve_regular_grid_orient(transposed, hdims, src_parsed)
        mask_orient = _resolve_mask_orient(
            raw_mask, hdims, src_parsed, fallback_orient=orient
        )
        has_mask_orient = not mask_orient.is_identity

        def _orient_aux_vals(aux_obj: Any, aux_vals: np.ndarray) -> np.ndarray:
            aux_orient = _resolve_mask_orient(
                aux_obj, hdims, src_parsed, fallback_orient=orient
            )
            if not aux_orient.is_identity:
                return _apply_regular_grid_orient_to_mask(
                    aux_vals, aux_orient, horiz_shape=actual_hshape
                )
            return aux_vals

        if is_dask_xarray(transposed):
            if return_dp:
                raise ValueError(
                    "return_dp=True is not supported for lazy Dask inputs; compute or pass eager arrays"
                )
            if is_dask_xarray(raw_mask) or is_dask_array(raw_mask):
                raise ValueError(
                    "Dask-backed src_mask is not supported; pass NumPy/eager mask"
                )
            if dp is not None and (is_dask_xarray(dp) or is_dask_array(dp)):
                raise ValueError(
                    "Dask-backed dp is not supported yet; pass NumPy/eager dp"
                )
            sp_check = raw_sp if raw_sp is not None else sp_override
            if sp_check is not None and (
                is_dask_xarray(sp_check) or is_dask_array(sp_check)
            ):
                raise ValueError(
                    "Dask-backed surface_pressure is not supported yet; pass NumPy/eager surface_pressure"
                )
            aligned = _apply_lazy_da_named_chunks(
                transposed, leading_dims, hdims, chunks
            )
            if dp is None:
                hdim = _find_hybrid_dim(aligned)
                if (hdim is None or hdim not in leading_dims) and leading_dims:
                    hdim = leading_dims[-1]
                if (
                    hdim is not None
                    and aligned.chunks is not None
                    and len(aligned.chunksizes[hdim]) > 1
                ):
                    aligned = aligned.chunk({hdim: -1})
            # Re-use eager layout preparation for dp/sp/mask metadata without touching transposed.data.
            # Extract metadata shapes using transposed.shape / coords.
            flat_dp_d: np.ndarray | None = None
            sp_flat_d: np.ndarray | None = None
            da_d: np.ndarray | None = None
            db_d: np.ndarray | None = None
            nlev_d = 1
            inner_stride_d = 1
            if dp is not None:
                if is_dataarray(dp):
                    if set(dp.dims) == set(hdims):
                        dp_vals = np.asarray(dp.transpose(*hdims).values)
                    elif set(dp.dims).issubset(set(transposed.dims)):
                        dp_b = (
                            dp.broadcast_like(transposed)
                            if dp.dims != transposed.dims
                            else dp
                        )
                        if dp_b.dims != transposed.dims:
                            dp_b = dp_b.transpose(*transposed.dims)
                        dp_vals = np.asarray(dp_b.values)
                    else:
                        dp_vals = np.asarray(dp.transpose(*transposed.dims).values)
                else:
                    dp_vals = np.asarray(dp)
                dp_vals = _orient_aux_vals(dp, dp_vals)
                flat_dp_d = (
                    dp_vals.reshape((n_src,))
                    if dp_vals.shape == src_shape or dp_vals.shape == (n_src,)
                    else np.broadcast_to(dp_vals, (*leading_shape, *src_shape)).reshape(
                        (-1, n_src)
                    )
                )
            else:
                sp_obj = raw_sp if raw_sp is not None else sp_override
                if sp_obj is None:
                    raise ValueError(
                        "dp or surface_pressure/sp is required for mass_weighted_conservative_interpolate"
                    )
                hdim = _find_hybrid_dim(transposed)
                if (hdim is None or hdim not in leading_dims) and leading_dims:
                    hdim = leading_dims[-1]
                nlev_da = int(transposed.sizes[hdim]) if hdim is not None else 1
                ak, bk = _resolve_hybrid_ab_for_mass_weighted(
                    nlev=nlev_da,
                    hybrid_coefficients=hybrid_coefficients,
                    a=a,
                    b=b,
                    da=da_in,
                    hybrid_dim=hdim,
                )
                sp_vals = _orient_aux_vals(
                    sp_obj,
                    _align_labeled_surface_pressure(
                        sp_obj,
                        src_shape=src_shape,
                        grid=src_parsed,
                        transposed=transposed,
                        hdims=hdims,
                        hdim=hdim,
                    ),
                )
                lev_ax = transposed.dims.index(hdim) if hdim is not None else None
                sp_flat_d, da_d, db_d, nlev_d, inner_stride_d = (
                    _resolve_hybrid_sp_layout(
                        sp_vals,
                        ak=ak,
                        bk=bk,
                        leading_shape=leading_shape,
                        horiz_ndim=len(src_shape),
                        lev_pos=lev_ax,
                        src_shape=src_shape,
                        n_src=n_src,
                    )
                )
            mask_arg_d = _prepare_conservative_mask(
                raw_mask,
                src_shape=actual_hshape,
                leading_shape=leading_shape,
                n_src=int(math.prod(actual_hshape)),
                da_dims=tuple(str(d) for d in da_in.dims),
                leading_dims=leading_dims,
                hdims=hdims,
                grid=src_parsed,
            )
            if mask_arg_d is not None and has_mask_orient:
                mask_arg_d = _apply_regular_grid_orient_to_mask(
                    mask_arg_d, mask_orient, horiz_shape=actual_hshape
                )

            aux_lead_mw: list[Any] = []
            has_aux_dp_da = flat_dp_d is not None and flat_dp_d.ndim >= 2
            has_aux_sp_da = sp_flat_d is not None and sp_flat_d.ndim >= 2
            has_aux_mask_da = mask_arg_d is not None and mask_arg_d.ndim >= 2
            if has_aux_dp_da and flat_dp_d is not None:
                aux_lead_mw.append(flat_dp_d.reshape((*leading_shape, *src_shape)))
            if has_aux_sp_da and sp_flat_d is not None:
                aux_lead_mw.append(
                    _expand_sp_for_lazy_aux(
                        sp_flat_d,
                        leading_shape=leading_shape,
                        src_shape=src_shape,
                        lev_ax=lev_ax,
                    )
                )
            if has_aux_mask_da and mask_arg_d is not None:
                aux_lead_mw.append(mask_arg_d.reshape((*leading_shape, *src_shape)))

            lev_ax_d = lev_ax if dp is None else None

            def _lazy_mw_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
                blk_lead = blk.shape[: blk.ndim - len(hdims)]
                blk_nlev, blk_inner_stride = _block_hybrid_layout(
                    blk_lead, lev_ax_d, dp is not None
                )
                a_idx = 0
                blk_dp = flat_dp_d
                if has_aux_dp_da:
                    blk_dp = np.ascontiguousarray(aux_blks[a_idx]).reshape((-1, n_src))
                    a_idx += 1
                blk_sp = sp_flat_d
                if has_aux_sp_da:
                    sp_blk = (
                        np.take(aux_blks[a_idx], 0, axis=lev_ax_d)
                        if lev_ax_d is not None
                        else aux_blks[a_idx]
                    )
                    blk_sp = np.ascontiguousarray(sp_blk).reshape((-1, n_src))
                    a_idx += 1
                blk_mask = mask_arg_d
                if has_aux_mask_da:
                    blk_mask = coerce_bool_mask(
                        aux_blks[a_idx], name="src_mask"
                    ).reshape((-1, n_src))
                q_b, _ = _run_mw_moved(
                    blk,
                    blk_lead,
                    src_shape,
                    n_src,
                    src_spec,
                    flat_dp=blk_dp,
                    sp_flat=blk_sp,
                    da_c=da_d,
                    db_c=db_d,
                    nlev=blk_nlev,
                    inner_stride=blk_inner_stride,
                    mask_arg=blk_mask,
                    orient=orient,
                )
                return q_b

            q_dask = _run_horiz_lazy_array(
                aligned.data,
                horiz_shape=actual_hshape,
                tgt_shape=tgt_shape,
                axis=-1,
                chunk_size=chunk_size,
                num_threads=num_threads,
                aux_leading_arrays=tuple(aux_lead_mw),
                run_block=_lazy_mw_block,
            )
            return q_dask, None

        raw_q = np.asarray(transposed.data)
        flat_dp: np.ndarray[Any, Any] | None = None
        sp_flat = None
        da_c = None
        db_c = None
        nlev = 1
        inner_stride = 1

        if dp is not None:
            if is_dataarray(dp):
                if tuple(dp.dims) == hdims:
                    dp_vals = _orient_aux_vals(dp, np.asarray(dp.values))
                    flat_dp = dp_vals.reshape((n_src,))
                elif set(dp.dims) == set(hdims):
                    dp_vals = _orient_aux_vals(
                        dp, np.asarray(dp.transpose(*hdims).values)
                    )
                    flat_dp = dp_vals.reshape((n_src,))
                else:
                    dp_b = (
                        dp.broadcast_like(transposed)
                        if set(dp.dims).issubset(transposed.dims)
                        else dp
                    )
                    if dp_b.dims != transposed.dims:
                        dp_b = dp_b.transpose(*transposed.dims)
                    dp_vals = _orient_aux_vals(dp, np.asarray(dp_b.values))
                    flat_dp = (
                        dp_vals.reshape((n_src,))
                        if not leading_shape
                        else dp_vals.reshape((-1, n_src))
                    )
            else:
                dp_np = _orient_aux_vals(dp, np.asarray(dp))
                if dp_np.shape == src_shape:
                    flat_dp = dp_np.reshape((n_src,))
                else:
                    dp_arr = np.broadcast_to(dp_np, (*leading_shape, *src_shape))
                    flat_dp = (
                        dp_arr.reshape((n_src,))
                        if not leading_shape
                        else dp_arr.reshape((-1, n_src))
                    )
        else:
            sp_obj = raw_sp if raw_sp is not None else sp_override
            if sp_obj is None:
                raise ValueError(
                    "dp or surface_pressure/sp is required for mass_weighted_conservative_interpolate"
                )
            hdim = _find_hybrid_dim(transposed)
            if hdim is None and leading_dims:
                hdim = leading_dims[-1]
            nlev_da = int(transposed.sizes[hdim]) if hdim is not None else 1
            ak, bk = _resolve_hybrid_ab_for_mass_weighted(
                nlev=nlev_da,
                hybrid_coefficients=hybrid_coefficients,
                a=a,
                b=b,
                da=da_in,
                hybrid_dim=hdim,
            )
            sp_vals = _orient_aux_vals(
                sp_obj,
                _align_labeled_surface_pressure(
                    sp_obj,
                    src_shape=src_shape,
                    grid=src_parsed,
                    transposed=transposed,
                    hdims=hdims,
                    hdim=hdim,
                ),
            )
            lev_ax = transposed.dims.index(hdim) if hdim is not None else None
            sp_flat, da_c, db_c, nlev, inner_stride = _resolve_hybrid_sp_layout(
                sp_vals,
                ak=ak,
                bk=bk,
                leading_shape=leading_shape,
                horiz_ndim=len(src_shape),
                lev_pos=lev_ax,
                src_shape=src_shape,
                n_src=n_src,
            )

        mask_arg = _prepare_conservative_mask(
            raw_mask,
            src_shape=actual_hshape,
            leading_shape=leading_shape,
            n_src=int(math.prod(actual_hshape)),
            da_dims=tuple(str(d) for d in da_in.dims),
            leading_dims=leading_dims,
            hdims=hdims,
            grid=src_parsed,
        )
        if mask_arg is not None and has_mask_orient:
            mask_arg = _apply_regular_grid_orient_to_mask(
                mask_arg, mask_orient, horiz_shape=actual_hshape
            )
        return _run_mw_moved(
            raw_q,
            leading_shape,
            src_shape,
            n_src,
            src_spec,
            flat_dp=flat_dp,
            sp_flat=sp_flat,
            da_c=da_c,
            db_c=db_c,
            nlev=nlev,
            inner_stride=inner_stride,
            mask_arg=mask_arg,
            orient=orient,
        )

    if is_dataset(values):
        xr_mod = import_xarray()
        sp_ds = raw_sp
        sp_var_used: str | None = None
        if dp is None and sp_ds is None:
            for cand_sp in ("sp", "lnsp"):
                if cand_sp in values.data_vars:
                    sp_ds = values[cand_sp]
                    sp_var_used = cand_sp
                    break
        selected = (
            list(values.data_vars) if variables is None else [str(v) for v in variables]
        )
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")

        data_vars: dict[str, Any] = {}
        used_dims: set[str] = set()
        replaced_hdims: set[str] = set()
        ds_coords: dict[str, Any] = {}
        dp_out_map: dict[str, xr.DataArray] = {}
        src_spec_cache: dict[object, dict[str, object]] = {}
        var_patch_cache: dict[object, tuple[dict[str, Any], str]] = {}
        explicit_src = parse_grid(source_grid) if source_grid is not None else None
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values, explicit_src, parse_fn=parse_grid
        )
        tgt_horiz_dims, tgt_horiz_vars = _target_horiz_vars(xr_mod, tgt_parsed)
        tgt_patch = update_target_grid_attrs({}, tgt_parsed)
        cons_method_label = (
            "conservative" if resolved_order == 1 else "conservative_2nd"
        )
        any_transformed = False

        for name in selected:
            if variables is None and name == sp_var_used:
                continue
            da = values[name]
            try:
                eff_src = _effective_dataset_var_source_grid(
                    da, explicit_src, ds_source_grid
                )
                src_parsed = (
                    eff_src
                    if eff_src is not None
                    else _resolve_source_for_obj(da, None)
                )
                hdims, leading_dims = _extract_da_horiz_dims(da, src_parsed)
            except ValueError:
                if (
                    variables is None
                    and skip_non_horizontal
                    and not _is_invalid_grid_metadata(da)
                ):
                    continue
                raise
            src_spec = src_spec_cache.get(src_parsed)
            if src_spec is None:
                src_spec = grid_to_conservative_spec(src_parsed)
                src_spec_cache[src_parsed] = src_spec

            is_surface_2d = (
                not leading_dims
                and dp is None
                and a is None
                and b is None
                and hybrid_coefficients is None
                and da.attrs.get("GRIB_pv") is None
            )
            eff_label = cons_method_label if is_surface_2d else method_label
            cache_key = (src_parsed, eff_label)
            meta_entry = var_patch_cache.get(cache_key)
            if meta_entry is None:
                meta_entry = _build_grid_attr_patch(
                    src_parsed,
                    tgt_parsed,
                    tgt_patch=tgt_patch,
                    method_label=eff_label,
                )
                var_patch_cache[cache_key] = meta_entry
            grid_patch, history_line = meta_entry

            if is_surface_2d:
                src_shape = _grid_horiz_shape(src_parsed)
                n_src = _grid_size(src_parsed)
                arr, _ = _ensure_contiguous_typed(
                    np.asarray(da.transpose(*hdims).values)
                )
                mask_arg = _prepare_conservative_mask(
                    raw_mask,
                    src_shape=src_shape,
                    leading_shape=(),
                    n_src=n_src,
                    da_dims=tuple(str(d) for d in da.dims),
                    leading_dims=leading_dims,
                    hdims=hdims,
                )
                out_q = _call_conservative_native(
                    arr.reshape((n_src,)),
                    src_spec,
                    tgt_spec,
                    order=resolved_order,
                    limiter=norm_limiter,
                    src_mask=mask_arg,
                    missing_mode=policy,
                    property_preservation=norm_pp,
                    bounds=norm_bounds,
                    min_val=mn_val,
                    max_val=mx_val,
                ).reshape(tgt_shape)
                out_dp = None
            else:
                out_q, out_dp = _run_da_arrays(
                    da, src_parsed, src_spec, hdims, leading_dims, sp_override=sp_ds
                )

            out_dims = (*leading_dims, *tgt_horiz_dims)
            var_attrs = _apply_var_attrs_patch(
                da.attrs,
                grid_patch=grid_patch,
                history_line=history_line,
                keep_attrs=keep_attrs,
            )
            data_vars[str(name)] = xr_mod.Variable(out_dims, out_q, var_attrs)
            used_dims.update(out_dims)
            replaced_hdims.update(hdims)
            any_transformed = True
            if out_dp is not None:
                da_dp = _wrap_da_target(
                    out_dp,
                    da,
                    leading_dims,
                    src_parsed,
                    tgt_parsed,
                    method=method_label,
                    keep_attrs=False,
                )
                da_dp.name = "dp"
                da_dp.attrs["units"] = "Pa"
                dp_out_map[str(name)] = da_dp

        if (
            sp_var_used is not None
            and sp_var_used not in data_vars
            and variables is None
        ):
            sp_da = values[sp_var_used]
            sp_eff = _effective_dataset_var_source_grid(
                sp_da, explicit_src, ds_source_grid
            )
            sp_src = (
                sp_eff if sp_eff is not None else _resolve_source_for_obj(sp_da, None)
            )
            sp_hdims, sp_leading = _extract_da_horiz_dims(sp_da, sp_src)
            sp_spec = src_spec_cache.get(sp_src)
            if sp_spec is None:
                sp_spec = grid_to_conservative_spec(sp_src)
                src_spec_cache[sp_src] = sp_spec
            sp_src_shape = _grid_horiz_shape(sp_src)
            sp_n_src = _grid_size(sp_src)
            sp_target_dims = (*sp_leading, *sp_hdims)
            sp_t = (
                sp_da
                if sp_da.dims == sp_target_dims
                else sp_da.transpose(*sp_target_dims)
            )
            sp_lead_shape = sp_t.shape[: len(sp_leading)]
            sp_arr, _ = _ensure_contiguous_typed(np.asarray(sp_t.values))
            ds_sp_flat = (
                sp_arr.reshape((sp_n_src,))
                if not sp_lead_shape
                else sp_arr.reshape((-1, sp_n_src))
            )
            sp_mask = _prepare_conservative_mask(
                raw_mask,
                src_shape=sp_src_shape,
                leading_shape=sp_lead_shape,
                n_src=sp_n_src,
                da_dims=tuple(str(d) for d in sp_da.dims),
                leading_dims=sp_leading,
                hdims=sp_hdims,
            )
            sp_out = _call_conservative_native(
                ds_sp_flat,
                sp_spec,
                tgt_spec,
                order=resolved_order,
                limiter=norm_limiter,
                src_mask=sp_mask,
                missing_mode=policy,
            ).reshape(sp_lead_shape + tgt_shape)
            sp_meta = var_patch_cache.get((sp_src, cons_method_label))
            if sp_meta is None:
                sp_meta = _build_grid_attr_patch(
                    sp_src,
                    tgt_parsed,
                    tgt_patch=tgt_patch,
                    method_label=cons_method_label,
                )
                var_patch_cache[(sp_src, cons_method_label)] = sp_meta
            sp_out_dims = (*sp_leading, *tgt_horiz_dims)
            data_vars[sp_var_used] = xr_mod.Variable(
                sp_out_dims,
                sp_out,
                _apply_var_attrs_patch(
                    sp_da.attrs,
                    grid_patch=sp_meta[0],
                    history_line=sp_meta[1],
                    keep_attrs=keep_attrs,
                ),
            )
            used_dims.update(sp_out_dims)
            replaced_hdims.update(sp_hdims)
            any_transformed = True

        ds_refs = _copy_untransformed_dataset_vars(
            values,
            data_vars=data_vars,
            used_dims=used_dims,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )

        if any_transformed:
            ds_coords.update(tgt_horiz_vars)

        ds_attrs = _finalize_dataset_coords_and_attrs(
            values,
            data_vars=data_vars,
            used_dims=used_dims,
            replaced_hdims=replaced_hdims,
            ds_coords=ds_coords,
            ds_refs=ds_refs,
            source_grid=source_grid,
            tgt_parsed=tgt_parsed,
            method_label=method_label,
            keep_attrs=keep_attrs,
        )
        out = xr_mod.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)
        if return_dp:
            if len(dp_out_map) == 1:
                return out, next(iter(dp_out_map.values()))
            return out, dp_out_map
        return out

    if is_dataarray(values):
        src_parsed = _resolve_source_for_obj(values, source_grid)
        src_spec = grid_to_conservative_spec(src_parsed)
        hdims, leading_dims = _extract_da_horiz_dims(values, src_parsed)
        out_q, out_dp = _run_da_arrays(
            values, src_parsed, src_spec, hdims, leading_dims
        )
        da_q = _wrap_da_target(
            out_q,
            values,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=keep_attrs,
        )
        if not return_dp or out_dp is None:
            return da_q
        da_dp = _wrap_da_target(
            out_dp,
            values,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=False,
        )
        da_dp.name = "dp"
        da_dp.attrs["units"] = "Pa"
        return da_q, da_dp

    src_parsed = _resolve_source_for_obj(values, source_grid)
    src_spec = grid_to_conservative_spec(src_parsed)
    src_shape = _grid_horiz_shape(src_parsed)
    n_src = _grid_size(src_parsed)
    if is_dask_array(values):
        if return_dp:
            raise ValueError("return_dp=True is not supported for lazy Dask inputs")
        if is_dask_xarray(raw_mask) or is_dask_array(raw_mask):
            raise ValueError(
                "Dask-backed src_mask is not supported; pass NumPy/eager mask"
            )
        if dp is not None and (is_dask_xarray(dp) or is_dask_array(dp)):
            raise ValueError("Dask-backed dp is not supported yet; pass NumPy/eager dp")
        if raw_sp is not None and (is_dask_xarray(raw_sp) or is_dask_array(raw_sp)):
            raise ValueError(
                "Dask-backed surface_pressure is not supported yet; pass NumPy/eager surface_pressure"
            )
        axes = _resolve_horizontal_axes(values, src_shape, axis)
        orig_axes_d: tuple[int, ...] | None = (
            None
            if axes == tuple(range(values.ndim - len(src_shape), values.ndim))
            else axes
        )
        leading_axes = tuple(i for i in range(values.ndim) if i not in axes)
        leading_shape = tuple(int(values.shape[i]) for i in leading_axes)
        perm = leading_axes + axes
        inv_perm = (
            None
            if perm == tuple(range(values.ndim))
            else tuple(perm.index(i) for i in range(values.ndim))
        )
        aux_list: list[Any] = []
        has_aux_dp = False
        has_aux_mask = False
        flat_dp_d: np.ndarray | None = None
        if dp is not None:
            dp_prepared, dp_is_spatial = _prepare_raw_dp(
                dp,
                values_shape=tuple(int(s) for s in values.shape),
                leading_shape=leading_shape,
                src_shape=src_shape,
                n_src=n_src,
                axis=axis,
                grid=src_parsed,
            )
            if dp_is_spatial:
                flat_dp_d = dp_prepared
            else:
                dp_aux = (
                    dp_prepared
                    if inv_perm is None
                    else np.transpose(dp_prepared, inv_perm)
                )
                aux_list.append(dp_aux)
                has_aux_dp = True
        sp_flat_d = None
        da_d = None
        db_d = None
        mapped_lev_ax: int | None = None
        eff_chunks: Any = chunks
        has_aux_sp = False
        if dp is None:
            if raw_sp is None:
                raise ValueError(
                    "dp or surface_pressure/sp is required for mass_weighted_conservative_interpolate"
                )
            orig_lev_ax, mapped_lev_ax, nlev_in = _resolve_level_axis_in_leading(
                values.ndim, list(leading_axes), leading_shape, level_axis
            )
            if orig_lev_ax is not None:
                if len(values.chunks[orig_lev_ax]) > 1:
                    values = values.rechunk({orig_lev_ax: -1})
                if isinstance(chunks, Mapping) and orig_lev_ax in chunks:
                    eff_chunks = {k: v for k, v in chunks.items() if k != orig_lev_ax}
            ak, bk = _resolve_hybrid_ab_for_mass_weighted(
                nlev=nlev_in, hybrid_coefficients=hybrid_coefficients, a=a, b=b
            )
            sp_moved_d = _prepare_raw_surface_pressure(
                raw_sp,
                values_shape=tuple(int(s) for s in values.shape),
                src_shape=src_shape,
                n_src=n_src,
                grid=src_parsed,
                orig_axes=orig_axes_d,
                orig_lev_ax=orig_lev_ax,
            )
            sp_flat_d, da_d, db_d, _, _ = _resolve_hybrid_sp_layout(
                sp_moved_d,
                ak=ak,
                bk=bk,
                leading_shape=leading_shape,
                horiz_ndim=len(src_shape),
                lev_pos=mapped_lev_ax,
                src_shape=src_shape,
                n_src=n_src,
            )
            if sp_flat_d.ndim >= 2:
                sp_exp = _expand_sp_for_lazy_aux(
                    sp_flat_d,
                    leading_shape=leading_shape,
                    src_shape=src_shape,
                    lev_ax=mapped_lev_ax,
                )
                sp_aux = sp_exp if inv_perm is None else np.transpose(sp_exp, inv_perm)
                aux_list.append(sp_aux)
                has_aux_sp = True
        mask_arg_d = _prepare_conservative_mask(
            raw_mask,
            src_shape=src_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            axis=axis,
            grid=src_parsed,
        )
        if mask_arg_d is not None and mask_arg_d.ndim >= 2:
            m_moved = mask_arg_d.reshape((*leading_shape, *src_shape))
            m_aux = m_moved if inv_perm is None else np.transpose(m_moved, inv_perm)
            aux_list.append(m_aux)
            has_aux_mask = True

        def _lazy_mw_eval_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
            blk_lead = blk.shape[: blk.ndim - len(src_shape)]
            blk_nlev, blk_inner_stride = _block_hybrid_layout(
                blk_lead, mapped_lev_ax, dp is not None
            )
            a_idx = 0
            blk_dp = flat_dp_d
            if has_aux_dp:
                blk_dp = np.ascontiguousarray(aux_blks[a_idx]).reshape((-1, n_src))
                a_idx += 1
            blk_sp = sp_flat_d
            if has_aux_sp:
                sp_blk = (
                    np.take(aux_blks[a_idx], 0, axis=mapped_lev_ax)
                    if mapped_lev_ax is not None
                    else aux_blks[a_idx]
                )
                blk_sp = np.ascontiguousarray(sp_blk).reshape((-1, n_src))
                a_idx += 1
            blk_mask = mask_arg_d
            if has_aux_mask:
                blk_mask = coerce_bool_mask(aux_blks[a_idx], name="src_mask").reshape(
                    (-1, n_src)
                )
            q_b, _ = _run_mw_moved(
                blk,
                blk_lead,
                src_shape,
                n_src,
                src_spec,
                flat_dp=blk_dp,
                sp_flat=blk_sp,
                da_c=da_d,
                db_c=db_d,
                nlev=blk_nlev,
                inner_stride=blk_inner_stride,
                mask_arg=blk_mask,
            )
            return q_b

        return _run_horiz_lazy_array(
            values,
            horiz_shape=src_shape,
            tgt_shape=tgt_shape,
            axis=axis,
            chunk_size=chunk_size,
            chunks=eff_chunks,
            num_threads=num_threads,
            aux_leading_arrays=tuple(aux_list),
            run_block=_lazy_mw_eval_block,
        )

    arr = np.asarray(values)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, src_shape, axis)

    flat_dp: np.ndarray | None = None
    sp_flat = None
    da_c = None
    db_c = None
    nlev = 1
    inner_stride = 1

    if dp is not None:
        dp_prepared, dp_is_spatial = _prepare_raw_dp(
            dp,
            values_shape=arr.shape,
            leading_shape=leading_shape,
            src_shape=src_shape,
            n_src=n_src,
            axis=axis,
            grid=src_parsed,
        )
        if dp_is_spatial:
            flat_dp = dp_prepared
        else:
            flat_dp = (
                dp_prepared.reshape((n_src,))
                if not leading_shape
                else dp_prepared.reshape((-1, n_src))
            )
    else:
        if raw_sp is None:
            raise ValueError(
                "dp or surface_pressure/sp is required for mass_weighted_conservative_interpolate"
            )
        axes_resolved = _resolve_horizontal_axes(arr, src_shape, axis)
        lead_orig = [i for i in range(arr.ndim) if i not in axes_resolved]
        orig_lev_ax, mapped_ax, nlev_in = _resolve_level_axis_in_leading(
            arr.ndim, lead_orig, leading_shape, level_axis
        )
        level_axis = mapped_ax
        ak, bk = _resolve_hybrid_ab_for_mass_weighted(
            nlev=nlev_in,
            hybrid_coefficients=hybrid_coefficients,
            a=a,
            b=b,
        )
        sp_moved = _prepare_raw_surface_pressure(
            raw_sp,
            values_shape=arr.shape,
            src_shape=src_shape,
            n_src=n_src,
            grid=src_parsed,
            orig_axes=orig_axes,
            orig_lev_ax=orig_lev_ax,
        )
        sp_flat, da_c, db_c, nlev, inner_stride = _resolve_hybrid_sp_layout(
            sp_moved,
            ak=ak,
            bk=bk,
            leading_shape=leading_shape,
            horiz_ndim=len(src_shape),
            lev_pos=level_axis,
            src_shape=src_shape,
            n_src=n_src,
        )

    mask_arg = _prepare_conservative_mask(
        raw_mask,
        src_shape=src_shape,
        leading_shape=leading_shape,
        n_src=n_src,
        axis=axis,
        grid=src_parsed,
    )
    q_out_m, dp_out_m = _run_mw_moved(
        moved,
        leading_shape,
        src_shape,
        n_src,
        src_spec,
        flat_dp=flat_dp,
        sp_flat=sp_flat,
        da_c=da_c,
        db_c=db_c,
        nlev=nlev,
        inner_stride=inner_stride,
        mask_arg=mask_arg,
    )
    q_res = _restore_horiz_axes(q_out_m, tgt_shape, orig_axes, len(src_shape))
    if return_dp and dp_out_m is not None:
        dp_res = _restore_horiz_axes(dp_out_m, tgt_shape, orig_axes, len(src_shape))
        return q_res, dp_res
    return q_res


@overload
def caas_filter(
    values: xr.DataArray,
    weights: Any = None,
    *,
    grid: Any = None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo: Any = None,
    hi: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def caas_filter(
    values: xr.Dataset,
    weights: Any = None,
    *,
    grid: Any = None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo: Any = None,
    hi: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def caas_filter(
    values: np.ndarray[Any, Any],
    weights: Any = None,
    *,
    grid: Any = None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo: Any = None,
    hi: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def caas_filter(
    values,
    weights=None,
    *,
    grid=None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo=None,
    hi=None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """Clip-And-Assured-Sum (CAAS) mass-conserving bounds filter over weights ``w_j``.

    Enforces ``[min_val, max_val]`` / ``bounds="global"`` / per-cell ``(lo, hi)`` while
    preserving the weighted integral ``sum(w_j * f_j)`` to machine precision (``< 1e-13`` in
    ``float64``). Masked/``NaN`` entries remain ``NaN``.

    When ``weights`` is omitted, uses ``grid_cell_areas(grid)`` if ``grid`` is supplied (or
    inferred from ``xarray`` GRIB metadata), falling back to uniform weights ``1.0``.
    Supports NumPy arrays, lazy Dask arrays, ``xarray.DataArray``, and ``xarray.Dataset``.
    """
    _validate_chunk_size_arg(chunk_size, 1)
    if bounds is None:
        norm_bounds: str | None = None
    elif isinstance(bounds, str):
        b_key = bounds.strip().lower().replace("-", "_")
        if b_key == "global":
            norm_bounds = "global"
        elif b_key in {"none", "off", "explicit"}:
            norm_bounds = None
        else:
            raise ValueError(
                f"caas_filter bounds must be 'global', 'none', or None, got {bounds!r}"
            )
    else:
        raise ValueError(
            f"caas_filter bounds must be 'global', 'none', or None, got {bounds!r}"
        )

    _, _, mn_val, mx_val = _normalize_property_preservation(
        None, "global", min_val, max_val
    )
    fn = _load_native_fn("caas_filter_batch")

    def _run_caas_moved(
        moved: np.ndarray,
        leading_shape: tuple[int, ...],
        horiz_shape: tuple[int, ...],
        w_arg: np.ndarray | None,
        lo_arg: np.ndarray | None,
        hi_arg: np.ndarray | None,
    ) -> np.ndarray:
        work_dtype = (
            np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
        )
        return _run_horiz_slabbed_moved(
            moved,
            leading_shape=leading_shape,
            horiz_shape=horiz_shape,
            tgt_shape=horiz_shape,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name="caas_filter",
            aux_arrays=(w_arg, lo_arg, hi_arg),
            fixed_table_bytes=0,
            rust_self_chunked=True,
            run_slab=lambda flat_s, _m, w_s, lo_s, hi_s: fn(
                flat_s,
                weights=w_s,
                bounds=norm_bounds,
                min_val=mn_val,
                max_val=mx_val,
                lo=lo_s,
                hi=hi_s,
            ),
        )

    def _resolve_da_horiz_dims(
        da: xr.DataArray, grid_opt
    ) -> tuple[tuple[str, ...], list[str]]:
        if grid_opt is not None:
            return _extract_da_horiz_dims(da, grid_opt)
        try:
            inferred = infer_source_grid(da)
            return _extract_da_horiz_dims(da, parse_grid(inferred))
        except ValueError:
            pass
        hdims: tuple[str, ...]
        if "latitude" in da.dims and "longitude" in da.dims:
            hdims = ("latitude", "longitude")
        elif "lat" in da.dims and "lon" in da.dims:
            hdims = ("lat", "lon")
        else:
            hdims = (str(da.dims[-1]),)
        return hdims, [str(d) for d in da.dims if d not in hdims]

    def _prepare_aux_array(
        aux,
        *,
        horiz_shape: tuple[int, ...],
        leading_shape: tuple[int, ...],
        n_pts: int,
        da_dims: tuple[str, ...] | None = None,
        leading_dims: list[str] | None = None,
        hdims: tuple[str, ...] | None = None,
        name: str,
        keep_lazy: bool = False,
    ) -> Any:
        if aux is None:
            return None
        if keep_lazy and (is_dask_xarray(aux) or is_dask_array(aux)):
            if is_dataarray(aux):
                if (
                    leading_dims is not None
                    and hdims is not None
                    and set(aux.dims) == set(leading_dims) | set(hdims)
                ):
                    d_aux: Any = aux.transpose(*leading_dims, *hdims).data
                elif hdims is not None and set(aux.dims) == set(hdims):
                    d_aux = aux.transpose(*hdims).data
                else:
                    d_aux = aux.data
            else:
                d_aux = aux
            if d_aux.shape == horiz_shape or d_aux.shape == (n_pts,):
                rechunk_all = {
                    i: -1 for i in range(d_aux.ndim) if len(d_aux.chunks[i]) > 1
                }
                d_single = d_aux.rechunk(rechunk_all) if rechunk_all else d_aux
                return d_single.reshape((n_pts,))
            full_shape = leading_shape + horiz_shape
            nfields = 1 if not leading_shape else int(np.prod(leading_shape))
            if leading_shape and (
                d_aux.shape == full_shape or d_aux.shape == (nfields, n_pts)
            ):
                return d_aux
            if leading_shape and da_dims is None and d_aux.ndim == len(full_shape):
                moved_aux, moved_lead, _, _ = _move_horizontal_axes_to_end(
                    d_aux, horiz_shape, axis
                )
                if moved_lead == leading_shape:
                    return moved_aux
            raise ValueError(
                f"{name} shape {d_aux.shape} does not match horizontal shape {horiz_shape} or full shape {full_shape}"
            )
        if is_dataarray(aux):
            if (
                leading_dims is not None
                and hdims is not None
                and set(aux.dims) == set(leading_dims) | set(hdims)
            ):
                raw_aux = aux.transpose(*leading_dims, *hdims).values
            elif hdims is not None and set(aux.dims) == set(hdims):
                raw_aux = aux.transpose(*hdims).values
            else:
                raw_aux = aux.values
        else:
            raw_aux = aux
        arr_raw = np.asarray(raw_aux)
        target_dtype = np.float32 if arr_raw.dtype == np.float32 else np.float64
        arr_aux = np.asarray(arr_raw, dtype=target_dtype)
        if arr_aux.shape == horiz_shape or arr_aux.shape == (n_pts,):
            return np.ascontiguousarray(arr_aux, dtype=target_dtype).reshape((n_pts,))
        full_shape = leading_shape + horiz_shape
        nfields = 1 if not leading_shape else int(np.prod(leading_shape))
        if leading_shape and (
            arr_aux.shape == full_shape or arr_aux.shape == (nfields, n_pts)
        ):
            return np.ascontiguousarray(arr_aux, dtype=target_dtype).reshape(
                (nfields, n_pts)
            )
        if leading_shape and da_dims is None and arr_aux.ndim == len(full_shape):
            moved_aux, moved_lead, _ = _move_horiz_to_end(arr_aux, horiz_shape, axis)
            if moved_lead == leading_shape:
                return np.ascontiguousarray(moved_aux, dtype=target_dtype).reshape(
                    (nfields, n_pts)
                )
        raise ValueError(
            f"{name} shape {arr_aux.shape} does not match horizontal shape {horiz_shape} or full shape {full_shape}"
        )

    def _coerce_caas_aux_block(blk: np.ndarray, n_pts: int) -> np.ndarray:
        target_dtype = np.float32 if blk.dtype == np.float32 else np.float64
        return np.ascontiguousarray(blk, dtype=target_dtype).reshape((n_pts,))

    def _run_caas_lazy_with_aux(
        d_vals: Any,
        *,
        horiz_shape: tuple[int, ...],
        n_pts: int,
        eff_ax: int | tuple[int, ...],
        w_arg: Any,
        lo_arg: Any,
        hi_arg: Any,
        chunks_opt: Any = None,
        preserve_axis_order: bool = False,
    ) -> Any:
        aux_spatial: list[Any] = []
        w_slot = -1
        lo_slot = -1
        hi_slot = -1
        if is_dask_array(w_arg):
            w_slot = len(aux_spatial)
            aux_spatial.append(w_arg)
        if is_dask_array(lo_arg):
            lo_slot = len(aux_spatial)
            aux_spatial.append(lo_arg)
        if is_dask_array(hi_arg):
            hi_slot = len(aux_spatial)
            aux_spatial.append(hi_arg)

        def _run_blk(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
            w_blk = (
                _coerce_caas_aux_block(aux_blks[w_slot], n_pts)
                if w_slot >= 0
                else w_arg
            )
            lo_blk = (
                _coerce_caas_aux_block(aux_blks[lo_slot], n_pts)
                if lo_slot >= 0
                else lo_arg
            )
            hi_blk = (
                _coerce_caas_aux_block(aux_blks[hi_slot], n_pts)
                if hi_slot >= 0
                else hi_arg
            )
            return _run_caas_moved(
                blk,
                blk.shape[: blk.ndim - len(horiz_shape)],
                horiz_shape,
                w_blk,
                lo_blk,
                hi_blk,
            )

        return _run_horiz_lazy_array(
            d_vals,
            horiz_shape=horiz_shape,
            tgt_shape=horiz_shape,
            axis=eff_ax,
            chunk_size=chunk_size,
            chunks=chunks_opt,
            num_threads=num_threads,
            aux_spatial_arrays=tuple(aux_spatial),
            preserve_axis_order=preserve_axis_order,
            run_block=_run_blk,
        )

    def _resolve_weights_for_da(
        da: xr.DataArray,
        hdims: tuple[str, ...],
        leading_dims: list[str],
        horiz_shape: tuple[int, ...],
        leading_shape: tuple[int, ...],
        n_pts: int,
        grid_opt,
        area_cache: dict[object, np.ndarray],
        *,
        keep_lazy: bool = False,
    ) -> Any:
        if weights is not None:
            return _prepare_aux_array(
                weights,
                horiz_shape=horiz_shape,
                leading_shape=leading_shape,
                n_pts=n_pts,
                da_dims=tuple(str(d) for d in da.dims),
                leading_dims=leading_dims,
                hdims=hdims,
                name="weights",
                keep_lazy=keep_lazy,
            )
        resolved_g = grid_opt
        if resolved_g is None:
            try:
                resolved_g = parse_grid(infer_source_grid(da))
            except ValueError:
                resolved_g = None
        if resolved_g is None:
            return None
        cached_a = area_cache.get(resolved_g)
        if cached_a is None:
            cached_a = grid_cell_areas(resolved_g)
            area_cache[resolved_g] = cached_a
        return cached_a

    def _run_da_arr(
        da: xr.DataArray,
        grid_opt,
        area_cache: dict[object, np.ndarray],
        *,
        pre_hdims: tuple[tuple[str, ...], list[str]] | None = None,
        var_chunks: dict[str, int] | None = None,
    ) -> tuple[Any, tuple[str, ...]]:
        hdims, leading_dims = (
            pre_hdims if pre_hdims is not None else _resolve_da_horiz_dims(da, grid_opt)
        )
        target_dims = (*leading_dims, *hdims)
        transposed = da if da.dims == target_dims else da.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        horiz_shape = tuple(transposed.sizes[d] for d in hdims)
        n_pts = int(np.prod(horiz_shape))
        w_arg = _resolve_weights_for_da(
            da,
            hdims,
            leading_dims,
            horiz_shape,
            leading_shape,
            n_pts,
            grid_opt,
            area_cache,
            keep_lazy=True,
        )
        lo_arg = _prepare_aux_array(
            lo,
            horiz_shape=horiz_shape,
            leading_shape=leading_shape,
            n_pts=n_pts,
            da_dims=tuple(str(d) for d in da.dims),
            leading_dims=leading_dims,
            hdims=hdims,
            name="lo",
            keep_lazy=True,
        )
        hi_arg = _prepare_aux_array(
            hi,
            horiz_shape=horiz_shape,
            leading_shape=leading_shape,
            n_pts=n_pts,
            da_dims=tuple(str(d) for d in da.dims),
            leading_dims=leading_dims,
            hdims=hdims,
            name="hi",
            keep_lazy=True,
        )
        has_lazy_aux = any(is_dask_array(a) for a in (w_arg, lo_arg, hi_arg))
        if is_dask_xarray(transposed) or has_lazy_aux:
            if any(a is not None and a.ndim >= 2 for a in (w_arg, lo_arg, hi_arg)):
                raise ValueError(
                    "Dask caas_filter requires spatial/scalar weights, lo, and hi"
                )
            if is_dask_xarray(transposed):
                aligned = _apply_lazy_da_named_chunks(
                    transposed, leading_dims, hdims, var_chunks
                )
                d_vals = aligned.data
            else:
                import dask.array as dask_da

                t_np = np.asarray(transposed.values)
                d_vals = dask_da.from_array(t_np, chunks=t_np.shape)
            out_da = _run_caas_lazy_with_aux(
                d_vals,
                horiz_shape=horiz_shape,
                n_pts=n_pts,
                eff_ax=-1,
                w_arg=w_arg,
                lo_arg=lo_arg,
                hi_arg=hi_arg,
            )
            return out_da, target_dims

        out_arr = _execute_da_chunks_or_slabs(
            transposed,
            leading_dims=leading_dims,
            hdims=hdims,
            tgt_shape=horiz_shape,
            chunks=var_chunks,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name="caas_filter",
            run_eager_slab=lambda sub_data, sub_lead, lead_slice: _run_caas_moved(
                sub_data,
                sub_lead,
                horiz_shape,
                _slice_box_mask(w_arg, leading_shape, lead_slice, n_pts),
                _slice_box_mask(lo_arg, leading_shape, lead_slice, n_pts),
                _slice_box_mask(hi_arg, leading_shape, lead_slice, n_pts),
            ),
        )
        return out_arr, target_dims

    parsed_grid = parse_grid(grid) if grid is not None else None
    area_cache: dict[object, np.ndarray] = {}

    if is_dataset(values):
        xr = import_xarray()
        selected = (
            list(values.data_vars) if variables is None else [str(v) for v in variables]
        )
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        validate_dataset_chunks(values, chunks)
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values, parsed_grid, parse_fn=parse_grid
        )
        data_vars: dict[str, Any] = {}
        used_dims: set[str] = set()
        for name in selected:
            da = values[name]
            var_grid = _effective_dataset_var_source_grid(
                da, parsed_grid, ds_source_grid
            )
            if da.ndim == 0:
                if (
                    variables is None
                    and skip_non_horizontal
                    and not _is_invalid_grid_metadata(da)
                ):
                    continue
                raise ValueError(f"variable {name!r} has 0 dimensions")
            try:
                hdims, leading_dims = _resolve_da_horiz_dims(da, var_grid)
            except ValueError:
                if (
                    variables is None
                    and skip_non_horizontal
                    and not _is_invalid_grid_metadata(da)
                ):
                    continue
                raise
            out_arr, out_dims = _run_da_arr(
                da,
                var_grid,
                area_cache,
                pre_hdims=(hdims, leading_dims),
                var_chunks=project_chunks_for_var(da, chunks),
            )
            var_attrs = dict(da.attrs) if keep_attrs else {}
            var_attrs = append_history(var_attrs, "fullpos caas_filter")
            data_vars[str(name)] = xr.Variable(out_dims, out_arr, var_attrs)
            used_dims.update(out_dims)
        if variables is None and skip_non_horizontal:
            for name, da in values.data_vars.items():
                name_s = str(name)
                if name_s not in data_vars:
                    data_vars[name_s] = da.variable
                    used_dims.update(str(d) for d in da.dims)
        ds_coords: dict[str, Any] = {}
        for cname, coord in values.coords.items():
            cname_str = str(cname)
            c_dims = {str(d) for d in coord.dims}
            if not c_dims.issubset(used_dims):
                continue
            ds_coords[cname_str] = coord.variable
        ds_attrs = dict(values.attrs) if keep_attrs else {}
        ds_attrs = append_history(ds_attrs, "fullpos caas_filter")
        return xr.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)

    if is_dataarray(values):
        xr = import_xarray()
        out_arr, out_dims = _run_da_arr(
            values, parsed_grid, area_cache, var_chunks=chunks
        )
        if values.dims != out_dims:
            order_map = {d: i for i, d in enumerate(out_dims)}
            perm = [order_map[str(d)] for d in values.dims]
            out_arr = (
                out_arr.transpose(perm)
                if is_dask_array(out_arr)
                else np.transpose(out_arr, perm)
            )
        coords = dict(values.coords)
        attrs = dict(values.attrs) if keep_attrs else {}
        attrs = append_history(attrs, "fullpos caas_filter")
        return xr.DataArray(
            out_arr, dims=values.dims, coords=coords, name=values.name, attrs=attrs
        )

    eff_axis: int | tuple[int, ...] = (
        int(axis[0]) if (isinstance(axis, tuple) and len(axis) == 1) else axis
    )
    if parsed_grid is not None:
        horiz_shape = _grid_horiz_shape(parsed_grid)
    elif weights is not None:
        if (
            is_dask_array(weights)
            or is_dataarray(weights)
            or isinstance(weights, np.ndarray)
        ):
            w_ndim = int(weights.ndim)
            w_shape = tuple(int(s) for s in weights.shape)
        else:
            w_np = np.asarray(weights)
            w_ndim = int(w_np.ndim)
            w_shape = tuple(int(s) for s in w_np.shape)
        if isinstance(eff_axis, tuple):
            horiz_shape = tuple(values.shape[int(a)] for a in eff_axis)
        elif (
            int(eff_axis) == -1
            and w_ndim >= 2
            and values.ndim >= w_ndim
            and tuple(int(s) for s in values.shape[-w_ndim:]) == w_shape
        ):
            horiz_shape = w_shape
        else:
            ax = int(eff_axis) + values.ndim if int(eff_axis) < 0 else int(eff_axis)
            horiz_shape = (values.shape[ax],)
    elif isinstance(eff_axis, tuple):
        horiz_shape = tuple(values.shape[int(a)] for a in eff_axis)
    else:
        ax = int(eff_axis) + values.ndim if int(eff_axis) < 0 else int(eff_axis)
        horiz_shape = (values.shape[ax],)
    n_pts = int(np.prod(horiz_shape))

    if is_dask_array(values) or any(
        is_dask_array(a) or is_dask_xarray(a) for a in (weights, lo, hi)
    ):
        w_arg_d = (
            grid_cell_areas(parsed_grid)
            if (weights is None and parsed_grid is not None)
            else _prepare_aux_array(
                weights,
                horiz_shape=horiz_shape,
                leading_shape=(),
                n_pts=n_pts,
                name="weights",
                keep_lazy=True,
            )
        )
        lo_arg_d = _prepare_aux_array(
            lo,
            horiz_shape=horiz_shape,
            leading_shape=(),
            n_pts=n_pts,
            name="lo",
            keep_lazy=True,
        )
        hi_arg_d = _prepare_aux_array(
            hi,
            horiz_shape=horiz_shape,
            leading_shape=(),
            n_pts=n_pts,
            name="hi",
            keep_lazy=True,
        )
        if is_dask_array(values):
            d_vals_raw: Any = values
        else:
            import dask.array as dask_da

            vals_np = np.asarray(values)
            d_vals_raw = dask_da.from_array(vals_np, chunks=vals_np.shape)
        return _run_caas_lazy_with_aux(
            d_vals_raw,
            horiz_shape=horiz_shape,
            n_pts=n_pts,
            eff_ax=eff_axis,
            w_arg=w_arg_d,
            lo_arg=lo_arg_d,
            hi_arg=hi_arg_d,
            chunks_opt=chunks,
            preserve_axis_order=True,
        )

    arr = np.asarray(values)
    moved, leading_shape, inv_perm = _move_horizontal_to_end_inv_perm(
        arr, horiz_shape, eff_axis
    )
    w_arg = (
        grid_cell_areas(parsed_grid)
        if (weights is None and parsed_grid is not None)
        else _prepare_aux_array(
            weights,
            horiz_shape=horiz_shape,
            leading_shape=leading_shape,
            n_pts=n_pts,
            name="weights",
        )
    )
    lo_arg = _prepare_aux_array(
        lo, horiz_shape=horiz_shape, leading_shape=leading_shape, n_pts=n_pts, name="lo"
    )
    hi_arg = _prepare_aux_array(
        hi, horiz_shape=horiz_shape, leading_shape=leading_shape, n_pts=n_pts, name="hi"
    )
    result = _run_caas_moved(moved, leading_shape, horiz_shape, w_arg, lo_arg, hi_arg)
    if inv_perm is None:
        return result
    return np.transpose(result, inv_perm)


@overload
def healpix_reorder(
    values: xr.DataArray,
    *,
    grid: Any = None,
    nside: int | None = None,
    from_order: str | None = None,
    to_order: str = "nested",
    axis: int = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def healpix_reorder(
    values: xr.Dataset,
    *,
    grid: Any = None,
    nside: int | None = None,
    from_order: str | None = None,
    to_order: str = "nested",
    axis: int = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def healpix_reorder(
    values: np.ndarray[Any, Any],
    *,
    grid: Any = None,
    nside: int | None = None,
    from_order: str | None = None,
    to_order: str = "nested",
    axis: int = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def healpix_reorder(
    values,
    *,
    grid=None,
    nside: int | None = None,
    from_order: str | None = None,
    to_order: str = "nested",
    axis: int = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
):
    """Reorder HEALPix fields between ``"ring"`` and ``"nested"`` pixel ordering (native ``f32``/``f64``)."""
    _validate_chunk_size_arg(chunk_size, 1)
    fn = _load_native_fn("healpix_reorder_batch")

    def _run_reorder_moved(
        moved: np.ndarray,
        leading_shape: tuple[int, ...],
        src_hp: HealpixGrid,
        dst_hp: HealpixGrid,
    ) -> np.ndarray:
        work_dtype = (
            np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
        )
        return _run_horiz_slabbed_moved(
            moved,
            leading_shape=leading_shape,
            horiz_shape=(src_hp.npoints,),
            tgt_shape=(dst_hp.npoints,),
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name="healpix_reorder",
            fixed_table_bytes=0,
            rust_self_chunked=True,
            run_slab=lambda flat_s, _m: fn(
                flat_s, src_hp.nside, src_hp.order, dst_hp.order
            ),
        )

    def _resolve_hp_grid(obj: Any) -> HealpixGrid:
        if grid is not None:
            return parse_healpix_grid(grid)
        if nside is not None:
            return HealpixGrid(nside=int(nside), order=from_order or "ring")
        inferred = infer_source_grid(obj)
        if isinstance(inferred, (str, HealpixGrid, Mapping)):
            return parse_healpix_grid(inferred)
        raise ValueError(f"expected HEALPix grid, got {inferred!r}")

    def _reorder_da(
        da: xr.DataArray,
        src_hp: HealpixGrid,
        *,
        pre_hdims: tuple[tuple[str, ...], list[str]] | None = None,
        var_chunks: dict[str, int] | None = None,
    ) -> xr.DataArray:
        dst_hp = HealpixGrid(nside=src_hp.nside, order=to_order)
        hdims, leading_dims = (
            pre_hdims if pre_hdims is not None else _extract_da_horiz_dims(da, src_hp)
        )
        target_dims = (*leading_dims, *hdims)
        transposed = da if da.dims == target_dims else da.transpose(*target_dims)
        out_arr = _execute_da_chunks_or_slabs(
            transposed,
            leading_dims=leading_dims,
            hdims=hdims,
            tgt_shape=(dst_hp.npoints,),
            chunks=var_chunks,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name="healpix_reorder",
            run_eager_slab=lambda sub_data, sub_lead, _ls: _run_reorder_moved(
                sub_data, sub_lead, src_hp, dst_hp
            ),
            run_dask_block=lambda blk: _run_reorder_moved(
                blk, blk.shape[: blk.ndim - len(hdims)], src_hp, dst_hp
            ),
        )
        return _wrap_da_target(
            out_arr,
            da,
            leading_dims,
            src_hp,
            dst_hp,
            method="healpix_reorder",
            keep_attrs=keep_attrs,
        )

    if is_dataset(values):
        validate_dataset_chunks(values, chunks)
        ds_refs = _referenced_grid_mapping_names(values)
        explicit_src: HealpixGrid | None = (
            parse_healpix_grid(grid)
            if grid is not None
            else (
                HealpixGrid(nside=int(nside), order=from_order or "ring")
                if nside is not None
                else None
            )
        )
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values, explicit_src, parse_fn=parse_healpix_grid
        )
        last_dst: list[HealpixGrid | None] = [
            HealpixGrid(nside=explicit_src.nside, order=to_order)
            if explicit_src is not None
            else None
        ]
        resolved_hp: dict[str, tuple[HealpixGrid, tuple[str, ...], list[str]]] = {}

        def _can_reorder_hp_var(name: str, da: xr.DataArray) -> bool:
            if _is_invalid_grid_metadata(da):
                return True
            try:
                eff_src = _effective_dataset_var_source_grid(
                    da, explicit_src, ds_source_grid
                )
                src_hp = (
                    parse_healpix_grid(eff_src)
                    if eff_src is not None
                    else _resolve_hp_grid(da)
                )
                hdims, leading_dims = _extract_da_horiz_dims(da, src_hp)
            except ValueError:
                return False
            resolved_hp[name] = (src_hp, hdims, leading_dims)
            return True

        def _transform_hp_var(name: str, da: xr.DataArray) -> xr.DataArray:
            entry = resolved_hp.get(name)
            if entry is not None:
                src_hp, hdims, leading_dims = entry
            else:
                eff_src = _effective_dataset_var_source_grid(
                    da, explicit_src, ds_source_grid
                )
                src_hp = (
                    parse_healpix_grid(eff_src)
                    if eff_src is not None
                    else _resolve_hp_grid(da)
                )
                hdims, leading_dims = _extract_da_horiz_dims(da, src_hp)
            last_dst[0] = HealpixGrid(nside=src_hp.nside, order=to_order)
            return _reorder_da(
                da,
                src_hp,
                pre_hdims=(hdims, leading_dims),
                var_chunks=project_chunks_for_var(da, chunks),
            )

        return dispatch_dataset_variables(
            values,
            transform_var=_transform_hp_var,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            should_transform=_can_reorder_hp_var,
            is_invalid_metadata=_is_invalid_grid_metadata,
            keep_attrs=keep_attrs,
            target_grid=lambda: last_dst[0],
            clear_grid_attrs=True,
            history_entry=lambda sel: format_regrid_history(
                source_grid=explicit_src or ds_source_grid or "inferred",
                target_grid=last_dst[0] if last_dst[0] is not None else to_order,
                method="healpix_reorder",
                chunk_size=chunk_size,
                variables=sel,
            ),
            drop_grid_mapping=True,
            referenced_grid_mappings=ds_refs,
            strip_grid_mapping_fn=lambda d: _strip_grid_mapping_coords(
                d, referenced_names=ds_refs
            ),
        )

    if is_dataarray(values):
        return _reorder_da(values, _resolve_hp_grid(values), var_chunks=chunks)

    if grid is not None:
        src_hp = parse_healpix_grid(grid)
    elif nside is not None:
        src_hp = HealpixGrid(nside=int(nside), order=from_order or "ring")
    else:
        raise ValueError("healpix_reorder requires `grid` or `nside` for NumPy inputs")
    dst_hp = HealpixGrid(nside=src_hp.nside, order=to_order)
    if is_dask_array(values):
        return _run_horiz_lazy_array(
            values,
            horiz_shape=(src_hp.npoints,),
            tgt_shape=(dst_hp.npoints,),
            axis=axis,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            run_block=lambda blk: _run_reorder_moved(
                blk, blk.shape[: blk.ndim - 1], src_hp, dst_hp
            ),
        )
    arr = np.asarray(values)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, (src_hp.npoints,), axis)
    result = _run_reorder_moved(moved, leading_shape, src_hp, dst_hp)
    return _restore_horiz_axes(result, (dst_hp.npoints,), orig_axes, 1)


@overload
def healpix_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    order: int | None = None,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def healpix_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    order: int | None = None,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def healpix_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    order: int | None = None,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def healpix_interpolate(
    values,
    *,
    source_grid=None,
    target_grid=None,
    target_lats=None,
    target_lons=None,
    method: str = "bilinear",
    order: int | None = None,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """Interpolate to or from a HEALPix grid (``H<N>`` / ``HN<N>``) via native Pure-Rust kernels.

    Supports ``H <-> H``, ``H -> F/O/N/LL/Projected`` (or explicit ``target_lats``/``target_lons``),
    and ``F/O/N/LL -> H`` with ``method="bilinear"``, ``"nearest"``, ``"conservative"``, or
    ``"conservative_2nd"``. Preserves native ``float32`` and ``float64`` dtypes.
    """
    _validate_chunk_size_arg(chunk_size, 1)
    norm_method = str(method).strip().lower().replace("-", "_")
    if norm_method in {"conservative", "gridbox", "area_weighted"}:
        if target_grid is None:
            raise ValueError("target_grid is required for conservative interpolation")
        return conservative_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            order=1 if order is None else order,
            limiter=limiter,
            property_preservation=property_preservation,
            bounds=bounds,
            min_val=min_val,
            max_val=max_val,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    if norm_method in {
        "conservative_2nd",
        "conservative2",
        "conservative2nd",
        "gridbox_2nd",
        "area_weighted_2nd",
    }:
        if target_grid is None:
            raise ValueError(
                "target_grid is required for conservative_2nd interpolation"
            )
        if order is not None and int(order) != 2:
            raise ValueError(f"method={method!r} requires order=2, got order={order!r}")
        return conservative_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            order=2,
            limiter=limiter,
            property_preservation=property_preservation,
            bounds=bounds,
            min_val=min_val,
            max_val=max_val,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    if order is not None:
        raise ValueError(
            "order is only supported for HEALPix with conservative methods"
        )
    if property_preservation is not None or min_val is not None or max_val is not None:
        raise ValueError(
            "property_preservation/min_val/max_val is only supported for HEALPix with conservative methods"
        )
    if nonlinear is not None or (
        missing_policy is not None and missing_policy != "error"
    ):
        raise ValueError(
            "nonlinear/missing_policy is only supported for HEALPix with method='conservative'"
        )
    if norm_method in {"linear", "fpint4"}:
        norm_method = "bilinear"
    elif norm_method in {"fpnear", "nn"}:
        norm_method = "nearest"
    if norm_method not in {"bilinear", "nearest"}:
        raise ValueError(
            f"HEALPix horizontal interpolation supports 'bilinear', 'nearest', 'conservative', or 'conservative_2nd', got {method!r}"
        )

    tgt_parsed = parse_grid(target_grid) if target_grid is not None else None
    if tgt_parsed is None and (target_lats is None or target_lons is None):
        raise ValueError(
            "either target_grid or both target_lats and target_lons are required"
        )

    geom_cache = get_active_prepared_geom()
    target_rad_cache: (
        tuple[np.ndarray, np.ndarray, tuple[int, ...], np.ndarray | None] | None
    ) = None
    hp_deg_cache: tuple[np.ndarray, np.ndarray] | None = None

    def _run_core(
        src_parsed, flat_in: np.ndarray, is_single: bool
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        nonlocal target_rad_cache, hp_deg_cache
        # Case 1: HEALPix -> HEALPix
        if isinstance(src_parsed, HealpixGrid) and isinstance(tgt_parsed, HealpixGrid):
            fn = _load_native_fn("healpix_to_healpix_batch")
            out = fn(
                flat_in,
                src_parsed.nside,
                tgt_parsed.nside,
                source_order=src_parsed.order,
                target_order=tgt_parsed.order,
                method=norm_method,
            )
            return np.asarray(out), (tgt_parsed.npoints,)

        # Case 2: HEALPix -> arbitrary target (F/O/N/LL/Projected or explicit target_lats/lons)
        if isinstance(src_parsed, HealpixGrid):
            fn = _load_native_fn("healpix_interpolate_batch")
            if target_rad_cache is None:
                if tgt_parsed is not None and geom_cache is not None:
                    target_rad_cache = geom_cache.get_healpix_target_rad(tgt_parsed)
                if target_rad_cache is None:
                    if tgt_parsed is not None:
                        t_lats_rad, t_lons_rad = _grid_packed_latlon_rad(tgt_parsed)
                        t_shape = _grid_horiz_shape(tgt_parsed)
                        disk_mask = (
                            tgt_parsed.earth_disk_mask()
                            if isinstance(tgt_parsed, ProjectedGrid)
                            and tgt_parsed.projection
                            in {"space_view", "albers", "laea"}
                            else None
                        )
                        if disk_mask is not None and not bool(disk_mask.all()):
                            t_lats_rad = np.where(disk_mask, t_lats_rad, 0.0)
                            t_lons_rad = np.where(disk_mask, t_lons_rad, 0.0)
                    else:
                        t_lats_rad = np.deg2rad(
                            np.asarray(target_lats, dtype=np.float64)
                        )
                        t_lons_rad = np.deg2rad(
                            np.asarray(target_lons, dtype=np.float64)
                        )
                        t_shape = t_lats_rad.shape
                        disk_mask = None
                    target_rad_cache = (t_lats_rad, t_lons_rad, t_shape, disk_mask)
            t_lats_rad, t_lons_rad, t_shape, disk_mask = target_rad_cache
            out = fn(
                flat_in,
                src_parsed.nside,
                t_lats_rad,
                t_lons_rad,
                order=src_parsed.order,
                method=norm_method,
            )
            out_arr = np.asarray(out)
            if disk_mask is not None and not bool(disk_mask.all()):
                out_arr = np.where(disk_mask, out_arr, out_arr.dtype.type(np.nan))
            return out_arr, t_shape

        # Case 3: Gaussian / RegularLatLon -> HEALPix
        if isinstance(tgt_parsed, HealpixGrid):
            fn = _load_native_fn("grid_to_healpix_batch")
            if isinstance(src_parsed, GaussianGrid):
                src_lats_rad = np.deg2rad(_gaussian_latitudes_ecmwf_ro(src_parsed.nlat))
                src_pl = _native_pl_i32(src_parsed) if src_parsed.is_reduced else None
                inp = (
                    flat_in
                    if src_parsed.is_reduced
                    else (
                        flat_in.reshape((src_parsed.nlat, src_parsed.work_nlon))
                        if is_single
                        else flat_in.reshape(
                            (-1, src_parsed.nlat, src_parsed.work_nlon)
                        )
                    )
                )
                out = fn(
                    inp,
                    src_lats_rad,
                    tgt_parsed.nside,
                    source_pl=src_pl,
                    target_order=tgt_parsed.order,
                    method=norm_method,
                    polar_mode=polar_mode,
                )
                return np.asarray(out), (tgt_parsed.npoints,)
            if isinstance(src_parsed, RegularLatLonGrid):
                if src_parsed.is_irregular_ll:
                    from .unstructured import fe_interpolate, knn_interpolate

                    if hp_deg_cache is None:
                        if geom_cache is not None:
                            hp_deg_cache = geom_cache.get_healpix_target_deg(tgt_parsed)
                        if hp_deg_cache is None:
                            hp_deg_cache = (
                                tgt_parsed.lat_values(),
                                tgt_parsed.lon_values(),
                            )
                    t_lats_deg, t_lons_deg = hp_deg_cache
                    inp_3d = (
                        flat_in.reshape((1, src_parsed.nlat, src_parsed.nlon))
                        if is_single
                        else flat_in.reshape((-1, src_parsed.nlat, src_parsed.nlon))
                    )
                    if norm_method == "bilinear":
                        out = fe_interpolate(
                            inp_3d,
                            source_grid=src_parsed,
                            target_lats=t_lats_deg,
                            target_lons=t_lons_deg,
                            axis=(-2, -1),
                            chunk_size=None,
                            num_threads=None,
                        )
                    else:
                        out = knn_interpolate(
                            inp_3d,
                            source_grid=src_parsed,
                            target_lats=t_lats_deg,
                            target_lons=t_lons_deg,
                            pick="nearest_lowest_index",
                            weighting="nearest_neighbour",
                            axis=(-2, -1),
                            chunk_size=None,
                            num_threads=None,
                        )
                    out_arr = np.asarray(out)
                    if is_single:
                        out_arr = out_arr[0]
                    return out_arr, (tgt_parsed.npoints,)

                from .kernels import (
                    _normalize_regular_coords_and_values,
                    horizontal_halo_kernel_batch,
                    horizontal_regular_kernel_batch,
                )

                inp = (
                    flat_in.reshape((src_parsed.nlat, src_parsed.nlon))
                    if is_single
                    else flat_in.reshape((-1, src_parsed.nlat, src_parsed.nlon))
                )
                s_lats_deg, s_lons_deg = _regular_latlon_axes_ro(src_parsed)
                norm_arr, norm_lats_deg, lon0_deg, _ = (
                    _normalize_regular_coords_and_values(inp, s_lats_deg, s_lons_deg)
                )
                if abs(lon0_deg % 360.0) < 1.0e-12:
                    norm_c, _ = _ensure_contiguous_typed(norm_arr)
                    out = fn(
                        norm_c,
                        np.deg2rad(norm_lats_deg),
                        tgt_parsed.nside,
                        source_pl=None,
                        target_order=tgt_parsed.order,
                        method=norm_method,
                        polar_mode=polar_mode,
                    )
                    return np.asarray(out), (tgt_parsed.npoints,)

                # Non-zero lon0 regular LL -> normalize & honor polar_mode via regular/halo kernel
                if hp_deg_cache is None:
                    hp_deg_cache = (tgt_parsed.lat_values(), tgt_parsed.lon_values())
                t_lats_deg, t_lons_deg = hp_deg_cache
                inp_3d = norm_arr[None, :, :] if is_single else norm_arr
                norm_lons_deg = lon0_deg + np.arange(
                    norm_arr.shape[-1], dtype=np.float64
                ) * (360.0 / norm_arr.shape[-1])
                if norm_method == "bilinear":
                    out = horizontal_regular_kernel_batch(
                        inp_3d,
                        source_lats=norm_lats_deg,
                        source_lons=norm_lons_deg,
                        target_lats=t_lats_deg,
                        target_lons=t_lons_deg,
                        method="bilinear",
                        polar_mode=polar_mode,
                    )
                else:
                    out = horizontal_halo_kernel_batch(
                        inp_3d,
                        source_lats=norm_lats_deg,
                        source_lons=norm_lons_deg,
                        target_lats=t_lats_deg,
                        target_lons=t_lons_deg,
                        method="nearest",
                    )
                out_arr = np.asarray(out)
                if is_single:
                    out_arr = out_arr[0]
                return out_arr, (tgt_parsed.npoints,)
            raise ValueError(
                f"unsupported source_grid for HEALPix target: {src_parsed!r}"
            )

        raise ValueError(
            "healpix_interpolate requires at least one of source_grid or target_grid to be HEALPix"
        )

    def _resolve_hp_tgt_shape(src_parsed) -> tuple[int, ...]:
        if isinstance(src_parsed, HealpixGrid) and isinstance(tgt_parsed, HealpixGrid):
            return (tgt_parsed.npoints,)
        if isinstance(src_parsed, HealpixGrid):
            if tgt_parsed is not None:
                return _grid_horiz_shape(tgt_parsed)
            return np.asarray(target_lats).shape
        if isinstance(tgt_parsed, HealpixGrid):
            return (tgt_parsed.npoints,)
        raise ValueError(
            "healpix_interpolate requires at least one of source_grid or target_grid to be HEALPix"
        )

    def _run_hp_moved(
        moved: np.ndarray,
        leading_shape: tuple[int, ...],
        src_parsed,
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        src_shape = _grid_horiz_shape(src_parsed)
        tgt_shape = _resolve_hp_tgt_shape(src_parsed)
        work_dtype = (
            np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
        )
        out_arr = _run_horiz_slabbed_moved(
            moved,
            leading_shape=leading_shape,
            horiz_shape=src_shape,
            tgt_shape=tgt_shape,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=f"healpix_{norm_method}",
            rust_self_chunked=True,
            run_slab=lambda flat_s, _m: _run_core(src_parsed, flat_s, flat_s.ndim == 1)[
                0
            ],
        )
        return out_arr, tgt_shape

    def _wrap_da_hp(
        out_arr: Any,
        da: xr.DataArray,
        leading_dims: list[str],
        src_parsed,
    ) -> xr.DataArray:
        if tgt_parsed is not None:
            return _wrap_da_target(
                out_arr,
                da,
                leading_dims,
                src_parsed,
                tgt_parsed,
                method=norm_method,
                keep_attrs=keep_attrs,
            )
        tgt_shape = _resolve_hp_tgt_shape(src_parsed)
        coords = _leading_coords(da, leading_dims)
        tgt_dims = tuple(f"target_{i}" for i in range(len(tgt_shape)))
        xr = import_xarray()
        return xr.DataArray(
            out_arr,
            dims=tuple(leading_dims) + tgt_dims,
            coords=coords,
            name=da.name,
            attrs=clear_grid_grib_attrs(da.attrs) if keep_attrs else {},
        )

    def _run_hp_obj(
        obj: Any,
        src_parsed,
        pre_hdims=None,
        var_chunks: dict[str, int] | None = None,
    ) -> Any:
        tgt_shape = _resolve_hp_tgt_shape(src_parsed)
        return _dispatch_horiz_masked_values(
            obj,
            src_parsed=src_parsed,
            src_shape=_grid_horiz_shape(src_parsed),
            n_src=_grid_size(src_parsed),
            tgt_shape=tgt_shape,
            raw_mask=None,
            axis=axis,
            chunk_size=chunk_size,
            chunks=var_chunks,
            num_threads=num_threads,
            operator_name=f"healpix_{norm_method}",
            run_moved=lambda moved, lead, _s_shape, _m: _run_hp_moved(
                moved, lead, src_parsed
            )[0],
            wrap_da=lambda out_arr, da_in, lead_dims: _wrap_da_hp(
                out_arr, da_in, lead_dims, src_parsed
            ),
            pre_hdims=pre_hdims,
        )

    if is_dataset(values):
        validate_dataset_chunks(values, chunks)
        ds_refs = _referenced_grid_mapping_names(values)
        explicit_src = parse_grid(source_grid) if source_grid is not None else None
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values, explicit_src, parse_fn=parse_grid
        )
        resolved_hp_interp: dict[str, tuple[Any, tuple[str, ...], list[str]]] = {}

        def _can_interp_hp_var(name: str, da: xr.DataArray) -> bool:
            if _is_invalid_grid_metadata(da):
                return True
            try:
                eff_src = _effective_dataset_var_source_grid(
                    da, explicit_src, ds_source_grid
                )
                src_parsed = (
                    eff_src
                    if eff_src is not None
                    else _resolve_source_for_obj(da, None)
                )
                hdims, leading_dims = _extract_da_horiz_dims(da, src_parsed)
            except ValueError:
                return False
            resolved_hp_interp[name] = (src_parsed, hdims, leading_dims)
            return True

        def _transform_hp_interp_var(name: str, da: xr.DataArray) -> xr.DataArray:
            entry = resolved_hp_interp.get(name)
            if entry is not None:
                src_parsed, hdims, leading_dims = entry
            else:
                eff_src = _effective_dataset_var_source_grid(
                    da, explicit_src, ds_source_grid
                )
                src_parsed = (
                    eff_src
                    if eff_src is not None
                    else _resolve_source_for_obj(da, None)
                )
                hdims, leading_dims = _extract_da_horiz_dims(da, src_parsed)
            return _run_hp_obj(
                da,
                src_parsed,
                pre_hdims=(hdims, leading_dims),
                var_chunks=project_chunks_for_var(da, chunks),
            )

        return dispatch_dataset_variables(
            values,
            transform_var=_transform_hp_interp_var,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            should_transform=_can_interp_hp_var,
            is_invalid_metadata=_is_invalid_grid_metadata,
            keep_attrs=keep_attrs,
            target_grid=tgt_parsed,
            clear_grid_attrs=True,
            history_entry=lambda sel: format_regrid_history(
                source_grid=explicit_src or ds_source_grid or "inferred",
                target_grid=tgt_parsed if tgt_parsed is not None else "target_points",
                method=norm_method,
                chunk_size=chunk_size,
                variables=sel,
            ),
            drop_grid_mapping=True,
            referenced_grid_mappings=ds_refs,
            strip_grid_mapping_fn=lambda d: _strip_grid_mapping_coords(
                d, referenced_names=ds_refs
            ),
        )

    src_parsed = _resolve_source_for_obj(values, source_grid)
    return _run_hp_obj(values, src_parsed, var_chunks=chunks)


__all__ = [
    "caas_filter",
    "conservative_interpolate",
    "grid_cell_areas",
    "grid_to_conservative_spec",
    "healpix_interpolate",
    "healpix_reorder",
    "mass_weighted_conservative_interpolate",
]
