from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

import numpy as np

from ._dataset_dispatch import dispatch_dataset_variables
from ._grid_utils import (
    _IDENTITY_ORIENT,
    RegularGridOrient,
    _chunk_slices,
    _find_packed_dim,
    _horizontal_shape,
    _leading_coords,
    _match_lazy_chunks,
    _move_horizontal_to_end,
    _move_horizontal_to_end_inv_perm,
    _normalize_horizontal_axes,
    _packed_latitudes,
    _packed_longitudes,
    _resolve_horizontal_axes,
    _restore_horizontal_order,
)
from ._mask_validation import coerce_bool_mask, coerce_lazy_bool_mask
from ._physics._dispatch import _shapes_compatible, _validate_shared_dataarray_coords
from ._resource_budget import (
    OperatorCostProfile,
    PlannerPolicy,
    ResourceBudget,
    _validate_chunk_size_arg,
    can_monolithic_auto_slab,
    coerce_planner_policy,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._vertical.config import _check_bool, _check_finite_real, _check_nonneg, _check_pos
from ._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
)
from .grids import (
    GaussianGrid,
    RegularLatLonGrid,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    grid_latitudes,
    grid_longitudes,
    parse_grid,
)
from .metadata import (
    _DERIVED_VAR_ATTRS,
    _VAR_IDENTITY_GRIB_ATTRS,
    append_history,
    finalize_attrs,
    format_regrid_history,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
    wrap_xarray_dataarray,
    wrap_xarray_dataset,
)

if TYPE_CHECKING:
    import xarray as xr

    from ._physics.moist_thermo import MoistThermoConstantsLike
    from ._physics.surface_layer import SurfaceLayerConstantsLike
    from ._vertical.constants import ThermodynamicConstantsLike


def _resolve_surface_physics_constants(
    constants: ThermodynamicConstantsLike,
    surface_constants: SurfaceLayerConstantsLike,
    moist_constants: MoistThermoConstantsLike,
    base_op: str,
) -> tuple[Any, Any, Any, str | None]:
    if constants is None and surface_constants is None and moist_constants is None:
        return None, None, None, None
    from ._physics.moist_thermo import _append_domain_history, coerce_moist_constants
    from ._physics.surface_layer import coerce_surface_constants
    from ._vertical.constants import coerce_constants, format_history_with_constants

    resolved_tc = coerce_constants(constants)
    resolved_sc = coerce_surface_constants(surface_constants)
    resolved_mc = coerce_moist_constants(moist_constants)
    if resolved_tc is None and resolved_sc is None and resolved_mc is None:
        return None, None, None, None
    entry = format_history_with_constants(f"fullpos {base_op}", resolved_tc)
    entry = _append_domain_history(entry, "surface_constants", resolved_sc)
    entry = _append_domain_history(entry, "moist_constants", resolved_mc)
    return resolved_tc, resolved_sc, resolved_mc, entry


def _attach_history_if_da(
    obj: Any, hist_entry: str | None, *, keep_attrs: bool = True
) -> Any:
    if keep_attrs and hist_entry is not None and is_dataarray(obj):
        obj.attrs = append_history(obj.attrs, hist_entry)
    return obj


def _ensure_surface_grid(
    grid: str | GaussianGrid | RegularLatLonGrid,
) -> GaussianGrid | RegularLatLonGrid:
    if isinstance(grid, (GaussianGrid, RegularLatLonGrid)):
        return grid
    parsed = parse_grid(grid)
    if not isinstance(parsed, (GaussianGrid, RegularLatLonGrid)):
        raise ValueError(
            f"surface interpolation requires a Gaussian or RegularLatLon grid, got {parsed!r}"
        )
    return parsed


def _masked_regrid_cost_profile(
    n_src: int, n_tgt: int, itemsize: int
) -> OperatorCostProfile:
    return OperatorCostProfile(
        name="masked_regrid",
        fixed_table_bytes=max(int(n_tgt) * 64, int(n_src) * 8),
        scratch_bytes_per_unit=max(
            1, (int(n_src) + int(n_tgt)) * max(1, int(itemsize))
        ),
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _lazy_move_axes_to_end(
    darr: Any,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
) -> tuple[Any, tuple[int, ...], tuple[int, ...] | None, tuple[int, ...]]:
    import dask.array as dask_da

    axes_norm = _resolve_horizontal_axes(darr, expected_shape, axis)
    lead_axes = tuple(i for i in range(darr.ndim) if i not in axes_norm)
    perm = lead_axes + axes_norm
    if perm == tuple(range(darr.ndim)):
        return darr, darr.shape[: len(lead_axes)], None, axes_norm
    moved = dask_da.transpose(darr, perm)
    inv_perm = tuple(int(v) for v in np.argsort(perm))
    return moved, moved.shape[: len(lead_axes)], inv_perm, axes_norm


def _restore_regrid_axes(
    arr: Any,
    *,
    target_shape: tuple[int, ...],
    horiz_ndim: int,
    inv_perm: tuple[int, ...] | None,
    axes_norm: tuple[int, ...],
) -> Any:
    if inv_perm is None:
        return arr
    mod: Any
    if is_dask_array(arr):
        import dask.array as dask_da

        mod = dask_da
    else:
        mod = np
    if len(target_shape) == horiz_ndim:
        return mod.transpose(arr, inv_perm)
    target_ndim = len(target_shape)
    leading_count = arr.ndim - target_ndim
    output_order = _restore_horizontal_order(
        leading_count, target_ndim, axes_norm, horiz_ndim
    )
    return mod.transpose(arr, output_order)


def _align_target_mask_da(
    target_mask: Any,
    tgt_grid: GaussianGrid | RegularLatLonGrid,
    *,
    keep_lazy: bool = False,
) -> Any:
    if target_mask is None or not is_dataarray(target_mask):
        return target_mask
    tgt_shape = _horizontal_shape(tgt_grid)
    if tgt_grid.is_reduced:
        assert isinstance(tgt_grid, GaussianGrid)
        pdim = _find_packed_dim(target_mask, tgt_grid)
        if tuple(str(d) for d in target_mask.dims) != (pdim,):
            raise ValueError(
                f"target_mask dims {tuple(target_mask.dims)} must be ({pdim!r},) for reduced target grid"
            )
        if keep_lazy and is_dask_array(target_mask.data):
            return coerce_lazy_bool_mask(target_mask.data, name="target_mask")
        return coerce_bool_mask(target_mask.values, name="target_mask")
    tm_dims = tuple(str(d) for d in target_mask.dims)
    for expected_dims in (("latitude", "longitude"), ("lat", "lon")):
        if set(tm_dims) == set(expected_dims) and target_mask.ndim == 2:
            from ._grid_utils import (
                _apply_regular_grid_orient,
                _resolve_regular_grid_orient,
            )

            if tm_dims != expected_dims:
                target_mask = target_mask.transpose(*expected_dims)
            tm_orient = _resolve_regular_grid_orient(
                target_mask, expected_dims, tgt_grid
            )
            tm_data: Any = (
                target_mask.data
                if (keep_lazy and is_dask_array(target_mask.data))
                else target_mask.values
            )
            if not tm_orient.is_identity:
                tm_data = _apply_regular_grid_orient(tm_data, tm_orient)
            tm_shape = tuple(int(s) for s in tm_data.shape)
            if tm_shape != tgt_shape:
                raise ValueError(
                    f"target_mask shape {tm_shape} does not match target shape {tgt_shape}"
                )
            if keep_lazy and is_dask_array(tm_data):
                return coerce_lazy_bool_mask(tm_data, name="target_mask")
            return coerce_bool_mask(tm_data, name="target_mask")
    raise ValueError(
        f"target_mask dims {tm_dims} must be ('latitude', 'longitude') or ('lat', 'lon') for regular target grid"
    )


def _lazy_masked_regrid_array(
    darr: Any,
    *,
    src_grid: GaussianGrid | RegularLatLonGrid,
    tgt_grid: GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...],
    chunk_size: int | Literal["auto"] | None,
    missing_value: Any,
    method: str,
    shape_preserving: bool,
    source_mask: Any,
    target_mask: Any,
    average_radius: int,
    fallback_radius: int,
    missing_policy: str | None,
    nonlinear: str | None,
    budget: ResourceBudget | None,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
    mask_orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> Any:
    import dask.array as dask_da

    _validate_chunk_size_arg(chunk_size, 1)
    expected_shape = _horizontal_shape(src_grid)
    caller_hshape = orient.caller_shape(expected_shape)
    mask_caller_hshape = mask_orient.caller_shape(expected_shape)
    target_shape = _horizontal_shape(tgt_grid)
    horiz_ndim = len(expected_shape)
    moved, lead_shape, inv_perm, axes_norm = _lazy_move_axes_to_end(
        darr, caller_hshape, axis
    )
    rechunk_spec = {moved.ndim - horiz_ndim + i: -1 for i in range(horiz_ndim)}
    moved_r = moved.rechunk(rechunk_spec)
    val_dtype = (
        np.dtype(np.float32)
        if np.dtype(moved_r.dtype) == np.float32
        else np.dtype(np.float64)
    )
    lead_chunks = moved_r.chunks[: len(lead_shape)]
    out_chunks = lead_chunks + tuple((int(s),) for s in target_shape)

    eff_target_mask = _align_target_mask_da(target_mask, tgt_grid, keep_lazy=True)
    tm_d: Any = None
    static_tgt_mask: Any = eff_target_mask
    if eff_target_mask is not None and is_dask_array(eff_target_mask):
        tm_shape = tuple(int(s) for s in eff_target_mask.shape)
        if tm_shape != target_shape and tm_shape != (tgt_grid.size,):
            raise ValueError(
                f"target_mask shape {tm_shape} does not match target shape {target_shape}"
            )
        tm_bool = coerce_lazy_bool_mask(eff_target_mask, name="target_mask")
        tm_flat = tm_bool.rechunk({i: -1 for i in range(tm_bool.ndim)}).reshape(
            (tgt_grid.size,)
        )
        tm_d = tm_flat[
            (None,) * len(lead_shape) + (slice(None),) + (None,) * (horiz_ndim - 1)
        ]
        static_tgt_mask = None

    static_src_mask = None
    sm_d: Any = None
    mask_is_static_dask = False
    if source_mask is not None:
        is_da_mask = is_dataarray(source_mask)
        if is_da_mask:
            from .interpolation._grid_utils import _align_labeled_mask

            sm_in, _ = _align_labeled_mask(
                source_mask,
                expected_shape=expected_shape,
                leading_shape=lead_shape,
                grid=src_grid,
                keep_lazy=True,
            )
        else:
            sm_in = source_mask
        if is_dask_array(sm_in):
            sm_bool: Any = coerce_lazy_bool_mask(sm_in, name="source_mask")
            sm_per_field_chunks = lead_chunks + tuple(
                (int(s),) for s in mask_caller_hshape
            )
            sm_full_shape = lead_shape + mask_caller_hshape
            if sm_bool.shape == mask_caller_hshape:
                mask_is_static_dask = True
                if lead_shape:
                    sm_exp = sm_bool[
                        (None,) * len(lead_shape) + (slice(None),) * horiz_ndim
                    ]
                    sm_d = sm_exp.rechunk(
                        {len(lead_shape) + i: -1 for i in range(horiz_ndim)}
                    )
                else:
                    sm_d = sm_bool.rechunk({i: -1 for i in range(horiz_ndim)})
            elif sm_bool.shape == sm_full_shape:
                sm_d = sm_bool.rechunk(sm_per_field_chunks)
            elif not is_da_mask and sm_bool.shape == darr.shape:
                sm_moved, _, _, _ = _lazy_move_axes_to_end(
                    sm_bool, mask_caller_hshape, axis
                )
                sm_d = sm_moved.rechunk(sm_per_field_chunks)
            else:
                raise ValueError(
                    f"source_mask shape {sm_bool.shape} does not match source shape {mask_caller_hshape} or {darr.shape}"
                )
        else:
            sm = coerce_bool_mask(sm_in, name="source_mask")
            sm_full_shape = lead_shape + expected_shape
            sm_per_field_chunks = lead_chunks + tuple((int(s),) for s in expected_shape)
            if sm.shape == expected_shape or sm.shape == (src_grid.size,):
                static_src_mask = sm.reshape((src_grid.size,))
            elif sm.shape == sm_full_shape:
                sm_moved = np.ascontiguousarray(sm)
                sm_d = dask_da.from_array(sm_moved, chunks=sm_per_field_chunks)
            elif not is_da_mask and sm.shape == darr.shape:
                sm_moved, _, _ = _move_horizontal_to_end(sm, expected_shape, axis)
                sm_d = dask_da.from_array(sm_moved, chunks=sm_per_field_chunks)
            else:
                raise ValueError(
                    f"source_mask shape {sm.shape} does not match source shape {expected_shape} or {darr.shape}"
                )

    drop_axis = tuple(range(len(lead_shape), moved_r.ndim))
    new_axis = tuple(range(len(lead_shape), len(lead_shape) + len(target_shape)))

    def _run_block(block: np.ndarray, *aux_blocks: np.ndarray) -> np.ndarray:
        b_lead = block.shape[: len(lead_shape)]
        if block.size == 0:
            return np.empty(b_lead + target_shape, dtype=val_dtype)
        aux_idx = 0
        b_mask: np.ndarray[Any, Any] | None
        if sm_d is not None:
            m_block = aux_blocks[aux_idx]
            aux_idx += 1
            if not mask_orient.is_identity:
                m_block = mask_orient.to_canonical(m_block)
            b_mask = (
                m_block.reshape((src_grid.size,))
                if mask_is_static_dask
                else m_block.reshape((-1, src_grid.size))
            )
        else:
            b_mask = static_src_mask
        if tm_d is not None:
            t_block = aux_blocks[aux_idx]
            b_tgt_mask: Any = np.asarray(t_block, dtype=bool).reshape(target_shape)
        else:
            b_tgt_mask = static_tgt_mask
        out_flat = _masked_regrid_slabs_impl(
            block,
            leading_shape=b_lead,
            orient=orient,
            source_grid=src_grid,
            target_grid=tgt_grid,
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=b_mask,
            target_mask=b_tgt_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
        )
        return out_flat.reshape(b_lead + target_shape)

    map_args: list[Any] = [moved_r]
    if sm_d is not None:
        map_args.append(sm_d)
    if tm_d is not None:
        map_args.append(tm_d)
    out_d = map_blocks_with_context(
        _run_block,
        *map_args,
        context_budget=budget,
        dtype=val_dtype,
        chunks=out_chunks,
        drop_axis=drop_axis,
        new_axis=new_axis,
    )

    return _restore_regrid_axes(
        out_d,
        target_shape=target_shape,
        horiz_ndim=horiz_ndim,
        inv_perm=inv_perm,
        axes_norm=axes_norm,
    )


@overload
def masked_regrid_values(
    values: xr.DataArray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value: Any = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> xr.DataArray: ...


@overload
def masked_regrid_values(
    values: xr.Dataset,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value: Any = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> xr.Dataset: ...


@overload
def masked_regrid_values(
    values: np.ndarray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value: Any = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> np.ndarray: ...


def masked_regrid_values(
    values: Any,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value: Any = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> Any:
    """Regrid NumPy-like values with native Pure-Rust OpenIFS CY49R1 mask-aware interpolation.

    Uses ``SUHOWLSM``/``FPINT4X`` (for ``bilinear``), ``SUHOWLSM`` 12-point (for
    ``quadratic12``), or ``FPAVG``/``FPNEAR`` (for ``average``/``nearest``) with
    native ``NaN``/``missing_value``/boolean-mask awareness, ``SLEXTPOL`` polar
    interpolation, and optional nearest-valid ``fallback_radius``.
    """
    src_grid = _ensure_surface_grid(source_grid)
    tgt_grid = _ensure_surface_grid(target_grid)
    _validate_chunk_size_arg(chunk_size, 1)
    if is_dataarray(values) or is_dataset(values):
        regrid_da = partial(
            masked_regrid_data_array,
            source_grid=src_grid,
            target_grid=tgt_grid,
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=source_mask,
            target_mask=target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
        )
        if is_dataarray(values):
            return regrid_da(values)
        if not is_dataset(values):
            raise TypeError(
                f"expected DataArray or Dataset, got {type(values).__name__}"
            )

        xr = import_xarray()
        from .interpolation._grid_utils import (
            _copy_non_horiz_coords,
            _copy_skipped_non_horiz_vars,
        )
        from .metadata import clear_grid_grib_attrs

        ds_attrs = clear_grid_grib_attrs(values.attrs)
        ds_attrs = update_target_grid_attrs(ds_attrs, tgt_grid)
        ds_attrs = append_history(
            ds_attrs,
            format_regrid_history(
                source_grid=src_grid,
                target_grid=tgt_grid,
                method="masked",
                chunk_size=chunk_size,
            ),
        )
        out_ds = xr.Dataset(attrs=ds_attrs)
        src_hnames: set[str] = {"values", "latitude", "longitude", "lat", "lon"}
        for name, da in values.data_vars.items():
            if isinstance(src_grid, GaussianGrid) and src_grid.is_reduced:
                try:
                    pdim = _find_packed_dim(da, src_grid)
                except ValueError:
                    continue
                src_hnames.add(pdim)
            elif not (
                ("latitude" in da.dims and "longitude" in da.dims)
                or ("lat" in da.dims and "lon" in da.dims)
            ):
                continue
            out_ds[name] = regrid_da(da)
        _copy_non_horiz_coords(
            values, out_ds, horiz_dims=src_hnames, drop_grid_mapping=True
        )
        _copy_skipped_non_horiz_vars(values, out_ds, keep_attrs=True)
        return out_ds
    if (
        is_dask_array(values)
        or is_dask_array(source_mask)
        or is_dask_xarray(source_mask)
        or is_dask_array(target_mask)
        or is_dask_xarray(target_mask)
    ):
        import dask.array as dask_da

        if is_dask_array(values):
            d_vals = values
        else:
            sm_ref = source_mask.data if is_dask_xarray(source_mask) else source_mask
            d_vals = (
                _match_lazy_chunks(
                    values, sm_ref, horizontal_ndim=len(_horizontal_shape(src_grid))
                )
                if is_dask_array(sm_ref)
                else dask_da.from_array(np.asarray(values), chunks="auto")
            )
        return _lazy_masked_regrid_array(
            d_vals,
            src_grid=src_grid,
            tgt_grid=tgt_grid,
            axis=axis,
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=source_mask,
            target_mask=target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
        )
    arr = np.asarray(values)
    expected_shape = _horizontal_shape(src_grid)
    horizontal_ndim = len(expected_shape)
    axes_norm = _resolve_horizontal_axes(arr, expected_shape, axis)
    moved, leading_shape, inv_perm = _move_horizontal_to_end_inv_perm(
        arr, expected_shape, axis
    )
    flat = moved.reshape((-1, src_grid.size))

    flat_src_mask: np.ndarray[Any, Any] | None = None
    if source_mask is not None:
        is_da_mask = is_dataarray(source_mask)
        if is_da_mask:
            from .interpolation._grid_utils import _align_labeled_mask

            sm_in, _ = _align_labeled_mask(
                source_mask,
                expected_shape=expected_shape,
                leading_shape=leading_shape,
                grid=src_grid,
                keep_lazy=False,
            )
        else:
            sm_in = source_mask
        sm = coerce_bool_mask(sm_in, name="source_mask")
        if sm.shape == expected_shape or sm.shape == (src_grid.size,):
            flat_src_mask = sm.reshape((src_grid.size,))
        elif is_da_mask and sm.shape == moved.shape:
            flat_src_mask = sm.reshape((-1, src_grid.size))
        elif not is_da_mask and sm.shape == arr.shape:
            sm_moved, _, _ = _move_horizontal_to_end(sm, expected_shape, axis)
            flat_src_mask = sm_moved.reshape((-1, src_grid.size))
        else:
            raise ValueError(
                f"source_mask shape {sm.shape} does not match source shape {expected_shape} or {arr.shape}"
            )

    out = masked_regrid_chunks(
        flat,
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=chunk_size,
        missing_value=missing_value,
        method=method,
        shape_preserving=shape_preserving,
        source_mask=flat_src_mask,
        target_mask=target_mask,
        average_radius=average_radius,
        fallback_radius=fallback_radius,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        budget=budget,
    )
    target_shape = _horizontal_shape(tgt_grid)
    result = out.reshape(leading_shape + target_shape)
    return _restore_regrid_axes(
        result,
        target_shape=target_shape,
        horiz_ndim=horizontal_ndim,
        inv_perm=inv_perm,
        axes_norm=axes_norm,
    )


def masked_regrid_data_array(
    obj: xr.DataArray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value=None,
    keep_attrs: bool = True,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> xr.DataArray:
    """Regrid an xarray DataArray with native Pure-Rust OpenIFS mask-aware interpolation."""
    src_grid = _ensure_surface_grid(source_grid)
    tgt_grid = _ensure_surface_grid(target_grid)
    if isinstance(src_grid, GaussianGrid) and src_grid.is_reduced:
        horizontal_dims: tuple[str, ...] = (_find_packed_dim(obj, src_grid),)
        leading_dims = [str(dim) for dim in obj.dims if dim not in horizontal_dims]
    else:
        if "latitude" in obj.dims and "longitude" in obj.dims:
            horizontal_dims = ("latitude", "longitude")
        elif "lat" in obj.dims and "lon" in obj.dims:
            horizontal_dims = ("lat", "lon")
        else:
            raise ValueError("regular input must have latitude and longitude dims")
        leading_dims = [str(dim) for dim in obj.dims if dim not in horizontal_dims]

    target_dims = (*leading_dims, *horizontal_dims)
    transposed = obj if obj.dims == target_dims else obj.transpose(*target_dims)
    leading_shape = transposed.shape[: len(leading_dims)]
    expected_hshape = _horizontal_shape(src_grid)
    actual_hshape = tuple(int(transposed.sizes[d]) for d in horizontal_dims)

    from ._grid_utils import (
        _apply_regular_grid_orient_to_mask,
        _resolve_mask_orient,
        _resolve_regular_grid_orient,
    )

    orient = _resolve_regular_grid_orient(transposed, horizontal_dims, src_grid)
    mask_orient = _resolve_mask_orient(
        source_mask, horizontal_dims, src_grid, fallback_orient=orient
    )

    aligned_source_mask: Any = source_mask
    if is_dataarray(source_mask):
        from .interpolation._grid_utils import _align_labeled_mask

        sm_dims = tuple(str(d) for d in source_mask.dims)
        allowed_named_hdims = {"latitude", "longitude", "lat", "lon", "values"}
        if not set(sm_dims).issubset(set(target_dims) | allowed_named_hdims) or (
            set(horizontal_dims).issubset(sm_dims)
            and not set(sm_dims).issubset(target_dims)
        ):
            raise ValueError(
                f"source_mask dims {sm_dims} must match {horizontal_dims} or a subset of {target_dims}"
            )
        aligned_raw, _ = _align_labeled_mask(
            source_mask,
            expected_shape=expected_hshape,
            leading_shape=leading_shape,
            hdims=horizontal_dims,
            leading_dims=leading_dims,
            grid=src_grid,
            keep_lazy=True,
        )
        aligned_shape = tuple(int(s) for s in aligned_raw.shape)
        if (
            aligned_shape != expected_hshape
            and aligned_shape != actual_hshape
            and aligned_shape != (src_grid.size,)
            and aligned_shape != transposed.shape
        ):
            raise ValueError(
                f"source_mask dims {sm_dims} must match {horizontal_dims} or a subset of {target_dims}"
            )
        aligned_source_mask = aligned_raw
    elif source_mask is not None:
        sm_raw = (
            source_mask
            if is_dask_array(source_mask)
            else coerce_bool_mask(source_mask, name="source_mask")
        )
        if sm_raw.shape == expected_hshape:
            aligned_source_mask = sm_raw
        elif sm_raw.ndim == 1 and sm_raw.size == src_grid.size:
            aligned_source_mask = sm_raw.reshape(expected_hshape)
        elif obj.dims != target_dims and sm_raw.shape == obj.shape:
            perm = tuple(obj.get_axis_num(d) for d in target_dims)
            aligned_source_mask = sm_raw.transpose(perm)
        elif sm_raw.shape == transposed.shape:
            aligned_source_mask = sm_raw
        else:
            raise ValueError(
                f"source_mask shape {sm_raw.shape} does not match source shape {expected_hshape} or {transposed.shape}"
            )

    defer_mask_orient = _IDENTITY_ORIENT
    if aligned_source_mask is not None and not mask_orient.is_identity:
        if is_dask_array(aligned_source_mask):
            defer_mask_orient = mask_orient
        else:
            aligned_source_mask = _apply_regular_grid_orient_to_mask(
                aligned_source_mask, mask_orient, horiz_shape=actual_hshape
            )

    eff_target_mask = _align_target_mask_da(target_mask, tgt_grid, keep_lazy=True)

    if (
        is_dask_xarray(transposed)
        or is_dask_array(aligned_source_mask)
        or is_dask_array(eff_target_mask)
    ):
        d_vals = transposed.data
        if not is_dask_array(d_vals):
            import dask.array as dask_da

            d_vals = (
                _match_lazy_chunks(
                    d_vals, aligned_source_mask, horizontal_ndim=len(horizontal_dims)
                )
                if is_dask_array(aligned_source_mask)
                else dask_da.from_array(np.asarray(d_vals), chunks="auto")
            )
        stacked: Any = _lazy_masked_regrid_array(
            d_vals,
            src_grid=src_grid,
            tgt_grid=tgt_grid,
            axis=tuple(range(-len(horizontal_dims), 0)),
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=aligned_source_mask,
            target_mask=eff_target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
            orient=orient,
            mask_orient=defer_mask_orient,
        )
    else:
        raw_vals = np.asarray(transposed.values)

        flat_src_mask: np.ndarray[Any, Any] | None = None
        if aligned_source_mask is not None:
            sm = coerce_bool_mask(aligned_source_mask, name="source_mask")
            if sm.shape == expected_hshape:
                flat_src_mask = sm.reshape((src_grid.size,))
            else:
                flat_src_mask = sm.reshape((-1, src_grid.size))

        out = _masked_regrid_slabs_impl(
            raw_vals,
            leading_shape=leading_shape,
            orient=orient,
            source_grid=src_grid,
            target_grid=tgt_grid,
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=flat_src_mask,
            target_mask=eff_target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
        )
        target_shape = _horizontal_shape(tgt_grid)
        stacked = out.reshape(leading_shape + target_shape)

    if isinstance(tgt_grid, GaussianGrid) and tgt_grid.is_reduced:
        dims: tuple[str, ...] = tuple(leading_dims) + ("values",)
        coords = _leading_coords(obj, leading_dims)
        coords["values"] = np.arange(tgt_grid.size)
        coords["latitude"] = ("values", _packed_latitudes(tgt_grid))
        coords["longitude"] = ("values", _packed_longitudes(tgt_grid))
    else:
        dims = tuple(leading_dims) + ("latitude", "longitude")
        coords = _leading_coords(obj, leading_dims)
        coords["latitude"] = grid_latitudes(tgt_grid)
        coords["longitude"] = grid_longitudes(tgt_grid)

    xr = import_xarray()
    return xr.DataArray(
        stacked,
        dims=dims,
        coords=coords,
        name=obj.name,
        attrs=_output_attrs(
            obj.attrs,
            src_grid,
            tgt_grid,
            keep_attrs=keep_attrs,
            method="masked",
            chunk_size=chunk_size,
        ),
    )


def _orient_regular_slab(
    arr: np.ndarray,
    batch_shape: tuple[int, ...],
    flip_lat: bool,
    flip_lon: bool,
    drop_seam: bool,
    dtype: Any,
) -> np.ndarray:
    """Apply latitude/longitude reversal and periodic-seam trimming on a 2D or 3D regular slab."""
    m = arr.reshape(batch_shape)
    if flip_lat:
        m = m[..., ::-1, :]
    if flip_lon:
        m = m[..., :, ::-1]
    if drop_seam:
        m = m[..., :, :-1]
    return np.ascontiguousarray(m, dtype=dtype)


def masked_regrid_chunks(
    values: np.ndarray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value=None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> np.ndarray:
    """Chunk a flattened field batch for native Pure-Rust masked horizontal interpolation."""
    src_grid = _ensure_surface_grid(source_grid)
    tgt_grid = _ensure_surface_grid(target_grid)
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("chunked values must have shape (nfield, npoints)")
    if arr.shape[1] != src_grid.size:
        raise ValueError(
            f"batch fields have {arr.shape[1]} points, expected {src_grid.size}"
        )
    if arr.shape[0] == 0:
        raise ValueError("cannot regrid an empty field batch")
    return _masked_regrid_slabs_impl(
        arr,
        leading_shape=(arr.shape[0],),
        orient=_IDENTITY_ORIENT,
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=chunk_size,
        missing_value=missing_value,
        method=method,
        shape_preserving=shape_preserving,
        source_mask=source_mask,
        target_mask=target_mask,
        average_radius=average_radius,
        fallback_radius=fallback_radius,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        budget=budget,
    )


def _masked_regrid_slabs_impl(
    values: np.ndarray,
    *,
    leading_shape: tuple[int, ...],
    orient: RegularGridOrient = _IDENTITY_ORIENT,
    source_grid: GaussianGrid | RegularLatLonGrid,
    target_grid: GaussianGrid | RegularLatLonGrid,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value=None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> np.ndarray:
    """Slabbed Pure-Rust masked regridding with fused per-slab regular-grid orientation."""
    from .interpolation._policy import normalize_nonlinear_policy

    resolved_missing_mode = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    src_grid = source_grid
    tgt_grid = target_grid
    arr = np.asarray(values)
    n_fields = math.prod(leading_shape) if leading_shape else 1
    if n_fields == 0:
        raise ValueError("cannot regrid an empty field batch")
    expected_hshape = _horizontal_shape(src_grid)

    val_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    from .interpolation.kernels import (
        _horizontal_masked_regular_kernel_batch_prepared,
        _normalize_any_method,
        _prepare_regular_source_meta,
    )

    normalized_method = _normalize_any_method(method)
    normalized_raw = str(method).lower().replace("-", "_")
    monotonic = bool(
        shape_preserving
        or normalized_raw
        in {"fpint12_monotonic", "monotonic", "monotonic12", "quadratic12_monotonic"}
    )
    if monotonic and normalized_method != "quadratic12":
        raise ValueError("monotonic=True is only supported with method='quadratic12'")
    kslwide = int(average_radius)

    if isinstance(src_grid, RegularLatLonGrid) and src_grid.is_irregular_ll:
        if normalized_method not in {"bilinear", "nearest"}:
            raise ValueError(
                f"irregular_ll source_grid does not support masked_regrid_values method={method!r}; "
                "use 'bilinear' or 'nearest'"
            )
        if int(fallback_radius) != 0:
            raise ValueError(
                "irregular_ll source_grid does not support fallback_radius > 0 in masked_regrid_values"
            )
        from .interpolation.unstructured import fe_interpolate, knn_interpolate

        ill_tgt_shape = _horizontal_shape(tgt_grid)
        arr_orient = arr if orient.is_identity else orient.to_canonical(arr)
        arr_work = np.asarray(arr_orient, dtype=val_dtype).reshape(
            (n_fields, src_grid.nlat, src_grid.nlon)
        )
        if missing_value is not None:
            mv = val_dtype.type(missing_value)
            if not np.isnan(mv):
                arr_work = np.where(arr_work == mv, val_dtype.type(np.nan), arr_work)
        src_mask_work: np.ndarray | None = None
        if source_mask is not None:
            sm_raw = coerce_bool_mask(source_mask, name="source_mask")
            if sm_raw.ndim == 2 and sm_raw.shape == (n_fields, src_grid.size):
                src_mask_work = sm_raw.reshape((n_fields, src_grid.nlat, src_grid.nlon))
            else:
                src_mask_work = sm_raw.reshape((src_grid.nlat, src_grid.nlon))
        n_threads = budget.num_threads if budget is not None else None
        if normalized_method == "bilinear":
            out_arr = fe_interpolate(
                arr_work,
                source_grid=src_grid,
                target_grid=tgt_grid,
                src_mask=src_mask_work,
                missing_policy=resolved_missing_mode,
                axis=(-2, -1),
                chunk_size=chunk_size,
                num_threads=n_threads,
            )
        else:
            out_arr = knn_interpolate(
                arr_work,
                source_grid=src_grid,
                target_grid=tgt_grid,
                pick="nearest_lowest_index",
                weighting="nearest_neighbour",
                src_mask=src_mask_work,
                missing_policy=resolved_missing_mode,
                axis=(-2, -1),
                chunk_size=chunk_size,
                num_threads=n_threads,
            )
        out_typed = np.asarray(out_arr, dtype=val_dtype).reshape(
            (n_fields, *ill_tgt_shape)
        )
        if target_mask is not None:
            raw_tm = _align_target_mask_da(target_mask, tgt_grid)
            tmask = coerce_bool_mask(raw_tm, name="target_mask").reshape(
                (1, *ill_tgt_shape)
            )
            out_typed = np.where(tmask, out_typed, val_dtype.type(np.nan))
        return out_typed

    if src_grid.is_reduced:
        nloen_i32 = _native_pl_i32(src_grid)
        src_lats_rad = np.ascontiguousarray(
            np.deg2rad(_gaussian_latitudes_ecmwf_ro(src_grid.nlat)), dtype=np.float64
        )
        flip_lat = flip_lon = drop_seam = False
        lon0 = 0.0
        nsrc_n = src_grid.size
    else:
        if isinstance(src_grid, RegularLatLonGrid):
            src_lats_deg, src_lons_deg = _regular_latlon_axes_ro(src_grid)
        else:
            src_lats_deg = _gaussian_latitudes_ecmwf_ro(src_grid.nlat)
            src_lons_deg = _regular_longitudes_ro(src_grid.work_nlon)
        flip_lat, flip_lon, drop_seam, src_lats_rad, lon0, nloen_i32, nlat_n, nlon_n = (
            _prepare_regular_source_meta(src_lats_deg, src_lons_deg)
        )
        nsrc_n = nlat_n * nlon_n

    nextafter_lon = normalized_method in {"nearest", "average"}
    tgt_shape: tuple[int, ...]
    if tgt_grid.is_reduced:
        assert isinstance(tgt_grid, GaussianGrid)
        tgt_lats_deg = _packed_latitudes_ro(tgt_grid)
        tgt_lons_deg = _packed_longitudes_ro(tgt_grid)
        eff_tgt_lons = (
            np.mod(tgt_lons_deg - lon0, 360.0) if lon0 != 0.0 else tgt_lons_deg
        )
        if nextafter_lon:
            eff_tgt_lons = np.nextafter(eff_tgt_lons, np.inf)
        flat_tgt_lats_rad = np.ascontiguousarray(
            np.deg2rad(tgt_lats_deg), dtype=np.float64
        )
        flat_tgt_lons_rad = np.ascontiguousarray(
            np.deg2rad(eff_tgt_lons), dtype=np.float64
        )
        tgt_shape = (tgt_grid.size,)
    else:
        if isinstance(tgt_grid, RegularLatLonGrid):
            tlat_1d, tlon_1d = _regular_latlon_axes_ro(tgt_grid)
        else:
            tlat_1d = _gaussian_latitudes_ecmwf_ro(tgt_grid.nlat)
            tlon_1d = _regular_longitudes_ro(tgt_grid.work_nlon)
        eff_tlon_1d = np.mod(tlon_1d - lon0, 360.0) if lon0 != 0.0 else tlon_1d
        if nextafter_lon:
            eff_tlon_1d = np.nextafter(eff_tlon_1d, np.inf)
        flat_tgt_lats_rad = np.repeat(np.deg2rad(tlat_1d), tlon_1d.size)
        flat_tgt_lons_rad = np.tile(np.deg2rad(eff_tlon_1d), tlat_1d.size)
        tgt_shape = (tgt_grid.nlat, tgt_grid.work_nlon)

    flat_tgt_mask = None
    if target_mask is not None:
        raw_tm = _align_target_mask_da(target_mask, tgt_grid)
        tgt_mask_arr = coerce_bool_mask(raw_tm, name="target_mask").reshape(tgt_shape)
        flat_tgt_mask = tgt_mask_arr.reshape(-1)

    src_mask_arr = (
        None
        if source_mask is None
        else coerce_bool_mask(source_mask, name="source_mask")
    )
    per_field_mask = src_mask_arr is not None and src_mask_arr.ndim == 2
    flat_static_mask: np.ndarray | None = None
    if src_mask_arr is not None and not per_field_mask:
        if not src_grid.is_reduced and (flip_lat or flip_lon or drop_seam):
            flat_static_mask = _orient_regular_slab(
                src_mask_arr,
                (src_grid.nlat, src_grid.work_nlon),
                flip_lat,
                flip_lon,
                drop_seam,
                bool,
            ).reshape(-1)
        else:
            flat_static_mask = np.ascontiguousarray(src_mask_arr, dtype=bool).reshape(
                -1
            )

    eff_chunk_size = resolve_slab_chunk_size(
        n_fields,
        src_grid.size,
        val_dtype.itemsize,
        chunk_size=chunk_size,
        budget=budget,
        operator=_masked_regrid_cost_profile(
            src_grid.size, math.prod(tgt_shape), val_dtype.itemsize
        ),
    )
    slices = list(_chunk_slices(n_fields, eff_chunk_size))
    single_chunk = len(slices) == 1
    out_all: np.ndarray | None = (
        None if single_chunk else np.empty((n_fields,) + tgt_shape, dtype=val_dtype)
    )
    is_flat_input = (
        orient.is_identity
        and arr.ndim == 2
        and leading_shape == (n_fields,)
        and arr.shape[1] == src_grid.size
    )
    can_direct_flat = (
        orient.is_identity and arr.flags.c_contiguous and arr.dtype == val_dtype
    )
    arr_flat: np.ndarray | None = (
        arr.reshape((n_fields, src_grid.size)) if can_direct_flat else None
    )
    orient_scratch: np.ndarray | None = (
        None
        if (can_direct_flat or is_flat_input)
        else np.empty((eff_chunk_size, *expected_hshape), dtype=val_dtype)
    )
    with scoped_threads(budget.num_threads if budget is not None else None):
        for start, stop in slices:
            slab_n = stop - start
            block_mask: np.ndarray | None
            if arr_flat is not None:
                chunk_view = arr_flat[start:stop]
            elif is_flat_input:
                chunk_view = np.ascontiguousarray(arr[start:stop], dtype=val_dtype)
            else:
                assert orient_scratch is not None
                chunk_view = orient.extract_slab_into(
                    arr,
                    start,
                    stop,
                    lead_shape=leading_shape,
                    out=orient_scratch[:slab_n],
                ).reshape((slab_n, src_grid.size))
            if not src_grid.is_reduced and (flip_lat or flip_lon or drop_seam):
                bshape = (slab_n, src_grid.nlat, src_grid.work_nlon)
                block_in = _orient_regular_slab(
                    chunk_view, bshape, flip_lat, flip_lon, drop_seam, val_dtype
                ).reshape((slab_n, nsrc_n))
                if per_field_mask:
                    assert src_mask_arr is not None
                    block_mask = _orient_regular_slab(
                        src_mask_arr[start:stop],
                        bshape,
                        flip_lat,
                        flip_lon,
                        drop_seam,
                        bool,
                    ).reshape((slab_n, nsrc_n))
                else:
                    block_mask = flat_static_mask
            else:
                block_in = (
                    chunk_view
                    if (chunk_view.dtype == val_dtype and chunk_view.flags.c_contiguous)
                    else np.ascontiguousarray(chunk_view, dtype=val_dtype)
                )
                if per_field_mask:
                    assert src_mask_arr is not None
                    block_mask = np.ascontiguousarray(
                        src_mask_arr[start:stop], dtype=bool
                    )
                else:
                    block_mask = flat_static_mask

            chunk_out = _horizontal_masked_regular_kernel_batch_prepared(
                block_in,
                nloen_i32,
                src_lats_rad,
                flat_tgt_lats_rad,
                flat_tgt_lons_rad,
                tgt_shape,
                normalized_method=normalized_method,
                monotonic=monotonic,
                kslwide=kslwide,
                flat_src_mask=block_mask,
                flat_tgt_mask=flat_tgt_mask,
                missing_value=missing_value,
                fallback_radius=int(fallback_radius),
                fill_value=float("nan"),
                missing_mode=resolved_missing_mode,
            )
            if single_chunk:
                return chunk_out
            assert out_all is not None
            out_all[start:stop] = chunk_out

    assert out_all is not None
    return out_all


def _output_attrs(
    attrs,
    source_grid: GaussianGrid | RegularLatLonGrid,
    target_grid: GaussianGrid | RegularLatLonGrid,
    *,
    keep_attrs: bool,
    method: str,
    chunk_size: int | Literal["auto"] | None,
) -> dict:
    out = dict(attrs) if keep_attrs else {}
    if isinstance(source_grid, GaussianGrid):
        out = preserve_source_grid_attrs(out, source_grid)
    out = update_target_grid_attrs(out, target_grid)
    out["fullpos_regrid_method"] = method
    out = append_history(
        out,
        format_regrid_history(
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            chunk_size=chunk_size,
        ),
    )
    return out


def _validate_surface_da_dims_and_coords(
    ref_da: Any,
    val: Any,
    *,
    label: str,
) -> None:
    v_dims = tuple(str(d) for d in val.dims)
    for dim in v_dims:
        if int(val.sizes[dim]) != int(ref_da.sizes[dim]):
            raise ValueError(
                f"{label} dim {dim!r} size {int(val.sizes[dim])} does not match "
                f"reference size {int(ref_da.sizes[dim])}"
            )
    if v_dims:
        _validate_shared_dataarray_coords(
            ref_da,
            val,
            shared_dims=set(v_dims),
            label=label,
        )


def _resolve_known_broadcast_shape(arrays: Sequence[Any]) -> tuple[int, ...] | None:
    active = [a for a in arrays if a is not None]
    if any(isinstance(s, float) and math.isnan(s) for a in active for s in a.shape):
        return None
    return np.broadcast_shapes(*(a.shape for a in active))


def _align_da_to_ref_raw(
    val: Any,
    ref_dims: tuple[str, ...] | None = None,
    *,
    ref_da: Any = None,
) -> Any:
    if val is None:
        return None
    if is_dataarray(val):
        if ref_dims is not None:
            v_dims = tuple(str(d) for d in val.dims)
            if not set(v_dims).issubset(ref_dims):
                raise ValueError(
                    f"DataArray dims {v_dims} are not compatible with reference dims {ref_dims}"
                )
            if ref_da is not None and val is not ref_da:
                _validate_surface_da_dims_and_coords(
                    ref_da, val, label="reference and input"
                )
            present = tuple(d for d in ref_dims if d in v_dims)
            if v_dims != present:
                val = val.transpose(*present)
            raw = val.data if is_dask_xarray(val) else np.asarray(val.values)
            if len(present) < len(ref_dims):
                idx = tuple(slice(None) if d in v_dims else None for d in ref_dims)
                return raw[idx]
            return raw
        return val.data if is_dask_xarray(val) else np.asarray(val.values)
    return val if is_dask_array(val) else np.asarray(val)


def _as_raw(val: Any) -> Any:
    return _align_da_to_ref_raw(val, None)


def _wrap_like(arr: Any, template, name: str | None = None, *, keep_attrs: bool = True):
    if is_dataarray(template):
        xr = import_xarray()
        return xr.DataArray(
            arr,
            dims=template.dims,
            coords=template.coords,
            name=name or template.name,
            attrs=dict(template.attrs) if keep_attrs else {},
        )
    return arr


def _wrap_surface_output(
    arr: Any,
    orig_template: Any,
    *,
    ref_da: Any | None,
    ref_dims: tuple[str, ...] | None,
    broadcast_shape: tuple[Any, ...],
    name: str,
    keep_attrs: bool = True,
) -> Any:
    if not is_dataarray(orig_template):
        return arr
    if ref_dims is not None and _shapes_compatible(
        tuple(orig_template.shape), broadcast_shape
    ):
        orig_dims = tuple(str(d) for d in orig_template.dims)
        if orig_dims != ref_dims:
            aligned_tmpl = orig_template.transpose(*ref_dims)
            return _wrap_like(
                arr, aligned_tmpl, name=name, keep_attrs=keep_attrs
            ).transpose(*orig_dims)
        return _wrap_like(arr, orig_template, name=name, keep_attrs=keep_attrs)
    if ref_da is not None and _shapes_compatible(tuple(ref_da.shape), broadcast_shape):
        xr = import_xarray()
        return xr.DataArray(
            arr,
            dims=ref_da.dims,
            coords=ref_da.coords,
            name=name,
            attrs=dict(orig_template.attrs) if keep_attrs else {},
        )
    return arr


def _surface_pointwise_slab_run(
    arr: np.ndarray,
    *,
    op_name: str,
    scratch_mult: int,
    fn: Callable[[np.ndarray], np.ndarray],
    chunk_size: int | Literal["auto"] | None,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | None = None,
) -> np.ndarray:
    _validate_chunk_size_arg(chunk_size, 1)
    eff_policy = coerce_planner_policy(policy)
    if arr.ndim < 2 or arr.shape[0] <= 1:
        with scoped_threads(budget.num_threads if budget is not None else None):
            return fn(arr)
    n_units = int(arr.shape[0])
    cols = max(1, math.prod(arr.shape[1:]))
    op = OperatorCostProfile(
        name=op_name,
        fixed_table_bytes=0,
        scratch_bytes_per_unit=cols * arr.dtype.itemsize * max(1, scratch_mult),
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )
    slab_k = resolve_slab_chunk_size(
        n_units,
        cols,
        arr.dtype.itemsize,
        chunk_size=chunk_size,
        budget=budget,
        policy=eff_policy,
        operator=op,
    )
    with scoped_threads(budget.num_threads if budget is not None else None):
        if slab_k >= n_units:
            return fn(arr)
        out: np.ndarray | None = None
        for start, stop in _chunk_slices(n_units, slab_k):
            part = fn(arr[start:stop])
            if out is None:
                out = np.empty((n_units,) + part.shape[1:], dtype=part.dtype)
            out[start:stop] = part
        assert out is not None
        return out


def _lazy_map_aligned_arrays(
    arrays: list[Any],
    fn: Callable[..., np.ndarray],
    *,
    out_dtype: np.dtype[Any],
    target_chunks: Any = None,
    broadcast_shape: tuple[int, ...] | None = None,
    out_keys_len: int | None = None,
    num_threads: int | None = None,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
) -> Any:
    import dask.array as dask_da

    eff_shape = (
        _resolve_known_broadcast_shape(arrays)
        if broadcast_shape is None
        else broadcast_shape
    )
    if eff_shape is None:
        dask_items = [a for a in arrays if is_dask_array(a)]
        d_primary = max(dask_items, key=lambda x: x.ndim)
        eff_chunks = d_primary.chunks
        dask_slots: list[Any] = []
        slot_plan: list[tuple[bool, Any]] = []
        for a in arrays:
            if is_dask_array(a) and a.ndim == d_primary.ndim:
                rechunk_axes = {
                    i: eff_chunks[i]
                    for i in range(d_primary.ndim)
                    if a.chunks[i] != eff_chunks[i]
                    and not any(
                        isinstance(sz, float) and math.isnan(sz) for sz in eff_chunks[i]
                    )
                }
                slot_idx = len(dask_slots)
                dask_slots.append(a.rechunk(rechunk_axes) if rechunk_axes else a)
                slot_plan.append((True, slot_idx))
            elif not is_dask_array(a) and a.ndim <= d_primary.ndim:
                if a.ndim > 0:
                    offset = d_primary.ndim - a.ndim
                    for j in range(a.ndim):
                        if int(a.shape[j]) == 1:
                            continue
                        dim_chunks = eff_chunks[offset + j]
                        if any(
                            isinstance(sz, float) and math.isnan(sz)
                            for sz in dim_chunks
                        ) or sum(int(sz) for sz in dim_chunks) != int(a.shape[j]):
                            raise ValueError(
                                f"cannot align array of shape {a.shape!r} against unknown Dask chunks {eff_chunks!r}"
                            )
                slot_plan.append((False, a))
            else:
                raise ValueError(
                    f"cannot align array of shape {a.shape!r} against unknown Dask chunks {eff_chunks!r}"
                )

        def _unk_blk(*blocks: np.ndarray, block_info: Any = None) -> np.ndarray:
            blk_shape = np.asarray(blocks[0]).shape
            out_info = block_info[None] if isinstance(block_info, dict) else {}
            chunk_loc = out_info.get("chunk-location", (0,) * d_primary.ndim)
            full_blocks: list[np.ndarray] = []
            for is_slot, ref in slot_plan:
                if is_slot:
                    full_blocks.append(blocks[ref])
                else:
                    arr_e = np.asarray(ref)
                    if arr_e.ndim == 0:
                        full_blocks.append(np.broadcast_to(arr_e, blk_shape))
                    else:
                        offset = d_primary.ndim - arr_e.ndim
                        slices: list[slice] = []
                        for j in range(arr_e.ndim):
                            if int(arr_e.shape[j]) == 1:
                                slices.append(slice(None))
                            else:
                                start = sum(
                                    int(sz)
                                    for sz in eff_chunks[offset + j][
                                        : int(chunk_loc[offset + j])
                                    ]
                                )
                                slices.append(
                                    slice(start, start + int(blk_shape[offset + j]))
                                )
                        full_blocks.append(
                            np.broadcast_to(arr_e[tuple(slices)], blk_shape)
                        )
            return fn(*full_blocks)

        if out_keys_len is not None:
            return map_blocks_with_context(
                _unk_blk,
                *dask_slots,
                context_num_threads=num_threads,
                context_budget=budget,
                context_policy=policy,
                dtype=out_dtype,
                chunks=((out_keys_len,), *eff_chunks),
                new_axis=0,
            )
        return map_blocks_with_context(
            _unk_blk,
            *dask_slots,
            context_num_threads=num_threads,
            context_budget=budget,
            context_policy=policy,
            dtype=out_dtype,
            chunks=eff_chunks,
        )
    dask_items = [a for a in arrays if is_dask_array(a)]
    d_primary = max(dask_items, key=lambda x: x.ndim)
    raw_chunks = d_primary.chunks if target_chunks is None else target_chunks
    if len(raw_chunks) < len(eff_shape):
        n_pad = len(eff_shape) - len(raw_chunks)
        raw_chunks = tuple((int(s),) for s in eff_shape[:n_pad]) + tuple(raw_chunks)
    eff_chunks = tuple(
        (int(eff_shape[i]),) if (sum(c) == 1 and eff_shape[i] != 1) else tuple(c)
        for i, c in enumerate(raw_chunks)
    )
    has_nan_chunks = any(
        isinstance(sz, float) and math.isnan(sz) for dim_c in eff_chunks for sz in dim_c
    )
    aligned = []
    for a in arrays:
        if is_dask_array(a):
            da_item = a
        elif a.shape == eff_shape and not has_nan_chunks:
            da_item = dask_da.from_array(a, chunks=eff_chunks)
        else:
            da_item = dask_da.from_array(a, chunks="auto" if a.ndim == 0 else a.shape)
        if da_item.shape != eff_shape:
            da_item = dask_da.broadcast_to(da_item, eff_shape)
        if not has_nan_chunks and da_item.chunks != eff_chunks:
            da_item = da_item.rechunk(eff_chunks)
        aligned.append(da_item)
    if out_keys_len is not None:
        return map_blocks_with_context(
            fn,
            *aligned,
            context_num_threads=num_threads,
            context_budget=budget,
            context_policy=policy,
            dtype=out_dtype,
            chunks=((out_keys_len,), *eff_chunks),
            new_axis=0,
        )
    return map_blocks_with_context(
        fn,
        *aligned,
        context_num_threads=num_threads,
        context_budget=budget,
        context_policy=policy,
        dtype=out_dtype,
        chunks=eff_chunks,
    )


def _run_dict_slabbed(
    inputs: list[Any],
    *,
    lead_shape: tuple[int, ...],
    itemsize: int,
    op_name: str,
    scratch_mult: int,
    kernel_fn: Callable[[list[Any]], dict[str, np.ndarray]],
    chunk_size: int | Literal["auto"] | None,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | None = None,
    num_threads: int | None = None,
) -> dict[str, np.ndarray]:
    _validate_chunk_size_arg(chunk_size, 1)
    eff_policy = coerce_planner_policy(policy)

    def _bcast_slice(start: int | None = None, stop: int | None = None) -> list[Any]:
        res: list[Any] = []
        for a in inputs:
            if a is None:
                res.append(None)
            elif start is not None and stop is not None and a.shape == lead_shape:
                res.append(a[start:stop])
            else:
                b = a if a.shape == lead_shape else np.broadcast_to(a, lead_shape)
                res.append(
                    b[start:stop] if (start is not None and stop is not None) else b
                )
        return res

    eff_threads = (
        num_threads
        if num_threads is not None
        else (budget.num_threads if budget is not None else None)
    )
    with scoped_threads(eff_threads):
        if len(lead_shape) >= 2 and lead_shape[0] > 1:
            n_units = int(lead_shape[0])
            cols = max(1, math.prod(lead_shape[1:]))
            op = OperatorCostProfile(
                name=op_name,
                fixed_table_bytes=0,
                scratch_bytes_per_unit=cols * max(1, itemsize) * max(1, scratch_mult),
                output_state_bytes=0,
                optimal_min_batch=16,
                optimal_max_batch=64,
                batch_axis_kind="level",
            )
            slab_k = resolve_slab_chunk_size(
                n_units,
                cols,
                max(1, itemsize),
                chunk_size=chunk_size,
                budget=budget,
                policy=eff_policy,
                operator=op,
            )
            if slab_k < n_units:
                raw_out: dict[str, np.ndarray] = {}
                for start, stop in _chunk_slices(n_units, slab_k):
                    part = kernel_fn(_bcast_slice(start, stop))
                    for k, arr_p in part.items():
                        if k not in raw_out:
                            raw_out[k] = np.empty(
                                (n_units,) + arr_p.shape[1:], dtype=arr_p.dtype
                            )
                        raw_out[k][start:stop] = arr_p
                return raw_out
        return kernel_fn(_bcast_slice())


def correct_surface_orography(
    source_orography,
    target_orography,
    *,
    sp=None,
    t2m=None,
    ts=None,
    q2m=None,
    rh2m=None,
    lapse_rate: float = -0.0065,
    orography_is_geopotential: bool = True,
    water_only: bool = False,
    clip_humidity: bool = True,
    rh_percent: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    constants: ThermodynamicConstantsLike = None,
    surface_constants: SurfaceLayerConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    keep_attrs: bool = True,
    num_threads: int | None = None,
):
    """Apply OpenIFS CY49R1 surface/screen-level orography-difference corrections.

    Adjusts any supplied combination of ``sp`` (hydrostatic surface pressure),
    ``t2m`` / ``ts`` (lapse-rate adjustment ``RDTDZ1 * delta_z``), and ``q2m`` / ``rh2m``
    (RH-preserving moisture adjustment under ``FOEEWM`` saturation cap).

    Accepts NumPy arrays or xarray DataArrays (returns matching array/DataArray entries
    in a ``dict``; exact identity when ``target_orography == source_orography``).
    """
    from .interpolation.kernels import correct_surface_orography_kernel

    resolved_tc, resolved_sc, resolved_mc, hist_entry = (
        _resolve_surface_physics_constants(
            constants,
            surface_constants,
            moist_constants,
            "correct_surface_orography",
        )
    )

    _validate_chunk_size_arg(chunk_size, 1)
    eff_threads = (
        num_threads
        if num_threads is not None
        else (budget.num_threads if budget is not None else None)
    )
    opt_inputs = {"sp": sp, "t2m": t2m, "ts": ts, "q2m": q2m, "rh2m": rh2m}
    active_keys = [k for k, v in opt_inputs.items() if v is not None]
    if not active_keys:
        with scoped_threads(eff_threads):
            return {}

    da_candidates = [
        v
        for v in (
            *(opt_inputs[k] for k in active_keys),
            source_orography,
            target_orography,
        )
        if is_dataarray(v)
    ]
    ref_da = max(da_candidates, key=lambda x: x.ndim) if da_candidates else None
    ref_dims = tuple(str(d) for d in ref_da.dims) if ref_da is not None else None

    src_o = _align_da_to_ref_raw(source_orography, ref_dims, ref_da=ref_da)
    tgt_o = _align_da_to_ref_raw(target_orography, ref_dims, ref_da=ref_da)
    opt_raw = {
        k: _align_da_to_ref_raw(opt_inputs[k], ref_dims, ref_da=ref_da)
        for k in active_keys
    }
    templates = opt_inputs
    broadcast_shape = _resolve_known_broadcast_shape(
        [src_o, tgt_o, *(opt_raw[k] for k in active_keys)]
    )

    if (
        is_dask_array(src_o)
        or is_dask_array(tgt_o)
        or any(is_dask_array(opt_raw[k]) for k in active_keys)
    ):
        first_active = opt_raw[active_keys[0]]

        def _blk_stack(
            b_so: np.ndarray, b_to: np.ndarray, *b_opts: np.ndarray
        ) -> np.ndarray:
            kw: dict[str, Any] = {k: b_opts[i] for i, k in enumerate(active_keys)}
            with scoped_threads(eff_threads):
                res = correct_surface_orography_kernel(
                    b_so,
                    b_to,
                    lapse_rate=lapse_rate,
                    orography_is_geopotential=orography_is_geopotential,
                    water_only=water_only,
                    clip_humidity=clip_humidity,
                    rh_percent=rh_percent,
                    constants=resolved_tc,
                    surface_constants=resolved_sc,
                    moist_constants=resolved_mc,
                    **kw,
                )
            return np.stack([res[k] for k in active_keys], axis=0)

        sample_dtype = (
            np.dtype(np.float32)
            if np.dtype(first_active.dtype) == np.float32
            else np.dtype(np.float64)
        )
        stacked = _lazy_map_aligned_arrays(
            [src_o, tgt_o, *(opt_raw[k] for k in active_keys)],
            _blk_stack,
            out_dtype=sample_dtype,
            broadcast_shape=broadcast_shape,
            out_keys_len=len(active_keys),
        )
        out_shape: tuple[Any, ...] = tuple(stacked.shape[1:])
        return {
            k: _attach_history_if_da(
                _wrap_surface_output(
                    stacked[i],
                    templates.get(k),
                    ref_da=ref_da,
                    ref_dims=ref_dims,
                    broadcast_shape=out_shape,
                    name=k,
                    keep_attrs=keep_attrs,
                ),
                hist_entry,
                keep_attrs=keep_attrs,
            )
            for i, k in enumerate(active_keys)
        }

    assert broadcast_shape is not None

    def _run_orog(s_in: list[Any]) -> dict[str, np.ndarray]:
        kw_s = {k: s_in[2 + i] for i, k in enumerate(active_keys)}
        return correct_surface_orography_kernel(
            s_in[0],
            s_in[1],
            lapse_rate=lapse_rate,
            orography_is_geopotential=orography_is_geopotential,
            water_only=water_only,
            clip_humidity=clip_humidity,
            rh_percent=rh_percent,
            constants=resolved_tc,
            surface_constants=resolved_sc,
            moist_constants=resolved_mc,
            **kw_s,
        )

    raw = _run_dict_slabbed(
        [src_o, tgt_o, *(opt_raw[k] for k in active_keys)],
        lead_shape=broadcast_shape,
        itemsize=8,
        op_name="correct_surface_orography",
        scratch_mult=max(2, len(active_keys)),
        kernel_fn=_run_orog,
        chunk_size=chunk_size,
        budget=budget,
        policy=policy,
        num_threads=num_threads,
    )
    return {
        k: _attach_history_if_da(
            _wrap_surface_output(
                v,
                templates.get(k),
                ref_da=ref_da,
                ref_dims=ref_dims,
                broadcast_shape=broadcast_shape,
                name=k,
                keep_attrs=keep_attrs,
            ),
            hist_entry,
            keep_attrs=keep_attrs,
        )
        for k, v in raw.items()
    }


def clip_physical_fields(
    fields,
    field_kind: str | None = None,
    *,
    lsm=None,
    surface_temperature=None,
    min_val: float | None = None,
    max_val: float | None = None,
    sea_val: float | None = None,
    threshold: float | None = None,
    field_kinds: dict[str, str] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    keep_attrs: bool = True,
    num_threads: int | None = None,
):
    """Apply authentic OpenIFS CY49R1 physical bounds & land/sea consistency clipping.

    Supports:
    - Single NumPy array or ``xarray.DataArray`` with ``field_kind`` (e.g. ``"q"``,
      ``"rh"``, ``"cloud_fraction"``, ``"snow"``, ``"albedo"``, ``"soil_moisture"``,
      ``"lsm"``, ``"tke"``, ``"custom"``);
    - Mapping ``dict[str, array]`` or ``xarray.Dataset`` where each variable name (or
      explicit ``field_kinds[name]``) selects its physical clipping rule.
    """
    from .interpolation.kernels import clip_physical_field_kernel

    _validate_chunk_size_arg(chunk_size, 1)
    eff_threads = (
        num_threads
        if num_threads is not None
        else (budget.num_threads if budget is not None else None)
    )

    def _clip_one(val: Any, kind: str, template: Any) -> Any:
        ref_da = val if is_dataarray(val) else None
        ref_dims = tuple(str(d) for d in ref_da.dims) if ref_da is not None else None
        raw = _align_da_to_ref_raw(val, ref_dims, ref_da=ref_da)
        lsm_arr = _align_da_to_ref_raw(lsm, ref_dims, ref_da=ref_da)
        ts_arr = _align_da_to_ref_raw(surface_temperature, ref_dims, ref_da=ref_da)
        broadcast_shape = _resolve_known_broadcast_shape((raw, lsm_arr, ts_arr))
        if (
            ref_da is not None
            and broadcast_shape is not None
            and broadcast_shape != raw.shape
        ):
            raise ValueError(
                f"auxiliary inputs broadcast shape {broadcast_shape!r} exceeds DataArray shape {raw.shape!r}"
            )
        if is_dask_array(raw) or is_dask_array(lsm_arr) or is_dask_array(ts_arr):
            arrays: list[Any] = [raw]
            has_lsm = lsm_arr is not None
            has_ts = ts_arr is not None
            if has_lsm:
                arrays.append(lsm_arr)
            if has_ts:
                arrays.append(ts_arr)

            def _blk(b_val: np.ndarray, *aux: np.ndarray) -> np.ndarray:
                idx = 0
                b_lsm = aux[idx] if has_lsm else None
                if has_lsm:
                    idx += 1
                b_ts = aux[idx] if has_ts else None
                with scoped_threads(eff_threads):
                    return clip_physical_field_kernel(
                        b_val,
                        kind,
                        lsm=b_lsm,
                        surface_temperature=b_ts,
                        min_val=min_val,
                        max_val=max_val,
                        sea_val=sea_val,
                        threshold=threshold,
                    )

            out_dtype = (
                np.dtype(np.float32)
                if np.dtype(raw.dtype) == np.float32
                else np.dtype(np.float64)
            )
            out_d = _lazy_map_aligned_arrays(
                arrays,
                _blk,
                out_dtype=out_dtype,
                broadcast_shape=broadcast_shape,
            )
            return _wrap_like(out_d, template, keep_attrs=keep_attrs)

        assert broadcast_shape is not None
        active_eager = [a for a in (raw, lsm_arr, ts_arr) if a is not None]
        work_dtype = (
            np.dtype(np.float32)
            if np.dtype(raw.dtype) == np.float32
            else np.dtype(np.float64)
        )
        nfield = int(broadcast_shape[0]) if len(broadcast_shape) >= 2 else 1
        if all(
            a.shape == broadcast_shape for a in active_eager
        ) and can_monolithic_auto_slab(
            *active_eager,
            nfield=nfield,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            work_mult=2,
            budget=budget,
            policy=policy,
        ):
            with scoped_threads(eff_threads):
                clipped = clip_physical_field_kernel(
                    raw,
                    kind,
                    lsm=lsm_arr,
                    surface_temperature=ts_arr,
                    min_val=min_val,
                    max_val=max_val,
                    sea_val=sea_val,
                    threshold=threshold,
                )
        else:

            def _run_clip(s_in: list[Any]) -> dict[str, np.ndarray]:
                return {
                    "clipped": clip_physical_field_kernel(
                        s_in[0],
                        kind,
                        lsm=s_in[1],
                        surface_temperature=s_in[2],
                        min_val=min_val,
                        max_val=max_val,
                        sea_val=sea_val,
                        threshold=threshold,
                    )
                }

            clipped = _run_dict_slabbed(
                [raw, lsm_arr, ts_arr],
                lead_shape=broadcast_shape,
                itemsize=raw.dtype.itemsize,
                op_name="clip_physical_fields",
                scratch_mult=2,
                kernel_fn=_run_clip,
                chunk_size=chunk_size,
                budget=budget,
                policy=policy,
                num_threads=num_threads,
            )["clipped"]
        return _wrap_like(clipped, template, keep_attrs=keep_attrs)

    if is_dataset(fields):
        return dispatch_dataset_variables(
            fields,
            transform_var=lambda name, da: _clip_one(
                da, (field_kinds or {}).get(name, field_kind or name), da
            ),
            skip_non_horizontal=False,
            keep_attrs=keep_attrs,
        )

    if isinstance(fields, dict):
        return {
            name: _clip_one(
                val, (field_kinds or {}).get(str(name), field_kind or str(name)), val
            )
            for name, val in fields.items()
        }

    if field_kind is None:
        if is_dataarray(fields) and fields.name:
            field_kind = str(fields.name)
        else:
            raise ValueError("field_kind is required when clipping a single array")
    return _clip_one(fields, field_kind, fields)


_ACHMT_VAR_ATTRS: dict[str, dict[str, str]] = {
    "t2m": {
        "units": "K",
        "standard_name": "air_temperature",
        "long_name": "2 metre temperature",
    },
    "q2m": {
        "units": "kg kg-1",
        "standard_name": "specific_humidity",
        "long_name": "2 metre specific humidity",
    },
    "rh2m": {
        "units": "1",
        "standard_name": "relative_humidity",
        "long_name": "2 metre relative humidity",
    },
    "u10m": {
        "units": "m s-1",
        "standard_name": "eastward_wind",
        "long_name": "10 metre U wind component",
    },
    "v10m": {
        "units": "m s-1",
        "standard_name": "northward_wind",
        "long_name": "10 metre V wind component",
    },
    "wind_speed_10m": {
        "units": "m s-1",
        "standard_name": "wind_speed",
        "long_name": "10 metre wind speed",
    },
}


def diagnose_surface_achmt(
    t_low,
    q_low,
    u_low,
    v_low,
    ts,
    qs,
    z0m,
    z0h,
    *,
    z_low=None,
    p_surf=None,
    screen_height_t: float = 2.0,
    screen_height_u: float = 10.0,
    default_z_low: float = 10.0,
    default_p_surf: float = 101325.0,
    water_only: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    constants: ThermodynamicConstantsLike = None,
    surface_constants: SurfaceLayerConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    keep_attrs: bool = True,
    num_threads: int | None = None,
):
    """Diagnose screen-level 2 m (``t2m``, ``q2m``, ``rh2m``) and 10 m (``u10m``, ``v10m``,
    ``wind_speed_10m``) fields via OpenIFS ``FPACHMT`` Monin–Obukhov surface-layer similarity.

    Accepts NumPy arrays or xarray DataArrays (returning a ``dict`` of arrays or an
    ``xarray.Dataset`` when ``t_low`` is an ``xarray.DataArray``).
    """
    from .interpolation.kernels import diagnose_surface_achmt_kernel

    resolved_tc, resolved_sc, resolved_mc, hist_entry = (
        _resolve_surface_physics_constants(
            constants,
            surface_constants,
            moist_constants,
            "diagnose_surface_achmt",
        )
    )

    _validate_chunk_size_arg(chunk_size, 1)
    da_candidates = [
        x
        for x in (t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf)
        if is_dataarray(x)
    ]
    ref_da = max(da_candidates, key=lambda x: x.ndim) if da_candidates else None
    ref_dims = tuple(str(d) for d in ref_da.dims) if ref_da is not None else None
    inputs = [
        _align_da_to_ref_raw(x, ref_dims, ref_da=ref_da)
        for x in (t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf)
    ]
    out_names = ("t2m", "q2m", "rh2m", "u10m", "v10m", "wind_speed_10m")
    broadcast_shape = _resolve_known_broadcast_shape(inputs)

    if any(is_dask_array(a) for a in inputs if a is not None):
        active_pos = [i for i, a in enumerate(inputs) if a is not None]

        def _blk_achmt(*blocks: np.ndarray) -> np.ndarray:
            full: list[np.ndarray | None] = [None] * 10
            for idx, b in zip(active_pos, blocks, strict=False):
                full[idx] = b
            res = diagnose_surface_achmt_kernel(
                full[0],
                full[1],
                full[2],
                full[3],
                full[4],
                full[5],
                full[6],
                full[7],
                z_low=full[8],
                p_surf=full[9],
                screen_height_t=screen_height_t,
                screen_height_u=screen_height_u,
                default_z_low=default_z_low,
                default_p_surf=default_p_surf,
                water_only=water_only,
                constants=resolved_tc,
                surface_constants=resolved_sc,
                moist_constants=resolved_mc,
            )
            return np.stack([res[k] for k in out_names], axis=0)

        out_dtype = (
            np.dtype(np.float32)
            if np.dtype(inputs[0].dtype) == np.float32
            else np.dtype(np.float64)
        )
        stacked = _lazy_map_aligned_arrays(
            [inputs[i] for i in active_pos],
            _blk_achmt,
            out_dtype=out_dtype,
            broadcast_shape=broadcast_shape,
            out_keys_len=len(out_names),
            num_threads=num_threads,
            budget=budget,
            policy=policy,
        )
        raw = {k: stacked[i] for i, k in enumerate(out_names)}
        out_shape: tuple[Any, ...] = tuple(stacked.shape[1:])
    else:
        assert broadcast_shape is not None
        t_arr = inputs[0]

        def _run_achmt(s_in: list[Any]) -> dict[str, np.ndarray]:
            return diagnose_surface_achmt_kernel(
                s_in[0],
                s_in[1],
                s_in[2],
                s_in[3],
                s_in[4],
                s_in[5],
                s_in[6],
                s_in[7],
                z_low=s_in[8],
                p_surf=s_in[9],
                screen_height_t=screen_height_t,
                screen_height_u=screen_height_u,
                default_z_low=default_z_low,
                default_p_surf=default_p_surf,
                water_only=water_only,
                constants=resolved_tc,
                surface_constants=resolved_sc,
                moist_constants=resolved_mc,
            )

        raw = _run_dict_slabbed(
            inputs,
            lead_shape=broadcast_shape,
            itemsize=t_arr.dtype.itemsize,
            op_name="diagnose_surface_achmt",
            scratch_mult=14,
            kernel_fn=_run_achmt,
            chunk_size=chunk_size,
            budget=budget,
            policy=policy,
            num_threads=num_threads,
        )
        out_shape = broadcast_shape

    if (
        is_dataarray(t_low)
        and ref_da is not None
        and _shapes_compatible(tuple(ref_da.shape), out_shape)
    ):
        effective_hist = hist_entry or "fullpos diagnose_surface_achmt"
        da_map = {
            name: wrap_xarray_dataarray(
                arr,
                template=ref_da,
                keep_attrs=keep_attrs,
                attrs=_ACHMT_VAR_ATTRS[name],
                name=name,
                history_entry=effective_hist,
                drop_attrs=_VAR_IDENTITY_GRIB_ATTRS,
            )
            for name, arr in raw.items()
        }
        if any(isinstance(s, float) and math.isnan(s) for s in out_shape):
            return da_map
        return wrap_xarray_dataset(
            da_map,
            base_attrs=ref_da.attrs,
            keep_attrs=keep_attrs,
            history_entry=effective_hist,
            drop_attrs=_DERIVED_VAR_ATTRS,
        )
    return raw


def _call_modify_precip(
    ectrans_mod: Any, arr: np.ndarray, pl_arr: np.ndarray | None
) -> np.ndarray:
    return np.asarray(
        ectrans_mod.modify_precipitation_field(arr, source_pl=pl_arr)
        if pl_arr is not None
        else ectrans_mod.modify_precipitation_field(arr)
    )


def _resolve_precip_pl(
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
    source_pl: Any,
    values_da: Any = None,
) -> np.ndarray | None:
    if source_pl is not None:
        return np.asarray(source_pl, dtype=np.int32).reshape(-1)
    grid: GaussianGrid | RegularLatLonGrid | None = None
    if source_grid is not None:
        grid = _ensure_surface_grid(source_grid)
    elif values_da is not None:
        from .metadata import infer_source_grid

        try:
            inferred = infer_source_grid(values_da)
            if isinstance(inferred, (GaussianGrid, RegularLatLonGrid)):
                grid = inferred
            elif isinstance(inferred, str):
                grid = _ensure_surface_grid(inferred)
        except ValueError:
            grid = None
    if isinstance(grid, GaussianGrid) and grid.is_reduced and grid.pl is not None:
        return np.asarray(grid.pl, dtype=np.int32)
    return None


def _run_modify_precip_slabbed(
    arr: np.ndarray,
    *,
    tail_shape: tuple[int, ...],
    lead_shape: tuple[int, ...],
    pl_arr: np.ndarray | None,
    chunk_size: int | Literal["auto"] | None,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | None = None,
    num_threads: int | None = None,
) -> np.ndarray:
    from . import _ectrans

    _validate_chunk_size_arg(chunk_size, 1)
    eff_policy = coerce_planner_policy(policy)
    eff_threads = (
        num_threads
        if num_threads is not None
        else (budget.num_threads if budget is not None else None)
    )
    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    arr_c = (
        arr
        if (arr.dtype == work_dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=work_dtype)
    )
    if not lead_shape:
        with scoped_threads(eff_threads):
            res = _call_modify_precip(_ectrans, arr_c.reshape(tail_shape), pl_arr)
        return res.reshape(tail_shape)

    n_fields = math.prod(lead_shape)
    if n_fields == 0:
        return np.empty(lead_shape + tail_shape, dtype=work_dtype)
    flat = arr_c.reshape((n_fields, *tail_shape))
    cols = max(1, math.prod(tail_shape))
    op = OperatorCostProfile(
        name="modify_precipitation_field",
        fixed_table_bytes=0,
        scratch_bytes_per_unit=cols * work_dtype.itemsize * 2,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )
    slab_k = resolve_slab_chunk_size(
        n_fields,
        cols,
        work_dtype.itemsize,
        chunk_size=chunk_size,
        budget=budget,
        policy=eff_policy,
        operator=op,
    )
    with scoped_threads(eff_threads):
        if slab_k >= n_fields:
            return _call_modify_precip(_ectrans, flat, pl_arr).reshape(
                lead_shape + tail_shape
            )
        out = np.empty((n_fields, *tail_shape), dtype=work_dtype)
        for start, stop in _chunk_slices(n_fields, slab_k):
            out[start:stop] = _call_modify_precip(_ectrans, flat[start:stop], pl_arr)
        return out.reshape(lead_shape + tail_shape)


def _lazy_modify_precip(
    darr: Any,
    *,
    tail_ndim: int,
    tail_shape: tuple[int, ...],
    lead_shape: tuple[int, ...],
    pl_arr: np.ndarray | None,
    chunk_size: int | Literal["auto"] | None,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | None = None,
    num_threads: int | None = None,
) -> Any:

    _validate_chunk_size_arg(chunk_size, 1)
    rechunk_spec = {darr.ndim - tail_ndim + i: -1 for i in range(tail_ndim)}
    d_ready = darr.rechunk(rechunk_spec)
    work_dtype = (
        np.dtype(np.float32)
        if np.dtype(d_ready.dtype) == np.float32
        else np.dtype(np.float64)
    )

    def _blk(block: np.ndarray) -> np.ndarray:
        b_lead = block.shape[: len(lead_shape)]
        return _run_modify_precip_slabbed(
            block,
            tail_shape=tail_shape,
            lead_shape=b_lead,
            pl_arr=pl_arr,
            chunk_size=chunk_size,
            budget=budget,
            policy=policy,
            num_threads=num_threads,
        )

    return map_blocks_with_context(
        _blk,
        d_ready,
        context_num_threads=num_threads,
        context_budget=budget,
        context_policy=policy,
        dtype=work_dtype,
        chunks=d_ready.chunks,
    )


def modify_precipitation_field(
    values,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    source_pl=None,
    axis: int | tuple[int, ...] | None = None,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    num_threads: int | None = None,
):
    """Apply OpenIFS CY49R1 ``FPMODPREC`` precipitation pre-modification prior to horizontal interpolation.

    For each grid point:
    - retains positive precipitation ``ZVAL0 > 0`` unchanged;
    - replaces dry points (``ZVAL0 <= 0``) with ``-max(N, S, W, E)`` so subsequent
      interpolation accurately locates the wet/dry precipitation boundary before clipping.

    Supports regular 2D/3D/N-D Gaussian or lat/lon arrays, packed reduced Gaussian
    arrays (with ``source_grid`` / ``source_pl`` / ``GRIB_pl``), and ``xarray.DataArray``
    / ``xarray.Dataset`` inputs while preserving native ``float32`` / ``float64`` dtype.
    """
    if is_dataset(values):
        return dispatch_dataset_variables(
            values,
            transform_var=lambda _name, da: modify_precipitation_field(
                da,
                source_grid=source_grid,
                source_pl=source_pl,
                axis=axis,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
                budget=budget,
                policy=policy,
                num_threads=num_threads,
            ),
            skip_non_horizontal=False,
            keep_attrs=keep_attrs,
        )

    if is_dataarray(values):
        pl_arr = _resolve_precip_pl(source_grid, source_pl, values_da=values)

        hdims: tuple[Any, ...]
        if pl_arr is not None:
            npts = int(pl_arr.sum())
            if axis is not None:
                if isinstance(axis, tuple):
                    if len(axis) != 1:
                        raise ValueError(
                            f"packed modify_precipitation_field expects a single axis, got {axis!r}"
                        )
                    ax = int(axis[0])
                else:
                    ax = int(axis)
                ax_norm = ax + values.ndim if ax < 0 else ax
                if ax_norm < 0 or ax_norm >= values.ndim:
                    raise ValueError(
                        f"axis {axis!r} is out of bounds for {values.ndim}D DataArray"
                    )
                if values.sizes[values.dims[ax_norm]] != npts:
                    raise ValueError(
                        f"packed axis size {values.sizes[values.dims[ax_norm]]} does not match sum(source_pl)={npts}"
                    )
                hdims = (values.dims[ax_norm],)
            else:
                hdims = tuple(d for d in values.dims if values.sizes[d] == npts)[:1]
            if not hdims:
                raise ValueError(
                    f"could not locate packed dimension of size {npts} in {values.dims}"
                )
            tail_shape: tuple[int, ...] = (npts,)
        else:
            if axis is not None:
                if values.ndim < 2:
                    raise ValueError(
                        "regular modify_precipitation_field requires at least 2D input"
                    )
                axes_norm = _normalize_horizontal_axes(values.ndim, 2, axis)
                hdims = (values.dims[axes_norm[0]], values.dims[axes_norm[1]])
            elif "latitude" in values.dims and "longitude" in values.dims:
                hdims = ("latitude", "longitude")
            elif "lat" in values.dims and "lon" in values.dims:
                hdims = ("lat", "lon")
            elif values.ndim >= 2:
                hdims = (values.dims[-2], values.dims[-1])
            else:
                raise ValueError(
                    "regular modify_precipitation_field requires at least 2D input"
                )
            tail_shape = (int(values.sizes[hdims[0]]), int(values.sizes[hdims[1]]))

        leading_dims = [d for d in values.dims if d not in hdims]
        target_dims = (*leading_dims, *hdims)
        transposed = (
            values if values.dims == target_dims else values.transpose(*target_dims)
        )
        lead_shape = transposed.shape[: len(leading_dims)]

        if is_dask_xarray(transposed):
            res: Any = _lazy_modify_precip(
                transposed.data,
                tail_ndim=len(tail_shape),
                tail_shape=tail_shape,
                lead_shape=lead_shape,
                pl_arr=pl_arr,
                chunk_size=chunk_size,
                budget=budget,
                policy=policy,
                num_threads=num_threads,
            )
        else:
            res = _run_modify_precip_slabbed(
                np.asarray(transposed.values),
                tail_shape=tail_shape,
                lead_shape=lead_shape,
                pl_arr=pl_arr,
                chunk_size=chunk_size,
                budget=budget,
                policy=policy,
                num_threads=num_threads,
            )

        xr = import_xarray()
        out_da = xr.DataArray(
            res,
            dims=tuple(leading_dims) + hdims,
            coords=transposed.coords,
            name=values.name,
            attrs=dict(values.attrs) if keep_attrs else {},
        )
        return out_da if out_da.dims == values.dims else out_da.transpose(*values.dims)

    # NumPy / Dask array path
    pl_arr = _resolve_precip_pl(source_grid, source_pl)

    if is_dask_array(values):
        import dask.array as dask_da

        if pl_arr is not None:
            npts = int(pl_arr.sum())
            ax = (
                -1
                if axis is None
                else (int(axis[0]) if isinstance(axis, tuple) else int(axis))
            )
            ax_norm = ax + values.ndim if ax < 0 else ax
            if values.shape[ax_norm] != npts:
                raise ValueError(
                    f"packed axis size {values.shape[ax_norm]} does not match sum(source_pl)={npts}"
                )
            moved = (
                dask_da.moveaxis(values, ax_norm, -1)
                if ax_norm != values.ndim - 1
                else values
            )
            out_d = _lazy_modify_precip(
                moved,
                tail_ndim=1,
                tail_shape=(npts,),
                lead_shape=moved.shape[:-1],
                pl_arr=pl_arr,
                chunk_size=chunk_size,
                budget=budget,
                policy=policy,
                num_threads=num_threads,
            )
            return (
                dask_da.moveaxis(out_d, -1, ax_norm)
                if ax_norm != values.ndim - 1
                else out_d
            )
        if values.ndim < 2:
            raise ValueError(
                "regular modify_precipitation_field requires at least 2D array (nlat, nlon) or source_pl"
            )
        axes_norm = _normalize_horizontal_axes(values.ndim, 2, axis)
        tail_shape = (int(values.shape[axes_norm[0]]), int(values.shape[axes_norm[1]]))
        moved, lshape, iperm, _ = _lazy_move_axes_to_end(values, tail_shape, axes_norm)
        out_d = _lazy_modify_precip(
            moved,
            tail_ndim=2,
            tail_shape=moved.shape[-2:],
            lead_shape=lshape,
            pl_arr=None,
            chunk_size=chunk_size,
            budget=budget,
            policy=policy,
            num_threads=num_threads,
        )
        return dask_da.transpose(out_d, iperm) if iperm is not None else out_d

    arr = np.asarray(values)
    if pl_arr is not None:
        npts = int(pl_arr.sum())
        ax = (
            -1
            if axis is None
            else (int(axis[0]) if isinstance(axis, tuple) else int(axis))
        )
        moved = np.moveaxis(arr, ax, -1) if ax not in (-1, arr.ndim - 1) else arr
        if moved.shape[-1] != npts:
            raise ValueError(
                f"packed axis size {moved.shape[-1]} does not match sum(source_pl)={npts}"
            )
        res = _run_modify_precip_slabbed(
            moved,
            tail_shape=(npts,),
            lead_shape=moved.shape[:-1],
            pl_arr=pl_arr,
            chunk_size=chunk_size,
            budget=budget,
            policy=policy,
            num_threads=num_threads,
        )
        return np.moveaxis(res, -1, ax) if ax not in (-1, arr.ndim - 1) else res

    if arr.ndim < 2:
        raise ValueError(
            "regular modify_precipitation_field requires at least 2D array (nlat, nlon) or source_pl"
        )
    axes_norm = _normalize_horizontal_axes(arr.ndim, 2, axis)
    tail_shape = (int(arr.shape[axes_norm[0]]), int(arr.shape[axes_norm[1]]))
    moved, lead_shape, inv_perm = _move_horizontal_to_end_inv_perm(
        arr, tail_shape, axes_norm
    )
    res = _run_modify_precip_slabbed(
        moved,
        tail_shape=tail_shape,
        lead_shape=lead_shape,
        pl_arr=None,
        chunk_size=chunk_size,
        budget=budget,
        policy=policy,
        num_threads=num_threads,
    )
    return np.transpose(res, inv_perm) if inv_perm is not None else res


_CfgT = TypeVar("_CfgT", "SimRefMaxConfig", "SimReflectivityConfig")


@dataclass(frozen=True, slots=True)
class SimRefMaxConfig:
    """Configuration thresholds for OpenIFS CY50R1 ``GPPSIMRX`` & ``FPCORDYN`` ``SREX``."""

    max_height_m: float = 3000.0
    gravity: float = 9.80665
    geopotential_is_geopotential: bool = True
    orography_is_geopotential: bool = True
    clip_non_negative: bool = True
    min_val: float = 0.0

    def __post_init__(self) -> None:
        _check_nonneg(self.max_height_m, "SimRefMaxConfig.max_height_m")
        _check_pos(self.gravity, "SimRefMaxConfig.gravity")
        _check_bool(
            self.geopotential_is_geopotential,
            "SimRefMaxConfig.geopotential_is_geopotential",
        )
        _check_bool(
            self.orography_is_geopotential, "SimRefMaxConfig.orography_is_geopotential"
        )
        _check_bool(self.clip_non_negative, "SimRefMaxConfig.clip_non_negative")
        _check_finite_real(self.min_val, "SimRefMaxConfig.min_val")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation of the configuration."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SimReflectivityConfig:
    """Microphysical and unit-conversion constants for OpenIFS CY50R1 ``GPPRS0D``."""

    rd: float = 287.0596736665907
    rv: float = 461.5249933083879
    rtt: float = 273.16
    rho_liq: float = 1000.0
    eq_ice: float = 0.224
    graupel_water_frac: float = 0.14
    ice_conc_fixed: float = 800.0
    rain_c0: float = 8.0e6
    rain_exp_x: float = -1.0
    rain_b: float = 3.0
    rain_alpha: float = 1.0
    rain_nu: float = 1.0
    ice_a: float = 0.82
    ice_b: float = 2.5
    ice_alpha: float = 3.0
    ice_nu: float = 3.0
    snow_a: float = 0.02
    snow_b: float = 1.9
    snow_c0: float = 5.0
    snow_cx: float = 1.0
    snow_alpha: float = 1.0
    snow_nu: float = 1.0
    graupel_a: float = 19.6
    graupel_b: float = 2.8
    graupel_c0: float = 5.0e5
    graupel_cx: float = -0.5
    graupel_alpha: float = 1.0
    graupel_nu: float = 1.0
    q_min_rain: float = 1.0e-10
    q_min_ice: float = 1.0e-10
    q_min_snow: float = 1.0e-15
    q_min_graupel: float = 1.0e-15
    lambda_thresh: float = 1.0e120
    mmh_scale: float = 0.005
    mmh_exp: float = 0.625
    dbz_floor_refl: float = 1.0e-18
    ze_scale_mm6: float = 1.0e18

    def __post_init__(self) -> None:
        for attr in (
            "rd",
            "rv",
            "rtt",
            "rho_liq",
            "ice_conc_fixed",
            "rain_c0",
            "rain_b",
            "rain_alpha",
            "rain_nu",
            "ice_a",
            "ice_b",
            "ice_alpha",
            "ice_nu",
            "snow_a",
            "snow_b",
            "snow_c0",
            "snow_alpha",
            "snow_nu",
            "graupel_a",
            "graupel_b",
            "graupel_c0",
            "graupel_alpha",
            "graupel_nu",
            "lambda_thresh",
            "mmh_scale",
            "mmh_exp",
            "dbz_floor_refl",
            "ze_scale_mm6",
        ):
            _check_pos(getattr(self, attr), f"SimReflectivityConfig.{attr}")
        for attr in (
            "eq_ice",
            "q_min_rain",
            "q_min_ice",
            "q_min_snow",
            "q_min_graupel",
        ):
            _check_nonneg(getattr(self, attr), f"SimReflectivityConfig.{attr}")
        for attr in ("rain_exp_x", "snow_cx", "graupel_cx"):
            _check_finite_real(getattr(self, attr), f"SimReflectivityConfig.{attr}")
        fw = _check_finite_real(
            self.graupel_water_frac, "SimReflectivityConfig.graupel_water_frac"
        )
        if fw < 0.0 or fw > 1.0:
            raise ValueError(
                f"SimReflectivityConfig.graupel_water_frac must be in [0, 1], got {fw}"
            )
        if abs(self.rain_exp_x - self.rain_b) <= 1.0e-12:
            raise ValueError("SimReflectivityConfig.rain_exp_x must differ from rain_b")
        if abs(self.snow_cx - self.snow_b) <= 1.0e-12:
            raise ValueError("SimReflectivityConfig.snow_cx must differ from snow_b")
        if abs(self.graupel_cx - self.graupel_b) <= 1.0e-12:
            raise ValueError(
                "SimReflectivityConfig.graupel_cx must differ from graupel_b"
            )

    def to_dict(self) -> dict[str, float]:
        """Return a plain dictionary representation matching native Rust fields."""
        return asdict(self)


_DEFAULT_SIM_REF_MAX_CONFIG = SimRefMaxConfig()
_DEFAULT_SIM_REFLECTIVITY_CONFIG = SimReflectivityConfig()

_VERTICAL_DIM_CANDIDATES: tuple[str, ...] = (
    "level",
    "hybrid",
    "model_level",
    "isobaricInhPa",
    "pressure",
    "lev",
    "z",
    "height",
)


def _coerce_surface_config(
    value: Any,
    cls: type[_CfgT],
    default_obj: _CfgT,
    *,
    name: str,
) -> _CfgT:
    if value is None:
        return default_obj
    if isinstance(value, cls):
        return value
    if isinstance(value, str):
        if value.strip().lower() == "auto":
            return default_obj
        raise ValueError(f"{name} string must be 'auto', got {value!r}")
    if isinstance(value, Mapping):
        valid = {f.name for f in fields(cls)}
        unknown = sorted(set(value) - valid)
        if unknown:
            raise ValueError(f"Unknown {name} keys: {unknown}")
        return cls(**value)
    raise TypeError(f"{name} must be a {cls.__name__}, mapping, 'auto', or None")


def _resolve_sim_ref_ds_var(
    ds: Any,
    explicit: Any,
    candidates: tuple[str, ...],
    label: str,
    *,
    required: bool = True,
) -> Any:
    if explicit is not None:
        return ds[explicit] if isinstance(explicit, str) else explicit
    for cand in candidates:
        if cand in ds.data_vars:
            return ds[cand]
    if required:
        raise ValueError(f"Dataset is missing {label} variable (tried {candidates!r})")
    return None


def _detect_sim_ref_vertical_dim(da: Any, vertical_dim: str | None, axis: int) -> str:
    if vertical_dim is not None:
        if vertical_dim not in da.dims:
            raise ValueError(
                f"vertical_dim {vertical_dim!r} not in DataArray dims {da.dims!r}"
            )
        return vertical_dim
    for cand in _VERTICAL_DIM_CANDIDATES:
        if cand in da.dims:
            return cand
    ax = axis + da.ndim if axis < 0 else axis
    if ax < 0 or ax >= da.ndim:
        raise ValueError(f"axis {axis} out of range for DataArray with {da.ndim} dims")
    return str(da.dims[ax])


def diagnose_sim_ref_max(
    reflectivity,
    *,
    geopotential=None,
    orography=None,
    max_height_m: float | None = None,
    gravity: float | None = None,
    geopotential_is_geopotential: bool | None = None,
    orography_is_geopotential: bool | None = None,
    clip_non_negative: bool | None = None,
    min_val: float | None = None,
    config: SimRefMaxConfig | Mapping[str, Any] | str | None = None,
    axis: int = -1,
    vertical_dim: str | None = None,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    num_threads: int | None = None,
):
    """Compute column-wise simulated maximum radar reflectivity below ``max_height_m`` AGL.

    Mirrors OpenIFS CY50R1 ``GPPSIMRX`` (``pos.F90`` / ``gppsimrx.F90``) and ``FPCORDYN``
    ``SREX`` positivity clamping (``ICOR = 4``, ``ZMIN = 0.0``).

    Supports ``float32`` / ``float64`` NumPy arrays, Dask arrays, ``xarray.DataArray``, and
    ``xarray.Dataset`` with dynamic ``ResourceBudget`` / ``PlannerPolicy`` slabbing.
    """
    from .interpolation.kernels import diagnose_sim_ref_max_kernel

    cfg = _coerce_surface_config(
        config, SimRefMaxConfig, _DEFAULT_SIM_REF_MAX_CONFIG, name="config"
    )
    eff_max_h = cfg.max_height_m if max_height_m is None else float(max_height_m)
    eff_grav = cfg.gravity if gravity is None else float(gravity)
    eff_geo_is = (
        cfg.geopotential_is_geopotential
        if geopotential_is_geopotential is None
        else bool(geopotential_is_geopotential)
    )
    eff_orog_is = (
        cfg.orography_is_geopotential
        if orography_is_geopotential is None
        else bool(orography_is_geopotential)
    )
    eff_clip = (
        cfg.clip_non_negative if clip_non_negative is None else bool(clip_non_negative)
    )
    eff_min = cfg.min_val if min_val is None else float(min_val)
    # Validate merged options via dataclass constructor
    SimRefMaxConfig(
        max_height_m=eff_max_h,
        gravity=eff_grav,
        geopotential_is_geopotential=eff_geo_is,
        orography_is_geopotential=eff_orog_is,
        clip_non_negative=eff_clip,
        min_val=eff_min,
    )

    if is_dataset(reflectivity):
        ds = reflectivity
        refl_da = _resolve_sim_ref_ds_var(
            ds, None, ("simr", "sre", "reflectivity", "sredb"), "reflectivity"
        )
        geo_obj = _resolve_sim_ref_ds_var(
            ds, geopotential, ("z", "geopotential", "phi", "gh"), "geopotential"
        )
        orog_obj = _resolve_sim_ref_ds_var(
            ds,
            orography,
            ("orog", "zs", "z_sfc", "surface_geopotential"),
            "orography",
            required=False,
        )
        return diagnose_sim_ref_max(
            refl_da,
            geopotential=geo_obj,
            orography=orog_obj,
            max_height_m=eff_max_h,
            gravity=eff_grav,
            geopotential_is_geopotential=eff_geo_is,
            orography_is_geopotential=eff_orog_is,
            clip_non_negative=eff_clip,
            min_val=eff_min,
            axis=axis,
            vertical_dim=vertical_dim,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            budget=budget,
            policy=policy,
            num_threads=num_threads,
        )

    if geopotential is None:
        raise ValueError("geopotential is required for diagnose_sim_ref_max")
    _validate_chunk_size_arg(chunk_size, 1)

    if is_dataarray(reflectivity):
        vdim = _detect_sim_ref_vertical_dim(reflectivity, vertical_dim, axis)
        ax = reflectivity.dims.index(vdim)
        out_dims = tuple(d for d in reflectivity.dims if d != vdim)
        out_coords = {
            k: v for k, v in reflectivity.coords.items() if vdim not in v.dims
        }
        geo_in = geopotential
        if is_dataarray(geo_in):
            if set(geo_in.dims) != set(reflectivity.dims):
                raise ValueError(
                    f"geopotential dims {geo_in.dims!r} do not match reflectivity dims {reflectivity.dims!r}"
                )
            _validate_surface_da_dims_and_coords(
                reflectivity, geo_in, label="reflectivity and geopotential"
            )
            if geo_in.dims != reflectivity.dims:
                geo_in = geo_in.transpose(*reflectivity.dims)
        orog_in = orography
        if is_dataarray(orog_in):
            if not set(orog_in.dims).issubset(set(out_dims)):
                raise ValueError(
                    f"orography dims {orog_in.dims!r} are incompatible with output dims {out_dims!r}"
                )
            _validate_surface_da_dims_and_coords(
                reflectivity, orog_in, label="reflectivity and orography"
            )
            aligned_orog_dims = tuple(d for d in out_dims if d in orog_in.dims)
            if orog_in.dims != aligned_orog_dims:
                orog_in = orog_in.transpose(*aligned_orog_dims)
            if (
                aligned_orog_dims
                and aligned_orog_dims
                != out_dims[len(out_dims) - len(aligned_orog_dims) :]
            ):
                missing_dims = {d: 1 for d in out_dims if d not in aligned_orog_dims}
                orog_in = orog_in.expand_dims(missing_dims).transpose(*out_dims)
        res = diagnose_sim_ref_max(
            reflectivity.data
            if is_dask_xarray(reflectivity)
            else np.asarray(reflectivity.values),
            geopotential=geo_in.data if is_dask_xarray(geo_in) else _as_raw(geo_in),
            orography=(
                None
                if orog_in is None
                else (orog_in.data if is_dask_xarray(orog_in) else _as_raw(orog_in))
            ),
            max_height_m=eff_max_h,
            gravity=eff_grav,
            geopotential_is_geopotential=eff_geo_is,
            orography_is_geopotential=eff_orog_is,
            clip_non_negative=eff_clip,
            min_val=eff_min,
            axis=ax,
            chunk_size=chunk_size,
            budget=budget,
            policy=policy,
            num_threads=num_threads,
        )
        xr = import_xarray()
        attrs = finalize_attrs(
            reflectivity.attrs,
            keep_attrs=keep_attrs,
            updates={"long_name": "Simulated maximum radar reflectivity"},
            history_entry=(
                f"fullpos diagnose_sim_ref_max max_height_m={eff_max_h} "
                f"clip_non_negative={eff_clip}"
            ),
        )
        return xr.DataArray(
            res,
            dims=out_dims,
            coords=out_coords,
            name="srex" if eff_clip else "sredbx",
            attrs=attrs,
        )

    refl_raw = _as_raw(reflectivity)
    geo_raw = _as_raw(geopotential)
    orog_raw = _as_raw(orography)
    ax = axis + refl_raw.ndim if axis < 0 else axis
    if ax < 0 or ax >= refl_raw.ndim:
        raise ValueError(
            f"axis {axis} out of range for reflectivity shape {refl_raw.shape}"
        )
    if geo_raw.shape != refl_raw.shape:
        raise ValueError(
            f"geopotential shape {geo_raw.shape} must match reflectivity shape {refl_raw.shape}"
        )

    out_shape = refl_raw.shape[:ax] + refl_raw.shape[ax + 1 :]
    work_dtype = (
        np.dtype(np.float32)
        if np.dtype(refl_raw.dtype) == np.float32
        else np.dtype(np.float64)
    )
    if orog_raw is not None and not is_dask_array(orog_raw):
        if orog_raw.ndim > 0 and orog_raw.size != 1 and orog_raw.shape != out_shape:
            try:
                bcast_shape = np.broadcast_shapes(orog_raw.shape, out_shape)
            except ValueError as exc:
                raise ValueError(
                    f"orography shape {orog_raw.shape} is not broadcastable to output shape {out_shape}"
                ) from exc
            if bcast_shape != out_shape:
                raise ValueError(
                    f"orography shape {orog_raw.shape} cannot expand reflectivity output shape {out_shape}"
                )
            is_suffix = (
                len(orog_raw.shape) <= len(out_shape)
                and out_shape[len(out_shape) - len(orog_raw.shape) :] == orog_raw.shape
            )
            if not is_suffix:
                orog_raw = np.broadcast_to(orog_raw, out_shape)

    def _run_kernel(
        r_blk: np.ndarray, g_blk: np.ndarray, o_blk: Any, blk_ax: int
    ) -> np.ndarray:
        return diagnose_sim_ref_max_kernel(
            r_blk,
            g_blk,
            orography=o_blk,
            max_height_m=eff_max_h,
            gravity=eff_grav,
            geopotential_is_geopotential=eff_geo_is,
            orography_is_geopotential=eff_orog_is,
            clip_non_negative=eff_clip,
            min_val=eff_min,
            axis=blk_ax,
        )

    if is_dask_array(refl_raw) or is_dask_array(geo_raw) or is_dask_array(orog_raw):
        import dask.array as dask_da

        if is_dask_array(refl_raw) or is_dask_array(geo_raw):
            r_d = (
                refl_raw
                if is_dask_array(refl_raw)
                else _match_lazy_chunks(refl_raw, geo_raw)
            )
            g_d = (
                geo_raw
                if is_dask_array(geo_raw)
                else _match_lazy_chunks(geo_raw, refl_raw)
            )
        else:
            o_ref = orog_raw
            if o_ref.shape != out_shape:
                o_ref = dask_da.broadcast_to(o_ref, out_shape)
            ax_norm = ax if ax >= 0 else ax + refl_raw.ndim
            r_chunks = (
                o_ref.chunks[:ax_norm]
                + ((int(refl_raw.shape[ax_norm]),),)
                + o_ref.chunks[ax_norm:]
            )
            r_d = dask_da.from_array(refl_raw, chunks=r_chunks)
            g_d = dask_da.from_array(geo_raw, chunks=r_chunks)
        r_m = dask_da.moveaxis(r_d, ax, -1).rechunk({r_d.ndim - 1: -1})
        g_m = (
            dask_da.moveaxis(g_d, ax, -1)
            if dask_da.moveaxis(g_d, ax, -1).chunks == r_m.chunks
            else dask_da.moveaxis(g_d, ax, -1).rechunk(r_m.chunks)
        )
        lead_chunks = r_m.chunks[:-1]
        if orog_raw is not None:
            o_d = (
                orog_raw
                if is_dask_array(orog_raw)
                else dask_da.from_array(orog_raw, chunks="auto")
            )
            if o_d.shape != out_shape:
                o_d = dask_da.broadcast_to(o_d, out_shape)
            if o_d.chunks != lead_chunks:
                o_d = o_d.rechunk(lead_chunks)
            o_d = o_d[..., None]

            def _blk_with_o(
                rb: np.ndarray, gb: np.ndarray, ob: np.ndarray
            ) -> np.ndarray:
                return _run_kernel(rb, gb, ob[..., 0], -1)

            return map_blocks_with_context(
                _blk_with_o,
                r_m,
                g_m,
                o_d,
                context_num_threads=num_threads,
                context_budget=budget,
                context_policy=policy,
                dtype=work_dtype,
                chunks=lead_chunks,
                drop_axis=r_m.ndim - 1,
            )

        def _blk_no_o(rb: np.ndarray, gb: np.ndarray) -> np.ndarray:
            return _run_kernel(rb, gb, None, -1)

        return map_blocks_with_context(
            _blk_no_o,
            r_m,
            g_m,
            context_num_threads=num_threads,
            context_budget=budget,
            context_policy=policy,
            dtype=work_dtype,
            chunks=lead_chunks,
            drop_axis=r_m.ndim - 1,
        )

    eff_policy = coerce_planner_policy(policy)
    eff_threads = (
        num_threads
        if num_threads is not None
        else (budget.num_threads if budget is not None else None)
    )
    with scoped_threads(eff_threads):
        if refl_raw.ndim >= 2:
            slab_ax = 0 if ax > 0 else 1
            n_units = int(refl_raw.shape[slab_ax])
            if n_units > 1:
                can_mono = slab_ax > 0 and can_monolithic_auto_slab(
                    refl_raw,
                    geo_raw,
                    nfield=n_units,
                    work_dtype=work_dtype,
                    chunk_size=chunk_size,
                    work_mult=3,
                    extra_bytes=int(orog_raw.nbytes) if orog_raw is not None else 0,
                    budget=budget,
                    policy=eff_policy,
                )
                if not can_mono:
                    cols_per_unit = max(
                        1,
                        math.prod(
                            s for i, s in enumerate(refl_raw.shape) if i != slab_ax
                        ),
                    )
                    op = OperatorCostProfile(
                        name="diagnose_sim_ref_max",
                        fixed_table_bytes=0,
                        scratch_bytes_per_unit=cols_per_unit * work_dtype.itemsize * 3,
                        output_state_bytes=0,
                        optimal_min_batch=8,
                        optimal_max_batch=64,
                        batch_axis_kind="level",
                    )
                    slab_k = resolve_slab_chunk_size(
                        n_units,
                        cols_per_unit,
                        work_dtype.itemsize,
                        chunk_size=chunk_size,
                        budget=budget,
                        policy=eff_policy,
                        operator=op,
                    )
                    if slab_k < n_units:
                        out = np.empty(out_shape, dtype=work_dtype)
                        out_slab_ax = slab_ax if slab_ax < ax else slab_ax - 1
                        for start, stop in _chunk_slices(n_units, slab_k):
                            slc = [slice(None)] * refl_raw.ndim
                            slc[slab_ax] = slice(start, stop)
                            slc_t = tuple(slc)
                            if orog_raw is None:
                                o_sub = None
                            elif orog_raw.shape == out_shape:
                                oslc = [slice(None)] * len(out_shape)
                                oslc[out_slab_ax] = slice(start, stop)
                                o_sub = orog_raw[tuple(oslc)]
                            else:
                                o_sub = orog_raw
                            out_slc = [slice(None)] * len(out_shape)
                            out_slc[out_slab_ax] = slice(start, stop)
                            out[tuple(out_slc)] = _run_kernel(
                                refl_raw[slc_t], geo_raw[slc_t], o_sub, ax
                            )
                        return out
            else:
                _validate_chunk_size_arg(chunk_size, 1)
        else:
            _validate_chunk_size_arg(chunk_size, 1)
        return _run_kernel(refl_raw, geo_raw, orog_raw, ax)


def diagnose_simulated_reflectivity(
    temperature,
    pressure=None,
    *,
    specific_humidity=None,
    cloud_liquid=None,
    rain=None,
    cloud_ice=None,
    snow=None,
    graupel=None,
    r_moist=None,
    units: Literal["mm/h", "dbz", "both"] = "both",
    config: SimReflectivityConfig | Mapping[str, Any] | str | None = None,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    num_threads: int | None = None,
):
    """Compute OpenIFS CY50R1 ``GPPRS0D`` density-corrected simulated radar reflectivities.

    Uses ``rho * q_x = q_x * p / (R * T)`` (``GPRCP_QLIRSG`` moist gas constant when
    ``r_moist`` is omitted) and returns ``simr`` (mm/h) and/or ``sredb`` (dBZ).
    """
    from .interpolation.kernels import diagnose_simulated_reflectivity_kernel

    units_norm = units.strip().lower()
    out_keys: tuple[str, ...]
    if units_norm in {"mm/h", "mmh", "sre"}:
        compute_mmh, compute_dbz, out_keys = True, False, ("simr",)
    elif units_norm in {"dbz", "sredb"}:
        compute_mmh, compute_dbz, out_keys = False, True, ("sredb",)
    elif units_norm == "both":
        compute_mmh, compute_dbz, out_keys = True, True, ("simr", "sredb")
    else:
        raise ValueError(f"units must be 'mm/h', 'dbz', or 'both', got {units!r}")

    cfg = _coerce_surface_config(
        config, SimReflectivityConfig, _DEFAULT_SIM_REFLECTIVITY_CONFIG, name="config"
    )
    cfg_dict = cfg.to_dict()

    if is_dataset(temperature):
        ds = temperature
        t_da = _resolve_sim_ref_ds_var(ds, None, ("t", "temperature"), "temperature")
        p_obj = _resolve_sim_ref_ds_var(
            ds, pressure, ("p", "pressure", "presf"), "pressure"
        )
        q_obj = _resolve_sim_ref_ds_var(
            ds,
            specific_humidity,
            ("q", "specific_humidity"),
            "specific_humidity",
            required=False,
        )
        ql_obj = _resolve_sim_ref_ds_var(
            ds,
            cloud_liquid,
            ("ql", "clwc", "cloud_liquid"),
            "cloud_liquid",
            required=False,
        )
        qr_obj = _resolve_sim_ref_ds_var(
            ds, rain, ("qr", "crwc", "rain"), "rain", required=False
        )
        qi_obj = _resolve_sim_ref_ds_var(
            ds, cloud_ice, ("qi", "ciwc", "cloud_ice"), "cloud_ice", required=False
        )
        qs_obj = _resolve_sim_ref_ds_var(
            ds, snow, ("qs", "cswc", "snow"), "snow", required=False
        )
        qg_obj = _resolve_sim_ref_ds_var(
            ds, graupel, ("qg", "cgwc", "graupel"), "graupel", required=False
        )
        rm_obj = _resolve_sim_ref_ds_var(
            ds, r_moist, ("r_moist",), "r_moist", required=False
        )
        return diagnose_simulated_reflectivity(
            t_da,
            p_obj,
            specific_humidity=q_obj,
            cloud_liquid=ql_obj,
            rain=qr_obj,
            cloud_ice=qi_obj,
            snow=qs_obj,
            graupel=qg_obj,
            r_moist=rm_obj,
            units=units,
            config=cfg,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            budget=budget,
            policy=policy,
            num_threads=num_threads,
        )

    if pressure is None:
        raise ValueError("pressure is required for diagnose_simulated_reflectivity")
    _validate_chunk_size_arg(chunk_size, 1)

    raw_args = (
        temperature,
        pressure,
        specific_humidity,
        cloud_liquid,
        rain,
        cloud_ice,
        snow,
        graupel,
        r_moist,
    )
    da_candidates = [x for x in raw_args if is_dataarray(x)]
    ref_da = max(da_candidates, key=lambda x: x.ndim) if da_candidates else None
    ref_dims = tuple(str(d) for d in ref_da.dims) if ref_da is not None else None
    inputs = [_align_da_to_ref_raw(x, ref_dims, ref_da=ref_da) for x in raw_args]

    broadcast_shape = _resolve_known_broadcast_shape(inputs)

    if any(is_dask_array(a) for a in inputs if a is not None):
        active_pos = [i for i, a in enumerate(inputs) if a is not None]
        out_dtype = (
            np.dtype(np.float32)
            if np.dtype(inputs[0].dtype) == np.float32
            else np.dtype(np.float64)
        )

        def _blk_refl(*blocks: np.ndarray) -> np.ndarray:
            full: list[np.ndarray | None] = [None] * 9
            for idx, b in zip(active_pos, blocks, strict=False):
                full[idx] = b
            res = diagnose_simulated_reflectivity_kernel(
                full[0],
                full[1],
                specific_humidity=full[2],
                cloud_liquid=full[3],
                rain=full[4],
                cloud_ice=full[5],
                snow=full[6],
                graupel=full[7],
                r_moist=full[8],
                compute_mmh=compute_mmh,
                compute_dbz=compute_dbz,
                config=cfg_dict,
            )
            if len(out_keys) == 1:
                return res[out_keys[0]]
            return np.stack([res[k] for k in out_keys], axis=0)

        if len(out_keys) == 1:
            out_d = _lazy_map_aligned_arrays(
                [inputs[i] for i in active_pos],
                _blk_refl,
                out_dtype=out_dtype,
                broadcast_shape=broadcast_shape,
            )
            raw = {out_keys[0]: out_d}
            out_shape: tuple[Any, ...] = tuple(out_d.shape)
        else:
            stacked = _lazy_map_aligned_arrays(
                [inputs[i] for i in active_pos],
                _blk_refl,
                out_dtype=out_dtype,
                broadcast_shape=broadcast_shape,
                out_keys_len=len(out_keys),
            )
            raw = {k: stacked[i] for i, k in enumerate(out_keys)}
            out_shape = tuple(stacked.shape[1:])
    else:
        assert broadcast_shape is not None
        t_arr = inputs[0]
        eff_threads = (
            num_threads
            if num_threads is not None
            else (budget.num_threads if budget is not None else None)
        )

        def _run_refl(s_in: list[Any]) -> dict[str, np.ndarray]:
            return diagnose_simulated_reflectivity_kernel(
                s_in[0],
                s_in[1],
                specific_humidity=s_in[2],
                cloud_liquid=s_in[3],
                rain=s_in[4],
                cloud_ice=s_in[5],
                snow=s_in[6],
                graupel=s_in[7],
                r_moist=s_in[8],
                compute_mmh=compute_mmh,
                compute_dbz=compute_dbz,
                config=cfg_dict,
            )

        active_inputs = [a for a in inputs if a is not None]
        work_dtype = (
            np.dtype(np.float32)
            if np.dtype(t_arr.dtype) == np.float32
            else np.dtype(np.float64)
        )
        nfield = int(broadcast_shape[0]) if len(broadcast_shape) >= 2 else 1
        if all(
            a.shape == broadcast_shape for a in active_inputs
        ) and can_monolithic_auto_slab(
            *active_inputs,
            nfield=nfield,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            work_mult=len(out_keys),
            budget=budget,
            policy=policy,
        ):
            with scoped_threads(eff_threads):
                raw = _run_refl(inputs)
        else:
            raw = _run_dict_slabbed(
                inputs,
                lead_shape=broadcast_shape,
                itemsize=t_arr.dtype.itemsize,
                op_name="diagnose_simulated_reflectivity",
                scratch_mult=len(out_keys),
                kernel_fn=_run_refl,
                chunk_size=chunk_size,
                budget=budget,
                policy=policy,
                num_threads=num_threads,
            )
        out_shape = broadcast_shape

    unit_attrs = {"simr": "mm h-1", "sredb": "dBZ"}
    if (
        is_dataarray(temperature)
        and ref_da is not None
        and _shapes_compatible(tuple(ref_da.shape), out_shape)
    ):
        xr = import_xarray()
        if len(out_keys) == 1:
            k = out_keys[0]
            attrs = finalize_attrs(
                temperature.attrs,
                keep_attrs=keep_attrs,
                updates={"units": unit_attrs[k]},
                history_entry=f"fullpos diagnose_simulated_reflectivity units={units_norm}",
            )
            return xr.DataArray(
                raw[k],
                dims=ref_da.dims,
                coords=ref_da.coords,
                name=k,
                attrs=attrs,
            )
        da_map = {
            k: xr.DataArray(
                raw[k],
                dims=ref_da.dims,
                coords=ref_da.coords,
                name=k,
                attrs=finalize_attrs(
                    temperature.attrs,
                    keep_attrs=keep_attrs,
                    updates={"units": unit_attrs[k]},
                ),
            )
            for k in out_keys
        }
        if any(isinstance(s, float) and math.isnan(s) for s in out_shape):
            return da_map
        return xr.Dataset(
            da_map,
            attrs=finalize_attrs(
                temperature.attrs,
                keep_attrs=keep_attrs,
                history_entry="fullpos diagnose_simulated_reflectivity units=both",
            ),
        )
    if len(out_keys) == 1:
        return raw[out_keys[0]]
    return raw
