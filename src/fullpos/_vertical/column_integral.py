"""General atmospheric vertical column integrals (TCWV, IVT, DSE/MSE/KE)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from .._resource_budget import (
    _DEFAULT_PLANNER_POLICY,
    DataFootprint,
    OperatorCostProfile,
    PlannerPolicy,
    _resolve_per_worker_budget_bytes,
    get_active_resource_budget,
    plan_dynamic_batch_size,
    resolve_planner_policy_dict,
    resolve_slab_chunk_size,
    resource_budget,
    scoped_threads,
)
from .._units import convert_to_si
from .._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dataarray,
    is_dataset,
    is_xarray,
    lazy_chunks,
)
from ..errors import FullposDimensionError
from ..metadata import append_history
from ..native import load_native_fn as _native_col_fn
from ._level_order import hybrid_levels_reversed, pressure_levels_reversed
from ._shape_utils import dim_sizes_equal, is_unknown_size, shape_has_unknown, shapes_equal
from ._common import (
    normalize_pressure_input,
    normalize_surface_pressure_to_pa,
    pressure_to_pa_da,
    pressure_to_pa_obj,
)
from ._hybrid import (
    _HYBRID_DIM_NAMES,
    _coefficients_from_grib_pv as _coefficients_from_grib_pv,
    _dataset_has_hybrid_coeffs,
    _find_hybrid_dim,
    _find_surface_pressure_in_dataset,
    _is_lnsp_dataarray,
    _normalize_surface_pressure,
    _parse_hybrid_coeffs,
    _resolve_hybrid_coeffs_from_context,
    _select_hybrid_subset,
)
from ._stream_dispatch import (
    _prod,
    detect_vertical_dim as _detect_vertical_dim,
    iter_vertical_ranges,
    leading_chunk_selections as _leading_chunk_selections,
    parse_chunks_arg,
    pressure_coord_in_pa as _pressure_coord_in_pa,
    resolve_leading_chunks_arg,
    resolve_vertical_dataset_selection,
    slice_aligned as _slice_aligned,
    view_da_strided_3d as _view_da_strided_3d,
    view_nd_strided_3d as _view_nd_strided_3d,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)

if TYPE_CHECKING:
    import xarray as xr

    from .._types import ArrayLike, ChunkMapping, FieldLike, NumpyArray, ScalarOrArray

_PRESSURE_DIM_NAMES = frozenset(
    {"pressure", "plev", "isobaricInPa", "isobaricInhPa"}
)
_STALE_VERTICAL_ATTRS = frozenset(
    {
        "GRIB_pv",
        "GRIB_NV",
        "GRIB_typeOfLevel",
        "GRIB_shortName",
        "GRIB_paramId",
        "GRIB_units",
        "GRIB_cfName",
        "GRIB_cfVarName",
        "GRIB_name",
        "standard_name",
        "long_name",
        "units",
    }
)


def _validate_nd_axis(arr: np.ndarray, axis: int) -> int:
    if arr.ndim == 0:
        raise ValueError("input array must be at least 1D")
    norm_axis = axis + arr.ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {arr.ndim}")
    return norm_axis


def _resolve_work_dtype(*arrays: Any) -> np.dtype[Any]:
    if all(a is None or a.dtype == np.float32 for a in arrays):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _reshape_collapsed(
    out_arr: np.ndarray,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
) -> np.ndarray:
    return np.asarray(out_arr).reshape(outer_shape + inner_shape)


def _prepare_surface_field(
    val,
    other_shape: tuple[int, ...],
    ncol: int,
    name: str,
) -> np.ndarray | float | None:
    if val is None:
        return None
    if name in ("surface_pressure", "p_top", "p_bottom"):
        val = normalize_surface_pressure_to_pa(
            val,
            allow_lnsp=(name == "surface_pressure"),
            update_attrs=True,
            name=name,
        )
    elif name == "orography_geopotential":
        val, _ = convert_to_si(val, "geopotential", name=name)
    if is_dataarray(val):
        val = val.values
    val_ndim = val.ndim if is_dask_array(val) else np.ndim(val)
    if val_ndim == 0:
        if name == "surface_pressure":
            return np.full((ncol,), float(val), dtype=np.float64)
        return float(val)
    arr = np.asarray(val, dtype=np.float64)
    if not other_shape:
        if arr.size != 1:
            raise ValueError(
                f"{name} must be scalar or size-1 for 1D column input, got shape {arr.shape}"
            )
        return np.ascontiguousarray(arr.reshape((1,)), dtype=np.float64)
    if arr.shape != other_shape:
        raise ValueError(f"{name} shape {arr.shape} must match non-vertical shape {other_shape}")
    return np.ascontiguousarray(arr, dtype=np.float64).reshape((ncol,))


def _prepare_pressure(
    p,
    *,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    norm_axis: int,
    expected_n: int,
    name: str,
) -> np.ndarray:
    if is_dataarray(p):
        p = pressure_to_pa_obj(p, dim_name=str(p.dims[0]) if p.ndim == 1 else None)
    else:
        p, _ = convert_to_si(p, "pressure", name=name)
    arr = np.asarray(p)
    p_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    other_shape = outer_shape + inner_shape
    if arr.ndim == 1:
        if arr.size != expected_n:
            raise ValueError(f"{name} length {arr.size} must equal {expected_n}")
        return (
            arr
            if (arr.dtype == p_dtype and arr.flags.c_contiguous)
            else np.ascontiguousarray(arr, dtype=p_dtype)
        )
    if arr.ndim != len(other_shape) + 1:
        raise ValueError(
            f"{name} must be 1D or have the same ndim ({len(other_shape) + 1}) as values, got {arr.ndim}D"
        )
    p_other = tuple(s for i, s in enumerate(arr.shape) if i != norm_axis)
    if p_other != other_shape:
        raise ValueError(
            f"{name} non-vertical shape {p_other} must match values non-vertical shape {other_shape}"
        )
    if arr.shape[norm_axis] != expected_n:
        raise ValueError(
            f"{name} axis {norm_axis} size {arr.shape[norm_axis]} must equal {expected_n}"
        )
    view_3d, _, _, _ = _view_nd_strided_3d(arr, norm_axis, p_dtype)
    return view_3d


def _resolve_coord_kwargs(
    *,
    pressure,
    half_pressures,
    hybrid_coefficients,
    surface_pressure,
    p_top,
    p_bottom,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    norm_axis: int,
    nlev: int,
) -> tuple[dict[str, Any], Any, Any]:
    other_shape = outer_shape + inner_shape
    ncol = _prod(other_shape)
    mode_count = sum(
        x is not None for x in (pressure, half_pressures, hybrid_coefficients)
    )
    if mode_count != 1:
        raise ValueError(
            "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
        )

    pt_arg = _prepare_surface_field(p_top, other_shape, ncol, "p_top")
    pb_arg = _prepare_surface_field(p_bottom, other_shape, ncol, "p_bottom")

    if hybrid_coefficients is not None:
        if surface_pressure is None:
            raise ValueError(
                "surface_pressure is required when hybrid_coefficients is provided"
            )
        ak, bk = _parse_hybrid_coeffs(hybrid_coefficients)
        if ak.size != nlev + 1:
            raise ValueError(
                f"hybrid coefficients length {ak.size} must equal nlev + 1 ({nlev + 1})"
            )
        ps_arg = _prepare_surface_field(
            surface_pressure, other_shape, ncol, "surface_pressure"
        )
        return {"ak": ak, "bk": bk, "ps": ps_arg}, pt_arg, pb_arg

    ps_arg = _prepare_surface_field(
        surface_pressure, other_shape, ncol, "surface_pressure"
    )
    if half_pressures is not None:
        p_in = _prepare_pressure(
            half_pressures,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            norm_axis=norm_axis,
            expected_n=nlev + 1,
            name="half_pressures",
        )
        return {"p_half": p_in, "ps": ps_arg}, pt_arg, pb_arg

    p_in = _prepare_pressure(
        pressure,
        outer_shape=outer_shape,
        inner_shape=inner_shape,
        norm_axis=norm_axis,
        expected_n=nlev,
        name="pressure",
    )
    return {"p_full": p_in, "ps": ps_arg}, pt_arg, pb_arg


# ---------------------------------------------------------------------------
# xarray helpers (imported lazily on xarray inputs only)
# ---------------------------------------------------------------------------


def _normalize_da_surface_field(
    val,
    reference: xr.DataArray,
    vertical_dim: str,
    name: str,
    xr_mod,
    *,
    allow_lnsp: bool = False,
):
    if val is None:
        return None
    if name in ("surface_pressure", "p_top", "p_bottom"):
        val = normalize_surface_pressure_to_pa(
            val,
            allow_lnsp=(allow_lnsp and name == "surface_pressure"),
            update_attrs=True,
            name=name,
        )
    elif name == "orography_geopotential":
        val, _ = convert_to_si(val, "geopotential", name=name)
    if not is_dataarray(val):
        val_ndim = val.ndim if is_dask_array(val) else np.ndim(val)
        if val_ndim == 0:
            if name == "surface_pressure":
                other_dims = tuple(d for d in reference.dims if d != vertical_dim)
                shape = tuple(reference.sizes[d] for d in other_dims)
                if shape_has_unknown(shape):
                    raise FullposDimensionError(
                        "cannot expand scalar surface_pressure against a Dask input with unknown "
                        "(nan) non-vertical chunk sizes; call .compute_chunk_sizes() first"
                    )
                return xr_mod.DataArray(
                    np.full(shape, float(val), dtype=np.float64), dims=other_dims
                )
            return float(val)
        other_dims = tuple(d for d in reference.dims if d != vertical_dim)
        expected_shape = tuple(reference.sizes[d] for d in other_dims)
        if is_dask_array(val):
            if not other_dims and val.size == 1:
                return xr_mod.DataArray(val.reshape(()))
            if not shapes_equal(tuple(val.shape), expected_shape):
                raise ValueError(
                    f"{name} shape {tuple(val.shape)} must match non-vertical shape {expected_shape}"
                )
            return xr_mod.DataArray(val, dims=other_dims)
        arr = np.asarray(val, dtype=np.float64)
        if not other_dims and arr.size == 1:
            return xr_mod.DataArray(arr.reshape(()))
        if not shapes_equal(arr.shape, expected_shape):
            raise ValueError(
                f"{name} shape {arr.shape} must match non-vertical shape {expected_shape}"
            )
        return xr_mod.DataArray(arr, dims=other_dims)

    if allow_lnsp and name not in ("surface_pressure", "p_top", "p_bottom") and _is_lnsp_dataarray(val):
        val = xr_mod.apply_ufunc(np.exp, val, dask="allowed")
        val.name = "sp"

    if "time" in reference.dims and "time" not in val.dims and val.ndim > 0:
        # Allow time-invariant 2D surface fields (e.g. orography `z`) when dims match spatial dims,
        # except surface_pressure which normally varies with time if time is present.
        if name == "surface_pressure":
            raise ValueError(
                "surface_pressure must include a time dimension when values has time"
            )
    if "time" in reference.dims and "time" in val.dims:
        same_time = (
            "time" in val.coords
            and "time" in reference.coords
            and dim_sizes_equal(val.sizes["time"], reference.sizes["time"])
            and (
                val.coords["time"].values is reference.coords["time"].values
                or np.array_equal(val.coords["time"].values, reference.coords["time"].values)
            )
            and ("time" not in val.indexes or val.indexes["time"].is_unique)
        )
        if not same_time:
            try:
                val = val.sel(time=reference["time"])
            except Exception as exc:
                raise ValueError(
                    f"{name} time coordinate does not cover the input field times"
                ) from exc

    target_dims = tuple(d for d in reference.dims if d != vertical_dim)
    if val.ndim == 0:
        if name == "surface_pressure":
            shape = tuple(reference.sizes[d] for d in target_dims)
            if shape_has_unknown(shape):
                raise FullposDimensionError(
                    "cannot expand scalar surface_pressure against a Dask input with unknown "
                    "(nan) non-vertical chunk sizes; call .compute_chunk_sizes() first"
                )
            return xr_mod.DataArray(
                np.full(shape, float(val.values), dtype=np.float64), dims=target_dims
            )
        return float(val.values)

    if set(val.dims) != set(target_dims):
        # Broadcast spatial-only field (e.g. orography or static mask) across missing leading dims
        if set(val.dims).issubset(set(target_dims)):
            for d in val.dims:
                if not dim_sizes_equal(val.sizes[d], reference.sizes[d]):
                    raise ValueError(
                        f"{name} dimension {d!r} has size {val.sizes[d]}, expected {reference.sizes[d]}"
                    )
            expand_dims: dict[Any, Any] = {}
            for d in target_dims:
                if d in val.dims:
                    continue
                if is_unknown_size(reference.sizes[d]):
                    raise FullposDimensionError(
                        f"cannot expand {name} along dimension {d!r} with unknown (nan) Dask "
                        "chunk size; call .compute_chunk_sizes() on the input first"
                    )
                expand_dims[d] = reference.sizes[d]
            val = val.expand_dims(expand_dims)
        else:
            raise ValueError(
                f"{name} dims {val.dims} must match non-vertical dims {target_dims}"
            )

    for d in target_dims:
        if not dim_sizes_equal(val.sizes[d], reference.sizes[d]):
            raise ValueError(
                f"{name} dimension {d!r} has size {val.sizes[d]}, expected {reference.sizes[d]}"
            )
    return val if val.dims == target_dims else val.transpose(*target_dims)


def _align_da_pressure(
    p_obj,
    reference: xr.DataArray,
    vertical_dim: str,
    expected_n: int,
    name: str,
    xr_mod,
) -> tuple[bool, Any, str | None]:
    if not is_dataarray(p_obj):
        p_obj = normalize_pressure_input(p_obj, dim_name=name)
        arr = np.asarray(p_obj)
        p_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
        if arr.ndim == 1:
            if arr.size != expected_n:
                raise ValueError(f"{name} length {arr.size} must equal {expected_n}")
            out = (
                arr
                if (arr.dtype == p_dtype and arr.flags.c_contiguous)
                else np.ascontiguousarray(arr, dtype=p_dtype)
            )
            return True, out, None
        if arr.ndim != reference.ndim:
            raise ValueError(
                f"{name} must be 1D or have the same ndim ({reference.ndim}) as values, got {arr.ndim}D"
            )
        v_axis = reference.dims.index(vertical_dim)
        p_other = tuple(s for i, s in enumerate(arr.shape) if i != v_axis)
        ref_other = tuple(s for i, s in enumerate(reference.shape) if i != v_axis)
        if not shapes_equal(p_other, ref_other):
            raise ValueError(
                f"{name} non-vertical shape {p_other} must match values non-vertical shape {ref_other}"
            )
        if not dim_sizes_equal(arr.shape[v_axis], expected_n):
            raise ValueError(
                f"{name} vertical size {arr.shape[v_axis]} must equal {expected_n}"
            )
        p_vdim = f"__fullpos_{name}_vdim__"
        p_dims = tuple(p_vdim if d == vertical_dim else d for d in reference.dims)
        return False, xr_mod.DataArray(arr, dims=p_dims), p_vdim

    if p_obj.ndim == 1:
        arr = pressure_to_pa_obj(p_obj, dim_name=str(p_obj.dims[0]))
        p_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
        if arr.size != expected_n:
            raise ValueError(f"{name} length {arr.size} must equal {expected_n}")
        out = (
            arr
            if (arr.dtype == p_dtype and arr.flags.c_contiguous)
            else np.ascontiguousarray(arr, dtype=p_dtype)
        )
        return True, out, None

    other_dims = tuple(d for d in reference.dims if d != vertical_dim)
    extra_dims = [d for d in p_obj.dims if d not in other_dims]
    if len(extra_dims) != 1 or set(p_obj.dims) - {extra_dims[0]} != set(other_dims):
        raise ValueError(
            f"{name} dims {p_obj.dims} must match non-vertical dims {other_dims} plus one vertical dimension"
        )
    p_vdim = str(extra_dims[0])
    for d in other_dims:
        if not dim_sizes_equal(p_obj.sizes[d], reference.sizes[d]):
            raise ValueError(
                f"{name} dimension {d!r} has size {p_obj.sizes[d]}, expected {reference.sizes[d]}"
            )
    if not dim_sizes_equal(p_obj.sizes[p_vdim], expected_n):
        raise ValueError(
            f"{name} dimension {p_vdim!r} has size {p_obj.sizes[p_vdim]}, expected {expected_n}"
        )
    desired_dims = tuple(p_vdim if d == vertical_dim else d for d in reference.dims)
    aligned = p_obj if p_obj.dims == desired_dims else p_obj.transpose(*desired_dims)
    aligned = pressure_to_pa_da(aligned, dim_name=p_vdim, update_attrs=True)
    return False, aligned, p_vdim


def _flatten_surface(
    obj: Any,
    *,
    target_shape: tuple[int, ...] | None = None,
) -> np.ndarray | float | None:
    if obj is None:
        return None
    if target_shape is None and isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        raw = obj
    elif is_dataarray(obj):
        raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    else:
        raw = np.asarray(obj)
    if target_shape is not None:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape != target_shape:
            arr = np.broadcast_to(arr, target_shape)
        return np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)
    if raw.dtype == np.float64 and raw.flags.c_contiguous:
        return raw.reshape(-1)
    return np.ascontiguousarray(raw, dtype=np.float64).reshape(-1)


def _align_ds_var_aux(
    da: xr.DataArray,
    reference: xr.DataArray,
    vdim: str,
    coord_mode: str,
    ps: Any,
    p_1d: bool,
    p_obj: Any,
    pt_da: Any,
    pb_da: Any,
    xr_mod: Any,
) -> tuple[Any, Any, Any, Any]:
    if da.dims == reference.dims:
        return ps, p_obj, pt_da, pb_da
    da_ps = (
        _normalize_da_surface_field(ps, da, vdim, "surface_pressure", xr_mod, allow_lnsp=False)
        if ps is not None
        else ps
    )
    da_p_obj = p_obj
    if not p_1d:
        exp_n = da.sizes[vdim] + (1 if coord_mode == "p_half" else 0)
        _, da_p_obj, _ = _align_da_pressure(p_obj, da, vdim, exp_n, "pressure", xr_mod)
    da_pt = (
        _normalize_da_surface_field(pt_da, da, vdim, "p_top", xr_mod)
        if pt_da is not None
        else pt_da
    )
    da_pb = (
        _normalize_da_surface_field(pb_da, da, vdim, "p_bottom", xr_mod)
        if pb_da is not None
        else pb_da
    )
    return da_ps, da_p_obj, da_pt, da_pb


def _finalize_vertical_dataset(
    xr_mod: Any,
    data_vars: Mapping[str, Any],
    shared_coords: Mapping[str, Any],
    source_attrs: dict[str, Any],
    *,
    keep_attrs: bool,
    history_entry: str,
) -> xr.Dataset:
    ds_attrs = _clean_surface_attrs(source_attrs, keep_attrs=keep_attrs)
    ds_attrs["vertical_backend"] = "FULLPOS"
    if keep_attrs:
        ds_attrs = append_history(ds_attrs, history_entry)
    return xr_mod.Dataset(data_vars, coords=shared_coords, attrs=ds_attrs)


def _build_collapsed_coords_and_dims(
    template: xr.DataArray, vertical_dim: str
) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, Any]]:
    dims = tuple(str(d) for d in template.dims if d != vertical_dim)
    shape = tuple(template.sizes[d] for d in dims)
    coords: dict[str, Any] = {}
    for d in dims:
        if d in template.coords and template.coords[d].ndim == 1:
            c = template.coords[d]
            coords[d] = (c.dims, c.values, dict(c.attrs))
    for name, coord in template.coords.items():
        name_str = str(name)
        if name_str in coords or vertical_dim in coord.dims:
            continue
        if all(d in dims for d in coord.dims):
            coords[name_str] = (coord.dims, coord.values, dict(coord.attrs))
    return dims, shape, coords


def _build_shared_ds_coords(
    source,
    vertical_dim: str,
    target_dims: tuple[str, ...],
    xr_mod,
) -> dict[str, Any]:
    target_set = set(target_dims)
    coords: dict[str, Any] = {}
    for d in target_dims:
        if d in source.coords and source.coords[d].ndim == 1 and source.coords[d].dims == (d,):
            c = source.coords[d]
            coords[d] = xr_mod.IndexVariable(c.dims, c.values, dict(c.attrs))
    for name, coord in source.coords.items():
        if name in coords or vertical_dim in coord.dims:
            continue
        if all(d in target_set for d in coord.dims):
            if coord.ndim == 1 and coord.dims == (name,):
                coords[name] = xr_mod.IndexVariable(coord.dims, coord.values, dict(coord.attrs))
            else:
                coords[name] = xr_mod.Variable(coord.dims, coord.values, dict(coord.attrs))
    return coords


def _clean_surface_attrs(attrs: dict, *, keep_attrs: bool) -> dict:
    if not keep_attrs:
        return {}
    return {k: v for k, v in attrs.items() if k not in _STALE_VERTICAL_ATTRS}


def _resolve_da_coord_mode(
    reference: xr.DataArray,
    *,
    vertical_dim: str,
    pressure,
    half_pressures,
    hybrid_coefficients,
    surface_pressure,
    ds_context=None,
    xr_mod,
):
    nlev = reference.sizes[vertical_dim]
    has_explicit_mode = sum(
        x is not None for x in (pressure, half_pressures, hybrid_coefficients)
    )
    if has_explicit_mode > 1:
        raise ValueError(
            "specify at most one of pressure, half_pressures, or hybrid_coefficients"
        )

    has_cf_hybrid = (
        ds_context is not None
        and _dataset_has_hybrid_coeffs(ds_context)
        and (_find_hybrid_dim(reference) == vertical_dim or surface_pressure is not None)
    )
    use_hybrid = hybrid_coefficients is not None
    auto_pressure_1d = None
    if has_explicit_mode == 0:
        if ("GRIB_pv" in reference.attrs and (vertical_dim in _HYBRID_DIM_NAMES or surface_pressure is not None)) or has_cf_hybrid:
            use_hybrid = True
        elif vertical_dim in _PRESSURE_DIM_NAMES and vertical_dim in reference.coords:
            auto_pressure_1d = _pressure_coord_in_pa(
                reference.coords[vertical_dim], vertical_dim
            )
        elif "pressure" in reference.coords and vertical_dim in reference.coords["pressure"].dims:
            pressure = reference.coords["pressure"]
        elif "GRIB_pv" in reference.attrs:
            use_hybrid = True
        else:
            raise ValueError(
                "could not resolve vertical pressures from DataArray metadata; "
                "pass pressure=..., half_pressures=..., or hybrid_coefficients=..."
            )

    if use_hybrid:
        resolved = _resolve_hybrid_coeffs_from_context(
            reference,
            hybrid_coefficients=hybrid_coefficients,
            dataset=ds_context,
            expected_half_levels=nlev + 1,
        )
        if resolved is None:
            raise ValueError(
                "hybrid coefficients are required; pass hybrid_coefficients=..., GRIB_pv, or CF formula_terms"
            )
        ak, bk = resolved
        ak, bk = _select_hybrid_subset(
            reference, vertical_dim=vertical_dim, ak=ak, bk=bk, expected_half=nlev + 1
        )
        if ak.size != nlev + 1 or bk.size != nlev + 1:
            raise ValueError(
                f"hybrid coefficients length ({ak.size}, {bk.size}) must equal nlev + 1 ({nlev + 1})"
            )
        if surface_pressure is None and ds_context is not None:
            surface_pressure = _find_surface_pressure_in_dataset(
                ds_context, vertical_dim=vertical_dim
            )
        if surface_pressure is None:
            raise ValueError("surface_pressure is required for hybrid column integration")
        ps = _normalize_da_surface_field(
            surface_pressure, reference, vertical_dim, "surface_pressure", xr_mod, allow_lnsp=True
        )
        return ("hybrid", ak, bk, ps, True, None, None)

    ps = (
        None
        if surface_pressure is None
        else _normalize_da_surface_field(
            surface_pressure, reference, vertical_dim, "surface_pressure", xr_mod, allow_lnsp=True
        )
    )
    if half_pressures is not None:
        p_1d, p_obj, p_vdim = _align_da_pressure(
            half_pressures, reference, vertical_dim, nlev + 1, "half_pressures", xr_mod
        )
        return ("p_half", None, None, ps, p_1d, p_obj, p_vdim)

    if auto_pressure_1d is not None:
        return ("p_full", None, None, ps, True, auto_pressure_1d, None)

    p_1d, p_obj, p_vdim = _align_da_pressure(
        pressure, reference, vertical_dim, nlev, "pressure", xr_mod
    )
    return ("p_full", None, None, ps, p_1d, p_obj, p_vdim)


def _align_matching_da(
    field,
    reference: xr.DataArray,
    vertical_dim: str,
    name: str,
    xr_mod,
) -> xr.DataArray:
    if not is_dataarray(field):
        arr = np.asarray(field)
        if not shapes_equal(arr.shape, reference.shape):
            raise ValueError(
                f"{name} shape {arr.shape} must match reference shape {reference.shape}"
            )
        return xr_mod.DataArray(arr, dims=reference.dims, coords=reference.coords)
    if set(field.dims) != set(reference.dims):
        raise ValueError(f"{name} dims {field.dims} must match reference dims {reference.dims}")
    aligned = field if field.dims == reference.dims else field.transpose(*reference.dims)
    if not shapes_equal(aligned.shape, reference.shape):
        raise ValueError(
            f"{name} shape {aligned.shape} must match reference shape {reference.shape}"
        )
    for d in reference.dims:
        if d in reference.coords and d in aligned.coords:
            if not np.array_equal(reference.coords[d].values, aligned.coords[d].values):
                raise ValueError(f"{name} coordinate {d!r} does not match reference")
    return aligned


def _build_coord_kwargs_for_selection(
    coord_mode: str,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    ps,
    p_1d: bool,
    p_obj,
    p_vdim: str | None,
    selection: dict[str, slice],
) -> dict[str, Any]:
    ps_flat = _flatten_surface(_slice_aligned(ps, selection))
    if coord_mode == "hybrid":
        return {"ak": ak, "bk": bk, "ps": ps_flat}
    if p_1d:
        p_in = p_obj
    else:
        assert p_vdim is not None
        p_blk = _slice_aligned(p_obj, selection)
        p_dtype = np.dtype(np.float32) if p_blk.dtype == np.float32 else np.dtype(np.float64)
        p_in, _, _ = _view_da_strided_3d(p_blk, p_vdim, p_dtype)
    key = "p_half" if coord_mode == "p_half" else "p_full"
    return {key: p_in, "ps": ps_flat}


def _budget_ctx(max_mem: int | float | str | None = None):
    """Return a context manager applying ``max_mem`` override when provided."""
    return resource_budget(max_mem=max_mem) if max_mem is not None else nullcontext()


def _is_lazy_da(da: Any) -> bool:
    """Return ``True`` when an xarray object is backed by lazy chunks or deferred storage."""
    da_chunks = lazy_chunks(da)
    var_obj = getattr(da, "variable", None)
    return bool(
        da_chunks is not None
        or (var_obj is not None and getattr(var_obj, "_in_memory", True) is False)
    )


def _has_lazy_vertical_chunks(da: Any, vdim: str) -> bool:
    """Return ``True`` when ``da`` is lazy and split across multiple chunks along ``vdim``."""
    if not _is_lazy_da(da):
        return False
    da_chunks = lazy_chunks(da)
    if da_chunks is None:
        return True
    if vdim not in da.dims:
        return False
    return len(da_chunks[da.dims.index(vdim)]) > 1


def _lazy_lead_chunks(
    da: Any,
    *,
    vdim: str | None = None,
    exclude_dims: tuple[str, ...] = (),
) -> dict[str, int] | None:
    """Extract non-vertical Dask chunk sizes when a lazy DataArray is split along leading dims."""
    da_chunks = lazy_chunks(da)
    if da_chunks is None:
        return None
    excl = set(exclude_dims)
    out: dict[str, int] = {}
    for idx, d in enumerate(da.dims):
        ds = str(d)
        if ds == vdim or ds in excl:
            continue
        if len(da_chunks[idx]) > 1 and not is_unknown_size(da_chunks[idx][0]):
            out[ds] = max(1, int(da_chunks[idx][0]))
    return out or None


def _build_vertical_cost_profile(
    name: str,
    *,
    ncol: int = 1,
    n_fields: int = 1,
    scratch_per_col_level: int = 8,
    state_bytes_per_col: int = 64,
    fixed_table_bytes: int = 0,
    optimal_min_batch: int = 4,
    optimal_max_batch: int = 64,
    batch_axis_kind: Literal["level", "time", "point", "field"] = "level",
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for vertical streaming or column batching."""
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(0, int(fixed_table_bytes)),
        scratch_bytes_per_unit=max(0, int(ncol) * max(1, int(n_fields)) * max(1, int(scratch_per_col_level))),
        output_state_bytes=max(0, int(ncol) * max(0, int(state_bytes_per_col))),
        optimal_min_batch=max(1, int(optimal_min_batch)),
        optimal_max_batch=max(1, int(optimal_max_batch)),
        batch_axis_kind=batch_axis_kind,
    )


def _resolve_col_batch_size(
    ncol: int,
    nlev: int,
    itemsize: int,
    *,
    name: str,
    n_fields: int = 1,
    scratch_per_col_level: int = 8,
    state_bytes_per_col: int = 64,
    explicit_batch: int | None = None,
) -> int:
    """Resolve column/point batch size via ``OperatorCostProfile`` and ``plan_dynamic_batch_size``."""
    eff_ncol = max(1, int(ncol))
    if explicit_batch is not None:
        return min(eff_ncol, max(1, int(explicit_batch)))
    budget = get_active_resource_budget()
    op = OperatorCostProfile(
        name=name,
        scratch_bytes_per_unit=max(1, int(nlev)) * max(1, int(scratch_per_col_level)) * max(1, int(n_fields)),
        output_state_bytes=max(0, int(state_bytes_per_col)),
        optimal_min_batch=1,
        optimal_max_batch=eff_ncol,
        batch_axis_kind="point",
    )
    return int(
        plan_dynamic_batch_size(
            DataFootprint(
                n_units=eff_ncol,
                cols_per_unit=max(1, int(nlev)),
                itemsize=max(1, int(itemsize)),
                n_active_fields=max(1, int(n_fields)),
            ),
            operator=op,
            chunk_size="auto",
            budget=budget,
            policy=None,
        )
    )


def _iter_contiguous_col_slices(
    other_shape: tuple[int, ...],
    batch_cols: int,
):
    """Yield ``(nd_slice, flat_start, flat_stop)`` over ``other_shape`` with contiguous 1D spans."""
    ncol = _prod(other_shape)
    if batch_cols >= ncol or not other_shape:
        yield (tuple(slice(None) for _ in other_shape), 0, ncol)
        return
    strides: list[int] = []
    acc = 1
    for s in reversed(other_shape):
        strides.append(acc)
        acc *= s
    strides.reverse()

    def _walk(ax: int, prefix: tuple[slice, ...], base_offset: int):
        if ax == len(other_shape):
            yield (prefix, base_offset, base_offset + 1)
            return
        dim_sz = other_shape[ax]
        sub_cols = strides[ax]
        if sub_cols <= batch_cols:
            step = max(1, batch_cols // sub_cols)
            for s in range(0, dim_sz, step):
                e = min(dim_sz, s + step)
                rem = (slice(None),) * (len(other_shape) - ax - 1)
                c0 = base_offset + s * sub_cols
                c1 = base_offset + e * sub_cols
                yield (prefix + (slice(s, e),) + rem, c0, c1)
        else:
            for i in range(dim_sz):
                yield from _walk(ax + 1, prefix + (slice(i, i + 1),), base_offset + i * sub_cols)

    yield from _walk(0, (), 0)


def _run_early_exit_hybrid_stream(
    acc: Any,
    *,
    nlev: int,
    direction: str = "bottom_up",
    explicit_chunk_levels: int | None = None,
    storage_chunk_levels: int | None = None,
    fetch_fn: Callable[[int, int], tuple[Any, ...]],
) -> Any:
    """Stream bottom-up chunks into an early-exit accumulator and finalize with ``consume=True``."""
    for k_start, k_stop in _iter_adaptive_vertical_ranges(
        acc,
        nlev=nlev,
        direction=direction,
        explicit_chunk_levels=explicit_chunk_levels,
        storage_chunk_levels=storage_chunk_levels,
    ):
        if acc.update(k_start, k_stop, *fetch_fn(k_start, k_stop)):
            break
    return acc.finalize(consume=True)


def _exceeds_active_mem_budget(
    *,
    nlev: int,
    per_level_bytes: int,
    n_3d_fields: int = 1,
    include_output_3d: bool = False,
    name: str = "vertical_op",
    storage_chunk_levels: int | None = None,
) -> bool:
    """Return ``True`` when the full 3D working set exceeds active ``ResourceBudget.max_mem``."""
    if nlev <= 1 or per_level_bytes <= 0:
        return False
    ncol = max(1, per_level_bytes // 8)
    itemsize = max(1, per_level_bytes // ncol)
    n_fields = max(1, int(n_3d_fields)) + int(include_output_3d)
    op = _build_vertical_cost_profile(
        name,
        ncol=ncol,
        n_fields=n_fields,
        optimal_max_batch=max(64, int(nlev)),
    )
    k = resolve_slab_chunk_size(
        nlev,
        ncol,
        itemsize,
        n_active_fields=n_fields,
        chunk_size="auto",
        operator=op,
        storage_chunk_levels=storage_chunk_levels,
    )
    if k < nlev:
        return True
    budget = get_active_resource_budget()
    per_worker_budget = _resolve_per_worker_budget_bytes(budget)
    if per_worker_budget is None:
        return False
    policy_obj, _ = resolve_planner_policy_dict(None, budget)
    eff_policy = policy_obj if policy_obj is not None else _DEFAULT_PLANNER_POLICY
    working_bytes = nlev * per_level_bytes * n_fields
    threshold = max(1, int(per_worker_budget * float(eff_policy.high_watermark_ratio)))
    return working_bytes > threshold


def _merge_explicit_lead_chunks(
    da: Any,
    *,
    vdim: str | None,
    raw_chunks: Any,
    lead_chunks: dict[str, int] | None,
    exclude_dims: Sequence[str] = (),
    label: str = "input",
) -> dict[str, int] | None:
    """Promote an integer ``chunks`` argument to a leading-dim chunk map when not vertically streaming."""
    if lead_chunks is not None or not isinstance(raw_chunks, int) or isinstance(raw_chunks, bool):
        return lead_chunks
    return resolve_leading_chunks_arg(
        raw_chunks,
        da.dims,
        vdim=vdim,
        exclude_dims=exclude_dims,
        label=label,
    )


def _auto_lead_chunks_for_budget(
    da: Any,
    *,
    vdim: str | None,
    n_3d_fields: int = 1,
    include_output_3d: bool = False,
    name: str = "vertical_op",
    explicit_chunks: dict[str, int] | None = None,
    exclude_dims: tuple[str, ...] = (),
    raw_chunks: Any = None,
) -> dict[str, int] | None:
    """Choose leading-dimension chunks under tight ``max_mem`` or lazy Dask leading chunks."""
    excl = set(exclude_dims)
    leading_dims = [str(d) for d in da.dims if str(d) != vdim and str(d) not in excl]
    if not leading_dims:
        return explicit_chunks
    eff_explicit = _merge_explicit_lead_chunks(
        da,
        vdim=vdim,
        raw_chunks=raw_chunks,
        lead_chunks=explicit_chunks,
        exclude_dims=exclude_dims,
        label=name,
    )
    if shape_has_unknown(da.shape):
        raise FullposDimensionError(
            f"{name}: cannot plan leading slabs for Dask input with unknown (nan) chunk "
            f"sizes {tuple(da.shape)!r}; call .compute_chunk_sizes() on the input first"
        )
    merged: dict[str, int] = dict(eff_explicit) if eff_explicit else {}
    dask_lc = _lazy_lead_chunks(da, vdim=vdim, exclude_dims=exclude_dims)
    if dask_lc:
        for k, v in dask_lc.items():
            merged[k] = min(merged[k], v) if k in merged else v

    nlev = max(1, int(da.sizes[vdim])) if (vdim is not None and vdim in da.dims) else 1
    ncol = max(1, int(da.size) // nlev) if da.size > 0 else 0
    if ncol > 1:
        itemsize = max(1, int(getattr(getattr(da, "dtype", None), "itemsize", 8)))
        n_fields = max(1, int(n_3d_fields)) + int(include_output_3d)
        target_cols = _resolve_col_batch_size(
            ncol,
            nlev,
            itemsize,
            name=name,
            n_fields=n_fields,
        )
        if target_cols < ncol:
            remaining_inner = 1
            for d_str in reversed(da.dims):
                if d_str == vdim:
                    continue
                sz = int(da.sizes[d_str])
                if str(d_str) in excl:
                    remaining_inner *= sz
                    continue
                if sz * remaining_inner <= target_cols:
                    remaining_inner *= sz
                else:
                    step = max(1, target_cols // remaining_inner)
                    merged[str(d_str)] = min(merged[str(d_str)], step) if str(d_str) in merged else step
                    remaining_inner *= step
    return merged or None


def _resolve_eager_streaming_plan(
    shape: tuple[int, ...],
    *,
    axis: int,
    itemsize: int,
    chunks: Any,
    auto_stream: bool | None,
    n_3d_fields: int = 1,
    include_output_3d: bool = False,
    name: str = "column_integral",
) -> tuple[bool, int | None]:
    """Decide whether a pure-NumPy vertical call should stream across slabs."""
    v_chunk_explicit, lead_chunks = parse_chunks_arg(chunks, None)
    if v_chunk_explicit is None and lead_chunks:
        v_chunk_explicit = next(iter(lead_chunks.values()))

    if auto_stream is False:
        return False, None
    ndim = len(shape)
    if ndim == 0:
        return False, v_chunk_explicit
    norm_axis = axis + ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= ndim:
        return False, v_chunk_explicit
    nlev = int(shape[norm_axis])
    if nlev <= 1:
        return False, v_chunk_explicit
    if auto_stream is True:
        return True, v_chunk_explicit
    if v_chunk_explicit is not None and v_chunk_explicit < nlev:
        return True, v_chunk_explicit
    ncol = max(1, _prod(shape) // nlev)
    should = _exceeds_active_mem_budget(
        nlev=nlev,
        per_level_bytes=ncol * max(1, int(itemsize)),
        n_3d_fields=n_3d_fields,
        include_output_3d=include_output_3d,
        name=name,
    )
    return should, v_chunk_explicit


def _resolve_vertical_streaming_plan(
    da: Any,
    *,
    vdim: str,
    chunks: Any,
    auto_stream: bool | None,
    n_3d_fields: int = 1,
    include_output_3d: bool = False,
    exclude_dims: Sequence[str] = (),
    name: str = "column_integral",
) -> tuple[bool, int | None, dict[str, int] | None, int | None]:
    """Decide whether to stream ``da`` level-by-level via a vertical accumulator."""
    if shape_has_unknown(da.shape):
        raise FullposDimensionError(
            f"{name}: cannot stream Dask input with unknown (nan) chunk sizes "
            f"{tuple(da.shape)!r}; call .compute_chunk_sizes() on the input first"
        )
    da_chunks = lazy_chunks(da)
    is_lazy = _is_lazy_da(da)

    if isinstance(chunks, Mapping):
        unknown = {str(k) for k in chunks} - {str(d) for d in da.dims}
        if unknown:
            raise ValueError(
                f"chunks contains dimensions not present in {name}: {sorted(unknown)}"
            )
    v_chunk_explicit, lead_chunks = parse_chunks_arg(chunks, vdim)

    storage_chunk_levels: int | None = None
    if da_chunks is not None and vdim in da.dims:
        v_chunks = da_chunks[da.dims.index(vdim)]
        if v_chunks:
            storage_chunk_levels = max(1, int(v_chunks[0]))

    if auto_stream is False:
        lead_chunks = _merge_explicit_lead_chunks(
            da,
            vdim=vdim,
            raw_chunks=chunks,
            lead_chunks=lead_chunks,
            exclude_dims=exclude_dims,
            label=name,
        )
        return False, None, lead_chunks, storage_chunk_levels
    if auto_stream is True:
        return True, v_chunk_explicit, lead_chunks, storage_chunk_levels
    nlev = int(da.sizes[vdim]) if vdim in da.dims else 0
    should = bool(is_lazy or (v_chunk_explicit is not None and v_chunk_explicit < nlev))
    if not should and nlev > 1:
        itemsize = max(1, int(getattr(getattr(da, "dtype", None), "itemsize", 8)))
        ncol = max(1, int(da.size) // nlev) if getattr(da, "size", 0) else 0
        should = _exceeds_active_mem_budget(
            nlev=nlev,
            per_level_bytes=ncol * itemsize,
            n_3d_fields=n_3d_fields,
            include_output_3d=include_output_3d,
            name=name,
            storage_chunk_levels=storage_chunk_levels,
        )
    if not should:
        lead_chunks = _merge_explicit_lead_chunks(
            da,
            vdim=vdim,
            raw_chunks=chunks,
            lead_chunks=lead_chunks,
            exclude_dims=exclude_dims,
            label=name,
        )
    return should, v_chunk_explicit, lead_chunks, storage_chunk_levels


def _iter_adaptive_vertical_ranges(
    accumulator: Any,
    *,
    nlev: int,
    direction: str = "top_down",
    explicit_chunk_levels: int | None = None,
    storage_chunk_levels: int | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield ``(k_start, k_stop)`` slices planned via ``plan_vertical_chunk_levels``."""
    return iter_vertical_ranges(
        accumulator,
        nlev=nlev,
        direction=direction,
        explicit_chunk_levels=explicit_chunk_levels,
        storage_chunk_levels=storage_chunk_levels,
    )


def _create_column_acc(
    mode: str,
    *,
    coord_mode: str,
    nlev: int,
    ncol: int,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    ps_arg: Any,
    phis_arg: Any = None,
    p_1d: bool = False,
    p_obj: Any = None,
    pt_arg: Any = None,
    pb_arg: Any = None,
    constants: Any = None,
    input_itemsize: int = 8,
    divide_by_g: bool = True,
    skipna: bool = False,
    has_q: bool = True,
    has_ke: bool = False,
    reversed_p: bool = False,
    direction: str = "top_down",
) -> Any:
    """Create a ``StreamingColumnIntegralAccumulator`` across hybrid or pressure coord modes."""
    from .streaming import StreamingColumnIntegralAccumulator

    common_kw: dict[str, Any] = {
        "phis": phis_arg,
        "p_top": pt_arg,
        "p_bottom": pb_arg,
        "constants": constants,
        "input_itemsize": int(input_itemsize),
        "divide_by_g": bool(divide_by_g),
        "skipna": bool(skipna),
        "has_q": bool(has_q),
        "has_ke": bool(has_ke),
        "vertical_axis": 1,
    }
    if coord_mode == "hybrid":
        return StreamingColumnIntegralAccumulator.hybrid(mode, ak, bk, ps_arg, **common_kw)
    factory = {
        ("p_half", True): StreamingColumnIntegralAccumulator.half_pressure_1d,
        ("p_full", True): StreamingColumnIntegralAccumulator.full_pressure_1d,
        ("p_half", False): StreamingColumnIntegralAccumulator.half_pressure_chunked,
        ("p_full", False): StreamingColumnIntegralAccumulator.full_pressure_chunked,
    }[(coord_mode, bool(p_1d))]
    coord_arg = np.asarray(p_obj, dtype=np.float64) if p_1d else int(nlev)
    extra_kw: dict[str, Any] = {}
    if not p_1d:
        if coord_mode == "p_half":
            extra_kw["reversed"] = bool(reversed_p)
        else:
            extra_kw["direction"] = direction
    return factory(mode, ncol, coord_arg, ps=ps_arg, **extra_kw, **common_kw)


def _resolve_column_stream_dir(
    *,
    coord_mode: str,
    p_1d: bool,
    p_obj: Any,
    p_vdim: str | None = None,
    norm_axis: int | None = None,
    need_bottom_up: bool = False,
    hybrid_reversed: bool = False,
) -> tuple[str, bool]:
    """Return ``(chunker_direction, reversed_p)`` respecting hydrostatic bottom-up ordering."""
    if not need_bottom_up:
        return ("top_down", False)
    if coord_mode == "hybrid":
        return ("top_down" if hybrid_reversed else "bottom_up", False)
    if p_1d:
        p_arr = np.asarray(p_obj, dtype=np.float64)
        is_rev = pressure_levels_reversed(p_arr)
        return ("top_down" if is_rev else "bottom_up", is_rev)
    if p_vdim is not None:
        p0 = _flatten_surface(p_obj.isel({p_vdim: 0}))
        p1 = _flatten_surface(p_obj.isel({p_vdim: -1}))
    else:
        assert norm_axis is not None
        sl0 = (slice(None),) * norm_axis + (0,)
        sl1 = (slice(None),) * norm_axis + (-1,)
        p0 = np.asarray(p_obj[sl0], dtype=np.float64)
        p1 = np.asarray(p_obj[sl1], dtype=np.float64)
    assert p0 is not None and p1 is not None
    is_rev = bool(np.nanmedian(p1) < np.nanmedian(p0))
    return ("top_down" if is_rev else "bottom_up", is_rev)


def _slice_da_p_chunk(p_blk_base: Any, p_vdim: str | None, coord_mode: str, k_start: int, k_stop: int) -> Any:
    if p_blk_base is None:
        return None
    assert p_vdim is not None
    p_end = k_stop + (1 if coord_mode == "p_half" else 0)
    p_sub = p_blk_base.isel({p_vdim: slice(k_start, p_end)})
    p_dt = np.dtype(np.float32) if p_sub.dtype == np.float32 else np.dtype(np.float64)
    return _view_da_strided_3d(p_sub, p_vdim, p_dt)[0]


def _da_block_dims(
    block: xr.DataArray,
    vertical_dim: str,
) -> tuple[tuple[int, ...], tuple[int, ...], int, int]:
    if shape_has_unknown(block.shape):
        raise FullposDimensionError(
            f"cannot compute block dimensions for Dask input with unknown (nan) chunk sizes "
            f"{tuple(block.shape)!r}; call .compute_chunk_sizes() on the input first"
        )
    v_pos = block.dims.index(vertical_dim)
    outer_shape = tuple(int(block.sizes[d]) for d in block.dims[:v_pos])
    inner_shape = tuple(int(block.sizes[d]) for d in block.dims[v_pos + 1 :])
    nlev = int(block.sizes[vertical_dim])
    ncol = _prod(outer_shape) * _prod(inner_shape)
    return outer_shape, inner_shape, nlev, ncol


def _run_column_integral_da_values(
    da: xr.DataArray,
    *,
    vertical_dim: str,
    coord_mode: str,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    ps,
    p_1d: bool,
    p_obj,
    p_vdim: str | None,
    pt_da,
    pb_da,
    divide_by_g: bool,
    skipna: bool,
    chunks: Any,
    auto_stream: bool | None = None,
    keep_attrs: bool,
    extra_attrs: dict[str, Any] | None = None,
    history_entry: str,
    constants=None,
) -> tuple[tuple[str, ...], np.ndarray, dict[str, Any]]:
    out_dtype = _resolve_work_dtype(da)
    out_dims = tuple(str(d) for d in da.dims if d != vertical_dim)
    out_shape = tuple(da.sizes[d] for d in out_dims)
    should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
        _resolve_vertical_streaming_plan(
            da,
            vdim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
        )
    )
    if not should_stream:
        lead_chunks = _auto_lead_chunks_for_budget(
            da,
            vdim=vertical_dim,
            name="column_integral",
            explicit_chunks=lead_chunks,
            raw_chunks=chunks,
        )
    selections = list(_leading_chunk_selections(da, vertical_dim=vertical_dim, chunks=lead_chunks))
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=out_dtype)

    fn = _native_col_fn("column_integral")
    for selection in selections:
        block = da.isel(selection) if selection else da
        pt_arg = _flatten_surface(_slice_aligned(pt_da, selection))
        pb_arg = _flatten_surface(_slice_aligned(pb_da, selection))
        if should_stream:
            outer_shape, inner_shape, nlev, ncol = _da_block_dims(block, vertical_dim)
            ps_sel = _slice_aligned(ps, selection)
            ps_arg = _flatten_surface(ps_sel) if ps_sel is not None else None
            acc = _create_column_acc(
                "generic",
                coord_mode=coord_mode,
                nlev=nlev,
                ncol=ncol,
                ak=ak,
                bk=bk,
                ps_arg=ps_arg,
                p_1d=p_1d,
                p_obj=p_obj,
                pt_arg=pt_arg,
                pb_arg=pb_arg,
                constants=constants,
                input_itemsize=out_dtype.itemsize,
                divide_by_g=divide_by_g,
                skipna=skipna,
            )
            p_blk_base = None if p_1d else _slice_aligned(p_obj, selection)
            for k_start, k_stop in _iter_adaptive_vertical_ranges(
                acc,
                nlev=nlev,
                direction="top_down",
                explicit_chunk_levels=v_chunk_explicit,
                storage_chunk_levels=storage_chunk_levels,
            ):
                sub_block = block.isel({vertical_dim: slice(k_start, k_stop)})
                vals_3d, _, _ = _view_da_strided_3d(sub_block, vertical_dim, out_dtype)
                p_chunk = _slice_da_p_chunk(p_blk_base, p_vdim, coord_mode, k_start, k_stop)
                acc.update_scalar(k_start, k_stop, vals_3d, p_chunk=p_chunk)
            native = np.asarray(acc.finalize(consume=True, as_xarray=False), dtype=out_dtype)
        else:
            vals_3d, outer_shape, inner_shape = _view_da_strided_3d(block, vertical_dim, out_dtype)
            coord_kw = _build_coord_kwargs_for_selection(
                coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim, selection
            )
            native = fn(
                vals_3d,
                **coord_kw,
                p_top=pt_arg,
                p_bottom=pb_arg,
                divide_by_g=bool(divide_by_g),
                skipna=bool(skipna),
                constants=constants,
            )
        unflat = _reshape_collapsed(native, outer_shape, inner_shape)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            idx = tuple(selection.get(d, slice(None)) for d in out_dims)
            out_values[idx] = unflat

    assert out_values is not None
    attrs: dict[str, Any] = dict(_clean_surface_attrs(da.attrs, keep_attrs=keep_attrs))
    attrs["vertical_backend"] = "FULLPOS"
    if extra_attrs:
        attrs.update(extra_attrs)
    if keep_attrs:
        attrs = append_history(attrs, history_entry)
    return out_dims, out_values, attrs


def _run_column_integral_da(
    da: xr.DataArray,
    *,
    vertical_dim: str,
    coord_mode: str,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    ps,
    p_1d: bool,
    p_obj,
    p_vdim: str | None,
    pt_da,
    pb_da,
    divide_by_g: bool,
    skipna: bool,
    chunks: Any = None,
    auto_stream: bool | None = None,
    keep_attrs: bool,
    xr_mod,
    out_name: str | None = None,
    extra_attrs: dict[str, Any] | None = None,
    history_entry: str,
    constants=None,
) -> xr.DataArray:
    _, _, out_coords = _build_collapsed_coords_and_dims(da, vertical_dim)
    out_dims, out_values, attrs = _run_column_integral_da_values(
        da,
        vertical_dim=vertical_dim,
        coord_mode=coord_mode,
        ak=ak,
        bk=bk,
        ps=ps,
        p_1d=p_1d,
        p_obj=p_obj,
        p_vdim=p_vdim,
        pt_da=pt_da,
        pb_da=pb_da,
        divide_by_g=divide_by_g,
        skipna=skipna,
        chunks=chunks,
        auto_stream=auto_stream,
        keep_attrs=keep_attrs,
        extra_attrs=extra_attrs,
        history_entry=history_entry,
        constants=constants,
    )
    return xr_mod.DataArray(
        out_values,
        dims=out_dims,
        coords=out_coords,
        attrs=attrs,
        name=out_name if out_name is not None else da.name,
    )


def _find_dataset_var(ds: xr.Dataset, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in ds.data_vars:
            return c
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@overload
def column_integral(
    values: xr.Dataset,
    pressure: ArrayLike | None = ...,
    *,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    divide_by_g: bool = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    variables: Sequence[str] | str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> xr.Dataset: ...


@overload
def column_integral(
    values: xr.DataArray,
    pressure: ArrayLike | None = ...,
    *,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    divide_by_g: bool = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    variables: Sequence[str] | str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> xr.DataArray: ...


@overload
def column_integral(
    values: np.ndarray[Any, Any],
    pressure: ArrayLike | None = ...,
    *,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    divide_by_g: bool = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    variables: Sequence[str] | str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> NumpyArray: ...


def column_integral(
    values: FieldLike,
    pressure: ArrayLike | None = None,
    *,
    half_pressures: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    p_top: ScalarOrArray | None = None,
    p_bottom: ScalarOrArray | None = None,
    divide_by_g: bool = True,
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    variables: Sequence[str] | str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
) -> FieldLike:
    """Compute pressure-weighted vertical column integral ``(1/g) * integral X dp``.

    Executes the Pure-Rust, column-tiled, Rayon-parallel vertical integration engine in
    ``fullpos-vertical`` with native ``float32``/``float64`` support and zero-copy strided
    ``axis=-1`` / ``axis=0`` dispatch.

    Parameters
    ----------
    values : numpy.ndarray, xarray.DataArray, or xarray.Dataset
        Input vertical field(s).
    pressure : array-like or xarray.DataArray, optional
        Full-level pressures [Pa] (1D or N-D, ascending or descending); layer interfaces
        are placed at midpoints with optional ``surface_pressure`` bottom clipping/extension.
    half_pressures : array-like or xarray.DataArray, optional
        Explicit half-level pressure interfaces [Pa] (length ``nlev + 1`` along vertical axis).
    hybrid_coefficients : tuple[array-like, array-like], xarray.Dataset, or path-like, optional
        Hybrid ``(ak, bk)`` half-level coefficients; layer thicknesses ``da_k + db_k * sp``
        are evaluated on the fly with zero 3D pressure allocation.
    surface_pressure : array-like or xarray.DataArray, optional
        Surface pressure ``sp`` [Pa] (or ``lnsp`` DataArray). Required for hybrid coordinates;
        optional bottom bound for pressure-level coordinates.
    p_top, p_bottom : float or array-like or xarray.DataArray, optional
        Optional partial-column integration bounds [Pa] with exact fractional layer-overlap
        clipping (scalar or per-column).
    divide_by_g : bool, default True
        Divide the pressure integral by OpenIFS ``YOMCST::RG = 9.80665`` m s-2.
    skipna : bool, default False
        If ``False``, propagate ``NaN`` from active layers; if ``True``, skip ``NaN`` layers
        (returning ``NaN`` only if all active layers in a column are ``NaN``).
    axis : int, default -1
        Vertical axis for NumPy array inputs.
    vertical_dim : str, optional
        Vertical dimension name for xarray inputs (auto-detected if omitted).
    variables : sequence of str, optional
        Variable subset to integrate when ``values`` is an ``xarray.Dataset``.
    chunks : dict[str, int], optional
        Optional leading-dimension chunk sizes for bounded-memory xarray processing.
    keep_attrs : bool, default True
        Preserve CF attributes, horizontal/CRS ``grid_mapping`` coordinates, and append history.
    """
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        tc = coerce_constants(constants)
        if is_xarray(values):
            xr_mod = import_xarray()
            is_ds, reference, selected, vdim = resolve_vertical_dataset_selection(
                values,
                vertical_dim=vertical_dim,
                variables=variables,
                exclude_aux=True,
            )

            coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim = _resolve_da_coord_mode(
                reference,
                vertical_dim=vdim,
                pressure=pressure,
                half_pressures=half_pressures,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                ds_context=values if is_ds else None,
                xr_mod=xr_mod,
            )
            pt_da = _normalize_da_surface_field(p_top, reference, vdim, "p_top", xr_mod)
            pb_da = _normalize_da_surface_field(p_bottom, reference, vdim, "p_bottom", xr_mod)
            hist = format_history_with_constants(
                f"fullpos column_integral divide_by_g={bool(divide_by_g)} skipna={bool(skipna)}",
                tc,
            )

            if not is_ds:
                extra = {}
                if keep_attrs and divide_by_g:
                    u_str = str(reference.attrs.get("units", "")).strip()
                    if u_str in {"kg kg-1", "kg kg**-1", "kg/kg"}:
                        extra["units"] = "kg m-2"
                return _run_column_integral_da(
                    reference,
                    vertical_dim=vdim,
                    coord_mode=coord_mode,
                    ak=ak,
                    bk=bk,
                    ps=ps,
                    p_1d=p_1d,
                    p_obj=p_obj,
                    p_vdim=p_vdim,
                    pt_da=pt_da,
                    pb_da=pb_da,
                    divide_by_g=divide_by_g,
                    skipna=skipna,
                    chunks=chunks,
                    auto_stream=auto_stream,
                    keep_attrs=keep_attrs,
                    xr_mod=xr_mod,
                    extra_attrs=extra,
                    history_entry=hist,
                    constants=tc,
                )

            all_out_dims = list(dict.fromkeys(str(d) for name in selected for d in values[name].dims if d != vdim))
            shared_coords = _build_shared_ds_coords(values, vdim, tuple(all_out_dims), xr_mod)
            data_vars: dict[str, Any] = {}
            for name in selected:
                da = values[name]
                da_ps, da_p_obj, da_pt, da_pb = _align_ds_var_aux(
                    da, reference, vdim, coord_mode, ps, p_1d, p_obj, pt_da, pb_da, xr_mod
                )
                extra = {}
                if keep_attrs and divide_by_g:
                    u_str = str(da.attrs.get("units", "")).strip()
                    if u_str in {"kg kg-1", "kg kg**-1", "kg/kg"}:
                        extra["units"] = "kg m-2"
                out_dims, out_arr, var_attrs = _run_column_integral_da_values(
                    da,
                    vertical_dim=vdim,
                    coord_mode=coord_mode,
                    ak=ak,
                    bk=bk,
                    ps=da_ps,
                    p_1d=p_1d,
                    p_obj=da_p_obj,
                    p_vdim=p_vdim,
                    pt_da=da_pt,
                    pb_da=da_pb,
                    divide_by_g=divide_by_g,
                    skipna=skipna,
                    chunks=chunks,
                    auto_stream=auto_stream,
                    keep_attrs=keep_attrs,
                    extra_attrs=extra,
                    history_entry=hist,
                    constants=tc,
                )
                data_vars[name] = xr_mod.Variable(out_dims, out_arr, var_attrs)

            return _finalize_vertical_dataset(
                xr_mod,
                data_vars,
                shared_coords,
                values.attrs,
                keep_attrs=keep_attrs,
                history_entry=hist,
            )

        arr = np.asarray(values)
        norm_axis = _validate_nd_axis(arr, axis)
        work_dtype = _resolve_work_dtype(arr)
        should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
            arr.shape,
            axis=norm_axis,
            itemsize=work_dtype.itemsize,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=1,
            include_output_3d=False,
        )
        if should_stream:
            return _stream_column_integral(
                arr,
                norm_axis=norm_axis,
                work_dtype=work_dtype,
                pressure=pressure,
                half_pressures=half_pressures,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                p_top=p_top,
                p_bottom=p_bottom,
                divide_by_g=divide_by_g,
                skipna=skipna,
                v_chunk_explicit=v_chunk_explicit,
                constants=tc,
            )

        vals_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(arr, axis, work_dtype)
        nlev = vals_3d.shape[1]
        coord_kw, pt_arg, pb_arg = _resolve_coord_kwargs(
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            norm_axis=norm_axis,
            nlev=nlev,
        )
        out = _native_col_fn("column_integral")(
            vals_3d,
            **coord_kw,
            p_top=pt_arg,
            p_bottom=pb_arg,
            divide_by_g=bool(divide_by_g),
            skipna=bool(skipna),
            constants=tc,
        )
        return _reshape_collapsed(out, outer_shape, inner_shape)


def _build_stream_acc(
    mode: str,
    *,
    norm_axis: int,
    nlev: int,
    other_shape: tuple[int, ...],
    ncol: int,
    work_dtype: np.dtype,
    pressure,
    half_pressures,
    hybrid_coefficients,
    surface_pressure,
    p_top,
    p_bottom,
    divide_by_g: bool,
    skipna: bool,
    constants,
    phis_arg: Any = None,
    has_q: bool = True,
    has_ke: bool = False,
    need_bottom_up: bool = False,
) -> tuple[Any, Any, np.dtype[Any], bool, str]:
    """Construct a ``StreamingColumnIntegralAccumulator`` from NumPy coordinate inputs."""
    mode_count = sum(x is not None for x in (pressure, half_pressures, hybrid_coefficients))
    if mode_count != 1:
        raise ValueError(
            "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
        )
    pt_arg = _prepare_surface_field(p_top, other_shape, ncol, "p_top")
    pb_arg = _prepare_surface_field(p_bottom, other_shape, ncol, "p_bottom")
    ps_arg = _prepare_surface_field(surface_pressure, other_shape, ncol, "surface_pressure")

    p_nd_arr: Any = None
    p_dt: np.dtype[Any] = np.dtype(np.float64)
    is_half = False
    if hybrid_coefficients is not None:
        if ps_arg is None:
            raise ValueError(
                "surface_pressure is required when hybrid_coefficients is provided"
            )
        ak, bk = _parse_hybrid_coeffs(hybrid_coefficients)
        if ak.size != nlev + 1:
            raise ValueError(
                f"hybrid coefficients length {ak.size} must equal nlev + 1 ({nlev + 1})"
            )
        stream_dir = (
            ("top_down" if hybrid_levels_reversed(ak, bk, ps_arg) else "bottom_up")
            if need_bottom_up
            else "top_down"
        )
        acc = _create_column_acc(
            mode,
            coord_mode="hybrid",
            nlev=nlev,
            ncol=ncol,
            ak=ak,
            bk=bk,
            ps_arg=ps_arg,
            phis_arg=phis_arg,
            pt_arg=pt_arg,
            pb_arg=pb_arg,
            constants=constants,
            input_itemsize=work_dtype.itemsize,
            divide_by_g=divide_by_g,
            skipna=skipna,
            has_q=has_q,
            has_ke=has_ke,
        )
        return acc, None, p_dt, False, stream_dir

    is_half = half_pressures is not None
    coord_mode = "p_half" if is_half else "p_full"
    pname = "half_pressures" if is_half else "pressure"
    expected_n = nlev + 1 if is_half else nlev
    p_in = normalize_pressure_input(half_pressures if is_half else pressure)
    p_raw = p_in if is_dataarray(p_in) else np.asarray(p_in)
    if p_raw.ndim == 1:
        if p_raw.size != expected_n:
            raise ValueError(f"{pname} length {p_raw.size} must equal {expected_n}")
        p_1d_arr = np.ascontiguousarray(p_raw, dtype=np.float64)
        stream_dir, reversed_p = _resolve_column_stream_dir(
            coord_mode=coord_mode,
            p_1d=True,
            p_obj=p_1d_arr,
            need_bottom_up=need_bottom_up,
        )
        acc = _create_column_acc(
            mode,
            coord_mode=coord_mode,
            nlev=nlev,
            ncol=ncol,
            ak=None,
            bk=None,
            ps_arg=ps_arg,
            phis_arg=phis_arg,
            p_1d=True,
            p_obj=p_1d_arr,
            pt_arg=pt_arg,
            pb_arg=pb_arg,
            constants=constants,
            input_itemsize=work_dtype.itemsize,
            divide_by_g=divide_by_g,
            skipna=skipna,
            has_q=has_q,
            has_ke=has_ke,
            reversed_p=reversed_p,
        )
        return acc, None, p_dt, is_half, stream_dir

    if p_raw.ndim != len(other_shape) + 1:
        raise ValueError(
            f"{pname} must be 1D or have the same ndim ({len(other_shape) + 1}) as values, got {p_raw.ndim}D"
        )
    p_other = tuple(s for i, s in enumerate(p_raw.shape) if i != norm_axis)
    if p_other != other_shape:
        raise ValueError(
            f"{pname} non-vertical shape {p_other} must match values non-vertical shape {other_shape}"
        )
    if p_raw.shape[norm_axis] != expected_n:
        raise ValueError(
            f"{pname} axis {norm_axis} size {p_raw.shape[norm_axis]} must equal {expected_n}"
        )
    p_nd_arr = p_raw
    p_dt = np.dtype(np.float32) if p_nd_arr.dtype == np.float32 else np.dtype(np.float64)
    stream_dir, reversed_p = _resolve_column_stream_dir(
        coord_mode=coord_mode,
        p_1d=False,
        p_obj=p_nd_arr,
        norm_axis=norm_axis,
        need_bottom_up=need_bottom_up,
    )
    acc = _create_column_acc(
        mode,
        coord_mode=coord_mode,
        nlev=nlev,
        ncol=ncol,
        ak=None,
        bk=None,
        ps_arg=ps_arg,
        phis_arg=phis_arg,
        p_1d=False,
        p_obj=None,
        pt_arg=pt_arg,
        pb_arg=pb_arg,
        constants=constants,
        input_itemsize=work_dtype.itemsize,
        divide_by_g=divide_by_g,
        skipna=skipna,
        has_q=has_q,
        has_ke=has_ke,
        reversed_p=reversed_p,
        direction=stream_dir,
    )
    return acc, p_nd_arr, p_dt, is_half, stream_dir


def _slice_nd_p_chunk(
    p_nd_arr: Any,
    norm_axis: int,
    k_start: int,
    k_stop: int,
    is_half: bool,
    p_dt: np.dtype[Any],
) -> np.ndarray | None:
    if p_nd_arr is None:
        return None
    p_end = k_stop + (1 if is_half else 0)
    p_sl = (slice(None),) * norm_axis + (slice(k_start, p_end),)
    p_chunk = p_nd_arr[p_sl]
    if is_dataarray(p_chunk):
        p_chunk = np.asarray(p_chunk)
    return _view_nd_strided_3d(p_chunk, norm_axis, p_dt)[0]


def _run_nd_stream_pass(
    acc: Any,
    *,
    nlev: int,
    norm_axis: int,
    stream_dir: str,
    v_chunk_explicit: int | None,
    p_nd_arr: Any,
    p_dt: np.dtype[Any],
    is_half: bool,
    step_fn: Callable[[int, int, tuple[slice, ...], np.ndarray | None], None],
) -> Any:
    for k_start, k_stop in _iter_adaptive_vertical_ranges(
        acc,
        nlev=nlev,
        direction=stream_dir,
        explicit_chunk_levels=v_chunk_explicit,
    ):
        v_sl = (slice(None),) * norm_axis + (slice(k_start, k_stop),)
        p_chunk = _slice_nd_p_chunk(p_nd_arr, norm_axis, k_start, k_stop, is_half, p_dt)
        step_fn(k_start, k_stop, v_sl, p_chunk)
    return acc.finalize(consume=True, as_xarray=False)


def _stream_column_integral(
    arr: np.ndarray,
    *,
    norm_axis: int,
    work_dtype: np.dtype,
    pressure,
    half_pressures,
    hybrid_coefficients,
    surface_pressure,
    p_top,
    p_bottom,
    divide_by_g: bool,
    skipna: bool,
    v_chunk_explicit: int | None,
    constants,
) -> np.ndarray:
    """Stream a NumPy column integral slab-by-slab without a full 3D copy."""
    outer_shape = arr.shape[:norm_axis]
    nlev = int(arr.shape[norm_axis])
    inner_shape = arr.shape[norm_axis + 1 :]
    other_shape = outer_shape + inner_shape
    ncol = _prod(other_shape)

    acc, p_nd_arr, p_dt, is_half, stream_dir = _build_stream_acc(
        "generic",
        norm_axis=norm_axis,
        nlev=nlev,
        other_shape=other_shape,
        ncol=ncol,
        work_dtype=work_dtype,
        pressure=pressure,
        half_pressures=half_pressures,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        p_top=p_top,
        p_bottom=p_bottom,
        divide_by_g=divide_by_g,
        skipna=skipna,
        constants=constants,
    )
    native = _run_nd_stream_pass(
        acc,
        nlev=nlev,
        norm_axis=norm_axis,
        stream_dir=stream_dir,
        v_chunk_explicit=v_chunk_explicit,
        p_nd_arr=p_nd_arr,
        p_dt=p_dt,
        is_half=is_half,
        step_fn=lambda ks, ke, v_sl, p_chunk: acc.update_scalar(
            ks, ke, _view_nd_strided_3d(arr[v_sl], norm_axis, work_dtype)[0], p_chunk=p_chunk
        ),
    )
    return _reshape_collapsed(np.asarray(native, dtype=work_dtype), outer_shape, inner_shape)


def _stream_ivt(
    q_arr: np.ndarray,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    *,
    norm_axis: int,
    work_dtype: np.dtype,
    pressure,
    half_pressures,
    hybrid_coefficients,
    surface_pressure,
    p_top,
    p_bottom,
    skipna: bool,
    v_chunk_explicit: int | None,
    constants,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outer_shape = q_arr.shape[:norm_axis]
    nlev = int(q_arr.shape[norm_axis])
    inner_shape = q_arr.shape[norm_axis + 1 :]
    other_shape = outer_shape + inner_shape
    ncol = _prod(other_shape)

    acc, p_nd_arr, p_dt, is_half, stream_dir = _build_stream_acc(
        "ivt",
        norm_axis=norm_axis,
        nlev=nlev,
        other_shape=other_shape,
        ncol=ncol,
        work_dtype=work_dtype,
        pressure=pressure,
        half_pressures=half_pressures,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        p_top=p_top,
        p_bottom=p_bottom,
        divide_by_g=True,
        skipna=skipna,
        constants=constants,
    )
    ru, rv, rm = _run_nd_stream_pass(
        acc,
        nlev=nlev,
        norm_axis=norm_axis,
        stream_dir=stream_dir,
        v_chunk_explicit=v_chunk_explicit,
        p_nd_arr=p_nd_arr,
        p_dt=p_dt,
        is_half=is_half,
        step_fn=lambda ks, ke, v_sl, p_chunk: acc.update_ivt(
            ks,
            ke,
            _view_nd_strided_3d(q_arr[v_sl], norm_axis, work_dtype)[0],
            _view_nd_strided_3d(u_arr[v_sl], norm_axis, work_dtype)[0],
            _view_nd_strided_3d(v_arr[v_sl], norm_axis, work_dtype)[0],
            p_chunk=p_chunk,
        ),
    )
    return (
        _reshape_collapsed(np.asarray(ru, dtype=work_dtype), outer_shape, inner_shape),
        _reshape_collapsed(np.asarray(rv, dtype=work_dtype), outer_shape, inner_shape),
        _reshape_collapsed(np.asarray(rm, dtype=work_dtype), outer_shape, inner_shape),
    )


def _stream_column_energy(
    t_arr: np.ndarray,
    q_arr: np.ndarray | None,
    phi_arr: np.ndarray | None,
    u_arr: np.ndarray | None,
    v_arr: np.ndarray | None,
    *,
    norm_axis: int,
    work_dtype: np.dtype,
    orography_geopotential,
    pressure,
    half_pressures,
    hybrid_coefficients,
    surface_pressure,
    p_top,
    p_bottom,
    skipna: bool,
    v_chunk_explicit: int | None,
    constants,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    outer_shape = t_arr.shape[:norm_axis]
    nlev = int(t_arr.shape[norm_axis])
    inner_shape = t_arr.shape[norm_axis + 1 :]
    other_shape = outer_shape + inner_shape
    ncol = _prod(other_shape)
    orog_arg = _prepare_surface_field(
        orography_geopotential, other_shape, ncol, "orography_geopotential"
    )
    acc, p_nd_arr, p_dt, is_half, stream_dir = _build_stream_acc(
        "column_energy",
        norm_axis=norm_axis,
        nlev=nlev,
        other_shape=other_shape,
        ncol=ncol,
        work_dtype=work_dtype,
        pressure=pressure,
        half_pressures=half_pressures,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        p_top=p_top,
        p_bottom=p_bottom,
        divide_by_g=True,
        skipna=skipna,
        constants=constants,
        phis_arg=orog_arg,
        has_q=q_arr is not None,
        has_ke=u_arr is not None,
        need_bottom_up=phi_arr is None,
    )
    res = _run_nd_stream_pass(
        acc,
        nlev=nlev,
        norm_axis=norm_axis,
        stream_dir=stream_dir,
        v_chunk_explicit=v_chunk_explicit,
        p_nd_arr=p_nd_arr,
        p_dt=p_dt,
        is_half=is_half,
        step_fn=lambda ks, ke, v_sl, p_chunk: acc.update_energy(
            ks,
            ke,
            _view_nd_strided_3d(t_arr[v_sl], norm_axis, work_dtype)[0],
            q=None if q_arr is None else _view_nd_strided_3d(q_arr[v_sl], norm_axis, work_dtype)[0],
            phi=None if phi_arr is None else _view_nd_strided_3d(phi_arr[v_sl], norm_axis, work_dtype)[0],
            u=None if u_arr is None else _view_nd_strided_3d(u_arr[v_sl], norm_axis, work_dtype)[0],
            v=None if v_arr is None else _view_nd_strided_3d(v_arr[v_sl], norm_axis, work_dtype)[0],
            p_chunk=p_chunk,
        ),
    )
    rd_c = _reshape_collapsed(np.asarray(res["dse"], dtype=work_dtype), outer_shape, inner_shape)
    rm_raw = res.get("mse")
    rk_raw = res.get("ke")
    rm_c = None if rm_raw is None else _reshape_collapsed(np.asarray(rm_raw, dtype=work_dtype), outer_shape, inner_shape)
    rk_c = None if rk_raw is None else _reshape_collapsed(np.asarray(rk_raw, dtype=work_dtype), outer_shape, inner_shape)
    return rd_c, rm_c, rk_c


def _can_v_stream_multi(
    *,
    pressure=None,
    half_pressures=None,
    hybrid_coefficients=None,
    coord_mode: str | None = None,
    p_1d: bool = False,
) -> bool:
    if coord_mode is not None:
        return not (coord_mode == "p_full" and not p_1d)
    if hybrid_coefficients is not None or half_pressures is not None:
        return True
    if pressure is not None:
        ndim = getattr(pressure, "ndim", None)
        return (ndim == 1) if isinstance(ndim, int) else (np.asarray(pressure).ndim == 1)
    return True


@overload
def diagnose_tcwv(
    specific_humidity: xr.DataArray | xr.Dataset,
    pressure: ArrayLike | None = ...,
    *,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> xr.DataArray: ...


@overload
def diagnose_tcwv(
    specific_humidity: np.ndarray[Any, Any],
    pressure: ArrayLike | None = ...,
    *,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> NumpyArray: ...


def diagnose_tcwv(
    specific_humidity: FieldLike,
    pressure: ArrayLike | None = None,
    *,
    half_pressures: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    p_top: ScalarOrArray | None = None,
    p_bottom: ScalarOrArray | None = None,
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
) -> NumpyArray | xr.DataArray:
    """Diagnose Total Column Water Vapor ``TCWV = (1/g) * integral q dp`` [``kg m-2``].

    Accepts NumPy arrays (any ``axis``) or ``xarray.DataArray``/``Dataset`` (selecting
    ``'q'``, ``'specific_humidity'``, or ``'hus'``) with native ``float32``/``float64``
    zero-upcast streaming. Optional ``p_top``/``p_bottom`` clip the integration
    bounds; ``constants`` overrides ``g`` and records CF ``history`` provenance.
    """
    tc = coerce_constants(constants)
    if is_xarray(specific_humidity):
        xr_mod = import_xarray()
        ds_ctx = specific_humidity if is_dataset(specific_humidity) else None
        if ds_ctx is not None:
            q_name = _find_dataset_var(ds_ctx, ("q", "Q", "specific_humidity", "hus"))
            if q_name is None:
                raise KeyError("Dataset must contain 'q', 'specific_humidity', or 'hus'")
            q_da = ds_ctx[q_name]
        else:
            assert is_dataarray(specific_humidity)
            q_da = specific_humidity
        q_da, _ = convert_to_si(q_da, "specific_humidity", name="specific_humidity")

        vdim = _detect_vertical_dim(q_da, vertical_dim)
        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim = _resolve_da_coord_mode(
            q_da,
            vertical_dim=vdim,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds_context=ds_ctx,
            xr_mod=xr_mod,
        )
        pt_da = _normalize_da_surface_field(p_top, q_da, vdim, "p_top", xr_mod)
        pb_da = _normalize_da_surface_field(p_bottom, q_da, vdim, "p_bottom", xr_mod)
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            return _run_column_integral_da(
                q_da,
                vertical_dim=vdim,
                coord_mode=coord_mode,
                ak=ak,
                bk=bk,
                ps=ps,
                p_1d=p_1d,
                p_obj=p_obj,
                p_vdim=p_vdim,
                pt_da=pt_da,
                pb_da=pb_da,
                divide_by_g=True,
                skipna=skipna,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                xr_mod=xr_mod,
                out_name="tcwv",
                extra_attrs={
                    "units": "kg m-2",
                    "standard_name": "atmosphere_mass_content_of_water_vapor",
                    "long_name": "Total column water vapor",
                },
                history_entry=format_history_with_constants(
                    f"fullpos diagnose_tcwv skipna={bool(skipna)}",
                    tc,
                ),
                constants=tc,
            )

    specific_humidity, _ = convert_to_si(
        specific_humidity, "specific_humidity", name="specific_humidity"
    )
    arr = np.asarray(specific_humidity)
    norm_axis = _validate_nd_axis(arr, axis)
    work_dtype = _resolve_work_dtype(arr)
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
            arr.shape,
            axis=norm_axis,
            itemsize=work_dtype.itemsize,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=1,
            include_output_3d=False,
            name="diagnose_tcwv",
        )
        if should_stream:
            return _stream_column_integral(
                arr,
                norm_axis=norm_axis,
                work_dtype=work_dtype,
                pressure=pressure,
                half_pressures=half_pressures,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                p_top=p_top,
                p_bottom=p_bottom,
                divide_by_g=True,
                skipna=skipna,
                v_chunk_explicit=v_chunk_explicit,
                constants=tc,
            )

        q_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(arr, axis, work_dtype)
        nlev = q_3d.shape[1]
        coord_kw, pt_arg, pb_arg = _resolve_coord_kwargs(
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            norm_axis=norm_axis,
            nlev=nlev,
        )
        out = _native_col_fn("diagnose_tcwv")(
            q_3d,
            **coord_kw,
            p_top=pt_arg,
            p_bottom=pb_arg,
            skipna=bool(skipna),
            constants=tc,
        )
    return _reshape_collapsed(out, outer_shape, inner_shape)


@overload
def diagnose_ivt(
    specific_humidity: xr.DataArray | xr.Dataset,
    u: ArrayLike | None = ...,
    v: ArrayLike | None = ...,
    *,
    pressure: ArrayLike | None = ...,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> xr.Dataset: ...


@overload
def diagnose_ivt(
    specific_humidity: np.ndarray[Any, Any],
    u: ArrayLike | None = ...,
    v: ArrayLike | None = ...,
    *,
    pressure: ArrayLike | None = ...,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> tuple[NumpyArray, NumpyArray, NumpyArray]: ...


def diagnose_ivt(
    specific_humidity: FieldLike,
    u: ArrayLike | None = None,
    v: ArrayLike | None = None,
    *,
    pressure: ArrayLike | None = None,
    half_pressures: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    p_top: ScalarOrArray | None = None,
    p_bottom: ScalarOrArray | None = None,
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
) -> xr.Dataset | tuple[NumpyArray, NumpyArray, NumpyArray]:
    """Diagnose Integrated Vapor Transport ``(ivt_u, ivt_v, ivt)`` [``kg m-1 s-1``] in one fused pass.

    Computes ``ivt_u = (1/g) * integral (q * u) dp``, ``ivt_v = (1/g) * integral (q * v) dp``,
    and ``ivt = hypot(ivt_u, ivt_v)`` directly from 3D ``(q, u, v)`` tiles without
    materializing intermediate 3D flux or ``dp`` arrays. Returns a 3-tuple of arrays
    for NumPy inputs or an ``xarray.Dataset`` with CF units for xarray inputs.
    """
    tc = coerce_constants(constants)
    if is_xarray(specific_humidity):
        xr_mod = import_xarray()
        ds_ctx = specific_humidity if is_dataset(specific_humidity) else None
        if ds_ctx is not None:
            if u is None:
                u_name = _find_dataset_var(ds_ctx, ("u", "U", "eastward_wind", "ua"))
                if u_name is None:
                    raise KeyError("Dataset must contain 'u' (or pass u=...)")
                u = ds_ctx[u_name]
            if v is None:
                v_name = _find_dataset_var(ds_ctx, ("v", "V", "northward_wind", "va"))
                if v_name is None:
                    raise KeyError("Dataset must contain 'v' (or pass v=...)")
                v = ds_ctx[v_name]
            q_name = _find_dataset_var(ds_ctx, ("q", "Q", "specific_humidity", "hus"))
            if q_name is None:
                raise KeyError("Dataset must contain 'q', 'specific_humidity', or 'hus'")
            q_da = ds_ctx[q_name]
        else:
            if u is None or v is None:
                raise ValueError("u and v are required for diagnose_ivt")
            assert is_dataarray(specific_humidity)
            q_da = specific_humidity

        vdim = _detect_vertical_dim(q_da, vertical_dim)
        u_da = _align_matching_da(u, q_da, vdim, "u", xr_mod)
        v_da = _align_matching_da(v, q_da, vdim, "v", xr_mod)
        q_da, _ = convert_to_si(q_da, "specific_humidity", name="specific_humidity")
        u_da, _ = convert_to_si(u_da, "wind_speed", name="u")
        v_da, _ = convert_to_si(v_da, "wind_speed", name="v")

        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim = _resolve_da_coord_mode(
            q_da,
            vertical_dim=vdim,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds_context=ds_ctx,
            xr_mod=xr_mod,
        )
        pt_da = _normalize_da_surface_field(p_top, q_da, vdim, "p_top", xr_mod)
        pb_da = _normalize_da_surface_field(p_bottom, q_da, vdim, "p_bottom", xr_mod)

        out_dtype = _resolve_work_dtype(q_da, u_da, v_da)
        out_dims = tuple(str(d) for d in q_da.dims if d != vdim)
        out_shape = tuple(q_da.sizes[d] for d in out_dims)

        with _budget_ctx(max_mem), scoped_threads(num_threads):
            should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
                _resolve_vertical_streaming_plan(
                    q_da,
                    vdim=vdim,
                    chunks=chunks,
                    auto_stream=auto_stream,
                    n_3d_fields=3,
                    name="diagnose_ivt",
                )
            )
            can_v_stream = _can_v_stream_multi(coord_mode=coord_mode, p_1d=p_1d)
            if not (should_stream and can_v_stream):
                lead_chunks = _auto_lead_chunks_for_budget(
                    q_da,
                    vdim=vdim,
                    n_3d_fields=3,
                    name="diagnose_ivt",
                    explicit_chunks=lead_chunks,
                    raw_chunks=chunks,
                )
            selections = list(_leading_chunk_selections(q_da, vertical_dim=vdim, chunks=lead_chunks))
            single_chunk = len(selections) == 1
            iu_out = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
            iv_out = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
            im_out = None if single_chunk else np.empty(out_shape, dtype=out_dtype)

            fn = _native_col_fn("diagnose_ivt")
            for selection in selections:
                qb = q_da.isel(selection) if selection else q_da
                ub = u_da.isel(selection) if selection else u_da
                vb = v_da.isel(selection) if selection else v_da
                pt_arg = _flatten_surface(_slice_aligned(pt_da, selection))
                pb_arg = _flatten_surface(_slice_aligned(pb_da, selection))
                if should_stream and can_v_stream:
                    outer_shape, inner_shape, nlev, ncol = _da_block_dims(qb, vdim)
                    ps_sel = _slice_aligned(ps, selection)
                    ps_arg = _flatten_surface(ps_sel) if ps_sel is not None else None
                    acc = _create_column_acc(
                        "ivt",
                        coord_mode=coord_mode,
                        nlev=nlev,
                        ncol=ncol,
                        ak=ak,
                        bk=bk,
                        ps_arg=ps_arg,
                        p_1d=p_1d,
                        p_obj=p_obj,
                        pt_arg=pt_arg,
                        pb_arg=pb_arg,
                        constants=tc,
                        input_itemsize=out_dtype.itemsize,
                        skipna=skipna,
                    )
                    p_blk_base = None if p_1d else _slice_aligned(p_obj, selection)
                    for k_start, k_stop in _iter_adaptive_vertical_ranges(
                        acc,
                        nlev=nlev,
                        direction="top_down",
                        explicit_chunk_levels=v_chunk_explicit,
                        storage_chunk_levels=storage_chunk_levels,
                    ):
                        sl_v = {vdim: slice(k_start, k_stop)}
                        q_s = _view_da_strided_3d(qb.isel(sl_v), vdim, out_dtype)[0]
                        u_s = _view_da_strided_3d(ub.isel(sl_v), vdim, out_dtype)[0]
                        v_s = _view_da_strided_3d(vb.isel(sl_v), vdim, out_dtype)[0]
                        p_chunk = _slice_da_p_chunk(p_blk_base, p_vdim, coord_mode, k_start, k_stop)
                        acc.update_ivt(k_start, k_stop, q_s, u_s, v_s, p_chunk=p_chunk)
                    ru, rv, rm = acc.finalize(consume=True, as_xarray=False)
                    ru = np.asarray(ru, dtype=out_dtype)
                    rv = np.asarray(rv, dtype=out_dtype)
                    rm = np.asarray(rm, dtype=out_dtype)
                else:
                    q_3d, outer_shape, inner_shape = _view_da_strided_3d(qb, vdim, out_dtype)
                    u_3d, _, _ = _view_da_strided_3d(ub, vdim, out_dtype)
                    v_3d, _, _ = _view_da_strided_3d(vb, vdim, out_dtype)
                    coord_kw = _build_coord_kwargs_for_selection(
                        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim, selection
                    )
                    ru, rv, rm = fn(
                        q_3d,
                        u_3d,
                        v_3d,
                        **coord_kw,
                        p_top=pt_arg,
                        p_bottom=pb_arg,
                        skipna=bool(skipna),
                        constants=tc,
                    )
                ru_c = _reshape_collapsed(ru, outer_shape, inner_shape)
                rv_c = _reshape_collapsed(rv, outer_shape, inner_shape)
                rm_c = _reshape_collapsed(rm, outer_shape, inner_shape)
                if single_chunk:
                    iu_out, iv_out, im_out = ru_c, rv_c, rm_c
                else:
                    assert iu_out is not None and iv_out is not None and im_out is not None
                    idx = tuple(selection.get(d, slice(None)) for d in out_dims)
                    iu_out[idx] = ru_c
                    iv_out[idx] = rv_c
                    im_out[idx] = rm_c

        base_attrs = _clean_surface_attrs(q_da.attrs, keep_attrs=keep_attrs)
        base_attrs["vertical_backend"] = "FULLPOS"
        hist = format_history_with_constants(f"fullpos diagnose_ivt skipna={bool(skipna)}", tc)

        def _var_attrs(long_name: str, std_name: str | None = None) -> dict[str, Any]:
            a = dict(base_attrs)
            a["units"] = "kg m-1 s-1"
            a["long_name"] = long_name
            if std_name is not None:
                a["standard_name"] = std_name
            return a

        shared_coords = _build_shared_ds_coords(
            ds_ctx if ds_ctx is not None else q_da, vdim, out_dims, xr_mod
        )
        data_vars = {
            "ivt_u": xr_mod.Variable(
                out_dims,
                iu_out,
                _var_attrs(
                    "Eastward vertically integrated water vapor transport",
                    "atmosphere_eastward_water_vapor_transport",
                ),
            ),
            "ivt_v": xr_mod.Variable(
                out_dims,
                iv_out,
                _var_attrs(
                    "Northward vertically integrated water vapor transport",
                    "atmosphere_northward_water_vapor_transport",
                ),
            ),
            "ivt": xr_mod.Variable(
                out_dims,
                im_out,
                _var_attrs("Vertically integrated water vapor transport magnitude"),
            ),
        }
        return _finalize_vertical_dataset(
            xr_mod,
            data_vars,
            shared_coords,
            ds_ctx.attrs if ds_ctx is not None else q_da.attrs,
            keep_attrs=keep_attrs,
            history_entry=hist,
        )

    if u is None or v is None:
        raise ValueError("u and v are required for diagnose_ivt")
    specific_humidity, _ = convert_to_si(
        specific_humidity, "specific_humidity", name="specific_humidity"
    )
    u, _ = convert_to_si(u, "wind_speed", name="u")
    v, _ = convert_to_si(v, "wind_speed", name="v")
    q_arr = np.asarray(specific_humidity)
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != q_arr.shape or v_arr.shape != q_arr.shape:
        raise ValueError(
            f"u {u_arr.shape} and v {v_arr.shape} must match specific_humidity shape {q_arr.shape}"
        )
    norm_axis = _validate_nd_axis(q_arr, axis)
    work_dtype = _resolve_work_dtype(q_arr, u_arr, v_arr)
    can_v_stream = _can_v_stream_multi(
        pressure=pressure,
        half_pressures=half_pressures,
        hybrid_coefficients=hybrid_coefficients,
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
            q_arr.shape,
            axis=norm_axis,
            itemsize=work_dtype.itemsize,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=3,
            include_output_3d=False,
            name="diagnose_ivt",
        )
        if should_stream and can_v_stream:
            return _stream_ivt(
                q_arr,
                u_arr,
                v_arr,
                norm_axis=norm_axis,
                work_dtype=work_dtype,
                pressure=pressure,
                half_pressures=half_pressures,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                p_top=p_top,
                p_bottom=p_bottom,
                skipna=skipna,
                v_chunk_explicit=v_chunk_explicit,
                constants=tc,
            )

        q_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(q_arr, axis, work_dtype)
        u_3d, _, _, _ = _view_nd_strided_3d(u_arr, axis, work_dtype)
        v_3d, _, _, _ = _view_nd_strided_3d(v_arr, axis, work_dtype)
        nlev = q_3d.shape[1]
        coord_kw, pt_arg, pb_arg = _resolve_coord_kwargs(
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            norm_axis=norm_axis,
            nlev=nlev,
        )
        ru, rv, rm = _native_col_fn("diagnose_ivt")(
            q_3d,
            u_3d,
            v_3d,
            **coord_kw,
            p_top=pt_arg,
            p_bottom=pb_arg,
            skipna=bool(skipna),
            constants=tc,
        )
    return (
        _reshape_collapsed(ru, outer_shape, inner_shape),
        _reshape_collapsed(rv, outer_shape, inner_shape),
        _reshape_collapsed(rm, outer_shape, inner_shape),
    )


def _validate_ke_inputs(u: Any, v: Any, include_ke: bool | None) -> tuple[Any, Any]:
    if include_ke is False:
        return None, None
    if (u is None) != (v is None):
        raise ValueError("u and v must both be provided together to compute kinetic energy")
    if include_ke is True and (u is None or v is None):
        raise ValueError("include_ke=True requires both u and v")
    return u, v


def _pack_energy_result(
    dse_c: np.ndarray,
    mse_c: np.ndarray | None,
    ke_c: np.ndarray | None,
) -> np.ndarray | tuple[np.ndarray, ...]:
    if mse_c is not None and ke_c is not None:
        return (dse_c, mse_c, ke_c)
    if mse_c is not None:
        return (dse_c, mse_c)
    if ke_c is not None:
        return (dse_c, ke_c)
    return dse_c


@overload
def diagnose_column_energy(
    temperature: xr.DataArray | xr.Dataset,
    specific_humidity: ArrayLike | None = ...,
    *,
    u: ArrayLike | None = ...,
    v: ArrayLike | None = ...,
    geopotential: ArrayLike | None = ...,
    orography_geopotential: ArrayLike | None = ...,
    pressure: ArrayLike | None = ...,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    include_ke: bool | None = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> xr.Dataset: ...


@overload
def diagnose_column_energy(
    temperature: np.ndarray[Any, Any],
    specific_humidity: ArrayLike | None = ...,
    *,
    u: ArrayLike | None = ...,
    v: ArrayLike | None = ...,
    geopotential: ArrayLike | None = ...,
    orography_geopotential: ArrayLike | None = ...,
    pressure: ArrayLike | None = ...,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    include_ke: bool | None = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    max_mem: int | float | str | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> NumpyArray | tuple[NumpyArray, ...]: ...


def diagnose_column_energy(
    temperature: FieldLike,
    specific_humidity: ArrayLike | None = None,
    *,
    u: ArrayLike | None = None,
    v: ArrayLike | None = None,
    geopotential: ArrayLike | None = None,
    orography_geopotential: ArrayLike | None = None,
    pressure: ArrayLike | None = None,
    half_pressures: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    p_top: ScalarOrArray | None = None,
    p_bottom: ScalarOrArray | None = None,
    include_ke: bool | None = None,
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
) -> xr.Dataset | NumpyArray | tuple[NumpyArray, ...]:
    """Diagnose column-integrated Dry/Moist Static Energy and optional Kinetic Energy [``J m-2``].

    Uses OpenIFS CY49R1 ``YOMCST`` constants (``RCPD``, ``RLVTT``, ``RG``). When
    ``geopotential`` is omitted, hydrostatic geopotential ``Phi_k`` is integrated on the
    fly inside each cache-resident tile (``GPHPRE`` + ``GPGEO``) starting from
    ``orography_geopotential`` (default ``0.0``) with zero 3D ``Phi`` allocation.
    """
    tc = coerce_constants(constants)
    if is_xarray(temperature):
        xr_mod = import_xarray()
        ds_ctx = temperature if is_dataset(temperature) else None
        if ds_ctx is not None:
            t_name = _find_dataset_var(ds_ctx, ("t", "T", "temperature", "ta"))
            if t_name is None:
                raise KeyError("Dataset must contain 't', 'T', 'temperature', or 'ta'")
            t_da = ds_ctx[t_name]
            vdim = _detect_vertical_dim(t_da, vertical_dim)
            if specific_humidity is None:
                q_name = _find_dataset_var(ds_ctx, ("q", "Q", "specific_humidity", "hus"))
                if q_name is not None and vdim in ds_ctx[q_name].dims:
                    specific_humidity = ds_ctx[q_name]
            if geopotential is None:
                z_name = _find_dataset_var(ds_ctx, ("z", "geopotential", "phi"))
                if z_name is not None and vdim in ds_ctx[z_name].dims:
                    geopotential = ds_ctx[z_name]
            if orography_geopotential is None and geopotential is None:
                for oc in ("z", "orog", "orography_geopotential", "phis", "PHIS", "fis"):
                    if oc in ds_ctx.data_vars and vdim not in ds_ctx[oc].dims:
                        orography_geopotential = ds_ctx[oc]
                        break
            if include_ke is not False and u is None and v is None:
                u_name = _find_dataset_var(ds_ctx, ("u", "U", "eastward_wind", "ua"))
                v_name = _find_dataset_var(ds_ctx, ("v", "V", "northward_wind", "va"))
                if u_name is not None and v_name is not None:
                    if vdim in ds_ctx[u_name].dims and vdim in ds_ctx[v_name].dims:
                        u = ds_ctx[u_name]
                        v = ds_ctx[v_name]
        else:
            assert is_dataarray(temperature)
            t_da = temperature
            vdim = _detect_vertical_dim(t_da, vertical_dim)

        u, v = _validate_ke_inputs(u, v, include_ke)

        q_da = (
            None
            if specific_humidity is None
            else _align_matching_da(specific_humidity, t_da, vdim, "specific_humidity", xr_mod)
        )
        phi_da = (
            None
            if geopotential is None
            else _align_matching_da(geopotential, t_da, vdim, "geopotential", xr_mod)
        )
        u_da = None if u is None else _align_matching_da(u, t_da, vdim, "u", xr_mod)
        v_da = None if v is None else _align_matching_da(v, t_da, vdim, "v", xr_mod)
        t_da, _ = convert_to_si(t_da, "temperature", name="temperature")
        if q_da is not None:
            q_da, _ = convert_to_si(q_da, "specific_humidity", name="specific_humidity")
        if phi_da is not None:
            phi_da, _ = convert_to_si(phi_da, "geopotential", name="geopotential")
        if u_da is not None:
            u_da, _ = convert_to_si(u_da, "wind_speed", name="u")
        if v_da is not None:
            v_da, _ = convert_to_si(v_da, "wind_speed", name="v")

        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim = _resolve_da_coord_mode(
            t_da,
            vertical_dim=vdim,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds_context=ds_ctx,
            xr_mod=xr_mod,
        )
        orog_da = _normalize_da_surface_field(
            orography_geopotential, t_da, vdim, "orography_geopotential", xr_mod
        )
        if orog_da is not None:
            orog_da, _ = convert_to_si(orog_da, "geopotential", name="orography_geopotential")
        pt_da = _normalize_da_surface_field(p_top, t_da, vdim, "p_top", xr_mod)
        pb_da = _normalize_da_surface_field(p_bottom, t_da, vdim, "p_bottom", xr_mod)

        out_dtype = _resolve_work_dtype(t_da, q_da, phi_da, u_da, v_da)
        out_dims = tuple(str(d) for d in t_da.dims if d != vdim)
        out_shape = tuple(t_da.sizes[d] for d in out_dims)
        n_3d = 1 + int(q_da is not None) + int(phi_da is not None) + 2 * int(u_da is not None)

        with _budget_ctx(max_mem), scoped_threads(num_threads):
            should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
                _resolve_vertical_streaming_plan(
                    t_da,
                    vdim=vdim,
                    chunks=chunks,
                    auto_stream=auto_stream,
                    n_3d_fields=n_3d,
                    name="diagnose_column_energy",
                )
            )
            can_v_stream = _can_v_stream_multi(coord_mode=coord_mode, p_1d=p_1d)
            if not (should_stream and can_v_stream):
                lead_chunks = _auto_lead_chunks_for_budget(
                    t_da,
                    vdim=vdim,
                    n_3d_fields=n_3d,
                    name="diagnose_column_energy",
                    explicit_chunks=lead_chunks,
                    raw_chunks=chunks,
                )
            selections = list(_leading_chunk_selections(t_da, vertical_dim=vdim, chunks=lead_chunks))
            single_chunk = len(selections) == 1
            dse_out = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
            mse_out = None if (single_chunk or q_da is None) else np.empty(out_shape, dtype=out_dtype)
            ke_out = None if (single_chunk or u_da is None) else np.empty(out_shape, dtype=out_dtype)

            fn = _native_col_fn("diagnose_column_energy")
            for selection in selections:
                tb = t_da.isel(selection) if selection else t_da
                qb = None if q_da is None else (q_da.isel(selection) if selection else q_da)
                pb = None if phi_da is None else (phi_da.isel(selection) if selection else phi_da)
                ub = None if u_da is None else (u_da.isel(selection) if selection else u_da)
                vb = None if v_da is None else (v_da.isel(selection) if selection else v_da)
                orog_arg = _flatten_surface(_slice_aligned(orog_da, selection))
                pt_arg = _flatten_surface(_slice_aligned(pt_da, selection))
                pb_arg = _flatten_surface(_slice_aligned(pb_da, selection))
                if should_stream and can_v_stream:
                    outer_shape, inner_shape, nlev, ncol = _da_block_dims(tb, vdim)
                    ps_sel = _slice_aligned(ps, selection)
                    ps_arg = _flatten_surface(ps_sel) if ps_sel is not None else None
                    p_blk_base = None if p_1d else _slice_aligned(p_obj, selection)
                    stream_dir, reversed_p = _resolve_column_stream_dir(
                        coord_mode=coord_mode,
                        p_1d=p_1d,
                        p_obj=p_obj if p_1d else p_blk_base,
                        p_vdim=p_vdim,
                        need_bottom_up=phi_da is None,
                        hybrid_reversed=(
                            coord_mode == "hybrid" and hybrid_levels_reversed(ak, bk, ps_arg)
                        ),
                    )
                    acc = _create_column_acc(
                        "column_energy",
                        coord_mode=coord_mode,
                        nlev=nlev,
                        ncol=ncol,
                        ak=ak,
                        bk=bk,
                        ps_arg=ps_arg,
                        phis_arg=orog_arg,
                        p_1d=p_1d,
                        p_obj=p_obj,
                        pt_arg=pt_arg,
                        pb_arg=pb_arg,
                        constants=tc,
                        input_itemsize=out_dtype.itemsize,
                        skipna=skipna,
                        has_q=qb is not None,
                        has_ke=ub is not None,
                        reversed_p=reversed_p,
                        direction=stream_dir,
                    )
                    for k_start, k_stop in _iter_adaptive_vertical_ranges(
                        acc,
                        nlev=nlev,
                        direction=stream_dir,
                        explicit_chunk_levels=v_chunk_explicit,
                        storage_chunk_levels=storage_chunk_levels,
                    ):
                        sl_v = {vdim: slice(k_start, k_stop)}
                        t_s = _view_da_strided_3d(tb.isel(sl_v), vdim, out_dtype)[0]
                        q_s = None if qb is None else _view_da_strided_3d(qb.isel(sl_v), vdim, out_dtype)[0]
                        phi_s = None if pb is None else _view_da_strided_3d(pb.isel(sl_v), vdim, out_dtype)[0]
                        u_s = None if ub is None else _view_da_strided_3d(ub.isel(sl_v), vdim, out_dtype)[0]
                        v_s = None if vb is None else _view_da_strided_3d(vb.isel(sl_v), vdim, out_dtype)[0]
                        p_chunk = _slice_da_p_chunk(p_blk_base, p_vdim, coord_mode, k_start, k_stop)
                        acc.update_energy(k_start, k_stop, t_s, q=q_s, phi=phi_s, u=u_s, v=v_s, p_chunk=p_chunk)
                    res = acc.finalize(consume=True, as_xarray=False)
                    rd = np.asarray(res["dse"], dtype=out_dtype)
                    rm = None if res.get("mse") is None else np.asarray(res["mse"], dtype=out_dtype)
                    rk = None if res.get("ke") is None else np.asarray(res["ke"], dtype=out_dtype)
                else:
                    t_3d, outer_shape, inner_shape = _view_da_strided_3d(tb, vdim, out_dtype)
                    q_3d = None if qb is None else _view_da_strided_3d(qb, vdim, out_dtype)[0]
                    phi_3d = None if pb is None else _view_da_strided_3d(pb, vdim, out_dtype)[0]
                    u_3d = None if ub is None else _view_da_strided_3d(ub, vdim, out_dtype)[0]
                    v_3d = None if vb is None else _view_da_strided_3d(vb, vdim, out_dtype)[0]
                    coord_kw = _build_coord_kwargs_for_selection(
                        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim, selection
                    )
                    rd, rm, rk = fn(
                        t_3d,
                        q_3d,
                        phi=phi_3d,
                        u=u_3d,
                        v=v_3d,
                        orog=orog_arg,
                        **coord_kw,
                        p_top=pt_arg,
                        p_bottom=pb_arg,
                        skipna=bool(skipna),
                        constants=tc,
                    )
                rd_c = _reshape_collapsed(rd, outer_shape, inner_shape)
                rm_c = None if rm is None else _reshape_collapsed(rm, outer_shape, inner_shape)
                rk_c = None if rk is None else _reshape_collapsed(rk, outer_shape, inner_shape)
                if single_chunk:
                    dse_out, mse_out, ke_out = rd_c, rm_c, rk_c
                else:
                    assert dse_out is not None
                    idx = tuple(selection.get(d, slice(None)) for d in out_dims)
                    dse_out[idx] = rd_c
                    if mse_out is not None and rm_c is not None:
                        mse_out[idx] = rm_c
                    if ke_out is not None and rk_c is not None:
                        ke_out[idx] = rk_c

        base_attrs = _clean_surface_attrs(t_da.attrs, keep_attrs=keep_attrs)
        base_attrs["vertical_backend"] = "FULLPOS"
        hist = format_history_with_constants(
            f"fullpos diagnose_column_energy hydrostatic_phi={phi_da is None} "
            f"ke={u_da is not None} skipna={bool(skipna)}",
            tc,
        )

        def _e_attrs(long_name: str) -> dict[str, Any]:
            a = dict(base_attrs)
            a["units"] = "J m-2"
            a["long_name"] = long_name
            return a

        shared_coords = _build_shared_ds_coords(
            ds_ctx if ds_ctx is not None else t_da, vdim, out_dims, xr_mod
        )
        data_vars: dict[str, Any] = {
            "dse": xr_mod.Variable(
                out_dims,
                dse_out,
                _e_attrs("Vertically integrated dry static energy"),
            )
        }
        if mse_out is not None:
            data_vars["mse"] = xr_mod.Variable(
                out_dims,
                mse_out,
                _e_attrs("Vertically integrated moist static energy"),
            )
        if ke_out is not None:
            data_vars["ke"] = xr_mod.Variable(
                out_dims,
                ke_out,
                _e_attrs("Vertically integrated kinetic energy"),
            )
        return _finalize_vertical_dataset(
            xr_mod,
            data_vars,
            shared_coords,
            ds_ctx.attrs if ds_ctx is not None else t_da.attrs,
            keep_attrs=keep_attrs,
            history_entry=hist,
        )

    u, v = _validate_ke_inputs(u, v, include_ke)

    temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
    if specific_humidity is not None:
        specific_humidity, _ = convert_to_si(
            specific_humidity, "specific_humidity", name="specific_humidity"
        )
    if geopotential is not None:
        geopotential, _ = convert_to_si(geopotential, "geopotential", name="geopotential")
    if u is not None:
        u, _ = convert_to_si(u, "wind_speed", name="u")
    if v is not None:
        v, _ = convert_to_si(v, "wind_speed", name="v")
    if orography_geopotential is not None:
        orography_geopotential, _ = convert_to_si(
            orography_geopotential, "geopotential", name="orography_geopotential"
        )

    t_arr = np.asarray(temperature)
    q_arr = None if specific_humidity is None else np.asarray(specific_humidity)
    phi_arr = None if geopotential is None else np.asarray(geopotential)
    u_arr = None if u is None else np.asarray(u)
    v_arr = None if v is None else np.asarray(v)
    for name, other in (
        ("specific_humidity", q_arr),
        ("geopotential", phi_arr),
        ("u", u_arr),
        ("v", v_arr),
    ):
        if other is not None and other.shape != t_arr.shape:
            raise ValueError(f"{name} shape {other.shape} must match temperature shape {t_arr.shape}")
    norm_axis = _validate_nd_axis(t_arr, axis)
    work_dtype = _resolve_work_dtype(t_arr, q_arr, phi_arr, u_arr, v_arr)
    n_3d = 1 + int(q_arr is not None) + int(phi_arr is not None) + 2 * int(u_arr is not None)
    can_v_stream = _can_v_stream_multi(
        pressure=pressure,
        half_pressures=half_pressures,
        hybrid_coefficients=hybrid_coefficients,
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
            t_arr.shape,
            axis=norm_axis,
            itemsize=work_dtype.itemsize,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=n_3d,
            include_output_3d=False,
            name="diagnose_column_energy",
        )
        if should_stream and can_v_stream:
            dse_c, mse_c, ke_c = _stream_column_energy(
                t_arr,
                q_arr,
                phi_arr,
                u_arr,
                v_arr,
                norm_axis=norm_axis,
                work_dtype=work_dtype,
                orography_geopotential=orography_geopotential,
                pressure=pressure,
                half_pressures=half_pressures,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                p_top=p_top,
                p_bottom=p_bottom,
                skipna=skipna,
                v_chunk_explicit=v_chunk_explicit,
                constants=tc,
            )
            return _pack_energy_result(dse_c, mse_c, ke_c)

        t_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(t_arr, axis, work_dtype)
        nlev = t_3d.shape[1]
        q_3d = None if q_arr is None else _view_nd_strided_3d(q_arr, axis, work_dtype)[0]
        phi_3d = None if phi_arr is None else _view_nd_strided_3d(phi_arr, axis, work_dtype)[0]
        u_3d = None if u_arr is None else _view_nd_strided_3d(u_arr, axis, work_dtype)[0]
        v_3d = None if v_arr is None else _view_nd_strided_3d(v_arr, axis, work_dtype)[0]
        other_shape = outer_shape + inner_shape
        ncol = _prod(other_shape)

        coord_kw, pt_arg, pb_arg = _resolve_coord_kwargs(
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            norm_axis=norm_axis,
            nlev=nlev,
        )
        orog_arg = _prepare_surface_field(
            orography_geopotential, other_shape, ncol, "orography_geopotential"
        )
        rd, rm, rk = _native_col_fn("diagnose_column_energy")(
            t_3d,
            q_3d,
            phi=phi_3d,
            u=u_3d,
            v=v_3d,
            orog=orog_arg,
            **coord_kw,
            p_top=pt_arg,
            p_bottom=pb_arg,
            skipna=bool(skipna),
            constants=tc,
        )
    dse_c = _reshape_collapsed(rd, outer_shape, inner_shape)
    mse_c = None if rm is None else _reshape_collapsed(rm, outer_shape, inner_shape)
    ke_c = None if rk is None else _reshape_collapsed(rk, outer_shape, inner_shape)
    return _pack_energy_result(dse_c, mse_c, ke_c)


__all__ = [
    "column_integral",
    "diagnose_column_energy",
    "diagnose_ivt",
    "diagnose_tcwv",
]
