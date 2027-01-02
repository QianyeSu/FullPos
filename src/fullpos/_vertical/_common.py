"""Shared pressure-unit and surface-pressure normalization helpers for vertical wrappers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .._units import (
    convert_to_si,
    is_pint_dataarray,
    is_pint_quantity,
    resolve_unit_conversion,
)
from .._xarray_compat import is_dataarray
from ..errors import FullposDimensionError
from ._hybrid import _normalize_surface_pressure, _pressure_unit_scale_to_pa
from ._shape_utils import (
    dim_sizes_equal,
    is_unknown_size,
    shape_has_unknown,
    shapes_equal,
)

if TYPE_CHECKING:
    import xarray as xr

_STANDARD_HORIZ_DIM_NAMES = frozenset(
    {
        "lat",
        "latitude",
        "lon",
        "longitude",
        "y",
        "x",
        "rlat",
        "rlon",
        "j",
        "i",
        "target_y",
        "target_x",
        "panel",
        "face",
        "nf",
        "Ydim",
        "Xdim",
    }
)
_CUBED_SPHERE_DIM_TRIPLES: tuple[tuple[str, str, str], ...] = (
    ("panel", "y", "x"),
    ("face", "y", "x"),
    ("nf", "Ydim", "Xdim"),
)
_STANDARD_VERT_DIM_NAMES = frozenset(
    {
        "level",
        "lev",
        "hybrid",
        "model_level",
        "isobaricInhPa",
        "isobaricInPa",
        "plev",
        "pressure",
        "z",
        "depth",
        "eta",
        "sigma",
        "half_level",
        "level_half",
        "hybrid_half",
        "ilev",
    }
)

pressure_unit_scale_to_pa = _pressure_unit_scale_to_pa


def resolve_pressure_scale_to_pa(
    p_da: Any, *, dim_name: str | None = None
) -> float | None:
    """Resolve multiplicative factor to convert a pressure coordinate or DataArray to Pa."""
    attrs = getattr(p_da, "attrs", {}) or {}
    units = attrs.get("units")
    scale = _pressure_unit_scale_to_pa(units)
    if scale is not None:
        return scale
    if units is not None and (not isinstance(units, str) or units.strip()):
        label = str(getattr(p_da, "name", None) or dim_name or "pressure")
        resolved_scale, _ = resolve_unit_conversion(units, "pressure", name=label)
        return resolved_scale
    name_str = str(getattr(p_da, "name", "") or "")
    dims = tuple(getattr(p_da, "dims", ()) or ())
    if (
        dim_name == "isobaricInhPa"
        or name_str == "isobaricInhPa"
        or (len(dims) == 1 and str(dims[0]) == "isobaricInhPa")
    ):
        return 100.0
    return None


def pressure_coord_in_pa(
    coord: xr.DataArray, dim_name: str | None = None
) -> np.ndarray:
    """Extract 1-D pressure values in Pa (auto-converting hPa/mb/hectopascal coordinates)."""
    if is_pint_dataarray(coord):
        coord, _ = convert_to_si(
            coord,
            "pressure",
            name=str(getattr(coord, "name", None) or dim_name or "pressure"),
        )
    vals = np.asarray(coord.values, dtype=np.float64).reshape(-1)
    scale = resolve_pressure_scale_to_pa(coord, dim_name=dim_name)
    if scale is not None and scale != 1.0:
        vals = vals * scale
    return np.ascontiguousarray(vals, dtype=np.float64)


def pressure_to_pa_da(
    p_da: xr.DataArray,
    *,
    dim_name: str | None = None,
    update_attrs: bool = True,
) -> xr.DataArray:
    """Convert a pressure DataArray to Pa lazily when pressure units are non-Pa."""
    if is_pint_dataarray(p_da):
        out, _ = convert_to_si(
            p_da,
            "pressure",
            name=str(getattr(p_da, "name", None) or dim_name or "pressure"),
            update_attrs=update_attrs,
        )
        return out
    scale = resolve_pressure_scale_to_pa(p_da, dim_name=dim_name)
    if scale is None or scale == 1.0:
        return p_da
    scale_dtype = (
        np.float32 if getattr(p_da, "dtype", None) == np.float32 else np.float64
    )
    out = p_da * np.asarray(scale, dtype=scale_dtype)
    if hasattr(p_da, "name"):
        out.name = p_da.name
    if update_attrs:
        attrs = dict(getattr(p_da, "attrs", {}) or {})
        attrs["units"] = "Pa"
        out.attrs = attrs
    return out


def _infer_1d_dim_name(p_da: Any, dim_name: str | None) -> str | None:
    if dim_name is not None:
        return dim_name
    if getattr(p_da, "ndim", 0) == 1:
        dims = getattr(p_da, "dims", ())
        if dims:
            return str(dims[0])
    return None


def pressure_to_pa_obj(p_da: Any, *, dim_name: str | None = None) -> Any:
    """Convert 1-D pressure DataArray/coord to an ndarray in Pa, or N-D DataArray lazily to Pa."""
    if is_pint_quantity(p_da):
        mag, _ = convert_to_si(p_da, "pressure", name=dim_name or "pressure")
        return mag
    eff_dim = _infer_1d_dim_name(p_da, dim_name)
    if getattr(p_da, "ndim", 0) <= 1:
        if is_pint_dataarray(p_da):
            p_da, _ = convert_to_si(
                p_da,
                "pressure",
                name=str(getattr(p_da, "name", None) or eff_dim or "pressure"),
            )
        vals = np.asarray(p_da.values)
        scale = resolve_pressure_scale_to_pa(p_da, dim_name=eff_dim)
        if scale is not None and scale != 1.0:
            scale_dtype = np.float32 if vals.dtype == np.float32 else np.float64
            return vals * np.asarray(scale, dtype=scale_dtype)
        return vals
    return pressure_to_pa_da(p_da, dim_name=eff_dim)


def normalize_pressure_input(p: Any, *, dim_name: str | None = None) -> Any:
    """Convert DataArray or Pint pressure input to Pa; pass raw arrays through."""
    if is_pint_quantity(p):
        mag, _ = convert_to_si(p, "pressure", name=dim_name or "pressure")
        return mag
    if is_dataarray(p):
        return pressure_to_pa_obj(p, dim_name=dim_name)
    return p


def pressure_array_in_pa(
    val: Any,
    *,
    dim_name: str | None = None,
    dtype: Any = np.float64,
    ravel: bool = False,
) -> np.ndarray:
    """Convert a DataArray or array-like pressure field to a C-contiguous ndarray in Pa."""
    arr = np.asarray(normalize_pressure_input(val, dim_name=dim_name))
    dt = np.dtype(dtype) if dtype is not None else arr.dtype
    if ravel:
        return np.ascontiguousarray(arr, dtype=dt).reshape(-1)
    return (
        arr
        if (arr.dtype == dt and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=dt)
    )


def normalize_surface_pressure_to_pa(
    ps: Any,
    *,
    allow_lnsp: bool = True,
    update_attrs: bool = True,
    name: str = "surface_pressure",
) -> Any:
    """Normalize ``lnsp``, Pint, or non-Pa DataArray surface pressure to Pa (pass-through for arrays)."""
    if is_pint_quantity(ps):
        mag, _ = convert_to_si(ps, "pressure", name=name)
        return mag
    if is_dataarray(ps):
        return _normalize_surface_pressure(
            ps,
            update_attrs=update_attrs,
            allow_lnsp=allow_lnsp,
        )
    return ps


_STANDARD_HORIZ_DIM_PAIRS: tuple[tuple[str, str], ...] = (
    ("latitude", "longitude"),
    ("lat", "lon"),
    ("y", "x"),
    ("j", "i"),
    ("target_y", "target_x"),
)
_FLAT_HORIZ_DIM_CANDIDATES: tuple[str, ...] = (
    "values",
    "points",
    "cell",
    "cells",
    "node",
    "nodes",
    "pixel",
    "pixels",
    "rgrid",
)


def _extract_da_horiz_dims_by_shape(
    da: xr.DataArray,
    expected_shape: tuple[Any, ...],
) -> tuple[tuple[str, ...], list[str]]:
    """Identify horizontal dims from shape and standard names without importing ``fullpos.grids``."""
    hndim = len(expected_shape)
    if hndim == 1:
        size = expected_shape[0]
        for dim in (*_FLAT_HORIZ_DIM_CANDIDATES, *da.dims):
            if dim in da.dims and dim_sizes_equal(da.sizes[dim], size):
                dim_s = str(dim)
                return (dim_s,), [str(d) for d in da.dims if d != dim]
        raise ValueError(
            f"could not find 1D horizontal dimension of size {size} in {da.dims}"
        )

    if hndim == 2:
        for d0, d1 in _STANDARD_HORIZ_DIM_PAIRS:
            if (
                d0 in da.dims
                and d1 in da.dims
                and shapes_equal((da.sizes[d0], da.sizes[d1]), expected_shape)
            ):
                return (d0, d1), [str(d) for d in da.dims if d not in (d0, d1)]
        if da.ndim >= 2 and shapes_equal(da.shape[-2:], expected_shape):
            hdims = (str(da.dims[-2]), str(da.dims[-1]))
            return hdims, [str(d) for d in da.dims if str(d) not in hdims]
        raise ValueError(
            f"could not identify 2D horizontal dims of shape {expected_shape} in {da.dims}"
        )

    if da.ndim >= hndim and shapes_equal(da.shape[-hndim:], expected_shape):
        hdims_n = tuple(str(d) for d in da.dims[-hndim:])
        return hdims_n, [str(d) for d in da.dims if d not in hdims_n]
    raise ValueError(
        f"could not identify {hndim}D horizontal dims of shape {expected_shape} in {da.dims}"
    )


def _extract_horiz_dims_dispatch(
    da: xr.DataArray,
    *,
    expected_shape: tuple[Any, ...],
    grid: Any = None,
) -> tuple[tuple[str, ...], list[str]]:
    """Use the grid-free shape matcher when ``grid is None`` to keep ``fullpos.grids`` unloaded."""
    if grid is None:
        return _extract_da_horiz_dims_by_shape(da, expected_shape)
    from ..interpolation._grid_utils import _extract_da_horiz_dims

    return _extract_da_horiz_dims(da, grid=grid, expected_shape=expected_shape)


def _drop_dims_lazy(da: xr.DataArray, drop_dims: tuple[str, ...]) -> xr.DataArray:
    """Drop ``drop_dims`` lazily via index-0 selection without computing Dask arrays."""
    sel = {
        d: 0
        for d in drop_dims
        if d in da.dims and not is_unknown_size(da.sizes[d]) and int(da.sizes[d]) > 0
    }
    return da.isel(sel) if sel else da


def extract_non_vertical_horiz_dims(
    da: xr.DataArray,
    *,
    vdim: str | None,
    expected_shape: tuple[Any, ...],
    grid: Any = None,
    allow_flat_npoints: bool = True,
    exclude_dims: tuple[str, ...] = (),
) -> tuple[tuple[str, ...], list[str]]:
    """Extract canonical horizontal dims from ``da`` excluding ``vdim`` and ``exclude_dims``."""
    to_drop = tuple(
        d for d in ((vdim,) if vdim is not None else ()) + exclude_dims if d in da.dims
    )
    non_v = _drop_dims_lazy(da, to_drop)
    try:
        hdims, lead_dims = _extract_horiz_dims_dispatch(
            non_v, grid=grid, expected_shape=expected_shape
        )
        return hdims, lead_dims
    except ValueError:
        if (
            allow_flat_npoints
            and len(expected_shape) > 1
            and not shape_has_unknown(expected_shape)
        ):
            npoints = 1
            for s in expected_shape:
                npoints *= int(s)
            hdims, lead_dims = _extract_horiz_dims_dispatch(
                non_v, expected_shape=(npoints,)
            )
            return hdims, lead_dims
        raise


def align_surface_da_canonical(
    val: Any,
    expected_shape: tuple[Any, ...],
    *,
    grid: Any = None,
) -> Any:
    """Lazily transpose a 2D+ ``DataArray`` surface field to canonical horizontal order."""
    if val is None or not is_dataarray(val):
        return val
    if val.ndim < 2 or val.ndim != len(expected_shape):
        return val

    if (
        len(expected_shape) >= 3
        and dim_sizes_equal(expected_shape[-3], 6)
        and not is_unknown_size(expected_shape[-2])
        and dim_sizes_equal(expected_shape[-2], expected_shape[-1])
    ):
        cs_shape = expected_shape[-3:]
        for cands in _CUBED_SPHERE_DIM_TRIPLES:
            if all(d in val.dims for d in cands) and shapes_equal(
                tuple(val.sizes[d] for d in cands), cs_shape
            ):
                lead = [str(d) for d in val.dims if str(d) not in cands]
                if shapes_equal(tuple(val.sizes[d] for d in lead), expected_shape[:-3]):
                    target = (*lead, *cands)
                    return (
                        val
                        if tuple(str(d) for d in val.dims) == target
                        else val.transpose(*target)
                    )

    horiz_tail = expected_shape[-2:]
    try:
        raw_hdims, raw_lead = _extract_horiz_dims_dispatch(
            val, grid=grid, expected_shape=horiz_tail
        )
    except ValueError:
        return val
    if not shapes_equal(tuple(val.sizes[d] for d in raw_lead), expected_shape[:-2]):
        return val
    target_dims = (*raw_lead, *raw_hdims)
    return (
        val
        if tuple(str(d) for d in val.dims) == target_dims
        else val.transpose(*target_dims)
    )


def _coords_equal_1d(tv: np.ndarray, av: np.ndarray) -> bool:
    if tv.shape != av.shape:
        return False
    if tv.dtype.kind in ("f", "c") and av.dtype.kind in ("f", "c"):
        return bool(np.array_equal(tv, av, equal_nan=True))
    return bool(np.array_equal(tv, av))


def align_shared_1d_coords(
    val: Any,
    template: Any,
    shared_dims: tuple[str, ...],
    *,
    label: str = "auxiliary DataArray",
    ref_label: str = "template",
) -> Any:
    """Validate and lazily align shared 1D coordinates of ``val`` to ``template``."""
    t_sizes = template.sizes
    v_sizes = val.sizes
    t_coords = template.coords
    v_coords = val.coords
    t_vars = t_coords.variables
    v_vars = v_coords.variables

    slice_indexers: dict[str, slice] = {}
    perm_indexers: list[tuple[str, list[int]]] = []

    for d in shared_dims:
        t_size = t_sizes.get(d)
        v_size = v_sizes[d]
        if (
            isinstance(t_size, (int, np.integer))
            and isinstance(v_size, (int, np.integer))
            and int(v_size) != int(t_size)
        ):
            raise ValueError(
                f"{label} dim {d!r} has length {int(v_size)}, "
                f"expected {int(t_size)} to match {ref_label}"
            )
        if d not in t_coords or d not in v_coords:
            continue
        tc = t_coords[d]
        vc = v_coords[d]
        if tuple(str(x) for x in tc.dims) != (d,) or tuple(str(x) for x in vc.dims) != (
            d,
        ):
            continue
        t_var = t_vars.get(d)
        v_var = v_vars.get(d)
        if t_var is not None and v_var is not None and t_var._data is v_var._data:
            continue
        tv = np.asarray(tc.values)
        av = np.asarray(vc.values)
        if tv.shape != av.shape:
            raise ValueError(
                f"{label} coordinate {d!r} has shape {av.shape!r}, "
                f"expected {tv.shape!r} to match {ref_label}"
            )
        if _coords_equal_1d(tv, av):
            continue
        if _coords_equal_1d(tv, av[::-1]):
            slice_indexers[d] = slice(None, None, -1)
            continue

        pos: dict[Any, int] = {}
        nan_idx: int | None = None
        for idx, key in enumerate(av.tolist()):
            try:
                if isinstance(key, float) and key != key:
                    if nan_idx is not None:
                        raise ValueError(
                            f"{label} coordinate {d!r} contains duplicate "
                            f"labels and cannot be aligned to {ref_label}"
                        )
                    nan_idx = idx
                    continue
                if key in pos:
                    raise ValueError(
                        f"{label} coordinate {d!r} contains duplicate "
                        f"labels and cannot be aligned to {ref_label}"
                    )
                pos[key] = idx
            except TypeError as exc:
                raise ValueError(
                    f"{label} coordinate {d!r} labels do not match {ref_label}"
                ) from exc
        try:
            perm = [
                nan_idx
                if (isinstance(key, float) and key != key and nan_idx is not None)
                else pos[key]
                for key in tv.tolist()
            ]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"{label} coordinate {d!r} labels do not match {ref_label}"
            ) from exc
        if len(set(perm)) != len(tv):
            raise ValueError(
                f"{label} coordinate {d!r} labels do not match {ref_label}"
            )
        perm_indexers.append((d, perm))

    if slice_indexers:
        val = val.isel(slice_indexers)
    for d, perm in perm_indexers:
        val = val.isel({d: perm})
    return val


def align_nd_da_canonical(
    val: Any,
    *,
    other_shape: tuple[Any, ...],
    norm_axis: int,
    expected_v_size: Any = None,
    grid: Any = None,
) -> Any:
    """Lazily transpose an N-D ``DataArray`` so vertical axis is at ``norm_axis`` and horizontal dims are canonical."""
    if val is None or not is_dataarray(val):
        return val
    if val.ndim != len(other_shape) + 1 or len(other_shape) < 2:
        return val

    vdim: str | None = None
    dim_at_axis = str(val.dims[norm_axis])
    if expected_v_size is None:
        candidates: list[str] = []
        if dim_at_axis not in _STANDARD_HORIZ_DIM_NAMES:
            candidates.append(dim_at_axis)
        for d in val.dims:
            ds = str(d)
            if ds in _STANDARD_VERT_DIM_NAMES and ds not in candidates:
                candidates.append(ds)
        for d in val.dims:
            ds = str(d)
            if ds not in _STANDARD_HORIZ_DIM_NAMES and ds not in candidates:
                candidates.append(ds)
        for ds in candidates:
            if is_unknown_size(val.sizes[ds]) or int(val.sizes[ds]) == 0:
                continue
            cand_non_v = align_surface_da_canonical(
                val.isel({ds: 0}), other_shape, grid=grid
            )
            if shapes_equal(tuple(cand_non_v.shape), other_shape):
                vdim = ds
                break
    elif (
        dim_sizes_equal(val.shape[norm_axis], expected_v_size)
        and dim_at_axis not in _STANDARD_HORIZ_DIM_NAMES
    ):
        vdim = dim_at_axis
    else:
        for d in val.dims:
            ds = str(d)
            if ds in _STANDARD_VERT_DIM_NAMES and dim_sizes_equal(
                val.sizes[d], expected_v_size
            ):
                vdim = ds
                break
        if vdim is None:
            for d in val.dims:
                ds = str(d)
                if ds not in _STANDARD_HORIZ_DIM_NAMES and dim_sizes_equal(
                    val.sizes[d], expected_v_size
                ):
                    vdim = ds
                    break
    if vdim is None or is_unknown_size(val.sizes[vdim]) or int(val.sizes[vdim]) == 0:
        return val

    non_v = val.isel({vdim: 0})
    aligned_non_v = align_surface_da_canonical(non_v, other_shape, grid=grid)
    non_v_dims = tuple(str(d) for d in aligned_non_v.dims)
    target_dims = (*non_v_dims[:norm_axis], vdim, *non_v_dims[norm_axis:])
    return (
        val
        if tuple(str(d) for d in val.dims) == target_dims
        else val.transpose(*target_dims)
    )


def _extract_coord_token_and_array(var: Any) -> tuple[Any, Any]:
    """Return ``(identity_token, ndarray_or_adapter)`` for an xarray coordinate variable."""
    raw_data = var._data
    if isinstance(raw_data, np.ndarray) or hasattr(raw_data, "key"):
        return raw_data, raw_data
    inner = getattr(raw_data, "array", raw_data)
    if hasattr(inner, "key"):
        return raw_data, raw_data
    backing = getattr(inner, "_values", None)
    if isinstance(backing, np.ndarray):
        return backing, backing
    return raw_data, raw_data


def _coord_arrays_equal(ref_arr: Any, aux_arr: Any) -> bool:
    """Compare two coordinate arrays safely, treating matching NaNs as equal for float/complex."""
    tv = ref_arr if isinstance(ref_arr, np.ndarray) else np.asarray(ref_arr)
    av = aux_arr if isinstance(aux_arr, np.ndarray) else np.asarray(aux_arr)
    if tv.shape != av.shape:
        return False
    if tv.dtype.kind in ("f", "c") and av.dtype.kind in ("f", "c"):
        return bool((tv == av).all()) or bool(np.array_equal(tv, av, equal_nan=True))
    return bool(np.array_equal(tv, av))


def _validate_shared_nd_coords(
    reference: xr.DataArray,
    aux: xr.DataArray,
    *,
    shared_dims: frozenset[str],
    name: str,
) -> None:
    """Validate shared multi-dimensional (and non-dimension 1D) coordinates against ``reference``."""
    ref_vars = reference.coords.variables
    aux_vars = aux.coords.variables
    for cname in ref_vars.keys() & aux_vars.keys():
        ref_var = ref_vars[cname]
        aux_var = aux_vars[cname]
        if ref_var.ndim == 0 or aux_var.ndim == 0:
            continue
        ref_dims = tuple(str(d) for d in ref_var.dims)
        aux_dims = tuple(str(d) for d in aux_var.dims)
        # 1D dimension coordinates are already checked/reindexed in the 1D pass.
        if ref_var.ndim == 1 and str(cname) == ref_dims[0]:
            continue
        ref_dim_set = set(ref_dims)
        if not ref_dim_set.issubset(shared_dims) or ref_dim_set != set(aux_dims):
            continue
        if ref_dims == aux_dims:
            if not shapes_equal(aux_var.shape, ref_var.shape):
                raise ValueError(
                    f"{name} coordinate {cname!r} shape {aux_var.shape!r} "
                    f"does not match reference shape {ref_var.shape!r}"
                )
            ref_tok, ref_arr = _extract_coord_token_and_array(ref_var)
            aux_tok, aux_arr = _extract_coord_token_and_array(aux_var)
            if ref_tok is aux_tok:
                continue
            if not _coord_arrays_equal(ref_arr, aux_arr):
                raise ValueError(
                    f"{name} coordinate {cname!r} values do not match reference coordinate {cname!r}"
                )
        else:
            perm = [aux_dims.index(d) for d in ref_dims]
            aux_aligned_shape = tuple(aux_var.shape[i] for i in perm)
            if not shapes_equal(aux_aligned_shape, ref_var.shape):
                raise ValueError(
                    f"{name} coordinate {cname!r} shape {aux_aligned_shape!r} "
                    f"does not match reference shape {ref_var.shape!r}"
                )
            _, ref_arr = _extract_coord_token_and_array(ref_var)
            _, aux_arr = _extract_coord_token_and_array(aux_var)
            aux_np = (
                aux_arr if isinstance(aux_arr, np.ndarray) else np.asarray(aux_arr)
            ).transpose(perm)
            if not _coord_arrays_equal(ref_arr, aux_np):
                raise ValueError(
                    f"{name} coordinate {cname!r} values do not match reference coordinate {cname!r}"
                )


def align_labeled_dataarray(
    reference: xr.DataArray,
    aux: xr.DataArray,
    *,
    target_dims: tuple[str, ...],
    name: str,
    allow_broadcast: bool = False,
    required_dims: tuple[str, ...] = (),
    align_dims: tuple[str, ...] | None = None,
    validate_nd_coords: bool = True,
) -> xr.DataArray:
    """Align a labeled auxiliary ``DataArray`` to ``reference`` coordinates and ``target_dims``.

    Validates dimension membership via set comparison, reindexes shared 1D dimension
    coordinates lazily via ``.sel(...)`` when they differ (taking a zero-copy fast
    path when values already match and the auxiliary index is unique), validates shared
    multi-dimensional coordinates (such as 2D curvilinear ``latitude``/``longitude``),
    optionally broadcasts missing dimensions (guarding unknown ``NaN`` Dask chunk sizes
    with :class:`FullposDimensionError`), and transposes lazily to ``target_dims``.
    """
    aux_dims = tuple(str(d) for d in aux.dims)
    aux_dim_set = set(aux_dims)
    target_dim_set = set(target_dims)

    for req_dim in required_dims:
        if req_dim not in aux_dim_set:
            raise ValueError(
                f"{name} must include a {req_dim!r} dimension when the reference field has {req_dim!r}"
            )

    if allow_broadcast:
        if not aux_dim_set.issubset(target_dim_set):
            raise ValueError(
                f"{name} dims {aux_dims!r} must be a subset of expected dims {target_dims!r}"
            )
    elif aux_dim_set != target_dim_set:
        raise ValueError(
            f"{name} dims {aux_dims!r} must match expected dims {target_dims!r}"
        )

    dims_to_align = target_dims if align_dims is None else align_dims
    ref_dim_set = {str(d) for d in reference.dims}
    shared_align_dims = tuple(
        d for d in dims_to_align if d in aux_dim_set and d in ref_dim_set
    )

    ref_coord_vars = reference.coords.variables
    for dim in shared_align_dims:
        aux_coord_vars = aux.coords.variables
        if dim in ref_coord_vars and dim in aux_coord_vars:
            ref_var = ref_coord_vars[dim]
            aux_var = aux_coord_vars[dim]
            if (
                ref_var.ndim == 1
                and aux_var.ndim == 1
                and tuple(str(d) for d in ref_var.dims) == (dim,)
                and tuple(str(d) for d in aux_var.dims) == (dim,)
            ):
                is_unique = (dim not in aux.indexes) or bool(aux.indexes[dim].is_unique)
                same_size = dim_sizes_equal(aux.sizes[dim], reference.sizes[dim])
                ref_tok, ref_arr = _extract_coord_token_and_array(ref_var)
                aux_tok, aux_arr = _extract_coord_token_and_array(aux_var)
                same_coord = (
                    same_size
                    and is_unique
                    and (ref_tok is aux_tok or _coord_arrays_equal(ref_arr, aux_arr))
                )
                if not same_coord:
                    if not is_unique:
                        raise ValueError(
                            f"{name} coordinate {dim!r} contains duplicate labels and cannot be uniquely aligned"
                        )
                    ref_sel_vals = (
                        ref_arr
                        if isinstance(ref_arr, np.ndarray)
                        else np.asarray(ref_arr)
                    )
                    try:
                        aux = aux.sel({dim: ref_sel_vals})
                    except Exception as exc:
                        raise ValueError(
                            f"{name} coordinate {dim!r} does not cover the reference {dim!r} coordinate values"
                        ) from exc

    for dim in shared_align_dims:
        if not dim_sizes_equal(aux.sizes[dim], reference.sizes[dim]):
            if is_unknown_size(aux.sizes[dim]) or is_unknown_size(reference.sizes[dim]):
                raise FullposDimensionError(
                    f"{name} dimension {dim!r} has size {aux.sizes[dim]}, expected {reference.sizes[dim]}; "
                    "call .compute_chunk_sizes() on inputs with unknown (nan) Dask chunk sizes first"
                )
            raise ValueError(
                f"{name} dimension {dim!r} has size {aux.sizes[dim]}, expected {reference.sizes[dim]}"
            )

    if validate_nd_coords and shared_align_dims:
        _validate_shared_nd_coords(
            reference,
            aux,
            shared_dims=frozenset(shared_align_dims),
            name=name,
        )

    if allow_broadcast:
        missing = [d for d in target_dims if d not in aux_dim_set]
        if missing:
            expand_spec: dict[Any, Any] = {}
            for dim in missing:
                if is_unknown_size(reference.sizes[dim]):
                    raise FullposDimensionError(
                        f"cannot expand {name} along dimension {dim!r} with unknown (nan) Dask "
                        "chunk size; call .compute_chunk_sizes() on the input first"
                    )
                if (
                    dim in ref_coord_vars
                    and ref_coord_vars[dim].ndim == 1
                    and tuple(str(d) for d in ref_coord_vars[dim].dims) == (dim,)
                ):
                    expand_spec[dim] = reference.coords[dim]
                else:
                    expand_spec[dim] = int(reference.sizes[dim])
            aux = aux.expand_dims(expand_spec)

    return (
        aux
        if tuple(str(d) for d in aux.dims) == target_dims
        else aux.transpose(*target_dims)
    )


__all__ = [
    "align_labeled_dataarray",
    "align_nd_da_canonical",
    "align_shared_1d_coords",
    "align_surface_da_canonical",
    "extract_non_vertical_horiz_dims",
    "normalize_pressure_input",
    "normalize_surface_pressure_to_pa",
    "pressure_array_in_pa",
    "pressure_coord_in_pa",
    "pressure_to_pa_da",
    "pressure_to_pa_obj",
    "pressure_unit_scale_to_pa",
    "resolve_pressure_scale_to_pa",
]
