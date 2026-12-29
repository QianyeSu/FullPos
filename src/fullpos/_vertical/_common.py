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
from ._hybrid import _normalize_surface_pressure, _pressure_unit_scale_to_pa

if TYPE_CHECKING:
    import xarray as xr

pressure_unit_scale_to_pa = _pressure_unit_scale_to_pa


def resolve_pressure_scale_to_pa(p_da: Any, *, dim_name: str | None = None) -> float | None:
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


def pressure_coord_in_pa(coord: xr.DataArray, dim_name: str | None = None) -> np.ndarray:
    """Extract 1-D pressure values in Pa (auto-converting hPa/mb/hectopascal coordinates)."""
    if is_pint_dataarray(coord):
        coord, _ = convert_to_si(
            coord, "pressure", name=str(getattr(coord, "name", None) or dim_name or "pressure")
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
    scale_dtype = np.float32 if getattr(p_da, "dtype", None) == np.float32 else np.float64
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
                p_da, "pressure", name=str(getattr(p_da, "name", None) or eff_dim or "pressure")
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
        arr if (arr.dtype == dt and arr.flags.c_contiguous) else np.ascontiguousarray(arr, dtype=dt)
    )


def normalize_surface_pressure_to_pa(
    ps: Any,
    *,
    allow_lnsp: bool = True,
    update_attrs: bool = True,
) -> Any:
    """Normalize ``lnsp``, Pint, or non-Pa DataArray surface pressure to Pa (pass-through for arrays)."""
    if is_pint_quantity(ps):
        mag, _ = convert_to_si(ps, "pressure", name="surface_pressure")
        return mag
    if is_dataarray(ps):
        return _normalize_surface_pressure(
            ps,
            update_attrs=update_attrs,
            allow_lnsp=allow_lnsp,
        )
    return ps


__all__ = [
    "normalize_pressure_input",
    "normalize_surface_pressure_to_pa",
    "pressure_array_in_pa",
    "pressure_coord_in_pa",
    "pressure_to_pa_da",
    "pressure_to_pa_obj",
    "pressure_unit_scale_to_pa",
    "resolve_pressure_scale_to_pa",
]
