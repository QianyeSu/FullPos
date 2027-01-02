"""OpenIFS weather diagnostics: freezing level (``FPZ0``), 10 m wind gust (``FPGUST``),
precipitation type (``PTYPE`` / WMO 4.201), and cloud base / ceiling height.

All numerical kernels execute in the standalone Pure-Rust ``fullpos-vertical``
engine via zero-copy strided NumPy borrows, native ``float32``/``float64``,
GIL release, and 256-column cache-resident Rayon parallelism.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .._resource_budget import scoped_threads
from .._units import convert_to_si
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import append_history
from ..native import get_native_module, load_native_fn
from ._common import (
    normalize_surface_pressure_to_pa,
    pressure_to_pa_obj,
    pressure_unit_scale_to_pa,
)
from ._hybrid import (
    _coefficients_from_source,
    _find_surface_pressure_in_dataset,
    _resolve_hybrid_coeffs_from_context,
    _select_hybrid_coefficients_for_levels,
)
from ._level_order import hybrid_stream_direction
from ._stream_dispatch import (
    _HEIGHT_DIM_CANDIDATES,
    _PRESSURE_DIM_CANDIDATES,
    detect_vertical_dim,
    leading_chunk_selections,
    parse_chunks_arg,
    resolve_leading_chunks_arg,
    slice_aligned,
    view_da_strided_3d,
    view_nd_strided_3d,
)
from .column_integral import (
    _auto_lead_chunks_for_budget,
    _budget_ctx,
    _flatten_surface,
    _iter_contiguous_col_slices,
    _lazy_lead_chunks,
    _prod,
    _resolve_col_batch_size,
    _resolve_eager_streaming_plan,
    _resolve_vertical_streaming_plan,
    _run_early_exit_hybrid_stream,
)
from .config import (
    PtypeThresholds,
    WindGustConfigLike,
    coerce_ptype_thresholds,
    coerce_wind_gust_config,
    resolve_config_fields,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_configs,
    format_history_with_constants,
    gravity_for_constants,
)

_RG = 9.80665


def _get_vertical_native() -> Any:
    """Return the cached native vertical extension module."""
    return get_native_module()


def _native_vertical_fn(name: str) -> Any:
    """Resolve a native vertical symbol via ``_get_vertical_native`` or ``load_native_fn``."""
    vertical_native = _get_vertical_native()
    fn = getattr(vertical_native, name, None)
    if fn is not None:
        return fn
    return load_native_fn(name)


def _native_fn(name: str) -> Any:
    """Module-level native lookup hook for weather diagnostics."""
    return _native_vertical_fn(name)


def _resolve_axis(
    arr: np.ndarray, axis: int | None, nlev_hint: int | None = None
) -> int:
    if axis is not None:
        return int(axis)
    if arr.ndim == 1:
        return 0
    if nlev_hint is not None:
        if arr.shape[-1] == nlev_hint:
            return -1
        if arr.shape[0] == nlev_hint:
            return 0
        if arr.ndim >= 3 and arr.shape[1] == nlev_hint:
            return 1
    return -1


def _resolve_weather_work_dtype(*arrays: Any) -> np.dtype[Any]:
    """Return ``float32`` iff all present array inputs are ``float32``, else ``float64``."""
    saw_any = False
    for arr in arrays:
        if arr is None:
            continue
        raw_dtype = getattr(arr, "dtype", None)
        dt = np.dtype(raw_dtype if raw_dtype is not None else np.asarray(arr).dtype)
        saw_any = True
        if dt != np.float32:
            return np.dtype(np.float64)
    return np.dtype(np.float32) if saw_any else np.dtype(np.float64)


def _as_array_or_none(val: Any) -> np.ndarray | None:
    if val is None:
        return None
    if is_dataarray(val):
        return np.asarray(val.values)
    return np.asarray(val)


def _detect_vertical_dim(da: Any, dim: str | None) -> str:
    return detect_vertical_dim(
        da,
        dim,
        allow_height_dims=True,
        allow_single_dim=True,
        dim_kwarg_name="dim",
    )


def _collapse_surface_coords(
    template: Any,
    vert_dim: str,
) -> tuple[tuple[str, ...], dict[str, Any], dict[str, Any]]:
    """Build surface `(dims, coords, grid_mapping_vars)` after collapsing `vert_dim`."""
    surf_dims = tuple(d for d in template.dims if d != vert_dim)
    surf_set = set(surf_dims)
    coords: dict[str, Any] = {}
    for name, coord in template.coords.items():
        if vert_dim in coord.dims:
            continue
        if all(d in surf_set for d in coord.dims):
            coords[name] = (tuple(coord.dims), coord.values, dict(coord.attrs))
    return surf_dims, coords, _grid_mapping_attr(template)


def _grid_mapping_attr(template: Any) -> dict[str, Any]:
    gm = template.attrs.get("grid_mapping")
    return {"grid_mapping": gm} if isinstance(gm, str) else {}


def _preserve_ds_grid_mapping(
    ds: Any, out_vars: dict[str, Any], gm_names: set[str]
) -> None:
    for gm in gm_names:
        if gm in ds.data_vars and gm not in out_vars and ds[gm].ndim == 0:
            out_vars[gm] = ds[gm].copy(deep=False)


def _pick_var(
    ds: Any,
    explicit: Any,
    candidates: tuple[str, ...],
    *,
    require_dim: str | None = None,
) -> Any:
    if explicit is not None:
        if isinstance(explicit, str):
            if explicit in ds.data_vars:
                return ds[explicit]
            if explicit in ds.coords:
                return ds.coords[explicit]
            raise ValueError(f"variable {explicit!r} not found in Dataset")
        return explicit
    for name in candidates:
        if name in ds.data_vars:
            da = ds[name]
            if require_dim is None or require_dim in da.dims:
                return da
    return None


def _resolve_surface_z_sfc_obj(
    *,
    z_sfc: Any,
    orography_geopotential: Any,
    ds: Any = None,
    vert_dim: str | None = None,
    g_val: float = _RG,
) -> Any:
    if z_sfc is not None and orography_geopotential is not None:
        raise ValueError(
            "pass either z_sfc (m) or orography_geopotential (m2 s-2), not both"
        )
    if z_sfc is not None:
        obj = ds[z_sfc] if (ds is not None and isinstance(z_sfc, str)) else z_sfc
        obj, _ = convert_to_si(obj, "height", name="z_sfc")
        return obj
    if orography_geopotential is not None:
        obj = (
            ds[orography_geopotential]
            if (ds is not None and isinstance(orography_geopotential, str))
            else orography_geopotential
        )
        obj, _ = convert_to_si(obj, "geopotential", name="orography_geopotential")
        return obj / g_val if is_dataarray(obj) else (np.asarray(obj) / g_val)
    if ds is not None:
        for name in ("z_sfc", "orog", "surface_altitude", "hgt_sfc"):
            if name in ds.data_vars and (
                vert_dim is None or vert_dim not in ds[name].dims
            ):
                obj, _ = convert_to_si(ds[name], "height", name=name)
                return obj
        for geop_name in (
            "z",
            "phis",
            "PHIS",
            "fis",
            "surface_geopotential",
            "orography_geopotential",
        ):
            if geop_name in ds.data_vars and (
                vert_dim is None or vert_dim not in ds[geop_name].dims
            ):
                obj, _ = convert_to_si(ds[geop_name], "geopotential", name=geop_name)
                return obj / g_val
    return None


_pressure_to_pa_obj = pressure_to_pa_obj


def _resolve_da_hybrid(
    template: Any,
    vert_dim: str,
    *,
    hybrid_coefficients: Any,
    surface_pressure: Any,
    ds: Any = None,
) -> tuple[np.ndarray, np.ndarray, Any]:
    resolved = _resolve_hybrid_coeffs_from_context(
        template,
        hybrid_coefficients=hybrid_coefficients,
        dataset=ds,
        expected_half_levels=template.sizes[vert_dim] + 1,
    )
    if resolved is None:
        raise ValueError(
            "hybrid coefficients are required; pass hybrid_coefficients=... or use a GRIB-backed / CF hybrid Dataset"
        )
    ak, bk = resolved
    ak, bk = _select_hybrid_coefficients_for_levels(
        template,
        hybrid_dim=vert_dim,
        ak=ak,
        bk=bk,
        expected_half_levels=template.sizes[vert_dim] + 1,
    )
    sp_obj = surface_pressure
    if sp_obj is None and ds is not None:
        sp_obj = _find_surface_pressure_in_dataset(ds, vertical_dim=vert_dim)
    if sp_obj is None:
        raise ValueError(
            "surface_pressure is required for hybrid model-level diagnostics"
        )
    if is_dataarray(sp_obj):
        sp_obj = normalize_surface_pressure_to_pa(sp_obj)
        return (
            ak,
            bk,
            _align_labeled_obj(
                sp_obj,
                tuple(str(d) for d in template.dims),
                vert_dim,
                template=template,
            ),
        )
    return ak, bk, np.asarray(sp_obj)


def _coords_equal_1d(tv: np.ndarray, av: np.ndarray) -> bool:
    if tv.shape != av.shape:
        return False
    if tv.dtype.kind in ("f", "c") and av.dtype.kind in ("f", "c"):
        return bool(np.array_equal(tv, av, equal_nan=True))
    return bool(np.array_equal(tv, av))


def _align_shared_1d_coords(
    val: Any,
    template: Any,
    shared_dims: tuple[str, ...],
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
                f"auxiliary DataArray dim {d!r} has length {int(v_size)}, "
                f"expected {int(t_size)} to match template"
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
                f"auxiliary DataArray coordinate {d!r} has shape {av.shape!r}, "
                f"expected {tv.shape!r} to match template"
            )
        if _coords_equal_1d(tv, av):
            continue
        if _coords_equal_1d(tv, av[::-1]):
            slice_indexers[d] = slice(None, None, -1)
            continue

        pos: dict[Any, int] = {}
        for idx, key in enumerate(av.tolist()):
            try:
                if key in pos:
                    raise ValueError(
                        f"auxiliary DataArray coordinate {d!r} contains duplicate "
                        f"labels and cannot be aligned to template"
                    )
                pos[key] = idx
            except TypeError as exc:
                raise ValueError(
                    f"auxiliary DataArray coordinate {d!r} labels do not match template"
                ) from exc
        try:
            perm = [pos[key] for key in tv.tolist()]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"auxiliary DataArray coordinate {d!r} labels do not match template"
            ) from exc
        if len(set(perm)) != len(tv):
            raise ValueError(
                f"auxiliary DataArray coordinate {d!r} labels do not match template"
            )
        perm_indexers.append((d, perm))

    if slice_indexers:
        val = val.isel(slice_indexers)
    for d, perm in perm_indexers:
        val = val.isel({d: perm})
    return val


def _align_labeled_obj(
    val: Any,
    template_dims: tuple[str, ...],
    vert_dim: str | None = None,
    *,
    template: Any = None,
) -> Any:
    del vert_dim
    if val is None:
        return None
    if is_dataarray(val):
        val_dims = tuple(str(d) for d in val.dims)
        template_dim_strs = tuple(str(d) for d in template_dims)
        if not set(val_dims).issubset(template_dim_strs):
            raise ValueError(
                f"auxiliary DataArray dims {val_dims!r} are incompatible with "
                f"template dims {template_dim_strs!r}"
            )
        ordered = tuple(d for d in template_dim_strs if d in val_dims)
        if val_dims != ordered:
            val = val.transpose(*ordered)
        if template is not None and is_dataarray(template) and ordered:
            val = _align_shared_1d_coords(val, template, ordered)
        return val
    return np.asarray(val)


def _slice_weather_obj(
    obj: Any,
    selection: dict[str, slice],
    template_dims: tuple[str, ...],
    vert_dim: str | None = None,
    *,
    allow_surface_slice: bool = True,
) -> np.ndarray | None:
    if obj is None:
        return None
    if is_dataarray(obj):
        obj = slice_aligned(obj, selection)
        return obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    arr = np.asarray(obj)
    if not selection or arr.ndim == 0:
        return arr
    if arr.ndim == len(template_dims):
        return arr[tuple(selection.get(d, slice(None)) for d in template_dims)]
    if allow_surface_slice and vert_dim is not None:
        surf_dims = tuple(d for d in template_dims if d != vert_dim)
        if arr.ndim == len(surf_dims):
            return arr[tuple(selection.get(d, slice(None)) for d in surf_dims)]
    return arr


def _slice_stream_aux_obj(
    obj: Any,
    selection: dict[str, slice],
    template_dims: tuple[str, ...],
    vert_dim: str,
) -> Any:
    """Slice an auxiliary streaming field along ``selection`` without materializing DataArrays."""
    if obj is None:
        return None
    if is_dataarray(obj):
        return slice_aligned(obj, selection)
    return _slice_weather_obj(
        obj,
        selection,
        template_dims,
        vert_dim,
        allow_surface_slice=False,
    )


def _resolve_array_hybrid_and_axis(
    arr: np.ndarray,
    *,
    axis: int | None,
    ak: Any,
    bk: Any,
    hybrid_coefficients: Any,
    pressure: np.ndarray | None = None,
    height: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, int, int, tuple[int, ...]]:
    """Resolve hybrid coefficients, vertical axis, and collapsed surface shape for array inputs."""
    if hybrid_coefficients is not None and (ak is None or bk is None):
        ak, bk = _coefficients_from_source(hybrid_coefficients)
    ak_arr = _as_array_or_none(ak)
    bk_arr = _as_array_or_none(bk)
    nlev_hint = (
        int(ak_arr.size - 1)
        if ak_arr is not None
        else (
            int(pressure.size)
            if (pressure is not None and pressure.ndim == 1)
            else (
                int(height.size) if (height is not None and height.ndim == 1) else None
            )
        )
    )
    ax = _resolve_axis(arr, axis, nlev_hint)
    norm_ax = ax % arr.ndim
    other_shape = arr.shape[:norm_ax] + arr.shape[norm_ax + 1 :]
    return ak_arr, bk_arr, ax, norm_ax, other_shape


def _view_vertical_window(
    src: Any,
    ks: int,
    ke: int,
    *,
    vdim: str | None,
    axis: int,
    dtype: np.dtype[Any],
) -> np.ndarray | None:
    """Return a zero-copy 3D strided view of ``src`` over vertical levels ``ks:ke``."""
    if src is None:
        return None
    if vdim is not None and is_dataarray(src):
        return view_da_strided_3d(src.isel({vdim: slice(ks, ke)}), vdim, dtype)[0]
    sub = np.asarray(src)[(slice(None),) * axis + (slice(ks, ke),)]
    return view_nd_strided_3d(sub, axis, dtype)[0]


def _run_labeled_surface_chunks(
    primary: Any,
    *,
    vdim: str,
    lead_chunks: dict[str, int] | None,
    out_specs: tuple[tuple[str, np.dtype[Any], bool], ...],
    block_fn: Any,
) -> tuple[
    tuple[str, ...], dict[str, Any], dict[str, Any], dict[str, np.ndarray | None]
]:
    """Run a surface-output weather diagnostic across leading-dimension chunks."""
    surf_dims, coords, gm_attr = _collapse_surface_coords(primary, vdim)
    surf_shape = tuple(primary.sizes[d] for d in surf_dims)
    selections = list(
        leading_chunk_selections(primary, vertical_dim=vdim, chunks=lead_chunks)
    )
    single_chunk = len(selections) == 1
    out_arrays: dict[str, np.ndarray | None] = {
        name: None if (single_chunk or optional) else np.empty(surf_shape, dtype=dtype)
        for name, dtype, optional in out_specs
    }
    dtype_map = {name: dtype for name, dtype, _ in out_specs}
    for selection in selections:
        blk = primary.isel(selection) if selection else primary
        block_surf_shape = tuple(blk.sizes[d] for d in surf_dims)
        block_res = block_fn(selection, blk, block_surf_shape)
        if single_chunk:
            for name, _, _ in out_specs:
                out_arrays[name] = block_res[name]
        else:
            idx = tuple(selection.get(d, slice(None)) for d in surf_dims)
            for name, _, _ in out_specs:
                val = block_res[name]
                if val is None:
                    continue
                target = out_arrays[name]
                if target is None:
                    target = np.empty(surf_shape, dtype=dtype_map[name])
                    out_arrays[name] = target
                target[idx] = val
    return surf_dims, coords, gm_attr, out_arrays


def _build_weather_dataset(
    template: Any,
    out_arrays: Mapping[str, np.ndarray | None],
    *,
    field_specs: tuple[tuple[str, dict[str, Any]], ...],
    surf_dims: tuple[str, ...],
    coords: dict[str, Any],
    gm_attr: dict[str, Any],
    ds: Any,
    native_path: str,
    extra_attrs: dict[str, Any],
    history_cmd: str,
    keep_attrs: bool,
    constants: Any,
    xr_mod: Any,
) -> Any:
    """Assemble a FULLPOS weather diagnostic ``xr.Dataset`` with metadata and history."""
    base_gm = gm_attr if keep_attrs else {}
    out_vars: dict[str, Any] = {}
    for name, field_attrs in field_specs:
        arr = out_arrays.get(name)
        if arr is None:
            continue
        out_vars[name] = xr_mod.DataArray(
            arr,
            dims=surf_dims,
            coords=coords,
            attrs={**field_attrs, "vertical_native_path": native_path, **base_gm},
        )
    if keep_attrs and ds is not None and "grid_mapping" in gm_attr:
        _preserve_ds_grid_mapping(ds, out_vars, {gm_attr["grid_mapping"]})

    attrs = dict(ds.attrs if ds is not None else template.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = native_path
    attrs.update(extra_attrs)
    if keep_attrs:
        attrs = append_history(
            attrs, format_history_with_constants(history_cmd, constants)
        )
    return xr_mod.Dataset(out_vars, coords=coords, attrs=attrs)


def _resolve_weather_lead_chunks(
    da: Any,
    *,
    vdim: str,
    n_3d: int,
    name: str,
    lead_chunks: dict[str, int] | None,
    use_streaming_acc: bool,
    auto_stream: bool | None = None,
) -> dict[str, int] | None:
    if not use_streaming_acc:
        return _auto_lead_chunks_for_budget(
            da,
            vdim=vdim,
            n_3d_fields=n_3d,
            name=name,
            explicit_chunks=lead_chunks,
            auto_stream=auto_stream,
        )
    dask_lead = _lazy_lead_chunks(da, vdim=vdim)
    if dask_lead is None:
        return lead_chunks
    merged = dict(dask_lead)
    if lead_chunks:
        merged.update(lead_chunks)
    return merged


def _resolve_weather_da_coords(
    da: Any,
    *,
    vdim: str,
    pressure: Any,
    ak: Any,
    bk: Any,
    surface_pressure: Any,
    hybrid_coefficients: Any,
    ds: Any,
    height_obj: Any = None,
    allow_height_coord: bool = False,
) -> tuple[str, np.ndarray | None, np.ndarray | None, Any, Any, Any]:
    """Resolve weather coordinate mode without materializing lazy 3D arrays."""
    t_dims = tuple(str(d) for d in da.dims)
    if ak is not None and bk is not None and surface_pressure is not None:
        sp_norm = normalize_surface_pressure_to_pa(surface_pressure)
        return (
            "hybrid",
            np.asarray(ak, dtype=np.float64),
            np.asarray(bk, dtype=np.float64),
            _align_labeled_obj(sp_norm, t_dims, vdim, template=da),
            None,
            height_obj,
        )
    if pressure is not None:
        p_in = (
            _align_labeled_obj(pressure, t_dims, vdim, template=da)
            if is_dataarray(pressure)
            else pressure
        )
        p_obj = (
            pressure_to_pa_obj(p_in, dim_name=vdim)
            if is_dataarray(p_in)
            else np.asarray(p_in)
        )
        return ("pressure", None, None, None, p_obj, height_obj)
    if vdim in da.coords and (
        vdim in _PRESSURE_DIM_CANDIDATES
        or pressure_unit_scale_to_pa(da.coords[vdim].attrs.get("units")) is not None
    ):
        return (
            "pressure",
            None,
            None,
            None,
            pressure_to_pa_obj(da.coords[vdim], dim_name=vdim),
            height_obj,
        )
    if height_obj is not None:
        return ("height", None, None, None, None, height_obj)
    if allow_height_coord and vdim in _HEIGHT_DIM_CANDIDATES and vdim in da.coords:
        return ("height", None, None, None, None, np.asarray(da.coords[vdim].values))
    eff_hc = (
        (ak, bk)
        if (hybrid_coefficients is None and ak is not None and bk is not None)
        else hybrid_coefficients
    )
    ak_np, bk_np, sp_obj = _resolve_da_hybrid(
        da,
        vdim,
        hybrid_coefficients=eff_hc,
        surface_pressure=surface_pressure,
        ds=ds,
    )
    return ("hybrid", ak_np, bk_np, sp_obj, None, None)


# ===========================================================================
# 1. OpenIFS `FPZ0` — 0°C Isotherm / Freezing Level
# ===========================================================================


def diagnose_freezing_level(
    temperature: Any,
    *,
    pressure: Any = None,
    geopotential_height: Any = None,
    specific_humidity: Any = None,
    ak: Any = None,
    bk: Any = None,
    surface_pressure: Any = None,
    hybrid_coefficients: Any = None,
    z_sfc: Any = None,
    orography_geopotential: Any = None,
    target_temp: float = 273.15,
    crossing_mode: str = "highest",
    subfreezing_mode: str = "nan",
    axis: int | None = None,
    dim: str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
) -> Any:
    """Diagnose 0°C isotherm / freezing level height and pressure (OpenIFS ``FPZ0``).

    Supports both hybrid model levels (``ak``, ``bk``, ``surface_pressure`` or
    ``hybrid_coefficients``) and pressure levels (``pressure`` + optional
    ``geopotential_height``) for NumPy arrays and ``xarray.DataArray`` /
    ``xarray.Dataset`` inputs.

    Parameters
    ----------
    temperature : ndarray, xarray.DataArray, or xarray.Dataset
        Air temperature [K].
    target_temp : float, default 273.15
        Target isotherm temperature [K] (default 0°C = 273.15 K).
    crossing_mode : {"highest", "lowest", "surface_zero"}, default "highest"
        Handling of multiple inversions / crossings.
    subfreezing_mode : {"nan", "surface"}, default "nan"
        Value returned when the entire column is colder than ``target_temp``.

    Returns
    -------
    dict[str, ndarray] or xarray.Dataset
        Contains ``"height"`` [m MSL], ``"height_above_orography"`` [m AGL],
        and ``"pressure"`` [Pa].
    """
    tc = coerce_constants(constants)
    g_val = gravity_for_constants(tc)
    fn = _native_fn("diagnose_freezing_level")

    if is_dataset(temperature):
        xr = import_xarray()
        ds = temperature
        t_da = _pick_var(ds, None, ("t", "T", "temperature", "temp", "ta"))
        if t_da is None:
            raise ValueError(
                "Dataset must contain temperature variable ('t' or 'temperature')"
            )
        t_da, _ = convert_to_si(t_da, "temperature", name="temperature")
        vdim = _detect_vertical_dim(t_da, dim)
        q_da = _pick_var(
            ds,
            specific_humidity,
            ("q", "Q", "specific_humidity", "hus"),
            require_dim=vdim,
        )
        if q_da is not None:
            q_da, _ = convert_to_si(q_da, "specific_humidity", name="specific_humidity")
        gh_da = _pick_var(
            ds,
            geopotential_height,
            ("gh", "height", "geopotential_height"),
            require_dim=vdim,
        )
        if gh_da is not None:
            gh_da, _ = convert_to_si(gh_da, "height", name="geopotential_height")
        if gh_da is None and "z" in ds.data_vars and vdim in ds["z"].dims:
            z_si, _ = convert_to_si(ds["z"], "geopotential", name="z")
            gh_da = z_si / g_val
        zs_obj = _resolve_surface_z_sfc_obj(
            z_sfc=z_sfc,
            orography_geopotential=orography_geopotential,
            ds=ds,
            vert_dim=vdim,
            g_val=g_val,
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            return _freezing_level(
                t_da,
                vdim=vdim,
                pressure=pressure,
                geopotential_height=gh_da,
                specific_humidity=q_da,
                ak=ak,
                bk=bk,
                surface_pressure=surface_pressure,
                hybrid_coefficients=hybrid_coefficients,
                zs_obj=zs_obj,
                target_temp=target_temp,
                crossing_mode=crossing_mode,
                subfreezing_mode=subfreezing_mode,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                ds=ds,
                fn=fn,
                xr=xr,
                constants=tc,
            )

    temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
    if specific_humidity is not None:
        specific_humidity, _ = convert_to_si(
            specific_humidity, "specific_humidity", name="specific_humidity"
        )
    if geopotential_height is not None:
        geopotential_height, _ = convert_to_si(
            geopotential_height, "height", name="geopotential_height"
        )
    if orography_geopotential is not None:
        orography_geopotential, _ = convert_to_si(
            orography_geopotential, "geopotential", name="orography_geopotential"
        )

    if is_dataarray(temperature):
        xr = import_xarray()
        vdim = _detect_vertical_dim(temperature, dim)
        zs_obj = _resolve_surface_z_sfc_obj(
            z_sfc=z_sfc,
            orography_geopotential=orography_geopotential,
            g_val=g_val,
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            return _freezing_level(
                temperature,
                vdim=vdim,
                pressure=pressure,
                geopotential_height=geopotential_height,
                specific_humidity=specific_humidity,
                ak=ak,
                bk=bk,
                surface_pressure=surface_pressure,
                hybrid_coefficients=hybrid_coefficients,
                zs_obj=zs_obj,
                target_temp=target_temp,
                crossing_mode=crossing_mode,
                subfreezing_mode=subfreezing_mode,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                ds=None,
                fn=fn,
                xr=xr,
                constants=tc,
            )

    t_arr = np.asarray(temperature)
    p_np = _as_array_or_none(
        pressure_to_pa_obj(pressure) if is_dataarray(pressure) else pressure
    )
    q_np = _as_array_or_none(specific_humidity)
    gh_np = _as_array_or_none(geopotential_height)
    sp_np = _as_array_or_none(normalize_surface_pressure_to_pa(surface_pressure))
    zs_arr = _as_array_or_none(
        _resolve_surface_z_sfc_obj(
            z_sfc=z_sfc,
            orography_geopotential=orography_geopotential,
            g_val=g_val,
        )
    )
    ak_np, bk_np, ax, norm_ax, other_shape = _resolve_array_hybrid_and_axis(
        t_arr,
        axis=axis,
        ak=ak,
        bk=bk,
        hybrid_coefficients=hybrid_coefficients,
        pressure=p_np,
    )
    out_dtype = _resolve_weather_work_dtype(t_arr, p_np, gh_np, q_np, sp_np, zs_arr)
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
            t_arr.shape,
            axis=norm_ax,
            itemsize=out_dtype.itemsize,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=1 + int(q_np is not None),
            name="diagnose_freezing_level",
        )
        if (
            ak_np is not None
            and bk_np is not None
            and sp_np is not None
            and gh_np is None
            and should_stream
        ):
            from .streaming import StreamingFreezingLevelAccumulator

            sp_cols = _flatten_surface_to_columns(sp_np, other_shape)
            acc = StreamingFreezingLevelAccumulator.hybrid(
                ak_np,
                bk_np,
                sp_cols,
                z_sfc=None
                if zs_arr is None
                else _flatten_surface_to_columns(zs_arr, other_shape),
                target_temp=float(target_temp),
                crossing_mode=str(crossing_mode),
                subfreezing_mode=str(subfreezing_mode),
                constants=tc,
                input_itemsize=out_dtype.itemsize,
            )
            res = _run_early_exit_hybrid_stream(
                acc,
                nlev=int(t_arr.shape[norm_ax]),
                direction=hybrid_stream_direction(ak_np, bk_np, sp_cols),
                explicit_chunk_levels=v_chunk_explicit,
                fetch_fn=lambda ks, ke: (
                    _view_vertical_window(
                        t_arr, ks, ke, vdim=None, axis=norm_ax, dtype=out_dtype
                    ),
                    _view_vertical_window(
                        q_np, ks, ke, vdim=None, axis=norm_ax, dtype=out_dtype
                    ),
                ),
            )
            return {
                k: np.asarray(res[k], dtype=out_dtype).reshape(other_shape)
                for k in ("height", "height_above_orography", "pressure")
            }

        h, h_agl, p = fn(
            t_arr,
            pressure=p_np,
            geopotential_height=gh_np,
            specific_humidity=q_np,
            ak=ak_np,
            bk=bk_np,
            surface_pressure=sp_np,
            z_sfc=zs_arr,
            axis=ax,
            target_temp=float(target_temp),
            crossing_mode=str(crossing_mode),
            subfreezing_mode=str(subfreezing_mode),
            constants=tc,
        )
    return {
        "height": h,
        "height_above_orography": h_agl,
        "pressure": p,
    }


def _freezing_level(
    t_da: Any,
    *,
    vdim: str,
    pressure: Any,
    geopotential_height: Any,
    specific_humidity: Any,
    ak: Any,
    bk: Any,
    surface_pressure: Any,
    hybrid_coefficients: Any,
    zs_obj: Any,
    target_temp: float,
    crossing_mode: str,
    subfreezing_mode: str,
    chunks: Any,
    auto_stream: bool | None,
    keep_attrs: bool,
    ds: Any,
    fn: Any,
    xr: Any,
    constants: Any = None,
) -> Any:
    t_dims = tuple(t_da.dims)
    ax = t_dims.index(vdim)
    q_obj = _align_labeled_obj(specific_humidity, t_dims, vdim, template=t_da)
    gh_obj = _align_labeled_obj(geopotential_height, t_dims, vdim, template=t_da)
    zs_aligned = _align_labeled_obj(zs_obj, t_dims, vdim, template=t_da)
    coord_mode, ak_np, bk_np, sp_obj, p_obj, _ = _resolve_weather_da_coords(
        t_da,
        vdim=vdim,
        pressure=pressure,
        ak=ak,
        bk=bk,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        ds=ds,
    )

    out_dtype = _resolve_weather_work_dtype(
        t_da, p_obj, gh_obj, q_obj, sp_obj, zs_aligned
    )
    n_3d = 1 + int(q_obj is not None) + int(gh_obj is not None)
    should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
        _resolve_vertical_streaming_plan(
            t_da,
            vdim=vdim,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=n_3d,
            name="diagnose_freezing_level",
        )
    )
    use_streaming_acc = coord_mode == "hybrid" and gh_obj is None and should_stream
    lead_chunks = _resolve_weather_lead_chunks(
        t_da,
        vdim=vdim,
        n_3d=n_3d,
        name="diagnose_freezing_level",
        lead_chunks=lead_chunks,
        use_streaming_acc=use_streaming_acc,
        auto_stream=auto_stream,
    )

    def _run_block(
        selection: dict[str, slice], t_blk: Any, block_surf_shape: tuple[int, ...]
    ) -> dict[str, np.ndarray]:
        q_blk = _slice_stream_aux_obj(q_obj, selection, t_dims, vdim)
        zs_blk = _slice_weather_obj(zs_aligned, selection, t_dims, vdim)
        if use_streaming_acc:
            from .streaming import StreamingFreezingLevelAccumulator

            sp_blk = _slice_weather_obj(sp_obj, selection, t_dims, vdim)
            sp_cols = _flatten_surface(sp_blk, target_shape=block_surf_shape)
            acc = StreamingFreezingLevelAccumulator.hybrid(
                ak_np,
                bk_np,
                sp_cols,
                z_sfc=_flatten_surface(zs_blk, target_shape=block_surf_shape),
                target_temp=float(target_temp),
                crossing_mode=str(crossing_mode),
                subfreezing_mode=str(subfreezing_mode),
                constants=constants,
                input_itemsize=out_dtype.itemsize,
            )

            def _fetch_fz(
                ks: int, ke: int, _tb: Any = t_blk, _qb: Any = q_blk
            ) -> tuple[Any, ...]:
                return (
                    _view_vertical_window(
                        _tb, ks, ke, vdim=vdim, axis=ax, dtype=out_dtype
                    ),
                    _view_vertical_window(
                        _qb, ks, ke, vdim=vdim, axis=ax, dtype=out_dtype
                    ),
                )

            res = _run_early_exit_hybrid_stream(
                acc,
                nlev=int(t_blk.sizes[vdim]),
                direction=hybrid_stream_direction(ak_np, bk_np, sp_cols),
                explicit_chunk_levels=v_chunk_explicit,
                storage_chunk_levels=storage_chunk_levels,
                fetch_fn=_fetch_fz,
            )
            return {
                k: np.asarray(res[k], dtype=out_dtype).reshape(block_surf_shape)
                for k in ("height", "height_above_orography", "pressure")
            }
        h_b, ha_b, p_b = fn(
            _slice_weather_obj(t_blk, {}, t_dims, vdim),
            pressure=_slice_weather_obj(p_obj, selection, t_dims, vdim),
            geopotential_height=_slice_weather_obj(gh_obj, selection, t_dims, vdim),
            specific_humidity=_slice_weather_obj(q_obj, selection, t_dims, vdim),
            ak=ak_np,
            bk=bk_np,
            surface_pressure=_slice_weather_obj(sp_obj, selection, t_dims, vdim),
            z_sfc=zs_blk,
            axis=ax,
            target_temp=float(target_temp),
            crossing_mode=str(crossing_mode),
            subfreezing_mode=str(subfreezing_mode),
            constants=constants,
        )
        return {"height": h_b, "height_above_orography": ha_b, "pressure": p_b}

    surf_dims, coords, gm_attr, out_arrays = _run_labeled_surface_chunks(
        t_da,
        vdim=vdim,
        lead_chunks=lead_chunks,
        out_specs=(
            ("height", out_dtype, False),
            ("height_above_orography", out_dtype, False),
            ("pressure", out_dtype, False),
        ),
        block_fn=_run_block,
    )
    return _build_weather_dataset(
        t_da,
        out_arrays,
        field_specs=(
            (
                "height",
                {
                    "standard_name": "freezing_level_altitude",
                    "long_name": "0 degC isotherm height above sea level",
                    "units": "m",
                },
            ),
            (
                "height_above_orography",
                {
                    "long_name": "0 degC isotherm height above orography",
                    "units": "m",
                },
            ),
            (
                "pressure",
                {
                    "standard_name": "air_pressure_at_freezing_level",
                    "long_name": "0 degC isotherm pressure",
                    "units": "Pa",
                },
            ),
        ),
        surf_dims=surf_dims,
        coords=coords,
        gm_attr=gm_attr,
        ds=ds,
        native_path="FPZ0",
        extra_attrs={
            "target_temp_k": float(target_temp),
            "crossing_mode": str(crossing_mode),
        },
        history_cmd=f"fullpos diagnose_freezing_level target_temp={target_temp:g} mode={crossing_mode}",
        keep_attrs=keep_attrs,
        constants=constants,
        xr_mod=xr,
    )


# ===========================================================================
# 2. OpenIFS `FPGUST` / `FG10` — 10 m Wind Gust
# ===========================================================================


def _slice_leading(
    arr: np.ndarray | None, nd_sel: Any, target_shape: tuple[int, ...]
) -> np.ndarray | None:
    if arr is None:
        return None
    if arr.ndim == 0:
        return arr
    b = np.broadcast_to(arr, target_shape) if arr.shape != target_shape else arr
    return b[nd_sel]


def _flatten_surface_to_columns(
    arr: np.ndarray, other_shape: tuple[int, ...]
) -> np.ndarray:
    """Broadcast a surface field to the non-vertical column layout and flatten it (float64)."""
    a = np.asarray(arr)
    if a.size != 1 and a.shape != other_shape:
        try:
            a = np.broadcast_to(a, other_shape)
        except ValueError:
            pass
    return np.ascontiguousarray(a, dtype=np.float64).reshape(-1)


def _slice_axis_batch(
    arr: np.ndarray | None,
    *,
    norm_ax: int,
    nd_sel: tuple[slice, ...],
    other_shape: tuple[int, ...],
    nlev: int,
) -> np.ndarray | None:
    if arr is None:
        return None
    if arr.ndim == 0:
        return arr
    if arr.ndim == len(other_shape) + 1 and arr.shape[norm_ax] == nlev:
        full_sel = nd_sel[:norm_ax] + (slice(None),) + nd_sel[norm_ax:]
        return np.broadcast_to(
            arr, (*other_shape[:norm_ax], nlev, *other_shape[norm_ax:])
        )[full_sel]
    return np.broadcast_to(arr, other_shape)[nd_sel]


def _build_wind_gust_accumulator(
    ak: Any,
    bk: Any,
    sp: Any,
    u10: Any,
    v10: Any,
    *,
    target_shape: tuple[int, ...],
    input_itemsize: int,
    u_star: Any,
    roughness_length: Any,
    obukhov_length: Any,
    t2m: Any,
    t_skin: Any,
    convective_precip: Any,
    c_ugn: float,
    c_conv: float,
    pbl_height: float,
    default_roughness: float,
    conv_precip_threshold: float,
    conv_precip_scale: float,
    constants: Any,
    von_karman: float,
    config: dict[str, Any] | None = None,
) -> Any:
    from .streaming import StreamingWindGustAccumulator

    sp_flat = _flatten_surface(sp, target_shape=target_shape)
    u10_flat = _flatten_surface(u10, target_shape=target_shape)
    v10_flat = (
        np.zeros_like(u10_flat, dtype=np.float64)
        if v10 is None
        else _flatten_surface(v10, target_shape=target_shape)
    )
    return StreamingWindGustAccumulator.hybrid(
        ak,
        bk,
        sp_flat,
        u10_flat,
        v10_flat,
        c_conv=float(c_conv),
        input_itemsize=input_itemsize,
        u_star=_flatten_surface(u_star, target_shape=target_shape),
        roughness_length=_flatten_surface(roughness_length, target_shape=target_shape),
        obukhov_length=_flatten_surface(obukhov_length, target_shape=target_shape),
        t2m=_flatten_surface(t2m, target_shape=target_shape),
        t_skin=_flatten_surface(t_skin, target_shape=target_shape),
        convective_precip=_flatten_surface(
            convective_precip, target_shape=target_shape
        ),
        c_ugn=float(c_ugn),
        pbl_height=float(pbl_height),
        default_roughness=float(default_roughness),
        conv_precip_threshold=float(conv_precip_threshold),
        conv_precip_scale=float(conv_precip_scale),
        constants=constants,
        von_karman=float(von_karman),
        config=config,
    )


def diagnose_wind_gust(
    u10: Any,
    v10: Any = None,
    *,
    u_star: Any = None,
    roughness_length: Any = None,
    obukhov_length: Any = None,
    t2m: Any = None,
    t_skin: Any = None,
    u850: Any = None,
    v850: Any = None,
    u950: Any = None,
    v950: Any = None,
    convective_precip: Any = None,
    u: Any = None,
    v: Any = None,
    ak: Any = None,
    bk: Any = None,
    surface_pressure: Any = None,
    hybrid_coefficients: Any = None,
    axis: int | None = None,
    dim: str | None = None,
    c_ugn: float = 7.71,
    c_conv: float = 0.3,
    pbl_height: float = 1000.0,
    default_roughness: float = 0.03,
    conv_precip_threshold: float = 0.0,
    conv_precip_scale: float = 0.0,
    chunks: Any = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    von_karman: float = 0.4,
    config: WindGustConfigLike = None,
) -> Any:
    """Diagnose 10 m wind gust [m s-1] via ECMWF IFS Cy49r1 / OpenIFS ``FPGUST`` (``FG10``).

    Combines 10 m sustained wind speed, turbulent friction-velocity scaling
    (Panofsky et al. 1977), boundary-layer stability (Monin–Obukhov length ``L``
    or ``t2m``/``t_skin`` thermal proxy), and optional Bechtold & Bidlot (2009)
    deep-convective downdraft wind-shear boost ``max(0, |u850| - |u950|)``.
    When 3D hybrid-level ``(u, v)`` are supplied, ``StreamingWindGustAccumulator``
    extracts the 950–850 hPa shear layer bottom-up with early exit above 850 hPa.
    Strictly enforces ``gust >= |u10|``.
    """
    tc = coerce_constants(constants)
    cfg = coerce_wind_gust_config(config)
    cfg_vals = resolve_config_fields(
        cfg,
        (
            ("c_ugn", float(c_ugn), 7.71, "c_ugn"),
            ("c_conv", float(c_conv), 0.3, "c_conv"),
            ("pbl_height", float(pbl_height), 1000.0, "pbl_height"),
            ("default_roughness", float(default_roughness), 0.03, "default_roughness"),
            (
                "conv_precip_threshold",
                float(conv_precip_threshold),
                0.0,
                "conv_precip_threshold",
            ),
            ("conv_precip_scale", float(conv_precip_scale), 0.0, "conv_precip_scale"),
            ("von_karman", float(von_karman), 0.4, "von_karman"),
        ),
        config_name="config",
    )
    eff_c_ugn = float(cfg_vals["c_ugn"])
    eff_c_conv = float(cfg_vals["c_conv"])
    eff_pbl_height = float(cfg_vals["pbl_height"])
    eff_default_roughness = float(cfg_vals["default_roughness"])
    eff_conv_precip_threshold = float(cfg_vals["conv_precip_threshold"])
    eff_conv_precip_scale = float(cfg_vals["conv_precip_scale"])
    eff_von_karman = float(cfg_vals["von_karman"])
    cfg_dict = None if cfg is None else cfg.to_dict()
    fn = _native_fn("diagnose_wind_gust")

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        ds = u10 if is_dataset(u10) else None
        template = None
        if ds is not None:
            u10_da = _pick_var(ds, None, ("u10", "10u", "u_10m", "wind_10", "uas"))
            if u10_da is None:
                raise ValueError("Dataset must contain 'u10' (or '10u'/'uas')")
            template = u10_da
            v10_in = _pick_var(ds, v10, ("v10", "10v", "v_10m", "vas"))
            ust_in = _pick_var(ds, u_star, ("u_star", "ustar", "zust"))
            z0_in = _pick_var(
                ds, roughness_length, ("roughness_length", "z0", "z0m", "fsr")
            )
            ob_in = _pick_var(ds, obukhov_length, ("obukhov_length", "L"))
            t2_in = _pick_var(ds, t2m, ("t2m", "2t", "tas"))
            ts_in = _pick_var(ds, t_skin, ("t_skin", "skt", "ts", "TS"))
            u8_in = _pick_var(ds, u850, ("u850",))
            v8_in = _pick_var(ds, v850, ("v850",))
            u9_in = _pick_var(ds, u950, ("u950",))
            v9_in = _pick_var(ds, v950, ("v950",))
            cp_in = _pick_var(ds, convective_precip, ("convective_precip", "cp", "crr"))
            has_2d_opt = any(x is not None for x in (u8_in, v8_in, u9_in, v9_in))
            if (
                u is not None
                or v is not None
                or (auto_stream is True and not has_2d_opt)
            ):
                u_in = _pick_var(ds, u, ("u", "U", "ua"))
                v_in = _pick_var(ds, v, ("v", "V", "va"))
            else:
                u_in = v_in = None
            u10_in = u10_da
        else:
            if is_dataarray(u10):
                template = u10
            (
                u10_in,
                v10_in,
                ust_in,
                z0_in,
                ob_in,
                t2_in,
                ts_in,
                u8_in,
                v8_in,
                u9_in,
                v9_in,
                cp_in,
                u_in,
                v_in,
            ) = (
                u10,
                v10,
                u_star,
                roughness_length,
                obukhov_length,
                t2m,
                t_skin,
                u850,
                v850,
                u950,
                v950,
                convective_precip,
                u,
                v,
            )

        u10_in, _ = convert_to_si(u10_in, "wind_speed", name="u10")
        if v10_in is not None:
            v10_in, _ = convert_to_si(v10_in, "wind_speed", name="v10")
        if ust_in is not None:
            ust_in, _ = convert_to_si(ust_in, "wind_speed", name="u_star")
        if z0_in is not None:
            z0_in, _ = convert_to_si(z0_in, "height", name="roughness_length")
        if ob_in is not None:
            ob_in, _ = convert_to_si(ob_in, "height", name="obukhov_length")
        if t2_in is not None:
            t2_in, _ = convert_to_si(t2_in, "temperature", name="t2m")
        if ts_in is not None:
            ts_in, _ = convert_to_si(ts_in, "temperature", name="t_skin")
        if u8_in is not None:
            u8_in, _ = convert_to_si(u8_in, "wind_speed", name="u850")
        if v8_in is not None:
            v8_in, _ = convert_to_si(v8_in, "wind_speed", name="v850")
        if u9_in is not None:
            u9_in, _ = convert_to_si(u9_in, "wind_speed", name="u950")
        if v9_in is not None:
            v9_in, _ = convert_to_si(v9_in, "wind_speed", name="v950")
        if u_in is not None:
            u_in, _ = convert_to_si(u_in, "wind_speed", name="u")
        if v_in is not None:
            v_in, _ = convert_to_si(v_in, "wind_speed", name="v")

        def _wrap_fg10(
            values: np.ndarray,
            dims: tuple[str, ...],
            coords: dict[str, Any],
            extra_attrs: dict[str, Any] | None = None,
        ) -> Any:
            assert template is not None
            xr_mod = import_xarray()
            attrs = dict(template.attrs) if keep_attrs else {}
            for stale in ("standard_name", "long_name", "units"):
                attrs.pop(stale, None)
            attrs["standard_name"] = "wind_speed_of_gust"
            attrs["long_name"] = "10 metre wind gust"
            attrs["units"] = "m s-1"
            attrs["vertical_native_path"] = "FPGUST"
            if extra_attrs and keep_attrs:
                attrs.update(extra_attrs)
            if keep_attrs:
                attrs = append_history(
                    attrs,
                    format_history_with_configs(
                        f"fullpos diagnose_wind_gust c_ugn={eff_c_ugn:g} c_conv={eff_c_conv:g}",
                        tc,
                        ("wind_gust_config", cfg),
                    ),
                )
            return xr_mod.DataArray(
                values, dims=dims, coords=coords, attrs=attrs, name="fg10"
            )

        if (
            u_in is not None
            and v_in is not None
            and u8_in is None
            and v8_in is None
            and u9_in is None
            and v9_in is None
        ):
            if is_dataarray(u_in) and is_dataarray(v_in):
                vdim = _detect_vertical_dim(u_in, dim)
                u_dims = tuple(str(d) for d in u_in.dims)
                coord_mode, ak_np, bk_np, sp_obj, _, _ = _resolve_weather_da_coords(
                    u_in,
                    vdim=vdim,
                    pressure=None,
                    ak=ak,
                    bk=bk,
                    surface_pressure=surface_pressure,
                    hybrid_coefficients=hybrid_coefficients,
                    ds=ds,
                )
                if (
                    coord_mode != "hybrid"
                    or ak_np is None
                    or bk_np is None
                    or sp_obj is None
                ):
                    raise ValueError(
                        "3D wind gust streaming requires hybrid level coordinates (ak, bk, surface_pressure)"
                    )
                work_dtype = _resolve_weather_work_dtype(
                    u_in,
                    v_in,
                    sp_obj,
                    u10_in,
                    v10_in,
                    ust_in,
                    z0_in,
                    ob_in,
                    t2_in,
                    ts_in,
                    cp_in,
                )
                _, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
                    _resolve_vertical_streaming_plan(
                        u_in,
                        vdim=vdim,
                        chunks=chunks,
                        auto_stream=auto_stream,
                        n_3d_fields=2,
                        name="diagnose_wind_gust",
                    )
                )
                lead_chunks = _resolve_weather_lead_chunks(
                    u_in,
                    vdim=vdim,
                    n_3d=2,
                    name="diagnose_wind_gust",
                    lead_chunks=lead_chunks,
                    use_streaming_acc=True,
                    auto_stream=auto_stream,
                )
                v_blk_da = _align_labeled_obj(v_in, u_dims, vdim, template=u_in)
                u10_obj = _align_labeled_obj(u10_in, u_dims, vdim, template=u_in)
                v10_obj = _align_labeled_obj(v10_in, u_dims, vdim, template=u_in)
                ust_obj = _align_labeled_obj(ust_in, u_dims, vdim, template=u_in)
                z0_obj = _align_labeled_obj(z0_in, u_dims, vdim, template=u_in)
                ob_obj = _align_labeled_obj(ob_in, u_dims, vdim, template=u_in)
                t2_obj = _align_labeled_obj(t2_in, u_dims, vdim, template=u_in)
                ts_obj = _align_labeled_obj(ts_in, u_dims, vdim, template=u_in)
                cp_obj = _align_labeled_obj(cp_in, u_dims, vdim, template=u_in)

                def _run_gust_block(
                    selection: dict[str, slice], u_blk: Any, b_shape: tuple[int, ...]
                ) -> dict[str, np.ndarray]:
                    v_blk = _slice_stream_aux_obj(v_blk_da, selection, u_dims, vdim)
                    sp_blk_g = _slice_weather_obj(sp_obj, selection, u_dims, vdim)
                    acc = _build_wind_gust_accumulator(
                        ak_np,
                        bk_np,
                        sp_blk_g,
                        _slice_weather_obj(u10_obj, selection, u_dims, vdim),
                        _slice_weather_obj(v10_obj, selection, u_dims, vdim),
                        target_shape=b_shape,
                        input_itemsize=work_dtype.itemsize,
                        u_star=_slice_weather_obj(ust_obj, selection, u_dims, vdim),
                        roughness_length=_slice_weather_obj(
                            z0_obj, selection, u_dims, vdim
                        ),
                        obukhov_length=_slice_weather_obj(
                            ob_obj, selection, u_dims, vdim
                        ),
                        t2m=_slice_weather_obj(t2_obj, selection, u_dims, vdim),
                        t_skin=_slice_weather_obj(ts_obj, selection, u_dims, vdim),
                        convective_precip=_slice_weather_obj(
                            cp_obj, selection, u_dims, vdim
                        ),
                        c_ugn=eff_c_ugn,
                        c_conv=eff_c_conv,
                        pbl_height=eff_pbl_height,
                        default_roughness=eff_default_roughness,
                        conv_precip_threshold=eff_conv_precip_threshold,
                        conv_precip_scale=eff_conv_precip_scale,
                        constants=tc,
                        von_karman=eff_von_karman,
                        config=cfg_dict,
                    )

                    def _fetch_wg(
                        ks: int, ke: int, _ub: Any = u_blk, _vb: Any = v_blk
                    ) -> tuple[Any, ...]:
                        return (
                            _view_vertical_window(
                                _ub, ks, ke, vdim=vdim, axis=0, dtype=work_dtype
                            ),
                            _view_vertical_window(
                                _vb, ks, ke, vdim=vdim, axis=0, dtype=work_dtype
                            ),
                        )

                    res_b = _run_early_exit_hybrid_stream(
                        acc,
                        nlev=int(u_blk.sizes[vdim]),
                        direction=hybrid_stream_direction(ak_np, bk_np, sp_blk_g),
                        explicit_chunk_levels=v_chunk_explicit,
                        storage_chunk_levels=storage_chunk_levels,
                        fetch_fn=_fetch_wg,
                    )
                    return {
                        "fg10": np.asarray(res_b, dtype=work_dtype).reshape(b_shape)
                    }

                surf_dims, surf_coords, gm_attr, out_arrays = (
                    _run_labeled_surface_chunks(
                        u_in,
                        vdim=vdim,
                        lead_chunks=lead_chunks,
                        out_specs=(("fg10", work_dtype, False),),
                        block_fn=_run_gust_block,
                    )
                )
                out = out_arrays["fg10"]
                assert out is not None
                if template is None:
                    return out
                return _wrap_fg10(out, surf_dims, surf_coords, gm_attr)

            u_arr = np.asarray(u_in)
            v_arr = np.asarray(v_in)
            ak_np, bk_np, ax, norm_ax, other_shape = _resolve_array_hybrid_and_axis(
                u_arr,
                axis=axis,
                ak=ak,
                bk=bk,
                hybrid_coefficients=hybrid_coefficients,
            )
            sp_np = _as_array_or_none(
                normalize_surface_pressure_to_pa(surface_pressure)
            )
            if ak_np is None or bk_np is None or sp_np is None:
                raise ValueError(
                    "3D wind gust streaming requires hybrid level coordinates (ak, bk, surface_pressure)"
                )
            nlev = int(u_arr.shape[norm_ax])
            u10_arr = np.asarray(u10_in)
            work_dtype = _resolve_weather_work_dtype(
                u_arr,
                v_arr,
                sp_np,
                u10_arr,
                v10_in,
                ust_in,
                z0_in,
                ob_in,
                t2_in,
                ts_in,
                cp_in,
            )
            _, v_chunk_explicit = _resolve_eager_streaming_plan(
                u_arr.shape,
                axis=norm_ax,
                itemsize=work_dtype.itemsize,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=2,
                name="diagnose_wind_gust",
            )
            acc = _build_wind_gust_accumulator(
                ak_np,
                bk_np,
                sp_np,
                u10_arr,
                None if v10_in is None else np.asarray(v10_in),
                target_shape=other_shape,
                input_itemsize=work_dtype.itemsize,
                u_star=ust_in,
                roughness_length=z0_in,
                obukhov_length=ob_in,
                t2m=t2_in,
                t_skin=ts_in,
                convective_precip=cp_in,
                c_ugn=eff_c_ugn,
                c_conv=eff_c_conv,
                pbl_height=eff_pbl_height,
                default_roughness=eff_default_roughness,
                conv_precip_threshold=eff_conv_precip_threshold,
                conv_precip_scale=eff_conv_precip_scale,
                constants=tc,
                von_karman=eff_von_karman,
                config=cfg_dict,
            )
            res = _run_early_exit_hybrid_stream(
                acc,
                nlev=nlev,
                direction=hybrid_stream_direction(ak_np, bk_np, sp_np),
                explicit_chunk_levels=v_chunk_explicit,
                fetch_fn=lambda ks, ke: (
                    _view_vertical_window(
                        u_arr, ks, ke, vdim=None, axis=norm_ax, dtype=work_dtype
                    ),
                    _view_vertical_window(
                        v_arr, ks, ke, vdim=None, axis=norm_ax, dtype=work_dtype
                    ),
                ),
            )
            return np.asarray(res, dtype=work_dtype).reshape(other_shape)

        def _call_2d_gust(*args_opt: Any) -> np.ndarray:
            (
                u10_a,
                v10_a,
                ust_a,
                z0_a,
                ob_a,
                t2_a,
                ts_a,
                u8_a,
                v8_a,
                u9_a,
                v9_a,
                cp_a,
            ) = args_opt
            return fn(
                u10_a,
                v10_a,
                u_star=ust_a,
                roughness_length=z0_a,
                obukhov_length=ob_a,
                t2m=t2_a,
                t_skin=ts_a,
                u850=u8_a,
                v850=v8_a,
                u950=u9_a,
                v950=v9_a,
                convective_precip=cp_a,
                c_ugn=eff_c_ugn,
                c_conv=eff_c_conv,
                pbl_height=eff_pbl_height,
                default_roughness=eff_default_roughness,
                conv_precip_threshold=eff_conv_precip_threshold,
                conv_precip_scale=eff_conv_precip_scale,
                constants=tc,
                von_karman=eff_von_karman,
                config=cfg_dict,
            )

        opt_inputs = (
            u10_in,
            v10_in,
            ust_in,
            z0_in,
            ob_in,
            t2_in,
            ts_in,
            u8_in,
            v8_in,
            u9_in,
            v9_in,
            cp_in,
        )
        n_active = sum(1 for item in opt_inputs if item is not None)

        if template is not None:
            t_dims = tuple(str(d) for d in template.dims)
            out_dtype = _resolve_weather_work_dtype(*opt_inputs)
            explicit_chunks = resolve_leading_chunks_arg(
                chunks,
                t_dims,
                label="diagnose_wind_gust",
            )
            lead_chunks = _auto_lead_chunks_for_budget(
                template,
                vdim=None,
                n_3d_fields=n_active,
                include_output_3d=True,
                name="diagnose_wind_gust",
                explicit_chunks=explicit_chunks,
                auto_stream=auto_stream,
            )
            selections = list(
                leading_chunk_selections(
                    template, vertical_dim=None, chunks=lead_chunks
                )
            )
            aligned_opts = [
                _align_labeled_obj(item, t_dims, None, template=template)
                for item in opt_inputs
            ]
            out = (
                np.empty(template.shape, dtype=out_dtype)
                if len(selections) > 1
                else None
            )
            for selection in selections:
                sliced = [
                    _slice_weather_obj(item, selection, t_dims, None)
                    for item in aligned_opts
                ]
                out_b = _call_2d_gust(*sliced)
                if out is None:
                    out = out_b
                else:
                    out[tuple(selection.get(d, slice(None)) for d in t_dims)] = out_b
            assert out is not None
            coords = {
                k: (tuple(c.dims), c.values, dict(c.attrs))
                for k, c in template.coords.items()
            }
            return _wrap_fg10(out, tuple(str(d) for d in template.dims), coords)

        np_opts = [_as_array_or_none(item) for item in opt_inputs]
        u10_np = np_opts[0]
        assert u10_np is not None
        out_dtype = _resolve_weather_work_dtype(*np_opts)
        ncol = _prod(u10_np.shape)
        v_chk, lead_chk = parse_chunks_arg(chunks, None)
        explicit_batch = (
            v_chk
            if v_chk is not None
            else (next(iter(lead_chk.values())) if lead_chk else None)
        )
        batch_cols = _resolve_col_batch_size(
            ncol,
            1,
            out_dtype.itemsize,
            name="diagnose_wind_gust",
            n_fields=n_active,
            scratch_per_col_level=16,
            explicit_batch=explicit_batch,
        )
        if batch_cols < ncol and u10_np.ndim >= 1:
            out_np = np.empty(u10_np.shape, dtype=out_dtype)
            for nd_sel, _, _ in _iter_contiguous_col_slices(u10_np.shape, batch_cols):
                sliced_np = [
                    _slice_leading(arr, nd_sel, u10_np.shape) for arr in np_opts
                ]
                out_np[nd_sel] = _call_2d_gust(*sliced_np)
            return out_np
        return _call_2d_gust(*np_opts)


# ===========================================================================
# 3. OpenIFS `PTYPE` (WMO 4.201) — Precipitation Type
# ===========================================================================


def _slice_optional_3d_chunk(
    src: Any,
    ks: int,
    ke: int,
    *,
    target_shape: tuple[int, ...],
    vdim: str | None,
    axis: int,
    dtype: np.dtype[Any],
) -> np.ndarray | None:
    if src is None:
        return None
    if vdim is not None and is_dataarray(src):
        sub = src.isel({vdim: slice(ks, ke)}) if vdim in src.dims else src
        if tuple(sub.shape) == target_shape:
            return view_da_strided_3d(sub, vdim, dtype)[0]
        vals = sub.data if isinstance(sub.data, np.ndarray) else np.asarray(sub.values)
        return view_nd_strided_3d(np.broadcast_to(vals, target_shape), axis, dtype)[0]
    arr = np.asarray(src)
    sub_arr = (
        arr[(slice(None),) * axis + (slice(ks, ke),)]
        if arr.ndim == len(target_shape)
        else arr
    )
    if sub_arr.shape != target_shape:
        sub_arr = np.broadcast_to(sub_arr, target_shape)
    return view_nd_strided_3d(sub_arr, axis, dtype)[0]


def diagnose_precipitation_type(
    temperature: Any,
    *,
    pressure: Any = None,
    specific_humidity: Any = None,
    ak: Any = None,
    bk: Any = None,
    surface_pressure: Any = None,
    hybrid_coefficients: Any = None,
    t_sfc: Any = None,
    precip: Any = None,
    use_wet_bulb: bool = True,
    precip_threshold: float = 0.0,
    axis: int | None = None,
    dim: str | None = None,
    chunks: Any = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    thresholds: PtypeThresholds | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose precipitation type (OpenIFS ``PTYPE`` / WMO Code-Table 4.201).

    Returns integer WMO 4.201 codes:
    - ``0``: dry / no precipitation (when ``precip <= precip_threshold``)
    - ``1``: rain
    - ``3``: freezing rain
    - ``5``: snow
    - ``6``: wet snow
    - ``7``: mixture of rain and snow (sleet)
    - ``8``: ice pellets
    """
    tc = coerce_constants(constants)
    if thresholds is None:
        thresh_dict = None
    else:
        thresh_obj = coerce_ptype_thresholds(thresholds)
        thresh_dict = None if thresh_obj is None else thresh_obj.to_dict()
    fn = _native_fn("diagnose_precipitation_type")

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        if is_dataset(temperature):
            xr = import_xarray()
            ds = temperature
            t_da = _pick_var(ds, None, ("t", "T", "temperature", "temp", "ta"))
            if t_da is None:
                raise ValueError(
                    "Dataset must contain temperature variable ('t' or 'temperature')"
                )
            t_da, _ = convert_to_si(t_da, "temperature", name="temperature")
            vdim = _detect_vertical_dim(t_da, dim)
            q_da = _pick_var(
                ds,
                specific_humidity,
                ("q", "Q", "specific_humidity", "hus"),
                require_dim=vdim,
            )
            if q_da is not None:
                q_da, _ = convert_to_si(
                    q_da, "specific_humidity", name="specific_humidity"
                )
            ts_da = _pick_var(ds, t_sfc, ("t2m", "2t", "t_sfc", "skt", "ts", "TS"))
            if ts_da is not None:
                ts_da, _ = convert_to_si(ts_da, "temperature", name="t_sfc")
            pr_da = _pick_var(ds, precip, ("tp", "precip", "pr"))
            return _ptype(
                t_da,
                vdim=vdim,
                pressure=pressure,
                specific_humidity=q_da,
                ak=ak,
                bk=bk,
                surface_pressure=surface_pressure,
                hybrid_coefficients=hybrid_coefficients,
                t_sfc=ts_da,
                precip=pr_da,
                use_wet_bulb=use_wet_bulb,
                precip_threshold=precip_threshold,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                ds=ds,
                fn=fn,
                xr=xr,
                constants=tc,
                thresholds=thresh_dict,
            )

        temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
        if specific_humidity is not None:
            specific_humidity, _ = convert_to_si(
                specific_humidity, "specific_humidity", name="specific_humidity"
            )
        if t_sfc is not None:
            t_sfc, _ = convert_to_si(t_sfc, "temperature", name="t_sfc")

        if is_dataarray(temperature):
            xr = import_xarray()
            vdim = _detect_vertical_dim(temperature, dim)
            return _ptype(
                temperature,
                vdim=vdim,
                pressure=pressure,
                specific_humidity=specific_humidity,
                ak=ak,
                bk=bk,
                surface_pressure=surface_pressure,
                hybrid_coefficients=hybrid_coefficients,
                t_sfc=t_sfc,
                precip=precip,
                use_wet_bulb=use_wet_bulb,
                precip_threshold=precip_threshold,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                ds=None,
                fn=fn,
                xr=xr,
                constants=tc,
                thresholds=thresh_dict,
            )

        t_arr = np.asarray(temperature)
        p_np = _as_array_or_none(
            pressure_to_pa_obj(pressure) if is_dataarray(pressure) else pressure
        )
        q_np = _as_array_or_none(specific_humidity)
        sp_np = _as_array_or_none(normalize_surface_pressure_to_pa(surface_pressure))
        ts_np = _as_array_or_none(t_sfc)
        pr_np = _as_array_or_none(precip)
        ak_np, bk_np, ax, norm_ax, other_shape = _resolve_array_hybrid_and_axis(
            t_arr,
            axis=axis,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            pressure=p_np,
        )
        in_dtype = _resolve_weather_work_dtype(t_arr, p_np, q_np, sp_np, ts_np, pr_np)
        should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
            t_arr.shape,
            axis=norm_ax,
            itemsize=in_dtype.itemsize,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=1 + int(q_np is not None and use_wet_bulb),
            name="diagnose_precipitation_type",
        )
        if (
            should_stream
            and ak_np is not None
            and bk_np is not None
            and sp_np is not None
        ):
            from .streaming import StreamingPrecipitationTypeAccumulator

            sp_flat = _flatten_surface(sp_np, target_shape=other_shape)
            ts_flat = _flatten_surface(ts_np, target_shape=other_shape)
            pr_flat = _flatten_surface(pr_np, target_shape=other_shape)
            q_src = q_np if (q_np is not None and use_wet_bulb) else None
            acc = StreamingPrecipitationTypeAccumulator.hybrid(
                ak_np,
                bk_np,
                sp_flat,
                top_pressure_pa=0.0,
                constants=tc,
                input_itemsize=in_dtype.itemsize,
                t_sfc=ts_flat,
                use_wet_bulb=bool(use_wet_bulb),
                precip_threshold=float(precip_threshold),
                thresholds=thresh_dict,
            )

            def _fetch_ptype_chunk(ks: int, ke: int) -> tuple[Any, ...]:
                t_sub = t_arr[(slice(None),) * norm_ax + (slice(ks, ke),)]
                return (
                    view_nd_strided_3d(t_sub, norm_ax, in_dtype)[0],
                    pr_flat,
                    _slice_optional_3d_chunk(
                        q_src,
                        ks,
                        ke,
                        target_shape=t_sub.shape,
                        vdim=None,
                        axis=norm_ax,
                        dtype=in_dtype,
                    ),
                )

            res = _run_early_exit_hybrid_stream(
                acc,
                nlev=int(t_arr.shape[norm_ax]),
                direction=hybrid_stream_direction(ak_np, bk_np, sp_flat),
                explicit_chunk_levels=v_chunk_explicit,
                fetch_fn=_fetch_ptype_chunk,
            )
            return np.asarray(res, dtype=np.int32).reshape(other_shape)

        other_shape = t_arr.shape[:norm_ax] + t_arr.shape[norm_ax + 1 :]
        nlev = int(t_arr.shape[norm_ax])
        ncol = _prod(other_shape)
        batch_cols = _resolve_col_batch_size(
            ncol,
            nlev,
            in_dtype.itemsize,
            name="diagnose_precipitation_type",
            n_fields=1
            + int(q_np is not None)
            + int(p_np is not None and p_np.ndim > 1),
        )
        if batch_cols < ncol and len(other_shape) >= 1:
            out = np.empty(other_shape, dtype=np.int32)
            for nd_sel, _, _ in _iter_contiguous_col_slices(other_shape, batch_cols):
                full_sel = nd_sel[:norm_ax] + (slice(None),) + nd_sel[norm_ax:]
                p_sub = (
                    p_np
                    if (p_np is None or p_np.ndim <= 1)
                    else _slice_axis_batch(
                        p_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    )
                )
                out[nd_sel] = fn(
                    t_arr[full_sel],
                    pressure=p_sub,
                    specific_humidity=_slice_axis_batch(
                        q_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    ),
                    ak=ak_np,
                    bk=bk_np,
                    surface_pressure=_slice_axis_batch(
                        sp_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    ),
                    t_sfc=_slice_axis_batch(
                        ts_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    ),
                    precip=_slice_axis_batch(
                        pr_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    ),
                    axis=ax,
                    use_wet_bulb=bool(use_wet_bulb),
                    precip_threshold=float(precip_threshold),
                    constants=tc,
                    thresholds=thresh_dict,
                )
            return out

        return fn(
            t_arr,
            pressure=p_np,
            specific_humidity=q_np,
            ak=ak_np,
            bk=bk_np,
            surface_pressure=sp_np,
            t_sfc=ts_np,
            precip=pr_np,
            axis=ax,
            use_wet_bulb=bool(use_wet_bulb),
            precip_threshold=float(precip_threshold),
            constants=tc,
            thresholds=thresh_dict,
        )


def _ptype(
    t_da: Any,
    *,
    vdim: str,
    pressure: Any,
    specific_humidity: Any,
    ak: Any,
    bk: Any,
    surface_pressure: Any,
    hybrid_coefficients: Any,
    t_sfc: Any,
    precip: Any,
    use_wet_bulb: bool,
    precip_threshold: float,
    chunks: Any,
    auto_stream: bool | None,
    keep_attrs: bool,
    ds: Any,
    fn: Any,
    xr: Any,
    constants: Any = None,
    thresholds: dict[str, float] | None = None,
) -> Any:
    t_dims = tuple(t_da.dims)
    ax = t_dims.index(vdim)
    q_obj = _align_labeled_obj(specific_humidity, t_dims, vdim, template=t_da)
    ts_obj = _align_labeled_obj(t_sfc, t_dims, vdim, template=t_da)
    pr_obj = _align_labeled_obj(precip, t_dims, vdim, template=t_da)
    coord_mode, ak_np, bk_np, sp_obj, p_obj, _ = _resolve_weather_da_coords(
        t_da,
        vdim=vdim,
        pressure=pressure,
        ak=ak,
        bk=bk,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        ds=ds,
    )

    in_dtype = _resolve_weather_work_dtype(t_da, p_obj, q_obj, sp_obj, ts_obj, pr_obj)
    n_3d = 1 + int(q_obj is not None and use_wet_bulb)
    should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
        _resolve_vertical_streaming_plan(
            t_da,
            vdim=vdim,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=n_3d,
            name="diagnose_precipitation_type",
        )
    )
    use_streaming_acc = coord_mode == "hybrid" and should_stream
    lead_chunks = _resolve_weather_lead_chunks(
        t_da,
        vdim=vdim,
        n_3d=n_3d,
        name="diagnose_precipitation_type",
        lead_chunks=lead_chunks,
        use_streaming_acc=use_streaming_acc,
        auto_stream=auto_stream,
    )

    def _run_block(
        selection: dict[str, slice], t_blk: Any, block_surf_shape: tuple[int, ...]
    ) -> dict[str, np.ndarray]:
        if use_streaming_acc:
            from .streaming import StreamingPrecipitationTypeAccumulator

            sp_flat = _flatten_surface(
                _slice_weather_obj(sp_obj, selection, t_dims, vdim),
                target_shape=block_surf_shape,
            )
            ts_flat = _flatten_surface(
                _slice_weather_obj(ts_obj, selection, t_dims, vdim),
                target_shape=block_surf_shape,
            )
            pr_flat = _flatten_surface(
                _slice_weather_obj(pr_obj, selection, t_dims, vdim),
                target_shape=block_surf_shape,
            )
            q_blk: Any = None
            if q_obj is not None and use_wet_bulb:
                q_blk = _slice_stream_aux_obj(q_obj, selection, t_dims, vdim)
            acc = StreamingPrecipitationTypeAccumulator.hybrid(
                ak_np,
                bk_np,
                sp_flat,
                top_pressure_pa=0.0,
                constants=constants,
                input_itemsize=in_dtype.itemsize,
                t_sfc=ts_flat,
                use_wet_bulb=bool(use_wet_bulb),
                precip_threshold=float(precip_threshold),
                thresholds=thresholds,
            )

            def _fetch_ptype(
                ks: int,
                ke: int,
                _tb: Any = t_blk,
                _pf: Any = pr_flat,
                _qb: Any = q_blk,
            ) -> tuple[Any, ...]:
                t_sel = _tb.isel({vdim: slice(ks, ke)})
                return (
                    view_da_strided_3d(t_sel, vdim, in_dtype)[0],
                    _pf,
                    _slice_optional_3d_chunk(
                        _qb,
                        ks,
                        ke,
                        target_shape=tuple(t_sel.shape),
                        vdim=vdim,
                        axis=ax,
                        dtype=in_dtype,
                    ),
                )

            res = _run_early_exit_hybrid_stream(
                acc,
                nlev=int(t_blk.sizes[vdim]),
                direction=hybrid_stream_direction(ak_np, bk_np, sp_flat),
                explicit_chunk_levels=v_chunk_explicit,
                storage_chunk_levels=storage_chunk_levels,
                fetch_fn=_fetch_ptype,
            )
            out_b = np.asarray(res, dtype=np.int32).reshape(block_surf_shape)
        else:
            out_b = fn(
                _slice_weather_obj(t_blk, {}, t_dims, vdim),
                pressure=_slice_weather_obj(p_obj, selection, t_dims, vdim),
                specific_humidity=_slice_weather_obj(q_obj, selection, t_dims, vdim),
                ak=ak_np,
                bk=bk_np,
                surface_pressure=_slice_weather_obj(sp_obj, selection, t_dims, vdim),
                t_sfc=_slice_weather_obj(ts_obj, selection, t_dims, vdim),
                precip=_slice_weather_obj(pr_obj, selection, t_dims, vdim),
                axis=ax,
                use_wet_bulb=bool(use_wet_bulb),
                precip_threshold=float(precip_threshold),
                constants=constants,
                thresholds=thresholds,
            )
        return {"ptype": out_b}

    surf_dims, coords, gm_attr, out_arrays = _run_labeled_surface_chunks(
        t_da,
        vdim=vdim,
        lead_chunks=lead_chunks,
        out_specs=(("ptype", np.dtype(np.int32), False),),
        block_fn=_run_block,
    )
    out = out_arrays["ptype"]
    assert out is not None
    attrs = dict(t_da.attrs) if keep_attrs else {}
    for stale in ("standard_name", "long_name", "units"):
        attrs.pop(stale, None)
    attrs.update(
        {
            "standard_name": "precipitation_type",
            "long_name": "WMO 4.201 precipitation type",
            "units": "1",
            "flag_values": np.array([0, 1, 3, 5, 6, 7, 8], dtype=np.int32),
            "flag_meanings": "no_precipitation rain freezing_rain snow wet_snow mixture_of_rain_and_snow ice_pellets",
            "vertical_native_path": "PTYPE",
            **(gm_attr if keep_attrs else {}),
        }
    )
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_precipitation_type use_wet_bulb={bool(use_wet_bulb)}",
                constants,
            ),
        )
    return xr.DataArray(out, dims=surf_dims, coords=coords, attrs=attrs, name="ptype")


# ===========================================================================
# 4. Cloud Base & BKN Ceiling Height
# ===========================================================================


def diagnose_cloud_base(
    cloud_cover: Any,
    *,
    pressure: Any = None,
    height: Any = None,
    temperature: Any = None,
    specific_humidity: Any = None,
    ak: Any = None,
    bk: Any = None,
    surface_pressure: Any = None,
    hybrid_coefficients: Any = None,
    z_sfc: Any = None,
    orography_geopotential: Any = None,
    base_threshold: float = 0.01,
    ceiling_threshold: float = 0.5,
    lcl_fallback: bool = False,
    interpolate: bool = False,
    axis: int | None = None,
    dim: str | None = None,
    chunks: Any = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
) -> Any:
    """Diagnose cloud base and BKN (> 4 octas) ceiling height [m].

    Supports hybrid model levels, pressure levels (hydrostatic height via ``t``/``q``
    or standard atmosphere), and explicit geometric/geopotential ``height`` levels.
    Clear-sky columns return ``NaN`` unless ``lcl_fallback=True`` (which computes
    the surface Lifted Condensation Level when ``temperature`` and
    ``specific_humidity`` are supplied).
    """
    tc = coerce_constants(constants)
    g_val = gravity_for_constants(tc)
    fn = _native_fn("diagnose_cloud_base")

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        if is_dataset(cloud_cover):
            xr = import_xarray()
            ds = cloud_cover
            cc_da = _pick_var(ds, None, ("cc", "cl", "cloud_cover", "clt"))
            if cc_da is None:
                raise ValueError(
                    "Dataset must contain cloud fraction variable ('cc' or 'cloud_cover')"
                )
            cc_da, _ = convert_to_si(cc_da, "dimensionless", name="cloud_cover")
            vdim = _detect_vertical_dim(cc_da, dim)
            t_da = _pick_var(
                ds,
                temperature,
                ("t", "T", "temperature", "temp", "ta"),
                require_dim=vdim,
            )
            if t_da is not None:
                t_da, _ = convert_to_si(t_da, "temperature", name="temperature")
            q_da = _pick_var(
                ds,
                specific_humidity,
                ("q", "Q", "specific_humidity", "hus"),
                require_dim=vdim,
            )
            if q_da is not None:
                q_da, _ = convert_to_si(
                    q_da, "specific_humidity", name="specific_humidity"
                )
            h_da = _pick_var(
                ds, height, ("gh", "height", "geopotential_height"), require_dim=vdim
            )
            if h_da is not None:
                h_da, _ = convert_to_si(h_da, "height", name="height")
            if h_da is None and "z" in ds.data_vars and vdim in ds["z"].dims:
                z_si, _ = convert_to_si(ds["z"], "geopotential", name="z")
                h_da = z_si / g_val
            zs_obj = _resolve_surface_z_sfc_obj(
                z_sfc=z_sfc,
                orography_geopotential=orography_geopotential,
                ds=ds,
                vert_dim=vdim,
                g_val=g_val,
            )
            return _cloud_base(
                cc_da,
                vdim=vdim,
                pressure=pressure,
                height=h_da,
                temperature=t_da,
                specific_humidity=q_da,
                ak=ak,
                bk=bk,
                surface_pressure=surface_pressure,
                hybrid_coefficients=hybrid_coefficients,
                zs_obj=zs_obj,
                base_threshold=base_threshold,
                ceiling_threshold=ceiling_threshold,
                lcl_fallback=lcl_fallback,
                interpolate=interpolate,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                ds=ds,
                fn=fn,
                xr=xr,
                constants=tc,
            )

        cloud_cover, _ = convert_to_si(cloud_cover, "dimensionless", name="cloud_cover")
        if height is not None:
            height, _ = convert_to_si(height, "height", name="height")
        if temperature is not None:
            temperature, _ = convert_to_si(
                temperature, "temperature", name="temperature"
            )
        if specific_humidity is not None:
            specific_humidity, _ = convert_to_si(
                specific_humidity, "specific_humidity", name="specific_humidity"
            )
        if z_sfc is not None:
            z_sfc, _ = convert_to_si(z_sfc, "height", name="z_sfc")
        if orography_geopotential is not None:
            orography_geopotential, _ = convert_to_si(
                orography_geopotential, "geopotential", name="orography_geopotential"
            )

        if is_dataarray(cloud_cover):
            xr = import_xarray()
            vdim = _detect_vertical_dim(cloud_cover, dim)
            zs_obj = _resolve_surface_z_sfc_obj(
                z_sfc=z_sfc,
                orography_geopotential=orography_geopotential,
                g_val=g_val,
            )
            return _cloud_base(
                cloud_cover,
                vdim=vdim,
                pressure=pressure,
                height=height,
                temperature=temperature,
                specific_humidity=specific_humidity,
                ak=ak,
                bk=bk,
                surface_pressure=surface_pressure,
                hybrid_coefficients=hybrid_coefficients,
                zs_obj=zs_obj,
                base_threshold=base_threshold,
                ceiling_threshold=ceiling_threshold,
                lcl_fallback=lcl_fallback,
                interpolate=interpolate,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                ds=None,
                fn=fn,
                xr=xr,
                constants=tc,
            )

        cc_arr = np.asarray(cloud_cover)
        p_np = _as_array_or_none(
            pressure_to_pa_obj(pressure) if is_dataarray(pressure) else pressure
        )
        h_np = _as_array_or_none(height)
        t_np = _as_array_or_none(temperature)
        q_np = _as_array_or_none(specific_humidity)
        sp_np = _as_array_or_none(normalize_surface_pressure_to_pa(surface_pressure))
        ak_np, bk_np, ax, norm_ax, other_shape = _resolve_array_hybrid_and_axis(
            cc_arr,
            axis=axis,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            pressure=p_np,
            height=h_np,
        )
        zs_arr = _as_array_or_none(
            _resolve_surface_z_sfc_obj(
                z_sfc=z_sfc,
                orography_geopotential=orography_geopotential,
                g_val=g_val,
            )
        )
        out_dtype = _resolve_weather_work_dtype(
            cc_arr, p_np, h_np, t_np, q_np, sp_np, zs_arr
        )
        should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
            cc_arr.shape,
            axis=norm_ax,
            itemsize=out_dtype.itemsize,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=1
            + int(t_np is not None)
            + int(q_np is not None)
            + int(h_np is not None),
            name="diagnose_cloud_base",
        )
        if (
            should_stream
            and ak_np is not None
            and bk_np is not None
            and sp_np is not None
            and h_np is None
            and t_np is not None
            and not lcl_fallback
            and not interpolate
        ):
            from .streaming import StreamingCloudBaseAccumulator

            sp_cols = _flatten_surface_to_columns(sp_np, other_shape)
            acc = StreamingCloudBaseAccumulator.hybrid(
                ak_np,
                bk_np,
                sp_cols,
                z_sfc=None
                if zs_arr is None
                else _flatten_surface_to_columns(zs_arr, other_shape),
                base_threshold=float(base_threshold),
                ceiling_threshold=float(ceiling_threshold),
                constants=tc,
                input_itemsize=out_dtype.itemsize,
            )
            res = _run_early_exit_hybrid_stream(
                acc,
                nlev=int(cc_arr.shape[norm_ax]),
                direction=hybrid_stream_direction(ak_np, bk_np, sp_cols),
                explicit_chunk_levels=v_chunk_explicit,
                fetch_fn=lambda ks, ke: (
                    _view_vertical_window(
                        cc_arr, ks, ke, vdim=None, axis=norm_ax, dtype=out_dtype
                    ),
                    _view_vertical_window(
                        t_np, ks, ke, vdim=None, axis=norm_ax, dtype=out_dtype
                    ),
                    _view_vertical_window(
                        q_np, ks, ke, vdim=None, axis=norm_ax, dtype=out_dtype
                    ),
                ),
            )
            return {
                k: np.asarray(res[k], dtype=out_dtype).reshape(other_shape)
                for k in (
                    "cloud_base",
                    "ceiling",
                    "cloud_base_above_orography",
                    "ceiling_above_orography",
                    "cloud_base_pressure",
                    "ceiling_pressure",
                )
            }

        other_shape = cc_arr.shape[:norm_ax] + cc_arr.shape[norm_ax + 1 :]
        nlev = int(cc_arr.shape[norm_ax])
        ncol = _prod(other_shape)
        batch_cols = _resolve_col_batch_size(
            ncol,
            nlev,
            out_dtype.itemsize,
            name="diagnose_cloud_base",
            n_fields=1
            + int(t_np is not None)
            + int(q_np is not None)
            + int(h_np is not None),
        )
        if batch_cols < ncol and len(other_shape) >= 1:
            zb_out = np.empty(other_shape, dtype=out_dtype)
            zc_out = np.empty(other_shape, dtype=out_dtype)
            zba_out = np.empty(other_shape, dtype=out_dtype)
            zca_out = np.empty(other_shape, dtype=out_dtype)
            pb_out: np.ndarray | None = None
            pc_out: np.ndarray | None = None
            for nd_sel, _, _ in _iter_contiguous_col_slices(other_shape, batch_cols):
                full_sel = nd_sel[:norm_ax] + (slice(None),) + nd_sel[norm_ax:]
                p_sub = (
                    p_np
                    if (p_np is None or p_np.ndim <= 1)
                    else _slice_axis_batch(
                        p_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    )
                )
                h_sub = (
                    h_np
                    if (h_np is None or h_np.ndim <= 1)
                    else _slice_axis_batch(
                        h_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    )
                )
                zb_b, zc_b, zba_b, zca_b, pb_b, pc_b = fn(
                    cc_arr[full_sel],
                    pressure=p_sub,
                    height=h_sub,
                    temperature=_slice_axis_batch(
                        t_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    ),
                    specific_humidity=_slice_axis_batch(
                        q_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    ),
                    ak=ak_np,
                    bk=bk_np,
                    surface_pressure=_slice_axis_batch(
                        sp_np,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    ),
                    z_sfc=_slice_axis_batch(
                        zs_arr,
                        norm_ax=norm_ax,
                        nd_sel=nd_sel,
                        other_shape=other_shape,
                        nlev=nlev,
                    ),
                    axis=ax,
                    base_threshold=float(base_threshold),
                    ceiling_threshold=float(ceiling_threshold),
                    lcl_fallback=bool(lcl_fallback),
                    interpolate=bool(interpolate),
                    constants=tc,
                )
                zb_out[nd_sel] = zb_b
                zc_out[nd_sel] = zc_b
                zba_out[nd_sel] = zba_b
                zca_out[nd_sel] = zca_b
                if pb_b is not None:
                    if pb_out is None:
                        pb_out = np.empty(other_shape, dtype=out_dtype)
                    pb_out[nd_sel] = pb_b
                if pc_b is not None:
                    if pc_out is None:
                        pc_out = np.empty(other_shape, dtype=out_dtype)
                    pc_out[nd_sel] = pc_b
            zb, zc, zba, zca, pb, pc = zb_out, zc_out, zba_out, zca_out, pb_out, pc_out
        else:
            zb, zc, zba, zca, pb, pc = fn(
                cc_arr,
                pressure=p_np,
                height=h_np,
                temperature=t_np,
                specific_humidity=q_np,
                ak=ak_np,
                bk=bk_np,
                surface_pressure=sp_np,
                z_sfc=zs_arr,
                axis=ax,
                base_threshold=float(base_threshold),
                ceiling_threshold=float(ceiling_threshold),
                lcl_fallback=bool(lcl_fallback),
                interpolate=bool(interpolate),
                constants=tc,
            )
    out: dict[str, np.ndarray] = {
        "cloud_base": zb,
        "ceiling": zc,
        "cloud_base_above_orography": zba,
        "ceiling_above_orography": zca,
    }
    if pb is not None:
        out["cloud_base_pressure"] = pb
    if pc is not None:
        out["ceiling_pressure"] = pc
    return out


def _cloud_base(
    cc_da: Any,
    *,
    vdim: str,
    pressure: Any,
    height: Any,
    temperature: Any,
    specific_humidity: Any,
    ak: Any,
    bk: Any,
    surface_pressure: Any,
    hybrid_coefficients: Any,
    zs_obj: Any,
    base_threshold: float,
    ceiling_threshold: float,
    lcl_fallback: bool,
    interpolate: bool,
    chunks: Any,
    auto_stream: bool | None,
    keep_attrs: bool,
    ds: Any,
    fn: Any,
    xr: Any,
    constants: Any = None,
) -> Any:
    cc_dims = tuple(cc_da.dims)
    ax = cc_dims.index(vdim)
    h_obj = _align_labeled_obj(height, cc_dims, vdim, template=cc_da)
    t_obj = _align_labeled_obj(temperature, cc_dims, vdim, template=cc_da)
    q_obj = _align_labeled_obj(specific_humidity, cc_dims, vdim, template=cc_da)
    zs_aligned = _align_labeled_obj(zs_obj, cc_dims, vdim, template=cc_da)
    coord_mode, ak_np, bk_np, sp_obj, p_obj, coord_h_obj = _resolve_weather_da_coords(
        cc_da,
        vdim=vdim,
        pressure=pressure,
        ak=ak,
        bk=bk,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        ds=ds,
        height_obj=h_obj,
        allow_height_coord=True,
    )
    if coord_mode == "height" and h_obj is None:
        h_obj = coord_h_obj

    out_dtype = _resolve_weather_work_dtype(
        cc_da, p_obj, h_obj, t_obj, q_obj, sp_obj, zs_aligned
    )
    n_3d = 1 + int(t_obj is not None) + int(q_obj is not None) + int(h_obj is not None)
    should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
        _resolve_vertical_streaming_plan(
            cc_da,
            vdim=vdim,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=n_3d,
            name="diagnose_cloud_base",
        )
    )
    use_streaming_acc = (
        coord_mode == "hybrid"
        and h_obj is None
        and t_obj is not None
        and not lcl_fallback
        and not interpolate
        and should_stream
    )
    lead_chunks = _resolve_weather_lead_chunks(
        cc_da,
        vdim=vdim,
        n_3d=n_3d,
        name="diagnose_cloud_base",
        lead_chunks=lead_chunks,
        use_streaming_acc=use_streaming_acc,
        auto_stream=auto_stream,
    )

    def _run_block(
        selection: dict[str, slice], cc_blk: Any, block_surf_shape: tuple[int, ...]
    ) -> dict[str, np.ndarray | None]:
        zs_blk = _slice_weather_obj(zs_aligned, selection, cc_dims, vdim)
        if use_streaming_acc:
            from .streaming import StreamingCloudBaseAccumulator

            t_blk = _slice_stream_aux_obj(t_obj, selection, cc_dims, vdim)
            q_blk = _slice_stream_aux_obj(q_obj, selection, cc_dims, vdim)
            sp_blk = _slice_weather_obj(sp_obj, selection, cc_dims, vdim)
            sp_cols = _flatten_surface(sp_blk, target_shape=block_surf_shape)
            acc = StreamingCloudBaseAccumulator.hybrid(
                ak_np,
                bk_np,
                sp_cols,
                z_sfc=_flatten_surface(zs_blk, target_shape=block_surf_shape),
                base_threshold=float(base_threshold),
                ceiling_threshold=float(ceiling_threshold),
                constants=constants,
                input_itemsize=out_dtype.itemsize,
            )

            def _fetch_cb(
                ks: int, ke: int, _cb: Any = cc_blk, _tb: Any = t_blk, _qb: Any = q_blk
            ) -> tuple[Any, ...]:
                return (
                    _view_vertical_window(
                        _cb, ks, ke, vdim=vdim, axis=ax, dtype=out_dtype
                    ),
                    _view_vertical_window(
                        _tb, ks, ke, vdim=vdim, axis=ax, dtype=out_dtype
                    ),
                    _view_vertical_window(
                        _qb, ks, ke, vdim=vdim, axis=ax, dtype=out_dtype
                    ),
                )

            res = _run_early_exit_hybrid_stream(
                acc,
                nlev=int(cc_blk.sizes[vdim]),
                direction=hybrid_stream_direction(ak_np, bk_np, sp_cols),
                explicit_chunk_levels=v_chunk_explicit,
                storage_chunk_levels=storage_chunk_levels,
                fetch_fn=_fetch_cb,
            )
            return {
                k: np.asarray(res[k], dtype=out_dtype).reshape(block_surf_shape)
                for k in (
                    "cloud_base",
                    "ceiling",
                    "cloud_base_above_orography",
                    "ceiling_above_orography",
                    "cloud_base_pressure",
                    "ceiling_pressure",
                )
            }
        zb_b, zc_b, zba_b, zca_b, pb_b, pc_b = fn(
            _slice_weather_obj(cc_blk, {}, cc_dims, vdim),
            pressure=_slice_weather_obj(
                p_obj, selection, cc_dims, vdim, allow_surface_slice=False
            ),
            height=_slice_weather_obj(
                h_obj, selection, cc_dims, vdim, allow_surface_slice=False
            ),
            temperature=_slice_weather_obj(
                t_obj, selection, cc_dims, vdim, allow_surface_slice=False
            ),
            specific_humidity=_slice_weather_obj(
                q_obj, selection, cc_dims, vdim, allow_surface_slice=False
            ),
            ak=ak_np,
            bk=bk_np,
            surface_pressure=_slice_weather_obj(sp_obj, selection, cc_dims, vdim),
            z_sfc=zs_blk,
            axis=ax,
            base_threshold=float(base_threshold),
            ceiling_threshold=float(ceiling_threshold),
            lcl_fallback=bool(lcl_fallback),
            interpolate=bool(interpolate),
            constants=constants,
        )
        return {
            "cloud_base": zb_b,
            "ceiling": zc_b,
            "cloud_base_above_orography": zba_b,
            "ceiling_above_orography": zca_b,
            "cloud_base_pressure": pb_b,
            "ceiling_pressure": pc_b,
        }

    surf_dims, coords, gm_attr, out_arrays = _run_labeled_surface_chunks(
        cc_da,
        vdim=vdim,
        lead_chunks=lead_chunks,
        out_specs=(
            ("cloud_base", out_dtype, False),
            ("ceiling", out_dtype, False),
            ("cloud_base_above_orography", out_dtype, False),
            ("ceiling_above_orography", out_dtype, False),
            ("cloud_base_pressure", out_dtype, True),
            ("ceiling_pressure", out_dtype, True),
        ),
        block_fn=_run_block,
    )
    return _build_weather_dataset(
        cc_da,
        out_arrays,
        field_specs=(
            (
                "cloud_base",
                {
                    "standard_name": "cloud_base_altitude",
                    "long_name": "Cloud base height above sea level",
                    "units": "m",
                },
            ),
            (
                "ceiling",
                {
                    "standard_name": "cloud_ceiling_altitude",
                    "long_name": "Broken-sky ceiling height above sea level",
                    "units": "m",
                },
            ),
            (
                "cloud_base_above_orography",
                {"long_name": "Cloud base height above orography", "units": "m"},
            ),
            (
                "ceiling_above_orography",
                {
                    "long_name": "Broken-sky ceiling height above orography",
                    "units": "m",
                },
            ),
            (
                "cloud_base_pressure",
                {"long_name": "Cloud base pressure", "units": "Pa"},
            ),
            (
                "ceiling_pressure",
                {"long_name": "Broken-sky ceiling pressure", "units": "Pa"},
            ),
        ),
        surf_dims=surf_dims,
        coords=coords,
        gm_attr=gm_attr,
        ds=ds,
        native_path="CBASE",
        extra_attrs={
            "base_threshold": float(base_threshold),
            "ceiling_threshold": float(ceiling_threshold),
        },
        history_cmd=f"fullpos diagnose_cloud_base base={base_threshold:g} ceiling={ceiling_threshold:g} lcl_fallback={bool(lcl_fallback)}",
        keep_attrs=keep_attrs,
        constants=constants,
        xr_mod=xr,
    )


__all__ = [
    "diagnose_cloud_base",
    "diagnose_freezing_level",
    "diagnose_precipitation_type",
    "diagnose_wind_gust",
]
