from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from .._column_layout import stitch_target_into
from .._resource_budget import scoped_threads
from .._units import (
    convert_to_si,
    extract_pint_context,
    merge_pint_context,
    wrap_pint_output,
)
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray
from ..errors import FullposDimensionError
from ..grids import GaussianGrid
from ..metadata import append_history
from ..native import get_native_module, load_native_fn
from ._common import (
    _STANDARD_HORIZ_DIM_NAMES,
    _STANDARD_VERT_DIM_NAMES,
    normalize_surface_pressure_to_pa,
    pressure_array_in_pa,
    pressure_to_pa_da,
)
from ._hybrid import (
    _coefficients_from_source,
    _find_hybrid_dim,
    _resolve_hybrid_coeffs_from_context,
    _select_hybrid_coefficients_for_levels,
    validate_hybrid_ab_tolerant,
    validate_positive_finite_1d,
)
from ._lazy_blocks import (
    has_lazy_input,
    map_lazy_column_pp2dint,
    map_lazy_convert_vertical_velocity,
    map_lazy_pp2dint,
    map_lazy_ppvvel,
    map_lazy_srh,
)
from ._level_order import hybrid_stream_direction
from ._shape_utils import dim_sizes_equal, shape_has_unknown, shapes_equal
from ._stream_dispatch import (
    construct_dataset_nan_safe,
    flatten_surface_columns,
    leading_chunk_selections,
    native_float_dtype,
    output_selection,
    parse_chunks_arg,
    pressure_coord_in_pa,
    resolve_leading_chunks_arg,
    resolve_leading_slab_chunks,
    resolve_numpy_column_slab_size,
    resolve_surface_pressure,
    slice_aligned,
    validate_hybrid_data_array,
    validate_matching_field,
    validate_same_coords,
    view_da_strided_3d,
)
from .column_integral import (
    _auto_lead_chunks_for_budget,
    _budget_ctx,
    _iter_contiguous_col_slices,
    _prod,
    _resolve_col_batch_size,
    _resolve_vertical_streaming_plan,
    _run_early_exit_hybrid_stream,
)
from .config import (
    BunkersConfigLike,
    CapeBounds,
    CapeConfig,
    CapeConfigLike,
    PpThpwConfigLike,
    TropopauseConfig,
    coerce_bunkers_config,
    coerce_cape_bounds,
    coerce_cape_config,
    coerce_ppthpw_config,
    coerce_tropopause_config,
    resolve_config_fields,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_configs,
    gravity_for_constants,
)
from .diagnostics import (
    _PRESSURE_DIM_NAMES,
    _align_orography_field,
    _flatten_vertical_columns_typed,
    _normalize_diagnostic_pressure_levels,
    _unflatten_vertical_columns_typed,
)

if TYPE_CHECKING:
    import xarray as xr

_RG = 9.80665


def _get_vertical_native():
    """Return the cached native vertical extension module."""
    return get_native_module()


def _native_vertical_fn(name: str):
    """Resolve a native vertical Rust symbol via ``_get_vertical_native`` or ``load_native_fn``."""
    vertical_native = _get_vertical_native()
    fn = getattr(vertical_native, name, None)
    if fn is not None:
        return fn
    return load_native_fn(name)


def _resolve_checked_hybrid_coefficients(
    obj: xr.DataArray,
    hybrid_dim: str,
    *,
    hybrid_coefficients=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve hybrid coefficients and verify they match ``obj.sizes[hybrid_dim] + 1``."""
    resolved = _resolve_hybrid_coeffs_from_context(
        obj, hybrid_coefficients=hybrid_coefficients
    )
    if resolved is None:
        raise ValueError(
            "hybrid coefficients are required; pass hybrid_coefficients=... or use a GRIB-backed / CF hybrid Dataset"
        )
    ak, bk = resolved
    expected_half = obj.sizes[hybrid_dim] + 1
    ak, bk = _select_hybrid_coefficients_for_levels(
        obj,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        expected_half_levels=expected_half,
    )
    if ak.size != expected_half or bk.size != expected_half:
        raise ValueError(
            "hybrid coefficients do not match the input hybrid dimension: "
            f"expected {expected_half} half levels, got {ak.size} A and {bk.size} B values"
        )
    return ak, bk


_validate_matching_field = validate_matching_field


def _validate_chunks_for_dims(chunks: Any, dims: tuple[Any, ...], label: str) -> None:
    """Validate ``chunks`` integer or dimension mapping against ``dims``."""
    resolve_leading_chunks_arg(chunks, dims, label=label)


def _resolve_pressure_arg(
    coord_mode: str,
    p_resolved: Any,
    selection: dict[str, slice],
    vert_dim: str,
) -> Any:
    """Resolve 1-D or flattened N-D pressure array for one chunk selection."""
    if coord_mode == "pressure_1d":
        return p_resolved
    p_blk = p_resolved.isel(selection) if selection else p_resolved
    return _flatten_vertical_columns_typed(p_blk, vert_dim, np.dtype(np.float64))


def _view_strided_slice(
    obj: xr.DataArray,
    vert_dim: str,
    ks: int,
    ke: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Return a zero-copy 3D strided view of ``obj`` over vertical levels ``ks:ke``."""
    return view_da_strided_3d(obj.isel({vert_dim: slice(ks, ke)}), vert_dim, dtype)[0]


def _surface_coords_and_dims(
    template: xr.DataArray, vertical_dim: str
) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, np.ndarray]]:
    """Build surface output `(dims, shape, coords)` after collapsing `vertical_dim`."""
    dims = tuple(str(d) for d in template.dims if d != vertical_dim)
    shape = tuple(template.sizes[d] for d in dims)
    coords = {
        d: template.coords[d].values
        for d in dims
        if d in template.coords and template.coords[d].ndim == 1
    }
    return dims, shape, coords


def _surface_chunk_idx(
    selection: dict[str, slice], surface_dims: tuple[str, ...]
) -> tuple:
    """Convert a leading chunk selection to a tuple indexer for a surface output array."""
    return tuple(selection.get(d, slice(None)) for d in surface_dims)


def _run_surface_diagnostic_chunks(
    primary: xr.DataArray,
    *,
    vert_dim: str,
    lead_chunks: dict[str, int] | None,
    out_specs: tuple[tuple[str, np.dtype, bool], ...],
    block_fn,
) -> tuple[tuple[str, ...], dict[str, np.ndarray], dict[str, np.ndarray | None]]:
    """Execute a surface-output thermodynamic diagnostic over leading-dimension chunks."""
    if shape_has_unknown(primary.shape):
        raise FullposDimensionError(
            f"cannot run surface diagnostic on Dask input with unknown (nan) chunk sizes "
            f"{tuple(primary.shape)!r}; call .compute_chunk_sizes() on the input first"
        )
    surf_dims, surf_shape, surf_coords = _surface_coords_and_dims(primary, vert_dim)
    selections = list(
        leading_chunk_selections(primary, hybrid_dim=vert_dim, chunks=lead_chunks)
    )
    single_chunk = len(selections) == 1
    out_arrays: dict[str, np.ndarray | None] = {
        name: None if (single_chunk or optional) else np.empty(surf_shape, dtype=dtype)
        for name, dtype, optional in out_specs
    }
    for selection in selections:
        p_block = primary.isel(selection) if selection else primary
        block_surf_shape = tuple(p_block.sizes[d] for d in surf_dims)
        block_res = block_fn(selection, p_block, block_surf_shape)
        if single_chunk:
            for name, _, _ in out_specs:
                out_arrays[name] = block_res[name]
        else:
            idx = _surface_chunk_idx(selection, surf_dims)
            for name, _, _ in out_specs:
                val = block_res[name]
                target = out_arrays[name]
                if target is not None and val is not None:
                    target[idx] = val
    return surf_dims, surf_coords, out_arrays


def _wrap_thermo_dataset(
    template: xr.DataArray,
    out_arrays: Mapping[str, np.ndarray | None],
    *,
    field_specs: tuple[tuple[str, dict[str, Any]], ...],
    surf_dims: tuple[str, ...],
    surf_coords: dict[str, np.ndarray],
    native_path: str,
    extra_attrs: dict[str, Any],
    history_cmd: str,
    keep_attrs: bool,
    constants: Any,
    history_configs: tuple[tuple[str, Any], ...] = (),
) -> xr.Dataset:
    """Assemble a surface thermodynamic ``xr.Dataset`` with FULLPOS metadata and history."""
    xr_mod = import_xarray()
    data_vars = {
        name: xr_mod.DataArray(
            arr, dims=surf_dims, coords=surf_coords, attrs=field_attrs
        )
        for name, field_attrs in field_specs
        if (arr := out_arrays.get(name)) is not None
    }
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = native_path
    attrs.update(extra_attrs)
    if keep_attrs:
        attrs = append_history(
            attrs, format_history_with_configs(history_cmd, constants, *history_configs)
        )
    return construct_dataset_nan_safe(xr_mod, data_vars, attrs=attrs)


def _wrap_thermo_field_da(
    template: xr.DataArray,
    values: np.ndarray,
    *,
    name: Any,
    native_path: str,
    history_cmd: str,
    attrs_updates: dict[str, Any],
    keep_attrs: bool,
    constants: Any = None,
    history_configs: tuple[tuple[str, Any], ...] = (),
    dims: tuple[str, ...] | None = None,
    coords: Mapping[Any, Any] | None = None,
) -> xr.DataArray:
    """Attach FULLPOS metadata and history to a 3-D/N-D thermodynamic ``xr.DataArray``."""
    xr_mod = import_xarray()
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_native_path"] = native_path
    attrs.update(attrs_updates)
    if keep_attrs:
        attrs = append_history(
            attrs, format_history_with_configs(history_cmd, constants, *history_configs)
        )
    out_coords = (
        {
            str(d): template.coords[d].values
            for d in template.dims
            if d in template.coords and template.coords[d].ndim == 1
        }
        if coords is None
        else coords
    )
    return xr_mod.DataArray(
        values,
        dims=template.dims if dims is None else dims,
        coords=out_coords,
        attrs=attrs,
        name=name,
    )


def _infer_vertical_dim(
    reference: xr.DataArray,
    *,
    hybrid_dim: str | None,
    pressure_dim: str | None,
    prefer_pressure: bool = False,
) -> str:
    """Infer the vertical dimension of ``reference`` without blind axis-0 fallback."""
    if prefer_pressure:
        if pressure_dim is not None:
            return pressure_dim
        if hybrid_dim is not None:
            return hybrid_dim
    else:
        if hybrid_dim is not None:
            return hybrid_dim
        if pressure_dim is not None:
            return pressure_dim

    if reference.ndim == 1:
        return str(reference.dims[0])

    known_vert = [str(d) for d in reference.dims if str(d) in _STANDARD_VERT_DIM_NAMES]
    if len(known_vert) == 1:
        return known_vert[0]
    if len(known_vert) > 1:
        raise ValueError(
            f"ambiguous vertical dimension in input dims {tuple(reference.dims)!r}; "
            f"multiple vertical dimension names matched: {known_vert!r}"
        )

    non_horiz = [
        str(d) for d in reference.dims if str(d) not in _STANDARD_HORIZ_DIM_NAMES
    ]
    if len(non_horiz) == 1:
        return non_horiz[0]

    raise ValueError(
        f"cannot infer vertical dimension unambiguously from input dims {tuple(reference.dims)!r}; "
        "rename the vertical dimension to a standard vertical name or pass a 1-D pressure DataArray"
    )


def _align_pressure_coords(
    pressure: xr.DataArray,
    reference: xr.DataArray,
    dims: tuple[Any, ...],
) -> xr.DataArray:
    """Validate and lazily reindex shared 1-D coordinates of ``pressure`` to match ``reference``."""
    p_coords = pressure.coords
    ref_coords = reference.coords
    reindex_map: dict[Any, Any] = {}
    for dim in dims:
        if (
            dim in p_coords
            and dim in ref_coords
            and p_coords[dim].ndim == 1
            and ref_coords[dim].ndim == 1
        ):
            ref_coord = ref_coords[dim]
            p_coord = p_coords[dim]
            ref_vals = ref_coord.values
            p_vals = p_coord.values
            if p_vals is ref_vals and np.issubdtype(ref_vals.dtype, np.integer):
                continue
            if np.array_equal(p_vals, ref_vals):
                continue
            p_idx = pressure.indexes.get(dim)
            ref_idx = reference.indexes.get(dim)
            if (
                p_idx is None
                or ref_idx is None
                or not p_idx.is_unique
                or not ref_idx.is_unique
            ):
                raise ValueError(
                    f"pressure coordinate {dim!r} does not match input coordinate {dim!r}"
                )
            try:
                indexer = p_idx.get_indexer(ref_idx)
            except Exception as exc:
                raise ValueError(
                    f"pressure coordinate {dim!r} labels do not match input coordinate {dim!r}"
                ) from exc
            if np.any(indexer < 0):
                raise ValueError(
                    f"pressure coordinate {dim!r} labels do not match input coordinate {dim!r}"
                )
            reindex_map[dim] = ref_coord
    if reindex_map:
        pressure = pressure.reindex(reindex_map)
    return pressure


def _resolve_vertical_axis_and_pressure(
    reference: xr.DataArray,
    *,
    pressure: xr.DataArray | np.ndarray | None,
    surface_pressure: xr.DataArray | None,
    hybrid_coefficients,
    chunks: dict[str, int] | int | None,
    fn_name: str,
):
    """Resolve vertical coordinate mode: explicit pressure (1D/ND), hybrid (ak, bk, ps), or pressure coord."""
    _validate_chunks_for_dims(chunks, reference.dims, "input")
    xr_mod = import_xarray()
    hybrid_dim = _find_hybrid_dim(reference)
    pressure_dim = next((d for d in _PRESSURE_DIM_NAMES if d in reference.dims), None)

    if pressure is not None:
        if is_dataarray(pressure):
            p_da_in: Any = pressure
            if (
                p_da_in.ndim == reference.ndim
                and set(p_da_in.dims) == set(reference.dims)
                and all(
                    dim_sizes_equal(p_da_in.sizes[d], reference.sizes[d])
                    for d in reference.dims
                )
            ):
                if p_da_in.dims != reference.dims:
                    p_da_in = p_da_in.transpose(*reference.dims)
                p_da_in = _align_pressure_coords(p_da_in, reference, reference.dims)
                vert_dim = _infer_vertical_dim(
                    reference, hybrid_dim=hybrid_dim, pressure_dim=pressure_dim
                )
                return (
                    "pressure_nd",
                    vert_dim,
                    pressure_to_pa_da(p_da_in, dim_name=vert_dim),
                    None,
                    None,
                    None,
                )
            if p_da_in.ndim == 1 and p_da_in.dims[0] in reference.dims:
                vert_dim = str(p_da_in.dims[0])
                if not dim_sizes_equal(
                    p_da_in.sizes[vert_dim], reference.sizes[vert_dim]
                ):
                    raise ValueError(
                        f"1-D pressure length ({p_da_in.sizes[vert_dim]}) does not match "
                        f"vertical dimension {vert_dim!r} ({reference.sizes[vert_dim]})"
                    )
                p_da_in = _align_pressure_coords(p_da_in, reference, (vert_dim,))
                return (
                    "pressure_1d",
                    vert_dim,
                    pressure_coord_in_pa(p_da_in, vert_dim),
                    None,
                    None,
                    None,
                )
            raise ValueError(
                "pressure DataArray must match input dims/shape or be 1-D along an input dimension"
            )
        p_si, _ = convert_to_si(pressure, "pressure", name="pressure")
        if is_dask_array(p_si) and getattr(p_si, "ndim", 0) > 1:
            if not shapes_equal(tuple(p_si.shape), tuple(reference.shape)):
                raise ValueError(
                    f"pressure array shape {tuple(p_si.shape)} must be 1-D or match input shape {reference.shape}"
                )
            vert_dim = _infer_vertical_dim(
                reference, hybrid_dim=hybrid_dim, pressure_dim=pressure_dim
            )
            p_da = xr_mod.DataArray(p_si, dims=reference.dims, coords=reference.coords)
            return ("pressure_nd", vert_dim, p_da, None, None, None)
        p_arr = np.asarray(p_si, dtype=np.float64)
        if p_arr.ndim == 1:
            vert_dim = _infer_vertical_dim(
                reference,
                hybrid_dim=hybrid_dim,
                pressure_dim=pressure_dim,
                prefer_pressure=True,
            )
            if p_arr.size != reference.sizes[vert_dim]:
                raise ValueError(
                    f"1-D pressure length ({p_arr.size}) does not match vertical dimension "
                    f"{vert_dim!r} ({reference.sizes[vert_dim]})"
                )
            return (
                "pressure_1d",
                vert_dim,
                np.ascontiguousarray(p_arr, dtype=np.float64),
                None,
                None,
                None,
            )
        if shapes_equal(p_arr.shape, reference.shape):
            vert_dim = _infer_vertical_dim(
                reference, hybrid_dim=hybrid_dim, pressure_dim=pressure_dim
            )
            p_da = xr_mod.DataArray(p_arr, dims=reference.dims, coords=reference.coords)
            return ("pressure_nd", vert_dim, p_da, None, None, None)
        raise ValueError(
            f"pressure array shape {p_arr.shape} must be 1-D or match input shape {reference.shape}"
        )

    if hybrid_dim is not None:
        ak, bk = _resolve_checked_hybrid_coefficients(
            reference, hybrid_dim, hybrid_coefficients=hybrid_coefficients
        )
        ps = resolve_surface_pressure(reference, surface_pressure=surface_pressure)
        return ("hybrid", hybrid_dim, None, ak, bk, ps)

    if pressure_dim is not None:
        if pressure_dim not in reference.coords:
            raise ValueError(
                f"pressure dimension {pressure_dim!r} has no coordinate values; pass pressure=..."
            )
        p_1d = pressure_coord_in_pa(reference.coords[pressure_dim], pressure_dim)
        return ("pressure_1d", pressure_dim, p_1d, None, None, None)

    raise ValueError(
        f"{fn_name} requires either a hybrid dimension (with surface_pressure), "
        "a pressure coordinate ('pressure'/'plev'/'isobaricInhPa'/'isobaricInPa'), or explicit pressure=..."
    )


# ---------------------------------------------------------------------------
# 1. `SEAPRE` (`pp_obs/seapre.F90`) — Standard-Atmosphere Pressure Level Search
# ---------------------------------------------------------------------------


def diagnose_seapre(
    target_pressures,
    *,
    standard_pressures=None,
    hybrid_coefficients=None,
    reference_surface_pressure: float | None = None,
    constants: ThermodynamicConstantsLike = None,
) -> np.ndarray:
    """Search 1-based model level index(es) matching target pressure(s) via OpenIFS CY49R1 ``SEAPRE``.

    Ported verbatim from ``arpifs/pp_obs/seapre.F90``: finds the topmost 1-based model
    level ``KPARA`` whose standard-atmosphere full-level pressure ``PSTPRE(KPARA)``
    satisfies ``PARA <= PSTPRE(KPARA)``.

    Provide either explicit 1-D ``standard_pressures`` [Pa] OR ``hybrid_coefficients``
    (``(ak, bk)`` tuple, Dataset, or path; evaluated at ``reference_surface_pressure``,
    default ``VP00 = 100000 Pa``).
    """
    tc = coerce_constants(constants)
    para = pressure_array_in_pa(target_pressures, ravel=True)
    fn = _native_vertical_fn("seapre_level_search")
    if standard_pressures is not None:
        if hybrid_coefficients is not None:
            raise ValueError(
                "diagnose_seapre accepts either standard_pressures or hybrid_coefficients, not both"
            )
        pstpre = pressure_array_in_pa(standard_pressures, ravel=True)
        return np.asarray(fn(para, pstpre, None, None, None, tc), dtype=np.int32)
    if hybrid_coefficients is None:
        raise ValueError(
            "diagnose_seapre requires either standard_pressures=... or hybrid_coefficients=..."
        )
    ak, bk = _coefficients_from_source(hybrid_coefficients)
    return np.asarray(
        fn(para, None, ak, bk, reference_surface_pressure, tc), dtype=np.int32
    )


# ---------------------------------------------------------------------------
# 2. `TROPLEV` (`pp_obs/troplev.F90`) + WMO (1957) + Dynamical PV Tropopause
# ---------------------------------------------------------------------------


def diagnose_tropopause(
    temperature: xr.DataArray,
    *,
    surface_pressure: xr.DataArray | None = None,
    pressure: xr.DataArray | np.ndarray | None = None,
    specific_humidity: xr.DataArray | None = None,
    orography_geopotential: xr.DataArray | None = None,
    geopotential: xr.DataArray | None = None,
    hybrid_coefficients=None,
    method: str = "wmo",
    potential_vorticity: xr.DataArray | None = None,
    coriolis: xr.DataArray | None = None,
    pv_threshold: float = 2.0e-6,
    source_grid: str | GaussianGrid | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    config: TropopauseConfig | Mapping[str, Any] | str | None = None,
) -> xr.Dataset:
    """Diagnose tropopause pressure, temperature, and optional geopotential/height.

    Supported ``method`` values:
    - ``"wmo"`` (default): WMO (1957) 2 K/km thermal tropopause with continuous ``ln(p)`` crossing.
    - ``"troplev"`` / ``"simmons"``: Verbatim OpenIFS CY49R1/CY50R1 ``TROPLEV`` ($N^2 = 2.5 \\times 10^{-4}$).
    - ``"humidity"``: Verbatim OpenIFS CY49R1/CY50R1 ``TROPLEV`` humidity tropopause (``KTROPTYPE=2``).
    - ``"tropopause_layer"`` / ``"troplev_layer"`` / ``"stability_humidity"``: Verbatim OpenIFS CY50R1 ``TROPLEV``
      tropopause layer lower boundary (``KTROPTYPE=3``, requires ``specific_humidity``).
    - ``"troplev_wmo"`` / ``"openifs_wmo"`` / ``"wmo_discrete"``: Verbatim OpenIFS CY50R1 ``TROPLEV``
      discrete WMO tropopause (``KTROPTYPE=4``).
    - ``"pv"`` / ``"dynamical"``: Dynamical PV tropopause via native OpenIFS ``PPLTP`` at ``pv_threshold``
      (default ``2.0e-6`` = 2 PVU), returning tropopause pressure, temperature, and optional geopotential/height.
    """
    tc = coerce_constants(constants)
    if config is None:
        cfg_dict = None
    else:
        cfg_obj = coerce_tropopause_config(config)
        cfg_dict = None if cfg_obj is None else cfg_obj.to_dict()
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")
    temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
    if specific_humidity is not None:
        specific_humidity, _ = convert_to_si(
            specific_humidity, "specific_humidity", name="specific_humidity"
        )
    norm_method = method.strip().lower()
    if norm_method in {"pv", "dynamical"}:
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            return _diagnose_pv_tropopause(
                temperature,
                surface_pressure=surface_pressure,
                specific_humidity=specific_humidity,
                orography_geopotential=orography_geopotential,
                hybrid_coefficients=hybrid_coefficients,
                potential_vorticity=potential_vorticity,
                coriolis=coriolis,
                pv_threshold=pv_threshold,
                source_grid=source_grid,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                constants=tc,
            )
    if orography_geopotential is not None:
        orography_geopotential, _ = convert_to_si(
            orography_geopotential, "geopotential", name="orography_geopotential"
        )
    if geopotential is not None:
        geopotential, _ = convert_to_si(
            geopotential, "geopotential", name="geopotential"
        )

    mode_map = {
        "troplev": 0,
        "simmons": 0,
        "humidity": 1,
        "wmo": 2,
        "tropopause_layer": 3,
        "troplev_layer": 3,
        "stability_humidity": 3,
        "troplev_wmo": 4,
        "openifs_wmo": 4,
        "wmo_discrete": 4,
    }
    if norm_method not in mode_map:
        raise ValueError(
            f"unsupported tropopause method {method!r}; expected 'wmo', 'troplev', 'humidity', 'tropopause_layer', 'troplev_wmo', or 'pv'"
        )
    mode = mode_map[norm_method]

    if specific_humidity is not None:
        _validate_matching_field(
            specific_humidity,
            temperature,
            name="specific_humidity",
            ref_label="temperature",
        )

    coord_mode, vert_dim, p_resolved, ak, bk, ps = _resolve_vertical_axis_and_pressure(
        temperature,
        pressure=pressure,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        chunks=chunks,
        fn_name="diagnose_tropopause",
    )

    orog = None
    if orography_geopotential is not None:
        if coord_mode != "hybrid":
            raise ValueError(
                "orography_geopotential is only used with hybrid model-level inputs; pass geopotential=... for pressure levels"
            )
        orog = _align_orography_field(
            temperature, orography_geopotential, hybrid_dim=vert_dim
        )
    if geopotential is not None:
        _validate_matching_field(
            geopotential, temperature, name="geopotential", ref_label="temperature"
        )

    use_f32 = temperature.dtype == np.float32 and (
        specific_humidity is None or specific_humidity.dtype == np.float32
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            _resolve_vertical_streaming_plan(
                temperature,
                vdim=vert_dim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=1 + int(specific_humidity is not None),
                name="diagnose_tropopause",
            )
        )
        use_streaming_acc = (
            coord_mode == "hybrid" and geopotential is None and should_stream
        )
        if not use_streaming_acc:
            if lead_chunks is None and chunks is not None:
                lead_chunks = resolve_leading_chunks_arg(
                    chunks,
                    temperature.dims,
                    vdim=vert_dim,
                    label="temperature",
                )
            lead_chunks = _auto_lead_chunks_for_budget(
                temperature,
                vdim=vert_dim,
                n_3d_fields=1
                + int(specific_humidity is not None)
                + int(geopotential is not None),
                name="diagnose_tropopause",
                explicit_chunks=lead_chunks,
                auto_stream=auto_stream,
            )
        want_geop = orog is not None or geopotential is not None
        fn = _native_vertical_fn("diagnose_tropopause_pressure")

        def _run_tropo_block(
            selection: dict[str, slice],
            t_block: xr.DataArray,
            block_surf_shape: tuple[int, ...],
        ) -> dict[str, np.ndarray | None]:
            q_block = slice_aligned(specific_humidity, selection)
            if use_streaming_acc:
                from .streaming import StreamingTropopauseAccumulator

                assert ps is not None
                ps_block = slice_aligned(ps, selection)
                orog_block = None if orog is None else slice_aligned(orog, selection)
                ps_flat = flatten_surface_columns(ps_block)
                acc = StreamingTropopauseAccumulator.hybrid(
                    ak,
                    bk,
                    ps_flat,
                    constants=tc,
                    input_itemsize=out_dtype.itemsize,
                    mode=mode,
                    orog=None
                    if orog_block is None
                    else flatten_surface_columns(orog_block),
                    config=cfg_dict,
                )

                def _fetch_tropo(
                    ks: int, ke: int, _tb: Any = t_block, _qb: Any = q_block
                ) -> tuple[Any, ...]:
                    t_s = _view_strided_slice(_tb, vert_dim, ks, ke, out_dtype)
                    if _qb is None:
                        return (t_s,)
                    return (t_s, _view_strided_slice(_qb, vert_dim, ks, ke, out_dtype))

                res = _run_early_exit_hybrid_stream(
                    acc,
                    nlev=int(t_block.sizes[vert_dim]),
                    direction=hybrid_stream_direction(ak, bk, ps_flat),
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                    fetch_fn=_fetch_tropo,
                )
                return {
                    "level_index": np.asarray(
                        res["level_index"], dtype=np.int32
                    ).reshape(block_surf_shape),
                    "pressure": np.asarray(res["pressure"], dtype=out_dtype).reshape(
                        block_surf_shape
                    ),
                    "temperature": np.asarray(
                        res["temperature"], dtype=out_dtype
                    ).reshape(block_surf_shape),
                    "geopotential": (
                        np.asarray(res["geopotential"], dtype=out_dtype).reshape(
                            block_surf_shape
                        )
                        if (want_geop and "geopotential" in res)
                        else None
                    ),
                }

            if coord_mode == "hybrid":
                t_flat = _flatten_vertical_columns_typed(t_block, vert_dim, out_dtype)
                q_flat = (
                    None
                    if q_block is None
                    else _flatten_vertical_columns_typed(q_block, vert_dim, out_dtype)
                )
                assert ps is not None
                ps_block = slice_aligned(ps, selection)
                orog_block = None if orog is None else slice_aligned(orog, selection)
                lvls, pr, tp, gp = fn(
                    t_flat,
                    None,
                    ak,
                    bk,
                    flatten_surface_columns(ps_block),
                    q_flat,
                    None if orog_block is None else flatten_surface_columns(orog_block),
                    None,
                    mode,
                    constants=tc,
                    config=cfg_dict,
                )
            else:
                t_flat = _flatten_vertical_columns_typed(
                    t_block, vert_dim, native_float_dtype(t_block)
                )
                q_flat = (
                    None
                    if q_block is None
                    else _flatten_vertical_columns_typed(
                        q_block, vert_dim, native_float_dtype(q_block)
                    )
                )
                p_arg = _resolve_pressure_arg(
                    coord_mode, p_resolved, selection, vert_dim
                )
                g_block = slice_aligned(geopotential, selection)
                g_flat = (
                    None
                    if g_block is None
                    else _flatten_vertical_columns_typed(
                        g_block, vert_dim, native_float_dtype(g_block)
                    )
                )
                lvls, pr, tp, gp = fn(
                    t_flat,
                    p_arg,
                    None,
                    None,
                    None,
                    q_flat,
                    None,
                    g_flat,
                    mode,
                    constants=tc,
                    config=cfg_dict,
                )
            return {
                "level_index": np.asarray(lvls, dtype=np.int32).reshape(
                    block_surf_shape
                ),
                "pressure": np.asarray(pr, dtype=out_dtype).reshape(block_surf_shape),
                "temperature": np.asarray(tp, dtype=out_dtype).reshape(
                    block_surf_shape
                ),
                "geopotential": np.asarray(gp, dtype=out_dtype).reshape(
                    block_surf_shape
                )
                if (want_geop and gp is not None)
                else None,
            }

        surf_dims, surf_coords, out_arrays = _run_surface_diagnostic_chunks(
            temperature,
            vert_dim=vert_dim,
            lead_chunks=lead_chunks,
            out_specs=(
                ("level_index", np.dtype(np.int32), False),
                ("pressure", out_dtype, False),
                ("temperature", out_dtype, False),
                ("geopotential", out_dtype, not want_geop),
            ),
            block_fn=_run_tropo_block,
        )

    native_path = (
        "WMO_TROPOPAUSE"
        if mode == 2
        else "TROPLEV_WMO"
        if mode == 4
        else "TROPLEV_LAYER"
        if mode == 3
        else "TROPLEV"
    )
    z_out = out_arrays.get("geopotential")
    if z_out is not None:
        g_val = gravity_for_constants(tc)
        out_arrays["height"] = (z_out / np.asarray(g_val, dtype=out_dtype)).astype(
            out_dtype
        )
    return _wrap_thermo_dataset(
        temperature,
        out_arrays,
        field_specs=(
            (
                "pressure",
                {
                    "units": "Pa",
                    "long_name": "tropopause pressure",
                    "vertical_native_path": native_path,
                },
            ),
            (
                "temperature",
                {
                    "units": "K",
                    "long_name": "tropopause temperature",
                    "vertical_native_path": native_path,
                },
            ),
            (
                "level_index",
                {
                    "long_name": "1-based tropopause model level index",
                    "vertical_native_path": native_path,
                },
            ),
            (
                "geopotential",
                {
                    "units": "m**2 s**-2",
                    "long_name": "tropopause geopotential",
                    "vertical_native_path": native_path,
                },
            ),
            (
                "height",
                {
                    "units": "m",
                    "long_name": "tropopause geopotential height",
                    "vertical_native_path": native_path,
                },
            ),
        ),
        surf_dims=surf_dims,
        surf_coords=surf_coords,
        native_path=native_path,
        extra_attrs={"tropopause_method": norm_method},
        history_cmd=f"fullpos diagnose_tropopause method={norm_method}",
        keep_attrs=keep_attrs,
        constants=tc,
    )


def _diagnose_pv_tropopause(
    temperature: xr.DataArray,
    *,
    surface_pressure: xr.DataArray | None,
    specific_humidity: xr.DataArray | None,
    orography_geopotential: xr.DataArray | None,
    hybrid_coefficients,
    potential_vorticity: xr.DataArray | None,
    coriolis: xr.DataArray | None,
    pv_threshold: float,
    source_grid: str | GaussianGrid | None,
    chunks: Any,
    auto_stream: bool | None = None,
    keep_attrs: bool,
    constants=None,
) -> xr.Dataset:
    """Dynamical PV tropopause via native OpenIFS CY49R1 ``PPLTP`` + ``PPT`` + optional ``PPGEOP``."""
    if potential_vorticity is None:
        raise ValueError(
            "method='pv' requires potential_vorticity=... on hybrid model levels"
        )
    validate_hybrid_data_array(temperature, chunks=chunks, variable_name="temperature")
    _validate_matching_field(
        potential_vorticity,
        temperature,
        name="potential_vorticity",
        ref_label="temperature",
        validate_hybrid=True,
        chunks=chunks,
    )
    if specific_humidity is not None:
        _validate_matching_field(
            specific_humidity,
            temperature,
            name="specific_humidity",
            ref_label="temperature",
            validate_hybrid=True,
            chunks=chunks,
        )
    if pv_threshold <= 0.0 or not np.isfinite(pv_threshold):
        raise ValueError(
            f"pv_threshold must be positive and finite, got {pv_threshold}"
        )
    potential_vorticity, _ = convert_to_si(
        potential_vorticity, "potential_vorticity", name="potential_vorticity"
    )
    if orography_geopotential is not None:
        orography_geopotential, _ = convert_to_si(
            orography_geopotential, "geopotential", name="orography_geopotential"
        )

    from .potential_vorticity import _resolve_coriolis

    hybrid_dim = _find_hybrid_dim(temperature)
    assert hybrid_dim is not None
    ak, bk = _resolve_checked_hybrid_coefficients(
        temperature, hybrid_dim, hybrid_coefficients=hybrid_coefficients
    )
    ps = resolve_surface_pressure(temperature, surface_pressure=surface_pressure)
    corio = _resolve_coriolis(
        temperature, hybrid_dim=hybrid_dim, coriolis=coriolis, source_grid=source_grid
    )
    orog = (
        None
        if orography_geopotential is None
        else _align_orography_field(
            temperature, orography_geopotential, hybrid_dim=hybrid_dim
        )
    )

    pv_p_fn = _native_vertical_fn("potential_vorticity_pressures")
    col_ppt = _native_vertical_fn("column_pressure_ppt")
    col_ppgeop = (
        _native_vertical_fn("column_pressure_ppgeop") if orog is not None else None
    )
    pv_lvl = np.array([float(pv_threshold)], dtype=np.float64)

    def _run_pv_block(
        selection: dict[str, slice],
        t_block: xr.DataArray,
        block_surf_shape: tuple[int, ...],
    ) -> dict[str, np.ndarray | None]:
        pv_block = slice_aligned(potential_vorticity, selection)
        q_block = slice_aligned(specific_humidity, selection)
        ps_block = slice_aligned(ps, selection)
        cor_block = slice_aligned(corio, selection)

        t_flat = _flatten_vertical_columns_typed(
            t_block, hybrid_dim, np.dtype(np.float64)
        )
        pv_flat = _flatten_vertical_columns_typed(
            pv_block, hybrid_dim, np.dtype(np.float64)
        )
        ps_flat = flatten_surface_columns(ps_block)
        cor_flat = flatten_surface_columns(cor_block)

        tgt_p = np.ascontiguousarray(
            pv_p_fn(pv_flat, ak, bk, ps_flat, cor_flat, pv_lvl), dtype=np.float64
        )
        t_tr = np.asarray(
            col_ppt(t_flat, ak, bk, ps_flat, tgt_p, constants=constants),
            dtype=np.float64,
        )
        z_b = None
        if orog is not None and col_ppgeop is not None:
            orog_flat = flatten_surface_columns(slice_aligned(orog, selection))
            q_flat = (
                None
                if q_block is None
                else _flatten_vertical_columns_typed(
                    q_block, hybrid_dim, np.dtype(np.float64)
                )
            )
            z_tr = np.asarray(
                col_ppgeop(
                    t_flat,
                    ak,
                    bk,
                    ps_flat,
                    orog_flat,
                    tgt_p,
                    q_flat,
                    False,
                    constants=constants,
                ),
                dtype=np.float64,
            )
            z_b = z_tr[:, 0].reshape(block_surf_shape)
        return {
            "pressure": tgt_p[:, 0].reshape(block_surf_shape),
            "temperature": t_tr[:, 0].reshape(block_surf_shape),
            "geopotential": z_b,
        }

    pv_explicit_chunks = resolve_leading_chunks_arg(
        chunks,
        temperature.dims,
        vdim=hybrid_dim,
        label="temperature",
    )
    pv_lead_chunks = (
        pv_explicit_chunks
        if auto_stream is False
        else resolve_leading_slab_chunks(
            temperature,
            exclude_dims=(hybrid_dim,),
            vdim=hybrid_dim,
            nout=1,
            n_fields=2 + int(specific_humidity is not None),
            itemsize=8,
            vertical_streaming_supported=False,
            explicit_chunks=pv_explicit_chunks,
            force_stream=(auto_stream is True),
        )
    )
    surf_dims, surf_coords, out_arrays = _run_surface_diagnostic_chunks(
        temperature,
        vert_dim=hybrid_dim,
        lead_chunks=pv_lead_chunks,
        out_specs=(
            ("pressure", np.dtype(np.float64), False),
            ("temperature", np.dtype(np.float64), False),
            ("geopotential", np.dtype(np.float64), orog is None),
        ),
        block_fn=_run_pv_block,
    )
    z_out = out_arrays.get("geopotential")
    if z_out is not None:
        g_val = gravity_for_constants(constants)
        out_arrays["height"] = z_out / g_val
    return _wrap_thermo_dataset(
        temperature,
        out_arrays,
        field_specs=(
            (
                "pressure",
                {
                    "units": "Pa",
                    "long_name": "dynamical PV tropopause pressure",
                    "vertical_native_path": "PPLTP",
                },
            ),
            (
                "temperature",
                {
                    "units": "K",
                    "long_name": "dynamical PV tropopause temperature",
                    "vertical_native_path": "PPLTP + PPT",
                },
            ),
            (
                "geopotential",
                {
                    "units": "m**2 s**-2",
                    "long_name": "dynamical PV tropopause geopotential",
                    "vertical_native_path": "PPLTP + PPGEOP",
                },
            ),
            (
                "height",
                {
                    "units": "m",
                    "long_name": "dynamical PV tropopause geopotential height",
                    "vertical_native_path": "PPLTP + PPGEOP",
                },
            ),
        ),
        surf_dims=surf_dims,
        surf_coords=surf_coords,
        native_path="PPLTP",
        extra_attrs={"tropopause_method": "pv", "pv_threshold": float(pv_threshold)},
        history_cmd=f"fullpos diagnose_tropopause method=pv threshold={pv_threshold:g}",
        keep_attrs=keep_attrs,
        constants=constants,
    )


# ---------------------------------------------------------------------------
# 3. `PPVVEL` (`pp_obs/ppvvel.F90`) + Hydrostatic `omega <-> w`
# ---------------------------------------------------------------------------


def diagnose_vertical_velocity(
    vertical_velocity: xr.DataArray,
    *,
    levels=None,
    temperature: xr.DataArray | None = None,
    specific_humidity: xr.DataArray | None = None,
    surface_pressure: xr.DataArray | None = None,
    pressure: xr.DataArray | np.ndarray | None = None,
    hybrid_coefficients=None,
    omega_over_p: bool = False,
    output: str = "omega",
    input_kind: str = "omega",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
) -> xr.DataArray:
    """Interpolate pressure vertical velocity ``omega`` with OpenIFS CY49R1 ``PPVVEL`` and/or convert ``omega <-> w``.

    - When ``levels`` is provided (Pa), interpolates hybrid model-level ``omega`` (or ``omega/p``
      when ``omega_over_p=True``) to constant pressure levels via native ``PPVVEL`` (top boundary
      ``omega(0) = 0``, linear in ``P``, constant below lowest full model level). If ``output="w"``,
      also converts to geometric vertical velocity ``w = -omega / (rho * g)`` [m s-1].
    - When ``levels is None``, converts directly in place between ``omega`` [Pa s-1] and
      ``w`` [m s-1] via hydrostatic ``-omega / (rho * g)`` on hybrid levels, pressure levels,
      or explicit ``pressure``.
    """
    tc = coerce_constants(constants)
    if not is_dataarray(vertical_velocity):
        raise TypeError("vertical_velocity must be an xarray.DataArray")
    out_kind = output.strip().lower()
    in_kind = input_kind.strip().lower()
    if out_kind not in {"omega", "w"}:
        raise ValueError(f"unsupported output {output!r}; expected 'omega' or 'w'")
    if in_kind not in {"omega", "w"}:
        raise ValueError(
            f"unsupported input_kind {input_kind!r}; expected 'omega' or 'w'"
        )

    with scoped_threads(num_threads):
        # Branch A: interpolate hybrid vertical velocity to pressure levels via PPVVEL
        if levels is not None:
            if in_kind != "omega":
                raise ValueError(
                    "vertical level interpolation via PPVVEL expects input_kind='omega'"
                )
            validate_hybrid_data_array(
                vertical_velocity, chunks=chunks, variable_name="vertical_velocity"
            )
            hybrid_dim = _find_hybrid_dim(vertical_velocity)
            assert hybrid_dim is not None
            norm_levels = _normalize_diagnostic_pressure_levels(levels)
            ak, bk = _resolve_checked_hybrid_coefficients(
                vertical_velocity, hybrid_dim, hybrid_coefficients=hybrid_coefficients
            )
            ps = resolve_surface_pressure(
                vertical_velocity, surface_pressure=surface_pressure
            )
            out_dtype = np.dtype(
                np.float32 if vertical_velocity.dtype == np.float32 else np.float64
            )
            out_dims = tuple(
                "pressure" if d == hybrid_dim else str(d)
                for d in vertical_velocity.dims
            )
            explicit_lead = resolve_leading_chunks_arg(
                chunks,
                vertical_velocity.dims,
                vdim=hybrid_dim,
                label="vertical_velocity",
            )
            out_vals: Any = None
            if has_lazy_input(vertical_velocity, ps):
                out_vals = map_lazy_ppvvel(
                    vertical_velocity,
                    v_axis=vertical_velocity.dims.index(hybrid_dim),
                    surface_pressure=ps,
                    ak=ak,
                    bk=bk,
                    norm_levels=norm_levels,
                    omega_over_p=bool(omega_over_p),
                    out_dtype=out_dtype,
                )
            else:
                out_shape = tuple(
                    norm_levels.size if d == hybrid_dim else vertical_velocity.sizes[d]
                    for d in vertical_velocity.dims
                )
                lead_chunks = resolve_leading_slab_chunks(
                    vertical_velocity,
                    exclude_dims=(hybrid_dim,),
                    vdim=hybrid_dim,
                    nout=int(norm_levels.size),
                    n_fields=2,
                    itemsize=out_dtype.itemsize,
                    vertical_streaming_supported=False,
                    explicit_chunks=explicit_lead,
                )
                selections = list(
                    leading_chunk_selections(
                        vertical_velocity, hybrid_dim=hybrid_dim, chunks=lead_chunks
                    )
                )
                single_chunk = len(selections) == 1
                out_vals = (
                    None if single_chunk else np.empty(out_shape, dtype=out_dtype)
                )
                ppvvel_fn = _native_vertical_fn("pressure_ppvvel")

                for selection in selections:
                    block = (
                        vertical_velocity.isel(selection)
                        if selection
                        else vertical_velocity
                    )
                    ps_block = slice_aligned(ps, selection)
                    ps_flat = flatten_surface_columns(ps_block)
                    if block.size == 0:
                        if block.sizes[hybrid_dim] < 2:
                            raise ValueError(
                                f"diagnose_vertical_velocity requires nlev >= 2, got {block.sizes[hybrid_dim]}"
                            )
                        validate_positive_finite_1d(
                            norm_levels, label="target pressure levels"
                        )
                        validate_hybrid_ab_tolerant(ak, bk, ps_flat)
                        unflat = np.empty(
                            tuple(
                                norm_levels.size if d == hybrid_dim else block.sizes[d]
                                for d in block.dims
                            ),
                            dtype=out_dtype,
                        )
                    else:
                        native = ppvvel_fn(
                            _flatten_vertical_columns_typed(
                                block, hybrid_dim, out_dtype
                            ),
                            ak,
                            bk,
                            ps_flat,
                            norm_levels,
                            bool(omega_over_p),
                        )
                        unflat = _unflatten_vertical_columns_typed(
                            native,
                            block,
                            hybrid_dim,
                            "pressure",
                            norm_levels.size,
                            out_dtype,
                        )
                    if single_chunk:
                        out_vals = unflat
                    else:
                        assert out_vals is not None
                        target = output_selection(
                            selection,
                            vertical_velocity,
                            hybrid_dim=hybrid_dim,
                            nlevels=norm_levels.size,
                        )
                        stitch_target_into(out_vals, unflat, target)

            assert out_vals is not None
            coords: dict[str, Any] = {
                str(k): v
                for k, v in vertical_velocity.coords.items()
                if hybrid_dim not in v.dims
            }
            coords["pressure"] = norm_levels
            omega_pl = _wrap_thermo_field_da(
                vertical_velocity,
                out_vals,
                name="omega",
                native_path="PPVVEL",
                history_cmd="fullpos diagnose_vertical_velocity path=PPVVEL",
                attrs_updates={
                    "vertical_backend": "FULLPOS",
                    "vertical_target": "pressure",
                    "pressure_units": "Pa",
                    "units": "Pa s**-1",
                    "long_name": "vertical velocity in pressure coordinates",
                },
                keep_attrs=keep_attrs,
                dims=out_dims,
                coords=coords,
            )
            if out_kind == "omega":
                return omega_pl

            # Optional hydrostatic omega -> w conversion on the target pressure levels
            if temperature is None:
                raise ValueError(
                    "output='w' requires temperature=... for hydrostatic -omega/(rho*g) conversion"
                )
            if _find_hybrid_dim(temperature) is not None:
                from .pressure import interpolate_to_pressure

                t_pl = interpolate_to_pressure(
                    temperature,
                    levels=norm_levels,
                    surface_pressure=ps,
                    hybrid_coefficients=(ak, bk),
                    chunks=chunks,
                    keep_attrs=keep_attrs,
                    constants=tc,
                )
                q_pl = (
                    None
                    if specific_humidity is None
                    else interpolate_to_pressure(
                        specific_humidity,
                        levels=norm_levels,
                        surface_pressure=ps,
                        hybrid_coefficients=(ak, bk),
                        chunks=chunks,
                        keep_attrs=keep_attrs,
                        constants=tc,
                    )
                )
            else:
                t_pl = temperature
                q_pl = specific_humidity
            return diagnose_vertical_velocity(
                omega_pl,
                temperature=t_pl,
                specific_humidity=q_pl,
                pressure=norm_levels,
                output="w",
                input_kind="omega",
                chunks=chunks,
                num_threads=num_threads,
                keep_attrs=keep_attrs,
                constants=tc,
            )

        # Branch B: direct in-place hydrostatic conversion omega <-> w
        if in_kind == out_kind:
            return vertical_velocity.copy()
        if temperature is None:
            raise ValueError(
                "hydrostatic omega <-> w conversion requires temperature=..."
            )
        _validate_matching_field(
            temperature,
            vertical_velocity,
            name="temperature",
            ref_label="vertical_velocity",
        )
        if specific_humidity is not None:
            _validate_matching_field(
                specific_humidity,
                vertical_velocity,
                name="specific_humidity",
                ref_label="vertical_velocity",
            )

        coord_mode, vert_dim, p_resolved, ak, bk, ps = (
            _resolve_vertical_axis_and_pressure(
                vertical_velocity,
                pressure=pressure,
                surface_pressure=surface_pressure,
                hybrid_coefficients=hybrid_coefficients,
                chunks=chunks,
                fn_name="diagnose_vertical_velocity",
            )
        )
        use_f32 = (
            vertical_velocity.dtype == np.float32
            and temperature.dtype == np.float32
            and (specific_humidity is None or specific_humidity.dtype == np.float32)
        )
        out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
        explicit_lead = resolve_leading_chunks_arg(
            chunks,
            vertical_velocity.dims,
            vdim=vert_dim,
            label="vertical_velocity",
        )
        to_w = out_kind == "w"
        p_nd_lazy = p_resolved if coord_mode == "pressure_nd" else None
        out_vals_b: Any = None
        if has_lazy_input(
            vertical_velocity, temperature, specific_humidity, ps, p_nd_lazy
        ):
            out_vals_b = map_lazy_convert_vertical_velocity(
                vertical_velocity,
                temperature,
                v_axis=vertical_velocity.dims.index(vert_dim),
                out_dtype=out_dtype,
                to_w=to_w,
                specific_humidity=specific_humidity,
                p_1d=p_resolved if coord_mode == "pressure_1d" else None,
                p_nd=p_nd_lazy,
                ak=ak,
                bk=bk,
                ps=ps,
                constants=tc,
            )
        else:
            lead_chunks = resolve_leading_slab_chunks(
                vertical_velocity,
                exclude_dims=(vert_dim,),
                vdim=vert_dim,
                n_fields=3
                + int(specific_humidity is not None)
                + int(coord_mode == "pressure_nd"),
                itemsize=out_dtype.itemsize,
                vertical_streaming_supported=False,
                explicit_chunks=explicit_lead,
            )
            selections = list(
                leading_chunk_selections(
                    vertical_velocity, hybrid_dim=vert_dim, chunks=lead_chunks
                )
            )
            single_chunk = len(selections) == 1
            out_vals_b = (
                None
                if single_chunk
                else np.empty(vertical_velocity.shape, dtype=out_dtype)
            )
            conv_fn = _native_vertical_fn("convert_vertical_velocity")

            for selection in selections:
                v_block = (
                    vertical_velocity.isel(selection)
                    if selection
                    else vertical_velocity
                )
                t_block = temperature.isel(selection) if selection else temperature
                q_block = slice_aligned(specific_humidity, selection)
                if v_block.size == 0:
                    if coord_mode == "hybrid":
                        assert ps is not None and ak is not None and bk is not None
                        ps_block = slice_aligned(ps, selection)
                        validate_hybrid_ab_tolerant(
                            ak, bk, flatten_surface_columns(ps_block)
                        )
                    elif coord_mode == "pressure_1d" and p_resolved is not None:
                        validate_positive_finite_1d(p_resolved, label="pressure levels")
                    unflat = np.empty(v_block.shape, dtype=out_dtype)
                else:
                    v_flat = _flatten_vertical_columns_typed(
                        v_block, vert_dim, out_dtype
                    )
                    t_flat = _flatten_vertical_columns_typed(
                        t_block, vert_dim, out_dtype
                    )
                    q_flat = (
                        None
                        if q_block is None
                        else _flatten_vertical_columns_typed(
                            q_block, vert_dim, out_dtype
                        )
                    )

                    if coord_mode == "hybrid":
                        assert ps is not None
                        ps_block = slice_aligned(ps, selection)
                        native = conv_fn(
                            v_flat,
                            t_flat,
                            q_flat,
                            None,
                            ak,
                            bk,
                            flatten_surface_columns(ps_block),
                            to_w,
                            constants=tc,
                        )
                    else:
                        p_arg = _resolve_pressure_arg(
                            coord_mode, p_resolved, selection, vert_dim
                        )
                        native = conv_fn(
                            v_flat,
                            t_flat,
                            q_flat,
                            p_arg,
                            None,
                            None,
                            None,
                            to_w,
                            constants=tc,
                        )
                    unflat = _unflatten_vertical_columns_typed(
                        native,
                        v_block,
                        vert_dim,
                        vert_dim,
                        vertical_velocity.sizes[vert_dim],
                        out_dtype,
                    )
                if single_chunk:
                    out_vals_b = unflat
                else:
                    assert out_vals_b is not None
                    target = output_selection(
                        selection,
                        vertical_velocity,
                        hybrid_dim=vert_dim,
                        nlevels=vertical_velocity.sizes[vert_dim],
                    )
                    stitch_target_into(out_vals_b, unflat, target)

        assert out_vals_b is not None
        return _wrap_thermo_field_da(
            vertical_velocity,
            out_vals_b,
            name="w" if to_w else "omega",
            native_path="PPVVEL_HYDROSTATIC",
            history_cmd=f"fullpos diagnose_vertical_velocity convert={in_kind}_to_{out_kind}",
            attrs_updates={
                "vertical_backend": "FULLPOS",
                "units": "m s**-1" if to_w else "Pa s**-1",
                "long_name": "geometric vertical velocity"
                if to_w
                else "vertical velocity in pressure coordinates",
            },
            keep_attrs=keep_attrs,
            constants=tc,
        )


# ---------------------------------------------------------------------------
# 4. `PPTHPW` (`pp_obs/ppthpw.F90`, CY49R1) — Wet-Bulb Potential Temperature
# ---------------------------------------------------------------------------


def diagnose_wet_bulb_potential_temperature(
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    *,
    pressure: xr.DataArray | np.ndarray | None = None,
    surface_pressure: xr.DataArray | None = None,
    hybrid_coefficients=None,
    ql: xr.DataArray | None = None,
    qi: xr.DataArray | None = None,
    lneige: bool = True,
    nbiter: int = 5,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    config: PpThpwConfigLike = None,
) -> xr.DataArray:
    """Diagnose wet-bulb potential temperature ``theta_w`` [K] via OpenIFS CY49R1 ``PPTHPW``.

    Exact 3-stage Newton-Raphson Geleyn/Marquet irreversible moist-adiabatic solver supporting
    hybrid model levels (zero 3-D pressure copy), pressure-level DataArrays (Pa or hPa),
    or explicit 1-D/N-D ``pressure``, with optional cloud liquid ``ql`` and cloud ice ``qi``.
    """
    tc = coerce_constants(constants)
    cfg = coerce_ppthpw_config(config)
    cfg_dict = None if cfg is None else cfg.to_dict()
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")
    _validate_matching_field(
        specific_humidity,
        temperature,
        name="specific_humidity",
        ref_label="temperature",
    )
    for cname, carr in (("ql", ql), ("qi", qi)):
        if carr is not None:
            _validate_matching_field(
                carr, temperature, name=cname, ref_label="temperature"
            )

    temperature, pint_ctx = convert_to_si(
        temperature, "temperature", name="temperature"
    )
    specific_humidity, q_pint = convert_to_si(
        specific_humidity, "specific_humidity", name="specific_humidity"
    )
    pint_ctx = merge_pint_context(pint_ctx, q_pint)
    if ql is not None:
        ql, _ = convert_to_si(ql, "specific_humidity", name="ql")
    if qi is not None:
        qi, _ = convert_to_si(qi, "specific_humidity", name="qi")

    coord_mode, vert_dim, p_resolved, ak, bk, ps = _resolve_vertical_axis_and_pressure(
        temperature,
        pressure=pressure,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        chunks=chunks,
        fn_name="diagnose_wet_bulb_potential_temperature",
    )

    use_f32 = (
        temperature.dtype == np.float32
        and specific_humidity.dtype == np.float32
        and (ql is None or ql.dtype == np.float32)
        and (qi is None or qi.dtype == np.float32)
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        fn = _native_vertical_fn("diagnose_wet_bulb_potential_temperature")
        out_vals = _run_da_per_col_thermo(
            temperature,
            fields=(specific_humidity, ql, qi),
            mode=coord_mode,
            vert_dim=vert_dim,
            p_spec=p_resolved,
            ak=ak,
            bk=bk,
            ps=ps,
            out_dtype=out_dtype,
            chunks=chunks,
            op_name="diagnose_wet_bulb_potential_temperature",
            fn=fn,
            call_fn=lambda _fn, t_f, f_fs, _m, _ak, _bk, _ps, _p: (
                _fn(
                    t_f,
                    f_fs[0],
                    None,
                    _ak,
                    _bk,
                    _ps,
                    f_fs[1],
                    f_fs[2],
                    bool(lneige),
                    int(nbiter),
                    constants=tc,
                    config=cfg_dict,
                )
                if _m == "hybrid"
                else _fn(
                    t_f,
                    f_fs[0],
                    _p,
                    None,
                    None,
                    None,
                    f_fs[1],
                    f_fs[2],
                    bool(lneige),
                    int(nbiter),
                    constants=tc,
                    config=cfg_dict,
                )
            ),
        )
    assert isinstance(out_vals, np.ndarray)
    out_da = _wrap_thermo_field_da(
        temperature,
        out_vals,
        name="theta_w",
        native_path="PPTHPW",
        history_cmd="fullpos diagnose_wet_bulb_potential_temperature",
        attrs_updates={
            "vertical_backend": "FULLPOS",
            "units": "K",
            "long_name": "wet-bulb potential temperature",
            "diagnostic": "wet_bulb_potential_temperature",
        },
        keep_attrs=keep_attrs,
        constants=tc,
        history_configs=(("ppthpw_config", cfg),),
    )
    return wrap_pint_output(out_da, pint_ctx, "K")


# ---------------------------------------------------------------------------
# 5. `FPCINCAPE` & `FPCICA` (`fullpos/fpcincape.F90`, `fullpos/fpcica.F90`)
# ---------------------------------------------------------------------------

_PARCEL_MODES: dict[str, tuple[int, bool]] = {
    "surface": (1, False),
    "sb": (1, False),
    "surface_based": (1, False),
    "most_unstable": (2, True),
    "mu": (2, True),
    "cls": (3, False),
    "screen": (3, False),
    "most_unstable_cls": (5, True),
    "mixed_layer": (6, False),
    "ml": (6, False),
    "most_unstable_mixed_layer": (6, True),
    "muml": (6, True),
}


def diagnose_cape_cin(
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    *,
    pressure: xr.DataArray | np.ndarray | None = None,
    surface_pressure: xr.DataArray | None = None,
    hybrid_coefficients=None,
    parcel: str = "most_unstable",
    cape_type: int | None = None,
    ldmul: bool | None = None,
    entrainment: float = 0.0,
    mixed_layer_depth: float = 5000.0,
    ncapeiter: int = 5,
    ntcvim: int = 1,
    gcapepsd: float = 0.65,
    ncapepsd: int | None = None,
    ladae: bool = False,
    gcapemin: float = 1.0,
    gcinmax: float = 0.0,
    gmiscinv: float = 0.0,
    lneige: bool = True,
    t_cls: xr.DataArray | None = None,
    p_cls: xr.DataArray | None = None,
    rh_cls: xr.DataArray | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    bounds: CapeBounds | Mapping[str, Any] | str | None = None,
    config: CapeConfigLike = None,
    ladae_rh_factor: float = 1.3,
) -> xr.Dataset:
    """Diagnose CAPE, CIN, LCL, LFC, and EL via OpenIFS CY49R1 ``FPCICA`` / ``FPCINCAPE``.

    Parcel selection via ``parcel`` (or explicit OpenIFS ``cape_type``):
    - ``"surface"`` / ``"sb"`` (``KCAPETYPE=1``): lowest model level
    - ``"most_unstable"`` / ``"mu"`` (``KCAPETYPE=2``): most unstable parcel in lowest ``1 - gcapepsd``
    - ``"mixed_layer"`` / ``"ml"`` (``KCAPETYPE=6, ldmul=False``): lowest mixed layer of depth ``mixed_layer_depth`` [Pa]
    - ``"most_unstable_mixed_layer"`` / ``"muml"`` (``KCAPETYPE=6, ldmul=True``): most unstable mixed layer
    - ``"cls"`` (``KCAPETYPE=3``) / ``"most_unstable_cls"`` (``KCAPETYPE=5``): using screen-level ``t_cls, p_cls, rh_cls``
    """
    tc = coerce_constants(constants)
    cfg = coerce_cape_config(config)
    if bounds is None or (isinstance(bounds, str) and bounds.strip().lower() == "auto"):
        bounds_dict = None
    else:
        bounds_obj = coerce_cape_bounds(bounds)
        bounds_dict = None if bounds_obj is None else bounds_obj.to_dict()
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")
    _validate_matching_field(
        specific_humidity,
        temperature,
        name="specific_humidity",
        ref_label="temperature",
    )

    temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
    specific_humidity, _ = convert_to_si(
        specific_humidity, "specific_humidity", name="specific_humidity"
    )
    if t_cls is not None:
        t_cls, _ = convert_to_si(t_cls, "temperature", name="t_cls")
    if p_cls is not None:
        p_cls, _ = convert_to_si(p_cls, "pressure", name="p_cls")
    if rh_cls is not None:
        rh_cls, _ = convert_to_si(rh_cls, "dimensionless", name="rh_cls")

    if cfg is not None:
        if cape_type is not None and int(cape_type) != cfg.cape_type:
            raise ValueError(
                f"conflicting values passed for config.cape_type ({cfg.cape_type!r}) and cape_type ({cape_type!r})"
            )
        if parcel != "most_unstable":
            key = parcel.strip().lower()
            if key not in _PARCEL_MODES:
                raise ValueError(
                    f"unsupported parcel {parcel!r}; expected one of {sorted(_PARCEL_MODES)}"
                )
            p_type, p_ldmul = _PARCEL_MODES[key]
            if p_type != cfg.cape_type:
                raise ValueError(
                    f"conflicting values passed for config.cape_type ({cfg.cape_type!r}) and parcel ({parcel!r})"
                )
            if ldmul is None and cfg.cape_type in (2, 6) and p_ldmul != cfg.ldmul:
                raise ValueError(
                    f"conflicting values passed for config.ldmul ({cfg.ldmul!r}) and parcel ({parcel!r})"
                )
        if ldmul is not None and bool(ldmul) != cfg.ldmul:
            raise ValueError(
                f"conflicting values passed for config.ldmul ({cfg.ldmul!r}) and ldmul ({ldmul!r})"
            )
        resolved_type = cfg.cape_type
        resolved_ldmul = cfg.ldmul
    elif cape_type is None:
        key = parcel.strip().lower()
        if key not in _PARCEL_MODES:
            raise ValueError(
                f"unsupported parcel {parcel!r}; expected one of {sorted(_PARCEL_MODES)}"
            )
        resolved_type, default_ldmul = _PARCEL_MODES[key]
        resolved_ldmul = default_ldmul if ldmul is None else bool(ldmul)
    else:
        resolved_type = int(cape_type)
        resolved_ldmul = True if ldmul is None else bool(ldmul)

    cfg_vals = resolve_config_fields(
        cfg,
        (
            ("entrainment", float(entrainment), 0.0, "pentra"),
            ("mixed_layer_depth", float(mixed_layer_depth), 5000.0, "pmldep"),
            ("ncapeiter", int(ncapeiter), 5, "ncapeiter"),
            ("ntcvim", int(ntcvim), 1, "ntcvim"),
            ("gcapepsd", float(gcapepsd), 0.65, "gcapepsd"),
            ("ncapepsd", ncapepsd, None, "ncapepsd"),
            ("ladae", bool(ladae), False, "ladae"),
            ("gcapemin", float(gcapemin), 1.0, "gcapemin"),
            ("gcinmax", float(gcinmax), 0.0, "gcinmax"),
            ("gmiscinv", float(gmiscinv), 0.0, "gmiscinv"),
            ("lneige", bool(lneige), True, "lneige"),
            ("ladae_rh_factor", float(ladae_rh_factor), 1.3, "ladae_rh_factor"),
        ),
    )
    eff_entrainment = float(cfg_vals["entrainment"])
    eff_pmldep = float(cfg_vals["mixed_layer_depth"])
    eff_ncapeiter = int(cfg_vals["ncapeiter"])
    eff_ntcvim = int(cfg_vals["ntcvim"])
    eff_gcapepsd = float(cfg_vals["gcapepsd"])
    eff_ncapepsd = cfg_vals["ncapepsd"]
    eff_ladae = bool(cfg_vals["ladae"])
    eff_gcapemin = float(cfg_vals["gcapemin"])
    eff_gcinmax = float(cfg_vals["gcinmax"])
    eff_gmiscinv = float(cfg_vals["gmiscinv"])
    eff_lneige = bool(cfg_vals["lneige"])
    eff_ladae_rh_factor = float(cfg_vals["ladae_rh_factor"])

    coord_mode, vert_dim, p_resolved, ak, bk, ps = _resolve_vertical_axis_and_pressure(
        temperature,
        pressure=pressure,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        chunks=chunks,
        fn_name="diagnose_cape_cin",
    )

    has_cls = any(x is not None for x in (t_cls, p_cls, rh_cls))
    t_cls_al: xr.DataArray | None
    p_cls_al: xr.DataArray | None
    rh_cls_al: xr.DataArray | None
    if has_cls:
        if t_cls is None or p_cls is None or rh_cls is None:
            raise ValueError("t_cls, p_cls, and rh_cls must all be provided together")
        t_cls_al = _align_orography_field(temperature, t_cls, hybrid_dim=vert_dim)
        p_cls_al = _align_orography_field(temperature, p_cls, hybrid_dim=vert_dim)
        rh_cls_al = _align_orography_field(temperature, rh_cls, hybrid_dim=vert_dim)
    else:
        t_cls_al = p_cls_al = rh_cls_al = None

    use_f32 = temperature.dtype == np.float32 and specific_humidity.dtype == np.float32
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            _resolve_vertical_streaming_plan(
                temperature,
                vdim=vert_dim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=2,
                name="diagnose_cape_cin",
            )
        )
        use_streaming_acc = (
            coord_mode == "hybrid"
            and resolved_type == 1
            and not has_cls
            and eff_entrainment == 0.0
            and eff_pmldep == 5000.0
            and eff_gcapepsd == 0.65
            and eff_ncapepsd is None
            and bounds_dict is None
            and eff_ncapeiter == 5
            and eff_ntcvim == 1
            and eff_gcapemin == 1.0
            and eff_gcinmax == 0.0
            and eff_gmiscinv == 0.0
            and eff_lneige
            and not eff_ladae
            and eff_ladae_rh_factor == 1.3
            and should_stream
        )
        if not use_streaming_acc:
            lead_chunks = _auto_lead_chunks_for_budget(
                temperature,
                vdim=vert_dim,
                n_3d_fields=2,
                name="diagnose_cape_cin",
                explicit_chunks=lead_chunks,
                raw_chunks=chunks,
                auto_stream=auto_stream,
            )
        want_mlcape = resolved_type == 6
        fn = _native_vertical_fn("diagnose_cape_cin")

        def _run_cape_block(
            selection: dict[str, slice],
            t_block: xr.DataArray,
            block_surf_shape: tuple[int, ...],
        ) -> dict[str, np.ndarray | None]:
            q_block = slice_aligned(specific_humidity, selection)
            if use_streaming_acc:
                from .streaming import StreamingCapeCinAccumulator

                assert ps is not None
                ps_block = slice_aligned(ps, selection)
                ps_flat = flatten_surface_columns(ps_block)
                acc = StreamingCapeCinAccumulator.hybrid(
                    ak,
                    bk,
                    ps_flat,
                    top_pressure_pa=0.0,
                    constants=tc,
                    input_itemsize=out_dtype.itemsize,
                )

                def _fetch_cape(
                    ks: int, ke: int, _tb: Any = t_block, _qb: Any = q_block
                ) -> tuple[Any, ...]:
                    return (
                        _view_strided_slice(_tb, vert_dim, ks, ke, out_dtype),
                        _view_strided_slice(_qb, vert_dim, ks, ke, out_dtype),
                    )

                s_res = _run_early_exit_hybrid_stream(
                    acc,
                    nlev=int(t_block.sizes[vert_dim]),
                    direction=hybrid_stream_direction(ak, bk, ps_flat),
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                    fetch_fn=_fetch_cape,
                )
                return {
                    "cape": np.asarray(s_res["cape"], dtype=out_dtype).reshape(
                        block_surf_shape
                    ),
                    "cin": np.asarray(s_res["cin"], dtype=out_dtype).reshape(
                        block_surf_shape
                    ),
                    "lcl_level": np.asarray(s_res["lcl_level"], dtype=np.int32).reshape(
                        block_surf_shape
                    ),
                    "lfc_level": np.asarray(s_res["lfc_level"], dtype=np.int32).reshape(
                        block_surf_shape
                    ),
                    "el_level": np.asarray(s_res["el_level"], dtype=np.int32).reshape(
                        block_surf_shape
                    ),
                    "lcl_pressure": np.asarray(
                        s_res["lcl_pressure"], dtype=out_dtype
                    ).reshape(block_surf_shape),
                    "lfc_pressure": np.asarray(
                        s_res["lfc_pressure"], dtype=out_dtype
                    ).reshape(block_surf_shape),
                    "el_pressure": np.asarray(
                        s_res["el_pressure"], dtype=out_dtype
                    ).reshape(block_surf_shape),
                    "tcvs": None,
                    "mlcape": None,
                }

            t_flat = _flatten_vertical_columns_typed(t_block, vert_dim, out_dtype)
            q_flat = _flatten_vertical_columns_typed(q_block, vert_dim, out_dtype)
            tc_flat = (
                None
                if t_cls_al is None
                else flatten_surface_columns(slice_aligned(t_cls_al, selection))
            )
            pc_flat = (
                None
                if p_cls_al is None
                else flatten_surface_columns(slice_aligned(p_cls_al, selection))
            )
            rc_flat = (
                None
                if rh_cls_al is None
                else flatten_surface_columns(slice_aligned(rh_cls_al, selection))
            )

            if coord_mode == "hybrid":
                assert ps is not None
                ps_block = slice_aligned(ps, selection)
                p_arg, ak_arg, bk_arg, ps_arg = (
                    None,
                    ak,
                    bk,
                    flatten_surface_columns(ps_block),
                )
            else:
                p_arg = _resolve_pressure_arg(
                    coord_mode, p_resolved, selection, vert_dim
                )
                ak_arg = bk_arg = ps_arg = None

            res = fn(
                t_flat,
                q_flat,
                p_arg,
                ak_arg,
                bk_arg,
                ps_arg,
                resolved_type,
                resolved_ldmul,
                eff_entrainment,
                eff_pmldep,
                eff_ncapeiter,
                eff_ntcvim,
                eff_gcapepsd,
                eff_ncapepsd,
                eff_ladae,
                eff_gcapemin,
                eff_gcinmax,
                eff_gmiscinv,
                eff_lneige,
                tc_flat,
                pc_flat,
                rc_flat,
                None,
                constants=tc,
                bounds=bounds_dict,
                ladae_rh_factor=eff_ladae_rh_factor,
            )
            return {
                "cape": np.asarray(res[0], dtype=out_dtype).reshape(block_surf_shape),
                "cin": np.asarray(res[1], dtype=out_dtype).reshape(block_surf_shape),
                "lcl_level": np.asarray(res[2], dtype=np.int32).reshape(
                    block_surf_shape
                ),
                "lfc_level": np.asarray(res[3], dtype=np.int32).reshape(
                    block_surf_shape
                ),
                "el_level": np.asarray(res[4], dtype=np.int32).reshape(
                    block_surf_shape
                ),
                "lcl_pressure": np.asarray(res[5], dtype=out_dtype).reshape(
                    block_surf_shape
                ),
                "lfc_pressure": np.asarray(res[6], dtype=out_dtype).reshape(
                    block_surf_shape
                ),
                "el_pressure": np.asarray(res[7], dtype=out_dtype).reshape(
                    block_surf_shape
                ),
                "tcvs": np.asarray(res[8], dtype=out_dtype).reshape(block_surf_shape)
                if has_cls
                else None,
                "mlcape": np.asarray(res[9], dtype=out_dtype).reshape(block_surf_shape)
                if want_mlcape
                else None,
            }

        surf_dims, surf_coords, out_arrays = _run_surface_diagnostic_chunks(
            temperature,
            vert_dim=vert_dim,
            lead_chunks=lead_chunks,
            out_specs=(
                ("cape", out_dtype, False),
                ("cin", out_dtype, False),
                ("lcl_level", np.dtype(np.int32), False),
                ("lfc_level", np.dtype(np.int32), False),
                ("el_level", np.dtype(np.int32), False),
                ("lcl_pressure", out_dtype, False),
                ("lfc_pressure", out_dtype, False),
                ("el_pressure", out_dtype, False),
                ("tcvs", out_dtype, not has_cls),
                ("mlcape", out_dtype, not want_mlcape),
            ),
            block_fn=_run_cape_block,
        )

    return _wrap_thermo_dataset(
        temperature,
        out_arrays,
        field_specs=(
            (
                "cape",
                {
                    "units": "J kg**-1",
                    "long_name": "convective available potential energy",
                    "vertical_native_path": "FPCICA/FPCINCAPE",
                },
            ),
            (
                "cin",
                {
                    "units": "J kg**-1",
                    "long_name": "convective inhibition",
                    "vertical_native_path": "FPCICA/FPCINCAPE",
                },
            ),
            (
                "lcl_pressure",
                {"units": "Pa", "long_name": "lifting condensation level pressure"},
            ),
            (
                "lfc_pressure",
                {"units": "Pa", "long_name": "level of free convection pressure"},
            ),
            ("el_pressure", {"units": "Pa", "long_name": "equilibrium level pressure"}),
            ("lcl_level", {"long_name": "1-based LCL level index (-1 if none)"}),
            ("lfc_level", {"long_name": "1-based LFC level index (-1 if none)"}),
            ("el_level", {"long_name": "1-based EL level index (-1 if none)"}),
            (
                "tcvs",
                {"units": "K", "long_name": "screen-level convective temperature"},
            ),
            (
                "mlcape",
                {"units": "J kg**-1", "long_name": "lowest-layer mixed-layer CAPE"},
            ),
        ),
        surf_dims=surf_dims,
        surf_coords=surf_coords,
        native_path="FPCICA/FPCINCAPE",
        extra_attrs={"cape_type": resolved_type, "parcel": parcel},
        history_cmd=f"fullpos diagnose_cape_cin cape_type={resolved_type}",
        keep_attrs=keep_attrs,
        constants=tc,
        history_configs=(
            (
                "cape_config",
                cfg
                if cfg is not None
                else CapeConfig(ladae_rh_factor=eff_ladae_rh_factor),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 6. `FPSTRMM` & `FPSRH` (`fullpos/fpstrmm.F90`, `fullpos/fpsrh.F90`) + Bunkers
# ---------------------------------------------------------------------------


def diagnose_srh(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    orography_geopotential: xr.DataArray,
    temperature: xr.DataArray | None = None,
    specific_humidity: xr.DataArray | None = None,
    surface_pressure: xr.DataArray | None = None,
    hybrid_coefficients=None,
    geopotential: xr.DataArray | None = None,
    pressure: xr.DataArray | None = None,
    delp_neg: xr.DataArray | None = None,
    top_height: float = 3000.0,
    storm_motion: str | None = None,
    storm_motion_height: float = 6000.0,
    storm_u: xr.DataArray | float | None = None,
    storm_v: xr.DataArray | float | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    storm_deviation: float = 7.5,
    bunkers_config: BunkersConfigLike = None,
) -> xr.Dataset:
    """Diagnose Storm-Relative Helicity [m2 s-2] via OpenIFS CY49R1 ``FPSRH`` + ``FPSTRMM`` / Bunkers.

    - ``top_height``: integration depth AGL in metres (e.g. ``1000.0`` for 0–1 km, ``3000.0``
      for 0–3 km OpenIFS ``RSRHH`` default, or any positive depth).
    - ``storm_motion``: ``"fpstrmm"`` (default OpenIFS CY49R1 pressure-weighted mean wind in
      lowest ``storm_motion_height=6000.0`` m AGL), ``"bunkers_right"``, ``"bunkers_left"``,
      or ``"explicit"`` (auto-selected when ``storm_u`` & ``storm_v`` are given).
    """
    tc = coerce_constants(constants)
    bcfg = coerce_bunkers_config(bunkers_config)
    b_vals = resolve_config_fields(
        bcfg,
        (("storm_deviation", float(storm_deviation), 7.5, "storm_deviation"),),
        config_name="bunkers_config",
    )
    eff_storm_deviation = float(b_vals["storm_deviation"])
    bcfg_dict = None if bcfg is None else bcfg.to_dict()
    xr_mod = import_xarray()
    if not is_dataarray(u) or not is_dataarray(v):
        raise TypeError("u and v must be xarray.DataArray objects")
    if u.dims != v.dims or not shapes_equal(u.shape, v.shape):
        raise ValueError("u and v must have matching dimensions and shape")
    validate_same_coords(u, v)
    u, _ = convert_to_si(u, "wind_speed", name="u")
    v, _ = convert_to_si(v, "wind_speed", name="v")
    orography_geopotential, _ = convert_to_si(
        orography_geopotential, "geopotential", name="orography_geopotential"
    )
    if temperature is not None:
        temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
    if specific_humidity is not None:
        specific_humidity, _ = convert_to_si(
            specific_humidity, "specific_humidity", name="specific_humidity"
        )
    if geopotential is not None:
        geopotential, _ = convert_to_si(
            geopotential, "geopotential", name="geopotential"
        )
    if storm_u is not None:
        storm_u, _ = convert_to_si(storm_u, "wind_speed", name="storm_u")
    if storm_v is not None:
        storm_v, _ = convert_to_si(storm_v, "wind_speed", name="storm_v")

    if storm_motion is None:
        resolved_motion = (
            "explicit" if (storm_u is not None or storm_v is not None) else "fpstrmm"
        )
    else:
        resolved_motion = storm_motion.strip().lower()

    _validate_chunks_for_dims(chunks, u.dims, "u")

    hybrid_dim = _find_hybrid_dim(u)
    use_geop = geopotential is not None
    ak: np.ndarray | None
    bk: np.ndarray | None
    ps: xr.DataArray | None
    if not use_geop:
        if hybrid_dim is None:
            raise ValueError(
                "diagnose_srh requires either hybrid model levels (with temperature/surface_pressure) or explicit geopotential=..."
            )
        if temperature is None:
            raise ValueError("diagnose_srh on hybrid levels requires temperature=...")
        _validate_matching_field(temperature, u, name="temperature", ref_label="u/v")
        if specific_humidity is not None:
            _validate_matching_field(
                specific_humidity, u, name="specific_humidity", ref_label="u/v"
            )
        assert hybrid_dim is not None
        vert_dim = hybrid_dim
        ak, bk = _resolve_checked_hybrid_coefficients(
            u, vert_dim, hybrid_coefficients=hybrid_coefficients
        )
        ps = resolve_surface_pressure(u, surface_pressure=surface_pressure)
    else:
        _validate_matching_field(geopotential, u, name="geopotential", ref_label="u/v")
        if pressure is not None:
            _validate_matching_field(pressure, u, name="pressure", ref_label="u/v")
            pressure = pressure_to_pa_da(pressure)
        if delp_neg is not None:
            _validate_matching_field(delp_neg, u, name="delp_neg", ref_label="u/v")
        vert_dim = (
            hybrid_dim
            or next((d for d in _PRESSURE_DIM_NAMES if d in u.dims), None)
            or str(u.dims[0])
        )
        ak = bk = ps = None

    orog = _align_orography_field(u, orography_geopotential, hybrid_dim=vert_dim)
    surf_dims, surf_shape, surf_coords = _surface_coords_and_dims(u, vert_dim)

    def _align_storm_comp(comp, cname: str) -> xr.DataArray | None:
        if comp is None:
            return None
        if is_dataarray(comp):
            return _align_orography_field(u, comp, hybrid_dim=vert_dim)
        if shape_has_unknown(surf_shape):
            return xr_mod.DataArray(
                np.asarray(float(comp), dtype=np.float64),
                name=cname,
            )
        return xr_mod.DataArray(
            np.full(surf_shape, float(comp), dtype=np.float64),
            dims=surf_dims,
            coords=surf_coords,
            name=cname,
        )

    su_da = _align_storm_comp(storm_u, "storm_u")
    sv_da = _align_storm_comp(storm_v, "storm_v")
    if resolved_motion == "explicit" and (su_da is None or sv_da is None):
        raise ValueError(
            "storm_motion='explicit' requires both storm_u=... and storm_v=..."
        )

    use_f32 = (
        u.dtype == np.float32
        and v.dtype == np.float32
        and (temperature is None or temperature.dtype == np.float32)
        and (specific_humidity is None or specific_humidity.dtype == np.float32)
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    if has_lazy_input(
        u,
        v,
        orog,
        temperature,
        specific_humidity,
        ps,
        geopotential,
        pressure,
        delp_neg,
        su_da,
        sv_da,
    ) and (auto_stream is not True or shape_has_unknown(u.shape)):
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            srh_lazy, su_lazy, sv_lazy = map_lazy_srh(
                u,
                v,
                v_axis=u.dims.index(vert_dim),
                orography=orog,
                use_geop=use_geop,
                out_dtype=out_dtype,
                top_height=float(top_height),
                resolved_motion=resolved_motion,
                storm_motion_height=float(storm_motion_height),
                storm_deviation=eff_storm_deviation,
                bunkers_config=bcfg_dict,
                constants=tc,
                temperature=temperature,
                specific_humidity=specific_humidity,
                ak=ak,
                bk=bk,
                ps=ps,
                geopotential=geopotential,
                pressure=pressure,
                delp_neg=delp_neg,
                storm_u=su_da,
                storm_v=sv_da,
            )
        out_arrays: dict[str, Any] = {
            "srh": srh_lazy,
            "storm_u": su_lazy,
            "storm_v": sv_lazy,
        }
        native_path = (
            "FPSTRMM/FPSRH"
            if resolved_motion in {"fpstrmm", "mean", "openifs"}
            else f"FPSRH({resolved_motion})"
        )
        return _wrap_thermo_dataset(
            u,
            out_arrays,
            field_specs=(
                (
                    "srh",
                    {
                        "units": "m**2 s**-2",
                        "long_name": "storm-relative helicity",
                        "vertical_native_path": native_path,
                    },
                ),
                (
                    "storm_u",
                    {
                        "units": "m s**-1",
                        "long_name": "storm motion eastward component",
                        "vertical_native_path": native_path,
                    },
                ),
                (
                    "storm_v",
                    {
                        "units": "m s**-1",
                        "long_name": "storm motion northward component",
                        "vertical_native_path": native_path,
                    },
                ),
            ),
            surf_dims=surf_dims,
            surf_coords=surf_coords,
            native_path=native_path,
            extra_attrs={
                "srh_top_height_m": float(top_height),
                "storm_motion": resolved_motion,
            },
            history_cmd=f"fullpos diagnose_srh top_height={top_height:g} storm_motion={resolved_motion}",
            keep_attrs=keep_attrs,
            constants=tc,
            history_configs=(("bunkers_config", bcfg),),
        )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            _resolve_vertical_streaming_plan(
                u,
                vdim=vert_dim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=3 + int(specific_humidity is not None),
                name="diagnose_srh",
            )
        )
        use_streaming_acc = (
            not use_geop and resolved_motion == "explicit" and should_stream
        )
        if not use_streaming_acc:
            if lead_chunks is None and chunks is not None:
                lead_chunks = resolve_leading_chunks_arg(
                    chunks,
                    u.dims,
                    vdim=vert_dim,
                    label="u",
                )
            lead_chunks = _auto_lead_chunks_for_budget(
                u,
                vdim=vert_dim,
                n_3d_fields=3
                + int(specific_humidity is not None)
                + int(geopotential is not None),
                name="diagnose_srh",
                explicit_chunks=lead_chunks,
                auto_stream=auto_stream,
            )
        fn = _native_vertical_fn("diagnose_srh")

        def _run_srh_block(
            selection: dict[str, slice],
            u_block: xr.DataArray,
            block_surf_shape: tuple[int, ...],
        ) -> dict[str, np.ndarray]:
            if int(u_block.sizes[vert_dim]) < 2:
                raise ValueError(
                    f"diagnose_srh requires nlev >= 2, got {u_block.sizes[vert_dim]}"
                )
            if not use_geop:
                assert ak is not None and bk is not None and ps is not None
                ps_flat_chk = flatten_surface_columns(slice_aligned(ps, selection))
                validate_hybrid_ab_tolerant(ak, bk, ps_flat_chk)
            if u_block.size == 0:
                return {
                    "srh": np.empty(block_surf_shape, dtype=out_dtype),
                    "storm_u": np.empty(block_surf_shape, dtype=out_dtype),
                    "storm_v": np.empty(block_surf_shape, dtype=out_dtype),
                }
            v_block = slice_aligned(v, selection)
            orog_flat = flatten_surface_columns(slice_aligned(orog, selection))
            su_flat = (
                None
                if su_da is None
                else flatten_surface_columns(slice_aligned(su_da, selection))
            )
            sv_flat = (
                None
                if sv_da is None
                else flatten_surface_columns(slice_aligned(sv_da, selection))
            )

            if use_streaming_acc:
                from .streaming import StreamingSrhAccumulator

                assert temperature is not None and ps is not None
                t_block = slice_aligned(temperature, selection)
                q_block = slice_aligned(specific_humidity, selection)
                ps_block = slice_aligned(ps, selection)
                ps_flat = flatten_surface_columns(ps_block)
                acc = StreamingSrhAccumulator.hybrid(
                    ak,
                    bk,
                    ps_flat,
                    su_flat,
                    sv_flat,
                    orog=orog_flat,
                    top_height_m=float(top_height),
                    constants=tc,
                    input_itemsize=out_dtype.itemsize,
                )

                def _fetch_srh(
                    ks: int,
                    ke: int,
                    _ub: Any = u_block,
                    _vb: Any = v_block,
                    _tb: Any = t_block,
                    _qb: Any = q_block,
                ) -> tuple[Any, ...]:
                    return (
                        _view_strided_slice(_ub, vert_dim, ks, ke, out_dtype),
                        _view_strided_slice(_vb, vert_dim, ks, ke, out_dtype),
                        _view_strided_slice(_tb, vert_dim, ks, ke, out_dtype),
                        None
                        if _qb is None
                        else _view_strided_slice(_qb, vert_dim, ks, ke, out_dtype),
                    )

                s_res = _run_early_exit_hybrid_stream(
                    acc,
                    nlev=int(u_block.sizes[vert_dim]),
                    direction=hybrid_stream_direction(ak, bk, ps_flat),
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                    fetch_fn=_fetch_srh,
                )
                return {
                    "srh": np.asarray(s_res["srh"], dtype=out_dtype).reshape(
                        block_surf_shape
                    ),
                    "storm_u": np.asarray(s_res["storm_u"], dtype=out_dtype).reshape(
                        block_surf_shape
                    ),
                    "storm_v": np.asarray(s_res["storm_v"], dtype=out_dtype).reshape(
                        block_surf_shape
                    ),
                }

            if not use_geop:
                u_flat = _flatten_vertical_columns_typed(u_block, vert_dim, out_dtype)
                v_flat = _flatten_vertical_columns_typed(v_block, vert_dim, out_dtype)
                assert temperature is not None and ps is not None
                t_block = slice_aligned(temperature, selection)
                q_block = slice_aligned(specific_humidity, selection)
                ps_block = slice_aligned(ps, selection)
                srh_r, su_r, sv_r = fn(
                    u_flat,
                    v_flat,
                    orog_flat,
                    _flatten_vertical_columns_typed(t_block, vert_dim, out_dtype),
                    None
                    if q_block is None
                    else _flatten_vertical_columns_typed(q_block, vert_dim, out_dtype),
                    ak,
                    bk,
                    flatten_surface_columns(ps_block),
                    None,
                    None,
                    None,
                    float(top_height),
                    resolved_motion,
                    float(storm_motion_height),
                    su_flat,
                    sv_flat,
                    constants=tc,
                    storm_deviation=eff_storm_deviation,
                    bunkers_config=bcfg_dict,
                )
            else:
                assert geopotential is not None
                u_flat = _flatten_vertical_columns_typed(
                    u_block, vert_dim, native_float_dtype(u_block)
                )
                v_flat = _flatten_vertical_columns_typed(
                    v_block, vert_dim, native_float_dtype(v_block)
                )
                g_block = slice_aligned(geopotential, selection)
                p_block = slice_aligned(pressure, selection)
                dp_block = slice_aligned(delp_neg, selection)
                srh_r, su_r, sv_r = fn(
                    u_flat,
                    v_flat,
                    orog_flat,
                    None,
                    None,
                    None,
                    None,
                    None,
                    _flatten_vertical_columns_typed(
                        g_block, vert_dim, native_float_dtype(g_block)
                    ),
                    None
                    if p_block is None
                    else _flatten_vertical_columns_typed(
                        p_block, vert_dim, native_float_dtype(p_block)
                    ),
                    None
                    if dp_block is None
                    else _flatten_vertical_columns_typed(
                        dp_block, vert_dim, native_float_dtype(dp_block)
                    ),
                    float(top_height),
                    resolved_motion,
                    float(storm_motion_height),
                    su_flat,
                    sv_flat,
                    constants=tc,
                    storm_deviation=eff_storm_deviation,
                    bunkers_config=bcfg_dict,
                )
            return {
                "srh": np.asarray(srh_r, dtype=out_dtype).reshape(block_surf_shape),
                "storm_u": np.asarray(su_r, dtype=out_dtype).reshape(block_surf_shape),
                "storm_v": np.asarray(sv_r, dtype=out_dtype).reshape(block_surf_shape),
            }

        surf_dims, surf_coords, out_arrays = _run_surface_diagnostic_chunks(
            u,
            vert_dim=vert_dim,
            lead_chunks=lead_chunks,
            out_specs=(
                ("srh", out_dtype, False),
                ("storm_u", out_dtype, False),
                ("storm_v", out_dtype, False),
            ),
            block_fn=_run_srh_block,
        )

    native_path = (
        "FPSTRMM/FPSRH"
        if resolved_motion in {"fpstrmm", "mean", "openifs"}
        else f"FPSRH({resolved_motion})"
    )
    return _wrap_thermo_dataset(
        u,
        out_arrays,
        field_specs=(
            (
                "srh",
                {
                    "units": "m**2 s**-2",
                    "long_name": "storm-relative helicity",
                    "vertical_native_path": native_path,
                },
            ),
            (
                "storm_u",
                {
                    "units": "m s**-1",
                    "long_name": "storm motion eastward component",
                    "vertical_native_path": native_path,
                },
            ),
            (
                "storm_v",
                {
                    "units": "m s**-1",
                    "long_name": "storm motion northward component",
                    "vertical_native_path": native_path,
                },
            ),
        ),
        surf_dims=surf_dims,
        surf_coords=surf_coords,
        native_path=native_path,
        extra_attrs={
            "srh_top_height_m": float(top_height),
            "storm_motion": resolved_motion,
        },
        history_cmd=f"fullpos diagnose_srh top_height={top_height:g} storm_motion={resolved_motion}",
        keep_attrs=keep_attrs,
        constants=tc,
        history_configs=(("bunkers_config", bcfg),),
    )


# ---------------------------------------------------------------------------
# OpenIFS CY49R1 Vertical Edge Kernels: FPSATURCAP, PP2DINT, GPEPT, GPIET, CTVTOT
# ---------------------------------------------------------------------------


def _ensure_c_typed(arr: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    if arr.dtype == target_dtype and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=target_dtype)


def _run_da_per_col_thermo(
    primary: xr.DataArray,
    *,
    fields: tuple[xr.DataArray | None, ...],
    mode: str,
    vert_dim: str,
    p_spec,
    ak,
    bk,
    ps,
    out_dtype: np.dtype,
    chunks: dict[str, int] | int | None,
    op_name: str,
    fn,
    call_fn,
) -> np.ndarray:
    """Execute a per-column xarray thermo kernel across budget-bounded leading slabs."""
    if shape_has_unknown(primary.shape):
        raise FullposDimensionError(
            f"{op_name}: cannot run per-column diagnostic on Dask input with unknown (nan) "
            f"chunk sizes {tuple(primary.shape)!r}; call .compute_chunk_sizes() on the input first"
        )
    n_fields = sum(f is not None for f in fields) + 1
    explicit_map = resolve_leading_chunks_arg(
        chunks,
        primary.dims,
        vdim=vert_dim,
        label="input",
    )
    eff_chunks = _auto_lead_chunks_for_budget(
        primary,
        vdim=vert_dim,
        n_3d_fields=n_fields,
        include_output_3d=True,
        name=op_name,
        explicit_chunks=explicit_map,
    )
    selections = list(
        leading_chunk_selections(primary, hybrid_dim=vert_dim, chunks=eff_chunks)
    )
    single_chunk = len(selections) == 1
    out = None if single_chunk else np.empty(primary.shape, dtype=out_dtype)
    for selection in selections:
        p_b = primary.isel(selection) if selection else primary
        flats = [
            None
            if f is None
            else _flatten_vertical_columns_typed(
                slice_aligned(f, selection), vert_dim, out_dtype
            )
            for f in fields
        ]
        t_flat = _flatten_vertical_columns_typed(p_b, vert_dim, out_dtype)
        if mode == "hybrid":
            ps_b = slice_aligned(ps, selection)
            res = call_fn(
                fn, t_flat, flats, mode, ak, bk, flatten_surface_columns(ps_b), None
            )
        else:
            res = call_fn(
                fn,
                t_flat,
                flats,
                mode,
                None,
                None,
                None,
                _resolve_pressure_arg(mode, p_spec, selection, vert_dim),
            )
        unflat = _unflatten_vertical_columns_typed(
            res, p_b, vert_dim, vert_dim, p_b.sizes[vert_dim], out_dtype
        )
        if single_chunk:
            out = unflat
        else:
            assert out is not None
            out[
                output_selection(
                    selection,
                    primary,
                    hybrid_dim=vert_dim,
                    nlevels=primary.sizes[vert_dim],
                )
            ] = unflat
    assert out is not None
    return out


def _run_per_col_thermo(
    primary: np.ndarray,
    *,
    fields: tuple[np.ndarray | None, ...],
    out_dtype: np.dtype,
    pressure,
    surface_pressure,
    hybrid_coefficients,
    op_name: str,
    hyb_fn_name: str,
    pres_fn_name: str,
    call_fn,
) -> np.ndarray:
    """Execute a per-column NumPy thermo kernel with ``ResourceBudget`` column batching."""
    if primary.ndim < 2:
        raise ValueError(
            f"{op_name} expects at least 2D array (..., nlev), got shape {primary.shape}"
        )
    lead_shape, nlev = primary.shape[:-1], primary.shape[-1]
    for f in fields:
        if f is not None and f.shape != primary.shape:
            raise ValueError(
                f"{op_name} auxiliary field shape {f.shape} must match primary shape {primary.shape}"
            )
    ncol = _prod(lead_shape)
    n_fields = 1 + sum(f is not None for f in fields) + 1
    batch_cols = _resolve_col_batch_size(
        ncol,
        nlev,
        out_dtype.itemsize,
        name=op_name,
        n_fields=n_fields,
    )
    if pressure is not None:
        p_arr = pressure_array_in_pa(pressure, dtype=np.float64)
        is_p_1d = p_arr.ndim == 1
        if is_p_1d:
            if p_arr.shape != (nlev,):
                raise ValueError(
                    f"{op_name} 1D pressure shape {p_arr.shape} must match level count ({nlev},)"
                )
        elif p_arr.shape != primary.shape:
            raise ValueError(
                f"{op_name} pressure shape {p_arr.shape} must match primary shape {primary.shape}"
            )
        fn = _native_vertical_fn(pres_fn_name)
        ak_1d = bk_1d = ps_1d = None
    else:
        if hybrid_coefficients is None or surface_pressure is None:
            raise ValueError(
                f"{op_name} requires `pressure` or (`hybrid_coefficients`, `surface_pressure`)"
            )
        ak, bk = hybrid_coefficients
        ak_1d = np.ascontiguousarray(ak, dtype=np.float64).reshape(-1)
        bk_1d = np.ascontiguousarray(bk, dtype=np.float64).reshape(-1)
        if ak_1d.size != bk_1d.size or ak_1d.size != nlev + 1:
            raise ValueError(
                f"{op_name} hybrid coefficients length ({ak_1d.size}, {bk_1d.size}) must equal nlev + 1 ({nlev + 1})"
            )
        ps_norm = normalize_surface_pressure_to_pa(
            surface_pressure, allow_lnsp=True, update_attrs=True
        )
        ps_arr = np.asarray(ps_norm, dtype=np.float64)
        if ps_arr.shape != lead_shape:
            raise ValueError(
                f"{op_name} surface_pressure shape {ps_arr.shape} must match leading shape {lead_shape}"
            )
        ps_1d = np.ascontiguousarray(ps_arr).reshape(-1)
        p_arr = None
        is_p_1d = False
        fn = _native_vertical_fn(hyb_fn_name)

    if batch_cols >= ncol:
        t_2d = _ensure_c_typed(primary, out_dtype).reshape((-1, nlev))
        f_2ds = [
            None if f is None else _ensure_c_typed(f, out_dtype).reshape((-1, nlev))
            for f in fields
        ]
        p_in = (
            None
            if p_arr is None
            else (
                np.ascontiguousarray(p_arr)
                if is_p_1d
                else np.ascontiguousarray(p_arr).reshape((-1, nlev))
            )
        )
        res = call_fn(fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_1d)
        return np.asarray(res, dtype=out_dtype).reshape(lead_shape + (nlev,))

    out = np.empty(primary.shape, dtype=out_dtype)
    for nd_sl, c0, c1 in _iter_contiguous_col_slices(lead_shape, batch_cols):
        sl_full = nd_sl + (slice(None),)
        t_2d = _ensure_c_typed(primary[sl_full], out_dtype).reshape((-1, nlev))
        f_2ds = [
            None
            if f is None
            else _ensure_c_typed(f[sl_full], out_dtype).reshape((-1, nlev))
            for f in fields
        ]
        p_in = (
            None
            if p_arr is None
            else (
                np.ascontiguousarray(p_arr)
                if is_p_1d
                else np.ascontiguousarray(p_arr[sl_full]).reshape((-1, nlev))
            )
        )
        ps_sl = None if ps_1d is None else ps_1d[c0:c1]
        res = call_fn(fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_sl)
        out[sl_full] = np.asarray(res, dtype=out_dtype).reshape(primary[sl_full].shape)
    return out


def cap_saturation_humidity(
    temperature,
    specific_humidity,
    *,
    pressure=None,
    surface_pressure=None,
    hybrid_coefficients=None,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Cap specific humidity at saturation (OpenIFS CY49R1 ``FPSATURCAP``).

    Supports both NumPy arrays (2D ``(ncol, nlev)`` or N-D with last axis as vertical level)
    and ``xarray.DataArray`` inputs on explicit pressure levels or hybrid ``(ak, bk, ps)`` levels,
    preserving native ``float32`` / ``float64`` precision.
    """
    tc = coerce_constants(constants)
    if is_dataarray(temperature) and is_dataarray(specific_humidity):
        _validate_matching_field(
            specific_humidity,
            temperature,
            name="specific_humidity",
            ref_label="temperature",
        )
        mode, vert_dim, p_spec, ak, bk, ps = _resolve_vertical_axis_and_pressure(
            temperature,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            chunks=chunks,
            fn_name="cap_saturation_humidity",
        )
        out_dtype = (
            np.dtype(np.float32)
            if temperature.dtype == np.float32 and specific_humidity.dtype == np.float32
            else np.dtype(np.float64)
        )
        fn = _native_vertical_fn(
            "cap_saturation_humidity_hybrid"
            if mode == "hybrid"
            else "cap_saturation_humidity"
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            out = _run_da_per_col_thermo(
                temperature,
                fields=(specific_humidity,),
                mode=mode,
                vert_dim=vert_dim,
                p_spec=p_spec,
                ak=ak,
                bk=bk,
                ps=ps,
                out_dtype=out_dtype,
                chunks=chunks,
                op_name="cap_saturation_humidity",
                fn=fn,
                call_fn=lambda _fn, t_f, f_fs, _m, _ak, _bk, _ps, _p: (
                    _fn(t_f, f_fs[0], _ak, _bk, _ps, constants=tc)
                    if _m == "hybrid"
                    else _fn(t_f, f_fs[0], _p, constants=tc)
                ),
            )
        return _wrap_thermo_field_da(
            specific_humidity,
            out,
            name=specific_humidity.name,
            native_path="FPSATURCAP",
            history_cmd="fullpos cap_saturation_humidity",
            attrs_updates={},
            keep_attrs=keep_attrs,
            constants=tc,
            dims=tuple(str(d) for d in temperature.dims),
            coords=temperature.coords,
        )

    t_arr = np.asarray(temperature)
    q_arr = np.asarray(specific_humidity)
    if t_arr.shape != q_arr.shape:
        raise ValueError(
            f"specific_humidity shape {q_arr.shape} must match temperature shape {t_arr.shape}"
        )
    if t_arr.ndim < 2:
        raise ValueError(
            "cap_saturation_humidity expects at least 2D arrays (..., nlev)"
        )
    out_dtype = (
        np.dtype(np.float32)
        if (t_arr.dtype == np.float32 and q_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        return _run_per_col_thermo(
            t_arr,
            fields=(q_arr,),
            out_dtype=out_dtype,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            op_name="cap_saturation_humidity",
            hyb_fn_name="cap_saturation_humidity_hybrid",
            pres_fn_name="cap_saturation_humidity",
            call_fn=lambda _fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_1d: (
                _fn(t_2d, f_2ds[0], p_in, constants=tc)
                if p_in is not None
                else _fn(t_2d, f_2ds[0], ak_1d, bk_1d, ps_1d, constants=tc)
            ),
        )


def pressure_pp2dint(
    values,
    *,
    levels=None,
    target_pressures=None,
    surface_pressure=None,
    hybrid_coefficients=None,
    log_pressure: bool = False,
    chunks: dict[str, int] | int | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
):
    """Interpolate hybrid-level fields to constant or per-column pressures using OpenIFS ``PP2DINT``.

    Supports linear-in-P (``log_pressure=False``) or linear-in-ln(P) (``log_pressure=True``)
    interpolation with exact CY49R1 ``IBL = MAX(2, KLEVB)`` top extrapolation and ``LDBELO``
    surface clamping. Accepts NumPy arrays, Dask arrays, or ``xarray.DataArray`` inputs in native ``f32``/``f64``.
    """
    if (levels is None) == (target_pressures is None):
        raise ValueError(
            "pressure_pp2dint requires exactly one of `levels` or `target_pressures`"
        )

    with scoped_threads(num_threads):
        if is_dataarray(values):
            xr_mod = import_xarray()
            validate_hybrid_data_array(values, chunks=chunks)
            vert_dim = _find_hybrid_dim(values)
            if vert_dim is None:
                raise ValueError(
                    "pressure_pp2dint requires a hybrid model-level dimension on xarray input"
                )
            ak, bk = _resolve_checked_hybrid_coefficients(
                values, vert_dim, hybrid_coefficients=hybrid_coefficients
            )
            ps = resolve_surface_pressure(values, surface_pressure=surface_pressure)
            out_dtype = (
                np.dtype(np.float32)
                if values.dtype == np.float32
                else np.dtype(np.float64)
            )
            lead_chunks = resolve_leading_chunks_arg(
                chunks, values.dims, vdim=vert_dim, label="values"
            )

            if levels is not None:
                lv = _normalize_diagnostic_pressure_levels(levels)
                nout = int(lv.size)
                vert_axis = values.dims.index(vert_dim)
                out_dims = tuple(
                    "isobaricInPa" if d == vert_dim else str(d) for d in values.dims
                )
                out: Any = None
                if has_lazy_input(values, ps):
                    out = map_lazy_pp2dint(
                        values,
                        v_axis=vert_axis,
                        surface_pressure=ps,
                        ak=ak,
                        bk=bk,
                        levels=lv,
                        log_pressure=bool(log_pressure),
                        out_dtype=out_dtype,
                    )
                else:
                    out_shape = tuple(
                        nout if i == vert_axis else s
                        for i, s in enumerate(values.shape)
                    )
                    eff_chunks = resolve_leading_slab_chunks(
                        values,
                        exclude_dims=(vert_dim,),
                        vdim=vert_dim,
                        nout=nout,
                        n_fields=2,
                        itemsize=out_dtype.itemsize,
                        vertical_streaming_supported=False,
                        explicit_chunks=lead_chunks,
                    )
                    selections = list(
                        leading_chunk_selections(
                            values, hybrid_dim=vert_dim, chunks=eff_chunks
                        )
                    )
                    single_chunk = len(selections) == 1
                    out = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
                    fn = _native_vertical_fn("pressure_pp2dint")
                    lead_dims = [str(d) for d in values.dims if d != vert_dim]
                    for selection in selections:
                        v_b = values.isel(selection) if selection else values
                        ps_b = slice_aligned(ps, selection)
                        ps_flat = flatten_surface_columns(ps_b)
                        if v_b.size == 0:
                            if v_b.sizes[vert_dim] < 2:
                                raise ValueError(
                                    f"pressure_pp2dint requires nlev >= 2, got {v_b.sizes[vert_dim]}"
                                )
                            validate_positive_finite_1d(
                                lv, label="target pressure levels"
                            )
                            validate_hybrid_ab_tolerant(ak, bk, ps_flat)
                            arr_b = np.empty(
                                tuple(
                                    nout if i == vert_axis else s
                                    for i, s in enumerate(v_b.shape)
                                ),
                                dtype=out_dtype,
                            )
                        else:
                            res = fn(
                                _flatten_vertical_columns_typed(
                                    v_b, vert_dim, out_dtype
                                ),
                                ak,
                                bk,
                                ps_flat,
                                lv,
                                bool(log_pressure),
                            )
                            lead_shape = tuple(v_b.sizes[d] for d in lead_dims)
                            arr_b = np.asarray(res, dtype=out_dtype).reshape(
                                lead_shape + (nout,)
                            )
                            if vert_axis != len(lead_dims):
                                arr_b = np.moveaxis(arr_b, -1, vert_axis)
                        if single_chunk:
                            out = arr_b
                        else:
                            assert out is not None
                            out_sel = tuple(
                                slice(None)
                                if d == vert_dim
                                else selection.get(str(d), slice(None))
                                for d in values.dims
                            )
                            out[out_sel] = arr_b
                assert out is not None
                coords: dict[str, Any] = {
                    str(k): v
                    for k, v in values.coords.items()
                    if vert_dim not in v.dims
                }
                coords["isobaricInPa"] = lv
                return _wrap_thermo_field_da(
                    values,
                    out,
                    name=values.name,
                    native_path="PP2DINT",
                    history_cmd=f"fullpos pressure_pp2dint log_pressure={bool(log_pressure)}",
                    attrs_updates={},
                    keep_attrs=keep_attrs,
                    dims=out_dims,
                    coords=coords,
                )

            # Per-column target_pressures
            lead_dims = [str(d) for d in values.dims if d != vert_dim]
            if is_dataarray(target_pressures):
                tgt_da = target_pressures
                extra_dims = [str(d) for d in tgt_da.dims if str(d) not in lead_dims]
                if len(extra_dims) != 1:
                    raise ValueError(
                        "target_pressures must share all non-vertical dimensions with values "
                        "plus exactly one target vertical dimension"
                    )
                tgt_vert_dim = extra_dims[0]
                expected_tgt_dims = tuple(lead_dims) + (tgt_vert_dim,)
                if set(str(d) for d in tgt_da.dims) != set(expected_tgt_dims):
                    raise ValueError(
                        f"target_pressures dimensions {tgt_da.dims} must match {expected_tgt_dims}"
                    )
                for d in lead_dims:
                    if not dim_sizes_equal(tgt_da.sizes[d], values.sizes[d]):
                        raise ValueError(
                            f"target_pressures dimension {d!r} has size {tgt_da.sizes[d]}, expected {values.sizes[d]}"
                        )
                validate_same_coords(
                    values.isel({vert_dim: 0}, drop=True),
                    tgt_da.isel({tgt_vert_dim: 0}, drop=True),
                    label="values and target_pressures",
                )
                if tuple(str(d) for d in tgt_da.dims) != expected_tgt_dims:
                    tgt_da = tgt_da.transpose(*expected_tgt_dims)
                tgt_da = pressure_to_pa_da(tgt_da, dim_name=tgt_vert_dim)
            else:
                tgt_vert_dim = "target_level"
                expected_tgt_dims = tuple(lead_dims) + (tgt_vert_dim,)
                expected_lead_shape = tuple(values.sizes[d] for d in lead_dims)
                if is_dask_array(target_pressures):
                    if target_pressures.ndim != len(
                        expected_tgt_dims
                    ) or not shapes_equal(
                        target_pressures.shape[:-1], expected_lead_shape
                    ):
                        raise ValueError(
                            f"target_pressures shape {target_pressures.shape} must have leading shape {expected_lead_shape} for dims {expected_tgt_dims}"
                        )
                    tgt_da = xr_mod.DataArray(
                        target_pressures,
                        dims=expected_tgt_dims,
                    )
                else:
                    tgt_arr = pressure_array_in_pa(target_pressures)
                    if (
                        tgt_arr.ndim != len(expected_tgt_dims)
                        or tgt_arr.shape[:-1] != expected_lead_shape
                    ):
                        raise ValueError(
                            f"target_pressures shape {tgt_arr.shape} must have leading shape {expected_lead_shape} for dims {expected_tgt_dims}"
                        )
                    tgt_da = xr_mod.DataArray(
                        tgt_arr,
                        dims=expected_tgt_dims,
                    )
            nout = tgt_da.sizes[tgt_vert_dim]
            out_dims = expected_tgt_dims
            out_col: Any = None
            if has_lazy_input(values, ps, tgt_da):
                out_col = map_lazy_column_pp2dint(
                    values,
                    tgt_da,
                    v_axis=values.dims.index(vert_dim),
                    surface_pressure=ps,
                    ak=ak,
                    bk=bk,
                    log_pressure=bool(log_pressure),
                    out_dtype=out_dtype,
                )
            else:
                out_shape = tuple(values.sizes[d] for d in lead_dims) + (nout,)
                eff_chunks = resolve_leading_slab_chunks(
                    values,
                    exclude_dims=(vert_dim,),
                    vdim=vert_dim,
                    nout=nout,
                    n_fields=3,
                    itemsize=out_dtype.itemsize,
                    vertical_streaming_supported=False,
                    explicit_chunks=lead_chunks,
                )
                selections = list(
                    leading_chunk_selections(
                        values, hybrid_dim=vert_dim, chunks=eff_chunks
                    )
                )
                single_chunk = len(selections) == 1
                out_col = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
                fn = _native_vertical_fn("column_pressure_pp2dint")
                for selection in selections:
                    v_b = values.isel(selection) if selection else values
                    t_b = slice_aligned(tgt_da, selection)
                    ps_b = slice_aligned(ps, selection)
                    ps_flat = flatten_surface_columns(ps_b)
                    block_lead = tuple(v_b.sizes[d] for d in lead_dims)
                    if v_b.size == 0 or t_b.size == 0:
                        if v_b.sizes[vert_dim] < 2:
                            raise ValueError(
                                f"pressure_pp2dint requires nlev >= 2, got {v_b.sizes[vert_dim]}"
                            )
                        if nout < 1:
                            raise ValueError(
                                f"pressure_pp2dint requires nout >= 1, got {nout}"
                            )
                        validate_hybrid_ab_tolerant(ak, bk, ps_flat)
                        arr_b = np.empty(block_lead + (nout,), dtype=out_dtype)
                    else:
                        res = fn(
                            _flatten_vertical_columns_typed(v_b, vert_dim, out_dtype),
                            ak,
                            bk,
                            ps_flat,
                            _flatten_vertical_columns_typed(
                                t_b, tgt_vert_dim, np.dtype(np.float64)
                            ),
                            bool(log_pressure),
                        )
                        arr_b = np.asarray(res, dtype=out_dtype).reshape(
                            block_lead + (nout,)
                        )
                    if single_chunk:
                        out_col = arr_b
                    else:
                        assert out_col is not None
                        out_sel = tuple(
                            selection.get(str(d), slice(None)) for d in lead_dims
                        ) + (slice(None),)
                        out_col[out_sel] = arr_b
            assert out_col is not None
            coords = {
                str(k): v for k, v in values.coords.items() if vert_dim not in v.dims
            }
            if tgt_vert_dim in tgt_da.coords:
                coords[tgt_vert_dim] = tgt_da.coords[tgt_vert_dim]
            return _wrap_thermo_field_da(
                values,
                out_col,
                name=values.name,
                native_path="PP2DINT",
                history_cmd=f"fullpos pressure_pp2dint log_pressure={bool(log_pressure)}",
                attrs_updates={},
                keep_attrs=keep_attrs,
                dims=out_dims,
                coords=coords,
            )

        # NumPy / Dask array path
        parse_chunks_arg(chunks, None)
        if hybrid_coefficients is None or surface_pressure is None:
            raise ValueError(
                "pressure_pp2dint requires `hybrid_coefficients=(ak, bk)` and `surface_pressure`"
            )
        ak, bk = hybrid_coefficients
        ak_1d = np.ascontiguousarray(ak, dtype=np.float64).reshape(-1)
        bk_1d = np.ascontiguousarray(bk, dtype=np.float64).reshape(-1)
        ps_norm = normalize_surface_pressure_to_pa(
            surface_pressure, allow_lnsp=True, update_attrs=True
        )

        if has_lazy_input(values, ps_norm, target_pressures):
            v_in = values if is_dask_array(values) else np.asarray(values)
            if v_in.ndim < 2:
                raise ValueError(
                    "pressure_pp2dint expects at least 2D array (..., nlev)"
                )
            out_dtype = (
                np.dtype(np.float32)
                if v_in.dtype == np.float32
                else np.dtype(np.float64)
            )
            lead_shape, nlev = v_in.shape[:-1], v_in.shape[-1]
            if ak_1d.size != bk_1d.size or not dim_sizes_equal(ak_1d.size - 1, nlev):
                raise ValueError(
                    f"pressure_pp2dint hybrid coefficients length ({ak_1d.size}, {bk_1d.size}) must equal nlev + 1 ({nlev + 1})"
                )
            ps_in = (
                ps_norm
                if is_dask_array(ps_norm)
                else np.asarray(ps_norm, dtype=np.float64)
            )
            if not shapes_equal(ps_in.shape, lead_shape):
                raise ValueError(
                    f"pressure_pp2dint surface_pressure shape {ps_in.shape} must match leading shape {lead_shape}"
                )
            if levels is not None:
                lv = pressure_array_in_pa(levels, ravel=True)
                return map_lazy_pp2dint(
                    v_in,
                    v_axis=v_in.ndim - 1,
                    surface_pressure=ps_in,
                    ak=ak_1d,
                    bk=bk_1d,
                    levels=lv,
                    log_pressure=bool(log_pressure),
                    out_dtype=out_dtype,
                )
            tgt_in = (
                target_pressures
                if is_dask_array(target_pressures)
                else pressure_array_in_pa(target_pressures)
            )
            if tgt_in.ndim != v_in.ndim or not shapes_equal(
                tgt_in.shape[:-1], lead_shape
            ):
                raise ValueError(
                    f"pressure_pp2dint target_pressures shape {tgt_in.shape} must have leading shape {lead_shape}"
                )
            return map_lazy_column_pp2dint(
                v_in,
                tgt_in,
                v_axis=v_in.ndim - 1,
                surface_pressure=ps_in,
                ak=ak_1d,
                bk=bk_1d,
                log_pressure=bool(log_pressure),
                out_dtype=out_dtype,
            )

        arr = np.asarray(values)
        if arr.ndim < 2:
            raise ValueError("pressure_pp2dint expects at least 2D array (..., nlev)")
        out_dtype = (
            np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
        )
        lead_shape, nlev = arr.shape[:-1], arr.shape[-1]
        if ak_1d.size != bk_1d.size or ak_1d.size != nlev + 1:
            raise ValueError(
                f"pressure_pp2dint hybrid coefficients length ({ak_1d.size}, {bk_1d.size}) must equal nlev + 1 ({nlev + 1})"
            )
        ps_arr = np.asarray(ps_norm, dtype=np.float64)
        if ps_arr.shape != lead_shape:
            raise ValueError(
                f"pressure_pp2dint surface_pressure shape {ps_arr.shape} must match leading shape {lead_shape}"
            )
        ps_1d = np.ascontiguousarray(ps_arr).reshape(-1)
        ncol = _prod(lead_shape)
        if levels is not None:
            lv = pressure_array_in_pa(levels, ravel=True)
            nout = int(lv.size)
            if ncol == 0:
                if nlev < 2:
                    raise ValueError(f"pressure_pp2dint requires nlev >= 2, got {nlev}")
                validate_positive_finite_1d(lv, label="target pressure levels")
                validate_hybrid_ab_tolerant(ak_1d, bk_1d, ps_1d)
                return np.empty(lead_shape + (nout,), dtype=out_dtype)
            batch_cols = resolve_numpy_column_slab_size(
                ncol,
                max(nlev, nout),
                out_dtype.itemsize,
                name="pressure_pp2dint",
                n_fields=2,
                chunks=chunks,
            )
            fn = _native_vertical_fn("pressure_pp2dint")
            if batch_cols >= ncol or ncol == 0:
                v_2d = _ensure_c_typed(arr, out_dtype).reshape((-1, nlev))
                res = fn(v_2d, ak_1d, bk_1d, ps_1d, lv, bool(log_pressure))
                return np.asarray(res, dtype=out_dtype).reshape(lead_shape + (nout,))
            out_np = np.empty(lead_shape + (nout,), dtype=out_dtype)
            for nd_sl, c0, c1 in _iter_contiguous_col_slices(lead_shape, batch_cols):
                sl_full = nd_sl + (slice(None),)
                v_sl = _ensure_c_typed(arr[sl_full], out_dtype).reshape((-1, nlev))
                res = fn(v_sl, ak_1d, bk_1d, ps_1d[c0:c1], lv, bool(log_pressure))
                out_np[sl_full] = np.asarray(res, dtype=out_dtype).reshape(
                    arr[sl_full].shape[:-1] + (nout,)
                )
            return out_np
        tgt = pressure_array_in_pa(target_pressures)
        if tgt.ndim != arr.ndim or tgt.shape[:-1] != lead_shape:
            raise ValueError(
                f"pressure_pp2dint target_pressures shape {tgt.shape} must have leading shape {lead_shape}"
            )
        nout = tgt.shape[-1]
        if ncol == 0 or nout == 0:
            if nlev < 2:
                raise ValueError(f"pressure_pp2dint requires nlev >= 2, got {nlev}")
            if nout < 1:
                raise ValueError(f"pressure_pp2dint requires nout >= 1, got {nout}")
            validate_hybrid_ab_tolerant(ak_1d, bk_1d, ps_1d)
            return np.empty(lead_shape + (nout,), dtype=out_dtype)
        batch_cols = resolve_numpy_column_slab_size(
            ncol,
            max(nlev, nout),
            out_dtype.itemsize,
            name="pressure_pp2dint",
            n_fields=3,
            chunks=chunks,
        )
        fn = _native_vertical_fn("column_pressure_pp2dint")
        if batch_cols >= ncol or ncol == 0:
            v_2d = _ensure_c_typed(arr, out_dtype).reshape((-1, nlev))
            res = fn(
                v_2d,
                ak_1d,
                bk_1d,
                ps_1d,
                np.ascontiguousarray(tgt).reshape((-1, nout)),
                bool(log_pressure),
            )
            return np.asarray(res, dtype=out_dtype).reshape(lead_shape + (nout,))
        out_np = np.empty(lead_shape + (nout,), dtype=out_dtype)
        for nd_sl, c0, c1 in _iter_contiguous_col_slices(lead_shape, batch_cols):
            sl_full = nd_sl + (slice(None),)
            v_sl = _ensure_c_typed(arr[sl_full], out_dtype).reshape((-1, nlev))
            t_sl = np.ascontiguousarray(tgt[sl_full], dtype=np.float64).reshape(
                (-1, nout)
            )
            res = fn(v_sl, ak_1d, bk_1d, ps_1d[c0:c1], t_sl, bool(log_pressure))
            out_np[sl_full] = np.asarray(res, dtype=out_dtype).reshape(
                arr[sl_full].shape[:-1] + (nout,)
            )
        return out_np


def gpept(
    temperature,
    *,
    pressure=None,
    theta=None,
    surface_pressure=None,
    hybrid_coefficients=None,
    lneige: bool = True,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Diagnose equivalent potential temperature (OpenIFS CY49R1 ``GPEPT``).

    Supports explicit 1D/2D ``pressure`` or hybrid ``(ak, bk, ps)`` levels, optional
    precomputed ``theta``, ``lneige`` mixed-phase toggle, and native ``f32``/``f64``.
    """
    tc = coerce_constants(constants)
    temperature, pint_ctx = convert_to_si(
        temperature, "temperature", name="temperature"
    )
    if theta is not None:
        theta, th_pint = convert_to_si(theta, "temperature", name="theta")
        pint_ctx = merge_pint_context(pint_ctx, th_pint)
    pint_ctx = merge_pint_context(
        pint_ctx,
        extract_pint_context(pressure),
        extract_pint_context(surface_pressure),
    )
    if is_dataarray(temperature):
        xr_mod = import_xarray()
        if theta is not None and is_dataarray(theta):
            _validate_matching_field(
                theta, temperature, name="theta", ref_label="temperature"
            )
        mode, vert_dim, p_spec, ak, bk, ps = _resolve_vertical_axis_and_pressure(
            temperature,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            chunks=chunks,
            fn_name="gpept",
        )
        theta_is_f32 = (
            theta is None
            or (theta.dtype if hasattr(theta, "dtype") else np.asarray(theta).dtype)
            == np.float32
        )
        out_dtype = (
            np.dtype(np.float32)
            if (temperature.dtype == np.float32 and theta_is_f32)
            else np.dtype(np.float64)
        )
        fn = _native_vertical_fn("gpept_hybrid" if mode == "hybrid" else "gpept")
        theta_da = (
            None
            if theta is None
            else (
                theta
                if is_dataarray(theta)
                else xr_mod.DataArray(
                    theta, dims=temperature.dims, coords=temperature.coords
                )
            )
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            out = _run_da_per_col_thermo(
                temperature,
                fields=(theta_da,),
                mode=mode,
                vert_dim=vert_dim,
                p_spec=p_spec,
                ak=ak,
                bk=bk,
                ps=ps,
                out_dtype=out_dtype,
                chunks=chunks,
                op_name="gpept",
                fn=fn,
                call_fn=lambda _fn, t_f, f_fs, _m, _ak, _bk, _ps, _p: (
                    _fn(
                        t_f,
                        _ak,
                        _bk,
                        _ps,
                        theta=f_fs[0],
                        lneige=bool(lneige),
                        constants=tc,
                    )
                    if _m == "hybrid"
                    else _fn(t_f, _p, theta=f_fs[0], lneige=bool(lneige), constants=tc)
                ),
            )
        out_da = _wrap_thermo_field_da(
            temperature,
            out,
            name="theta_e",
            native_path="GPEPT",
            history_cmd="fullpos gpept",
            attrs_updates={
                "units": "K",
                "long_name": "equivalent potential temperature",
            },
            keep_attrs=keep_attrs,
            constants=tc,
            coords=temperature.coords,
        )
        return wrap_pint_output(out_da, pint_ctx, "K")

    t_arr = np.asarray(temperature)
    if t_arr.ndim < 2:
        raise ValueError("gpept expects at least 2D array (..., nlev)")
    th_arr = None if theta is None else np.asarray(theta)
    out_dtype = (
        np.dtype(np.float32)
        if t_arr.dtype == np.float32 and (th_arr is None or th_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        res = _run_per_col_thermo(
            t_arr,
            fields=(th_arr,),
            out_dtype=out_dtype,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            op_name="gpept",
            hyb_fn_name="gpept_hybrid",
            pres_fn_name="gpept",
            call_fn=lambda _fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_1d: (
                _fn(t_2d, p_in, theta=f_2ds[0], lneige=bool(lneige), constants=tc)
                if p_in is not None
                else _fn(
                    t_2d,
                    ak_1d,
                    bk_1d,
                    ps_1d,
                    theta=f_2ds[0],
                    lneige=bool(lneige),
                    constants=tc,
                )
            ),
        )
    return wrap_pint_output(res, pint_ctx, "K")


def gpiet(
    temperature,
    specific_humidity,
    *,
    pressure=None,
    cp=None,
    surface_pressure=None,
    hybrid_coefficients=None,
    lneige: bool = True,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Diagnose isobaric equivalent temperature (OpenIFS CY49R1 ``GPIET``).

    Supports explicit 1D/2D ``pressure`` or hybrid ``(ak, bk, ps)`` levels, optional
    moist ``cp``, ``lneige`` mixed-phase toggle, and native ``f32``/``f64``.
    """
    tc = coerce_constants(constants)
    temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
    specific_humidity, _ = convert_to_si(
        specific_humidity, "specific_humidity", name="specific_humidity"
    )
    if is_dataarray(temperature) and is_dataarray(specific_humidity):
        xr_mod = import_xarray()
        _validate_matching_field(
            specific_humidity,
            temperature,
            name="specific_humidity",
            ref_label="temperature",
        )
        if cp is not None and is_dataarray(cp):
            _validate_matching_field(
                cp, temperature, name="cp", ref_label="temperature"
            )
        mode, vert_dim, p_spec, ak, bk, ps = _resolve_vertical_axis_and_pressure(
            temperature,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            chunks=chunks,
            fn_name="gpiet",
        )
        cp_is_f32 = (
            cp is None
            or (cp.dtype if hasattr(cp, "dtype") else np.asarray(cp).dtype)
            == np.float32
        )
        out_dtype = (
            np.dtype(np.float32)
            if (
                temperature.dtype == np.float32
                and specific_humidity.dtype == np.float32
                and cp_is_f32
            )
            else np.dtype(np.float64)
        )
        fn = _native_vertical_fn("gpiet_hybrid" if mode == "hybrid" else "gpiet")
        cp_da = (
            None
            if cp is None
            else (
                cp
                if is_dataarray(cp)
                else xr_mod.DataArray(
                    cp, dims=temperature.dims, coords=temperature.coords
                )
            )
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            out = _run_da_per_col_thermo(
                temperature,
                fields=(specific_humidity, cp_da),
                mode=mode,
                vert_dim=vert_dim,
                p_spec=p_spec,
                ak=ak,
                bk=bk,
                ps=ps,
                out_dtype=out_dtype,
                chunks=chunks,
                op_name="gpiet",
                fn=fn,
                call_fn=lambda _fn, t_f, f_fs, _m, _ak, _bk, _ps, _p: (
                    _fn(
                        t_f,
                        f_fs[0],
                        _ak,
                        _bk,
                        _ps,
                        cp=f_fs[1],
                        lneige=bool(lneige),
                        constants=tc,
                    )
                    if _m == "hybrid"
                    else _fn(
                        t_f, f_fs[0], _p, cp=f_fs[1], lneige=bool(lneige), constants=tc
                    )
                ),
            )
        return _wrap_thermo_field_da(
            temperature,
            out,
            name="t_ie",
            native_path="GPIET",
            history_cmd="fullpos gpiet",
            attrs_updates={
                "units": "K",
                "long_name": "isobaric equivalent temperature",
            },
            keep_attrs=keep_attrs,
            constants=tc,
            coords=temperature.coords,
        )

    t_arr = np.asarray(temperature)
    q_arr = np.asarray(specific_humidity)
    if t_arr.shape != q_arr.shape:
        raise ValueError(
            f"specific_humidity shape {q_arr.shape} must match temperature shape {t_arr.shape}"
        )
    if t_arr.ndim < 2:
        raise ValueError("gpiet expects at least 2D arrays (..., nlev)")
    cp_arr = None if cp is None else np.asarray(cp)
    out_dtype = (
        np.dtype(np.float32)
        if t_arr.dtype == np.float32
        and q_arr.dtype == np.float32
        and (cp_arr is None or cp_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        return _run_per_col_thermo(
            t_arr,
            fields=(q_arr, cp_arr),
            out_dtype=out_dtype,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            op_name="gpiet",
            hyb_fn_name="gpiet_hybrid",
            pres_fn_name="gpiet",
            call_fn=lambda _fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_1d: (
                _fn(
                    t_2d, f_2ds[0], p_in, cp=f_2ds[1], lneige=bool(lneige), constants=tc
                )
                if p_in is not None
                else _fn(
                    t_2d,
                    f_2ds[0],
                    ak_1d,
                    bk_1d,
                    ps_1d,
                    cp=f_2ds[1],
                    lneige=bool(lneige),
                    constants=tc,
                )
            ),
        )


def ctvtot(
    temperature,
    specific_humidity,
    *,
    to_virtual: bool = True,
    chunks: dict[str, int] | int | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Convert temperature <-> virtual temperature (OpenIFS CY49R1 ``CTVTOT``).

    Preserves arbitrary N-D array/DataArray shapes and native ``float32`` / ``float64`` precision.
    """
    tc = coerce_constants(constants)
    temperature, pint_ctx = convert_to_si(
        temperature, "temperature", name="temperature"
    )
    specific_humidity, q_pint = convert_to_si(
        specific_humidity, "specific_humidity", name="specific_humidity"
    )
    pint_ctx = merge_pint_context(pint_ctx, q_pint)
    fn = _native_vertical_fn("ctvtot")
    if is_dataarray(temperature) and is_dataarray(specific_humidity):
        _validate_matching_field(
            specific_humidity,
            temperature,
            name="specific_humidity",
            ref_label="temperature",
        )
        out_dtype = (
            np.dtype(np.float32)
            if temperature.dtype == np.float32 and specific_humidity.dtype == np.float32
            else np.dtype(np.float64)
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            eff_chunks = _auto_lead_chunks_for_budget(
                temperature,
                vdim=None,
                n_3d_fields=2,
                include_output_3d=True,
                name="ctvtot",
                explicit_chunks=resolve_leading_chunks_arg(
                    chunks,
                    temperature.dims,
                    label="temperature",
                ),
            )
            selections = list(
                leading_chunk_selections(
                    temperature, hybrid_dim="__none__", chunks=eff_chunks
                )
            )
            single_chunk = len(selections) == 1
            res = None if single_chunk else np.empty(temperature.shape, dtype=out_dtype)
            for selection in selections:
                t_b = temperature.isel(selection) if selection else temperature
                q_b = (
                    specific_humidity.isel(selection)
                    if selection
                    else specific_humidity
                )
                t_c = _ensure_c_typed(np.asarray(t_b.values), out_dtype)
                q_c = _ensure_c_typed(np.asarray(q_b.values), out_dtype)
                r_b = np.asarray(
                    fn(t_c, q_c, bool(to_virtual), constants=tc), dtype=out_dtype
                )
                if single_chunk:
                    res = r_b
                else:
                    assert res is not None
                    res[
                        tuple(
                            selection.get(str(d), slice(None)) for d in temperature.dims
                        )
                    ] = r_b
        assert res is not None
        out_da = _wrap_thermo_field_da(
            temperature,
            res,
            name="tv" if to_virtual else "t",
            native_path="CTVTOT",
            history_cmd="fullpos ctvtot",
            attrs_updates={},
            keep_attrs=keep_attrs,
            constants=tc,
            coords=temperature.coords,
        )
        return wrap_pint_output(out_da, pint_ctx, "K")

    t_arr = np.asarray(temperature)
    q_arr = np.asarray(specific_humidity)
    if t_arr.shape != q_arr.shape:
        raise ValueError(
            f"specific_humidity shape {q_arr.shape} must match temperature shape {t_arr.shape}"
        )
    out_dtype = (
        np.dtype(np.float32)
        if t_arr.dtype == np.float32 and q_arr.dtype == np.float32
        else np.dtype(np.float64)
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        batch_elems = resolve_numpy_column_slab_size(
            max(1, int(t_arr.size)),
            1,
            out_dtype.itemsize,
            name="ctvtot",
            n_fields=3,
            chunks=chunks,
        )
        if batch_elems >= max(1, int(t_arr.size)):
            t_c = _ensure_c_typed(t_arr, out_dtype)
            q_c = _ensure_c_typed(q_arr, out_dtype)
            out = np.asarray(
                fn(t_c, q_c, bool(to_virtual), constants=tc), dtype=out_dtype
            )
            return wrap_pint_output(out, pint_ctx, "K")
        out = np.empty(t_arr.shape, dtype=out_dtype)
        for nd_sl, _, _ in _iter_contiguous_col_slices(t_arr.shape, batch_elems):
            t_c = _ensure_c_typed(t_arr[nd_sl], out_dtype)
            q_c = _ensure_c_typed(q_arr[nd_sl], out_dtype)
            out[nd_sl] = np.asarray(
                fn(t_c, q_c, bool(to_virtual), constants=tc), dtype=out_dtype
            )
        return wrap_pint_output(out, pint_ctx, "K")
