from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..grids import GaussianGrid, _gaussian_latitudes_ecmwf_ro, parse_grid
from ..metadata import append_history

if TYPE_CHECKING:
    import xarray as xr
from ._hybrid import _find_wind_pair_names
from ._stream_dispatch import (
    dispatch_scalar_interp,
    dispatch_wind_pair_interp,
    parse_chunks_arg,
)
from .common import build_vertical_coords
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .pressure import (
    _TargetPressureCache,
    _find_hybrid_dim,
    _flatten_hybrid_columns,
    _flatten_surface_columns,
    _get_vertical_native,
    _leading_chunk_selections,
    _output_selection,
    _resolve_hybrid_coefficients,
    _resolve_surface_pressure,
    _select_hybrid_coefficients_for_levels,
    _surface_block,
    _unflatten_output_columns,
    _validate_pressure_data_array,
    _validate_same_coords,
)

_EARTH_OMEGA = 7.2921150e-5


@dataclass(frozen=True, slots=True)
class PotentialVorticityRequest:
    """Validated PV-surface interpolation request for native FULLPOS."""

    levels: np.ndarray
    hybrid_dim: str
    ak: np.ndarray
    bk: np.ndarray
    surface_pressure: xr.DataArray
    potential_vorticity: xr.DataArray
    coriolis: xr.DataArray
    variables: tuple[str, ...] | None


def interpolate_to_potential_vorticity(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    potential_vorticity=None,
    coriolis=None,
    source_grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    specific_humidity=None,
    temperature=None,
    orography_geopotential=None,
    constants: ThermodynamicConstantsLike = None,
    keep_attrs: bool = True,
    auto_stream: bool | None = None,
):
    """Interpolate fields to iso-PV surfaces with native FULLPOS.

    This target uses the native FULLPOS ``PPLTP`` locator on either a provided
    full-level potential-vorticity field or a PV field diagnosed from
    ``u``/``v``/``t``/``q`` with native ECTRANS + FULLPOS ``GPRCP``/``GPPVO``.
    The requested variables are then interpolated with the same native
    ``PPQ``/``PPUV``/``PPT`` kernels used by the other vertical targets.
    Dataset inputs may also request derived POS variables ``"z"``/``"gh"``
    (via ``PPGEOP``) and ``"r"``/``"rh"`` (via ``GPRH`` + ``PPQ``).
    """
    tc = coerce_constants(constants)
    request = prepare_potential_vorticity_request(
        values,
        levels=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        potential_vorticity=potential_vorticity,
        coriolis=coriolis,
        source_grid=source_grid,
        ntrunc=ntrunc,
        specific_humidity=specific_humidity,
        orography_geopotential=orography_geopotential,
        constants=tc,
        keep_attrs=keep_attrs,
    )
    if is_dataset(values):
        xr_mod = import_xarray()
        from .diagnostics import (
            _compute_derived_geopotential_column_target,
            _compute_derived_rh_model_levels,
            _derived_var_names,
            _finalize_derived_rh_output,
            _resolve_derived_humidity,
            _resolve_derived_orography,
            _resolve_derived_temperature,
        )

        selected = request.variables or tuple(str(k) for k in values.data_vars)
        derived = _derived_var_names(
            values,
            selected,
            explicit_variables=(variables is not None),
            allow_surface_z_override=(orography_geopotential is not None),
        )
        source_selected = tuple(name for name in selected if name not in derived)
        tp_cache = _TargetPressureCache()
        outputs: dict[str, xr.DataArray] = {}
        used: set[str] = set()
        wind_pair = _find_wind_pair_names(source_selected, used=used)
        if wind_pair is not None:
            u_cand, v_cand = wind_pair
            u_out, v_out = _interpolate_wind_pair(
                values[u_cand],
                values[v_cand],
                request=request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                tp_cache=tp_cache,
                constants=tc,
                auto_stream=auto_stream,
            )
            outputs[u_cand] = u_out
            outputs[v_cand] = v_out
            used.update((u_cand, v_cand))

        rh_interp_cache: xr.DataArray | None = None
        for name in selected:
            if name in used:
                continue
            if name in derived:
                if name in {"z", "gh"}:
                    temp = _resolve_derived_temperature(
                        values, request.potential_vorticity, temperature=temperature, chunks=chunks
                    )
                    orog = _resolve_derived_orography(
                        values,
                        temp,
                        orography_geopotential=orography_geopotential,
                        hybrid_dim=request.hybrid_dim,
                    )
                    hum = _resolve_derived_humidity(
                        values,
                        temp,
                        specific_humidity=specific_humidity,
                        chunks=chunks,
                        required=False,
                    )
                    outputs[name] = _compute_derived_geopotential_column_target(
                        temperature=temp,
                        specific_humidity=hum,
                        surface_pressure=request.surface_pressure,
                        orography_geopotential=orog,
                        ak=request.ak,
                        bk=request.bk,
                        hybrid_dim=request.hybrid_dim,
                        target_dim="potential_vorticity",
                        target_name="potential_vorticity",
                        levels=request.levels,
                        target_pressures_fn=lambda sel, _t, ps_b, _q, _o: tp_cache.get_or_compute(
                            sel,
                            lambda: _pv_target_pressures(
                                request.potential_vorticity.isel(sel) if sel else request.potential_vorticity,
                                request=request,
                                ps_block=ps_b,
                                coriolis_block=request.coriolis.isel(sel) if sel else request.coriolis,
                            ),
                        ),
                        chunks=chunks,
                        auto_stream=auto_stream,
                        height=(name == "gh"),
                        var_name=name,
                        constants=tc,
                        keep_attrs=keep_attrs,
                    )
                else:
                    if rh_interp_cache is None:
                        _vertical_native = _get_vertical_native()

                        temp = _resolve_derived_temperature(
                            values, request.potential_vorticity, temperature=temperature, chunks=chunks
                        )
                        hum = _resolve_derived_humidity(
                            values,
                            temp,
                            specific_humidity=specific_humidity,
                            chunks=chunks,
                            required=True,
                        )
                        assert hum is not None
                        rh_ml = _compute_derived_rh_model_levels(
                            temperature=temp,
                            specific_humidity=hum,
                            surface_pressure=request.surface_pressure,
                            ak=request.ak,
                            bk=request.bk,
                            hybrid_dim=request.hybrid_dim,
                            chunks=chunks,
                            auto_stream=auto_stream,
                            constants=tc,
                            keep_attrs=keep_attrs,
                        )
                        rh_interp_cache = _apply_native_scalar_kernel(
                            rh_ml,
                            request=request,
                            chunks=chunks,
                            keep_attrs=keep_attrs,
                            kernel=_vertical_native.column_pressure_ppq,
                            tp_cache=tp_cache,
                            history_constants=tc,
                            auto_stream=auto_stream,
                            is_temp=False,
                        )
                    outputs[name] = _finalize_derived_rh_output(
                        rh_interp_cache,
                        var_name=name,
                        native_path="GPRH + PPLTP + PPINIT/PPFLEV/PPQ",
                    )
                used.add(name)
                continue
            outputs[name] = _interpolate_data_array(
                values[name],
                request=request,
                chunks=chunks,
                variable_name=name,
                keep_attrs=keep_attrs,
                tp_cache=tp_cache,
                constants=tc,
                auto_stream=auto_stream,
            )
        out = xr_mod.Dataset(outputs, attrs=dict(values.attrs) if keep_attrs else {})
        if keep_attrs:
            out.attrs = append_history(
                out.attrs,
                format_history_with_constants(
                    f"fullpos vertical_interpolate target=potential_vorticity levels={','.join(f'{x:g}' for x in request.levels)}",
                    tc,
                ),
            )
        return out
    return _interpolate_data_array(
        values,
        request=request,
        chunks=chunks,
        variable_name=str(values.name or ""),
        keep_attrs=keep_attrs,
        constants=tc,
        auto_stream=auto_stream,
    )


def prepare_potential_vorticity_request(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    potential_vorticity=None,
    coriolis=None,
    source_grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    specific_humidity=None,
    orography_geopotential=None,
    constants: ThermodynamicConstantsLike = None,
    keep_attrs: bool = True,
) -> PotentialVorticityRequest:
    """Normalize an iso-PV request before native FULLPOS interpolation."""
    tc = coerce_constants(constants)
    normalized_levels = _normalize_pv_levels(levels)
    reference, selected = _validate_pv_request(
        values,
        variables=variables,
        chunks=chunks,
        allow_surface_z_override=(orography_geopotential is not None),
    )
    hybrid_dim = _find_hybrid_dim(reference)
    assert hybrid_dim is not None
    expected_half_levels = reference.sizes[hybrid_dim] + 1
    ak, bk = _resolve_hybrid_coefficients(
        reference,
        hybrid_coefficients=hybrid_coefficients,
        dataset=values if is_dataset(values) else None,
        expected_half_levels=expected_half_levels,
    )
    ak, bk = _select_hybrid_coefficients_for_levels(
        reference,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        expected_half_levels=expected_half_levels,
    )
    if ak.size != expected_half_levels or bk.size != expected_half_levels:
        raise ValueError(
            "hybrid coefficients do not match the input hybrid dimension: "
            f"expected {expected_half_levels} half levels, got {ak.size} A and {bk.size} B values"
        )
    ps = _resolve_surface_pressure(
        reference,
        surface_pressure=surface_pressure,
        dataset=values if is_dataset(values) else None,
        vertical_dim=hybrid_dim,
    )
    corio = _resolve_coriolis(reference, hybrid_dim=hybrid_dim, coriolis=coriolis, source_grid=source_grid)
    pv = _resolve_pv_field(
        values,
        reference,
        potential_vorticity=potential_vorticity,
        chunks=chunks,
        surface_pressure=ps,
        coriolis=corio,
        hybrid_coefficients=hybrid_coefficients,
        source_grid=source_grid,
        ntrunc=ntrunc,
        specific_humidity=specific_humidity,
        constants=tc,
        keep_attrs=keep_attrs,
    )
    return PotentialVorticityRequest(
        levels=normalized_levels,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        potential_vorticity=pv,
        coriolis=corio,
        variables=selected,
    )


def _validate_pv_request(
    values,
    *,
    variables,
    chunks: dict[str, int] | None,
    allow_surface_z_override: bool = False,
) -> tuple[xr.DataArray, tuple[str, ...] | None]:
    """Validate xarray inputs before PV target lookup."""
    if is_dataset(values):
        from .diagnostics import _split_dataset_variables

        reference, selected, _derived = _split_dataset_variables(
            values,
            variables=variables,
            chunks=chunks,
            allow_surface_z_override=allow_surface_z_override,
        )
    elif is_dataarray(values):
        _validate_pressure_data_array(values, chunks=chunks)
        selected = None
        reference = values
    else:
        raise TypeError("potential-vorticity interpolation currently requires xarray DataArray or Dataset input")
    return reference, selected


def _resolve_pv_field(
    values,
    reference: xr.DataArray,
    *,
    potential_vorticity,
    chunks: dict[str, int] | None,
    surface_pressure: xr.DataArray,
    coriolis: xr.DataArray,
    hybrid_coefficients,
    source_grid: str | GaussianGrid | None,
    ntrunc: int | None,
    specific_humidity,
    constants: Any = None,
    keep_attrs: bool,
) -> xr.DataArray:
    """Resolve the PV field used by native FULLPOS iso-PV interpolation."""
    if potential_vorticity is None:
        if is_dataset(values):
            for name in ("potential_vorticity", "pv"):
                if name in values:
                    potential_vorticity = values[name]
                    break
        elif is_dataarray(values) and str(values.name or "").lower() in {"potential_vorticity", "pv"}:
            potential_vorticity = values
    if potential_vorticity is None:
        potential_vorticity = _diagnose_pv_from_dataset(
            values,
            reference=reference,
            surface_pressure=surface_pressure,
            coriolis=coriolis,
            chunks=chunks,
            hybrid_coefficients=hybrid_coefficients,
            source_grid=source_grid,
            ntrunc=ntrunc,
            specific_humidity=specific_humidity,
            constants=constants,
            keep_attrs=keep_attrs,
        )
    if potential_vorticity is None:
        raise ValueError(
            "potential_vorticity is required to locate iso-PV surfaces; pass potential_vorticity=... "
            "provide a Dataset containing a 'pv' or 'potential_vorticity' variable, or provide a Dataset "
            "with native diagnostic inputs 'u', 'v', 't'/'temperature', and 'q'/'specific_humidity'"
        )
    if not is_dataarray(potential_vorticity):
        raise TypeError("potential_vorticity must be an xarray.DataArray")
    _validate_pressure_data_array(potential_vorticity, chunks=chunks, variable_name="potential_vorticity")
    if potential_vorticity.dims != reference.dims or potential_vorticity.shape != reference.shape:
        raise ValueError("potential_vorticity must have the same dimensions and shape as the interpolated fields")
    _validate_same_coords(reference, potential_vorticity)
    return potential_vorticity


def _diagnose_pv_from_dataset(
    values,
    *,
    reference: xr.DataArray,
    surface_pressure: xr.DataArray,
    coriolis: xr.DataArray,
    chunks: dict[str, int] | None,
    hybrid_coefficients,
    source_grid: str | GaussianGrid | None,
    ntrunc: int | None,
    specific_humidity,
    constants: Any = None,
    keep_attrs: bool,
) -> xr.DataArray | None:
    """Diagnose PV from Dataset inputs when an explicit PV field is absent."""
    if not is_dataset(values):
        return None
    u = _find_dataset_field(values, ("u", "U", "ua", "eastward_wind", "u_component_of_wind"))
    v = _find_dataset_field(values, ("v", "V", "va", "northward_wind", "v_component_of_wind"))
    temperature = _find_dataset_field(values, ("t", "T", "ta", "temperature", "air_temperature"))
    humidity = specific_humidity if specific_humidity is not None else _find_dataset_field(values, ("q", "Q", "hus", "specific_humidity"))
    if u is None or v is None or temperature is None or humidity is None:
        return None
    for name, obj in {"u": u, "v": v, "temperature": temperature}.items():
        if obj.dims != reference.dims or obj.shape != reference.shape:
            raise ValueError(f"automatic PV diagnostic field {name!r} must match the interpolated field dimensions and shape")
        _validate_same_coords(reference, obj)
    if not is_dataarray(humidity):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    if humidity.dims != reference.dims or humidity.shape != reference.shape:
        raise ValueError("automatic PV diagnostic field 'specific_humidity' must match the interpolated field dimensions and shape")
    _validate_same_coords(reference, humidity)
    temperature = _with_reference_attrs_for_diagnostic(temperature, reference)

    from .diagnostics import diagnose_potential_vorticity

    vdim = _find_hybrid_dim(reference)
    _, pv_chunks = parse_chunks_arg(chunks, vdim)
    diagnostic = diagnose_potential_vorticity(
        u=u,
        v=v,
        temperature=temperature,
        surface_pressure=surface_pressure,
        coriolis=coriolis,
        specific_humidity=humidity,
        source_grid=source_grid,
        ntrunc=ntrunc,
        chunks=pv_chunks,
        hybrid_coefficients=hybrid_coefficients,
        constants=constants,
        keep_attrs=keep_attrs,
    )
    return diagnostic.potential_vorticity


def _with_reference_attrs_for_diagnostic(temperature: xr.DataArray, reference: xr.DataArray) -> xr.DataArray:
    """Copy selected GRIB metadata onto a diagnostic field for native use."""
    missing = [
        name
        for name in ("GRIB_pv", "GRIB_gridType", "GRIB_N", "GRIB_numberOfPoints", "GRIB_pl")
        if name in reference.attrs and name not in temperature.attrs
    ]
    if not missing:
        return temperature
    out = temperature.copy(deep=False)
    attrs = dict(temperature.attrs)
    for name in missing:
        attrs[name] = reference.attrs[name]
    out.attrs = attrs
    return out


def _find_dataset_field(ds: xr.Dataset, names: tuple[str, ...]) -> xr.DataArray | None:
    """Find a dataset variable by name, GRIB short name, or standard name."""
    normalized = {name.lower() for name in names}
    for name in names:
        if name in ds:
            return ds[name]
    for var_name, obj in ds.data_vars.items():
        candidates = {
            str(var_name).lower(),
            str(obj.name or "").lower(),
            str(obj.attrs.get("GRIB_shortName", "")).lower(),
            str(obj.attrs.get("standard_name", "")).lower(),
        }
        if candidates & normalized:
            return obj
    return None


def _resolve_coriolis(
    reference: xr.DataArray,
    *,
    hybrid_dim: str,
    coriolis,
    source_grid: str | GaussianGrid | None = None,
) -> xr.DataArray:
    """Resolve the Coriolis field required by native PV interpolation."""
    if coriolis is None:
        coriolis = _infer_coriolis_from_coords(reference)
        if coriolis is None and source_grid is not None:
            coriolis = _infer_coriolis_from_grid(reference, hybrid_dim=hybrid_dim, source_grid=source_grid)
        if coriolis is None:
            raise ValueError(
                "coriolis is required when it cannot be inferred from latitude coordinates; "
                "pass coriolis=..., source_grid=..., or provide lat/latitude coordinates"
            )
    if not is_dataarray(coriolis):
        raise TypeError("coriolis must be an xarray.DataArray")
    if hybrid_dim in coriolis.dims:
        raise ValueError("coriolis must not include the hybrid dimension")
    base = reference.isel({hybrid_dim: 0}, drop=True)
    try:
        aligned = coriolis.broadcast_like(base)
    except Exception as exc:
        raise ValueError("coriolis dimensions must be broadcastable to the input horizontal grid") from exc
    return aligned


def _infer_coriolis_from_coords(reference: xr.DataArray) -> xr.DataArray | None:
    """Infer a Coriolis field from latitude coordinates when possible."""
    lat = None
    for name in ("latitude", "lat"):
        if name in reference.coords:
            lat = reference.coords[name]
            break
    if lat is None:
        return None
    xr = import_xarray()
    values = 2.0 * _EARTH_OMEGA * np.sin(np.deg2rad(np.asarray(lat.values, dtype=np.float64)))
    return xr.DataArray(values, dims=lat.dims, coords=lat.coords, name="coriolis")


def _infer_coriolis_from_grid(
    reference: xr.DataArray,
    *,
    hybrid_dim: str,
    source_grid: str | GaussianGrid,
) -> xr.DataArray | None:
    """Infer a Coriolis field from the declared Gaussian grid."""
    grid = source_grid if isinstance(source_grid, GaussianGrid) else parse_grid(str(source_grid))
    if not isinstance(grid, GaussianGrid):
        return None
    xr = import_xarray()
    lats = _gaussian_latitudes_ecmwf_ro(grid.nlat)
    base = reference.isel({hybrid_dim: 0}, drop=True)
    if grid.is_reduced:
        assert grid.pl is not None
        for dim in base.dims:
            if base.sizes[dim] == grid.size:
                lat_values = np.repeat(lats, np.asarray(grid.pl, dtype=np.int64))
                coords = {dim: base.coords[dim]} if dim in base.coords else None
                return xr.DataArray(
                    2.0 * _EARTH_OMEGA * np.sin(np.deg2rad(lat_values)),
                    dims=(dim,),
                    coords=coords,
                    name="coriolis",
                )
        return None
    lat_dim: str | None = None
    for candidate in ("latitude", "lat"):
        if candidate in base.dims and base.sizes[candidate] == grid.nlat:
            lat_dim = candidate
            break
    if lat_dim is None:
        for dim in base.dims:
            if base.sizes[dim] == grid.nlat:
                lat_dim = str(dim)
                break
    if lat_dim is None:
        return None
    coords = {lat_dim: base.coords[lat_dim]} if lat_dim in base.coords else None
    return xr.DataArray(
        2.0 * _EARTH_OMEGA * np.sin(np.deg2rad(lats)),
        dims=(lat_dim,),
        coords=coords,
        name="coriolis",
    )


def _normalize_pv_levels(levels) -> np.ndarray:
    """Normalize positive PV targets before native dispatch."""
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("potential-vorticity interpolation requires at least one target level")
    if not np.isfinite(arr).all():
        raise ValueError("potential-vorticity levels must be finite")
    if np.any(arr <= 0.0):
        raise ValueError("potential-vorticity levels must be positive")
    return arr


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: PotentialVorticityRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Dispatch a scalar field to the native iso-PV pressure kernel."""
    _vertical_native = _get_vertical_native()

    is_temp = str(variable_name or "").lower() in {"t", "temperature", "ta"}
    kernel = _vertical_native.column_pressure_ppt if is_temp else _vertical_native.column_pressure_ppq
    return _apply_native_scalar_kernel(
        obj,
        request=request,
        chunks=chunks,
        keep_attrs=keep_attrs,
        kernel=kernel,
        tp_cache=tp_cache,
        native_constants=constants if is_temp else None,
        history_constants=constants,
        auto_stream=auto_stream,
        is_temp=is_temp,
    )


def _interpolate_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    request: PotentialVorticityRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native iso-PV PPUV kernel."""
    _vertical_native = _get_vertical_native()

    if u.dims != v.dims or u.shape != v.shape:
        raise ValueError("u and v variables must have matching dimensions and shapes for FULLPOS PPUV")
    _validate_same_coords(u, v)
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("potential_vorticity" if dim == hybrid_dim else str(dim) for dim in u.dims)

    def _get_tp(sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray) -> np.ndarray:
        def _compute_tp(s=sel, psb=ps_b, psf=ps_f):
            pv_block = request.potential_vorticity.isel(s) if s else request.potential_vorticity
            corio_block = request.coriolis.isel(s) if s else request.coriolis
            return _pv_target_pressures(
                pv_block, request=request, ps_block=psb, coriolis_block=corio_block, ps_flat=psf
            )

        return tp_cache.get_or_compute(sel, _compute_tp) if tp_cache is not None else _compute_tp()

    u_values, v_values = dispatch_wind_pair_interp(
        u,
        v,
        hybrid_dim=hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        nout=request.levels.size,
        monolithic_fn=lambda u_b, v_b, ps_b, sel, ps_f, dt: _vertical_native.column_pressure_ppuv(
            _flatten_hybrid_columns(u_b, hybrid_dim, dtype=dt),
            _flatten_hybrid_columns(v_b, hybrid_dim, dtype=dt),
            request.ak,
            request.bk,
            ps_f,
            _get_tp(sel, ps_b, ps_f),
        ),
        target_pressures_fn=_get_tp,
        chunks=chunks,
        auto_stream=auto_stream,
        extra_arrays=(request.potential_vorticity,),
        operator_name="pv_ppuv",
    )
    return (
        _wrap_pv_output(u, u_values, out_dims, request.levels, keep_attrs=keep_attrs, constants=constants),
        _wrap_pv_output(v, v_values, out_dims, request.levels, keep_attrs=keep_attrs, constants=constants),
    )


def _apply_native_scalar_kernel(
    obj: xr.DataArray,
    *,
    request: PotentialVorticityRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel,
    tp_cache: _TargetPressureCache | None = None,
    native_constants: Any = None,
    history_constants: Any = None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Apply a native scalar iso-PV kernel block-by-block or via vertical streaming."""
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("potential_vorticity" if dim == hybrid_dim else str(dim) for dim in obj.dims)
    eff_temp = is_temp if is_temp is not None else (
        native_constants is not None or kernel is _get_vertical_native().column_pressure_ppt
    )
    mode = "ppt" if eff_temp else "ppq"

    def _get_tp(sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray) -> np.ndarray:
        def _compute_tp(s=sel, psb=ps_b, psf=ps_f):
            pv_block = request.potential_vorticity.isel(s) if s else request.potential_vorticity
            corio_block = request.coriolis.isel(s) if s else request.coriolis
            return _pv_target_pressures(
                pv_block, request=request, ps_block=psb, coriolis_block=corio_block, ps_flat=psf
            )

        return tp_cache.get_or_compute(sel, _compute_tp) if tp_cache is not None else _compute_tp()

    def _mono(block, ps_b, sel, ps_f, dt):
        tp = _get_tp(sel, ps_b, ps_f)
        flat = _flatten_hybrid_columns(block, hybrid_dim, dtype=dt)
        if native_constants is not None:
            return kernel(flat, request.ak, request.bk, ps_f, tp, constants=native_constants)
        return kernel(flat, request.ak, request.bk, ps_f, tp)

    out_values = dispatch_scalar_interp(
        obj,
        hybrid_dim=hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        nout=request.levels.size,
        mode=mode,
        monolithic_fn=_mono,
        target_pressures_fn=_get_tp,
        chunks=chunks,
        auto_stream=auto_stream,
        constants=history_constants if history_constants is not None else native_constants,
        extra_arrays=(request.potential_vorticity,),
        operator_name=f"pv_{mode}",
    )
    return _wrap_pv_output(
        obj,
        out_values,
        out_dims,
        request.levels,
        keep_attrs=keep_attrs,
        constants=history_constants,
    )


def _pv_target_pressures(
    pv: xr.DataArray,
    *,
    request: PotentialVorticityRequest,
    ps_block: xr.DataArray,
    coriolis_block: xr.DataArray,
    ps_flat: np.ndarray | None = None,
) -> np.ndarray:
    """Compute native target pressures for iso-PV surfaces."""
    _vertical_native = _get_vertical_native()

    return _vertical_native.potential_vorticity_pressures(
        _flatten_hybrid_columns(pv, request.hybrid_dim),
        request.ak,
        request.bk,
        ps_flat if ps_flat is not None else _flatten_surface_columns(ps_block),
        _flatten_surface_columns(coriolis_block),
        request.levels,
    )


def _wrap_pv_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    levels: np.ndarray,
    *,
    keep_attrs: bool,
    constants: Any = None,
) -> xr.DataArray:
    """Attach Python-side metadata after native PV interpolation."""
    coords = build_vertical_coords(template, dims, "potential_vorticity", levels)
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_target"] = "potential_vorticity"
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "PPLTP + PPINIT/PPFLEV/PPQ-PPUV-PPT"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos vertical_interpolate target=potential_vorticity levels={','.join(f'{x:g}' for x in levels)}",
                constants,
            ),
        )
    xr = import_xarray()
    return xr.DataArray(values, dims=dims, coords=coords, attrs=attrs, name=template.name)
