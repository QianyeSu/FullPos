from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import append_history

if TYPE_CHECKING:
    import xarray as xr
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
    _is_temperature_name,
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


@dataclass(frozen=True, slots=True)
class PotentialTemperatureRequest:
    """Validated hybrid-to-potential-temperature request for native FULLPOS."""

    levels: np.ndarray
    hybrid_dim: str
    ak: np.ndarray
    bk: np.ndarray
    surface_pressure: xr.DataArray
    temperature: xr.DataArray
    variables: tuple[str, ...] | None
    specific_humidity: xr.DataArray | None = None


def interpolate_to_potential_temperature(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    temperature=None,
    specific_humidity=None,
    orography_geopotential=None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Interpolate fields to potential-temperature surfaces with FULLPOS.

    The target pressure of each theta surface is computed by native
    OpenIFS/FULLPOS ``GPTET`` and ``PPLTETA`` (using moist-air ``GPRCP``
    ``kappa = R/Cp`` when specific humidity is provided or present on a
    Dataset, and dry-air ``YOMCST::RKAPPA`` otherwise). The resulting
    per-column pressures are then used by the native ``PPQ``/``PPUV``/``PPT``
    PP-chain kernels. Dataset inputs may also request derived POS variables
    ``"z"``/``"gh"`` (via ``PPGEOP``) and ``"r"``/``"rh"`` (via ``GPRH`` + ``PPQ``).
    """
    tc = coerce_constants(constants)
    request = prepare_potential_temperature_request(
        values,
        levels=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
        specific_humidity=specific_humidity,
        orography_geopotential=orography_geopotential,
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
        if "u" in source_selected and "v" in source_selected:
            u_out, v_out = _interpolate_wind_pair(
                values["u"],
                values["v"],
                request=request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                tp_cache=tp_cache,
                constants=tc,
            )
            outputs["u"] = u_out
            outputs["v"] = v_out
            used.update(("u", "v"))

        rh_interp_cache: xr.DataArray | None = None
        for name in selected:
            if name in used:
                continue
            if name in derived:
                if name in {"z", "gh"}:
                    orog = _resolve_derived_orography(
                        values,
                        request.temperature,
                        orography_geopotential=orography_geopotential,
                        hybrid_dim=request.hybrid_dim,
                    )
                    outputs[name] = _compute_derived_geopotential_column_target(
                        temperature=request.temperature,
                        specific_humidity=request.specific_humidity,
                        surface_pressure=request.surface_pressure,
                        orography_geopotential=orog,
                        ak=request.ak,
                        bk=request.bk,
                        hybrid_dim=request.hybrid_dim,
                        target_dim="potential_temperature",
                        target_name="potential_temperature",
                        levels=request.levels,
                        target_pressures_fn=lambda sel, t_b, ps_b, q_b, _o: tp_cache.get_or_compute(
                            sel,
                            lambda: _theta_target_pressures(
                                t_b, request=request, ps_block=ps_b, q_block=q_b, constants=tc
                            ),
                        ),
                        chunks=chunks,
                        height=(name == "gh"),
                        var_name=name,
                        keep_attrs=keep_attrs,
                        constants=tc,
                    )
                else:
                    if rh_interp_cache is None:
                        _vertical_native = _get_vertical_native()

                        hum = _resolve_derived_humidity(
                            values,
                            request.temperature,
                            specific_humidity=request.specific_humidity,
                            chunks=chunks,
                            required=True,
                        )
                        assert hum is not None
                        rh_ml = _compute_derived_rh_model_levels(
                            temperature=request.temperature,
                            specific_humidity=hum,
                            surface_pressure=request.surface_pressure,
                            ak=request.ak,
                            bk=request.bk,
                            hybrid_dim=request.hybrid_dim,
                            chunks=chunks,
                            keep_attrs=keep_attrs,
                            constants=tc,
                        )
                        rh_interp_cache = _apply_native_scalar_kernel(
                            rh_ml,
                            request=request,
                            chunks=chunks,
                            keep_attrs=keep_attrs,
                            kernel=_vertical_native.column_pressure_ppq,
                            tp_cache=tp_cache,
                            constants=None,
                            history_constants=tc,
                        )
                    outputs[name] = _finalize_derived_rh_output(
                        rh_interp_cache,
                        var_name=name,
                        native_path="GPRH + PPLTETA + PPINIT/PPFLEV/PPQ",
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
            )
        out = xr_mod.Dataset(outputs, attrs=dict(values.attrs) if keep_attrs else {})
        if keep_attrs:
            out.attrs = append_history(
                out.attrs,
                format_history_with_constants(
                    f"fullpos vertical_interpolate target=potential_temperature levels={','.join(f'{x:g}' for x in request.levels)}",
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
    )


def prepare_potential_temperature_request(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    temperature=None,
    specific_humidity=None,
    orography_geopotential=None,
) -> PotentialTemperatureRequest:
    """Normalize a potential-temperature request before native FULLPOS."""
    normalized_levels = _normalize_theta_levels(levels)
    reference, selected = _validate_theta_request(
        values,
        variables=variables,
        chunks=chunks,
        allow_surface_z_override=(orography_geopotential is not None),
    )
    hybrid_dim = _find_hybrid_dim(reference)
    assert hybrid_dim is not None
    ak, bk = _resolve_hybrid_coefficients(reference, hybrid_coefficients=hybrid_coefficients)
    expected_half_levels = reference.sizes[hybrid_dim] + 1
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
    ps = _resolve_surface_pressure(reference, surface_pressure=surface_pressure)
    temp = _resolve_temperature(values, reference, temperature=temperature, chunks=chunks)
    humidity = _resolve_specific_humidity(
        values,
        reference,
        specific_humidity=specific_humidity,
        chunks=chunks,
    )
    return PotentialTemperatureRequest(
        levels=normalized_levels,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        temperature=temp,
        variables=selected,
        specific_humidity=humidity,
    )


def _validate_theta_request(
    values,
    *,
    variables,
    chunks: dict[str, int] | None,
    allow_surface_z_override: bool = False,
) -> tuple[xr.DataArray, tuple[str, ...] | None]:
    """Validate xarray inputs before theta-surface lookup."""
    if is_dataset(values):
        from .diagnostics import _split_dataset_variables

        reference, selected, _derived = _split_dataset_variables(
            values,
            variables=variables,
            chunks=chunks,
            allow_surface_z_override=allow_surface_z_override,
        )
        return reference, selected
    if is_dataarray(values):
        _validate_pressure_data_array(values, chunks=chunks)
        return values, None
    raise TypeError("potential-temperature interpolation currently requires xarray DataArray or Dataset input")


def _resolve_temperature(
    values,
    reference: xr.DataArray,
    *,
    temperature,
    chunks: dict[str, int] | None,
) -> xr.DataArray:
    """Resolve the temperature field required by native theta surfaces."""
    if temperature is None:
        if is_dataset(values) and "t" in values:
            temperature = values["t"]
        elif is_dataarray(values) and _is_temperature_name(str(values.name or ""), values):
            temperature = values
        else:
            raise ValueError(
                "temperature is required to locate potential-temperature surfaces; "
                "pass temperature=... or provide a Dataset containing variable 't'"
            )
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")
    _validate_pressure_data_array(temperature, chunks=chunks, variable_name="temperature")
    if temperature.dims != reference.dims or temperature.shape != reference.shape:
        raise ValueError("temperature must have the same dimensions and shape as the interpolated fields")
    _validate_same_coords(reference, temperature)
    return temperature


def _resolve_specific_humidity(
    values,
    reference: xr.DataArray,
    *,
    specific_humidity,
    chunks: dict[str, int] | None,
) -> xr.DataArray | None:
    """Resolve optional specific humidity for CY49R1 moist-air GPTET/PPLTETA."""
    if specific_humidity is None:
        if is_dataset(values) and "q" in values:
            candidate = values["q"]
            if candidate.dims == reference.dims and candidate.shape == reference.shape:
                specific_humidity = candidate
        if specific_humidity is None:
            return None
    if not is_dataarray(specific_humidity):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    _validate_pressure_data_array(specific_humidity, chunks=chunks, variable_name="specific_humidity")
    if specific_humidity.dims != reference.dims or specific_humidity.shape != reference.shape:
        raise ValueError("specific_humidity must have the same dimensions and shape as the interpolated fields")
    _validate_same_coords(reference, specific_humidity)
    return specific_humidity


def _normalize_theta_levels(levels) -> np.ndarray:
    """Normalize positive theta targets before native dispatch."""
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("potential-temperature interpolation requires at least one target theta level")
    if not np.isfinite(arr).all():
        raise ValueError("potential-temperature levels must be finite")
    if np.any(arr <= 0.0):
        raise ValueError("potential-temperature levels must be positive")
    return arr


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: PotentialTemperatureRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
) -> xr.DataArray:
    """Dispatch a scalar field to the native theta pressure kernel."""
    _vertical_native = _get_vertical_native()

    is_temp = _is_temperature_name(variable_name, obj)
    kernel = _vertical_native.column_pressure_ppt if is_temp else _vertical_native.column_pressure_ppq
    return _apply_native_scalar_kernel(
        obj,
        request=request,
        chunks=chunks,
        keep_attrs=keep_attrs,
        kernel=kernel,
        tp_cache=tp_cache,
        constants=constants if is_temp else None,
        history_constants=constants,
    )


def _interpolate_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    request: PotentialTemperatureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native theta PPUV kernel."""
    _vertical_native = _get_vertical_native()

    if u.dims != v.dims or u.shape != v.shape:
        raise ValueError("u and v variables must have matching dimensions and shapes for FULLPOS PPUV")
    _validate_same_coords(u, v)
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("potential_temperature" if dim == hybrid_dim else str(dim) for dim in u.dims)
    out_shape = tuple(request.levels.size if dim == hybrid_dim else u.sizes[dim] for dim in u.dims)
    selections = list(_leading_chunk_selections(u, hybrid_dim=hybrid_dim, chunks=chunks))
    single_chunk = len(selections) == 1
    u_values = None if single_chunk else np.empty(out_shape, dtype=np.float64)
    v_values = None if single_chunk else np.empty(out_shape, dtype=np.float64)
    moist = request.specific_humidity is not None
    for selection in selections:
        u_block = u.isel(selection) if selection else u
        v_block = v.isel(selection) if selection else v
        ps_block = _surface_block(request.surface_pressure, selection)
        ps_flat = _flatten_surface_columns(ps_block)

        def _compute_tp(sel=selection, psb=ps_block, psf=ps_flat):
            temp_block = request.temperature.isel(sel) if sel else request.temperature
            q_block = (
                request.specific_humidity.isel(sel)
                if (request.specific_humidity is not None and sel)
                else request.specific_humidity
            )
            return _theta_target_pressures(
                temp_block, request=request, ps_block=psb, q_block=q_block, ps_flat=psf, constants=constants
            )

        target_pressures = (
            tp_cache.get_or_compute(selection, _compute_tp) if tp_cache is not None else _compute_tp()
        )
        u_native, v_native = _vertical_native.column_pressure_ppuv(
            _flatten_hybrid_columns(u_block, hybrid_dim),
            _flatten_hybrid_columns(v_block, hybrid_dim),
            request.ak,
            request.bk,
            ps_flat,
            target_pressures,
        )
        u_unflat = _unflatten_output_columns(u_native, u_block, hybrid_dim, request.levels.size)
        v_unflat = _unflatten_output_columns(v_native, v_block, hybrid_dim, request.levels.size)
        if single_chunk:
            u_values = u_unflat
            v_values = v_unflat
        else:
            assert u_values is not None and v_values is not None
            target = _output_selection(selection, u, hybrid_dim=hybrid_dim, nlevels=request.levels.size)
            u_values[target] = u_unflat
            v_values[target] = v_unflat
    assert u_values is not None and v_values is not None
    return (
        _wrap_theta_output(u, u_values, out_dims, request.levels, keep_attrs=keep_attrs, moist=moist, constants=constants),
        _wrap_theta_output(v, v_values, out_dims, request.levels, keep_attrs=keep_attrs, moist=moist, constants=constants),
    )


def _apply_native_scalar_kernel(
    obj: xr.DataArray,
    *,
    request: PotentialTemperatureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
    history_constants=None,
) -> xr.DataArray:
    """Apply a native scalar theta kernel block-by-block."""
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("potential_temperature" if dim == hybrid_dim else str(dim) for dim in obj.dims)
    out_shape = tuple(request.levels.size if dim == hybrid_dim else obj.sizes[dim] for dim in obj.dims)
    selections = list(_leading_chunk_selections(obj, hybrid_dim=hybrid_dim, chunks=chunks))
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=np.float64)
    moist = request.specific_humidity is not None
    tp_const = history_constants if history_constants is not None else constants
    for selection in selections:
        block = obj.isel(selection) if selection else obj
        ps_block = _surface_block(request.surface_pressure, selection)
        ps_flat = _flatten_surface_columns(ps_block)

        def _compute_tp(sel=selection, psb=ps_block, psf=ps_flat):
            temp_block = request.temperature.isel(sel) if sel else request.temperature
            q_block = (
                request.specific_humidity.isel(sel)
                if (request.specific_humidity is not None and sel)
                else request.specific_humidity
            )
            return _theta_target_pressures(
                temp_block, request=request, ps_block=psb, q_block=q_block, ps_flat=psf, constants=tp_const
            )

        target_pressures = (
            tp_cache.get_or_compute(selection, _compute_tp) if tp_cache is not None else _compute_tp()
        )
        if constants is not None:
            native = kernel(
                _flatten_hybrid_columns(block, hybrid_dim),
                request.ak,
                request.bk,
                ps_flat,
                target_pressures,
                constants=constants,
            )
        else:
            native = kernel(
                _flatten_hybrid_columns(block, hybrid_dim),
                request.ak,
                request.bk,
                ps_flat,
                target_pressures,
            )
        unflat = _unflatten_output_columns(native, block, hybrid_dim, request.levels.size)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            target = _output_selection(selection, obj, hybrid_dim=hybrid_dim, nlevels=request.levels.size)
            out_values[target] = unflat
    assert out_values is not None
    return _wrap_theta_output(
        obj, out_values, out_dims, request.levels, keep_attrs=keep_attrs, moist=moist, constants=tp_const
    )


def _theta_target_pressures(
    temperature: xr.DataArray,
    *,
    request: PotentialTemperatureRequest,
    ps_block: xr.DataArray,
    q_block: xr.DataArray | None = None,
    ps_flat: np.ndarray | None = None,
    constants=None,
) -> np.ndarray:
    """Compute native target pressures for theta surfaces."""
    _vertical_native = _get_vertical_native()

    temp_flat = _flatten_hybrid_columns(temperature, request.hybrid_dim)
    ps_arr = ps_flat if ps_flat is not None else _flatten_surface_columns(ps_block)
    if q_block is not None:
        q_flat = _flatten_hybrid_columns(q_block, request.hybrid_dim)
        return _vertical_native.theta_pressures(
            temp_flat,
            request.ak,
            request.bk,
            ps_arr,
            request.levels,
            q_flat,
            constants=constants,
        )
    return _vertical_native.theta_pressures(
        temp_flat,
        request.ak,
        request.bk,
        ps_arr,
        request.levels,
        constants=constants,
    )


def _temperature_target_pressures(
    temperature: xr.DataArray,
    *,
    request: PotentialTemperatureRequest,
    ps_block: xr.DataArray,
    constants=None,
) -> np.ndarray:
    """Compute native target pressures for temperature surfaces."""
    _vertical_native = _get_vertical_native()

    return _vertical_native.temperature_pressures(
        _flatten_hybrid_columns(temperature, request.hybrid_dim),
        request.ak,
        request.bk,
        _flatten_surface_columns(ps_block),
        request.levels,
        constants=constants,
    )


def _wrap_theta_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    levels: np.ndarray,
    *,
    keep_attrs: bool,
    moist: bool = False,
    constants=None,
) -> xr.DataArray:
    """Attach Python-side metadata after native theta interpolation."""
    coords = build_vertical_coords(template, dims, "potential_temperature", levels)
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_target"] = "potential_temperature"
    attrs["vertical_backend"] = "FULLPOS"
    attrs["potential_temperature_units"] = "K"
    attrs["vertical_native_path"] = (
        "GPRCP/GPTET/PPLTETA + PPINIT/PPFLEV/PPQ-PPUV-PPT"
        if moist
        else "GPTET/PPLTETA + PPINIT/PPFLEV/PPQ-PPUV-PPT"
    )
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos vertical_interpolate target=potential_temperature levels={','.join(f'{x:g}' for x in levels)}",
                constants,
            ),
        )
    xr = import_xarray()
    return xr.DataArray(values, dims=dims, coords=coords, attrs=attrs, name=template.name)
