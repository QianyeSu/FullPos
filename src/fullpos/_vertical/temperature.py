from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._xarray_compat import import_xarray, is_dataset
from ..metadata import append_history

if TYPE_CHECKING:
    import xarray as xr
from .common import build_vertical_coords
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .potential_temperature import (
    PotentialTemperatureRequest,
    _resolve_temperature,
    _validate_theta_request,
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
    _validate_same_coords,
)


TemperatureRequest = PotentialTemperatureRequest


def interpolate_to_temperature(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    temperature=None,
    orography_geopotential=None,
    specific_humidity=None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Interpolate fields to temperature surfaces with native FULLPOS code.

    Python only prepares xarray inputs and target pressures; the actual
    interpolation is performed by the native FULLPOS kernels. Dataset inputs
    may also request derived POS variables ``"z"``/``"gh"`` (via ``PPGEOP``)
    and ``"r"``/``"rh"`` (via ``GPRH`` + ``PPQ``).
    """
    tc = coerce_constants(constants)
    request = prepare_temperature_request(
        values,
        levels=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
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
                    hum = _resolve_derived_humidity(
                        values,
                        request.temperature,
                        specific_humidity=specific_humidity,
                        chunks=chunks,
                        required=False,
                    )
                    outputs[name] = _compute_derived_geopotential_column_target(
                        temperature=request.temperature,
                        specific_humidity=hum,
                        surface_pressure=request.surface_pressure,
                        orography_geopotential=orog,
                        ak=request.ak,
                        bk=request.bk,
                        hybrid_dim=request.hybrid_dim,
                        target_dim="temperature",
                        target_name="temperature",
                        levels=request.levels,
                        target_pressures_fn=lambda sel, t_b, ps_b, _q, _o: tp_cache.get_or_compute(
                            sel,
                            lambda: _temperature_target_pressures(
                                t_b, request=request, ps_block=ps_b, constants=tc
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
                            specific_humidity=specific_humidity,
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
                        native_path="GPRH + PPLTW/FPPS + PPINIT/PPFLEV/PPQ",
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
                    f"fullpos vertical_interpolate target=temperature levels={','.join(f'{x:g}' for x in request.levels)}",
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


def prepare_temperature_request(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    temperature=None,
    orography_geopotential=None,
) -> TemperatureRequest:
    """Validate and normalize a temperature-surface request for native FULLPOS.

    The returned request is Python-side metadata that feeds the native
    FULLPOS pressure lookup and interpolation kernels.
    """
    normalized_levels = _normalize_temperature_levels(levels)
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
    return TemperatureRequest(
        levels=normalized_levels,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        temperature=temp,
        variables=selected,
    )


def _normalize_temperature_levels(levels) -> np.ndarray:
    """Normalize temperature targets before they are handed to native FULLPOS."""
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("temperature interpolation requires at least one target temperature level")
    if not np.isfinite(arr).all():
        raise ValueError("temperature levels must be finite")
    if np.any(arr <= 0.0):
        raise ValueError("temperature levels must be positive")
    return arr


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: TemperatureRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
) -> xr.DataArray:
    """Run the native scalar pressure kernel for one temperature target field."""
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
    request: TemperatureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Run the native PPUV kernel for one wind pair on temperature surfaces."""
    _vertical_native = _get_vertical_native()

    if u.dims != v.dims or u.shape != v.shape:
        raise ValueError("u and v variables must have matching dimensions and shapes for FULLPOS PPUV")
    _validate_same_coords(u, v)
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("temperature" if dim == hybrid_dim else str(dim) for dim in u.dims)
    out_shape = tuple(request.levels.size if dim == hybrid_dim else u.sizes[dim] for dim in u.dims)
    selections = list(_leading_chunk_selections(u, hybrid_dim=hybrid_dim, chunks=chunks))
    single_chunk = len(selections) == 1
    u_values = None if single_chunk else np.empty(out_shape, dtype=np.float64)
    v_values = None if single_chunk else np.empty(out_shape, dtype=np.float64)
    for selection in selections:
        u_block = u.isel(selection) if selection else u
        v_block = v.isel(selection) if selection else v
        ps_block = _surface_block(request.surface_pressure, selection)
        ps_flat = _flatten_surface_columns(ps_block)

        def _compute_tp(sel=selection, psb=ps_block, psf=ps_flat):
            temp_block = request.temperature.isel(sel) if sel else request.temperature
            return _temperature_target_pressures(
                temp_block, request=request, ps_block=psb, ps_flat=psf, constants=constants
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
        _wrap_temperature_output(u, u_values, out_dims, request.levels, keep_attrs=keep_attrs, constants=constants),
        _wrap_temperature_output(v, v_values, out_dims, request.levels, keep_attrs=keep_attrs, constants=constants),
    )


def _apply_native_scalar_kernel(
    obj: xr.DataArray,
    *,
    request: TemperatureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
    history_constants=None,
) -> xr.DataArray:
    """Apply a native scalar pressure kernel block-by-block along leading dims."""
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("temperature" if dim == hybrid_dim else str(dim) for dim in obj.dims)
    out_shape = tuple(request.levels.size if dim == hybrid_dim else obj.sizes[dim] for dim in obj.dims)
    selections = list(_leading_chunk_selections(obj, hybrid_dim=hybrid_dim, chunks=chunks))
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=np.float64)
    tp_const = history_constants if history_constants is not None else constants
    for selection in selections:
        block = obj.isel(selection) if selection else obj
        ps_block = _surface_block(request.surface_pressure, selection)
        ps_flat = _flatten_surface_columns(ps_block)

        def _compute_tp(sel=selection, psb=ps_block, psf=ps_flat):
            temp_block = request.temperature.isel(sel) if sel else request.temperature
            return _temperature_target_pressures(
                temp_block, request=request, ps_block=psb, ps_flat=psf, constants=tp_const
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
    return _wrap_temperature_output(
        obj, out_values, out_dims, request.levels, keep_attrs=keep_attrs, constants=tp_const
    )


def _temperature_target_pressures(
    temperature: xr.DataArray,
    *,
    request: TemperatureRequest,
    ps_block: xr.DataArray,
    ps_flat: np.ndarray | None = None,
    constants=None,
) -> np.ndarray:
    """Compute native target pressures for temperature surfaces."""
    _vertical_native = _get_vertical_native()

    return _vertical_native.temperature_pressures(
        _flatten_hybrid_columns(temperature, request.hybrid_dim),
        request.ak,
        request.bk,
        ps_flat if ps_flat is not None else _flatten_surface_columns(ps_block),
        request.levels,
        constants=constants,
    )


def _wrap_temperature_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    levels: np.ndarray,
    *,
    keep_attrs: bool,
    constants=None,
) -> xr.DataArray:
    """Attach Python-side metadata after native FULLPOS temperature interpolation."""
    coords = build_vertical_coords(template, dims, "temperature", levels)
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_target"] = "temperature"
    attrs["vertical_backend"] = "FULLPOS"
    attrs["temperature_units"] = "K"
    attrs["vertical_native_path"] = "PPLTW/FPPS + PPINIT/PPFLEV/PPQ-PPUV-PPT"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos vertical_interpolate target=temperature levels={','.join(f'{x:g}' for x in levels)}",
                constants,
            ),
        )
    xr = import_xarray()
    return xr.DataArray(values, dims=dims, coords=coords, attrs=attrs, name=template.name)
