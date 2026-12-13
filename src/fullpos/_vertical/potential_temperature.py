from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import append_history

if TYPE_CHECKING:
    import xarray as xr
from ._hybrid import _find_prognostic_var, _find_wind_pair_names
from ._stream_dispatch import dispatch_scalar_interp, dispatch_wind_pair_interp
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
    auto_stream: bool | None = None,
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
                        auto_stream=auto_stream,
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
                            auto_stream=auto_stream,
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
                            auto_stream=auto_stream,
                            is_temp=False,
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
                auto_stream=auto_stream,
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
        auto_stream=auto_stream,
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
        t_name = _find_prognostic_var(values, ("t", "T", "ta", "temperature"))
        if t_name is not None:
            temperature = values[t_name]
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
        q_name = _find_prognostic_var(values, ("q", "Q", "hus", "specific_humidity"))
        if q_name is not None:
            candidate = values[q_name]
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
    auto_stream: bool | None = None,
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
        auto_stream=auto_stream,
        is_temp=is_temp,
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
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native theta PPUV kernel."""
    _vertical_native = _get_vertical_native()

    if u.dims != v.dims or u.shape != v.shape:
        raise ValueError("u and v variables must have matching dimensions and shapes for FULLPOS PPUV")
    _validate_same_coords(u, v)
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("potential_temperature" if dim == hybrid_dim else str(dim) for dim in u.dims)
    moist = request.specific_humidity is not None

    def _get_tp(sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray) -> np.ndarray:
        def _compute_tp(s=sel, psb=ps_b, psf=ps_f):
            temp_block = request.temperature.isel(s) if s else request.temperature
            q_block = (
                request.specific_humidity.isel(s)
                if (request.specific_humidity is not None and s)
                else request.specific_humidity
            )
            return _theta_target_pressures(
                temp_block, request=request, ps_block=psb, q_block=q_block, ps_flat=psf, constants=constants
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
        extra_arrays=(request.temperature, request.specific_humidity),
        operator_name="theta_ppuv",
    )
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
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Apply a native scalar theta kernel block-by-block or via vertical streaming."""
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("potential_temperature" if dim == hybrid_dim else str(dim) for dim in obj.dims)
    moist = request.specific_humidity is not None
    tp_const = history_constants if history_constants is not None else constants
    eff_temp = is_temp if is_temp is not None else (
        constants is not None or kernel is _get_vertical_native().column_pressure_ppt
    )
    mode = "ppt" if eff_temp else "ppq"

    def _get_tp(sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray) -> np.ndarray:
        def _compute_tp(s=sel, psb=ps_b, psf=ps_f):
            temp_block = request.temperature.isel(s) if s else request.temperature
            q_block = (
                request.specific_humidity.isel(s)
                if (request.specific_humidity is not None and s)
                else request.specific_humidity
            )
            return _theta_target_pressures(
                temp_block, request=request, ps_block=psb, q_block=q_block, ps_flat=psf, constants=tp_const
            )

        return tp_cache.get_or_compute(sel, _compute_tp) if tp_cache is not None else _compute_tp()

    def _mono(block, ps_b, sel, ps_f, dt):
        tp = _get_tp(sel, ps_b, ps_f)
        flat = _flatten_hybrid_columns(block, hybrid_dim, dtype=dt)
        if constants is not None:
            return kernel(flat, request.ak, request.bk, ps_f, tp, constants=constants)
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
        constants=tp_const,
        extra_arrays=(request.temperature, request.specific_humidity),
        operator_name=f"theta_{mode}",
    )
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
