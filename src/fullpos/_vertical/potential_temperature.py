from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._units import convert_to_si
from .._xarray_compat import is_dataarray, is_dataset

if TYPE_CHECKING:
    import xarray as xr
from ._hybrid import _find_prognostic_var
from ._lazy_blocks import TargetPressureSpec, serialize_constants
from ._stream_dispatch import (
    TargetPressureCache,
    apply_column_pressure_scalar,
    apply_column_pressure_wind_pair,
    dispatch_vertical_target_dataset,
    resolve_hybrid_target_geometry,
    slice_aligned,
    validate_hybrid_target_request,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
)
from .pressure import (
    _flatten_hybrid_columns,
    _flatten_surface_columns,
    _get_vertical_native,
    _is_temperature_name,
    _leading_chunk_selections,
    _TargetPressureCache,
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


def _theta_history_line(levels: np.ndarray) -> str:
    return (
        "fullpos vertical_interpolate target=potential_temperature "
        f"levels={','.join(f'{x:g}' for x in levels)}"
    )


def _theta_extra_attrs(moist: bool) -> dict[str, str]:
    return {
        "potential_temperature_units": "K",
        "vertical_native_path": (
            "GPRCP/GPTET/PPLTETA + PPINIT/PPFLEV/PPQ-PPUV-PPT"
            if moist
            else "GPTET/PPLTETA + PPINIT/PPFLEV/PPQ-PPUV-PPT"
        ),
    }


def _theta_tp_fn(
    request: PotentialTemperatureRequest,
    constants: Any,
) -> Callable[[dict[str, slice], xr.DataArray, np.ndarray], np.ndarray]:
    def _tp(sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray) -> np.ndarray:
        temp_block = slice_aligned(request.temperature, sel)
        q_block = slice_aligned(request.specific_humidity, sel)
        return _theta_target_pressures(
            temp_block,
            request=request,
            ps_block=ps_b,
            q_block=q_block,
            ps_flat=ps_f,
            constants=constants,
        )

    return _tp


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
        from .diagnostics import (
            _compute_derived_geopotential_column_target,
            _resolve_derived_humidity,
            _resolve_derived_orography,
        )

        selected = request.variables or tuple(str(k) for k in values.data_vars)
        tp_cache = _TargetPressureCache()

        def _derive_geopotential(name: str, cache: TargetPressureCache) -> xr.DataArray:
            orog = _resolve_derived_orography(
                values,
                request.temperature,
                orography_geopotential=orography_geopotential,
                hybrid_dim=request.hybrid_dim,
            )
            return _compute_derived_geopotential_column_target(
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
                target_pressures_fn=lambda sel, t_b, ps_b, q_b, _o: cache.get_or_compute(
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
                lazy_spec=TargetPressureSpec(
                    kind="potential_temperature",
                    levels=request.levels,
                    constants_dict=serialize_constants(tc),
                    has_aux_q=(request.specific_humidity is not None),
                ),
                lazy_aux=(
                    (request.temperature, True),
                    *(
                        ((request.specific_humidity, True),)
                        if request.specific_humidity is not None
                        else ()
                    ),
                ),
            )

        def _derive_rh_inputs() -> tuple[xr.DataArray, xr.DataArray]:
            hum = _resolve_derived_humidity(
                values,
                request.temperature,
                specific_humidity=request.specific_humidity,
                chunks=chunks,
                required=True,
            )
            assert hum is not None
            return request.temperature, hum

        return dispatch_vertical_target_dataset(
            values,
            selected=selected,
            hybrid_dim=request.hybrid_dim,
            ak=request.ak,
            bk=request.bk,
            surface_pressure=request.surface_pressure,
            interpolate_scalar=lambda da, name, cache: _interpolate_data_array(
                da,
                request=request,
                chunks=chunks,
                variable_name=name,
                keep_attrs=keep_attrs,
                tp_cache=cache,
                constants=tc,
                auto_stream=auto_stream,
            ),
            interpolate_wind_pair=lambda u_da, v_da, cache: _interpolate_wind_pair(
                u_da,
                v_da,
                request=request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                tp_cache=cache,
                constants=tc,
                auto_stream=auto_stream,
            ),
            history_line=_theta_history_line(request.levels),
            constants=tc,
            keep_attrs=keep_attrs,
            allow_derived=True,
            explicit_variables=(variables is not None),
            allow_surface_z_override=(orography_geopotential is not None),
            derive_geopotential=_derive_geopotential,
            derive_rh_inputs=_derive_rh_inputs,
            interpolate_rh=lambda rh_ml, cache: _interpolate_data_array(
                rh_ml,
                request=request,
                chunks=chunks,
                variable_name="",
                keep_attrs=keep_attrs,
                tp_cache=cache,
                constants=None,
                history_constants=tc,
                auto_stream=auto_stream,
                is_temp=False,
            ),
            rh_native_path="GPRH + PPLTETA + PPINIT/PPFLEV/PPQ",
            chunks=chunks,
            auto_stream=auto_stream,
            tp_cache=tp_cache,
        )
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
    hybrid_dim, ak, bk, ps = resolve_hybrid_target_geometry(
        values,
        reference,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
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
    return validate_hybrid_target_request(
        values,
        target_label="potential-temperature",
        variables=variables,
        chunks=chunks,
        allow_derived=True,
        allow_surface_z_override=allow_surface_z_override,
    )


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
        raise ValueError(
            "temperature must have the same dimensions and shape as the interpolated fields"
        )
    _validate_same_coords(reference, temperature)
    temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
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
    _validate_pressure_data_array(
        specific_humidity, chunks=chunks, variable_name="specific_humidity"
    )
    if specific_humidity.dims != reference.dims or specific_humidity.shape != reference.shape:
        raise ValueError(
            "specific_humidity must have the same dimensions and shape as the interpolated fields"
        )
    _validate_same_coords(reference, specific_humidity)
    specific_humidity, _ = convert_to_si(
        specific_humidity, "specific_humidity", name="specific_humidity"
    )
    return specific_humidity


def _normalize_theta_levels(levels) -> np.ndarray:
    """Normalize positive theta targets before native dispatch."""
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(
            "potential-temperature interpolation requires at least one target theta level"
        )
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
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    history_constants: Any = None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Dispatch a scalar field to the native theta pressure kernel."""
    eff_history = history_constants if history_constants is not None else constants
    return apply_column_pressure_scalar(
        obj,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="potential_temperature",
        levels=request.levels,
        target_pressures_fn=_theta_tp_fn(request, eff_history),
        get_native=lambda: _get_vertical_native(),
        chunks=chunks,
        variable_name=variable_name,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        history_constants=eff_history,
        auto_stream=auto_stream,
        is_temp=is_temp,
        extra_arrays=(request.temperature, request.specific_humidity),
        operator_prefix="theta",
        extra_attrs=_theta_extra_attrs(request.specific_humidity is not None),
        history_line=_theta_history_line(request.levels),
        leading_chunk_selections_fn=lambda *a, **kw: _leading_chunk_selections(*a, **kw),
        lazy_spec=TargetPressureSpec(
            kind="potential_temperature",
            levels=request.levels,
            constants_dict=serialize_constants(eff_history),
            has_aux_q=(request.specific_humidity is not None),
        ),
        lazy_aux=(
            (request.temperature, True),
            *(
                ((request.specific_humidity, True),)
                if request.specific_humidity is not None
                else ()
            ),
        ),
    )


def _interpolate_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    request: PotentialTemperatureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native theta PPUV kernel."""
    return apply_column_pressure_wind_pair(
        u,
        v,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="potential_temperature",
        levels=request.levels,
        target_pressures_fn=_theta_tp_fn(request, constants),
        get_native=lambda: _get_vertical_native(),
        chunks=chunks,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        auto_stream=auto_stream,
        extra_arrays=(request.temperature, request.specific_humidity),
        operator_name="theta_ppuv",
        extra_attrs=_theta_extra_attrs(request.specific_humidity is not None),
        history_line=_theta_history_line(request.levels),
        leading_chunk_selections_fn=lambda *a, **kw: _leading_chunk_selections(*a, **kw),
        lazy_spec=TargetPressureSpec(
            kind="potential_temperature",
            levels=request.levels,
            constants_dict=serialize_constants(constants),
            has_aux_q=(request.specific_humidity is not None),
        ),
        lazy_aux=(
            (request.temperature, True),
            *(
                ((request.specific_humidity, True),)
                if request.specific_humidity is not None
                else ()
            ),
        ),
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
