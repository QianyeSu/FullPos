from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from .._xarray_compat import is_dataset

if TYPE_CHECKING:
    import xarray as xr
from ._lazy_graph import make_lazy_temperature_tp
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
from .potential_temperature import (
    PotentialTemperatureRequest,
    _resolve_temperature,
)
from .pressure import (
    _TargetPressureCache,
    _flatten_hybrid_columns,
    _flatten_surface_columns,
    _get_vertical_native,
    _leading_chunk_selections,
)

TemperatureRequest = PotentialTemperatureRequest

_TEMPERATURE_EXTRA_ATTRS = {
    "temperature_units": "K",
    "vertical_native_path": "PPLTW/FPPS + PPINIT/PPFLEV/PPQ-PPUV-PPT",
}


def _temperature_history_line(levels: np.ndarray) -> str:
    return (
        "fullpos vertical_interpolate target=temperature "
        f"levels={','.join(f'{x:g}' for x in levels)}"
    )


def _temperature_tp_fn(
    request: TemperatureRequest,
    constants: Any,
) -> Callable[[dict[str, slice], xr.DataArray, np.ndarray], np.ndarray]:
    def _tp(sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray) -> np.ndarray:
        temp_block = slice_aligned(request.temperature, sel)
        return _temperature_target_pressures(
            temp_block,
            request=request,
            ps_block=ps_b,
            ps_flat=ps_f,
            constants=constants,
        )

    return _tp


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
    auto_stream: bool | None = None,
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
            hum = _resolve_derived_humidity(
                values,
                request.temperature,
                specific_humidity=specific_humidity,
                chunks=chunks,
                required=False,
            )
            return _compute_derived_geopotential_column_target(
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
                target_pressures_fn=lambda sel, t_b, ps_b, _q, _o: cache.get_or_compute(
                    sel,
                    lambda: _temperature_target_pressures(
                        t_b, request=request, ps_block=ps_b, constants=tc
                    ),
                ),
                chunks=chunks,
                auto_stream=auto_stream,
                height=(name == "gh"),
                var_name=name,
                keep_attrs=keep_attrs,
                constants=tc,
                lazy_target_pressures_fn=make_lazy_temperature_tp(
                    ak=request.ak,
                    bk=request.bk,
                    levels=request.levels,
                    temperature=request.temperature,
                    hybrid_dim=request.hybrid_dim,
                    constants=tc,
                ),
                tp_cache=cache,
            )

        def _derive_rh_inputs() -> tuple[xr.DataArray, xr.DataArray]:
            hum = _resolve_derived_humidity(
                values,
                request.temperature,
                specific_humidity=specific_humidity,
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
            history_line=_temperature_history_line(request.levels),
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
            rh_native_path="GPRH + PPLTW/FPPS + PPINIT/PPFLEV/PPQ",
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
    reference, selected = validate_hybrid_target_request(
        values,
        target_label="temperature",
        variables=variables,
        chunks=chunks,
        allow_derived=True,
        allow_surface_z_override=(orography_geopotential is not None),
    )
    hybrid_dim, ak, bk, ps = resolve_hybrid_target_geometry(
        values,
        reference,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
    )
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
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    history_constants: Any = None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Run the native scalar pressure kernel for one temperature target field."""
    eff_history = history_constants if history_constants is not None else constants
    return apply_column_pressure_scalar(
        obj,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="temperature",
        levels=request.levels,
        target_pressures_fn=_temperature_tp_fn(request, eff_history),
        get_native=lambda: _get_vertical_native(),
        chunks=chunks,
        variable_name=variable_name,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        history_constants=eff_history,
        auto_stream=auto_stream,
        is_temp=is_temp,
        extra_arrays=(request.temperature,),
        operator_prefix="temperature",
        extra_attrs=_TEMPERATURE_EXTRA_ATTRS,
        history_line=_temperature_history_line(request.levels),
        leading_chunk_selections_fn=lambda *a, **kw: _leading_chunk_selections(*a, **kw),
        lazy_target_pressures_fn=make_lazy_temperature_tp(
            ak=request.ak,
            bk=request.bk,
            levels=request.levels,
            temperature=request.temperature,
            hybrid_dim=request.hybrid_dim,
            constants=eff_history,
        ),
    )


def _interpolate_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    request: TemperatureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Run the native PPUV kernel for one wind pair on temperature surfaces."""
    return apply_column_pressure_wind_pair(
        u,
        v,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="temperature",
        levels=request.levels,
        target_pressures_fn=_temperature_tp_fn(request, constants),
        get_native=lambda: _get_vertical_native(),
        chunks=chunks,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        auto_stream=auto_stream,
        extra_arrays=(request.temperature,),
        operator_name="temperature_ppuv",
        extra_attrs=_TEMPERATURE_EXTRA_ATTRS,
        history_line=_temperature_history_line(request.levels),
        leading_chunk_selections_fn=lambda *a, **kw: _leading_chunk_selections(*a, **kw),
        lazy_target_pressures_fn=make_lazy_temperature_tp(
            ak=request.ak,
            bk=request.bk,
            levels=request.levels,
            temperature=request.temperature,
            hybrid_dim=request.hybrid_dim,
            constants=constants,
        ),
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
