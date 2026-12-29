from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._xarray_compat import is_dataarray, is_dataset
from ..native import get_native_module
from ._hybrid import _find_hybrid_dim, _find_prognostic_var
from ._stream_dispatch import (
    TargetPressureCache,
    apply_column_pressure_scalar,
    apply_column_pressure_wind_pair,
    dispatch_vertical_target_dataset,
    flatten_hybrid_columns,
    flatten_surface_columns,
    resolve_hybrid_target_geometry,
    slice_aligned,
    validate_hybrid_data_array,
    validate_hybrid_target_request,
    validate_same_coords,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
)
from .potential_temperature import _resolve_temperature

if TYPE_CHECKING:
    import xarray as xr


@dataclass(frozen=True, slots=True)
class HeightTargetRequest:
    """Validated height-target request for native FULLPOS ``FPPS``."""

    levels: np.ndarray
    target_levels_m: np.ndarray
    target_name: str
    hybrid_dim: str
    ak: np.ndarray
    bk: np.ndarray
    surface_pressure: xr.DataArray
    temperature: xr.DataArray
    orography_geopotential: xr.DataArray
    specific_humidity: xr.DataArray | None
    variables: tuple[str, ...] | None


def interpolate_to_height_above_orography(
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
    """Interpolate fields to heights above local orography with FULLPOS.

    Target pressures are computed by native OpenIFS/FULLPOS ``GPHPRE``,
    ``GPGEO``, and ``FPPS``. The resulting per-column pressures are then
    passed to the native ``PPQ``/``PPUV``/``PPT`` interpolation kernels.
    ``levels`` are heights in metres above the supplied surface geopotential.
    """
    return _interpolate_to_height(
        values,
        target_name="height_above_orography",
        levels=levels,
        target_levels_m=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
        orography_geopotential=orography_geopotential,
        specific_humidity=specific_humidity,
        keep_attrs=keep_attrs,
        constants=constants,
        auto_stream=auto_stream,
    )


def interpolate_to_height_above_sea(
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
    """Interpolate fields to absolute heights above mean sea level with FULLPOS.

    This follows the FULLPOS ``CDCONF='F'`` pressure lookup: target
    geopotential is ``g * level``. The input surface geopotential is still
    required so ``GPGEO`` and ``FPPS`` can reconstruct the source column
    geometry.
    """
    return _interpolate_to_height(
        values,
        target_name="height_above_sea",
        levels=levels,
        target_levels_m=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
        orography_geopotential=orography_geopotential,
        specific_humidity=specific_humidity,
        keep_attrs=keep_attrs,
        constants=constants,
        auto_stream=auto_stream,
    )


def interpolate_to_flight_level(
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
    """Interpolate fields to FULLPOS flight levels.

    ``levels`` are flight-level numbers, so ``FL350`` is passed as ``350``.
    The native pressure lookup follows the FULLPOS flight-level branch through
    ``FPPS`` after converting the level numbers to metres above mean sea level.
    """
    flight_levels = _normalize_flight_levels(levels)
    return _interpolate_to_height(
        values,
        target_name="flight_level",
        levels=flight_levels,
        target_levels_m=flight_levels * 30.48,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
        orography_geopotential=orography_geopotential,
        specific_humidity=specific_humidity,
        keep_attrs=keep_attrs,
        constants=constants,
        auto_stream=auto_stream,
    )


def _interpolate_to_height(
    values,
    *,
    target_name: str,
    levels,
    target_levels_m,
    variables,
    chunks: dict[str, int] | None,
    surface_pressure,
    hybrid_coefficients,
    temperature,
    orography_geopotential,
    specific_humidity,
    keep_attrs: bool,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
):
    """Prepare a height request and dispatch to the native FULLPOS kernels."""
    tc = coerce_constants(constants)
    request = _prepare_height_request(
        values,
        target_name=target_name,
        levels=levels,
        target_levels_m=target_levels_m,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
        orography_geopotential=orography_geopotential,
        specific_humidity=specific_humidity,
    )
    if is_dataset(values):
        from .diagnostics import (
            _compute_derived_geopotential_column_target,
            _resolve_derived_humidity,
        )

        selected = request.variables or tuple(str(k) for k in values.data_vars)

        def _derive_geopotential(name: str, cache: TargetPressureCache) -> xr.DataArray:
            def _geop_tp(sel: dict[str, slice], _t: Any, _ps: Any, _q: Any, _o: Any) -> np.ndarray:
                return cache.get_or_compute(
                    sel,
                    lambda: _height_target_pressures(request=request, selection=sel, constants=tc),
                )

            return _compute_derived_geopotential_column_target(
                temperature=request.temperature,
                specific_humidity=request.specific_humidity,
                surface_pressure=request.surface_pressure,
                orography_geopotential=request.orography_geopotential,
                ak=request.ak,
                bk=request.bk,
                hybrid_dim=request.hybrid_dim,
                target_dim=request.target_name,
                target_name=request.target_name,
                levels=request.levels,
                target_pressures_fn=_geop_tp,
                chunks=chunks,
                auto_stream=auto_stream,
                height=(name == "gh"),
                var_name=name,
                keep_attrs=keep_attrs,
                constants=tc,
                block_target_pressures_fn=_height_geop_block_tp_fn(request, tc),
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
            history_line=_height_history_line(request.target_name, request.levels),
            constants=tc,
            keep_attrs=keep_attrs,
            allow_derived=True,
            explicit_variables=(variables is not None),
            allow_surface_z_override=(orography_geopotential is not None),
            derive_geopotential=_derive_geopotential,
            derive_rh_inputs=_derive_rh_inputs,
            interpolate_rh=lambda rh_ml, cache: _apply_native_scalar_kernel(
                rh_ml,
                request=request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                tp_cache=cache,
                constants=None,
                history_constants=tc,
                auto_stream=auto_stream,
                is_temp=False,
            ),
            rh_native_path="GPRH + GPHPRE/GPGEO/FPPS + PPINIT/PPFLEV/PPQ",
            chunks=chunks,
            auto_stream=auto_stream,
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


def prepare_height_above_orography_request(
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
) -> HeightTargetRequest:
    """Validate a height-above-orography request before native FULLPOS runs."""
    return _prepare_height_request(
        values,
        target_name="height_above_orography",
        levels=levels,
        target_levels_m=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
        orography_geopotential=orography_geopotential,
        specific_humidity=specific_humidity,
    )


def prepare_height_above_sea_request(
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
) -> HeightTargetRequest:
    """Validate a height-above-sea request before native FULLPOS runs."""
    return _prepare_height_request(
        values,
        target_name="height_above_sea",
        levels=levels,
        target_levels_m=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
        orography_geopotential=orography_geopotential,
        specific_humidity=specific_humidity,
    )


def prepare_flight_level_request(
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
) -> HeightTargetRequest:
    """Validate a flight-level request before native FULLPOS runs."""
    flight_levels = _normalize_flight_levels(levels)
    return _prepare_height_request(
        values,
        target_name="flight_level",
        levels=flight_levels,
        target_levels_m=flight_levels * 30.48,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        temperature=temperature,
        orography_geopotential=orography_geopotential,
        specific_humidity=specific_humidity,
    )


def _prepare_height_request(
    values,
    *,
    target_name: str,
    levels,
    target_levels_m,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    temperature=None,
    orography_geopotential=None,
    specific_humidity=None,
) -> HeightTargetRequest:
    """Normalize height-target inputs into the Python request for native FULLPOS."""
    if target_name not in {"height_above_orography", "height_above_sea", "flight_level"}:
        raise ValueError(f"unsupported height target {target_name!r}")
    normalized_levels = _normalize_height_levels(levels)
    normalized_target_levels_m = np.asarray(target_levels_m, dtype=np.float64).reshape(-1)
    if normalized_target_levels_m.shape != normalized_levels.shape:
        raise ValueError("target_levels_m must have the same shape as levels")
    if not np.isfinite(normalized_target_levels_m).all():
        raise ValueError("target_levels_m must be finite")
    if np.any(normalized_target_levels_m < 0.0):
        raise ValueError("target_levels_m must be non-negative")
    reference, selected = validate_hybrid_target_request(
        values,
        target_label="height-above-orography",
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
    orog = _resolve_orography_geopotential(
        values,
        reference,
        ps,
        orography_geopotential=orography_geopotential,
    )
    q = _resolve_specific_humidity(
        values,
        reference,
        specific_humidity=specific_humidity,
        chunks=chunks,
    )
    return HeightTargetRequest(
        levels=normalized_levels,
        target_levels_m=normalized_target_levels_m,
        target_name=target_name,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        temperature=temp,
        orography_geopotential=orog,
        specific_humidity=q,
        variables=selected,
    )


def _normalize_nonnegative_levels(levels, *, label: str, noun: str) -> np.ndarray:
    """Normalize finite non-negative vertical target levels."""
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{label} interpolation requires at least one {noun}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} levels must be finite")
    if np.any(arr < 0.0):
        raise ValueError(f"{label} levels must be non-negative")
    return arr


def _normalize_height_levels(levels) -> np.ndarray:
    """Normalize above-orography or above-sea target heights in metres."""
    return _normalize_nonnegative_levels(levels, label="height-above-orography", noun="target height")


def _normalize_flight_levels(levels) -> np.ndarray:
    """Normalize flight-level numbers before conversion to metres."""
    return _normalize_nonnegative_levels(levels, label="flight-level", noun="target level")


def _resolve_orography_geopotential(
    values,
    reference: xr.DataArray,
    surface_pressure: xr.DataArray,
    *,
    orography_geopotential,
) -> xr.DataArray:
    """Resolve the surface geopotential needed by native height targets."""
    if orography_geopotential is None:
        if is_dataset(values):
            for name in ("orography_geopotential", "surface_geopotential", "z", "fis", "phis", "PHIS", "geopotential", "orog"):
                if name in values and _find_hybrid_dim(values[name]) is None:
                    orography_geopotential = values[name]
                    break
        if orography_geopotential is None:
            raise ValueError(
                "orography_geopotential is required for height targets; "
                "pass ECMWF surface geopotential 'z' in m2 s-2"
            )
    if not is_dataarray(orography_geopotential):
        raise TypeError("orography_geopotential must be an xarray.DataArray")
    return _align_surface_like(
        reference,
        surface_pressure,
        orography_geopotential,
        field_name="orography_geopotential",
    )


def _resolve_specific_humidity(
    values,
    reference: xr.DataArray,
    *,
    specific_humidity,
    chunks: dict[str, int] | None,
) -> xr.DataArray | None:
    """Resolve optional specific humidity for moist native height lookup."""
    if specific_humidity is None:
        q_name = _find_prognostic_var(values, ("q", "Q", "hus", "specific_humidity"))
        if q_name is not None:
            specific_humidity = values[q_name]
        elif is_dataarray(values) and str(values.name or "").lower() in {"q", "specific_humidity", "hus"}:
            specific_humidity = values
        else:
            return None
    if not is_dataarray(specific_humidity):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    validate_hybrid_data_array(specific_humidity, chunks=chunks, variable_name="specific_humidity")
    if specific_humidity.dims != reference.dims or specific_humidity.shape != reference.shape:
        raise ValueError("specific_humidity must have the same dimensions and shape as the interpolated fields")
    validate_same_coords(reference, specific_humidity)
    return specific_humidity


def _align_surface_like(
    reference: xr.DataArray,
    template: xr.DataArray,
    field: xr.DataArray,
    *,
    field_name: str,
) -> xr.DataArray:
    """Align a surface field to the horizontal grid used by native FULLPOS."""
    target_dims = template.dims
    unknown = set(field.dims) - set(target_dims)
    if unknown:
        raise ValueError(
            f"{field_name} contains dimensions not present in the surface grid: {sorted(str(d) for d in unknown)}"
        )
    aligned = field
    for dim in field.dims:
        if dim in template.coords and dim in aligned.coords and template.coords[dim].ndim == 1 and aligned.coords[dim].ndim == 1:
            tv = template.coords[dim].values
            av = aligned.coords[dim].values
            same_coord = (
                aligned.sizes[dim] == template.sizes[dim]
                and (
                    (av is tv and np.issubdtype(av.dtype, np.integer))
                    or np.array_equal(av, tv)
                )
                and (dim not in aligned.indexes or aligned.indexes[dim].is_unique)
            )
            if not same_coord:
                try:
                    aligned = aligned.sel({dim: template.coords[dim]})
                except Exception as exc:
                    raise ValueError(f"{field_name} coordinate {dim!r} does not cover the input field") from exc
        elif aligned.sizes[dim] != template.sizes[dim]:
            raise ValueError(
                f"{field_name} dimension {dim!r} has size {aligned.sizes[dim]}, expected {template.sizes[dim]}"
            )

    for dim in target_dims:
        if dim in aligned.dims:
            continue
        coord = template.coords[dim].values if dim in template.coords and template.coords[dim].ndim == 1 else np.arange(template.sizes[dim])
        aligned = aligned.expand_dims({dim: coord})

    if aligned.dims != target_dims:
        aligned = aligned.transpose(*target_dims)
    for dim in target_dims:
        if aligned.sizes[dim] != template.sizes[dim]:
            raise ValueError(
                f"{field_name} dimension {dim!r} has size {aligned.sizes[dim]}, expected {template.sizes[dim]}"
            )
    return aligned


def _height_extra_attrs(target_name: str) -> dict[str, str]:
    extra = {
        "height_units": "FL" if target_name == "flight_level" else "m",
        "orography_geopotential_units": "m2 s-2",
        "vertical_native_path": "GPHPRE/GPGEO/FPPS + PPINIT/PPFLEV/PPQ-PPUV-PPT",
    }
    if target_name == "flight_level":
        extra["flight_level_units"] = "hundreds of feet"
    return extra


def _height_history_line(target_name: str, levels: np.ndarray) -> str:
    return f"fullpos vertical_interpolate target={target_name} levels={','.join(f'{x:g}' for x in levels)}"


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: HeightTargetRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
    constants=None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Dispatch a scalar field to the native height interpolation kernels."""
    return _apply_native_scalar_kernel(
        obj,
        request=request,
        chunks=chunks,
        keep_attrs=keep_attrs,
        variable_name=variable_name,
        tp_cache=tp_cache,
        constants=constants,
        history_constants=constants,
        auto_stream=auto_stream,
    )


def _interpolate_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    request: HeightTargetRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
    constants=None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native PPUV kernel for height targets."""
    return apply_column_pressure_wind_pair(
        u,
        v,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim=request.target_name,
        levels=request.levels,
        target_pressures_fn=lambda sel, _ps_b, ps_f: _height_target_pressures(
            request=request, selection=sel, ps_flat=ps_f, constants=constants
        ),
        get_native=get_native_module,
        chunks=chunks,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        auto_stream=auto_stream,
        extra_arrays=(request.temperature, request.specific_humidity),
        operator_name="height_ppuv",
        extra_attrs=_height_extra_attrs(request.target_name),
        history_line=_height_history_line(request.target_name, request.levels),
        block_target_pressures_fn=_height_block_tp_fn(request, constants),
        block_aux_inputs=_height_block_inputs(request),
    )


def _apply_native_scalar_kernel(
    obj: xr.DataArray,
    *,
    request: HeightTargetRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel: Any = None,
    variable_name: str = "",
    tp_cache: TargetPressureCache | None = None,
    constants=None,
    history_constants=None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Apply a native scalar height kernel block-by-block or via vertical streaming."""
    tp_const = history_constants if history_constants is not None else constants
    return apply_column_pressure_scalar(
        obj,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim=request.target_name,
        levels=request.levels,
        target_pressures_fn=lambda sel, _ps_b, ps_f: _height_target_pressures(
            request=request, selection=sel, ps_flat=ps_f, constants=tp_const
        ),
        get_native=get_native_module,
        chunks=chunks,
        variable_name=variable_name,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        history_constants=history_constants,
        auto_stream=auto_stream,
        is_temp=is_temp,
        extra_arrays=(request.temperature, request.specific_humidity),
        operator_prefix="height",
        extra_attrs=_height_extra_attrs(request.target_name),
        history_line=_height_history_line(request.target_name, request.levels),
        kernel=kernel,
        block_target_pressures_fn=_height_block_tp_fn(request, tp_const),
        block_aux_inputs=_height_block_inputs(request),
    )


def _height_block_inputs(request: HeightTargetRequest) -> tuple[tuple[xr.DataArray, bool], ...]:
    if request.specific_humidity is not None:
        return (
            (request.temperature, True),
            (request.orography_geopotential, False),
            (request.specific_humidity, True),
        )
    return (
        (request.temperature, True),
        (request.orography_geopotential, False),
    )


def _height_block_tp_fn(request: HeightTargetRequest, constants: Any):
    has_q = request.specific_humidity is not None
    is_sea = request.target_name in {"height_above_sea", "flight_level"}

    def _block_tp(ps_flat: np.ndarray, *aux_flats: np.ndarray) -> np.ndarray:
        native = get_native_module()
        pressure_func = (
            native.height_above_sea_pressures if is_sea else native.height_above_orography_pressures
        )
        temp_flat = aux_flats[0]
        orog_flat = aux_flats[1]
        q_flat = aux_flats[2] if has_q else None
        return pressure_func(
            temp_flat,
            q_flat,
            request.ak,
            request.bk,
            ps_flat,
            orog_flat,
            request.target_levels_m,
            constants=constants,
        )

    return _block_tp


def _height_geop_block_tp_fn(request: HeightTargetRequest, constants: Any):
    is_sea = request.target_name in {"height_above_sea", "flight_level"}

    def _block_tp(
        t_flat: np.ndarray,
        q_flat: np.ndarray | None,
        ps_flat: np.ndarray,
        orog_flat: np.ndarray,
    ) -> np.ndarray:
        native = get_native_module()
        pressure_func = (
            native.height_above_sea_pressures if is_sea else native.height_above_orography_pressures
        )
        return pressure_func(
            t_flat,
            q_flat,
            request.ak,
            request.bk,
            ps_flat,
            orog_flat,
            request.target_levels_m,
            constants=constants,
        )

    return _block_tp


def _height_target_pressures(
    *,
    request: HeightTargetRequest,
    selection: dict[str, slice],
    ps_flat: np.ndarray | None = None,
    constants=None,
) -> np.ndarray:
    """Compute native target pressures for a height or flight-level surface."""
    native = get_native_module()
    temperature = slice_aligned(request.temperature, selection)
    ps_arr = (
        ps_flat
        if ps_flat is not None
        else flatten_surface_columns(slice_aligned(request.surface_pressure, selection))
    )
    orog = slice_aligned(request.orography_geopotential, selection)
    q = slice_aligned(request.specific_humidity, selection)

    pressure_func = (
        native.height_above_sea_pressures
        if request.target_name in {"height_above_sea", "flight_level"}
        else native.height_above_orography_pressures
    )

    return pressure_func(
        flatten_hybrid_columns(temperature, request.hybrid_dim),
        None if q is None else flatten_hybrid_columns(q, request.hybrid_dim),
        request.ak,
        request.bk,
        ps_arr,
        flatten_surface_columns(orog),
        request.target_levels_m,
        constants=constants,
    )
