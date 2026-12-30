from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._column_layout import stitch_target_into
from .._units import convert_to_si
from .._xarray_compat import is_dataarray, is_dataset
from ..native import get_native_module

if TYPE_CHECKING:
    import xarray as xr
from ._common import pressure_array_in_pa
from ._hybrid import (
    _coefficients_from_grib_pv,
    _coefficients_from_source,
    _find_hybrid_dim,
    _find_surface_pressure_in_dataset,
    _find_wind_pair_names,
    _normalize_surface_pressure,
    _pressure_unit_scale_to_pa,
    _resolve_core_tuvq_names,
    _resolve_hybrid_coeffs_from_context,
    _select_hybrid_coefficients_for_levels,
    validate_hybrid_ab_tolerant,
)
from ._lazy_blocks import (
    TargetPressureSpec,
    has_lazy_input,
    map_lazy_apache_coupled,
)
from ._level_order import hybrid_levels_reversed
from ._shape_utils import shapes_equal
from ._stream_dispatch import (
    TargetPressureCache,
    align_surface_pressure,
    apply_column_pressure_scalar,
    apply_column_pressure_wind_pair,
    dispatch_vertical_target_dataset,
    flatten_hybrid_columns,
    flatten_surface_columns,
    is_temperature_name,
    leading_chunk_selections,
    output_selection,
    resolve_auto_chunks_for_vertical,
    resolve_hybrid_target_geometry,
    resolve_leading_chunks_arg,
    resolve_surface_pressure,
    slice_aligned,
    unflatten_output_columns,
    validate_hybrid_data_array,
    validate_hybrid_target_request,
    validate_same_coords,
    wrap_vertical_target_output,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    gravity_for_constants,
)
from .model_level import (
    _align_surface_to_target,
    _compute_fpps_target_ps_da,
    _resolve_optional_orography,
)

_TP_CACHE_MAX_BYTES = 128 * 1024 * 1024

# Re-export aliases preserved for sibling vertical modules and test monkeypatches.
_align_surface_pressure = align_surface_pressure
_flatten_hybrid_columns = flatten_hybrid_columns
_flatten_surface_columns = flatten_surface_columns
_is_temperature_name = is_temperature_name
_leading_chunk_selections = leading_chunk_selections
_output_selection = output_selection
_resolve_surface_pressure = resolve_surface_pressure
_surface_block = slice_aligned
_unflatten_output_columns = unflatten_output_columns
_validate_pressure_data_array = validate_hybrid_data_array
_validate_same_coords = validate_same_coords
_HYBRID_REEXPORTS = (
    _coefficients_from_grib_pv,
    _coefficients_from_source,
    _find_surface_pressure_in_dataset,
    _find_wind_pair_names,
    _normalize_surface_pressure,
    _select_hybrid_coefficients_for_levels,
)


def _get_vertical_native() -> Any:
    """Return the cached native FULLPOS extension module."""
    return get_native_module()


class _TargetPressureCache(TargetPressureCache):
    """Bounded per-Dataset cache mapping chunk selection slices to target pressures."""

    def __init__(self, max_bytes: int | Callable[[], int] | None = None) -> None:
        super().__init__(
            (lambda: _TP_CACHE_MAX_BYTES) if max_bytes is None else max_bytes
        )


@dataclass(frozen=True, slots=True)
class PressureRequest:
    """Validated hybrid-to-pressure request prepared for a native backend."""

    levels: np.ndarray
    hybrid_dim: str
    ak: np.ndarray
    bk: np.ndarray
    surface_pressure: xr.DataArray
    variables: tuple[str, ...] | None


def _pressure_history_line(levels: np.ndarray) -> str:
    return f"fullpos vertical_interpolate target=pressure levels={','.join(f'{x:g}' for x in levels)}"


def interpolate_to_pressure(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    target_surface_pressure=None,
    hybrid_coefficients=None,
    orography_geopotential=None,
    temperature=None,
    specific_humidity=None,
    lescale: bool = False,
    source_orography=None,
    target_orography=None,
    orography_is_geopotential: bool = True,
    pdpblc: float = 0.0,
    use_ctstar: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
):
    """Interpolate hybrid model-level fields to pressure levels with FULLPOS.

    The numerical path uses native ECMWF/OpenIFS FULLPOS vertical routines
    compiled into ``fullpos._fullpos_rs``. Python only validates xarray
    metadata, chunks leading dimensions, and restores coordinates/attributes.
    Dataset inputs may take the native ``APACHE`` branch for ``t/u/v/q``, and
    may request derived POS variables ``"z"``/``"gh"`` (via ``PPGEOP`` when
    ``t`` and ``orography_geopotential`` are available) or ``"r"``/``"rh"``
    (via ``GPRH`` + ``PPQ`` when ``t`` and ``q`` are available).
    Setting ``lescale=True`` selects the APACHE ``LESCALE`` path and requires
    ``target_surface_pressure`` so the native code can use the destination
    surface pressure instead of the source ``sp``/``lnsp`` field. When
    ``surface_pressure`` is provided as ``lnsp``, Python converts it to
    pressure before calling the native backend.
    """
    tc = coerce_constants(constants)
    g_val = gravity_for_constants(tc)
    request = prepare_pressure_request(
        values,
        levels=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        orography_geopotential=orography_geopotential,
    )
    if is_dataset(values):
        from .diagnostics import (
            _derived_var_names,
            _resolve_derived_humidity,
            _resolve_derived_orography,
            _resolve_derived_temperature,
            diagnose_geopotential,
        )

        selected = request.variables or tuple(str(k) for k in values.data_vars)
        derived = _derived_var_names(
            values,
            selected,
            explicit_variables=(variables is not None),
            allow_surface_z_override=(orography_geopotential is not None),
        )
        source_selected = tuple(name for name in selected if name not in derived)
        if source_selected:
            reference = values[source_selected[0]]
        else:
            reference = next(
                obj
                for obj in values.data_vars.values()
                if _find_hybrid_dim(obj) is not None
            )

        t_name, _u_name, _v_name, q_name = _resolve_core_tuvq_names(
            values, hybrid_dim=request.hybrid_dim
        )
        has_orography_diff = (
            source_orography is not None or target_orography is not None
        )
        can_apache = _can_use_apache_coupled(values, source_selected)
        coupled = can_apache or (has_orography_diff and t_name is not None)
        if (lescale or has_orography_diff) and not coupled:
            raise ValueError(
                "lescale=True requires Dataset input containing t, u, v, and q for native FULLPOS APACHE"
            )

        surface_ref = values[t_name] if (coupled and t_name is not None) else reference
        oro1_da = _resolve_optional_orography(
            surface_ref,
            source_orography,
            orography_is_geopotential=orography_is_geopotential,
            name="source_orography",
            g_val=g_val,
        )
        oro2_da = _resolve_optional_orography(
            surface_ref,
            target_orography,
            orography_is_geopotential=orography_is_geopotential,
            name="target_orography",
            g_val=g_val,
        )
        if oro2_da is not None and oro1_da is None:
            raise ValueError(
                "source_orography is required when target_orography is provided"
            )
        if oro1_da is not None and oro2_da is None:
            oro2_da = oro1_da

        if target_surface_pressure is not None:
            target_ps = _resolve_target_surface_pressure(
                surface_ref,
                request.surface_pressure,
                target_surface_pressure=target_surface_pressure,
            )
        elif oro1_da is not None and oro2_da is not None and t_name is not None:
            target_ps = _compute_fpps_target_ps_da(
                t_da=values[t_name],
                q_da=values[q_name] if q_name is not None else None,
                request_ak=request.ak,
                request_bk=request.bk,
                hybrid_dim=request.hybrid_dim,
                source_ps=request.surface_pressure,
                oro1=oro1_da,
                oro2=oro2_da,
                constants=tc,
            )
        else:
            target_ps = request.surface_pressure

        precomputed_outputs: dict[str, xr.DataArray] | None = None
        if coupled:
            precomputed_outputs = _interpolate_pressure_coupled(
                values,
                selected=source_selected,
                request=request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                target_surface_pressure=target_ps,
                lescale=lescale,
                source_orography=oro1_da,
                target_orography=oro2_da,
                pdpblc=pdpblc,
                use_ctstar=use_ctstar,
                require_all_core=can_apache,
                constants=tc,
                auto_stream=auto_stream,
            )

        def _derive_geopotential(
            name: str, _cache: TargetPressureCache
        ) -> xr.DataArray:
            temp = _resolve_derived_temperature(
                values, reference, temperature=temperature, chunks=chunks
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
            return diagnose_geopotential(
                temp,
                levels=request.levels,
                surface_pressure=request.surface_pressure,
                orography_geopotential=orog,
                specific_humidity=hum,
                hybrid_coefficients=(request.ak, request.bk),
                height=(name == "gh"),
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                constants=tc,
            ).rename(name)

        def _derive_rh_inputs() -> tuple[xr.DataArray, xr.DataArray]:
            temp = _resolve_derived_temperature(
                values, reference, temperature=temperature, chunks=chunks
            )
            hum = _resolve_derived_humidity(
                values,
                temp,
                specific_humidity=specific_humidity,
                chunks=chunks,
                required=True,
            )
            assert hum is not None
            return temp, hum

        return dispatch_vertical_target_dataset(
            values,
            selected=selected,
            hybrid_dim=request.hybrid_dim,
            ak=request.ak,
            bk=request.bk,
            surface_pressure=request.surface_pressure,
            interpolate_scalar=lambda da, name, _cache: _interpolate_data_array(
                da,
                request=request,
                chunks=chunks,
                variable_name=name,
                keep_attrs=keep_attrs,
                constants=tc,
                auto_stream=auto_stream,
            ),
            interpolate_wind_pair=lambda u_da, v_da, _cache: _interpolate_wind_pair(
                u_da,
                v_da,
                request=request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                auto_stream=auto_stream,
            ),
            history_line=_pressure_history_line(request.levels),
            constants=tc,
            keep_attrs=keep_attrs,
            allow_derived=True,
            explicit_variables=(variables is not None),
            allow_surface_z_override=(orography_geopotential is not None),
            precomputed_outputs=precomputed_outputs,
            derive_geopotential=_derive_geopotential,
            derive_rh_inputs=_derive_rh_inputs,
            interpolate_rh=lambda rh_ml, _cache: _interpolate_data_array(
                rh_ml,
                request=request,
                chunks=chunks,
                variable_name="",
                keep_attrs=keep_attrs,
                constants=None,
                history_constants=tc,
                auto_stream=auto_stream,
                is_temp=False,
            ),
            rh_native_path="GPRH + PPINIT/PPFLEV/PPQ",
            chunks=chunks,
            auto_stream=auto_stream,
        )

    if source_orography is not None or target_orography is not None:
        raise ValueError(
            "source_orography/target_orography requires a Dataset containing temperature ('t') for APACHE remapping"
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


def pressure_capabilities() -> dict[str, str]:
    """Return the current pressure-level implementation status.

    The status values document which parts are native FULLPOS/Fortran and
    which inputs are only Python-side wrappers.
    """
    return {
        "status": "native",
        "native_backend": "FULLPOS",
        "input_levels": "hybrid model levels",
        "output_levels": "pressure levels",
        "apache_core": "Dataset t/u/v/q",
        "lescale": "explicit opt-in for Dataset t/u/v/q with target_surface_pressure",
    }


def _can_use_apache_coupled(obj: xr.Dataset, selected: tuple[str, ...]) -> bool:
    """Check whether the selected Dataset variables can use native APACHE."""
    t_n, u_n, v_n, q_n = _resolve_core_tuvq_names(obj)
    if t_n is None or u_n is None or v_n is None or q_n is None:
        return False
    required = {t_n, u_n, v_n, q_n}
    return any(name in required for name in selected)


def _detect_apache_work_dtype(obj: xr.Dataset, names: list[str]) -> np.dtype:
    """Use native f32 end-to-end when all APACHE prognostic/tracer inputs are float32."""
    if names and all(np.dtype(obj[name].dtype) == np.float32 for name in names):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _interpolate_pressure_coupled(
    obj: xr.Dataset,
    *,
    selected: tuple[str, ...],
    request: PressureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    target_surface_pressure: xr.DataArray,
    lescale: bool,
    source_orography: xr.DataArray | None = None,
    target_orography: xr.DataArray | None = None,
    pdpblc: float = 0.0,
    use_ctstar: bool | None = None,
    require_all_core: bool = True,
    constants=None,
    auto_stream: bool | None = None,
) -> dict[str, xr.DataArray]:
    """Run native FULLPOS APACHE pressure interpolation for core fields and passive tracers."""
    _vertical_native = _get_vertical_native()

    t_n, u_n, v_n, q_n = _resolve_core_tuvq_names(obj, hybrid_dim=request.hybrid_dim)
    assert t_n is not None
    t, _ = convert_to_si(obj[t_n], "temperature", name=t_n)
    if require_all_core:
        assert u_n is not None and v_n is not None and q_n is not None
        has_uv = True
        has_q = True
    else:
        has_uv = (
            u_n is not None and v_n is not None and (u_n in selected or v_n in selected)
        )
        has_q = q_n is not None and q_n in selected

    active_core: list[str] = []
    if has_uv and u_n is not None and v_n is not None:
        active_core.extend((u_n, v_n))
    if has_q and q_n is not None:
        active_core.append(q_n)
    for name in active_core:
        candidate = obj[name]
        if t.dims != candidate.dims or not shapes_equal(t.shape, candidate.shape):
            raise ValueError(
                f"{t_n} and {name} variables must have matching dimensions and shapes for FULLPOS APACHE"
            )
        _validate_same_coords(t, candidate)

    q_da: xr.DataArray | None = None
    if has_q and q_n is not None:
        q_da, _ = convert_to_si(obj[q_n], "specific_humidity", name=q_n)
    if source_orography is not None:
        source_orography, _ = convert_to_si(
            source_orography, "geopotential", name="source_orography"
        )
    if target_orography is not None:
        target_orography, _ = convert_to_si(
            target_orography, "geopotential", name="target_orography"
        )

    core = (
        {t_n}
        | ({u_n, v_n} if has_uv and u_n is not None and v_n is not None else set())
        | ({q_n} if has_q and q_n is not None else set())
    )
    tracer_names = [
        name
        for name in selected
        if name not in core
        and name in obj.data_vars
        and shapes_equal(obj[name].shape, t.shape)
        and obj[name].dims == t.dims
    ]
    out_names = (
        [t_n]
        + ([u_n, v_n] if has_uv and u_n is not None and v_n is not None else [])
        + ([q_n] if has_q and q_n is not None else [])
        + tracer_names
    )
    templates: dict[str, xr.DataArray] = {name: obj[name] for name in out_names}
    templates[t_n] = t
    if has_q and q_n is not None and q_da is not None:
        templates[q_n] = q_da
    work_dtype = (
        np.dtype(np.float32)
        if (
            out_names
            and all(np.dtype(templates[name].dtype) == np.float32 for name in out_names)
        )
        else np.dtype(np.float64)
    )

    hybrid_dim = request.hybrid_dim
    out_dims = tuple("pressure" if dim == hybrid_dim else str(dim) for dim in t.dims)
    out_shape = tuple(
        request.levels.size if dim == hybrid_dim else t.sizes[dim] for dim in t.dims
    )

    t_sfc_dims = tuple(str(d) for d in t.dims if d != hybrid_dim)
    same_target_ps = target_surface_pressure is request.surface_pressure
    source_ps_da = _align_surface_to_target(
        request.surface_pressure, t_sfc_dims, "surface_pressure"
    )
    target_ps_da = (
        source_ps_da
        if same_target_ps
        else _align_surface_to_target(
            target_surface_pressure, t_sfc_dims, "target_surface_pressure"
        )
    )
    use_927_orog = (
        source_orography is not None
        or target_orography is not None
        or float(pdpblc) != 0.0
    )
    oro1_aligned = (
        None
        if (not use_927_orog or source_orography is None)
        else _align_surface_to_target(source_orography, t_sfc_dims, "source_orography")
    )
    oro2_aligned = (
        None
        if (not use_927_orog or target_orography is None)
        else _align_surface_to_target(target_orography, t_sfc_dims, "target_orography")
    )
    if has_lazy_input(
        *(templates[n] for n in out_names),
        source_ps_da,
        None if same_target_ps else target_ps_da,
        oro1_aligned,
        oro2_aligned,
    ):
        eff_use_ctstar_lazy = (
            bool(use_ctstar)
            if use_ctstar is not None
            else (oro1_aligned is not None or oro2_aligned is not None)
        )
        lazy_arrays = map_lazy_apache_coupled(
            t,
            v_axis=t.dims.index(hybrid_dim),
            u=obj[u_n] if (has_uv and u_n is not None) else None,
            v=obj[v_n] if (has_uv and v_n is not None) else None,
            q=q_da if (has_q and q_n is not None) else None,
            tracers=[obj[n] for n in tracer_names],
            surface_pressure=source_ps_da,
            target_surface_pressure=None if same_target_ps else target_ps_da,
            source_orography=oro1_aligned,
            target_orography=oro2_aligned,
            ak=request.ak,
            bk=request.bk,
            nout=request.levels.size,
            work_dtype=work_dtype,
            target_levels=request.levels,
            lescale=bool(lescale),
            pdpblc=float(pdpblc) if use_927_orog else 0.0,
            use_ctstar=eff_use_ctstar_lazy,
            constants=constants,
        )
        output_values: dict[str, Any] = dict(zip(out_names, lazy_arrays, strict=False))
        selections: list[dict[str, slice]] = []
        single_chunk = True
    else:
        lead_chunks = resolve_leading_chunks_arg(
            chunks, t.dims, vdim=hybrid_dim, label="temperature"
        )
        # ``auto_stream=False`` disables budget-driven slabbing; explicit chunks are still honoured.
        effective_chunks = (
            lead_chunks
            if auto_stream is False
            else _auto_chunks_for_pressure(
                t,
                hybrid_dim=hybrid_dim,
                chunks=lead_chunks,
                bk0=_top_bk0(request.ak, request.bk),
                force_stream=(auto_stream is True),
            )
        )
        selections = list(
            _leading_chunk_selections(t, hybrid_dim=hybrid_dim, chunks=effective_chunks)
        )
        single_chunk = len(selections) == 1
        output_values = (
            {}
            if single_chunk
            else {name: np.empty(out_shape, dtype=work_dtype) for name in out_names}
        )
    for selection in selections:
        t_block = t.isel(selection) if selection else t
        ps_flat = _flatten_surface_columns(_surface_block(source_ps_da, selection))
        if t_block.size == 0:
            if t_block.sizes[hybrid_dim] < 2:
                raise ValueError(
                    f"APACHE pressure interpolation requires nlev >= 2, got {t_block.sizes[hybrid_dim]}"
                )
            validate_hybrid_ab_tolerant(request.ak, request.bk, ps_flat)
        target_ps_flat = (
            ps_flat
            if same_target_ps
            else _flatten_surface_columns(_surface_block(target_ps_da, selection))
        )
        if use_927_orog:
            oro1_flat = (
                None
                if oro1_aligned is None
                else _flatten_surface_columns(_surface_block(oro1_aligned, selection))
            )
            oro2_flat = (
                None
                if oro2_aligned is None
                else _flatten_surface_columns(_surface_block(oro2_aligned, selection))
            )
            eff_pdpblc = float(pdpblc)
        else:
            oro1_flat = None
            oro2_flat = None
            eff_pdpblc = 0.0
        eff_use_ctstar = (
            bool(use_ctstar)
            if use_ctstar is not None
            else (oro1_flat is not None or oro2_flat is not None)
        )

        nt, nu, nv, nq, ntrs = _vertical_native.apache_remap_927(
            _flatten_hybrid_columns(t_block, hybrid_dim, dtype=work_dtype),
            request.ak,
            request.bk,
            ps_flat,
            u=(
                _flatten_hybrid_columns(
                    obj[u_n].isel(selection) if selection else obj[u_n],
                    hybrid_dim,
                    dtype=work_dtype,
                )
                if has_uv and u_n is not None
                else None
            ),
            v=(
                _flatten_hybrid_columns(
                    obj[v_n].isel(selection) if selection else obj[v_n],
                    hybrid_dim,
                    dtype=work_dtype,
                )
                if has_uv and v_n is not None
                else None
            ),
            q=(
                _flatten_hybrid_columns(
                    q_da.isel(selection) if selection else q_da,
                    hybrid_dim,
                    dtype=work_dtype,
                )
                if has_q and q_da is not None
                else None
            ),
            tracers=(
                [
                    _flatten_hybrid_columns(
                        obj[n].isel(selection) if selection else obj[n],
                        hybrid_dim,
                        dtype=work_dtype,
                    )
                    for n in tracer_names
                ]
                or None
            ),
            target_levels=request.levels,
            target_ps=target_ps_flat,
            source_orography=oro1_flat,
            target_orography=oro2_flat,
            enable_lescale=bool(lescale),
            pdpblc=eff_pdpblc,
            use_ctstar=eff_use_ctstar,
            constants=constants,
        )
        pairs: list[tuple[str, np.ndarray]] = [(t_n, nt)]
        if (
            has_uv
            and nu is not None
            and nv is not None
            and u_n is not None
            and v_n is not None
        ):
            pairs.extend([(u_n, nu), (v_n, nv)])
        if has_q and nq is not None and q_n is not None:
            pairs.append((q_n, nq))
        pairs.extend(zip(tracer_names, ntrs, strict=False))
        if single_chunk:
            for name, native_arr in pairs:
                output_values[name] = _unflatten_output_columns(
                    native_arr, t_block, hybrid_dim, request.levels.size
                )
        else:
            target = _output_selection(
                selection, t, hybrid_dim=hybrid_dim, nlevels=request.levels.size
            )
            for name, native_arr in pairs:
                unflat = _unflatten_output_columns(
                    native_arr, t_block, hybrid_dim, request.levels.size
                )
                stitch_target_into(output_values[name], unflat, target)

    history = _pressure_history_line(request.levels)
    apache_attrs = {
        "pressure_units": "Pa",
        "vertical_native_path": "APACHE",
        "vertical_lescale": "enabled" if lescale else "disabled",
    }
    return {
        name: wrap_vertical_target_output(
            templates[name],
            values,
            out_dims,
            "pressure",
            request.levels,
            extra_attrs=apache_attrs,
            history_line=history,
            constants=constants,
            keep_attrs=keep_attrs,
        )
        for name, values in output_values.items()
        if name in selected
    }


def _resolve_target_surface_pressure(
    reference: xr.DataArray,
    source_ps: xr.DataArray,
    *,
    target_surface_pressure,
) -> xr.DataArray:
    """Choose the surface pressure passed to native APACHE/LESCALE."""
    if target_surface_pressure is None:
        return source_ps
    if not is_dataarray(target_surface_pressure):
        raise TypeError(
            "target_surface_pressure must be an xarray.DataArray when using pressure interpolation"
        )
    return _align_surface_pressure(
        reference, _normalize_surface_pressure(target_surface_pressure)
    )


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: PressureRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    constants=None,
    history_constants=None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Dispatch one scalar field to the native pressure PPT/PPQ kernel."""
    return apply_column_pressure_scalar(
        obj,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="pressure",
        levels=request.levels,
        target_pressures_fn=lambda _sel, _ps_b, _ps_f: request.levels,
        get_native=lambda: _get_vertical_native(),
        chunks=chunks,
        variable_name=variable_name,
        keep_attrs=keep_attrs,
        constants=constants,
        history_constants=history_constants
        if history_constants is not None
        else constants,
        auto_stream=auto_stream,
        is_temp=is_temp,
        bk0=_top_bk0(request.ak, request.bk),
        operator_prefix="pressure",
        extra_attrs={"pressure_units": "Pa"},
        history_line=_pressure_history_line(request.levels),
        ppt_kernel_name="pressure_ppt",
        ppq_kernel_name="pressure_ppq",
        leading_chunk_selections_fn=lambda *a, **kw: _leading_chunk_selections(
            *a, **kw
        ),
        lazy_spec=TargetPressureSpec(kind="fixed", levels=request.levels),
    )


def _interpolate_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    request: PressureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch one wind pair to the native pressure PPUV kernel."""
    return apply_column_pressure_wind_pair(
        u,
        v,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="pressure",
        levels=request.levels,
        target_pressures_fn=lambda _sel, _ps_b, _ps_f: request.levels,
        get_native=lambda: _get_vertical_native(),
        chunks=chunks,
        keep_attrs=keep_attrs,
        auto_stream=auto_stream,
        bk0=_top_bk0(request.ak, request.bk),
        operator_name="pressure_ppuv",
        extra_attrs={"pressure_units": "Pa"},
        history_line=_pressure_history_line(request.levels),
        ppuv_kernel_name="pressure_ppuv",
        leading_chunk_selections_fn=lambda *a, **kw: _leading_chunk_selections(
            *a, **kw
        ),
        lazy_spec=TargetPressureSpec(kind="fixed", levels=request.levels),
    )


def _top_bk0(ak: np.ndarray, bk: np.ndarray) -> float:
    """Return top-of-atmosphere bk regardless of whether hybrid levels are reversed."""
    if bk.size == 0:
        return 0.0
    return float(bk[-1]) if hybrid_levels_reversed(ak, bk) else float(bk[0])


def _auto_chunks_for_pressure(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    chunks: dict[str, int] | None,
    bk0: float,
    force_stream: bool = False,
) -> dict[str, int] | None:
    """Choose a memory-bounded leading chunk plan for large or budget-constrained grids."""
    return resolve_auto_chunks_for_vertical(
        obj,
        hybrid_dim=hybrid_dim,
        chunks=chunks,
        bk0=bk0,
        force_stream=force_stream,
    )


def prepare_pressure_request(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    orography_geopotential=None,
) -> PressureRequest:
    """Validate and normalize a hybrid-to-pressure request."""
    normalized_levels = _normalize_pressure_levels(levels)
    reference, selected = validate_hybrid_target_request(
        values,
        target_label="pressure",
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        allow_derived=True,
        allow_surface_z_override=(orography_geopotential is not None),
        check_surface_pressure_type=True,
    )
    hybrid_dim, ak, bk, ps = resolve_hybrid_target_geometry(
        values,
        reference,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
    )
    return PressureRequest(
        levels=normalized_levels,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        variables=selected,
    )


def _normalize_pressure_levels(levels) -> np.ndarray:
    """Normalize target pressure levels before native FULLPOS dispatch."""
    arr = pressure_array_in_pa(levels, ravel=True)
    if arr.size == 0:
        raise ValueError("pressure interpolation requires at least one target level")
    if not np.isfinite(arr).all():
        raise ValueError("pressure levels must be finite")
    if np.any(arr <= 0.0):
        raise ValueError("pressure levels must be positive")
    return arr


def _resolve_hybrid_coefficients(
    obj: xr.DataArray,
    *,
    hybrid_coefficients,
    dataset=None,
    expected_half_levels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve hybrid A/B coefficients [Pa, 1] from explicit input, GRIB metadata, or CF Dataset."""
    resolved = _resolve_hybrid_coeffs_from_context(
        obj,
        hybrid_coefficients=hybrid_coefficients,
        dataset=dataset,
        expected_half_levels=expected_half_levels,
    )
    if resolved is not None:
        return resolved
    raise ValueError(
        "hybrid coefficients are required; pass hybrid_coefficients=... or use a GRIB-backed / CF hybrid Dataset"
    )


def _midlevel_coefficients_from_half_levels(
    ak: np.ndarray,
    bk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse hybrid half-level coefficients to model-level midpoints."""
    ak = np.asarray(ak, dtype=np.float64).reshape(-1)
    bk = np.asarray(bk, dtype=np.float64).reshape(-1)
    if ak.shape != bk.shape:
        raise ValueError(
            "hybrid half-level coefficients must have matching shapes: "
            f"{ak.shape} vs {bk.shape}"
        )
    if ak.size < 2:
        raise ValueError(
            "at least two half levels are required to form one model level"
        )
    return 0.5 * (ak[:-1] + ak[1:]), 0.5 * (bk[:-1] + bk[1:])


def _infer_reference_pressure_from_ak(
    ak: np.ndarray, *, units: str | None = None
) -> float:
    """Infer whether hybrid A coefficients use normalized or pressure units."""
    scale = _pressure_unit_scale_to_pa(units)
    if scale is not None:
        return 1.0 if scale == 1.0 else scale
    ak = np.asarray(ak, dtype=np.float64).reshape(-1)
    if ak.size and float(np.nanmax(np.abs(ak))) > 10.0:
        return 1.0
    return 100000.0
