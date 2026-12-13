from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import append_history

if TYPE_CHECKING:
    import xarray as xr
from ._hybrid import _find_wind_pair_names, _resolve_core_tuvq_names
from ._stream_dispatch import (
    dispatch_scalar_interp,
    dispatch_wind_pair_interp,
    parse_chunks_arg,
    resolve_leading_slab_chunks,
)
from .common import build_vertical_coords
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
    gravity_for_constants,
)
from .pressure import (
    _TargetPressureCache,
    _coefficients_from_source,
    _compute_fpps_target_ps_da,
    _detect_apache_work_dtype,
    _find_hybrid_dim,
    _flatten_hybrid_columns,
    _flatten_surface_columns,
    _get_vertical_native,
    _is_temperature_name,
    _leading_chunk_selections,
    _output_selection,
    _resolve_hybrid_coefficients,
    _resolve_optional_orography,
    _resolve_surface_pressure,
    _select_hybrid_coefficients_for_levels,
    _surface_block,
    _unflatten_output_columns,
    _validate_pressure_data_array,
    _validate_same_coords,
)


@dataclass(frozen=True, slots=True)
class ModelLevelRequest:
    """Validated hybrid-to-model-level request prepared for native FULLPOS."""

    hybrid_dim: str
    source_ak: np.ndarray
    source_bk: np.ndarray
    target_ak: np.ndarray
    target_bk: np.ndarray
    surface_pressure: xr.DataArray
    variables: tuple[str, ...] | None
    target_surface_pressure: xr.DataArray | None = None


def interpolate_to_model_levels(
    values,
    *,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    target_hybrid_coefficients=None,
    target_surface_pressure=None,
    temperature=None,
    specific_humidity=None,
    orography_geopotential=None,
    lescale: bool = False,
    source_orography=None,
    target_orography=None,
    orography_is_geopotential: bool = True,
    pdpblc: float = 0.0,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
):
    """Interpolate hybrid fields to native FULLPOS model-level targets.

    Target model levels are represented by target hybrid half-level
    coefficients. When source and target hybrid coefficients and surface
    pressure coincide, OpenIFS ``CDCONF='M'`` copies model-level fields
    directly without PP-chain interpolation distortion. Otherwise the native
    FULLPOS wrapper computes per-column target full-level pressures and runs
    the PP-chain interpolation. Dataset inputs may also request derived POS
    variables ``"z"``/``"gh"`` (via ``PPGEOP``) and ``"r"``/``"rh"`` (via ``GPRH``).
    """
    tc = coerce_constants(constants)
    g_val = gravity_for_constants(tc)
    request = prepare_model_level_request(
        values,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        target_hybrid_coefficients=target_hybrid_coefficients,
        target_surface_pressure=target_surface_pressure,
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
        if source_selected:
            reference = values[source_selected[0]]
        else:
            reference = next(
                obj for obj in values.data_vars.values() if _find_hybrid_dim(obj) is not None
            )

        t_name, u_name, v_name, q_name = _resolve_core_tuvq_names(values, hybrid_dim=request.hybrid_dim)
        has_orography = source_orography is not None or target_orography is not None
        use_apache_927 = bool(lescale) or has_orography or float(pdpblc) != 0.0
        has_all_tuvq = all(x is not None for x in (t_name, u_name, v_name, q_name))
        if lescale and not has_all_tuvq and not has_orography:
            raise ValueError(
                "lescale=True requires Dataset input containing t, u, v, and q for native FULLPOS APACHE"
            )
        if use_apache_927 and t_name is None:
            raise ValueError(
                "source_orography/target_orography and lescale require temperature ('t') in Dataset for APACHE"
            )

        oro1_da = _resolve_optional_orography(
            reference,
            source_orography,
            orography_is_geopotential=orography_is_geopotential,
            name="source_orography",
            g_val=g_val,
        )
        oro2_da = _resolve_optional_orography(
            reference,
            target_orography,
            orography_is_geopotential=orography_is_geopotential,
            name="target_orography",
            g_val=g_val,
        )
        if oro2_da is not None and oro1_da is None:
            raise ValueError("source_orography is required when target_orography is provided")
        if oro1_da is not None and oro2_da is None:
            oro2_da = oro1_da

        effective_request = request
        if request.target_surface_pressure is None and oro1_da is not None and oro2_da is not None:
            assert t_name is not None
            computed_tps = _compute_fpps_target_ps_da(
                t_da=values[t_name],
                q_da=values[q_name] if q_name is not None else None,
                request_ak=request.source_ak,
                request_bk=request.source_bk,
                hybrid_dim=request.hybrid_dim,
                source_ps=request.surface_pressure,
                oro1=oro1_da,
                oro2=oro2_da,
                constants=tc,
            )
            effective_request = ModelLevelRequest(
                hybrid_dim=request.hybrid_dim,
                source_ak=request.source_ak,
                source_bk=request.source_bk,
                target_ak=request.target_ak,
                target_bk=request.target_bk,
                surface_pressure=request.surface_pressure,
                variables=request.variables,
                target_surface_pressure=computed_tps,
            )

        tp_cache = _TargetPressureCache()
        orog_same = (
            oro1_da is None
            or oro2_da is None
            or np.array_equal(
                np.asarray(oro1_da.values, dtype=np.float64),
                np.asarray(oro2_da.values, dtype=np.float64),
            )
        )
        is_identity = _is_identity_model_level_request(effective_request) and orog_same
        if is_identity:
            _validate_identity_model_level_pressures(effective_request)
        outputs: dict[str, xr.DataArray] = {}
        used: set[str] = set()
        if use_apache_927 and not is_identity:
            apache_outputs = _interpolate_model_levels_apache(
                values,
                selected=source_selected,
                request=effective_request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                lescale=bool(lescale),
                source_orography=oro1_da,
                target_orography=oro2_da,
                pdpblc=float(pdpblc),
                constants=tc,
            )
            for name in source_selected:
                if name in apache_outputs:
                    outputs[name] = apache_outputs[name]
                    used.add(name)
        wind_pair = _find_wind_pair_names(source_selected, used=used)
        if wind_pair is not None:
            u_cand, v_cand = wind_pair
            u_out, v_out = _interpolate_wind_pair(
                values[u_cand],
                values[v_cand],
                request=effective_request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                tp_cache=tp_cache,
                pre_identity=is_identity,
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
                        values, reference, temperature=temperature, chunks=chunks
                    )
                    orog = _resolve_derived_orography(
                        values,
                        temp,
                        orography_geopotential=orography_geopotential,
                        hybrid_dim=effective_request.hybrid_dim,
                    )
                    hum = _resolve_derived_humidity(
                        values,
                        temp,
                        specific_humidity=specific_humidity,
                        chunks=chunks,
                        required=False,
                    )
                    nout = effective_request.target_ak.size - 1
                    ml_levels = np.arange(1, nout + 1, dtype=np.int32)
                    target_ps_da = (
                        effective_request.target_surface_pressure
                        if effective_request.target_surface_pressure is not None
                        else effective_request.surface_pressure
                    )
                    outputs[name] = _compute_derived_geopotential_column_target(
                        temperature=temp,
                        specific_humidity=hum,
                        surface_pressure=effective_request.surface_pressure,
                        orography_geopotential=orog,
                        ak=effective_request.source_ak,
                        bk=effective_request.source_bk,
                        hybrid_dim=effective_request.hybrid_dim,
                        target_dim="model_level",
                        target_name="model_level",
                        levels=ml_levels,
                        target_pressures_fn=lambda sel, _t, _ps, _q, _o: tp_cache.get_or_compute(
                            sel,
                            lambda: _target_full_level_pressures(
                                effective_request, _surface_block(target_ps_da, sel)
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
                        rh_ml = _compute_derived_rh_model_levels(
                            temperature=temp,
                            specific_humidity=hum,
                            surface_pressure=effective_request.surface_pressure,
                            ak=effective_request.source_ak,
                            bk=effective_request.source_bk,
                            hybrid_dim=effective_request.hybrid_dim,
                            chunks=chunks,
                            auto_stream=auto_stream,
                            keep_attrs=keep_attrs,
                            constants=tc,
                        )
                        rh_interp_cache = _interpolate_data_array(
                            rh_ml,
                            request=effective_request,
                            chunks=chunks,
                            variable_name=name,
                            keep_attrs=keep_attrs,
                            tp_cache=tp_cache,
                            pre_identity=is_identity,
                            constants=tc,
                            auto_stream=auto_stream,
                        )
                    base_path = str(rh_interp_cache.attrs.get("vertical_native_path", "PPINIT/PPFLEV/PPQ"))
                    outputs[name] = _finalize_derived_rh_output(
                        rh_interp_cache,
                        var_name=name,
                        native_path=f"GPRH + {base_path}",
                    )
                used.add(name)
                continue
            outputs[name] = _interpolate_data_array(
                values[name],
                request=effective_request,
                chunks=chunks,
                variable_name=name,
                keep_attrs=keep_attrs,
                tp_cache=tp_cache,
                pre_identity=is_identity,
                constants=tc,
                auto_stream=auto_stream,
            )
        out = xr_mod.Dataset(outputs, attrs=dict(values.attrs) if keep_attrs else {})
        if keep_attrs:
            out.attrs = append_history(
                out.attrs,
                format_history_with_constants("fullpos vertical_interpolate target=model_level", tc),
            )
        return out
    if lescale or source_orography is not None or target_orography is not None:
        raise ValueError(
            "source_orography/target_orography and lescale require Dataset input containing 't' for APACHE"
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


def _interpolate_model_levels_apache(
    obj: xr.Dataset,
    *,
    selected: tuple[str, ...],
    request: ModelLevelRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    lescale: bool,
    source_orography: xr.DataArray | None,
    target_orography: xr.DataArray | None,
    pdpblc: float,
    constants=None,
) -> dict[str, xr.DataArray]:
    """Run coupled APACHE (PORO1 != PORO2, LESCALE) directly onto target hybrid levels."""
    _vertical_native = _get_vertical_native()
    hybrid_dim = request.hybrid_dim
    t_n, u_n, v_n, q_n = _resolve_core_tuvq_names(obj, hybrid_dim=hybrid_dim)
    assert t_n is not None
    t = obj[t_n]
    has_uv = u_n is not None and v_n is not None and (u_n in selected or v_n in selected)
    has_q = q_n is not None and q_n in selected
    core = {t_n} | ({u_n, v_n} if has_uv and u_n is not None and v_n is not None else set()) | ({q_n} if has_q and q_n is not None else set())
    tracer_names = [
        name
        for name in selected
        if name not in core and name in obj.data_vars and obj[name].shape == t.shape and obj[name].dims == t.dims
    ]
    nout = request.target_ak.size - 1
    out_dims = tuple("model_level" if dim == hybrid_dim else str(dim) for dim in t.dims)
    out_shape = tuple(nout if dim == hybrid_dim else t.sizes[dim] for dim in t.dims)
    out_names = [t_n] + ([u_n, v_n] if has_uv and u_n is not None and v_n is not None else []) + ([q_n] if has_q and q_n is not None else []) + tracer_names
    work_dtype = _detect_apache_work_dtype(obj, out_names)
    _, lead_chunks = parse_chunks_arg(chunks, hybrid_dim)
    eff_chunks = resolve_leading_slab_chunks(
        t,
        exclude_dims=(hybrid_dim,),
        vdim=hybrid_dim,
        nout=nout,
        n_fields=len(out_names),
        itemsize=work_dtype.itemsize,
        vertical_streaming_supported=False,
        explicit_chunks=lead_chunks,
    )
    selections = list(_leading_chunk_selections(t, hybrid_dim=hybrid_dim, chunks=eff_chunks))
    single_chunk = len(selections) == 1
    output_values = {} if single_chunk else {name: np.empty(out_shape, dtype=work_dtype) for name in out_names}
    tps_da = (
        request.target_surface_pressure
        if request.target_surface_pressure is not None
        else request.surface_pressure
    )
    for selection in selections:
        t_block = t.isel(selection) if selection else t
        ps_flat = _flatten_surface_columns(_surface_block(request.surface_pressure, selection))
        tps_flat = _flatten_surface_columns(_surface_block(tps_da, selection))
        oro1_flat = None if source_orography is None else _flatten_surface_columns(_surface_block(source_orography, selection))
        oro2_flat = None if target_orography is None else _flatten_surface_columns(_surface_block(target_orography, selection))
        nt, nu, nv, nq, ntrs = _vertical_native.apache_remap_927(
            _flatten_hybrid_columns(t_block, hybrid_dim, dtype=work_dtype),
            request.source_ak,
            request.source_bk,
            ps_flat,
            u=_flatten_hybrid_columns(obj[u_n].isel(selection) if selection else obj[u_n], hybrid_dim, dtype=work_dtype) if has_uv and u_n is not None else None,
            v=_flatten_hybrid_columns(obj[v_n].isel(selection) if selection else obj[v_n], hybrid_dim, dtype=work_dtype) if has_uv and v_n is not None else None,
            q=_flatten_hybrid_columns(obj[q_n].isel(selection) if selection else obj[q_n], hybrid_dim, dtype=work_dtype) if has_q and q_n is not None else None,
            tracers=[_flatten_hybrid_columns(obj[n].isel(selection) if selection else obj[n], hybrid_dim, dtype=work_dtype) for n in tracer_names] or None,
            target_ak=request.target_ak,
            target_bk=request.target_bk,
            target_ps=tps_flat,
            source_orography=oro1_flat,
            target_orography=oro2_flat,
            enable_lescale=bool(lescale),
            pdpblc=float(pdpblc),
            use_ctstar=(oro1_flat is not None or oro2_flat is not None),
            constants=constants,
        )
        pairs: list[tuple[str, np.ndarray]] = [(t_n, nt)]
        if has_uv and nu is not None and nv is not None and u_n is not None and v_n is not None:
            pairs.extend([(u_n, nu), (v_n, nv)])
        if has_q and nq is not None and q_n is not None:
            pairs.append((q_n, nq))
        pairs.extend(zip(tracer_names, ntrs))
        if single_chunk:
            for name, native_arr in pairs:
                output_values[name] = _unflatten_output_columns(native_arr, t_block, hybrid_dim, nout)
        else:
            target = _output_selection(selection, t, hybrid_dim=hybrid_dim, nlevels=nout)
            for name, native_arr in pairs:
                output_values[name][target] = _unflatten_output_columns(native_arr, t_block, hybrid_dim, nout)

    outputs: dict[str, xr.DataArray] = {}
    for name, arr in output_values.items():
        if name in selected:
            out = _wrap_model_level_output(
                obj[name],
                arr,
                out_dims,
                nout,
                keep_attrs=keep_attrs,
                native_path="APACHE",
                constants=constants,
            )
            out.attrs["vertical_lescale"] = "enabled" if lescale else "disabled"
            outputs[name] = out
    return outputs


def prepare_model_level_request(
    values,
    *,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    target_hybrid_coefficients=None,
    target_surface_pressure=None,
    orography_geopotential=None,
) -> ModelLevelRequest:
    """Normalize a model-level request before native FULLPOS interpolation."""
    reference, selected = _validate_model_level_request(
        values,
        variables=variables,
        chunks=chunks,
        allow_surface_z_override=(orography_geopotential is not None),
    )
    hybrid_dim = _find_hybrid_dim(reference)
    assert hybrid_dim is not None
    expected_half_levels = reference.sizes[hybrid_dim] + 1
    source_ak, source_bk = _resolve_hybrid_coefficients(
        reference,
        hybrid_coefficients=hybrid_coefficients,
        dataset=values if is_dataset(values) else None,
        expected_half_levels=expected_half_levels,
    )
    source_ak, source_bk = _select_hybrid_coefficients_for_levels(
        reference,
        hybrid_dim=hybrid_dim,
        ak=source_ak,
        bk=source_bk,
        expected_half_levels=expected_half_levels,
    )
    if source_ak.size != expected_half_levels or source_bk.size != expected_half_levels:
        raise ValueError(
            "source hybrid coefficients do not match the input hybrid dimension: "
            f"expected {expected_half_levels} half levels, got {source_ak.size} A and {source_bk.size} B values"
        )
    if target_hybrid_coefficients is None:
        target_ak, target_bk = source_ak.copy(), source_bk.copy()
    else:
        target_ak, target_bk = _coefficients_from_source(target_hybrid_coefficients)
    if target_ak.size != target_bk.size:
        raise ValueError("target hybrid A/B coefficient arrays must have matching lengths")
    if target_ak.size < 2:
        raise ValueError("target hybrid coefficients must contain at least two half levels")
    ps = _resolve_surface_pressure(
        reference,
        surface_pressure=surface_pressure,
        dataset=values if is_dataset(values) else None,
        vertical_dim=hybrid_dim,
    )
    target_ps = (
        None
        if target_surface_pressure is None
        else _resolve_surface_pressure(reference, surface_pressure=target_surface_pressure)
    )
    return ModelLevelRequest(
        hybrid_dim=hybrid_dim,
        source_ak=source_ak,
        source_bk=source_bk,
        target_ak=target_ak,
        target_bk=target_bk,
        surface_pressure=ps,
        variables=selected,
        target_surface_pressure=target_ps,
    )


def _validate_model_level_request(
    values,
    *,
    variables,
    chunks: dict[str, int] | None,
    allow_surface_z_override: bool = False,
) -> tuple[xr.DataArray, tuple[str, ...] | None]:
    """Validate xarray inputs before model-level interpolation."""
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
    raise TypeError("model-level interpolation currently requires xarray DataArray or Dataset input")


def _is_identity_model_level_request(request: ModelLevelRequest) -> bool:
    """Return True when source and target hybrid grids and surface pressures coincide (CDCONF='M')."""
    if not (
        np.array_equal(request.source_ak, request.target_ak)
        and np.array_equal(request.source_bk, request.target_bk)
    ):
        return False
    if request.target_surface_pressure is None:
        return True
    return bool(
        np.array_equal(
            np.asarray(request.surface_pressure.values, dtype=np.float64),
            np.asarray(request.target_surface_pressure.values, dtype=np.float64),
        )
    )


def _validate_identity_model_level_pressures(request: ModelLevelRequest) -> None:
    """Validate surface and full-level pressures before taking the CDCONF='M' identity copy."""
    surface = _flatten_surface_columns(request.surface_pressure)
    if not np.isfinite(surface).all() or np.any(surface <= 0.0):
        raise ValueError("surface pressure must be positive and finite")
    half = request.source_ak[None, :] + surface[:, None] * request.source_bk[None, :]
    full = 0.5 * (half[:, :-1] + half[:, 1:])
    if not np.isfinite(full).all() or np.any(full <= 0.0):
        raise ValueError("source hybrid coefficients produce non-positive or non-finite full-level pressures")


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: ModelLevelRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    pre_identity: bool | None = None,
    constants=None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Dispatch a scalar field to the native model-level PP kernel or CDCONF='M' identity copy."""
    hybrid_dim = request.hybrid_dim
    nout = request.target_ak.size - 1
    out_dims = tuple("model_level" if dim == hybrid_dim else str(dim) for dim in obj.dims)
    is_identity = _is_identity_model_level_request(request) if pre_identity is None else pre_identity
    if is_identity:
        if pre_identity is None:
            _validate_identity_model_level_pressures(request)
        copied = np.asarray(obj.values, dtype=np.float64).copy()
        return _wrap_model_level_output(
            obj,
            copied,
            out_dims,
            nout,
            keep_attrs=keep_attrs,
            native_path="CDCONF=M identity",
            constants=constants,
        )

    _vertical_native = _get_vertical_native()

    is_temp = _is_temperature_name(variable_name, obj)
    if request.target_surface_pressure is not None:
        kernel = _vertical_native.column_pressure_ppt if is_temp else _vertical_native.column_pressure_ppq
        return _apply_native_scalar_column_kernel(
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

    kernel = _vertical_native.hybrid_pressure_ppt if is_temp else _vertical_native.hybrid_pressure_ppq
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
    request: ModelLevelRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    pre_identity: bool | None = None,
    constants=None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native model-level PPUV kernel or CDCONF='M' identity copy."""
    if u.dims != v.dims or u.shape != v.shape:
        raise ValueError("u and v variables must have matching dimensions and shapes for FULLPOS PPUV")
    _validate_same_coords(u, v)
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("model_level" if dim == hybrid_dim else str(dim) for dim in u.dims)
    nout = request.target_ak.size - 1
    is_identity = _is_identity_model_level_request(request) if pre_identity is None else pre_identity
    if is_identity:
        if pre_identity is None:
            _validate_identity_model_level_pressures(request)
        return (
            _wrap_model_level_output(
                u,
                np.asarray(u.values, dtype=np.float64).copy(),
                out_dims,
                nout,
                keep_attrs=keep_attrs,
                native_path="CDCONF=M identity",
                constants=constants,
            ),
            _wrap_model_level_output(
                v,
                np.asarray(v.values, dtype=np.float64).copy(),
                out_dims,
                nout,
                keep_attrs=keep_attrs,
                native_path="CDCONF=M identity",
                constants=constants,
            ),
        )

    _vertical_native = _get_vertical_native()
    tps_da = (
        request.target_surface_pressure
        if request.target_surface_pressure is not None
        else request.surface_pressure
    )

    def _get_tp(sel: dict[str, slice], _ps_b: xr.DataArray, _ps_f: np.ndarray) -> np.ndarray:
        if tp_cache is not None:
            return tp_cache.get_or_compute(
                sel,
                lambda s=sel: _target_full_level_pressures(request, _surface_block(tps_da, s)),
            )
        return _target_full_level_pressures(request, _surface_block(tps_da, sel))

    def _mono(u_b, v_b, ps_b, sel, ps_flat, dt):
        u_flat = _flatten_hybrid_columns(u_b, hybrid_dim, dtype=dt)
        v_flat = _flatten_hybrid_columns(v_b, hybrid_dim, dtype=dt)
        if request.target_surface_pressure is not None:
            return _vertical_native.column_pressure_ppuv(
                u_flat,
                v_flat,
                request.source_ak,
                request.source_bk,
                ps_flat,
                _get_tp(sel, ps_b, ps_flat),
            )
        return _vertical_native.hybrid_pressure_ppuv(
            u_flat,
            v_flat,
            request.source_ak,
            request.source_bk,
            ps_flat,
            request.target_ak,
            request.target_bk,
        )

    u_values, v_values = dispatch_wind_pair_interp(
        u,
        v,
        hybrid_dim=hybrid_dim,
        ak=request.source_ak,
        bk=request.source_bk,
        surface_pressure=request.surface_pressure,
        nout=nout,
        monolithic_fn=_mono,
        target_pressures_fn=_get_tp,
        chunks=chunks,
        auto_stream=auto_stream,
        operator_name="model_level_ppuv",
    )
    return (
        _wrap_model_level_output(u, u_values, out_dims, nout, keep_attrs=keep_attrs, constants=constants),
        _wrap_model_level_output(v, v_values, out_dims, nout, keep_attrs=keep_attrs, constants=constants),
    )


def _apply_native_scalar_column_kernel(
    obj: xr.DataArray,
    *,
    request: ModelLevelRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
    history_constants=None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Apply a native scalar column-pressure kernel when target_surface_pressure differs."""
    assert request.target_surface_pressure is not None
    return _dispatch_model_level_scalar(
        obj,
        request=request,
        chunks=chunks,
        keep_attrs=keep_attrs,
        kernel=kernel,
        use_column_pressures=True,
        tp_cache=tp_cache,
        constants=constants,
        history_constants=history_constants,
        auto_stream=auto_stream,
        is_temp=is_temp,
    )


def _apply_native_scalar_kernel(
    obj: xr.DataArray,
    *,
    request: ModelLevelRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
    history_constants=None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Apply a native scalar model-level kernel block-by-block or via vertical streaming."""
    return _dispatch_model_level_scalar(
        obj,
        request=request,
        chunks=chunks,
        keep_attrs=keep_attrs,
        kernel=kernel,
        use_column_pressures=False,
        tp_cache=tp_cache,
        constants=constants,
        history_constants=history_constants,
        auto_stream=auto_stream,
        is_temp=is_temp,
    )


def _dispatch_model_level_scalar(
    obj: xr.DataArray,
    *,
    request: ModelLevelRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel,
    use_column_pressures: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants=None,
    history_constants=None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    hybrid_dim = request.hybrid_dim
    nout = request.target_ak.size - 1
    out_dims = tuple("model_level" if dim == hybrid_dim else str(dim) for dim in obj.dims)
    eff_temp = is_temp if is_temp is not None else (constants is not None)
    mode = "ppt" if eff_temp else "ppq"
    tps_da = (
        request.target_surface_pressure
        if (use_column_pressures and request.target_surface_pressure is not None)
        else request.surface_pressure
    )

    def _get_tp(sel: dict[str, slice], _ps_b: xr.DataArray, _ps_f: np.ndarray) -> np.ndarray:
        if tp_cache is not None:
            return tp_cache.get_or_compute(
                sel,
                lambda s=sel: _target_full_level_pressures(request, _surface_block(tps_da, s)),
            )
        return _target_full_level_pressures(request, _surface_block(tps_da, sel))

    def _mono(block, ps_b, sel, ps_flat, dt):
        flat = _flatten_hybrid_columns(block, hybrid_dim, dtype=dt)
        if use_column_pressures:
            tp = _get_tp(sel, ps_b, ps_flat)
            if constants is not None:
                return kernel(flat, request.source_ak, request.source_bk, ps_flat, tp, constants=constants)
            return kernel(flat, request.source_ak, request.source_bk, ps_flat, tp)
        if constants is not None:
            return kernel(
                flat,
                request.source_ak,
                request.source_bk,
                ps_flat,
                request.target_ak,
                request.target_bk,
                constants=constants,
            )
        return kernel(flat, request.source_ak, request.source_bk, ps_flat, request.target_ak, request.target_bk)

    out_values = dispatch_scalar_interp(
        obj,
        hybrid_dim=hybrid_dim,
        ak=request.source_ak,
        bk=request.source_bk,
        surface_pressure=request.surface_pressure,
        nout=nout,
        mode=mode,
        monolithic_fn=_mono,
        target_pressures_fn=_get_tp,
        chunks=chunks,
        auto_stream=auto_stream,
        constants=history_constants if history_constants is not None else constants,
        operator_name=f"model_level_{mode}",
    )
    return _wrap_model_level_output(
        obj,
        out_values,
        out_dims,
        nout,
        keep_attrs=keep_attrs,
        constants=history_constants if history_constants is not None else constants,
    )


def _target_full_level_pressures(
    request: ModelLevelRequest,
    ps: xr.DataArray,
) -> np.ndarray:
    """Compute the native full-level pressures for the target hybrid grid."""
    surface = _flatten_surface_columns(ps)
    half = request.target_ak[None, :] + surface[:, None] * request.target_bk[None, :]
    full = 0.5 * (half[:, :-1] + half[:, 1:])
    if not np.isfinite(full).all() or np.any(full <= 0.0):
        raise ValueError("target hybrid coefficients produce non-positive or non-finite full-level pressures")
    return np.ascontiguousarray(full, dtype=np.float64)


def _wrap_model_level_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    nlevels: int,
    *,
    keep_attrs: bool,
    native_path: str = "PPINIT/PPFLEV/PPQ-PPUV-PPT",
    constants=None,
) -> xr.DataArray:
    """Attach Python-side metadata after native model-level interpolation."""
    coords = build_vertical_coords(
        template,
        dims,
        "model_level",
        np.arange(1, nlevels + 1, dtype=np.int32),
    )
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_target"] = "model_level"
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = native_path
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants("fullpos vertical_interpolate target=model_level", constants),
        )
    xr = import_xarray()
    return xr.DataArray(values, dims=dims, coords=coords, attrs=attrs, name=template.name)
