from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..native import get_native_module
from ._hybrid import _coefficients_from_source, _find_hybrid_dim, _resolve_core_tuvq_names
from ._stream_dispatch import (
    TargetPressureCache,
    align_surface_pressure,
    any_dask_input,
    apply_column_pressure_scalar,
    apply_column_pressure_wind_pair,
    dispatch_vertical_target_dataset,
    flatten_block_surface,
    flatten_block_vertical,
    flatten_hybrid_columns,
    flatten_surface_columns,
    is_temperature_name,
    leading_chunk_selections,
    output_selection,
    rechunk_core_dim_lazy,
    resolve_hybrid_target_geometry,
    resolve_leading_chunks_arg,
    resolve_leading_slab_chunks,
    resolve_surface_pressure,
    run_apply_ufunc_vertical,
    slice_aligned,
    unflatten_block_vertical,
    unflatten_output_columns,
    validate_hybrid_target_request,
    wrap_vertical_target_output,
)
from .column_integral import _align_matching_da
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    gravity_for_constants,
)

if TYPE_CHECKING:
    import xarray as xr

_ML_HISTORY_LINE = "fullpos vertical_interpolate target=model_level"
_ML_DEFAULT_EXTRA_ATTRS = {"vertical_native_path": "PPINIT/PPFLEV/PPQ-PPUV-PPT"}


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
        from .diagnostics import (
            _compute_derived_geopotential_column_target,
            _derived_var_names,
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

        oro_ref = values[t_name] if (use_apache_927 and t_name is not None) else reference
        oro1_da = _resolve_optional_orography(
            oro_ref,
            source_orography,
            orography_is_geopotential=orography_is_geopotential,
            name="source_orography",
            g_val=g_val,
        )
        oro2_da = _resolve_optional_orography(
            oro_ref,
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

        orog_same = (
            oro1_da is None
            or oro2_da is None
            or oro1_da is oro2_da
            or (
                not any_dask_input(oro1_da, oro2_da)
                and np.array_equal(
                    np.asarray(oro1_da.values, dtype=np.float64),
                    np.asarray(oro2_da.values, dtype=np.float64),
                )
            )
        )
        is_identity = _is_identity_model_level_request(effective_request) and orog_same
        if is_identity and not any_dask_input(effective_request.surface_pressure):
            _validate_identity_model_level_pressures(effective_request)

        apache_outputs: dict[str, xr.DataArray] = {}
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
                auto_stream=auto_stream,
            )

        def _derive_geopotential(name: str, cache: TargetPressureCache) -> xr.DataArray:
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
            def _geop_tp(sel: dict[str, slice], _t: Any, _ps: Any, _q: Any, _o: Any) -> np.ndarray:
                return cache.get_or_compute(
                    sel,
                    lambda: _target_full_level_pressures(
                        effective_request, slice_aligned(target_ps_da, sel)
                    ),
                )

            return _compute_derived_geopotential_column_target(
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
                target_pressures_fn=_geop_tp,
                chunks=chunks,
                auto_stream=auto_stream,
                height=(name == "gh"),
                var_name=name,
                keep_attrs=keep_attrs,
                constants=tc,
                block_target_pressures_fn=lambda _t_f, _q_f, _ps_f, _o_f, tps_f: _target_full_level_pressures_flat(
                    effective_request, tps_f
                ),
                block_aux_inputs=((target_ps_da, False),),
            )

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
            hybrid_dim=effective_request.hybrid_dim,
            ak=effective_request.source_ak,
            bk=effective_request.source_bk,
            surface_pressure=effective_request.surface_pressure,
            interpolate_scalar=lambda da, name, cache: _interpolate_data_array(
                da,
                request=effective_request,
                chunks=chunks,
                variable_name=name,
                keep_attrs=keep_attrs,
                tp_cache=cache,
                pre_identity=is_identity,
                constants=tc,
                auto_stream=auto_stream,
            ),
            interpolate_wind_pair=lambda u_da, v_da, cache: _interpolate_wind_pair(
                u_da,
                v_da,
                request=effective_request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                tp_cache=cache,
                pre_identity=is_identity,
                constants=tc,
                auto_stream=auto_stream,
            ),
            history_line=_ML_HISTORY_LINE,
            constants=tc,
            keep_attrs=keep_attrs,
            allow_derived=True,
            explicit_variables=(variables is not None),
            allow_surface_z_override=(orography_geopotential is not None),
            precomputed_outputs=apache_outputs,
            derive_geopotential=_derive_geopotential,
            derive_rh_inputs=_derive_rh_inputs,
            interpolate_rh=lambda rh_ml, cache: _interpolate_data_array(
                rh_ml,
                request=effective_request,
                chunks=chunks,
                variable_name="r",
                keep_attrs=keep_attrs,
                tp_cache=cache,
                pre_identity=is_identity,
                constants=tc,
                auto_stream=auto_stream,
            ),
            rh_native_path=lambda da: f"GPRH + {da.attrs.get('vertical_native_path', 'PPINIT/PPFLEV/PPQ')}",
            chunks=chunks,
            auto_stream=auto_stream,
        )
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


def _detect_apache_work_dtype(obj: xr.Dataset, names: list[str]) -> np.dtype[Any]:
    return np.dtype(
        np.float32 if all(obj[n].dtype == np.float32 for n in names if n in obj.data_vars) else np.float64
    )


def _resolve_optional_orography(
    reference: xr.DataArray,
    orography: Any,
    *,
    orography_is_geopotential: bool,
    name: str,
    g_val: float = 9.80665,
) -> xr.DataArray | None:
    if orography is None:
        return None
    hybrid_dim = _find_hybrid_dim(reference)
    target_dims = tuple(dim for dim in reference.dims if dim != hybrid_dim)
    if is_dataarray(orography):
        da = orography
        if set(da.dims) != set(target_dims):
            if not set(da.dims).issubset(set(target_dims)):
                raise ValueError(
                    f"{name} dims {da.dims} must match non-vertical dims {target_dims}"
                )
            for d in da.dims:
                if d != "time" and da.sizes[d] != reference.sizes[d]:
                    raise ValueError(
                        f"{name} dimension {d!r} has size {da.sizes[d]}, expected {reference.sizes[d]}"
                    )
    else:
        xr_mod = import_xarray()
        arr = np.asarray(orography, dtype=np.float64)
        if arr.shape == tuple(reference.sizes[d] for d in target_dims):
            da = xr_mod.DataArray(arr, dims=target_dims)
        else:
            spatial_dims = tuple(d for d in target_dims if d != "time")
            if arr.shape == tuple(reference.sizes[d] for d in spatial_dims):
                da = xr_mod.DataArray(arr, dims=spatial_dims)
            elif (
                1 <= arr.ndim < len(target_dims)
                and arr.shape == tuple(reference.sizes[d] for d in target_dims[-arr.ndim:])
            ):
                da = xr_mod.DataArray(arr, dims=target_dims[-arr.ndim:])
            else:
                raise ValueError(
                    f"{name} shape {arr.shape} must match {target_dims} or {spatial_dims}"
                )
    missing_dims = {d: reference.sizes[d] for d in target_dims if d not in da.dims}
    if missing_dims:
        da = da.expand_dims(missing_dims)
    if da.dims != target_dims and set(da.dims) == set(target_dims):
        da = da.transpose(*target_dims)
    da = align_surface_pressure(reference, da)
    return da if orography_is_geopotential else (da * g_val)


def _align_surface_to_target(
    da: xr.DataArray,
    target_sfc_dims: tuple[str, ...],
    name: str,
) -> xr.DataArray:
    if set(da.dims) != set(target_sfc_dims):
        raise ValueError(
            f"{name} dims {da.dims} must match non-vertical dims {target_sfc_dims}"
        )
    return da if da.dims == target_sfc_dims else da.transpose(*target_sfc_dims)


def _compute_fpps_target_ps_da(
    *,
    t_da: xr.DataArray,
    q_da: xr.DataArray | None,
    request_ak: np.ndarray,
    request_bk: np.ndarray,
    hybrid_dim: str,
    source_ps: xr.DataArray,
    oro1: xr.DataArray,
    oro2: xr.DataArray,
    constants: Any = None,
) -> xr.DataArray:
    xr_mod = import_xarray()
    t_sfc_dims = tuple(str(d) for d in t_da.dims if d != hybrid_dim)
    q_aligned = (
        _align_matching_da(q_da, t_da, hybrid_dim, str(getattr(q_da, "name", None) or "q"), xr_mod)
        if q_da is not None
        else None
    )
    ps_aligned = _align_surface_to_target(source_ps, t_sfc_dims, "surface_pressure")
    oro1_aligned = _align_surface_to_target(oro1, t_sfc_dims, "source_orography")
    oro2_aligned = _align_surface_to_target(oro2, t_sfc_dims, "target_orography")
    if any_dask_input(t_da, q_aligned, ps_aligned, oro1_aligned, oro2_aligned):
        t_in = rechunk_core_dim_lazy(t_da, hybrid_dim)
        q_in = None if q_aligned is None else rechunk_core_dim_lazy(q_aligned, hybrid_dim)
        native = get_native_module()

        def _fpps_block(
            t_b: np.ndarray,
            ps_b: np.ndarray,
            o1_b: np.ndarray,
            o2_b: np.ndarray,
            *rest: np.ndarray,
        ) -> np.ndarray:
            batch_shape = t_b.shape[:-1]
            t_flat = flatten_block_vertical(t_b, batch_shape)
            ps_flat = flatten_block_surface(ps_b, batch_shape)
            o1_flat = flatten_block_surface(o1_b, batch_shape)
            o2_flat = flatten_block_surface(o2_b, batch_shape)
            q_flat = flatten_block_vertical(rest[0], batch_shape) if rest else None
            out_flat = np.asarray(
                native.fpps_terrain_ps(
                    t_flat,
                    request_ak,
                    request_bk,
                    ps_flat,
                    o1_flat,
                    o2_flat,
                    q=q_flat,
                    constants=constants,
                ),
                dtype=ps_aligned.dtype,
            )
            return out_flat.reshape(batch_shape)

        ufunc_args: list[Any] = [t_in, ps_aligned, oro1_aligned, oro2_aligned]
        in_core: list[list[str]] = [[hybrid_dim], [], [], []]
        if q_in is not None:
            ufunc_args.append(q_in)
            in_core.append([hybrid_dim])
        out_da = xr_mod.apply_ufunc(
            _fpps_block,
            *ufunc_args,
            input_core_dims=in_core,
            output_core_dims=[[]],
            dask="parallelized",
            output_dtypes=[ps_aligned.dtype],
            dask_gufunc_kwargs={"allow_rechunk": True},
        )
        if out_da.dims != ps_aligned.dims:
            out_da = out_da.transpose(*ps_aligned.dims)
        return out_da.rename("sp")
    ps_out = get_native_module().fpps_terrain_ps(
        flatten_hybrid_columns(t_da, hybrid_dim),
        request_ak,
        request_bk,
        flatten_surface_columns(ps_aligned),
        flatten_surface_columns(oro1_aligned),
        flatten_surface_columns(oro2_aligned),
        q=None if q_aligned is None else flatten_hybrid_columns(q_aligned, hybrid_dim),
        constants=constants,
    ).reshape(ps_aligned.shape)
    return xr_mod.DataArray(ps_out, dims=ps_aligned.dims, coords=ps_aligned.coords, name="sp")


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
    auto_stream: bool | None = None,
) -> dict[str, xr.DataArray]:
    """Run coupled APACHE (PORO1 != PORO2, LESCALE) directly onto target hybrid levels."""
    xr_mod = import_xarray()
    native = get_native_module()
    hybrid_dim = request.hybrid_dim
    t_n, u_n, v_n, q_n = _resolve_core_tuvq_names(obj, hybrid_dim=hybrid_dim)
    assert t_n is not None
    t = obj[t_n]
    has_uv = u_n is not None and v_n is not None and (u_n in selected or v_n in selected)
    has_q = q_n is not None and q_n in selected
    core = {t_n} | ({u_n, v_n} if has_uv and u_n is not None and v_n is not None else set()) | ({q_n} if has_q and q_n is not None else set())
    u_da = _align_matching_da(obj[u_n], t, hybrid_dim, u_n, xr_mod) if has_uv and u_n is not None else None
    v_da = _align_matching_da(obj[v_n], t, hybrid_dim, v_n, xr_mod) if has_uv and v_n is not None else None
    q_da = _align_matching_da(obj[q_n], t, hybrid_dim, q_n, xr_mod) if has_q and q_n is not None else None
    tracer_names = [
        name
        for name in selected
        if name not in core and name in obj.data_vars
    ]
    tracer_das = {
        name: _align_matching_da(obj[name], t, hybrid_dim, name, xr_mod)
        for name in tracer_names
    }
    aligned_templates: dict[str, xr.DataArray] = {t_n: t}
    if has_uv and u_n is not None and v_n is not None and u_da is not None and v_da is not None:
        aligned_templates[u_n] = u_da
        aligned_templates[v_n] = v_da
    if has_q and q_n is not None and q_da is not None:
        aligned_templates[q_n] = q_da
    aligned_templates.update(tracer_das)

    nout = request.target_ak.size - 1
    out_dims = tuple("model_level" if dim == hybrid_dim else str(dim) for dim in t.dims)
    out_shape = tuple(nout if dim == hybrid_dim else t.sizes[dim] for dim in t.dims)
    out_names = [t_n] + ([u_n, v_n] if has_uv and u_n is not None and v_n is not None else []) + ([q_n] if has_q and q_n is not None else []) + tracer_names
    work_dtype = _detect_apache_work_dtype(obj, out_names)
    t_sfc_dims = tuple(str(d) for d in t.dims if d != hybrid_dim)
    ps_da = _align_surface_to_target(request.surface_pressure, t_sfc_dims, "surface_pressure")
    tps_da = _align_surface_to_target(
        request.target_surface_pressure
        if request.target_surface_pressure is not None
        else request.surface_pressure,
        t_sfc_dims,
        "target_surface_pressure",
    )
    oro1_da = (
        None
        if source_orography is None
        else _align_surface_to_target(source_orography, t_sfc_dims, "source_orography")
    )
    oro2_da = (
        None
        if target_orography is None
        else _align_surface_to_target(target_orography, t_sfc_dims, "target_orography")
    )
    if any_dask_input(
        t, u_da, v_da, q_da, *tracer_das.values(), ps_da, tps_da, oro1_da, oro2_da
    ):
        lazy_arrays = _run_apache_927_lazy(
            t_da=t,
            u_da=u_da,
            v_da=v_da,
            q_da=q_da,
            tracer_das=[tracer_das[n] for n in tracer_names],
            out_names=out_names,
            hybrid_dim=hybrid_dim,
            target_dim="model_level",
            out_dims=out_dims,
            nout=nout,
            work_dtype=work_dtype,
            ak=request.source_ak,
            bk=request.source_bk,
            source_ps_da=ps_da,
            target_ps_da=tps_da,
            oro1_da=oro1_da,
            oro2_da=oro2_da,
            target_ak=request.target_ak,
            target_bk=request.target_bk,
            target_levels=None,
            lescale=bool(lescale),
            pdpblc=float(pdpblc),
            use_ctstar=(oro1_da is not None or oro2_da is not None),
            constants=constants,
            native=native,
        )
        return {
            name: _wrap_model_level_output(
                aligned_templates[name],
                arr,
                out_dims,
                nout,
                keep_attrs=keep_attrs,
                native_path="APACHE",
                extra_attrs={"vertical_lescale": "enabled" if lescale else "disabled"},
                constants=constants,
            )
            for name, arr in lazy_arrays.items()
            if name in selected
        }

    lead_chunks = resolve_leading_chunks_arg(chunks, t.dims, vdim=hybrid_dim, label="temperature")
    # ``auto_stream=False`` disables budget-driven slabbing; explicit chunks are still honoured.
    eff_chunks = (
        lead_chunks
        if (auto_stream is False)
        else resolve_leading_slab_chunks(
            t,
            exclude_dims=(hybrid_dim,),
            vdim=hybrid_dim,
            nout=nout,
            n_fields=len(out_names),
            itemsize=work_dtype.itemsize,
            vertical_streaming_supported=False,
            explicit_chunks=lead_chunks,
        )
    )
    selections = list(leading_chunk_selections(t, hybrid_dim=hybrid_dim, chunks=eff_chunks))
    single_chunk = len(selections) == 1
    output_values = {} if single_chunk else {name: np.empty(out_shape, dtype=work_dtype) for name in out_names}
    for selection in selections:
        t_block = slice_aligned(t, selection)
        ps_flat = flatten_surface_columns(slice_aligned(ps_da, selection))
        tps_flat = flatten_surface_columns(slice_aligned(tps_da, selection))
        oro1_flat = None if oro1_da is None else flatten_surface_columns(slice_aligned(oro1_da, selection))
        oro2_flat = None if oro2_da is None else flatten_surface_columns(slice_aligned(oro2_da, selection))
        nt, nu, nv, nq, ntrs = native.apache_remap_927(
            flatten_hybrid_columns(t_block, hybrid_dim, dtype=work_dtype),
            request.source_ak,
            request.source_bk,
            ps_flat,
            u=flatten_hybrid_columns(slice_aligned(u_da, selection), hybrid_dim, dtype=work_dtype) if u_da is not None else None,
            v=flatten_hybrid_columns(slice_aligned(v_da, selection), hybrid_dim, dtype=work_dtype) if v_da is not None else None,
            q=flatten_hybrid_columns(slice_aligned(q_da, selection), hybrid_dim, dtype=work_dtype) if q_da is not None else None,
            tracers=[flatten_hybrid_columns(slice_aligned(tracer_das[n], selection), hybrid_dim, dtype=work_dtype) for n in tracer_names] or None,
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
                output_values[name] = unflatten_output_columns(native_arr, t_block, hybrid_dim, nout)
        else:
            target = output_selection(selection, t, hybrid_dim=hybrid_dim, nlevels=nout)
            for name, native_arr in pairs:
                output_values[name][target] = unflatten_output_columns(native_arr, t_block, hybrid_dim, nout)

    return {
        name: _wrap_model_level_output(
            aligned_templates[name],
            arr,
            out_dims,
            nout,
            keep_attrs=keep_attrs,
            native_path="APACHE",
            extra_attrs={"vertical_lescale": "enabled" if lescale else "disabled"},
            constants=constants,
        )
        for name, arr in output_values.items()
        if name in selected
    }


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
    reference, selected = validate_hybrid_target_request(
        values,
        target_label="model-level",
        variables=variables,
        chunks=chunks,
        allow_derived=True,
        allow_surface_z_override=(orography_geopotential is not None),
    )
    hybrid_dim, source_ak, source_bk, ps = resolve_hybrid_target_geometry(
        values,
        reference,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        coeff_label="source hybrid coefficients",
    )
    if target_hybrid_coefficients is None:
        target_ak, target_bk = source_ak.copy(), source_bk.copy()
    else:
        target_ak, target_bk = _coefficients_from_source(target_hybrid_coefficients)
    if target_ak.size != target_bk.size:
        raise ValueError("target hybrid A/B coefficient arrays must have matching lengths")
    if target_ak.size < 2:
        raise ValueError("target hybrid coefficients must contain at least two half levels")
    target_ps = (
        None
        if target_surface_pressure is None
        else resolve_surface_pressure(reference, surface_pressure=target_surface_pressure)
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


def _run_apache_927_lazy(
    *,
    t_da: xr.DataArray,
    u_da: xr.DataArray | None,
    v_da: xr.DataArray | None,
    q_da: xr.DataArray | None,
    tracer_das: list[xr.DataArray],
    out_names: list[str],
    hybrid_dim: str,
    target_dim: str,
    out_dims: tuple[str, ...],
    nout: int,
    work_dtype: np.dtype[Any],
    ak: np.ndarray,
    bk: np.ndarray,
    source_ps_da: xr.DataArray,
    target_ps_da: xr.DataArray,
    oro1_da: xr.DataArray | None,
    oro2_da: xr.DataArray | None,
    target_ak: np.ndarray | None,
    target_bk: np.ndarray | None,
    target_levels: np.ndarray | None,
    lescale: bool,
    pdpblc: float,
    use_ctstar: bool,
    constants: Any,
    native: Any,
) -> dict[str, Any]:
    """Run coupled ``apache_remap_927`` lazily via ``xr.apply_ufunc`` for Dask inputs."""
    has_uv = u_da is not None and v_da is not None
    has_q = q_da is not None
    n_tracers = len(tracer_das)
    same_tps = target_ps_da is source_ps_da
    has_oro1 = oro1_da is not None
    has_oro2 = oro2_da is not None

    inputs: list[xr.DataArray] = [t_da]
    core_dims: list[list[str]] = [[hybrid_dim]]
    if has_uv and u_da is not None and v_da is not None:
        inputs.extend([u_da, v_da])
        core_dims.extend([[hybrid_dim], [hybrid_dim]])
    if has_q and q_da is not None:
        inputs.append(q_da)
        core_dims.append([hybrid_dim])
    for tr_da in tracer_das:
        inputs.append(tr_da)
        core_dims.append([hybrid_dim])
    inputs.append(source_ps_da)
    core_dims.append([])
    if not same_tps:
        inputs.append(target_ps_da)
        core_dims.append([])
    if has_oro1 and oro1_da is not None:
        inputs.append(oro1_da)
        core_dims.append([])
    if has_oro2 and oro2_da is not None:
        inputs.append(oro2_da)
        core_dims.append([])

    n_out = len(out_names)

    def _apache_block(*blocks: np.ndarray) -> Any:
        idx = 0
        t_blk = blocks[idx]
        idx += 1
        batch_shape = t_blk.shape[:-1]
        ncol = int(np.prod(batch_shape)) if batch_shape else 1
        if ncol == 0:
            empties = tuple(np.empty((*batch_shape, nout), dtype=work_dtype) for _ in range(n_out))
            return empties[0] if n_out == 1 else empties
        u_blk = v_blk = q_blk = None
        if has_uv:
            u_blk, v_blk = blocks[idx], blocks[idx + 1]
            idx += 2
        if has_q:
            q_blk = blocks[idx]
            idx += 1
        tr_blks = blocks[idx : idx + n_tracers]
        idx += n_tracers
        ps_blk = blocks[idx]
        idx += 1
        tps_blk = ps_blk if same_tps else blocks[idx]
        if not same_tps:
            idx += 1
        o1_blk = blocks[idx] if has_oro1 else None
        if has_oro1:
            idx += 1
        o2_blk = blocks[idx] if has_oro2 else None

        ps_flat = flatten_block_surface(ps_blk, batch_shape)
        tps_flat = ps_flat if same_tps else flatten_block_surface(tps_blk, batch_shape)
        o1_flat = None if o1_blk is None else flatten_block_surface(o1_blk, batch_shape)
        o2_flat = None if o2_blk is None else flatten_block_surface(o2_blk, batch_shape)
        kwargs_927: dict[str, Any] = {
            "u": None if u_blk is None else flatten_block_vertical(u_blk, batch_shape, work_dtype),
            "v": None if v_blk is None else flatten_block_vertical(v_blk, batch_shape, work_dtype),
            "q": None if q_blk is None else flatten_block_vertical(q_blk, batch_shape, work_dtype),
            "tracers": (
                [flatten_block_vertical(b, batch_shape, work_dtype) for b in tr_blks]
                if tr_blks
                else None
            ),
            "target_ps": tps_flat,
            "source_orography": o1_flat,
            "target_orography": o2_flat,
            "enable_lescale": bool(lescale),
            "pdpblc": float(pdpblc),
            "use_ctstar": bool(use_ctstar),
            "constants": constants,
        }
        if target_levels is not None:
            kwargs_927["target_levels"] = target_levels
        else:
            kwargs_927["target_ak"] = target_ak
            kwargs_927["target_bk"] = target_bk
        nt, nu, nv, nq, ntrs = native.apache_remap_927(
            flatten_block_vertical(t_blk, batch_shape, work_dtype),
            ak,
            bk,
            ps_flat,
            **kwargs_927,
        )
        res_list: list[np.ndarray] = [unflatten_block_vertical(nt, batch_shape, nout)]
        if has_uv and nu is not None and nv is not None:
            res_list.append(unflatten_block_vertical(nu, batch_shape, nout))
            res_list.append(unflatten_block_vertical(nv, batch_shape, nout))
        if has_q and nq is not None:
            res_list.append(unflatten_block_vertical(nq, batch_shape, nout))
        res_list.extend(unflatten_block_vertical(arr, batch_shape, nout) for arr in ntrs)
        return res_list[0] if n_out == 1 else tuple(res_list)

    lazy_res = run_apply_ufunc_vertical(
        _apache_block,
        inputs,
        core_dims,
        target_dim=target_dim,
        nout=nout,
        out_dims=out_dims,
        output_dtypes=tuple(work_dtype for _ in range(n_out)),
    )
    res_tuple = (lazy_res,) if n_out == 1 else lazy_res
    return {name: da_out.data for name, da_out in zip(out_names, res_tuple)}


def _is_identity_model_level_request(request: ModelLevelRequest) -> bool:
    """Return True when source and target hybrid grids and surface pressures coincide (CDCONF='M')."""
    if not (
        np.array_equal(request.source_ak, request.target_ak)
        and np.array_equal(request.source_bk, request.target_bk)
    ):
        return False
    if request.target_surface_pressure is None:
        return True
    if any_dask_input(request.surface_pressure, request.target_surface_pressure):
        return request.target_surface_pressure is request.surface_pressure
    return bool(
        np.array_equal(
            np.asarray(request.surface_pressure.values, dtype=np.float64),
            np.asarray(request.target_surface_pressure.values, dtype=np.float64),
        )
    )


def _validate_identity_model_level_pressures(request: ModelLevelRequest) -> None:
    """Validate surface and full-level pressures before taking the CDCONF='M' identity copy."""
    surface = flatten_surface_columns(request.surface_pressure)
    if not np.isfinite(surface).all() or np.any(surface <= 0.0):
        raise ValueError("surface pressure must be positive and finite")
    half = request.source_ak[None, :] + surface[:, None] * request.source_bk[None, :]
    full = 0.5 * (half[:, :-1] + half[:, 1:])
    if not np.isfinite(full).all() or np.any(full <= 0.0):
        raise ValueError("source hybrid coefficients produce non-positive or non-finite full-level pressures")


def _lazy_identity_copy(obj: xr.DataArray, request: ModelLevelRequest) -> Any:
    """Lazily validate pressures and copy ``obj`` as float64 for Dask CDCONF='M' identity."""
    out_dims = tuple("model_level" if dim == request.hybrid_dim else str(dim) for dim in obj.dims)
    nout = request.target_ak.size - 1

    def _id_block(val_blk: np.ndarray, ps_blk: np.ndarray) -> np.ndarray:
        batch_shape = val_blk.shape[:-1]
        surface = flatten_block_surface(ps_blk, batch_shape)
        if surface.size:
            if not np.isfinite(surface).all() or np.any(surface <= 0.0):
                raise ValueError("surface pressure must be positive and finite")
            half = request.source_ak[None, :] + surface[:, None] * request.source_bk[None, :]
            full = 0.5 * (half[:, :-1] + half[:, 1:])
            if not np.isfinite(full).all() or np.any(full <= 0.0):
                raise ValueError(
                    "source hybrid coefficients produce non-positive or non-finite full-level pressures"
                )
        return np.asarray(val_blk, dtype=np.float64).copy()

    lazy_out = run_apply_ufunc_vertical(
        _id_block,
        (obj, request.surface_pressure),
        ([request.hybrid_dim], []),
        target_dim="model_level",
        nout=nout,
        out_dims=out_dims,
        output_dtypes=(np.dtype(np.float64),),
    )
    return lazy_out.data


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: ModelLevelRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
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
        if any_dask_input(obj, request.surface_pressure):
            copied: Any = _lazy_identity_copy(obj, request)
        else:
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

    is_temp = is_temperature_name(variable_name, obj)
    return _dispatch_model_level_scalar(
        obj,
        request=request,
        chunks=chunks,
        keep_attrs=keep_attrs,
        use_column_pressures=(request.target_surface_pressure is not None),
        variable_name=variable_name,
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
    tp_cache: TargetPressureCache | None = None,
    pre_identity: bool | None = None,
    constants=None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native model-level PPUV kernel or CDCONF='M' identity copy."""
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("model_level" if dim == hybrid_dim else str(dim) for dim in u.dims)
    nout = request.target_ak.size - 1
    is_identity = _is_identity_model_level_request(request) if pre_identity is None else pre_identity
    if is_identity:
        if u.dims != v.dims or u.shape != v.shape:
            raise ValueError("u and v variables must have matching dimensions and shapes for FULLPOS PPUV")
        if any_dask_input(u, v, request.surface_pressure):
            u_copy: Any = _lazy_identity_copy(u, request)
            v_copy: Any = _lazy_identity_copy(v, request)
        else:
            if pre_identity is None:
                _validate_identity_model_level_pressures(request)
            u_copy = np.asarray(u.values, dtype=np.float64).copy()
            v_copy = np.asarray(v.values, dtype=np.float64).copy()
        return (
            _wrap_model_level_output(
                u,
                u_copy,
                out_dims,
                nout,
                keep_attrs=keep_attrs,
                native_path="CDCONF=M identity",
                constants=constants,
            ),
            _wrap_model_level_output(
                v,
                v_copy,
                out_dims,
                nout,
                keep_attrs=keep_attrs,
                native_path="CDCONF=M identity",
                constants=constants,
            ),
        )

    tps_da = (
        request.target_surface_pressure
        if request.target_surface_pressure is not None
        else request.surface_pressure
    )
    ml_levels = np.arange(1, nout + 1, dtype=np.int32)
    mono_fn = None
    block_kernel_fn = None
    if request.target_surface_pressure is None:
        ppuv_fn = get_native_module().hybrid_pressure_ppuv

        def _hybrid_ppuv_mono(u_b, v_b, _ps_b, _sel, ps_flat, dt):
            return ppuv_fn(
                flatten_hybrid_columns(u_b, hybrid_dim, dtype=dt),
                flatten_hybrid_columns(v_b, hybrid_dim, dtype=dt),
                request.source_ak,
                request.source_bk,
                ps_flat,
                request.target_ak,
                request.target_bk,
            )

        def _hybrid_ppuv_block(u_flat, v_flat, ps_flat):
            return ppuv_fn(
                u_flat,
                v_flat,
                request.source_ak,
                request.source_bk,
                ps_flat,
                request.target_ak,
                request.target_bk,
            )

        mono_fn = _hybrid_ppuv_mono
        block_kernel_fn = _hybrid_ppuv_block

    return apply_column_pressure_wind_pair(
        u,
        v,
        hybrid_dim=hybrid_dim,
        ak=request.source_ak,
        bk=request.source_bk,
        surface_pressure=request.surface_pressure,
        target_dim="model_level",
        levels=ml_levels,
        target_pressures_fn=lambda sel, _ps_b, _ps_f: _target_full_level_pressures(
            request, slice_aligned(tps_da, sel)
        ),
        get_native=get_native_module,
        chunks=chunks,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        auto_stream=auto_stream,
        operator_name="model_level_ppuv",
        extra_attrs=_ML_DEFAULT_EXTRA_ATTRS,
        history_line=_ML_HISTORY_LINE,
        monolithic_fn=mono_fn,
        block_kernel_fn=block_kernel_fn,
        block_target_pressures_fn=(
            None
            if block_kernel_fn is not None
            else (lambda _ps_f, tps_f: _target_full_level_pressures_flat(request, tps_f))
        ),
        block_aux_inputs=() if block_kernel_fn is not None else ((tps_da, False),),
    )


def _dispatch_model_level_scalar(
    obj: xr.DataArray,
    *,
    request: ModelLevelRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    use_column_pressures: bool,
    kernel: Any = None,
    variable_name: str = "",
    tp_cache: TargetPressureCache | None = None,
    constants=None,
    history_constants=None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    hybrid_dim = request.hybrid_dim
    nout = request.target_ak.size - 1
    ml_levels = np.arange(1, nout + 1, dtype=np.int32)
    eff_temp = is_temperature_name(variable_name, obj) if is_temp is None else bool(is_temp)
    tps_da = (
        request.target_surface_pressure
        if (use_column_pressures and request.target_surface_pressure is not None)
        else request.surface_pressure
    )
    mono_fn = None
    block_kernel_fn = None
    if not use_column_pressures:
        native = get_native_module()
        resolved_kernel = (
            kernel
            if kernel is not None
            else (native.hybrid_pressure_ppt if eff_temp else native.hybrid_pressure_ppq)
        )

        def _hybrid_scalar_mono(block, _ps_b, _sel, ps_flat, dt):
            flat = flatten_hybrid_columns(block, hybrid_dim, dtype=dt)
            if constants is not None:
                return resolved_kernel(
                    flat,
                    request.source_ak,
                    request.source_bk,
                    ps_flat,
                    request.target_ak,
                    request.target_bk,
                    constants=constants,
                )
            return resolved_kernel(
                flat,
                request.source_ak,
                request.source_bk,
                ps_flat,
                request.target_ak,
                request.target_bk,
            )

        def _hybrid_scalar_block(flat, ps_flat):
            if constants is not None:
                return resolved_kernel(
                    flat,
                    request.source_ak,
                    request.source_bk,
                    ps_flat,
                    request.target_ak,
                    request.target_bk,
                    constants=constants,
                )
            return resolved_kernel(
                flat,
                request.source_ak,
                request.source_bk,
                ps_flat,
                request.target_ak,
                request.target_bk,
            )

        mono_fn = _hybrid_scalar_mono
        block_kernel_fn = _hybrid_scalar_block

    return apply_column_pressure_scalar(
        obj,
        hybrid_dim=hybrid_dim,
        ak=request.source_ak,
        bk=request.source_bk,
        surface_pressure=request.surface_pressure,
        target_dim="model_level",
        levels=ml_levels,
        target_pressures_fn=lambda sel, _ps_b, _ps_f: _target_full_level_pressures(
            request, slice_aligned(tps_da, sel)
        ),
        get_native=get_native_module,
        chunks=chunks,
        variable_name=variable_name,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        history_constants=history_constants if history_constants is not None else constants,
        auto_stream=auto_stream,
        is_temp=eff_temp,
        operator_prefix="model_level",
        extra_attrs=_ML_DEFAULT_EXTRA_ATTRS,
        history_line=_ML_HISTORY_LINE,
        kernel=kernel,
        monolithic_fn=mono_fn,
        block_kernel_fn=block_kernel_fn,
        block_target_pressures_fn=(
            None
            if block_kernel_fn is not None
            else (lambda _ps_f, tps_f: _target_full_level_pressures_flat(request, tps_f))
        ),
        block_aux_inputs=() if block_kernel_fn is not None else ((tps_da, False),),
    )


def _target_full_level_pressures_flat(
    request: ModelLevelRequest,
    surface: np.ndarray,
) -> np.ndarray:
    """Compute the native full-level pressures for the target hybrid grid from flat surface pressure."""
    half = request.target_ak[None, :] + surface[:, None] * request.target_bk[None, :]
    full = 0.5 * (half[:, :-1] + half[:, 1:])
    if not np.isfinite(full).all() or np.any(full <= 0.0):
        raise ValueError("target hybrid coefficients produce non-positive or non-finite full-level pressures")
    return np.ascontiguousarray(full, dtype=np.float64)


def _target_full_level_pressures(
    request: ModelLevelRequest,
    ps: xr.DataArray,
) -> np.ndarray:
    """Compute the native full-level pressures for the target hybrid grid."""
    return _target_full_level_pressures_flat(request, flatten_surface_columns(ps))


def _wrap_model_level_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    nlevels: int,
    *,
    keep_attrs: bool,
    native_path: str = "PPINIT/PPFLEV/PPQ-PPUV-PPT",
    extra_attrs: dict[str, Any] | None = None,
    constants=None,
) -> xr.DataArray:
    """Attach Python-side metadata after native model-level interpolation."""
    merged_attrs: dict[str, Any] = {"vertical_native_path": native_path}
    if extra_attrs:
        merged_attrs.update(extra_attrs)
    return wrap_vertical_target_output(
        template,
        values,
        dims,
        "model_level",
        np.arange(1, nlevels + 1, dtype=np.int32),
        extra_attrs=merged_attrs,
        history_line=_ML_HISTORY_LINE,
        constants=constants,
        keep_attrs=keep_attrs,
    )
