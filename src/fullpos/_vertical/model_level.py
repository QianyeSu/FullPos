from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._column_layout import stitch_target_into
from .._units import convert_to_si
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray, is_dataset
from ..errors import FullposDimensionError
from ..native import get_native_module
from ._hybrid import (
    _coefficients_from_source,
    _find_hybrid_dim,
    _resolve_core_tuvq_names,
    compute_target_full_level_pressures_tolerant,
    validate_hybrid_ab_tolerant,
)
from ._lazy_blocks import (
    TargetPressureSpec,
    has_lazy_input,
    map_lazy_apache_coupled,
    map_lazy_fpps_terrain_ps,
    map_lazy_model_level_identity,
)
from ._shape_utils import dim_sizes_equal, is_unknown_size, shapes_equal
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
    resolve_hybrid_target_geometry,
    resolve_leading_chunks_arg,
    resolve_leading_slab_chunks,
    resolve_surface_pressure,
    slice_aligned,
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
                obj
                for obj in values.data_vars.values()
                if _find_hybrid_dim(obj) is not None
            )

        t_name, u_name, v_name, q_name = _resolve_core_tuvq_names(
            values, hybrid_dim=request.hybrid_dim
        )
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

        oro_ref = (
            values[t_name] if (use_apache_927 and t_name is not None) else reference
        )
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
            raise ValueError(
                "source_orography is required when target_orography is provided"
            )
        if oro1_da is not None and oro2_da is None:
            oro2_da = oro1_da

        effective_request = request
        if (
            request.target_surface_pressure is None
            and oro1_da is not None
            and oro2_da is not None
        ):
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
                not has_lazy_input(oro1_da, oro2_da)
                and np.array_equal(
                    np.asarray(oro1_da.values, dtype=np.float64),
                    np.asarray(oro2_da.values, dtype=np.float64),
                )
            )
        )
        is_identity = _is_identity_model_level_request(effective_request) and orog_same
        if is_identity and not has_lazy_input(effective_request.surface_pressure):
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

            def _geop_tp(
                sel: dict[str, slice], _t: Any, _ps: Any, _q: Any, _o: Any
            ) -> np.ndarray:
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
                lazy_spec=TargetPressureSpec(
                    kind="model_level_column",
                    target_ak=effective_request.target_ak,
                    target_bk=effective_request.target_bk,
                ),
                lazy_aux=((target_ps_da, False),),
                tp_cache=cache,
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
            rh_native_path=lambda da: (
                f"GPRH + {da.attrs.get('vertical_native_path', 'PPINIT/PPFLEV/PPQ')}"
            ),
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
        np.float32
        if all(obj[n].dtype == np.float32 for n in names if n in obj.data_vars)
        else np.float64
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
    orography, _ = convert_to_si(
        orography,
        "geopotential" if orography_is_geopotential else "height",
        name=name,
    )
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
                if d != "time" and not dim_sizes_equal(da.sizes[d], reference.sizes[d]):
                    raise ValueError(
                        f"{name} dimension {d!r} has size {da.sizes[d]}, expected {reference.sizes[d]}"
                    )
    else:
        xr_mod = import_xarray()
        arr: Any = (
            orography
            if is_dask_array(orography)
            else np.asarray(orography, dtype=np.float64)
        )
        target_shape = tuple(reference.sizes[d] for d in target_dims)
        if shapes_equal(tuple(arr.shape), target_shape):
            da = xr_mod.DataArray(arr, dims=target_dims)
        else:
            spatial_dims = tuple(d for d in target_dims if d != "time")
            spatial_shape = tuple(reference.sizes[d] for d in spatial_dims)
            if shapes_equal(tuple(arr.shape), spatial_shape):
                da = xr_mod.DataArray(arr, dims=spatial_dims)
            elif 1 <= arr.ndim < len(target_dims) and shapes_equal(
                tuple(arr.shape),
                tuple(reference.sizes[d] for d in target_dims[-arr.ndim :]),
            ):
                da = xr_mod.DataArray(arr, dims=target_dims[-arr.ndim :])
            else:
                raise ValueError(
                    f"{name} shape {arr.shape} must match {target_dims} or {spatial_dims}"
                )
    missing_dims: dict[Any, Any] = {}
    for d in target_dims:
        if d in da.dims:
            continue
        if is_unknown_size(reference.sizes[d]):
            raise FullposDimensionError(
                f"cannot expand {name} along dimension {d!r} with unknown (nan) Dask chunk size; "
                "call .compute_chunk_sizes() on the input first"
            )
        missing_dims[d] = reference.sizes[d]
    if missing_dims:
        da = da.expand_dims(missing_dims)
    if da.dims != target_dims and set(da.dims) == set(target_dims):
        da = da.transpose(*target_dims)
    da = align_surface_pressure(reference, da)
    if orography_is_geopotential:
        return da
    scaled = da * g_val
    if is_dataarray(scaled):
        attrs = dict(da.attrs)
        if "units" in attrs:
            attrs["units"] = "m2 s-2"
        scaled.attrs = attrs
    return scaled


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
    t_da, _ = convert_to_si(t_da, "temperature", name="temperature")
    if q_da is not None:
        q_da, _ = convert_to_si(q_da, "specific_humidity", name="specific_humidity")
    oro1, _ = convert_to_si(oro1, "geopotential", name="source_orography")
    oro2, _ = convert_to_si(oro2, "geopotential", name="target_orography")
    t_sfc_dims = tuple(str(d) for d in t_da.dims if d != hybrid_dim)
    q_aligned = (
        _align_matching_da(
            q_da, t_da, hybrid_dim, str(getattr(q_da, "name", None) or "q"), xr_mod
        )
        if q_da is not None
        else None
    )
    ps_aligned = _align_surface_to_target(source_ps, t_sfc_dims, "surface_pressure")
    oro1_aligned = _align_surface_to_target(oro1, t_sfc_dims, "source_orography")
    oro2_aligned = _align_surface_to_target(oro2, t_sfc_dims, "target_orography")
    if has_lazy_input(t_da, q_aligned, ps_aligned, oro1_aligned, oro2_aligned):
        ps_out: Any = map_lazy_fpps_terrain_ps(
            t_da,
            v_axis=t_da.dims.index(hybrid_dim),
            q=q_aligned,
            surface_pressure=ps_aligned,
            source_orography=oro1_aligned,
            target_orography=oro2_aligned,
            ak=request_ak,
            bk=request_bk,
            constants=constants,
        )
    else:
        ps_flat = flatten_surface_columns(ps_aligned)
        if t_da.size == 0:
            if t_da.sizes[hybrid_dim] < 2:
                raise ValueError(
                    f"fpps_terrain_ps requires nlev >= 2, got {t_da.sizes[hybrid_dim]}"
                )
            validate_hybrid_ab_tolerant(request_ak, request_bk, ps_flat)
        in_dtype = (
            np.dtype(np.float32)
            if t_da.dtype == np.float32
            and (q_aligned is None or q_aligned.dtype == np.float32)
            else np.dtype(np.float64)
        )
        ps_out = (
            get_native_module()
            .fpps_terrain_ps(
                flatten_hybrid_columns(t_da, hybrid_dim, dtype=in_dtype),
                request_ak,
                request_bk,
                ps_flat,
                flatten_surface_columns(oro1_aligned),
                flatten_surface_columns(oro2_aligned),
                q=None
                if q_aligned is None
                else flatten_hybrid_columns(q_aligned, hybrid_dim, dtype=in_dtype),
                constants=constants,
            )
            .reshape(ps_aligned.shape)
        )
    return xr_mod.DataArray(
        ps_out, dims=ps_aligned.dims, coords=ps_aligned.coords, name="sp"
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
    auto_stream: bool | None = None,
) -> dict[str, xr.DataArray]:
    """Run coupled APACHE (PORO1 != PORO2, LESCALE) directly onto target hybrid levels."""
    xr_mod = import_xarray()
    native = get_native_module()
    hybrid_dim = request.hybrid_dim
    t_n, u_n, v_n, q_n = _resolve_core_tuvq_names(obj, hybrid_dim=hybrid_dim)
    assert t_n is not None
    t, _ = convert_to_si(obj[t_n], "temperature", name=t_n)
    has_uv = (
        u_n is not None and v_n is not None and (u_n in selected or v_n in selected)
    )
    has_q = q_n is not None and q_n in selected
    core = (
        {t_n}
        | ({u_n, v_n} if has_uv and u_n is not None and v_n is not None else set())
        | ({q_n} if has_q and q_n is not None else set())
    )
    u_da = (
        _align_matching_da(obj[u_n], t, hybrid_dim, u_n, xr_mod)
        if has_uv and u_n is not None
        else None
    )
    v_da = (
        _align_matching_da(obj[v_n], t, hybrid_dim, v_n, xr_mod)
        if has_uv and v_n is not None
        else None
    )
    q_da = (
        _align_matching_da(obj[q_n], t, hybrid_dim, q_n, xr_mod)
        if has_q and q_n is not None
        else None
    )
    if q_da is not None and q_n is not None:
        q_da, _ = convert_to_si(q_da, "specific_humidity", name=q_n)
    if source_orography is not None:
        source_orography, _ = convert_to_si(
            source_orography, "geopotential", name="source_orography"
        )
    if target_orography is not None:
        target_orography, _ = convert_to_si(
            target_orography, "geopotential", name="target_orography"
        )
    tracer_names = [
        name for name in selected if name not in core and name in obj.data_vars
    ]
    tracer_das = {
        name: _align_matching_da(obj[name], t, hybrid_dim, name, xr_mod)
        for name in tracer_names
    }
    aligned_templates: dict[str, xr.DataArray] = {t_n: t}
    if (
        has_uv
        and u_n is not None
        and v_n is not None
        and u_da is not None
        and v_da is not None
    ):
        aligned_templates[u_n] = u_da
        aligned_templates[v_n] = v_da
    if has_q and q_n is not None and q_da is not None:
        aligned_templates[q_n] = q_da
    aligned_templates.update(tracer_das)

    nout = request.target_ak.size - 1
    out_dims = tuple("model_level" if dim == hybrid_dim else str(dim) for dim in t.dims)
    out_shape = tuple(nout if dim == hybrid_dim else t.sizes[dim] for dim in t.dims)
    out_names = (
        [t_n]
        + ([u_n, v_n] if has_uv and u_n is not None and v_n is not None else [])
        + ([q_n] if has_q and q_n is not None else [])
        + tracer_names
    )
    work_dtype = np.dtype(
        np.float32
        if all(
            aligned_templates[n].dtype == np.float32
            for n in out_names
            if n in aligned_templates
        )
        else np.float64
    )
    t_sfc_dims = tuple(str(d) for d in t.dims if d != hybrid_dim)
    ps_da = _align_surface_to_target(
        request.surface_pressure, t_sfc_dims, "surface_pressure"
    )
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
    if has_lazy_input(
        t,
        u_da,
        v_da,
        q_da,
        *tracer_das.values(),
        ps_da,
        tps_da,
        oro1_da,
        oro2_da,
    ):
        same_tps = request.target_surface_pressure is None or (
            request.target_surface_pressure is request.surface_pressure
        )
        lazy_arrays = map_lazy_apache_coupled(
            t,
            v_axis=t.dims.index(hybrid_dim),
            u=u_da,
            v=v_da,
            q=q_da,
            tracers=[tracer_das[n] for n in tracer_names],
            surface_pressure=ps_da,
            target_surface_pressure=None if same_tps else tps_da,
            source_orography=oro1_da,
            target_orography=oro2_da,
            ak=request.source_ak,
            bk=request.source_bk,
            nout=nout,
            work_dtype=work_dtype,
            target_ak=request.target_ak,
            target_bk=request.target_bk,
            lescale=bool(lescale),
            pdpblc=float(pdpblc),
            use_ctstar=(oro1_da is not None or oro2_da is not None),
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
                force_stream=(auto_stream is True),
            )
        )
        selections = list(
            leading_chunk_selections(t, hybrid_dim=hybrid_dim, chunks=eff_chunks)
        )
        single_chunk = len(selections) == 1
        output_values = (
            {}
            if single_chunk
            else {name: np.empty(out_shape, dtype=work_dtype) for name in out_names}
        )
    for selection in selections:
        t_block = slice_aligned(t, selection)
        ps_flat = flatten_surface_columns(slice_aligned(ps_da, selection))
        tps_flat = flatten_surface_columns(slice_aligned(tps_da, selection))
        if t_block.size == 0:
            if t_block.sizes[hybrid_dim] < 2:
                raise ValueError(
                    f"APACHE model-level interpolation requires nlev >= 2, got {t_block.sizes[hybrid_dim]}"
                )
            validate_hybrid_ab_tolerant(request.source_ak, request.source_bk, ps_flat)
            validate_hybrid_ab_tolerant(request.target_ak, request.target_bk, tps_flat)
        oro1_flat = (
            None
            if oro1_da is None
            else flatten_surface_columns(slice_aligned(oro1_da, selection))
        )
        oro2_flat = (
            None
            if oro2_da is None
            else flatten_surface_columns(slice_aligned(oro2_da, selection))
        )
        nt, nu, nv, nq, ntrs = native.apache_remap_927(
            flatten_hybrid_columns(t_block, hybrid_dim, dtype=work_dtype),
            request.source_ak,
            request.source_bk,
            ps_flat,
            u=flatten_hybrid_columns(
                slice_aligned(u_da, selection), hybrid_dim, dtype=work_dtype
            )
            if u_da is not None
            else None,
            v=flatten_hybrid_columns(
                slice_aligned(v_da, selection), hybrid_dim, dtype=work_dtype
            )
            if v_da is not None
            else None,
            q=flatten_hybrid_columns(
                slice_aligned(q_da, selection), hybrid_dim, dtype=work_dtype
            )
            if q_da is not None
            else None,
            tracers=[
                flatten_hybrid_columns(
                    slice_aligned(tracer_das[n], selection),
                    hybrid_dim,
                    dtype=work_dtype,
                )
                for n in tracer_names
            ]
            or None,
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
                output_values[name] = unflatten_output_columns(
                    native_arr, t_block, hybrid_dim, nout
                )
        else:
            target = output_selection(selection, t, hybrid_dim=hybrid_dim, nlevels=nout)
            for name, native_arr in pairs:
                unflat = unflatten_output_columns(native_arr, t_block, hybrid_dim, nout)
                stitch_target_into(output_values[name], unflat, target)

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
        raise ValueError(
            "target hybrid A/B coefficient arrays must have matching lengths"
        )
    if target_ak.size < 2:
        raise ValueError(
            "target hybrid coefficients must contain at least two half levels"
        )
    target_ps = (
        None
        if target_surface_pressure is None
        else resolve_surface_pressure(
            reference, surface_pressure=target_surface_pressure
        )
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


def _is_identity_model_level_request(request: ModelLevelRequest) -> bool:
    """Return True when source and target hybrid grids and surface pressures coincide (CDCONF='M')."""
    if not (
        np.array_equal(request.source_ak, request.target_ak)
        and np.array_equal(request.source_bk, request.target_bk)
    ):
        return False
    if request.target_surface_pressure is None or (
        request.target_surface_pressure is request.surface_pressure
    ):
        return True
    if has_lazy_input(request.surface_pressure, request.target_surface_pressure):
        return False
    return bool(
        np.array_equal(
            np.asarray(request.surface_pressure.values, dtype=np.float64),
            np.asarray(request.target_surface_pressure.values, dtype=np.float64),
        )
    )


def _validate_identity_model_level_pressures(request: ModelLevelRequest) -> None:
    """Validate source ``(ak, bk)`` monotonicity before taking the CDCONF='M' identity copy."""
    surface = flatten_surface_columns(request.surface_pressure)
    validate_hybrid_ab_tolerant(request.source_ak, request.source_bk, surface)


def _output_dtype(dtype: Any) -> np.dtype[Any]:
    """Preserve float32 outputs; promote all other dtypes to float64."""
    return (
        np.dtype(np.float32) if np.dtype(dtype) == np.float32 else np.dtype(np.float64)
    )


def _identity_copy_masked(
    obj: xr.DataArray,
    *,
    request: ModelLevelRequest,
    validate: bool,
    out_dtype: np.dtype[Any] | None = None,
) -> np.ndarray:
    """Copy ``obj`` for CDCONF='M' identity remapping, masking invalid-``ps`` columns to ``NaN``."""
    v_axis = obj.dims.index(request.hybrid_dim)
    ps_aligned = align_surface_pressure(obj, request.surface_pressure)
    ps_vals = np.asarray(ps_aligned.values, dtype=np.float64)
    if validate:
        invalid = validate_hybrid_ab_tolerant(
            request.source_ak, request.source_bk, ps_vals
        )
    else:
        invalid = (~np.isfinite(ps_vals)) | (ps_vals <= 0.0)
    target_dtype = (
        _output_dtype(obj.dtype) if out_dtype is None else np.dtype(out_dtype)
    )
    copied = np.array(obj.values, dtype=target_dtype, copy=True)
    if np.any(invalid):
        np.copyto(copied, np.nan, where=np.expand_dims(invalid, axis=v_axis))
    return copied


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
    out_dims = tuple(
        "model_level" if dim == hybrid_dim else str(dim) for dim in obj.dims
    )
    is_identity = (
        _is_identity_model_level_request(request)
        if pre_identity is None
        else pre_identity
    )
    if is_identity:
        if has_lazy_input(obj, request.surface_pressure):
            copied: Any = map_lazy_model_level_identity(
                obj,
                v_axis=obj.dims.index(hybrid_dim),
                surface_pressure=request.surface_pressure,
                ak=request.source_ak,
                bk=request.source_bk,
            )
        else:
            copied = _identity_copy_masked(
                obj, request=request, validate=(pre_identity is None)
            )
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
    is_identity = (
        _is_identity_model_level_request(request)
        if pre_identity is None
        else pre_identity
    )
    if is_identity:
        if u.dims != v.dims or not shapes_equal(u.shape, v.shape):
            raise ValueError(
                "u and v variables must have matching dimensions and shapes for FULLPOS PPUV"
            )
        work_dtype = (
            np.dtype(np.float32)
            if (u.dtype == np.float32 and v.dtype == np.float32)
            else np.dtype(np.float64)
        )
        if has_lazy_input(u, v, request.surface_pressure):
            u_copied: Any = map_lazy_model_level_identity(
                u,
                v_axis=u.dims.index(hybrid_dim),
                surface_pressure=request.surface_pressure,
                ak=request.source_ak,
                bk=request.source_bk,
                work_dtype=work_dtype,
            )
            v_copied: Any = map_lazy_model_level_identity(
                v,
                v_axis=v.dims.index(hybrid_dim),
                surface_pressure=request.surface_pressure,
                ak=request.source_ak,
                bk=request.source_bk,
                work_dtype=work_dtype,
            )
        else:
            u_copied = _identity_copy_masked(
                u,
                request=request,
                validate=(pre_identity is None),
                out_dtype=work_dtype,
            )
            v_copied = _identity_copy_masked(
                v,
                request=request,
                validate=False,
                out_dtype=work_dtype,
            )
        return (
            _wrap_model_level_output(
                u,
                u_copied,
                out_dims,
                nout,
                keep_attrs=keep_attrs,
                native_path="CDCONF=M identity",
                constants=constants,
            ),
            _wrap_model_level_output(
                v,
                v_copied,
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

        mono_fn = _hybrid_ppuv_mono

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
        lazy_spec=TargetPressureSpec(
            kind="model_level_hybrid"
            if request.target_surface_pressure is None
            else "model_level_column",
            target_ak=request.target_ak,
            target_bk=request.target_bk,
        ),
        lazy_aux=() if request.target_surface_pressure is None else ((tps_da, False),),
        lazy_kernel_name="hybrid_pressure_ppuv"
        if request.target_surface_pressure is None
        else "column_pressure_ppuv",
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
    eff_temp = (
        is_temperature_name(variable_name, obj) if is_temp is None else bool(is_temp)
    )
    tps_da = (
        request.target_surface_pressure
        if (use_column_pressures and request.target_surface_pressure is not None)
        else request.surface_pressure
    )
    mono_fn = None
    if not use_column_pressures:
        native = get_native_module()
        resolved_kernel = (
            kernel
            if kernel is not None
            else (
                native.hybrid_pressure_ppt if eff_temp else native.hybrid_pressure_ppq
            )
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

        mono_fn = _hybrid_scalar_mono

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
        history_constants=history_constants
        if history_constants is not None
        else constants,
        auto_stream=auto_stream,
        is_temp=eff_temp,
        operator_prefix="model_level",
        extra_attrs=_ML_DEFAULT_EXTRA_ATTRS,
        history_line=_ML_HISTORY_LINE,
        kernel=kernel,
        monolithic_fn=mono_fn,
        lazy_spec=TargetPressureSpec(
            kind="model_level_column" if use_column_pressures else "model_level_hybrid",
            target_ak=request.target_ak,
            target_bk=request.target_bk,
        ),
        lazy_aux=((tps_da, False),) if use_column_pressures else (),
        lazy_kernel_name=(
            ("column_pressure_ppt" if eff_temp else "column_pressure_ppq")
            if use_column_pressures
            else ("hybrid_pressure_ppt" if eff_temp else "hybrid_pressure_ppq")
        ),
    )


def _target_full_level_pressures(
    request: ModelLevelRequest,
    ps: xr.DataArray,
) -> np.ndarray:
    """Compute the native full-level pressures for the target hybrid grid."""
    return compute_target_full_level_pressures_tolerant(
        request.target_ak, request.target_bk, flatten_surface_columns(ps)
    )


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
