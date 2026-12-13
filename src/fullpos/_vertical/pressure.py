from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import (
    _DEFAULT_PLANNER_POLICY,
    _resolve_per_worker_budget_bytes,
    get_active_resource_budget,
    resolve_budget_value,
    resolve_planner_policy_dict,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..metadata import append_history

if TYPE_CHECKING:
    import xarray as xr
from ..native import add_native_runtime_dir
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
)
from ._stream_dispatch import (
    dispatch_scalar_interp,
    dispatch_wind_pair_interp,
    parse_chunks_arg,
)
from .common import build_vertical_coords
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
    gravity_for_constants,
)

_VERTICAL_NATIVE_MOD = None
_TP_CACHE_MAX_BYTES = 128 * 1024 * 1024


def _get_vertical_native():
    global _VERTICAL_NATIVE_MOD
    if _VERTICAL_NATIVE_MOD is None:
        add_native_runtime_dir()
        from fullpos import _vertical_native

        _VERTICAL_NATIVE_MOD = _vertical_native
    return _VERTICAL_NATIVE_MOD


class _TargetPressureCache:
    """Bounded per-Dataset cache mapping chunk selection slices to target pressures."""

    __slots__ = ("_entries", "_nbytes")

    def __init__(self) -> None:
        self._entries: dict[tuple, np.ndarray] = {}
        self._nbytes: int = 0

    def get_or_compute(self, selection: dict[str, slice], compute_fn) -> np.ndarray:
        """Return cached target pressures for ``selection`` slices, or compute and admit if within 128 MiB.

        Rationale: avoids recomputing identical horizontal pressure slices across
        multiple variables sharing a Dataset chunk while bounding cache growth by
        ``_TP_CACHE_MAX_BYTES`` (entries beyond the cap run uncached rather than evicting).
        """
        key = tuple((k, v.start, v.stop, v.step) for k, v in selection.items()) if selection else ()
        cached = self._entries.get(key)
        if cached is not None:
            return cached
        arr = compute_fn()
        per_worker_budget = _resolve_per_worker_budget_bytes(get_active_resource_budget())
        max_bytes = (
            min(_TP_CACHE_MAX_BYTES, max(0, per_worker_budget // 4))
            if per_worker_budget is not None
            else _TP_CACHE_MAX_BYTES
        )
        if self._nbytes + arr.nbytes <= max_bytes:
            self._entries[key] = arr
            self._nbytes += arr.nbytes
        return arr


@dataclass(frozen=True, slots=True)
class PressureRequest:
    """Validated hybrid-to-pressure request prepared for a native backend."""

    levels: np.ndarray
    hybrid_dim: str
    ak: np.ndarray
    bk: np.ndarray
    surface_pressure: xr.DataArray
    variables: tuple[str, ...] | None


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
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
):
    """Interpolate hybrid model-level fields to pressure levels with FULLPOS.

    The numerical path uses native ECMWF/OpenIFS FULLPOS vertical routines
    compiled into ``fullpos._vertical_native``. Python only validates xarray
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

    Dataset inputs containing ``t``, ``u``, ``v``, and ``q`` use the native
    ``APACHE`` core for those four variables. Passing ``lescale=True`` enables
    the APACHE LESCALE branch and requires a Dataset with all four variables;
    ``target_surface_pressure`` can provide the ESCALE surface pressure field.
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
        xr_mod = import_xarray()
        from .diagnostics import (
            _compute_derived_rh_model_levels,
            _derived_var_names,
            _finalize_derived_rh_output,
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
                obj for obj in values.data_vars.values() if _find_hybrid_dim(obj) is not None
            )

        t_name, _u_name, _v_name, q_name = _resolve_core_tuvq_names(values, hybrid_dim=request.hybrid_dim)
        has_orography_diff = source_orography is not None or target_orography is not None
        if (lescale or has_orography_diff) and not _can_use_apache_coupled(values, source_selected):
            if has_orography_diff and t_name is not None:
                pass
            else:
                raise ValueError(
                    "lescale=True requires Dataset input containing t, u, v, and q for native FULLPOS APACHE"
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

        if target_surface_pressure is not None:
            target_ps = _resolve_target_surface_pressure(
                reference,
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

        outputs: dict[str, xr.DataArray] = {}
        used: set[str] = set()
        if _can_use_apache_coupled(values, source_selected):
            apache_outputs = _interpolate_pressure_coupled(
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
                require_all_core=True,
                constants=tc,
            )
            for name in source_selected:
                if name in apache_outputs:
                    outputs[name] = apache_outputs[name]
                    used.add(name)
        elif has_orography_diff and t_name is not None:
            apache_outputs = _interpolate_pressure_coupled(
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
                require_all_core=False,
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
                request=request,
                chunks=chunks,
                keep_attrs=keep_attrs,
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
                        hybrid_dim=request.hybrid_dim,
                    )
                    hum = _resolve_derived_humidity(
                        values,
                        temp,
                        specific_humidity=specific_humidity,
                        chunks=chunks,
                        required=False,
                    )
                    outputs[name] = diagnose_geopotential(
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
                else:
                    if rh_interp_cache is None:
                        _vertical_native = _get_vertical_native()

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
                            kernel=_vertical_native.pressure_ppq,
                            constants=None,
                            history_constants=tc,
                            auto_stream=auto_stream,
                        )
                    outputs[name] = _finalize_derived_rh_output(
                        rh_interp_cache,
                        var_name=name,
                        native_path="GPRH + PPINIT/PPFLEV/PPQ",
                    )
                used.add(name)
                continue
            outputs[name] = _interpolate_data_array(
                values[name],
                request=request,
                chunks=chunks,
                variable_name=name,
                keep_attrs=keep_attrs,
                constants=tc,
                auto_stream=auto_stream,
            )
        out = xr_mod.Dataset(outputs, attrs=dict(values.attrs) if keep_attrs else {})
        if keep_attrs:
            out.attrs = append_history(
                out.attrs,
                format_history_with_constants(
                    f"fullpos vertical_interpolate target=pressure levels={','.join(f'{x:g}' for x in request.levels)}",
                    tc,
                ),
            )
        return out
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
    require_all_core: bool = True,
    constants=None,
) -> dict[str, xr.DataArray]:
    """Run native FULLPOS APACHE pressure interpolation for core fields and passive tracers."""
    _vertical_native = _get_vertical_native()

    t_n, u_n, v_n, q_n = _resolve_core_tuvq_names(obj, hybrid_dim=request.hybrid_dim)
    assert t_n is not None
    t = obj[t_n]
    if require_all_core:
        assert u_n is not None and v_n is not None and q_n is not None
        has_uv = True
        has_q = True
        for name in (u_n, v_n, q_n):
            candidate = obj[name]
            if t.dims != candidate.dims or t.shape != candidate.shape:
                raise ValueError(
                    f"{t_n} and {name} variables must have matching dimensions and shapes for FULLPOS APACHE"
                )
            _validate_same_coords(t, candidate)
    else:
        has_uv = (
            u_n is not None
            and v_n is not None
            and (u_n in selected or v_n in selected)
        )
        has_q = q_n is not None and q_n in selected

    core = {t_n} | ({u_n, v_n} if has_uv and u_n is not None and v_n is not None else set()) | ({q_n} if has_q and q_n is not None else set())
    tracer_names = [
        name
        for name in selected
        if name not in core
        and name in obj.data_vars
        and obj[name].shape == t.shape
        and obj[name].dims == t.dims
    ]
    out_names = (
        [t_n]
        + ([u_n, v_n] if has_uv and u_n is not None and v_n is not None else [])
        + ([q_n] if has_q and q_n is not None else [])
        + tracer_names
    )
    work_dtype = _detect_apache_work_dtype(obj, out_names)

    hybrid_dim = request.hybrid_dim
    out_dims = tuple("pressure" if dim == hybrid_dim else str(dim) for dim in t.dims)
    out_shape = tuple(
        request.levels.size if dim == hybrid_dim else t.sizes[dim] for dim in t.dims
    )

    _, lead_chunks = parse_chunks_arg(chunks, hybrid_dim)
    effective_chunks = _auto_chunks_for_pressure(
        t,
        hybrid_dim=hybrid_dim,
        chunks=lead_chunks,
        bk0=float(request.bk[0]),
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
    same_target_ps = target_surface_pressure is request.surface_pressure
    use_927_orog = (
        source_orography is not None
        or target_orography is not None
        or float(pdpblc) != 0.0
    )
    for selection in selections:
        t_block = t.isel(selection) if selection else t
        ps_flat = _flatten_surface_columns(_surface_block(request.surface_pressure, selection))
        target_ps_flat = (
            ps_flat
            if same_target_ps
            else _flatten_surface_columns(_surface_block(target_surface_pressure, selection))
        )
        if use_927_orog:
            oro1_flat = (
                None
                if source_orography is None
                else _flatten_surface_columns(_surface_block(source_orography, selection))
            )
            oro2_flat = (
                None
                if target_orography is None
                else _flatten_surface_columns(_surface_block(target_orography, selection))
            )
            use_ctstar = oro1_flat is not None or oro2_flat is not None
            eff_pdpblc = float(pdpblc)
        else:
            oro1_flat = None
            oro2_flat = None
            use_ctstar = False
            eff_pdpblc = 0.0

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
                    obj[q_n].isel(selection) if selection else obj[q_n],
                    hybrid_dim,
                    dtype=work_dtype,
                )
                if has_q and q_n is not None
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
            use_ctstar=use_ctstar,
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
                output_values[name] = _unflatten_output_columns(
                    native_arr, t_block, hybrid_dim, request.levels.size
                )
        else:
            target = _output_selection(
                selection, t, hybrid_dim=hybrid_dim, nlevels=request.levels.size
            )
            for name, native_arr in pairs:
                output_values[name][target] = _unflatten_output_columns(
                    native_arr, t_block, hybrid_dim, request.levels.size
                )

    outputs: dict[str, xr.DataArray] = {}
    for name, values in output_values.items():
        if name in selected:
            out = _wrap_pressure_output(
                obj[name],
                values,
                out_dims,
                request.levels,
                keep_attrs=keep_attrs,
                constants=constants,
            )
            out.attrs["vertical_native_path"] = "APACHE"
            out.attrs["vertical_lescale"] = "enabled" if lescale else "disabled"
            outputs[name] = out
    return outputs


def _resolve_optional_orography(
    reference: xr.DataArray,
    orography,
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
    else:
        xr = import_xarray()
        arr = np.asarray(orography, dtype=np.float64)
        if arr.shape == tuple(reference.sizes[d] for d in target_dims):
            da = xr.DataArray(arr, dims=target_dims)
        else:
            spatial_dims = tuple(d for d in target_dims if d != "time")
            if arr.shape == tuple(reference.sizes[d] for d in spatial_dims):
                da = xr.DataArray(arr, dims=spatial_dims)
            else:
                raise ValueError(
                    f"{name} shape {arr.shape} must match {target_dims} or {spatial_dims}"
                )
    if "time" in target_dims and "time" not in da.dims:
        da = da.expand_dims({"time": reference.sizes["time"]})
    da = _align_surface_pressure(reference, da)
    if not orography_is_geopotential:
        da = da * g_val
    return da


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
    constants=None,
) -> xr.DataArray:
    _vertical_native = _get_vertical_native()
    t_flat = _flatten_hybrid_columns(t_da, hybrid_dim)
    q_flat = None if q_da is None else _flatten_hybrid_columns(q_da, hybrid_dim)
    ps_flat = _flatten_surface_columns(source_ps)
    o1_flat = _flatten_surface_columns(oro1)
    o2_flat = _flatten_surface_columns(oro2)
    ps_out = _vertical_native.fpps_terrain_ps(
        t_flat, request_ak, request_bk, ps_flat, o1_flat, o2_flat, q=q_flat, constants=constants
    ).reshape(source_ps.shape)
    xr = import_xarray()
    return xr.DataArray(ps_out, dims=source_ps.dims, coords=source_ps.coords, name="sp")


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
        raise TypeError("target_surface_pressure must be an xarray.DataArray when using pressure interpolation")
    return _align_surface_pressure(reference, _normalize_surface_pressure(target_surface_pressure))


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: PressureRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    constants=None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Dispatch one scalar field to the native pressure PPT/PPQ kernel."""
    _vertical_native = _get_vertical_native()

    is_temp = _is_temperature_name(variable_name, obj)
    kernel = _vertical_native.pressure_ppt if is_temp else _vertical_native.pressure_ppq
    return _apply_native_scalar_kernel(
        obj,
        request=request,
        chunks=chunks,
        keep_attrs=keep_attrs,
        kernel=kernel,
        constants=constants if is_temp else None,
        history_constants=constants,
        auto_stream=auto_stream,
        is_temp=is_temp,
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
    _vertical_native = _get_vertical_native()

    if u.dims != v.dims or u.shape != v.shape:
        raise ValueError("u and v variables must have matching dimensions and shapes for FULLPOS PPUV")
    _validate_same_coords(u, v)
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("pressure" if dim == hybrid_dim else str(dim) for dim in u.dims)
    u_values, v_values = dispatch_wind_pair_interp(
        u,
        v,
        hybrid_dim=hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        nout=request.levels.size,
        monolithic_fn=lambda u_b, v_b, _ps_b, _sel, ps_flat, dt: _vertical_native.pressure_ppuv(
            _flatten_hybrid_columns(u_b, hybrid_dim, dtype=dt),
            _flatten_hybrid_columns(v_b, hybrid_dim, dtype=dt),
            request.ak,
            request.bk,
            ps_flat,
            request.levels,
        ),
        target_pressures_fn=lambda _sel, _ps_b, _ps_f: request.levels,
        chunks=chunks,
        auto_stream=auto_stream,
        bk0=float(request.bk[0]),
        operator_name="pressure_ppuv",
    )
    return (
        _wrap_pressure_output(u, u_values, out_dims, request.levels, keep_attrs=keep_attrs),
        _wrap_pressure_output(v, v_values, out_dims, request.levels, keep_attrs=keep_attrs),
    )


def _apply_native_scalar_kernel(
    obj: xr.DataArray,
    *,
    request: PressureRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel,
    constants=None,
    history_constants=None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Apply one native scalar pressure kernel over leading-dimension or vertical slabs."""
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("pressure" if dim == hybrid_dim else str(dim) for dim in obj.dims)
    eff_temp = is_temp if is_temp is not None else (
        constants is not None or kernel is _get_vertical_native().pressure_ppt
    )
    mode = "ppt" if eff_temp else "ppq"

    def _mono(block, _ps_b, _sel, ps_flat, dt):
        flat = _flatten_hybrid_columns(block, hybrid_dim, dtype=dt)
        if constants is not None:
            return kernel(flat, request.ak, request.bk, ps_flat, request.levels, constants=constants)
        return kernel(flat, request.ak, request.bk, ps_flat, request.levels)

    out_values = dispatch_scalar_interp(
        obj,
        hybrid_dim=hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        nout=request.levels.size,
        mode=mode,
        monolithic_fn=_mono,
        target_pressures_fn=lambda _sel, _ps_b, _ps_f: request.levels,
        chunks=chunks,
        auto_stream=auto_stream,
        constants=history_constants if history_constants is not None else constants,
        bk0=float(request.bk[0]),
        operator_name=f"pressure_{mode}",
    )
    return _wrap_pressure_output(
        obj,
        out_values,
        out_dims,
        request.levels,
        keep_attrs=keep_attrs,
        constants=history_constants if history_constants is not None else constants,
    )


_PRESSURE_AUTO_CHUNK_ELEMENTS = 4_000_000
_PRESSURE_AUTO_CHUNK_TARGET_COLS = 65_536


def _probe_system_memory_safe() -> dict[str, Any] | None:
    try:
        from .. import _fullpos_rs

        return dict(_fullpos_rs.probe_system_memory())
    except Exception:
        return None


def _auto_chunks_for_pressure(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    chunks: dict[str, int] | None,
    bk0: float,
) -> dict[str, int] | None:
    """Choose a memory-bounded leading chunk plan for large or budget-constrained grids."""
    if chunks is not None:
        return chunks
    leading_dims = [dim for dim in obj.dims if dim != hybrid_dim]
    if not leading_dims:
        return None

    budget = get_active_resource_budget()
    policy_obj, _ = resolve_planner_policy_dict(None, budget)
    eff_policy = policy_obj if policy_obj is not None else _DEFAULT_PLANNER_POLICY
    per_worker_budget = _resolve_per_worker_budget_bytes(budget)

    nlev = max(1, int(obj.sizes[hybrid_dim]))
    ncol = max(1, int(obj.size) // nlev) if obj.size > 0 else 0
    if ncol <= 1:
        return None
    itemsize = max(1, int(getattr(getattr(obj, "dtype", None), "itemsize", 8)))
    # Working set per column: input slab + float64 copy + output + hydrostatic scratch.
    bytes_per_col = max(1, nlev * max(itemsize, 8) * 3)
    full_working_bytes = ncol * bytes_per_col

    target_cols: int | None = None
    if obj.size > _PRESSURE_AUTO_CHUNK_ELEMENTS and bk0 == 0.0:
        target_cols = _PRESSURE_AUTO_CHUNK_TARGET_COLS

    if per_worker_budget is not None:
        allowed_bytes = max(
            bytes_per_col,
            int(per_worker_budget * float(eff_policy.slab_budget_fraction)),
        )
        if full_working_bytes > allowed_bytes:
            budget_cols = max(1, allowed_bytes // bytes_per_col)
            target_cols = budget_cols if target_cols is None else min(target_cols, budget_cols)

    if budget is not None:
        if budget.vertical_chunk_levels is not None:
            v_levels = max(1, int(budget.vertical_chunk_levels))
            if v_levels < nlev:
                v_cols = max(1, (ncol * v_levels) // nlev)
                target_cols = v_cols if target_cols is None else min(target_cols, v_cols)

        eff_min_bytes = int(
            resolve_budget_value(
                None,
                budget,
                "slab_min_chunk_bytes",
                eff_policy.slab_min_chunk_bytes,
            )
        )
        eff_target_bytes = int(
            resolve_budget_value(
                None,
                budget,
                "slab_target_bytes",
                eff_policy.slab_target_bytes,
            )
        )
        if (
            budget.policy is not None
            or budget.slab_min_chunk_bytes is not None
            or budget.slab_target_bytes is not None
        ) and full_working_bytes > eff_min_bytes:
            p_cols = max(1, eff_target_bytes // bytes_per_col)
            target_cols = p_cols if target_cols is None else min(target_cols, p_cols)

        clamp_low = True if budget.clamp_low_ram is None else bool(budget.clamp_low_ram)
        if clamp_low and eff_policy.low_ram_ceiling_bytes > 0:
            if budget.policy is not None:
                low_cap = max(
                    bytes_per_col,
                    int(eff_policy.low_ram_ceiling_bytes * float(eff_policy.slab_budget_fraction)),
                )
                if full_working_bytes > low_cap:
                    cap_cols = max(1, low_cap // bytes_per_col)
                    target_cols = cap_cols if target_cols is None else min(target_cols, cap_cols)
            if obj.size > _PRESSURE_AUTO_CHUNK_ELEMENTS:
                probe = _probe_system_memory_safe()
                if probe is not None and int(probe.get("total_bytes", 0)) <= eff_policy.low_ram_ceiling_bytes:
                    low_cols = _PRESSURE_AUTO_CHUNK_TARGET_COLS
                    if int(probe.get("available_bytes", 0)) <= eff_policy.ultra_low_ram_ceiling_bytes:
                        low_cols = max(1, _PRESSURE_AUTO_CHUNK_TARGET_COLS // 2)
                    target_cols = low_cols if target_cols is None else min(target_cols, low_cols)

    if target_cols is None or target_cols >= ncol:
        return None

    auto: dict[str, int] = {}
    remaining_inner = 1
    for dim in reversed(leading_dims):
        dim_str = str(dim)
        size = obj.sizes[dim]
        if size * remaining_inner <= target_cols:
            remaining_inner *= size
        else:
            auto[dim_str] = max(1, target_cols // remaining_inner)
            remaining_inner *= auto[dim_str]
    return auto or None


def _leading_chunk_selections(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    chunks: dict[str, int] | None,
):
    """Yield leading-dimension selections without splitting the hybrid column."""
    if chunks is None:
        yield {}
        return
    chunked = []
    for dim in obj.dims:
        if dim == hybrid_dim or dim not in chunks:
            continue
        size = obj.sizes[dim]
        step = int(chunks[dim])
        if step >= size:
            continue
        chunked.append((dim, [slice(start, min(start + step, size)) for start in range(0, size, step)]))
    if not chunked:
        yield {}
        return
    selections: list[dict[str, slice]] = [{}]
    for dim, slices in chunked:
        selections = [dict(sel, **{str(dim): slc}) for sel in selections for slc in slices]
    yield from selections


def _surface_block(ps: xr.DataArray, selection: dict[str, slice]) -> xr.DataArray:
    """Select the matching surface-pressure block for one leading chunk."""
    if not selection:
        return ps
    ps_selection = {dim: value for dim, value in selection.items() if dim in ps.dims}
    return ps.isel(ps_selection) if ps_selection else ps


def _flatten_hybrid_columns(
    obj: xr.DataArray,
    hybrid_dim: str,
    *,
    dtype: np.dtype | type[np.floating] = np.float64,
) -> np.ndarray:
    """Pack hybrid columns into the 2-D C-contiguous layout expected by native FULLPOS."""
    target_dtype = np.dtype(dtype)
    h_axis = obj.dims.index(hybrid_dim)
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    moved = raw if h_axis == raw.ndim - 1 else np.moveaxis(raw, h_axis, -1)
    nlev = raw.shape[h_axis]
    if moved.dtype == target_dtype and moved.flags.c_contiguous:
        return moved.reshape((-1, nlev))
    return np.ascontiguousarray(moved, dtype=target_dtype).reshape((-1, nlev))


def _flatten_surface_columns(ps: xr.DataArray) -> np.ndarray:
    """Pack a surface field into the 1-D C-contiguous float64 layout expected by native FULLPOS."""
    raw = ps.data if isinstance(ps.data, np.ndarray) else np.asarray(ps.values)
    if raw.dtype == np.float64 and raw.flags.c_contiguous:
        return raw.reshape(-1)
    return np.ascontiguousarray(raw, dtype=np.float64).reshape(-1)


def _column_target_pressures(ncol: int, levels: np.ndarray) -> np.ndarray:
    """Broadcast target pressure levels to the C-contiguous `(ncol, nlev_out)` layout."""
    return np.ascontiguousarray(np.broadcast_to(np.asarray(levels, dtype=np.float64), (ncol, levels.size)))


def _unflatten_output_columns(
    native: np.ndarray,
    source_block: xr.DataArray,
    hybrid_dim: str,
    nlevels: int,
) -> np.ndarray:
    """Restore native output columns to the original xarray dimension order without xarray round-trips."""
    h_axis = source_block.dims.index(hybrid_dim)
    shape_other = tuple(s for i, s in enumerate(source_block.shape) if i != h_axis)
    arr = native if isinstance(native, np.ndarray) else np.asarray(native)
    arr = arr.reshape(shape_other + (nlevels,))
    if h_axis == source_block.ndim - 1:
        return arr
    return np.moveaxis(arr, -1, h_axis)


def _output_selection(
    selection: dict[str, slice],
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    nlevels: int,
) -> tuple:
    """Build the output indexer for one leading-dimension selection."""
    return tuple(slice(0, nlevels) if dim == hybrid_dim else selection.get(str(dim), slice(None)) for dim in obj.dims)


def _wrap_pressure_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    levels: np.ndarray,
    *,
    keep_attrs: bool,
    constants=None,
) -> xr.DataArray:
    """Attach Python-side metadata after native pressure interpolation."""
    coords = build_vertical_coords(template, dims, "pressure", levels)
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_target"] = "pressure"
    attrs["vertical_backend"] = "FULLPOS"
    attrs["pressure_units"] = "Pa"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos vertical_interpolate target=pressure levels={','.join(f'{x:g}' for x in levels)}",
                constants,
            ),
        )
    xr = import_xarray()
    return xr.DataArray(values, dims=dims, coords=coords, attrs=attrs, name=template.name)


def _validate_same_coords(a: xr.DataArray, b: xr.DataArray) -> None:
    """Require paired arrays to share identical coordinate values."""
    a_coords = a.coords
    b_coords = b.coords
    for dim in a.dims:
        if dim in a_coords and dim in b_coords and a_coords[dim].ndim == 1:
            av = a_coords[dim].values
            bv = b_coords[dim].values
            if av is bv and np.issubdtype(av.dtype, np.integer):
                continue
            if not np.array_equal(av, bv):
                raise ValueError(f"u and v coordinate {dim!r} must match")


def _is_temperature_name(name: str, obj: xr.DataArray) -> bool:
    """Detect temperature-like variables so native PPT can be selected."""
    short = str(name or obj.attrs.get("GRIB_shortName", "") or obj.name or "").lower()
    return short in {"t", "temperature"}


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
    reference, selected = _validate_pressure_request(
        values,
        levels=normalized_levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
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
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("pressure interpolation requires at least one target level")
    if not np.isfinite(arr).all():
        raise ValueError("pressure levels must be finite")
    if np.any(arr <= 0.0):
        raise ValueError("pressure levels must be positive")
    return arr


def _validate_pressure_request(
    values,
    *,
    levels: np.ndarray,
    variables,
    chunks: dict[str, int] | None,
    surface_pressure,
    allow_surface_z_override: bool = False,
) -> tuple[xr.DataArray, tuple[str, ...] | None]:
    """Validate Python-side inputs before the native pressure kernels run."""
    _ = levels
    if is_dataset(values):
        reference, selected = _validate_pressure_dataset(
            values,
            variables=variables,
            chunks=chunks,
            allow_surface_z_override=allow_surface_z_override,
        )
    elif is_dataarray(values):
        _validate_pressure_data_array(values, chunks=chunks)
        reference = values
        selected = None
    else:
        raise TypeError(
            "pressure interpolation currently requires xarray DataArray or Dataset input"
        )

    if surface_pressure is not None and is_xarray(values) and not is_dataarray(surface_pressure):
        raise TypeError("surface_pressure must be an xarray.DataArray when values is xarray")
    return reference, selected


def _validate_pressure_dataset(
    obj: xr.Dataset,
    *,
    variables,
    chunks: dict[str, int] | None,
    allow_surface_z_override: bool = False,
) -> tuple[xr.DataArray, tuple[str, ...]]:
    """Select dataset variables and validate their native-ready layout."""
    from .diagnostics import _split_dataset_variables

    reference, selected, _derived = _split_dataset_variables(
        obj,
        variables=variables,
        chunks=chunks,
        allow_surface_z_override=allow_surface_z_override,
    )
    return reference, selected


def _validate_pressure_data_array(
    obj: xr.DataArray,
    *,
    chunks: dict[str, int] | None,
    variable_name: str | None = None,
) -> None:
    """Check that one array exposes a supported hybrid dimension for FULLPOS."""
    hybrid_dim = _find_hybrid_dim(obj)
    if chunks is not None:
        if isinstance(chunks, bool):
            raise ValueError("chunks must be a mapping or positive integer, not bool")
        if isinstance(chunks, int):
            if int(chunks) <= 0:
                raise ValueError("chunk sizes must be positive")
        else:
            unknown = set(chunks) - set(obj.dims)
            if unknown:
                raise ValueError(f"chunks contains dimensions not present in object: {sorted(unknown)}")
            for size in chunks.values():
                if isinstance(size, bool) or int(size) <= 0:
                    raise ValueError("chunk sizes must be positive")
    if hybrid_dim is None:
        label = "data array" if variable_name is None else f"variable {variable_name!r}"
        raise ValueError(f"{label} does not have a supported hybrid/model-level dimension")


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
        raise ValueError("at least two half levels are required to form one model level")
    return 0.5 * (ak[:-1] + ak[1:]), 0.5 * (bk[:-1] + bk[1:])


def _infer_reference_pressure_from_ak(ak: np.ndarray, *, units: str | None = None) -> float:
    """Infer whether hybrid A coefficients use normalized or pressure units."""
    scale = _pressure_unit_scale_to_pa(units)
    if scale is not None:
        return 1.0 if scale == 1.0 else scale
    ak = np.asarray(ak, dtype=np.float64).reshape(-1)
    if ak.size and float(np.nanmax(np.abs(ak))) > 10.0:
        return 1.0
    return 100000.0


def _resolve_surface_pressure(
    reference: xr.DataArray,
    *,
    surface_pressure,
    dataset=None,
    vertical_dim: str | None = None,
) -> xr.DataArray:
    """Resolve the surface-pressure field required by native interpolation."""
    ps = surface_pressure
    if ps is None and dataset is not None and is_dataset(dataset):
        ps = _find_surface_pressure_in_dataset(dataset, vertical_dim=vertical_dim)
    if ps is None:
        raise ValueError(
            "surface_pressure is required for pressure interpolation; pass sp/lnsp as an xarray.DataArray"
        )
    ps = _normalize_surface_pressure(ps)
    return _align_surface_pressure(reference, ps)


def _align_surface_pressure(
    reference: xr.DataArray,
    surface_pressure: xr.DataArray,
) -> xr.DataArray:
    """Align surface pressure to the horizontal grid used by the target field."""
    ref = reference
    ps = surface_pressure
    hybrid_dim = _find_hybrid_dim(ref)
    if "time" in ref.dims:
        if "time" not in ps.dims:
            raise ValueError("surface_pressure must include a time dimension when the input field has time")
        same_time = (
            "time" in ps.coords
            and "time" in ref.coords
            and ps.sizes["time"] == ref.sizes["time"]
            and (
                ps.coords["time"].values is ref.coords["time"].values
                or np.array_equal(ps.coords["time"].values, ref.coords["time"].values)
            )
            and ("time" not in ps.indexes or ps.indexes["time"].is_unique)
        )
        if not same_time:
            try:
                ps = ps.sel(time=ref["time"])
            except Exception as exc:
                raise ValueError("surface_pressure time coordinate does not cover the input field times") from exc

    ref_horizontal_dims = tuple(dim for dim in ref.dims if dim != hybrid_dim and dim != "time")
    ps_dims = tuple(dim for dim in ps.dims if dim != "time")
    if ps_dims != ref_horizontal_dims:
        raise ValueError(
            "surface_pressure horizontal dimensions must match the input field after removing the hybrid dimension: "
            f"expected {ref_horizontal_dims}, got {ps_dims}"
        )
    for dim in ps_dims:
        if ps.sizes[dim] != ref.sizes[dim]:
            raise ValueError(
                f"surface_pressure dimension {dim!r} has size {ps.sizes[dim]}, expected {ref.sizes[dim]}"
            )
    target_dims = tuple(dim for dim in ref.dims if dim != hybrid_dim)
    return ps if ps.dims == target_dims else ps.transpose(*target_dims)
