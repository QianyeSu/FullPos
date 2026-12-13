from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import append_history

if TYPE_CHECKING:
    import xarray as xr
from ._hybrid import _find_wind_pair_names, _hybrid_aux_var_names
from ._stream_dispatch import dispatch_scalar_interp, dispatch_wind_pair_interp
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
class EtaRequest:
    """Validated hybrid-to-eta request for native FULLPOS ``PPLETA``."""

    levels: np.ndarray
    hybrid_dim: str
    ak: np.ndarray
    bk: np.ndarray
    surface_pressure: xr.DataArray
    variables: tuple[str, ...] | None


def interpolate_to_eta(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    constants: ThermodynamicConstantsLike = None,
    keep_attrs: bool = True,
    auto_stream: bool | None = None,
):
    """Interpolate fields to FULLPOS eta/model-level indexes.

    The target pressures are computed by native OpenIFS/FULLPOS ``PPLETA``
    and ``GPHPRE`` from integer eta level indexes. The resulting per-column
    pressures are then passed to the native ``PPQ``/``PPUV``/``PPT`` kernels.
    Python only validates inputs and shapes around that native boundary.
    """
    tc = coerce_constants(constants)
    request = prepare_eta_request(
        values,
        levels=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        constants=tc,
    )
    if is_dataset(values):
        xr_mod = import_xarray()
        selected = request.variables or tuple(str(k) for k in values.data_vars)
        tp_cache = _TargetPressureCache()
        outputs: dict[str, xr.DataArray] = {}
        used: set[str] = set()
        wind_pair = _find_wind_pair_names(selected, used=used)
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
        for name in selected:
            if name in used:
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
                    f"fullpos vertical_interpolate target=eta levels={','.join(str(int(x)) for x in request.levels)}",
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


def prepare_eta_request(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    constants: ThermodynamicConstantsLike = None,
) -> EtaRequest:
    """Normalize an eta request before the native FULLPOS pressure lookup."""
    coerce_constants(constants)
    normalized_levels = _normalize_eta_levels(levels)
    reference, selected = _validate_eta_request(values, variables=variables, chunks=chunks)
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
    if np.any(normalized_levels > reference.sizes[hybrid_dim]):
        raise ValueError(
            "eta levels are FULLPOS integer model-level indexes and must be in "
            f"1..{reference.sizes[hybrid_dim]}"
        )
    ps = _resolve_surface_pressure(
        reference,
        surface_pressure=surface_pressure,
        dataset=values if is_dataset(values) else None,
        vertical_dim=hybrid_dim,
    )
    return EtaRequest(
        levels=normalized_levels,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        variables=selected,
    )


def _validate_eta_request(
    values,
    *,
    variables,
    chunks: dict[str, int] | None,
) -> tuple[xr.DataArray, tuple[str, ...] | None]:
    """Validate xarray inputs before native eta interpolation."""
    if is_dataset(values):
        if variables is None:
            aux_names = _hybrid_aux_var_names(values)
            selected = [
                str(k)
                for k, da in values.data_vars.items()
                if str(k) not in aux_names and _find_hybrid_dim(da) is not None
            ]
            if not selected:
                selected = [str(k) for k in values.data_vars if str(k) not in aux_names]
        else:
            selected = [str(v) for v in variables]
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        for name in selected:
            _validate_pressure_data_array(values[name], chunks=chunks, variable_name=name)
        return values[selected[0]], tuple(selected)
    if is_dataarray(values):
        _validate_pressure_data_array(values, chunks=chunks)
        return values, None
    raise TypeError("eta interpolation currently requires xarray DataArray or Dataset input")


def _normalize_eta_levels(levels) -> np.ndarray:
    """Normalize eta/model-level indexes before native dispatch."""
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("eta interpolation requires at least one target level")
    if not np.isfinite(arr).all():
        raise ValueError("eta levels must be finite")
    rounded = np.rint(arr)
    if not np.allclose(arr, rounded, rtol=0.0, atol=1.0e-9):
        raise ValueError("eta levels must be integer FULLPOS model-level indexes")
    if np.any(rounded < 1):
        raise ValueError("eta levels must be positive 1-based model-level indexes")
    return rounded.astype(np.int32)


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: EtaRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Dispatch a scalar field to the native eta pressure kernel."""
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
        native_constants=constants if is_temp else None,
        history_constants=constants,
        auto_stream=auto_stream,
        is_temp=is_temp,
    )


def _interpolate_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    request: EtaRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: _TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native eta PPUV kernel."""
    _vertical_native = _get_vertical_native()

    if u.dims != v.dims or u.shape != v.shape:
        raise ValueError("u and v variables must have matching dimensions and shapes for FULLPOS PPUV")
    _validate_same_coords(u, v)
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("eta" if dim == hybrid_dim else str(dim) for dim in u.dims)

    def _get_tp(sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray) -> np.ndarray:
        if tp_cache is not None:
            return tp_cache.get_or_compute(
                sel,
                lambda psb=ps_b, psf=ps_f: _eta_target_pressures(
                    request=request, ps_block=psb, ps_flat=psf
                ),
            )
        return _eta_target_pressures(request=request, ps_block=ps_b, ps_flat=ps_f)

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
        operator_name="eta_ppuv",
    )
    return (
        _wrap_eta_output(u, u_values, out_dims, request.levels, keep_attrs=keep_attrs, constants=constants),
        _wrap_eta_output(v, v_values, out_dims, request.levels, keep_attrs=keep_attrs, constants=constants),
    )


def _apply_native_scalar_kernel(
    obj: xr.DataArray,
    *,
    request: EtaRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel,
    tp_cache: _TargetPressureCache | None = None,
    native_constants: Any = None,
    history_constants: Any = None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Apply a native scalar eta kernel block-by-block or via vertical streaming."""
    hybrid_dim = request.hybrid_dim
    out_dims = tuple("eta" if dim == hybrid_dim else str(dim) for dim in obj.dims)
    eff_temp = is_temp if is_temp is not None else (
        native_constants is not None or kernel is _get_vertical_native().column_pressure_ppt
    )
    mode = "ppt" if eff_temp else "ppq"

    def _get_tp(sel: dict[str, slice], ps_b: xr.DataArray, ps_f: np.ndarray) -> np.ndarray:
        if tp_cache is not None:
            return tp_cache.get_or_compute(
                sel,
                lambda psb=ps_b, psf=ps_f: _eta_target_pressures(
                    request=request, ps_block=psb, ps_flat=psf
                ),
            )
        return _eta_target_pressures(request=request, ps_block=ps_b, ps_flat=ps_f)

    def _mono(block, ps_b, sel, ps_f, dt):
        tp = _get_tp(sel, ps_b, ps_f)
        flat = _flatten_hybrid_columns(block, hybrid_dim, dtype=dt)
        if native_constants is not None:
            return kernel(flat, request.ak, request.bk, ps_f, tp, constants=native_constants)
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
        constants=history_constants if history_constants is not None else native_constants,
        operator_name=f"eta_{mode}",
    )
    return _wrap_eta_output(
        obj,
        out_values,
        out_dims,
        request.levels,
        keep_attrs=keep_attrs,
        constants=history_constants,
    )


def _eta_target_pressures(
    *,
    request: EtaRequest,
    ps_block: xr.DataArray,
    ps_flat: np.ndarray | None = None,
) -> np.ndarray:
    """Compute native target pressures for eta model-level indexes."""
    _vertical_native = _get_vertical_native()

    return _vertical_native.eta_pressures(
        request.ak,
        request.bk,
        ps_flat if ps_flat is not None else _flatten_surface_columns(ps_block),
        request.levels.astype(np.float64),
    )


def _unflatten_eta_output_columns(
    native: np.ndarray,
    source_block: xr.DataArray,
    hybrid_dim: str,
    nlevels: int,
) -> np.ndarray:
    """Restore native eta output columns to the original xarray layout."""
    return _unflatten_output_columns(native, source_block, hybrid_dim, nlevels)


def _wrap_eta_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    levels: np.ndarray,
    *,
    keep_attrs: bool,
    constants: Any = None,
) -> xr.DataArray:
    """Attach Python-side metadata after native eta interpolation."""
    coords: dict[str, Any] = {}
    dim_map = {str(old_dim): new_dim for old_dim, new_dim in zip(template.dims, dims)}
    for old_dim, new_dim in zip(template.dims, dims):
        if new_dim == "eta":
            coords[new_dim] = levels
        elif old_dim in template.coords and template.coords[old_dim].ndim == 1:
            coords[new_dim] = template.coords[old_dim].values
    template_dims_str = tuple(str(d) for d in template.dims)
    for name, coord in template.coords.items():
        name_str = str(name)
        if name_str in coords or _coord_uses_hybrid_dim(coord, template_dims_str, dims):
            continue
        if all(str(dim) in dim_map for dim in coord.dims):
            coords[name_str] = (
                tuple(dim_map[str(dim)] for dim in coord.dims),
                coord.values,
                dict(coord.attrs),
            )
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_target"] = "eta"
    attrs["vertical_backend"] = "FULLPOS"
    attrs["eta_level_kind"] = "FULLPOS integer model-level index"
    attrs["vertical_native_path"] = "PPLETA/GPHPRE + PPINIT/PPFLEV/PPQ-PPUV-PPT"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos vertical_interpolate target=eta levels={','.join(str(int(x)) for x in levels)}",
                constants,
            ),
        )
    xr = import_xarray()
    return xr.DataArray(values, dims=dims, coords=coords, attrs=attrs, name=template.name)


def _coord_uses_hybrid_dim(
    coord: xr.DataArray,
    old_dims: tuple[str, ...],
    new_dims: tuple[str, ...],
) -> bool:
    """Return True for coordinates tied to the original hybrid dimension."""
    hybrid_dims = {old for old, new in zip(old_dims, new_dims) if new == "eta"}
    return any(dim in hybrid_dims for dim in coord.dims)
