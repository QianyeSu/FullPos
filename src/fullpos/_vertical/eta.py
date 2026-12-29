from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._xarray_compat import is_dataset

if TYPE_CHECKING:
    import xarray as xr
from ._stream_dispatch import (
    TargetPressureCache,
    apply_column_pressure_scalar,
    apply_column_pressure_wind_pair,
    dispatch_vertical_target_dataset,
    resolve_hybrid_target_geometry,
    validate_hybrid_target_request,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
)
from .pressure import (
    _TargetPressureCache,
    _find_hybrid_dim,
    _flatten_surface_columns,
    _get_vertical_native,
    _leading_chunk_selections,
)

_ETA_EXTRA_ATTRS = {
    "eta_level_kind": "FULLPOS integer model-level index",
    "vertical_native_path": "PPLETA/GPHPRE + PPINIT/PPFLEV/PPQ-PPUV-PPT",
}


def _eta_history_line(levels: np.ndarray) -> str:
    return f"fullpos vertical_interpolate target=eta levels={','.join(str(int(x)) for x in levels)}"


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
        selected = request.variables or tuple(str(k) for k in values.data_vars)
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
            history_line=_eta_history_line(request.levels),
            constants=tc,
            keep_attrs=keep_attrs,
            allow_derived=False,
            chunks=chunks,
            auto_stream=auto_stream,
            tp_cache=_TargetPressureCache(),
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
    reference, selected = validate_hybrid_target_request(
        values,
        target_label="eta",
        variables=variables,
        chunks=chunks,
        allow_derived=False,
    )
    hybrid_dim = _find_hybrid_dim(reference)
    assert hybrid_dim is not None
    if np.any(normalized_levels > reference.sizes[hybrid_dim]):
        raise ValueError(
            "eta levels are FULLPOS integer model-level indexes and must be in "
            f"1..{reference.sizes[hybrid_dim]}"
        )
    hybrid_dim, ak, bk, ps = resolve_hybrid_target_geometry(
        values,
        reference,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
    )
    return EtaRequest(
        levels=normalized_levels,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        variables=selected,
    )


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


def _eta_block_tp_fn(request: EtaRequest):
    levels_f64 = request.levels.astype(np.float64)

    def _block_tp(ps_flat: np.ndarray) -> np.ndarray:
        return _get_vertical_native().eta_pressures(
            request.ak,
            request.bk,
            ps_flat,
            levels_f64,
        )

    return _block_tp


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: EtaRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Dispatch a scalar field to the native eta pressure kernel."""
    return apply_column_pressure_scalar(
        obj,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="eta",
        levels=request.levels,
        target_pressures_fn=lambda _sel, ps_b, ps_f: _eta_target_pressures(
            request=request, ps_block=ps_b, ps_flat=ps_f
        ),
        get_native=lambda: _get_vertical_native(),
        chunks=chunks,
        variable_name=variable_name,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        history_constants=constants,
        auto_stream=auto_stream,
        operator_prefix="eta",
        extra_attrs=_ETA_EXTRA_ATTRS,
        history_line=_eta_history_line(request.levels),
        leading_chunk_selections_fn=lambda *a, **kw: _leading_chunk_selections(*a, **kw),
        block_target_pressures_fn=_eta_block_tp_fn(request),
    )


def _interpolate_wind_pair(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    request: EtaRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native eta PPUV kernel."""
    return apply_column_pressure_wind_pair(
        u,
        v,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="eta",
        levels=request.levels,
        target_pressures_fn=lambda _sel, ps_b, ps_f: _eta_target_pressures(
            request=request, ps_block=ps_b, ps_flat=ps_f
        ),
        get_native=lambda: _get_vertical_native(),
        chunks=chunks,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        auto_stream=auto_stream,
        operator_name="eta_ppuv",
        extra_attrs=_ETA_EXTRA_ATTRS,
        history_line=_eta_history_line(request.levels),
        leading_chunk_selections_fn=lambda *a, **kw: _leading_chunk_selections(*a, **kw),
        block_target_pressures_fn=_eta_block_tp_fn(request),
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
