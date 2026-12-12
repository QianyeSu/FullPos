from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import scoped_threads
from .._xarray_compat import import_xarray, is_dataarray
from ..grids import GaussianGrid
from ..metadata import append_history
from ..native import add_native_runtime_dir
from .column_integral import (
    _auto_lead_chunks_for_budget,
    _budget_ctx,
    _has_lazy_vertical_chunks,
    _iter_contiguous_col_slices,
    _prod,
    _resolve_col_batch_size,
    _resolve_vertical_streaming_plan,
    _run_early_exit_hybrid_stream,
    _view_da_strided_3d,
)
from .config import (
    CapeBounds,
    TropopauseConfig,
    coerce_cape_bounds,
    coerce_tropopause_config,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
    gravity_for_constants,
)

if TYPE_CHECKING:
    import xarray as xr

    from .diagnostics import (
        _PRESSURE_DIM_NAMES,
        _align_orography_field,
        _flatten_vertical_columns_typed,
        _normalize_diagnostic_pressure_levels,
        _pressure_coord_in_pa,
        _unflatten_vertical_columns_typed,
    )
    from .pressure import (
        _find_hybrid_dim,
        _flatten_surface_columns,
        _leading_chunk_selections,
        _output_selection,
        _resolve_hybrid_coefficients,
        _resolve_surface_pressure,
        _select_hybrid_coefficients_for_levels,
        _surface_block,
        _validate_pressure_data_array,
        _validate_same_coords,
    )

_RG = 9.80665
_XR_HELPERS_LOADED = False
_NATIVE_VERTICAL_FN_CACHE: dict[str, object] = {}


def _native_vertical_fn(name: str):
    """Resolve and cache a native vertical Rust symbol from `_vertical_native` or `_fullpos_rs`."""
    fn = _NATIVE_VERTICAL_FN_CACHE.get(name)
    if fn is not None:
        return fn
    add_native_runtime_dir()
    from fullpos import _vertical_native

    fn = getattr(_vertical_native, name, None)
    if fn is None:
        from fullpos import _fullpos_rs

        fn = getattr(_fullpos_rs, name)
    _NATIVE_VERTICAL_FN_CACHE[name] = fn
    return fn


def _ensure_xr_helpers() -> None:
    """Lazily populate ``xarray`` and vertical xarray helpers on first xarray invocation."""
    global _XR_HELPERS_LOADED
    if _XR_HELPERS_LOADED:
        return
    from .diagnostics import (
        _PRESSURE_DIM_NAMES,
        _align_orography_field,
        _flatten_vertical_columns_typed,
        _normalize_diagnostic_pressure_levels,
        _pressure_coord_in_pa,
        _unflatten_vertical_columns_typed,
    )
    from .pressure import (
        _find_hybrid_dim,
        _flatten_surface_columns,
        _leading_chunk_selections,
        _output_selection,
        _resolve_hybrid_coefficients,
        _resolve_surface_pressure,
        _select_hybrid_coefficients_for_levels,
        _surface_block,
        _validate_pressure_data_array,
        _validate_same_coords,
    )

    globals().update(
        {
            "xr": import_xarray(),
            "_PRESSURE_DIM_NAMES": _PRESSURE_DIM_NAMES,
            "_align_orography_field": _align_orography_field,
            "_flatten_vertical_columns_typed": _flatten_vertical_columns_typed,
            "_normalize_diagnostic_pressure_levels": _normalize_diagnostic_pressure_levels,
            "_pressure_coord_in_pa": _pressure_coord_in_pa,
            "_unflatten_vertical_columns_typed": _unflatten_vertical_columns_typed,
            "_find_hybrid_dim": _find_hybrid_dim,
            "_flatten_surface_columns": _flatten_surface_columns,
            "_leading_chunk_selections": _leading_chunk_selections,
            "_output_selection": _output_selection,
            "_resolve_hybrid_coefficients": _resolve_hybrid_coefficients,
            "_resolve_surface_pressure": _resolve_surface_pressure,
            "_select_hybrid_coefficients_for_levels": _select_hybrid_coefficients_for_levels,
            "_surface_block": _surface_block,
            "_validate_pressure_data_array": _validate_pressure_data_array,
            "_validate_same_coords": _validate_same_coords,
        }
    )
    _XR_HELPERS_LOADED = True


def _surface_coords_and_dims(
    template: xr.DataArray, vertical_dim: str
) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, np.ndarray]]:
    """Build surface output `(dims, shape, coords)` after collapsing `vertical_dim`."""
    dims = tuple(str(d) for d in template.dims if d != vertical_dim)
    shape = tuple(template.sizes[d] for d in dims)
    coords = {
        d: template.coords[d].values
        for d in dims
        if d in template.coords and template.coords[d].ndim == 1
    }
    return dims, shape, coords


def _surface_chunk_idx(selection: dict[str, slice], surface_dims: tuple[str, ...]) -> tuple:
    """Convert a leading chunk selection to a tuple indexer for a surface output array."""
    return tuple(selection.get(d, slice(None)) for d in surface_dims)


def _resolve_vertical_axis_and_pressure(
    reference: xr.DataArray,
    *,
    pressure: xr.DataArray | np.ndarray | None,
    surface_pressure: xr.DataArray | None,
    hybrid_coefficients,
    chunks: dict[str, int] | int | None,
    fn_name: str,
):
    """Resolve vertical coordinate mode: explicit pressure (1D/ND), hybrid (ak, bk, ps), or pressure coord."""
    if isinstance(chunks, bool):
        raise ValueError("chunks must be an int or mapping")
    if isinstance(chunks, int):
        if int(chunks) <= 0:
            raise ValueError("chunk sizes must be positive")
    elif chunks is not None:
        unknown = set(chunks) - set(reference.dims)
        if unknown:
            raise ValueError(f"chunks contains dimensions not present in input: {sorted(unknown)}")
        for size in chunks.values():
            if int(size) <= 0:
                raise ValueError("chunk sizes must be positive")

    hybrid_dim = _find_hybrid_dim(reference)
    pressure_dim = next((d for d in _PRESSURE_DIM_NAMES if d in reference.dims), None)

    if pressure is not None:
        if isinstance(pressure, xr.DataArray):
            if pressure.dims == reference.dims and pressure.shape == reference.shape:
                vert_dim = hybrid_dim or pressure_dim or str(reference.dims[0])
                return ("pressure_nd", vert_dim, pressure, None, None, None)
            if pressure.ndim == 1 and pressure.dims[0] in reference.dims:
                vert_dim = str(pressure.dims[0])
                return ("pressure_1d", vert_dim, _pressure_coord_in_pa(pressure, vert_dim), None, None, None)
            raise ValueError(
                "pressure DataArray must match input dims/shape or be 1-D along an input dimension"
            )
        p_arr = np.asarray(pressure, dtype=np.float64)
        if p_arr.ndim == 1:
            vert_dim = pressure_dim or hybrid_dim or str(reference.dims[0])
            if p_arr.size != reference.sizes[vert_dim]:
                raise ValueError(
                    f"1-D pressure length ({p_arr.size}) does not match vertical dimension "
                    f"{vert_dim!r} ({reference.sizes[vert_dim]})"
                )
            return ("pressure_1d", vert_dim, np.ascontiguousarray(p_arr, dtype=np.float64), None, None, None)
        if p_arr.shape == reference.shape:
            vert_dim = hybrid_dim or pressure_dim or str(reference.dims[0])
            p_da = xr.DataArray(p_arr, dims=reference.dims, coords=reference.coords)
            return ("pressure_nd", vert_dim, p_da, None, None, None)
        raise ValueError(f"pressure array shape {p_arr.shape} must be 1-D or match input shape {reference.shape}")

    if hybrid_dim is not None:
        ak, bk = _resolve_hybrid_coefficients(reference, hybrid_coefficients=hybrid_coefficients)
        expected_half = reference.sizes[hybrid_dim] + 1
        ak, bk = _select_hybrid_coefficients_for_levels(
            reference,
            hybrid_dim=hybrid_dim,
            ak=ak,
            bk=bk,
            expected_half_levels=expected_half,
        )
        if ak.size != expected_half or bk.size != expected_half:
            raise ValueError(
                "hybrid coefficients do not match the input hybrid dimension: "
                f"expected {expected_half} half levels, got {ak.size} A and {bk.size} B values"
            )
        ps = _resolve_surface_pressure(reference, surface_pressure=surface_pressure)
        return ("hybrid", hybrid_dim, None, ak, bk, ps)

    if pressure_dim is not None:
        if pressure_dim not in reference.coords:
            raise ValueError(f"pressure dimension {pressure_dim!r} has no coordinate values; pass pressure=...")
        p_1d = _pressure_coord_in_pa(reference.coords[pressure_dim], pressure_dim)
        return ("pressure_1d", pressure_dim, p_1d, None, None, None)

    raise ValueError(
        f"{fn_name} requires either a hybrid dimension (with surface_pressure), "
        "a pressure coordinate ('pressure'/'plev'/'isobaricInhPa'/'isobaricInPa'), or explicit pressure=..."
    )


# ---------------------------------------------------------------------------
# 1. `SEAPRE` (`pp_obs/seapre.F90`) — Standard-Atmosphere Pressure Level Search
# ---------------------------------------------------------------------------


def diagnose_seapre(
    target_pressures,
    *,
    standard_pressures=None,
    hybrid_coefficients=None,
    reference_surface_pressure: float | None = None,
    constants: ThermodynamicConstantsLike = None,
) -> np.ndarray:
    """Search 1-based model level index(es) matching target pressure(s) via OpenIFS CY49R1 ``SEAPRE``.

    Ported verbatim from ``arpifs/pp_obs/seapre.F90``: finds the topmost 1-based model
    level ``KPARA`` whose standard-atmosphere full-level pressure ``PSTPRE(KPARA)``
    satisfies ``PARA <= PSTPRE(KPARA)``.

    Provide either explicit 1-D ``standard_pressures`` [Pa] OR ``hybrid_coefficients``
    (``(ak, bk)`` tuple, Dataset, or path; evaluated at ``reference_surface_pressure``,
    default ``VP00 = 100000 Pa``).
    """
    tc = coerce_constants(constants)
    para = np.ascontiguousarray(np.atleast_1d(np.asarray(target_pressures, dtype=np.float64)).reshape(-1))
    fn = _native_vertical_fn("seapre_level_search")
    if standard_pressures is not None:
        if hybrid_coefficients is not None:
            raise ValueError("diagnose_seapre accepts either standard_pressures or hybrid_coefficients, not both")
        pstpre = np.ascontiguousarray(np.asarray(standard_pressures, dtype=np.float64).reshape(-1))
        return np.asarray(fn(para, pstpre, None, None, None, tc), dtype=np.int32)
    if hybrid_coefficients is None:
        raise ValueError("diagnose_seapre requires either standard_pressures=... or hybrid_coefficients=...")
    from .pressure import _coefficients_from_source

    ak, bk = _coefficients_from_source(hybrid_coefficients)
    return np.asarray(fn(para, None, ak, bk, reference_surface_pressure, tc), dtype=np.int32)


# ---------------------------------------------------------------------------
# 2. `TROPLEV` (`pp_obs/troplev.F90`) + WMO (1957) + Dynamical PV Tropopause
# ---------------------------------------------------------------------------


def diagnose_tropopause(
    temperature: xr.DataArray,
    *,
    surface_pressure: xr.DataArray | None = None,
    pressure: xr.DataArray | np.ndarray | None = None,
    specific_humidity: xr.DataArray | None = None,
    orography_geopotential: xr.DataArray | None = None,
    geopotential: xr.DataArray | None = None,
    hybrid_coefficients=None,
    method: str = "wmo",
    potential_vorticity: xr.DataArray | None = None,
    coriolis: xr.DataArray | None = None,
    pv_threshold: float = 2.0e-6,
    source_grid: str | GaussianGrid | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    config: TropopauseConfig | Mapping[str, Any] | str | None = None,
) -> xr.Dataset:
    """Diagnose tropopause pressure, temperature, and optional geopotential/height.

    Supported ``method`` values:
    - ``"wmo"`` (default): WMO (1957) 2 K/km thermal tropopause with continuous ``ln(p)`` crossing.
    - ``"troplev"`` / ``"simmons"``: Verbatim OpenIFS CY49R1 ``TROPLEV`` ($N^2 = 2.5 \\times 10^{-4}$).
    - ``"humidity"``: Verbatim OpenIFS CY49R1 ``TROPLEV`` humidity tropopause (``LDTROPHUM=.TRUE.``).
    - ``"pv"`` / ``"dynamical"``: Dynamical PV tropopause via native OpenIFS ``PPLTP`` at ``pv_threshold``
      (default ``2.0e-6`` = 2 PVU), returning tropopause pressure, temperature, and optional geopotential/height.
    """
    tc = coerce_constants(constants)
    if config is None:
        cfg_dict = None
    else:
        cfg_obj = coerce_tropopause_config(config)
        cfg_dict = None if cfg_obj is None else cfg_obj.to_dict()
    _ensure_xr_helpers()
    if not isinstance(temperature, xr.DataArray):
        raise TypeError("temperature must be an xarray.DataArray")
    norm_method = method.strip().lower()
    if norm_method in {"pv", "dynamical"}:
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            return _diagnose_pv_tropopause(
                temperature,
                surface_pressure=surface_pressure,
                specific_humidity=specific_humidity,
                orography_geopotential=orography_geopotential,
                hybrid_coefficients=hybrid_coefficients,
                potential_vorticity=potential_vorticity,
                coriolis=coriolis,
                pv_threshold=pv_threshold,
                source_grid=source_grid,
                chunks=chunks if isinstance(chunks, dict) else None,
                keep_attrs=keep_attrs,
                constants=tc,
            )

    mode_map = {"troplev": 0, "simmons": 0, "humidity": 1, "wmo": 2}
    if norm_method not in mode_map:
        raise ValueError(
            f"unsupported tropopause method {method!r}; expected 'wmo', 'troplev', 'humidity', or 'pv'"
        )
    mode = mode_map[norm_method]

    if specific_humidity is not None:
        if not isinstance(specific_humidity, xr.DataArray):
            raise TypeError("specific_humidity must be an xarray.DataArray")
        if specific_humidity.dims != temperature.dims or specific_humidity.shape != temperature.shape:
            raise ValueError("specific_humidity must match temperature dimensions and shape")
        _validate_same_coords(temperature, specific_humidity)

    coord_mode, vert_dim, p_resolved, ak, bk, ps = _resolve_vertical_axis_and_pressure(
        temperature,
        pressure=pressure,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        chunks=chunks,
        fn_name="diagnose_tropopause",
    )

    orog = None
    if orography_geopotential is not None:
        if coord_mode != "hybrid":
            raise ValueError("orography_geopotential is only used with hybrid model-level inputs; pass geopotential=... for pressure levels")
        orog = _align_orography_field(temperature, orography_geopotential, hybrid_dim=vert_dim)
    if geopotential is not None:
        if not isinstance(geopotential, xr.DataArray):
            raise TypeError("geopotential must be an xarray.DataArray")
        if geopotential.dims != temperature.dims or geopotential.shape != temperature.shape:
            raise ValueError("geopotential must match temperature dimensions and shape")
        _validate_same_coords(temperature, geopotential)

    use_f32 = temperature.dtype == np.float32 and (
        specific_humidity is None or specific_humidity.dtype == np.float32
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    surf_dims, surf_shape, surf_coords = _surface_coords_and_dims(temperature, vert_dim)

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            _resolve_vertical_streaming_plan(
                temperature,
                vdim=vert_dim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=1 + int(specific_humidity is not None),
                name="diagnose_tropopause",
            )
        )
        use_streaming_acc = (
            coord_mode == "hybrid"
            and geopotential is None
            and should_stream
        )
        if not use_streaming_acc:
            lead_chunks = _auto_lead_chunks_for_budget(
                temperature,
                vdim=vert_dim,
                n_3d_fields=1 + int(specific_humidity is not None) + int(geopotential is not None),
                name="diagnose_tropopause",
                explicit_chunks=lead_chunks,
            )
        selections = list(_leading_chunk_selections(temperature, hybrid_dim=vert_dim, chunks=lead_chunks))
        single_chunk = len(selections) == 1
        want_geop = orog is not None or geopotential is not None
        if single_chunk:
            lvl_out = p_out = t_out = z_out = None
        else:
            lvl_out = np.empty(surf_shape, dtype=np.int32)
            p_out = np.empty(surf_shape, dtype=out_dtype)
            t_out = np.empty(surf_shape, dtype=out_dtype)
            z_out = np.empty(surf_shape, dtype=out_dtype) if want_geop else None

        fn = _native_vertical_fn("diagnose_tropopause_pressure")
        for selection in selections:
            t_block = temperature.isel(selection) if selection else temperature
            q_block = (
                specific_humidity.isel(selection)
                if (specific_humidity is not None and selection)
                else specific_humidity
            )
            block_surf_shape = tuple(t_block.sizes[d] for d in surf_dims)

            if use_streaming_acc:
                from .streaming import StreamingTropopauseAccumulator

                assert ps is not None
                ps_block = _surface_block(ps, selection)
                orog_block = None if orog is None else _surface_block(orog, selection)
                acc = StreamingTropopauseAccumulator.hybrid(
                    ak,
                    bk,
                    _flatten_surface_columns(ps_block),
                    constants=tc,
                    input_itemsize=out_dtype.itemsize,
                    mode=mode,
                    orog=None if orog_block is None else _flatten_surface_columns(orog_block),
                    config=cfg_dict,
                )

                def _fetch_tropo(
                    ks: int,
                    ke: int,
                    _tb: Any = t_block,
                    _qb: Any = q_block,
                ) -> tuple[Any, ...]:
                    t_s = _view_da_strided_3d(_tb.isel({vert_dim: slice(ks, ke)}), vert_dim, out_dtype)[0]
                    if _qb is None:
                        return (t_s,)
                    return (
                        t_s,
                        _view_da_strided_3d(_qb.isel({vert_dim: slice(ks, ke)}), vert_dim, out_dtype)[0],
                    )

                res = _run_early_exit_hybrid_stream(
                    acc,
                    nlev=int(t_block.sizes[vert_dim]),
                    direction="bottom_up",
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                    fetch_fn=_fetch_tropo,
                )
                lvl_b = np.asarray(res["level_index"], dtype=np.int32).reshape(block_surf_shape)
                p_b = np.asarray(res["pressure"], dtype=out_dtype).reshape(block_surf_shape)
                t_b = np.asarray(res["temperature"], dtype=out_dtype).reshape(block_surf_shape)
                z_b = (
                    np.asarray(res["geopotential"], dtype=out_dtype).reshape(block_surf_shape)
                    if (want_geop and "geopotential" in res)
                    else None
                )
            else:
                t_flat = _flatten_vertical_columns_typed(t_block, vert_dim, out_dtype)
                q_flat = None if q_block is None else _flatten_vertical_columns_typed(q_block, vert_dim, out_dtype)
                if coord_mode == "hybrid":
                    assert ps is not None
                    ps_block = _surface_block(ps, selection)
                    orog_block = None if orog is None else _surface_block(orog, selection)
                    lvls, pr, tp, gp = fn(
                        t_flat,
                        None,
                        ak,
                        bk,
                        _flatten_surface_columns(ps_block),
                        q_flat,
                        None if orog_block is None else _flatten_surface_columns(orog_block),
                        None,
                        mode,
                        constants=tc,
                        config=cfg_dict,
                    )
                else:
                    p_arg = (
                        p_resolved
                        if coord_mode == "pressure_1d"
                        else _flatten_vertical_columns_typed(
                            p_resolved.isel(selection) if selection else p_resolved,
                            vert_dim,
                            np.dtype(np.float64),
                        )
                    )
                    g_block = (
                        geopotential.isel(selection)
                        if (geopotential is not None and selection)
                        else geopotential
                    )
                    g_flat = (
                        None
                        if g_block is None
                        else _flatten_vertical_columns_typed(g_block, vert_dim, np.dtype(np.float64))
                    )
                    lvls, pr, tp, gp = fn(
                        t_flat,
                        p_arg,
                        None,
                        None,
                        None,
                        q_flat,
                        None,
                        g_flat,
                        mode,
                        constants=tc,
                        config=cfg_dict,
                    )

                lvl_b = np.asarray(lvls, dtype=np.int32).reshape(block_surf_shape)
                p_b = np.asarray(pr, dtype=out_dtype).reshape(block_surf_shape)
                t_b = np.asarray(tp, dtype=out_dtype).reshape(block_surf_shape)
                z_b = np.asarray(gp, dtype=out_dtype).reshape(block_surf_shape) if (want_geop and gp is not None) else None

            if single_chunk:
                lvl_out, p_out, t_out, z_out = lvl_b, p_b, t_b, z_b
            else:
                assert lvl_out is not None and p_out is not None and t_out is not None
                idx = _surface_chunk_idx(selection, surf_dims)
                lvl_out[idx] = lvl_b
                p_out[idx] = p_b
                t_out[idx] = t_b
                if z_out is not None and z_b is not None:
                    z_out[idx] = z_b

    native_path = "WMO_TROPOPAUSE" if mode == 2 else "TROPLEV"
    data_vars: dict[str, xr.DataArray] = {
        "pressure": xr.DataArray(
            p_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "Pa", "long_name": "tropopause pressure", "vertical_native_path": native_path},
        ),
        "temperature": xr.DataArray(
            t_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "K", "long_name": "tropopause temperature", "vertical_native_path": native_path},
        ),
        "level_index": xr.DataArray(
            lvl_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"long_name": "1-based tropopause model level index", "vertical_native_path": native_path},
        ),
    }
    if z_out is not None:
        g_val = gravity_for_constants(tc)
        data_vars["geopotential"] = xr.DataArray(
            z_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "m**2 s**-2", "long_name": "tropopause geopotential", "vertical_native_path": native_path},
        )
        data_vars["height"] = xr.DataArray(
            (z_out / np.asarray(g_val, dtype=out_dtype)).astype(out_dtype),
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "m", "long_name": "tropopause geopotential height", "vertical_native_path": native_path},
        )

    attrs = dict(temperature.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = native_path
    attrs["tropopause_method"] = norm_method
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(f"fullpos diagnose_tropopause method={norm_method}", tc),
        )
    return xr.Dataset(data_vars, attrs=attrs)


def _diagnose_pv_tropopause(
    temperature: xr.DataArray,
    *,
    surface_pressure: xr.DataArray | None,
    specific_humidity: xr.DataArray | None,
    orography_geopotential: xr.DataArray | None,
    hybrid_coefficients,
    potential_vorticity: xr.DataArray | None,
    coriolis: xr.DataArray | None,
    pv_threshold: float,
    source_grid: str | GaussianGrid | None,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    constants=None,
) -> xr.Dataset:
    """Dynamical PV tropopause via native OpenIFS CY49R1 ``PPLTP`` + ``PPT`` + optional ``PPGEOP``."""
    if potential_vorticity is None:
        raise ValueError("method='pv' requires potential_vorticity=... on hybrid model levels")
    if not isinstance(potential_vorticity, xr.DataArray):
        raise TypeError("potential_vorticity must be an xarray.DataArray")
    _validate_pressure_data_array(temperature, chunks=chunks, variable_name="temperature")
    _validate_pressure_data_array(potential_vorticity, chunks=chunks, variable_name="potential_vorticity")
    if potential_vorticity.dims != temperature.dims or potential_vorticity.shape != temperature.shape:
        raise ValueError("potential_vorticity must match temperature dimensions and shape")
    _validate_same_coords(temperature, potential_vorticity)
    if pv_threshold <= 0.0 or not np.isfinite(pv_threshold):
        raise ValueError(f"pv_threshold must be positive and finite, got {pv_threshold}")

    from .potential_vorticity import _resolve_coriolis

    hybrid_dim = _find_hybrid_dim(temperature)
    assert hybrid_dim is not None
    ak, bk = _resolve_hybrid_coefficients(temperature, hybrid_coefficients=hybrid_coefficients)
    expected_half = temperature.sizes[hybrid_dim] + 1
    ak, bk = _select_hybrid_coefficients_for_levels(
        temperature, hybrid_dim=hybrid_dim, ak=ak, bk=bk, expected_half_levels=expected_half
    )
    ps = _resolve_surface_pressure(temperature, surface_pressure=surface_pressure)
    corio = _resolve_coriolis(temperature, hybrid_dim=hybrid_dim, coriolis=coriolis, source_grid=source_grid)
    orog = (
        None
        if orography_geopotential is None
        else _align_orography_field(temperature, orography_geopotential, hybrid_dim=hybrid_dim)
    )

    surf_dims, surf_shape, surf_coords = _surface_coords_and_dims(temperature, hybrid_dim)
    selections = list(_leading_chunk_selections(temperature, hybrid_dim=hybrid_dim, chunks=chunks))
    single_chunk = len(selections) == 1
    if single_chunk:
        p_out = t_out = z_out = None
    else:
        p_out = np.empty(surf_shape, dtype=np.float64)
        t_out = np.empty(surf_shape, dtype=np.float64)
        z_out = np.empty(surf_shape, dtype=np.float64) if orog is not None else None

    pv_p_fn = _native_vertical_fn("potential_vorticity_pressures")
    col_ppt = _native_vertical_fn("column_pressure_ppt")
    col_ppgeop = _native_vertical_fn("column_pressure_ppgeop") if orog is not None else None
    pv_lvl = np.array([float(pv_threshold)], dtype=np.float64)

    for selection in selections:
        t_block = temperature.isel(selection) if selection else temperature
        pv_block = potential_vorticity.isel(selection) if selection else potential_vorticity
        q_block = (
            specific_humidity.isel(selection)
            if (specific_humidity is not None and selection)
            else specific_humidity
        )
        ps_block = _surface_block(ps, selection)
        cor_block = _surface_block(corio, selection)
        block_surf_shape = tuple(t_block.sizes[d] for d in surf_dims)

        t_flat = _flatten_vertical_columns_typed(t_block, hybrid_dim, np.dtype(np.float64))
        pv_flat = _flatten_vertical_columns_typed(pv_block, hybrid_dim, np.dtype(np.float64))
        ps_flat = _flatten_surface_columns(ps_block)
        cor_flat = _flatten_surface_columns(cor_block)

        tgt_p = np.ascontiguousarray(pv_p_fn(pv_flat, ak, bk, ps_flat, cor_flat, pv_lvl), dtype=np.float64)
        t_tr = np.asarray(col_ppt(t_flat, ak, bk, ps_flat, tgt_p, constants=constants), dtype=np.float64)
        p_b = tgt_p[:, 0].reshape(block_surf_shape)
        t_b = t_tr[:, 0].reshape(block_surf_shape)
        z_b = None
        if orog is not None and col_ppgeop is not None:
            orog_flat = _flatten_surface_columns(_surface_block(orog, selection))
            q_flat = (
                None
                if q_block is None
                else _flatten_vertical_columns_typed(q_block, hybrid_dim, np.dtype(np.float64))
            )
            z_tr = np.asarray(
                col_ppgeop(t_flat, ak, bk, ps_flat, orog_flat, tgt_p, q_flat, False, constants=constants),
                dtype=np.float64,
            )
            z_b = z_tr[:, 0].reshape(block_surf_shape)

        if single_chunk:
            p_out, t_out, z_out = p_b, t_b, z_b
        else:
            assert p_out is not None and t_out is not None
            idx = _surface_chunk_idx(selection, surf_dims)
            p_out[idx] = p_b
            t_out[idx] = t_b
            if z_out is not None and z_b is not None:
                z_out[idx] = z_b

    data_vars: dict[str, xr.DataArray] = {
        "pressure": xr.DataArray(
            p_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "Pa", "long_name": "dynamical PV tropopause pressure", "vertical_native_path": "PPLTP"},
        ),
        "temperature": xr.DataArray(
            t_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "K", "long_name": "dynamical PV tropopause temperature", "vertical_native_path": "PPLTP + PPT"},
        ),
    }
    if z_out is not None:
        g_val = gravity_for_constants(constants)
        data_vars["geopotential"] = xr.DataArray(
            z_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "m**2 s**-2", "long_name": "dynamical PV tropopause geopotential", "vertical_native_path": "PPLTP + PPGEOP"},
        )
        data_vars["height"] = xr.DataArray(
            z_out / g_val,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "m", "long_name": "dynamical PV tropopause geopotential height", "vertical_native_path": "PPLTP + PPGEOP"},
        )

    attrs = dict(temperature.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "PPLTP"
    attrs["tropopause_method"] = "pv"
    attrs["pv_threshold"] = float(pv_threshold)
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_tropopause method=pv threshold={pv_threshold:g}",
                constants,
            ),
        )
    return xr.Dataset(data_vars, attrs=attrs)


# ---------------------------------------------------------------------------
# 3. `PPVVEL` (`pp_obs/ppvvel.F90`) + Hydrostatic `omega <-> w`
# ---------------------------------------------------------------------------


def diagnose_vertical_velocity(
    vertical_velocity: xr.DataArray,
    *,
    levels=None,
    temperature: xr.DataArray | None = None,
    specific_humidity: xr.DataArray | None = None,
    surface_pressure: xr.DataArray | None = None,
    pressure: xr.DataArray | np.ndarray | None = None,
    hybrid_coefficients=None,
    omega_over_p: bool = False,
    output: str = "omega",
    input_kind: str = "omega",
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
) -> xr.DataArray:
    """Interpolate pressure vertical velocity ``omega`` with OpenIFS CY49R1 ``PPVVEL`` and/or convert ``omega <-> w``.

    - When ``levels`` is provided (Pa), interpolates hybrid model-level ``omega`` (or ``omega/p``
      when ``omega_over_p=True``) to constant pressure levels via native ``PPVVEL`` (top boundary
      ``omega(0) = 0``, linear in ``P``, constant below lowest full model level). If ``output="w"``,
      also converts to geometric vertical velocity ``w = -omega / (rho * g)`` [m s-1].
    - When ``levels is None``, converts directly in place between ``omega`` [Pa s-1] and
      ``w`` [m s-1] via hydrostatic ``-omega / (rho * g)`` on hybrid levels, pressure levels,
      or explicit ``pressure``.
    """
    tc = coerce_constants(constants)
    _ensure_xr_helpers()
    if not isinstance(vertical_velocity, xr.DataArray):
        raise TypeError("vertical_velocity must be an xarray.DataArray")
    out_kind = output.strip().lower()
    in_kind = input_kind.strip().lower()
    if out_kind not in {"omega", "w"}:
        raise ValueError(f"unsupported output {output!r}; expected 'omega' or 'w'")
    if in_kind not in {"omega", "w"}:
        raise ValueError(f"unsupported input_kind {input_kind!r}; expected 'omega' or 'w'")

    # Branch A: interpolate hybrid vertical velocity to pressure levels via PPVVEL
    if levels is not None:
        if in_kind != "omega":
            raise ValueError("vertical level interpolation via PPVVEL expects input_kind='omega'")
        _validate_pressure_data_array(vertical_velocity, chunks=chunks, variable_name="vertical_velocity")
        hybrid_dim = _find_hybrid_dim(vertical_velocity)
        assert hybrid_dim is not None
        norm_levels = _normalize_diagnostic_pressure_levels(levels)
        ak, bk = _resolve_hybrid_coefficients(vertical_velocity, hybrid_coefficients=hybrid_coefficients)
        expected_half = vertical_velocity.sizes[hybrid_dim] + 1
        ak, bk = _select_hybrid_coefficients_for_levels(
            vertical_velocity, hybrid_dim=hybrid_dim, ak=ak, bk=bk, expected_half_levels=expected_half
        )
        if ak.size != expected_half or bk.size != expected_half:
            raise ValueError(
                f"hybrid coefficients do not match input hybrid dimension: expected {expected_half}, got {ak.size}"
            )
        ps = _resolve_surface_pressure(vertical_velocity, surface_pressure=surface_pressure)
        out_dtype = np.dtype(np.float32 if vertical_velocity.dtype == np.float32 else np.float64)
        out_dims = tuple("pressure" if d == hybrid_dim else str(d) for d in vertical_velocity.dims)
        out_shape = tuple(
            norm_levels.size if d == hybrid_dim else vertical_velocity.sizes[d]
            for d in vertical_velocity.dims
        )
        selections = list(_leading_chunk_selections(vertical_velocity, hybrid_dim=hybrid_dim, chunks=chunks))
        single_chunk = len(selections) == 1
        out_vals = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
        ppvvel_fn = _native_vertical_fn("pressure_ppvvel")

        for selection in selections:
            block = vertical_velocity.isel(selection) if selection else vertical_velocity
            ps_block = _surface_block(ps, selection)
            native = ppvvel_fn(
                _flatten_vertical_columns_typed(block, hybrid_dim, out_dtype),
                ak,
                bk,
                _flatten_surface_columns(ps_block),
                norm_levels,
                bool(omega_over_p),
            )
            unflat = _unflatten_vertical_columns_typed(
                native, block, hybrid_dim, "pressure", norm_levels.size, out_dtype
            )
            if single_chunk:
                out_vals = unflat
            else:
                assert out_vals is not None
                target = _output_selection(selection, vertical_velocity, hybrid_dim=hybrid_dim, nlevels=norm_levels.size)
                out_vals[target] = unflat

        coords: dict[str, Any] = {}
        for old_d, new_d in zip(vertical_velocity.dims, out_dims):
            if new_d == "pressure":
                coords[new_d] = norm_levels
            elif old_d in vertical_velocity.coords and vertical_velocity.coords[old_d].ndim == 1:
                coords[new_d] = vertical_velocity.coords[old_d].values
        attrs = dict(vertical_velocity.attrs) if keep_attrs else {}
        attrs["vertical_backend"] = "FULLPOS"
        attrs["vertical_target"] = "pressure"
        attrs["vertical_native_path"] = "PPVVEL"
        attrs["pressure_units"] = "Pa"
        attrs["units"] = "Pa s**-1"
        attrs["long_name"] = "vertical velocity in pressure coordinates"
        if keep_attrs:
            attrs = append_history(attrs, "fullpos diagnose_vertical_velocity path=PPVVEL")
        omega_pl = xr.DataArray(out_vals, dims=out_dims, coords=coords, attrs=attrs, name="omega")
        if out_kind == "omega":
            return omega_pl

        # Optional hydrostatic omega -> w conversion on the target pressure levels
        if temperature is None:
            raise ValueError("output='w' requires temperature=... for hydrostatic -omega/(rho*g) conversion")
        if _find_hybrid_dim(temperature) is not None:
            from .pressure import interpolate_to_pressure

            t_pl = interpolate_to_pressure(
                temperature,
                levels=norm_levels,
                surface_pressure=ps,
                hybrid_coefficients=(ak, bk),
                chunks=chunks,
                keep_attrs=keep_attrs,
                constants=tc,
            )
            q_pl = (
                None
                if specific_humidity is None
                else interpolate_to_pressure(
                    specific_humidity,
                    levels=norm_levels,
                    surface_pressure=ps,
                    hybrid_coefficients=(ak, bk),
                    chunks=chunks,
                    keep_attrs=keep_attrs,
                    constants=tc,
                )
            )
        else:
            t_pl = temperature
            q_pl = specific_humidity
        return diagnose_vertical_velocity(
            omega_pl,
            temperature=t_pl,
            specific_humidity=q_pl,
            pressure=norm_levels,
            output="w",
            input_kind="omega",
            chunks=chunks,
            keep_attrs=keep_attrs,
            constants=tc,
        )

    # Branch B: direct in-place hydrostatic conversion omega <-> w
    if in_kind == out_kind:
        return vertical_velocity.copy()
    if temperature is None:
        raise ValueError("hydrostatic omega <-> w conversion requires temperature=...")
    if not isinstance(temperature, xr.DataArray):
        raise TypeError("temperature must be an xarray.DataArray")
    if temperature.dims != vertical_velocity.dims or temperature.shape != vertical_velocity.shape:
        raise ValueError("temperature must match vertical_velocity dimensions and shape")
    _validate_same_coords(vertical_velocity, temperature)
    if specific_humidity is not None:
        if not isinstance(specific_humidity, xr.DataArray):
            raise TypeError("specific_humidity must be an xarray.DataArray")
        if specific_humidity.dims != vertical_velocity.dims or specific_humidity.shape != vertical_velocity.shape:
            raise ValueError("specific_humidity must match vertical_velocity dimensions and shape")
        _validate_same_coords(vertical_velocity, specific_humidity)

    coord_mode, vert_dim, p_resolved, ak, bk, ps = _resolve_vertical_axis_and_pressure(
        vertical_velocity,
        pressure=pressure,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        chunks=chunks,
        fn_name="diagnose_vertical_velocity",
    )
    use_f32 = (
        vertical_velocity.dtype == np.float32
        and temperature.dtype == np.float32
        and (specific_humidity is None or specific_humidity.dtype == np.float32)
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    selections = list(_leading_chunk_selections(vertical_velocity, hybrid_dim=vert_dim, chunks=chunks))
    single_chunk = len(selections) == 1
    out_vals = None if single_chunk else np.empty(vertical_velocity.shape, dtype=out_dtype)
    conv_fn = _native_vertical_fn("convert_vertical_velocity")
    to_w = out_kind == "w"

    for selection in selections:
        v_block = vertical_velocity.isel(selection) if selection else vertical_velocity
        t_block = temperature.isel(selection) if selection else temperature
        q_block = (
            specific_humidity.isel(selection)
            if (specific_humidity is not None and selection)
            else specific_humidity
        )
        v_flat = _flatten_vertical_columns_typed(v_block, vert_dim, out_dtype)
        t_flat = _flatten_vertical_columns_typed(t_block, vert_dim, out_dtype)
        q_flat = None if q_block is None else _flatten_vertical_columns_typed(q_block, vert_dim, out_dtype)

        if coord_mode == "hybrid":
            assert ps is not None
            ps_block = _surface_block(ps, selection)
            native = conv_fn(v_flat, t_flat, q_flat, None, ak, bk, _flatten_surface_columns(ps_block), to_w, constants=tc)
        else:
            p_arg = (
                p_resolved
                if coord_mode == "pressure_1d"
                else _flatten_vertical_columns_typed(
                    p_resolved.isel(selection) if selection else p_resolved,
                    vert_dim,
                    np.dtype(np.float64),
                )
            )
            native = conv_fn(v_flat, t_flat, q_flat, p_arg, None, None, None, to_w, constants=tc)
        unflat = _unflatten_vertical_columns_typed(
            native, v_block, vert_dim, vert_dim, vertical_velocity.sizes[vert_dim], out_dtype
        )
        if single_chunk:
            out_vals = unflat
        else:
            assert out_vals is not None
            target = _output_selection(selection, vertical_velocity, hybrid_dim=vert_dim, nlevels=vertical_velocity.sizes[vert_dim])
            out_vals[target] = unflat

    coords = {
        str(d): vertical_velocity.coords[d].values
        for d in vertical_velocity.dims
        if d in vertical_velocity.coords and vertical_velocity.coords[d].ndim == 1
    }
    attrs = dict(vertical_velocity.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "PPVVEL_HYDROSTATIC"
    attrs["units"] = "m s**-1" if to_w else "Pa s**-1"
    attrs["long_name"] = "geometric vertical velocity" if to_w else "vertical velocity in pressure coordinates"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_vertical_velocity convert={in_kind}_to_{out_kind}",
                tc,
            ),
        )
    return xr.DataArray(out_vals, dims=vertical_velocity.dims, coords=coords, attrs=attrs, name="w" if to_w else "omega")


# ---------------------------------------------------------------------------
# 4. `PPTHPW` (`pp_obs/ppthpw.F90`, CY49R1) — Wet-Bulb Potential Temperature
# ---------------------------------------------------------------------------


def diagnose_wet_bulb_potential_temperature(
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    *,
    pressure: xr.DataArray | np.ndarray | None = None,
    surface_pressure: xr.DataArray | None = None,
    hybrid_coefficients=None,
    ql: xr.DataArray | None = None,
    qi: xr.DataArray | None = None,
    lneige: bool = True,
    nbiter: int = 5,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
) -> xr.DataArray:
    """Diagnose wet-bulb potential temperature ``theta_w`` [K] via OpenIFS CY49R1 ``PPTHPW``.

    Exact 3-stage Newton-Raphson Geleyn/Marquet irreversible moist-adiabatic solver supporting
    hybrid model levels (zero 3-D pressure copy), pressure-level DataArrays (Pa or hPa),
    or explicit 1-D/N-D ``pressure``, with optional cloud liquid ``ql`` and cloud ice ``qi``.
    """
    tc = coerce_constants(constants)
    _ensure_xr_helpers()
    if not isinstance(temperature, xr.DataArray):
        raise TypeError("temperature must be an xarray.DataArray")
    if not isinstance(specific_humidity, xr.DataArray):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    if temperature.dims != specific_humidity.dims or temperature.shape != specific_humidity.shape:
        raise ValueError("temperature and specific_humidity must match dimensions and shape")
    _validate_same_coords(temperature, specific_humidity)
    for cname, carr in (("ql", ql), ("qi", qi)):
        if carr is not None:
            if not isinstance(carr, xr.DataArray):
                raise TypeError(f"{cname} must be an xarray.DataArray")
            if carr.dims != temperature.dims or carr.shape != temperature.shape:
                raise ValueError(f"{cname} must match temperature dimensions and shape")
            _validate_same_coords(temperature, carr)

    coord_mode, vert_dim, p_resolved, ak, bk, ps = _resolve_vertical_axis_and_pressure(
        temperature,
        pressure=pressure,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        chunks=chunks,
        fn_name="diagnose_wet_bulb_potential_temperature",
    )

    use_f32 = (
        temperature.dtype == np.float32
        and specific_humidity.dtype == np.float32
        and (ql is None or ql.dtype == np.float32)
        and (qi is None or qi.dtype == np.float32)
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        eff_chunks = _auto_lead_chunks_for_budget(
            temperature,
            vdim=vert_dim,
            n_3d_fields=2 + int(ql is not None) + int(qi is not None),
            include_output_3d=True,
            name="diagnose_wet_bulb_potential_temperature",
            explicit_chunks=chunks,
        )
        selections = list(_leading_chunk_selections(temperature, hybrid_dim=vert_dim, chunks=eff_chunks))
        single_chunk = len(selections) == 1
        out_vals = None if single_chunk else np.empty(temperature.shape, dtype=out_dtype)
        fn = _native_vertical_fn("diagnose_wet_bulb_potential_temperature")

        for selection in selections:
            t_block = temperature.isel(selection) if selection else temperature
            q_block = specific_humidity.isel(selection) if selection else specific_humidity
            ql_block = ql.isel(selection) if (ql is not None and selection) else ql
            qi_block = qi.isel(selection) if (qi is not None and selection) else qi
            t_flat = _flatten_vertical_columns_typed(t_block, vert_dim, out_dtype)
            q_flat = _flatten_vertical_columns_typed(q_block, vert_dim, out_dtype)
            ql_flat = None if ql_block is None else _flatten_vertical_columns_typed(ql_block, vert_dim, out_dtype)
            qi_flat = None if qi_block is None else _flatten_vertical_columns_typed(qi_block, vert_dim, out_dtype)

            if coord_mode == "hybrid":
                assert ps is not None
                ps_block = _surface_block(ps, selection)
                native = fn(
                    t_flat,
                    q_flat,
                    None,
                    ak,
                    bk,
                    _flatten_surface_columns(ps_block),
                    ql_flat,
                    qi_flat,
                    bool(lneige),
                    int(nbiter),
                    constants=tc,
                )
            else:
                p_arg = (
                    p_resolved
                    if coord_mode == "pressure_1d"
                    else _flatten_vertical_columns_typed(
                        p_resolved.isel(selection) if selection else p_resolved,
                        vert_dim,
                        np.dtype(np.float64),
                    )
                )
                native = fn(
                    t_flat,
                    q_flat,
                    p_arg,
                    None,
                    None,
                    None,
                    ql_flat,
                    qi_flat,
                    bool(lneige),
                    int(nbiter),
                    constants=tc,
                )
            unflat = _unflatten_vertical_columns_typed(
                native, t_block, vert_dim, vert_dim, temperature.sizes[vert_dim], out_dtype
            )
            if single_chunk:
                out_vals = unflat
            else:
                assert out_vals is not None
                target = _output_selection(selection, temperature, hybrid_dim=vert_dim, nlevels=temperature.sizes[vert_dim])
                out_vals[target] = unflat

    coords = {
        d: temperature.coords[d].values
        for d in temperature.dims
        if d in temperature.coords and temperature.coords[d].ndim == 1
    }
    attrs = dict(temperature.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "PPTHPW"
    attrs["units"] = "K"
    attrs["long_name"] = "wet-bulb potential temperature"
    attrs["diagnostic"] = "wet_bulb_potential_temperature"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants("fullpos diagnose_wet_bulb_potential_temperature", tc),
        )
    return xr.DataArray(out_vals, dims=temperature.dims, coords=coords, attrs=attrs, name="theta_w")


# ---------------------------------------------------------------------------
# 5. `FPCINCAPE` & `FPCICA` (`fullpos/fpcincape.F90`, `fullpos/fpcica.F90`)
# ---------------------------------------------------------------------------

_PARCEL_MODES: dict[str, tuple[int, bool]] = {
    "surface": (1, False),
    "sb": (1, False),
    "surface_based": (1, False),
    "most_unstable": (2, True),
    "mu": (2, True),
    "cls": (3, False),
    "screen": (3, False),
    "most_unstable_cls": (5, True),
    "mixed_layer": (6, False),
    "ml": (6, False),
    "most_unstable_mixed_layer": (6, True),
    "muml": (6, True),
}


def diagnose_cape_cin(
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    *,
    pressure: xr.DataArray | np.ndarray | None = None,
    surface_pressure: xr.DataArray | None = None,
    hybrid_coefficients=None,
    parcel: str = "most_unstable",
    cape_type: int | None = None,
    ldmul: bool | None = None,
    entrainment: float = 0.0,
    mixed_layer_depth: float = 5000.0,
    ncapeiter: int = 5,
    ntcvim: int = 1,
    gcapepsd: float = 0.65,
    ncapepsd: int | None = None,
    ladae: bool = False,
    gcapemin: float = 1.0,
    gcinmax: float = 0.0,
    gmiscinv: float = 0.0,
    lneige: bool = True,
    t_cls: xr.DataArray | None = None,
    p_cls: xr.DataArray | None = None,
    rh_cls: xr.DataArray | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    bounds: CapeBounds | Mapping[str, Any] | str | None = None,
) -> xr.Dataset:
    """Diagnose CAPE, CIN, LCL, LFC, and EL via OpenIFS CY49R1 ``FPCICA`` / ``FPCINCAPE``.

    Parcel selection via ``parcel`` (or explicit OpenIFS ``cape_type``):
    - ``"surface"`` / ``"sb"`` (``KCAPETYPE=1``): lowest model level
    - ``"most_unstable"`` / ``"mu"`` (``KCAPETYPE=2``): most unstable parcel in lowest ``1 - gcapepsd``
    - ``"mixed_layer"`` / ``"ml"`` (``KCAPETYPE=6, ldmul=False``): lowest mixed layer of depth ``mixed_layer_depth`` [Pa]
    - ``"most_unstable_mixed_layer"`` / ``"muml"`` (``KCAPETYPE=6, ldmul=True``): most unstable mixed layer
    - ``"cls"`` (``KCAPETYPE=3``) / ``"most_unstable_cls"`` (``KCAPETYPE=5``): using screen-level ``t_cls, p_cls, rh_cls``
    """
    tc = coerce_constants(constants)
    if bounds is None or (isinstance(bounds, str) and bounds.strip().lower() == "auto"):
        bounds_dict = None
    else:
        bounds_obj = coerce_cape_bounds(bounds)
        bounds_dict = None if bounds_obj is None else bounds_obj.to_dict()
    _ensure_xr_helpers()
    if not isinstance(temperature, xr.DataArray):
        raise TypeError("temperature must be an xarray.DataArray")
    if not isinstance(specific_humidity, xr.DataArray):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    if temperature.dims != specific_humidity.dims or temperature.shape != specific_humidity.shape:
        raise ValueError("temperature and specific_humidity must match dimensions and shape")
    _validate_same_coords(temperature, specific_humidity)

    if cape_type is None:
        key = parcel.strip().lower()
        if key not in _PARCEL_MODES:
            raise ValueError(
                f"unsupported parcel {parcel!r}; expected one of {sorted(_PARCEL_MODES)}"
            )
        resolved_type, default_ldmul = _PARCEL_MODES[key]
        resolved_ldmul = default_ldmul if ldmul is None else bool(ldmul)
    else:
        resolved_type = int(cape_type)
        resolved_ldmul = True if ldmul is None else bool(ldmul)

    coord_mode, vert_dim, p_resolved, ak, bk, ps = _resolve_vertical_axis_and_pressure(
        temperature,
        pressure=pressure,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        chunks=chunks,
        fn_name="diagnose_cape_cin",
    )

    has_cls = any(x is not None for x in (t_cls, p_cls, rh_cls))
    t_cls_al: xr.DataArray | None
    p_cls_al: xr.DataArray | None
    rh_cls_al: xr.DataArray | None
    if has_cls:
        if t_cls is None or p_cls is None or rh_cls is None:
            raise ValueError("t_cls, p_cls, and rh_cls must all be provided together")
        t_cls_al = _align_orography_field(temperature, t_cls, hybrid_dim=vert_dim)
        p_cls_al = _align_orography_field(temperature, p_cls, hybrid_dim=vert_dim)
        rh_cls_al = _align_orography_field(temperature, rh_cls, hybrid_dim=vert_dim)
    else:
        t_cls_al = p_cls_al = rh_cls_al = None

    use_f32 = temperature.dtype == np.float32 and specific_humidity.dtype == np.float32
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    surf_dims, surf_shape, surf_coords = _surface_coords_and_dims(temperature, vert_dim)

    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            _resolve_vertical_streaming_plan(
                temperature,
                vdim=vert_dim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=2,
                name="diagnose_cape_cin",
            )
        )
        use_streaming_acc = (
            coord_mode == "hybrid"
            and resolved_type == 1
            and not has_cls
            and float(entrainment) == 0.0
            and bounds_dict is None
            and int(ncapeiter) == 5
            and int(ntcvim) == 1
            and float(gcapemin) == 1.0
            and float(gcinmax) == 0.0
            and float(gmiscinv) == 0.0
            and should_stream
        )
        if not use_streaming_acc:
            lead_chunks = _auto_lead_chunks_for_budget(
                temperature,
                vdim=vert_dim,
                n_3d_fields=2,
                name="diagnose_cape_cin",
                explicit_chunks=lead_chunks,
            )
        selections = list(_leading_chunk_selections(temperature, hybrid_dim=vert_dim, chunks=lead_chunks))
        single_chunk = len(selections) == 1
        want_mlcape = resolved_type == 6
        if single_chunk:
            cape_out = cin_out = lcl_lvl = lfc_lvl = el_lvl = lcl_p = lfc_p = el_p = tcvs_out = mlcape_out = None
        else:
            cape_out = np.empty(surf_shape, dtype=out_dtype)
            cin_out = np.empty(surf_shape, dtype=out_dtype)
            lcl_lvl = np.empty(surf_shape, dtype=np.int32)
            lfc_lvl = np.empty(surf_shape, dtype=np.int32)
            el_lvl = np.empty(surf_shape, dtype=np.int32)
            lcl_p = np.empty(surf_shape, dtype=out_dtype)
            lfc_p = np.empty(surf_shape, dtype=out_dtype)
            el_p = np.empty(surf_shape, dtype=out_dtype)
            tcvs_out = np.empty(surf_shape, dtype=out_dtype) if has_cls else None
            mlcape_out = np.empty(surf_shape, dtype=out_dtype) if want_mlcape else None

        fn = _native_vertical_fn("diagnose_cape_cin")
        for selection in selections:
            t_block = temperature.isel(selection) if selection else temperature
            q_block = specific_humidity.isel(selection) if selection else specific_humidity
            block_surf_shape = tuple(t_block.sizes[d] for d in surf_dims)

            if use_streaming_acc:
                from .streaming import StreamingCapeCinAccumulator

                assert ps is not None
                ps_block = _surface_block(ps, selection)
                acc = StreamingCapeCinAccumulator.hybrid(
                    ak,
                    bk,
                    _flatten_surface_columns(ps_block),
                    top_pressure_pa=0.0,
                    constants=tc,
                    input_itemsize=out_dtype.itemsize,
                )
                def _fetch_cape(ks: int, ke: int, _tb: Any = t_block, _qb: Any = q_block) -> tuple[Any, ...]:
                    return (
                        _view_da_strided_3d(_tb.isel({vert_dim: slice(ks, ke)}), vert_dim, out_dtype)[0],
                        _view_da_strided_3d(_qb.isel({vert_dim: slice(ks, ke)}), vert_dim, out_dtype)[0],
                    )

                s_res = _run_early_exit_hybrid_stream(
                    acc,
                    nlev=int(t_block.sizes[vert_dim]),
                    direction="bottom_up",
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                    fetch_fn=_fetch_cape,
                )
                cape_b = np.asarray(s_res["cape"], dtype=out_dtype).reshape(block_surf_shape)
                cin_b = np.asarray(s_res["cin"], dtype=out_dtype).reshape(block_surf_shape)
                lcl_lvl_b = np.asarray(s_res["lcl_level"], dtype=np.int32).reshape(block_surf_shape)
                lfc_lvl_b = np.asarray(s_res["lfc_level"], dtype=np.int32).reshape(block_surf_shape)
                el_lvl_b = np.asarray(s_res["el_level"], dtype=np.int32).reshape(block_surf_shape)
                lcl_p_b = np.asarray(s_res["lcl_pressure"], dtype=out_dtype).reshape(block_surf_shape)
                lfc_p_b = np.asarray(s_res["lfc_pressure"], dtype=out_dtype).reshape(block_surf_shape)
                el_p_b = np.asarray(s_res["el_pressure"], dtype=out_dtype).reshape(block_surf_shape)
                tcvs_b = None
                mlcape_b = None
            else:
                t_flat = _flatten_vertical_columns_typed(t_block, vert_dim, out_dtype)
                q_flat = _flatten_vertical_columns_typed(q_block, vert_dim, out_dtype)
                tc_flat = None if t_cls_al is None else _flatten_surface_columns(_surface_block(t_cls_al, selection))
                pc_flat = None if p_cls_al is None else _flatten_surface_columns(_surface_block(p_cls_al, selection))
                rc_flat = None if rh_cls_al is None else _flatten_surface_columns(_surface_block(rh_cls_al, selection))

                if coord_mode == "hybrid":
                    assert ps is not None
                    ps_block = _surface_block(ps, selection)
                    res = fn(
                        t_flat,
                        q_flat,
                        None,
                        ak,
                        bk,
                        _flatten_surface_columns(ps_block),
                        resolved_type,
                        resolved_ldmul,
                        float(entrainment),
                        float(mixed_layer_depth),
                        int(ncapeiter),
                        int(ntcvim),
                        float(gcapepsd),
                        ncapepsd,
                        bool(ladae),
                        float(gcapemin),
                        float(gcinmax),
                        float(gmiscinv),
                        bool(lneige),
                        tc_flat,
                        pc_flat,
                        rc_flat,
                        None,
                        constants=tc,
                        bounds=bounds_dict,
                    )
                else:
                    p_arg = (
                        p_resolved
                        if coord_mode == "pressure_1d"
                        else _flatten_vertical_columns_typed(
                            p_resolved.isel(selection) if selection else p_resolved,
                            vert_dim,
                            np.dtype(np.float64),
                        )
                    )
                    res = fn(
                        t_flat,
                        q_flat,
                        p_arg,
                        None,
                        None,
                        None,
                        resolved_type,
                        resolved_ldmul,
                        float(entrainment),
                        float(mixed_layer_depth),
                        int(ncapeiter),
                        int(ntcvim),
                        float(gcapepsd),
                        ncapepsd,
                        bool(ladae),
                        float(gcapemin),
                        float(gcinmax),
                        float(gmiscinv),
                        bool(lneige),
                        tc_flat,
                        pc_flat,
                        rc_flat,
                        None,
                        constants=tc,
                        bounds=bounds_dict,
                    )

                cape_b = np.asarray(res[0], dtype=out_dtype).reshape(block_surf_shape)
                cin_b = np.asarray(res[1], dtype=out_dtype).reshape(block_surf_shape)
                lcl_lvl_b = np.asarray(res[2], dtype=np.int32).reshape(block_surf_shape)
                lfc_lvl_b = np.asarray(res[3], dtype=np.int32).reshape(block_surf_shape)
                el_lvl_b = np.asarray(res[4], dtype=np.int32).reshape(block_surf_shape)
                lcl_p_b = np.asarray(res[5], dtype=out_dtype).reshape(block_surf_shape)
                lfc_p_b = np.asarray(res[6], dtype=out_dtype).reshape(block_surf_shape)
                el_p_b = np.asarray(res[7], dtype=out_dtype).reshape(block_surf_shape)
                tcvs_b = np.asarray(res[8], dtype=out_dtype).reshape(block_surf_shape) if has_cls else None
                mlcape_b = np.asarray(res[9], dtype=out_dtype).reshape(block_surf_shape) if want_mlcape else None

            if single_chunk:
                cape_out, cin_out = cape_b, cin_b
                lcl_lvl, lfc_lvl, el_lvl = lcl_lvl_b, lfc_lvl_b, el_lvl_b
                lcl_p, lfc_p, el_p = lcl_p_b, lfc_p_b, el_p_b
                tcvs_out, mlcape_out = tcvs_b, mlcape_b
            else:
                assert (
                    cape_out is not None
                    and cin_out is not None
                    and lcl_lvl is not None
                    and lfc_lvl is not None
                    and el_lvl is not None
                    and lcl_p is not None
                    and lfc_p is not None
                    and el_p is not None
                )
                idx = _surface_chunk_idx(selection, surf_dims)
                cape_out[idx] = cape_b
                cin_out[idx] = cin_b
                lcl_lvl[idx] = lcl_lvl_b
                lfc_lvl[idx] = lfc_lvl_b
                el_lvl[idx] = el_lvl_b
                lcl_p[idx] = lcl_p_b
                lfc_p[idx] = lfc_p_b
                el_p[idx] = el_p_b
                if tcvs_out is not None and tcvs_b is not None:
                    tcvs_out[idx] = tcvs_b
                if mlcape_out is not None and mlcape_b is not None:
                    mlcape_out[idx] = mlcape_b

    data_vars: dict[str, xr.DataArray] = {
        "cape": xr.DataArray(cape_out, dims=surf_dims, coords=surf_coords, attrs={"units": "J kg**-1", "long_name": "convective available potential energy", "vertical_native_path": "FPCICA/FPCINCAPE"}),
        "cin": xr.DataArray(cin_out, dims=surf_dims, coords=surf_coords, attrs={"units": "J kg**-1", "long_name": "convective inhibition", "vertical_native_path": "FPCICA/FPCINCAPE"}),
        "lcl_pressure": xr.DataArray(lcl_p, dims=surf_dims, coords=surf_coords, attrs={"units": "Pa", "long_name": "lifting condensation level pressure"}),
        "lfc_pressure": xr.DataArray(lfc_p, dims=surf_dims, coords=surf_coords, attrs={"units": "Pa", "long_name": "level of free convection pressure"}),
        "el_pressure": xr.DataArray(el_p, dims=surf_dims, coords=surf_coords, attrs={"units": "Pa", "long_name": "equilibrium level pressure"}),
        "lcl_level": xr.DataArray(lcl_lvl, dims=surf_dims, coords=surf_coords, attrs={"long_name": "1-based LCL level index (-1 if none)"}),
        "lfc_level": xr.DataArray(lfc_lvl, dims=surf_dims, coords=surf_coords, attrs={"long_name": "1-based LFC level index (-1 if none)"}),
        "el_level": xr.DataArray(el_lvl, dims=surf_dims, coords=surf_coords, attrs={"long_name": "1-based EL level index (-1 if none)"}),
    }
    if has_cls:
        data_vars["tcvs"] = xr.DataArray(tcvs_out, dims=surf_dims, coords=surf_coords, attrs={"units": "K", "long_name": "screen-level convective temperature"})
    if resolved_type == 6:
        data_vars["mlcape"] = xr.DataArray(mlcape_out, dims=surf_dims, coords=surf_coords, attrs={"units": "J kg**-1", "long_name": "lowest-layer mixed-layer CAPE"})

    attrs = dict(temperature.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "FPCICA/FPCINCAPE"
    attrs["cape_type"] = resolved_type
    attrs["parcel"] = parcel
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(f"fullpos diagnose_cape_cin cape_type={resolved_type}", tc),
        )
    return xr.Dataset(data_vars, attrs=attrs)


# ---------------------------------------------------------------------------
# 6. `FPSTRMM` & `FPSRH` (`fullpos/fpstrmm.F90`, `fullpos/fpsrh.F90`) + Bunkers
# ---------------------------------------------------------------------------


def diagnose_srh(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    orography_geopotential: xr.DataArray,
    temperature: xr.DataArray | None = None,
    specific_humidity: xr.DataArray | None = None,
    surface_pressure: xr.DataArray | None = None,
    hybrid_coefficients=None,
    geopotential: xr.DataArray | None = None,
    pressure: xr.DataArray | None = None,
    delp_neg: xr.DataArray | None = None,
    top_height: float = 3000.0,
    storm_motion: str | None = None,
    storm_motion_height: float = 6000.0,
    storm_u: xr.DataArray | float | None = None,
    storm_v: xr.DataArray | float | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    storm_deviation: float = 7.5,
) -> xr.Dataset:
    """Diagnose Storm-Relative Helicity [m2 s-2] via OpenIFS CY49R1 ``FPSRH`` + ``FPSTRMM`` / Bunkers.

    - ``top_height``: integration depth AGL in metres (e.g. ``1000.0`` for 0–1 km, ``3000.0``
      for 0–3 km OpenIFS ``RSRHH`` default, or any positive depth).
    - ``storm_motion``: ``"fpstrmm"`` (default OpenIFS CY49R1 pressure-weighted mean wind in
      lowest ``storm_motion_height=6000.0`` m AGL), ``"bunkers_right"``, ``"bunkers_left"``,
      or ``"explicit"`` (auto-selected when ``storm_u`` & ``storm_v`` are given).
    """
    tc = coerce_constants(constants)
    _ensure_xr_helpers()
    if not isinstance(u, xr.DataArray) or not isinstance(v, xr.DataArray):
        raise TypeError("u and v must be xarray.DataArray objects")
    if u.dims != v.dims or u.shape != v.shape:
        raise ValueError("u and v must have matching dimensions and shape")
    _validate_same_coords(u, v)

    if storm_motion is None:
        resolved_motion = "explicit" if (storm_u is not None or storm_v is not None) else "fpstrmm"
    else:
        resolved_motion = storm_motion.strip().lower()

    if isinstance(chunks, bool):
        raise ValueError("chunks must be an int or mapping")
    if isinstance(chunks, int):
        if int(chunks) <= 0:
            raise ValueError("chunk sizes must be positive")
    elif chunks is not None:
        unknown = set(chunks) - set(u.dims)
        if unknown:
            raise ValueError(f"chunks contains dimensions not present in u: {sorted(unknown)}")
        for size in chunks.values():
            if int(size) <= 0:
                raise ValueError("chunk sizes must be positive")

    hybrid_dim = _find_hybrid_dim(u)
    use_geop = geopotential is not None
    ak: np.ndarray | None
    bk: np.ndarray | None
    ps: xr.DataArray | None
    if not use_geop:
        if hybrid_dim is None:
            raise ValueError("diagnose_srh requires either hybrid model levels (with temperature/surface_pressure) or explicit geopotential=...")
        if temperature is None:
            raise ValueError("diagnose_srh on hybrid levels requires temperature=...")
        if not isinstance(temperature, xr.DataArray):
            raise TypeError("temperature must be an xarray.DataArray")
        if temperature.dims != u.dims or temperature.shape != u.shape:
            raise ValueError("temperature must match u/v dimensions and shape")
        _validate_same_coords(u, temperature)
        if specific_humidity is not None:
            if not isinstance(specific_humidity, xr.DataArray):
                raise TypeError("specific_humidity must be an xarray.DataArray")
            if specific_humidity.dims != u.dims or specific_humidity.shape != u.shape:
                raise ValueError("specific_humidity must match u/v dimensions and shape")
            _validate_same_coords(u, specific_humidity)
        assert hybrid_dim is not None
        vert_dim = hybrid_dim
        ak, bk = _resolve_hybrid_coefficients(u, hybrid_coefficients=hybrid_coefficients)
        expected_half = u.sizes[vert_dim] + 1
        ak, bk = _select_hybrid_coefficients_for_levels(
            u, hybrid_dim=vert_dim, ak=ak, bk=bk, expected_half_levels=expected_half
        )
        ps = _resolve_surface_pressure(u, surface_pressure=surface_pressure)
    else:
        if not isinstance(geopotential, xr.DataArray):
            raise TypeError("geopotential must be an xarray.DataArray")
        if geopotential.dims != u.dims or geopotential.shape != u.shape:
            raise ValueError("geopotential must match u/v dimensions and shape")
        _validate_same_coords(u, geopotential)
        vert_dim = hybrid_dim or next((d for d in _PRESSURE_DIM_NAMES if d in u.dims), None) or str(u.dims[0])
        ak = bk = ps = None

    orog = _align_orography_field(u, orography_geopotential, hybrid_dim=vert_dim)
    surf_dims, surf_shape, surf_coords = _surface_coords_and_dims(u, vert_dim)

    def _align_storm_comp(comp, cname: str) -> xr.DataArray | None:
        if comp is None:
            return None
        if isinstance(comp, xr.DataArray):
            return _align_orography_field(u, comp, hybrid_dim=vert_dim)
        return xr.DataArray(
            np.full(surf_shape, float(comp), dtype=np.float64),
            dims=surf_dims,
            coords=surf_coords,
            name=cname,
        )

    su_da = _align_storm_comp(storm_u, "storm_u")
    sv_da = _align_storm_comp(storm_v, "storm_v")
    if resolved_motion == "explicit" and (su_da is None or sv_da is None):
        raise ValueError("storm_motion='explicit' requires both storm_u=... and storm_v=...")

    use_f32 = (
        u.dtype == np.float32
        and v.dtype == np.float32
        and (temperature is None or temperature.dtype == np.float32)
        and (specific_humidity is None or specific_humidity.dtype == np.float32)
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            _resolve_vertical_streaming_plan(
                u,
                vdim=vert_dim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=3 + int(specific_humidity is not None),
                name="diagnose_srh",
            )
        )
        use_streaming_acc = not use_geop and resolved_motion == "explicit" and should_stream
        if not use_streaming_acc:
            lead_chunks = _auto_lead_chunks_for_budget(
                u,
                vdim=vert_dim,
                n_3d_fields=3 + int(specific_humidity is not None) + int(geopotential is not None),
                name="diagnose_srh",
                explicit_chunks=lead_chunks,
            )
        selections = list(_leading_chunk_selections(u, hybrid_dim=vert_dim, chunks=lead_chunks))
        single_chunk = len(selections) == 1
        if single_chunk:
            srh_out = su_out = sv_out = None
        else:
            srh_out = np.empty(surf_shape, dtype=out_dtype)
            su_out = np.empty(surf_shape, dtype=out_dtype)
            sv_out = np.empty(surf_shape, dtype=out_dtype)

        fn = _native_vertical_fn("diagnose_srh")
        for selection in selections:
            u_block = u.isel(selection) if selection else u
            v_block = v.isel(selection) if selection else v
            orog_block = _surface_block(orog, selection)
            su_block = None if su_da is None else _surface_block(su_da, selection)
            sv_block = None if sv_da is None else _surface_block(sv_da, selection)
            block_surf_shape = tuple(u_block.sizes[d] for d in surf_dims)

            orog_flat = _flatten_surface_columns(orog_block)
            su_flat = None if su_block is None else _flatten_surface_columns(su_block)
            sv_flat = None if sv_block is None else _flatten_surface_columns(sv_block)

            if use_streaming_acc:
                from .streaming import StreamingSrhAccumulator

                assert temperature is not None and ps is not None
                t_block = temperature.isel(selection) if selection else temperature
                q_block = (
                    specific_humidity.isel(selection)
                    if (specific_humidity is not None and selection)
                    else specific_humidity
                )
                ps_block = _surface_block(ps, selection)
                acc = StreamingSrhAccumulator.hybrid(
                    ak,
                    bk,
                    _flatten_surface_columns(ps_block),
                    su_flat,
                    sv_flat,
                    orog=orog_flat,
                    top_height_m=float(top_height),
                    constants=tc,
                    input_itemsize=out_dtype.itemsize,
                )
                def _fetch_srh(
                    ks: int,
                    ke: int,
                    _ub: Any = u_block,
                    _vb: Any = v_block,
                    _tb: Any = t_block,
                    _qb: Any = q_block,
                ) -> tuple[Any, ...]:
                    return (
                        _view_da_strided_3d(_ub.isel({vert_dim: slice(ks, ke)}), vert_dim, out_dtype)[0],
                        _view_da_strided_3d(_vb.isel({vert_dim: slice(ks, ke)}), vert_dim, out_dtype)[0],
                        _view_da_strided_3d(_tb.isel({vert_dim: slice(ks, ke)}), vert_dim, out_dtype)[0],
                        None if _qb is None else _view_da_strided_3d(_qb.isel({vert_dim: slice(ks, ke)}), vert_dim, out_dtype)[0],
                    )

                s_res = _run_early_exit_hybrid_stream(
                    acc,
                    nlev=int(u_block.sizes[vert_dim]),
                    direction="bottom_up",
                    explicit_chunk_levels=v_chunk_explicit,
                    storage_chunk_levels=storage_chunk_levels,
                    fetch_fn=_fetch_srh,
                )
                srh_b = np.asarray(s_res["srh"], dtype=out_dtype).reshape(block_surf_shape)
                su_b = np.asarray(s_res["storm_u"], dtype=out_dtype).reshape(block_surf_shape)
                sv_b = np.asarray(s_res["storm_v"], dtype=out_dtype).reshape(block_surf_shape)
            else:
                u_flat = _flatten_vertical_columns_typed(u_block, vert_dim, out_dtype)
                v_flat = _flatten_vertical_columns_typed(v_block, vert_dim, out_dtype)
                if not use_geop:
                    assert temperature is not None and ps is not None
                    t_block = temperature.isel(selection) if selection else temperature
                    q_block = (
                        specific_humidity.isel(selection)
                        if (specific_humidity is not None and selection)
                        else specific_humidity
                    )
                    ps_block = _surface_block(ps, selection)
                    srh_r, su_r, sv_r = fn(
                        u_flat,
                        v_flat,
                        orog_flat,
                        _flatten_vertical_columns_typed(t_block, vert_dim, out_dtype),
                        None if q_block is None else _flatten_vertical_columns_typed(q_block, vert_dim, out_dtype),
                        ak,
                        bk,
                        _flatten_surface_columns(ps_block),
                        None,
                        None,
                        None,
                        float(top_height),
                        resolved_motion,
                        float(storm_motion_height),
                        su_flat,
                        sv_flat,
                        constants=tc,
                        storm_deviation=float(storm_deviation),
                    )
                else:
                    assert geopotential is not None
                    g_block = geopotential.isel(selection) if selection else geopotential
                    p_block = pressure.isel(selection) if (pressure is not None and selection) else pressure
                    dp_block = delp_neg.isel(selection) if (delp_neg is not None and selection) else delp_neg
                    srh_r, su_r, sv_r = fn(
                        u_flat,
                        v_flat,
                        orog_flat,
                        None,
                        None,
                        None,
                        None,
                        None,
                        _flatten_vertical_columns_typed(g_block, vert_dim, np.dtype(np.float64)),
                        None if p_block is None else _flatten_vertical_columns_typed(p_block, vert_dim, np.dtype(np.float64)),
                        None if dp_block is None else _flatten_vertical_columns_typed(dp_block, vert_dim, np.dtype(np.float64)),
                        float(top_height),
                        resolved_motion,
                        float(storm_motion_height),
                        su_flat,
                        sv_flat,
                        constants=tc,
                        storm_deviation=float(storm_deviation),
                    )

                srh_b = np.asarray(srh_r, dtype=out_dtype).reshape(block_surf_shape)
                su_b = np.asarray(su_r, dtype=out_dtype).reshape(block_surf_shape)
                sv_b = np.asarray(sv_r, dtype=out_dtype).reshape(block_surf_shape)

            if single_chunk:
                srh_out, su_out, sv_out = srh_b, su_b, sv_b
            else:
                assert srh_out is not None and su_out is not None and sv_out is not None
                idx = _surface_chunk_idx(selection, surf_dims)
                srh_out[idx] = srh_b
                su_out[idx] = su_b
                sv_out[idx] = sv_b

    native_path = "FPSTRMM/FPSRH" if resolved_motion in {"fpstrmm", "mean", "openifs"} else f"FPSRH({resolved_motion})"
    data_vars = {
        "srh": xr.DataArray(
            srh_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "m**2 s**-2", "long_name": "storm-relative helicity", "vertical_native_path": native_path},
        ),
        "storm_u": xr.DataArray(
            su_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "m s**-1", "long_name": "storm motion eastward component", "vertical_native_path": native_path},
        ),
        "storm_v": xr.DataArray(
            sv_out,
            dims=surf_dims,
            coords=surf_coords,
            attrs={"units": "m s**-1", "long_name": "storm motion northward component", "vertical_native_path": native_path},
        ),
    }
    attrs = dict(u.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = native_path
    attrs["srh_top_height_m"] = float(top_height)
    attrs["storm_motion"] = resolved_motion
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_srh top_height={top_height:g} storm_motion={resolved_motion}",
                tc,
            ),
        )
    return xr.Dataset(data_vars, attrs=attrs)


# ---------------------------------------------------------------------------
# OpenIFS CY49R1 Vertical Edge Kernels: FPSATURCAP, PP2DINT, GPEPT, GPIET, CTVTOT
# ---------------------------------------------------------------------------


def _ensure_c_typed(arr: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    if arr.dtype == target_dtype and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=target_dtype)


def _run_da_per_col_thermo(
    primary: xr.DataArray,
    *,
    fields: tuple[xr.DataArray | None, ...],
    mode: str,
    vert_dim: str,
    p_spec,
    ak,
    bk,
    ps,
    out_dtype: np.dtype,
    chunks: dict[str, int] | int | None,
    op_name: str,
    fn,
    call_fn,
) -> xr.DataArray | np.ndarray:
    """Execute a per-column xarray thermo kernel across budget-bounded leading slabs."""
    n_fields = sum(f is not None for f in fields) + 1
    explicit_map = chunks if isinstance(chunks, Mapping) else None
    eff_chunks = _auto_lead_chunks_for_budget(
        primary,
        vdim=vert_dim,
        n_3d_fields=n_fields,
        include_output_3d=True,
        name=op_name,
        explicit_chunks=explicit_map,
    )
    selections = list(_leading_chunk_selections(primary, hybrid_dim=vert_dim, chunks=eff_chunks))
    single_chunk = len(selections) == 1
    out = None if single_chunk else np.empty(primary.shape, dtype=out_dtype)
    for selection in selections:
        p_b = primary.isel(selection) if selection else primary
        flats = [
            None if f is None else _flatten_vertical_columns_typed(f.isel(selection) if selection else f, vert_dim, out_dtype)
            for f in fields
        ]
        t_flat = _flatten_vertical_columns_typed(p_b, vert_dim, out_dtype)
        if mode == "hybrid":
            ps_b = _surface_block(ps, selection)
            res = call_fn(fn, t_flat, flats, mode, ak, bk, _flatten_surface_columns(ps_b), None)
        elif mode == "pressure_1d":
            res = call_fn(fn, t_flat, flats, mode, None, None, None, p_spec)
        else:
            p_blk = p_spec.isel(selection) if selection else p_spec
            res = call_fn(
                fn,
                t_flat,
                flats,
                mode,
                None,
                None,
                None,
                _flatten_vertical_columns_typed(p_blk, vert_dim, np.dtype(np.float64)),
            )
        unflat = _unflatten_vertical_columns_typed(
            res, p_b, vert_dim, vert_dim, p_b.sizes[vert_dim], out_dtype
        )
        if single_chunk:
            out = unflat
        else:
            assert out is not None
            out[
                _output_selection(
                    selection,
                    primary,
                    hybrid_dim=vert_dim,
                    nlevels=primary.sizes[vert_dim],
                )
            ] = unflat
    assert out is not None
    return out


def _run_per_col_thermo(
    primary: np.ndarray,
    *,
    fields: tuple[np.ndarray | None, ...],
    out_dtype: np.dtype,
    pressure,
    surface_pressure,
    hybrid_coefficients,
    op_name: str,
    hyb_fn_name: str,
    pres_fn_name: str,
    call_fn,
) -> np.ndarray:
    """Execute a per-column NumPy thermo kernel with ``ResourceBudget`` column batching."""
    lead_shape, nlev = primary.shape[:-1], primary.shape[-1]
    ncol = _prod(lead_shape)
    n_fields = 1 + sum(f is not None for f in fields) + 1
    batch_cols = _resolve_col_batch_size(
        ncol,
        nlev,
        out_dtype.itemsize,
        name=op_name,
        n_fields=n_fields,
    )
    if pressure is not None:
        p_arr = np.asarray(pressure, dtype=np.float64)
        is_p_1d = p_arr.ndim == 1
        fn = _native_vertical_fn(pres_fn_name)
        ak_1d = bk_1d = ps_1d = None
    else:
        if hybrid_coefficients is None or surface_pressure is None:
            raise ValueError(f"{op_name} requires `pressure` or (`hybrid_coefficients`, `surface_pressure`)")
        ak, bk = hybrid_coefficients
        ak_1d = np.ascontiguousarray(ak, dtype=np.float64)
        bk_1d = np.ascontiguousarray(bk, dtype=np.float64)
        ps_1d = np.ascontiguousarray(np.asarray(surface_pressure, dtype=np.float64).reshape(-1))
        p_arr = None
        is_p_1d = False
        fn = _native_vertical_fn(hyb_fn_name)

    if batch_cols >= ncol:
        t_2d = _ensure_c_typed(primary, out_dtype).reshape((-1, nlev))
        f_2ds = [None if f is None else _ensure_c_typed(f, out_dtype).reshape((-1, nlev)) for f in fields]
        p_in = None if p_arr is None else (np.ascontiguousarray(p_arr) if is_p_1d else np.ascontiguousarray(p_arr).reshape((-1, nlev)))
        res = call_fn(fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_1d)
        return np.asarray(res, dtype=out_dtype).reshape(lead_shape + (nlev,))

    out = np.empty(primary.shape, dtype=out_dtype)
    for nd_sl, c0, c1 in _iter_contiguous_col_slices(lead_shape, batch_cols):
        sl_full = nd_sl + (slice(None),)
        t_2d = _ensure_c_typed(primary[sl_full], out_dtype).reshape((-1, nlev))
        f_2ds = [
            None if f is None else _ensure_c_typed(f[sl_full], out_dtype).reshape((-1, nlev))
            for f in fields
        ]
        p_in = (
            None
            if p_arr is None
            else (np.ascontiguousarray(p_arr) if is_p_1d else np.ascontiguousarray(p_arr[sl_full]).reshape((-1, nlev)))
        )
        ps_sl = None if ps_1d is None else ps_1d[c0:c1]
        res = call_fn(fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_sl)
        out[sl_full] = np.asarray(res, dtype=out_dtype).reshape(primary[sl_full].shape)
    return out


def cap_saturation_humidity(
    temperature,
    specific_humidity,
    *,
    pressure=None,
    surface_pressure=None,
    hybrid_coefficients=None,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Cap specific humidity at saturation (OpenIFS CY49R1 ``FPSATURCAP``).

    Supports both NumPy arrays (2D ``(ncol, nlev)`` or N-D with last axis as vertical level)
    and ``xarray.DataArray`` inputs on explicit pressure levels or hybrid ``(ak, bk, ps)`` levels,
    preserving native ``float32`` / ``float64`` precision.
    """
    tc = coerce_constants(constants)
    if is_dataarray(temperature) and is_dataarray(specific_humidity):
        _ensure_xr_helpers()
        _validate_same_coords(temperature, specific_humidity)
        mode, vert_dim, p_spec, ak, bk, ps = _resolve_vertical_axis_and_pressure(
            temperature,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            chunks=chunks,
            fn_name="cap_saturation_humidity",
        )
        out_dtype = (
            np.dtype(np.float32)
            if temperature.dtype == np.float32 and specific_humidity.dtype == np.float32
            else np.dtype(np.float64)
        )
        fn = _native_vertical_fn(
            "cap_saturation_humidity_hybrid" if mode == "hybrid" else "cap_saturation_humidity"
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            out = _run_da_per_col_thermo(
                temperature,
                fields=(specific_humidity,),
                mode=mode,
                vert_dim=vert_dim,
                p_spec=p_spec,
                ak=ak,
                bk=bk,
                ps=ps,
                out_dtype=out_dtype,
                chunks=chunks,
                op_name="cap_saturation_humidity",
                fn=fn,
                call_fn=lambda _fn, t_f, f_fs, _m, _ak, _bk, _ps, _p: (
                    _fn(t_f, f_fs[0], _ak, _bk, _ps, constants=tc)
                    if _m == "hybrid"
                    else _fn(t_f, f_fs[0], _p, constants=tc)
                ),
            )
        attrs = dict(specific_humidity.attrs) if keep_attrs else {}
        attrs["vertical_native_path"] = "FPSATURCAP"
        if keep_attrs:
            attrs = append_history(attrs, format_history_with_constants("fullpos cap_saturation_humidity", tc))
        return xr.DataArray(out, dims=temperature.dims, coords=temperature.coords, name=specific_humidity.name, attrs=attrs)

    t_arr = np.asarray(temperature)
    q_arr = np.asarray(specific_humidity)
    if t_arr.shape != q_arr.shape:
        raise ValueError(f"specific_humidity shape {q_arr.shape} must match temperature shape {t_arr.shape}")
    if t_arr.ndim < 2:
        raise ValueError("cap_saturation_humidity expects at least 2D arrays (..., nlev)")
    out_dtype = np.dtype(np.float32) if (t_arr.dtype == np.float32 and q_arr.dtype == np.float32) else np.dtype(np.float64)
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        return _run_per_col_thermo(
            t_arr,
            fields=(q_arr,),
            out_dtype=out_dtype,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            op_name="cap_saturation_humidity",
            hyb_fn_name="cap_saturation_humidity_hybrid",
            pres_fn_name="cap_saturation_humidity",
            call_fn=lambda _fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_1d: (
                _fn(t_2d, f_2ds[0], p_in, constants=tc)
                if p_in is not None
                else _fn(t_2d, f_2ds[0], ak_1d, bk_1d, ps_1d, constants=tc)
            ),
        )


def pressure_pp2dint(
    values,
    *,
    levels=None,
    target_pressures=None,
    surface_pressure=None,
    hybrid_coefficients=None,
    log_pressure: bool = False,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
):
    """Interpolate hybrid-level fields to constant or per-column pressures using OpenIFS ``PP2DINT``.

    Supports linear-in-P (``log_pressure=False``) or linear-in-ln(P) (``log_pressure=True``)
    interpolation with exact CY49R1 ``IBL = MAX(2, KLEVB)`` top extrapolation and ``LDBELO``
    surface clamping. Accepts NumPy arrays or ``xarray.DataArray`` inputs in native ``f32``/``f64``.
    """
    if (levels is None) == (target_pressures is None):
        raise ValueError("pressure_pp2dint requires exactly one of `levels` or `target_pressures`")

    if is_dataarray(values):
        _ensure_xr_helpers()
        _validate_pressure_data_array(values, chunks=chunks)
        vert_dim = _find_hybrid_dim(values)
        if vert_dim is None:
            raise ValueError("pressure_pp2dint requires a hybrid model-level dimension on xarray input")
        ak, bk = _resolve_hybrid_coefficients(values, hybrid_coefficients=hybrid_coefficients)
        expected_half = values.sizes[vert_dim] + 1
        ak, bk = _select_hybrid_coefficients_for_levels(
            values, hybrid_dim=vert_dim, ak=ak, bk=bk, expected_half_levels=expected_half
        )
        ps = _resolve_surface_pressure(values, surface_pressure=surface_pressure)
        out_dtype = np.dtype(np.float32) if values.dtype == np.float32 else np.dtype(np.float64)

        if levels is not None:
            lv = _normalize_diagnostic_pressure_levels(levels)
            nout = int(lv.size)
            vert_axis = values.dims.index(vert_dim)
            out_shape = tuple(nout if i == vert_axis else s for i, s in enumerate(values.shape))
            out_dims = tuple("isobaricInPa" if d == vert_dim else d for d in values.dims)
            selections = list(_leading_chunk_selections(values, hybrid_dim=vert_dim, chunks=chunks))
            single_chunk = len(selections) == 1
            out = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
            fn = _native_vertical_fn("pressure_pp2dint")
            lead_dims = [d for d in values.dims if d != vert_dim]
            for selection in selections:
                v_b = values.isel(selection) if selection else values
                ps_b = _surface_block(ps, selection)
                res = fn(
                    _flatten_vertical_columns_typed(v_b, vert_dim, out_dtype),
                    ak,
                    bk,
                    _flatten_surface_columns(ps_b),
                    lv,
                    bool(log_pressure),
                )
                lead_shape = tuple(v_b.sizes[d] for d in lead_dims)
                arr_b = np.asarray(res, dtype=out_dtype).reshape(lead_shape + (nout,))
                if vert_axis != len(lead_dims):
                    arr_b = np.moveaxis(arr_b, -1, vert_axis)
                if single_chunk:
                    out = arr_b
                else:
                    assert out is not None
                    out_sel = tuple(
                        slice(None) if d == vert_dim else selection.get(d, slice(None))
                        for d in values.dims
                    )
                    out[out_sel] = arr_b
            coords = {k: v for k, v in values.coords.items() if vert_dim not in v.dims}
            coords["isobaricInPa"] = lv
            attrs = dict(values.attrs) if keep_attrs else {}
            attrs["vertical_native_path"] = "PP2DINT"
            if keep_attrs:
                attrs = append_history(attrs, f"fullpos pressure_pp2dint log_pressure={bool(log_pressure)}")
            return xr.DataArray(out, dims=out_dims, coords=coords, name=values.name, attrs=attrs)

        # Per-column target_pressures
        tgt_da = target_pressures if isinstance(target_pressures, xr.DataArray) else xr.DataArray(
            np.asarray(target_pressures, dtype=np.float64),
            dims=tuple(d for d in values.dims if d != vert_dim) + ("target_level",),
        )
        tgt_vert_dim = str(next((d for d in tgt_da.dims if d not in values.dims), tgt_da.dims[-1]))
        nout = tgt_da.sizes[tgt_vert_dim]
        lead_dims = [str(d) for d in values.dims if d != vert_dim]
        out_dims = tuple(lead_dims) + (tgt_vert_dim,)
        out_shape = tuple(values.sizes[d] for d in lead_dims) + (nout,)
        selections = list(_leading_chunk_selections(values, hybrid_dim=vert_dim, chunks=chunks))
        single_chunk = len(selections) == 1
        out = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
        fn = _native_vertical_fn("column_pressure_pp2dint")
        for selection in selections:
            v_b = values.isel(selection) if selection else values
            t_b = tgt_da.isel({k: v for k, v in selection.items() if k in tgt_da.dims}) if selection else tgt_da
            ps_b = _surface_block(ps, selection)
            res = fn(
                _flatten_vertical_columns_typed(v_b, vert_dim, out_dtype),
                ak,
                bk,
                _flatten_surface_columns(ps_b),
                _flatten_vertical_columns_typed(t_b, tgt_vert_dim, np.dtype(np.float64)),
                bool(log_pressure),
            )
            block_lead = tuple(v_b.sizes[d] for d in lead_dims)
            arr_b = np.asarray(res, dtype=out_dtype).reshape(block_lead + (nout,))
            if single_chunk:
                out = arr_b
            else:
                assert out is not None
                out_sel = tuple(selection.get(d, slice(None)) for d in lead_dims) + (slice(None),)
                out[out_sel] = arr_b
        coords = {k: v for k, v in values.coords.items() if vert_dim not in v.dims}
        if tgt_vert_dim in tgt_da.coords:
            coords[tgt_vert_dim] = tgt_da.coords[tgt_vert_dim]
        attrs = dict(values.attrs) if keep_attrs else {}
        attrs["vertical_native_path"] = "PP2DINT"
        if keep_attrs:
            attrs = append_history(attrs, f"fullpos pressure_pp2dint log_pressure={bool(log_pressure)}")
        return xr.DataArray(out, dims=out_dims, coords=coords, name=values.name, attrs=attrs)

    # NumPy path
    if hybrid_coefficients is None or surface_pressure is None:
        raise ValueError("pressure_pp2dint requires `hybrid_coefficients=(ak, bk)` and `surface_pressure`")
    ak, bk = hybrid_coefficients
    ak_1d = np.ascontiguousarray(ak, dtype=np.float64)
    bk_1d = np.ascontiguousarray(bk, dtype=np.float64)
    ps_1d = np.ascontiguousarray(np.asarray(surface_pressure, dtype=np.float64).reshape(-1))
    arr = np.asarray(values)
    if arr.ndim < 2:
        raise ValueError("pressure_pp2dint expects at least 2D array (..., nlev)")
    out_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    lead_shape, nlev = arr.shape[:-1], arr.shape[-1]
    v_2d = _ensure_c_typed(arr, out_dtype).reshape((-1, nlev))
    if levels is not None:
        lv = np.ascontiguousarray(levels, dtype=np.float64).reshape(-1)
        res = _native_vertical_fn("pressure_pp2dint")(v_2d, ak_1d, bk_1d, ps_1d, lv, bool(log_pressure))
        return np.asarray(res, dtype=out_dtype).reshape(lead_shape + (int(lv.size),))
    tgt = np.ascontiguousarray(target_pressures, dtype=np.float64)
    nout = tgt.shape[-1]
    res = _native_vertical_fn("column_pressure_pp2dint")(
        v_2d, ak_1d, bk_1d, ps_1d, tgt.reshape((-1, nout)), bool(log_pressure)
    )
    return np.asarray(res, dtype=out_dtype).reshape(lead_shape + (nout,))


def gpept(
    temperature,
    *,
    pressure=None,
    theta=None,
    surface_pressure=None,
    hybrid_coefficients=None,
    lneige: bool = True,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Diagnose equivalent potential temperature (OpenIFS CY49R1 ``GPEPT``).

    Supports explicit 1D/2D ``pressure`` or hybrid ``(ak, bk, ps)`` levels, optional
    precomputed ``theta``, ``lneige`` mixed-phase toggle, and native ``f32``/``f64``.
    """
    tc = coerce_constants(constants)
    if is_dataarray(temperature):
        _ensure_xr_helpers()
        if theta is not None and isinstance(theta, xr.DataArray):
            _validate_same_coords(temperature, theta)
        mode, vert_dim, p_spec, ak, bk, ps = _resolve_vertical_axis_and_pressure(
            temperature,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            chunks=chunks,
            fn_name="gpept",
        )
        theta_is_f32 = theta is None or (
            theta.dtype if hasattr(theta, "dtype") else np.asarray(theta).dtype
        ) == np.float32
        out_dtype = np.dtype(np.float32) if (temperature.dtype == np.float32 and theta_is_f32) else np.dtype(np.float64)
        fn = _native_vertical_fn("gpept_hybrid" if mode == "hybrid" else "gpept")
        theta_da = (
            None
            if theta is None
            else (theta if isinstance(theta, xr.DataArray) else xr.DataArray(theta, dims=temperature.dims, coords=temperature.coords))
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            out = _run_da_per_col_thermo(
                temperature,
                fields=(theta_da,),
                mode=mode,
                vert_dim=vert_dim,
                p_spec=p_spec,
                ak=ak,
                bk=bk,
                ps=ps,
                out_dtype=out_dtype,
                chunks=chunks,
                op_name="gpept",
                fn=fn,
                call_fn=lambda _fn, t_f, f_fs, _m, _ak, _bk, _ps, _p: (
                    _fn(t_f, _ak, _bk, _ps, theta=f_fs[0], lneige=bool(lneige), constants=tc)
                    if _m == "hybrid"
                    else _fn(t_f, _p, theta=f_fs[0], lneige=bool(lneige), constants=tc)
                ),
            )
        attrs = dict(temperature.attrs) if keep_attrs else {}
        attrs.update({"units": "K", "long_name": "equivalent potential temperature", "vertical_native_path": "GPEPT"})
        if keep_attrs:
            attrs = append_history(attrs, format_history_with_constants("fullpos gpept", tc))
        return xr.DataArray(out, dims=temperature.dims, coords=temperature.coords, name="theta_e", attrs=attrs)

    t_arr = np.asarray(temperature)
    if t_arr.ndim < 2:
        raise ValueError("gpept expects at least 2D array (..., nlev)")
    th_arr = None if theta is None else np.asarray(theta)
    out_dtype = (
        np.dtype(np.float32)
        if t_arr.dtype == np.float32 and (th_arr is None or th_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        return _run_per_col_thermo(
            t_arr,
            fields=(th_arr,),
            out_dtype=out_dtype,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            op_name="gpept",
            hyb_fn_name="gpept_hybrid",
            pres_fn_name="gpept",
            call_fn=lambda _fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_1d: (
                _fn(t_2d, p_in, theta=f_2ds[0], lneige=bool(lneige), constants=tc)
                if p_in is not None
                else _fn(t_2d, ak_1d, bk_1d, ps_1d, theta=f_2ds[0], lneige=bool(lneige), constants=tc)
            ),
        )


def gpiet(
    temperature,
    specific_humidity,
    *,
    pressure=None,
    cp=None,
    surface_pressure=None,
    hybrid_coefficients=None,
    lneige: bool = True,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Diagnose isobaric equivalent temperature (OpenIFS CY49R1 ``GPIET``).

    Supports explicit 1D/2D ``pressure`` or hybrid ``(ak, bk, ps)`` levels, optional
    moist ``cp``, ``lneige`` mixed-phase toggle, and native ``f32``/``f64``.
    """
    tc = coerce_constants(constants)
    if is_dataarray(temperature) and is_dataarray(specific_humidity):
        _ensure_xr_helpers()
        _validate_same_coords(temperature, specific_humidity)
        if cp is not None and isinstance(cp, xr.DataArray):
            _validate_same_coords(temperature, cp)
        mode, vert_dim, p_spec, ak, bk, ps = _resolve_vertical_axis_and_pressure(
            temperature,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            chunks=chunks,
            fn_name="gpiet",
        )
        cp_is_f32 = cp is None or (
            cp.dtype if hasattr(cp, "dtype") else np.asarray(cp).dtype
        ) == np.float32
        out_dtype = (
            np.dtype(np.float32)
            if (temperature.dtype == np.float32 and specific_humidity.dtype == np.float32 and cp_is_f32)
            else np.dtype(np.float64)
        )
        fn = _native_vertical_fn("gpiet_hybrid" if mode == "hybrid" else "gpiet")
        cp_da = (
            None
            if cp is None
            else (cp if isinstance(cp, xr.DataArray) else xr.DataArray(cp, dims=temperature.dims, coords=temperature.coords))
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            out = _run_da_per_col_thermo(
                temperature,
                fields=(specific_humidity, cp_da),
                mode=mode,
                vert_dim=vert_dim,
                p_spec=p_spec,
                ak=ak,
                bk=bk,
                ps=ps,
                out_dtype=out_dtype,
                chunks=chunks,
                op_name="gpiet",
                fn=fn,
                call_fn=lambda _fn, t_f, f_fs, _m, _ak, _bk, _ps, _p: (
                    _fn(t_f, f_fs[0], _ak, _bk, _ps, cp=f_fs[1], lneige=bool(lneige), constants=tc)
                    if _m == "hybrid"
                    else _fn(t_f, f_fs[0], _p, cp=f_fs[1], lneige=bool(lneige), constants=tc)
                ),
            )
        attrs = dict(temperature.attrs) if keep_attrs else {}
        attrs.update({"units": "K", "long_name": "isobaric equivalent temperature", "vertical_native_path": "GPIET"})
        if keep_attrs:
            attrs = append_history(attrs, format_history_with_constants("fullpos gpiet", tc))
        return xr.DataArray(out, dims=temperature.dims, coords=temperature.coords, name="t_ie", attrs=attrs)

    t_arr = np.asarray(temperature)
    q_arr = np.asarray(specific_humidity)
    if t_arr.shape != q_arr.shape:
        raise ValueError(f"specific_humidity shape {q_arr.shape} must match temperature shape {t_arr.shape}")
    if t_arr.ndim < 2:
        raise ValueError("gpiet expects at least 2D arrays (..., nlev)")
    cp_arr = None if cp is None else np.asarray(cp)
    out_dtype = (
        np.dtype(np.float32)
        if t_arr.dtype == np.float32 and q_arr.dtype == np.float32 and (cp_arr is None or cp_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        return _run_per_col_thermo(
            t_arr,
            fields=(q_arr, cp_arr),
            out_dtype=out_dtype,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            op_name="gpiet",
            hyb_fn_name="gpiet_hybrid",
            pres_fn_name="gpiet",
            call_fn=lambda _fn, t_2d, f_2ds, p_in, ak_1d, bk_1d, ps_1d: (
                _fn(t_2d, f_2ds[0], p_in, cp=f_2ds[1], lneige=bool(lneige), constants=tc)
                if p_in is not None
                else _fn(t_2d, f_2ds[0], ak_1d, bk_1d, ps_1d, cp=f_2ds[1], lneige=bool(lneige), constants=tc)
            ),
        )


def ctvtot(
    temperature,
    specific_humidity,
    *,
    to_virtual: bool = True,
    chunks: dict[str, int] | None = None,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    """Convert temperature <-> virtual temperature (OpenIFS CY49R1 ``CTVTOT``).

    Preserves arbitrary N-D array/DataArray shapes and native ``float32`` / ``float64`` precision.
    """
    tc = coerce_constants(constants)
    fn = _native_vertical_fn("ctvtot")
    if is_dataarray(temperature) and is_dataarray(specific_humidity):
        _ensure_xr_helpers()
        _validate_same_coords(temperature, specific_humidity)
        out_dtype = (
            np.dtype(np.float32)
            if temperature.dtype == np.float32 and specific_humidity.dtype == np.float32
            else np.dtype(np.float64)
        )
        with _budget_ctx(max_mem), scoped_threads(num_threads):
            eff_chunks = _auto_lead_chunks_for_budget(
                temperature,
                vdim=None,
                n_3d_fields=2,
                include_output_3d=True,
                name="ctvtot",
                explicit_chunks=chunks if isinstance(chunks, Mapping) else None,
            )
            selections = list(_leading_chunk_selections(temperature, hybrid_dim="__none__", chunks=eff_chunks))
            single_chunk = len(selections) == 1
            res = None if single_chunk else np.empty(temperature.shape, dtype=out_dtype)
            for selection in selections:
                t_b = temperature.isel(selection) if selection else temperature
                q_b = specific_humidity.isel(selection) if selection else specific_humidity
                t_c = _ensure_c_typed(np.asarray(t_b.values), out_dtype)
                q_c = _ensure_c_typed(np.asarray(q_b.values), out_dtype)
                r_b = np.asarray(fn(t_c, q_c, bool(to_virtual), constants=tc), dtype=out_dtype)
                if single_chunk:
                    res = r_b
                else:
                    assert res is not None
                    res[tuple(selection.get(d, slice(None)) for d in temperature.dims)] = r_b
        attrs = dict(temperature.attrs) if keep_attrs else {}
        attrs["vertical_native_path"] = "CTVTOT"
        if keep_attrs:
            attrs = append_history(attrs, format_history_with_constants("fullpos ctvtot", tc))
        name = "tv" if to_virtual else "t"
        return xr.DataArray(res, dims=temperature.dims, coords=temperature.coords, name=name, attrs=attrs)

    t_arr = np.asarray(temperature)
    q_arr = np.asarray(specific_humidity)
    if t_arr.shape != q_arr.shape:
        raise ValueError(f"specific_humidity shape {q_arr.shape} must match temperature shape {t_arr.shape}")
    out_dtype = (
        np.dtype(np.float32)
        if t_arr.dtype == np.float32 and q_arr.dtype == np.float32
        else np.dtype(np.float64)
    )
    with _budget_ctx(max_mem), scoped_threads(num_threads):
        batch_elems = _resolve_col_batch_size(
            max(1, int(t_arr.size)),
            1,
            out_dtype.itemsize,
            name="ctvtot",
            n_fields=3,
        )
        if batch_elems >= max(1, int(t_arr.size)):
            t_c = _ensure_c_typed(t_arr, out_dtype)
            q_c = _ensure_c_typed(q_arr, out_dtype)
            return np.asarray(fn(t_c, q_c, bool(to_virtual), constants=tc), dtype=out_dtype)
        out = np.empty(t_arr.shape, dtype=out_dtype)
        for nd_sl, _, _ in _iter_contiguous_col_slices(t_arr.shape, batch_elems):
            t_c = _ensure_c_typed(t_arr[nd_sl], out_dtype)
            q_c = _ensure_c_typed(q_arr[nd_sl], out_dtype)
            out[nd_sl] = np.asarray(fn(t_c, q_c, bool(to_virtual), constants=tc), dtype=out_dtype)
        return out
