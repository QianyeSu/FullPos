from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._grid_utils import _find_packed_dim, _native_pl
from .._resource_budget import resolve_slab_chunk_size, scoped_threads
from .._xarray_compat import import_xarray, is_dataarray

if TYPE_CHECKING:
    import xarray as xr
from ..grids import (
    GaussianGrid,
    gaussian_latitudes,
    infer_grid_name_from_shape,
    parse_grid,
)
from ..metadata import append_history, resolve_source_grid
from ..native import add_native_runtime_dir
from ._hybrid import _hybrid_aux_var_names, _is_lnsp_dataarray
from ._stream_dispatch import (
    build_vertical_operator_profile,
    dispatch_geopotential_interp,
    is_streaming_dataarray,
    parse_chunks_arg,
    resolve_interp_streaming_plan,
    resolve_leading_slab_chunks,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .pressure import (
    _align_surface_pressure,
    _find_hybrid_dim,
    _flatten_hybrid_columns,
    _flatten_surface_columns,
    _get_vertical_native,
    _leading_chunk_selections,
    _normalize_surface_pressure,
    _output_selection,
    _resolve_hybrid_coefficients,
    _resolve_surface_pressure,
    _select_hybrid_coefficients_for_levels,
    _surface_block,
    _unflatten_output_columns,
    _validate_pressure_data_array,
    _validate_same_coords,
)

DERIVED_POS_VARIABLES = frozenset({"z", "gh", "r", "rh"})
_PRESSURE_DIM_NAMES = ("pressure", "plev", "isobaricInhPa", "isobaricInPa")
_NATIVE_VERTICAL_FN_CACHE: dict[str, object] = {}
_ECTRANS_MOD = None


def _get_ectrans_mod():
    global _ECTRANS_MOD
    if _ECTRANS_MOD is None:
        add_native_runtime_dir()
        from fullpos import _ectrans

        _ECTRANS_MOD = _ectrans
    return _ECTRANS_MOD


def _native_vertical_fn(name: str):
    """Resolve a native vertical Rust symbol from `_vertical_native` or `_fullpos_rs`."""
    cached = _NATIVE_VERTICAL_FN_CACHE.get(name)
    if cached is not None:
        return cached
    _vertical_native = _get_vertical_native()
    fn = getattr(_vertical_native, name, None)
    if fn is not None:
        _NATIVE_VERTICAL_FN_CACHE[name] = fn
        return fn
    from fullpos import _fullpos_rs

    fn = getattr(_fullpos_rs, name)
    _NATIVE_VERTICAL_FN_CACHE[name] = fn
    return fn


@dataclass(frozen=True, slots=True)
class PotentialVorticityDiagnostic:
    """Model-level outputs from native FULLPOS ``GPPVO``."""

    potential_vorticity: xr.DataArray
    potential_temperature: xr.DataArray


def diagnose_potential_vorticity(
    *,
    u: xr.DataArray,
    v: xr.DataArray,
    temperature: xr.DataArray,
    surface_pressure: xr.DataArray,
    coriolis: xr.DataArray | None = None,
    relative_vorticity: xr.DataArray | None = None,
    temperature_meridional_gradient: xr.DataArray | None = None,
    temperature_zonal_gradient: xr.DataArray | None = None,
    surface_pressure_meridional_gradient: xr.DataArray | None = None,
    surface_pressure_zonal_gradient: xr.DataArray | None = None,
    kappa: xr.DataArray | None = None,
    specific_humidity: xr.DataArray | None = None,
    source_grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    chunks: dict[str, int] | None = None,
    hybrid_coefficients=None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
    num_threads: int | None = None,
) -> PotentialVorticityDiagnostic:
    """Diagnose model-level PV and theta with native FULLPOS ``GPPVO``.

    The numerical chain is native: ECTRANS prepares relative vorticity and
    scalar horizontal derivatives when they are not supplied, FULLPOS
    ``GPRCP`` computes ``kappa`` from specific humidity when needed, and
    FULLPOS ``GPPVO`` computes PV/theta.
    """
    tc = coerce_constants(constants)
    _validate_pv_core_inputs(
        u=u,
        v=v,
        temperature=temperature,
    )
    hybrid_dim = _find_hybrid_dim(temperature)
    assert hybrid_dim is not None
    needs_ectrans = _needs_ectrans_diagnostics(
        relative_vorticity=relative_vorticity,
        temperature_meridional_gradient=temperature_meridional_gradient,
        temperature_zonal_gradient=temperature_zonal_gradient,
        surface_pressure_meridional_gradient=surface_pressure_meridional_gradient,
        surface_pressure_zonal_gradient=surface_pressure_zonal_gradient,
    )
    grid: GaussianGrid | None = None
    horizontal_dims: tuple[str, ...] | None = None
    if needs_ectrans or coriolis is None:
        grid = _resolve_grid(temperature, source_grid=source_grid)
        horizontal_dims = _horizontal_dims(temperature, grid)

    ak, bk = _resolve_hybrid_coefficients(temperature, hybrid_coefficients=hybrid_coefficients)
    expected_half_levels = temperature.sizes[hybrid_dim] + 1
    ak, bk = _select_hybrid_coefficients_for_levels(
        temperature,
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
    surface_pressure = _broadcast_surface_vector(surface_pressure, temperature, hybrid_dim=hybrid_dim, name="surface_pressure")
    if coriolis is None:
        assert grid is not None and horizontal_dims is not None
        coriolis = _auto_coriolis(temperature, grid=grid, horizontal_dims=horizontal_dims, hybrid_dim=hybrid_dim)
    else:
        coriolis = _broadcast_surface_vector(coriolis, temperature, hybrid_dim=hybrid_dim, name="coriolis")

    # Validate pre-supplied fields before entering slabbed execution.
    for opt_name, opt_da in (
        ("relative_vorticity", relative_vorticity),
        ("temperature_meridional_gradient", temperature_meridional_gradient),
        ("temperature_zonal_gradient", temperature_zonal_gradient),
    ):
        if opt_da is not None:
            if not is_dataarray(opt_da):
                raise TypeError(f"{opt_name} must be an xarray.DataArray")
            _validate_pressure_data_array(opt_da, chunks=None, variable_name=opt_name)
            if opt_da.dims != u.dims or opt_da.shape != u.shape:
                raise ValueError(f"{opt_name} must have the same dimensions and shape as u")
            _validate_same_coords(u, opt_da)

    spm = (
        None
        if surface_pressure_meridional_gradient is None
        else _broadcast_surface_vector(
            surface_pressure_meridional_gradient,
            temperature,
            hybrid_dim=hybrid_dim,
            name="surface_pressure_meridional_gradient",
        )
    )
    spl = (
        None
        if surface_pressure_zonal_gradient is None
        else _broadcast_surface_vector(
            surface_pressure_zonal_gradient,
            temperature,
            hybrid_dim=hybrid_dim,
            name="surface_pressure_zonal_gradient",
        )
    )
    if kappa is not None:
        if not is_dataarray(kappa):
            raise TypeError("kappa must be an xarray.DataArray")
        _validate_pressure_data_array(kappa, chunks=None, variable_name="kappa")
        if kappa.dims != temperature.dims or kappa.shape != temperature.shape:
            raise ValueError("kappa must have the same dimensions and shape as temperature")
        _validate_same_coords(temperature, kappa)
    elif specific_humidity is None:
        raise ValueError("diagnose_potential_vorticity requires either kappa=... or specific_humidity=... for native FULLPOS GPRCP")
    else:
        if not is_dataarray(specific_humidity):
            raise TypeError("specific_humidity must be an xarray.DataArray")
        _validate_pressure_data_array(specific_humidity, chunks=chunks, variable_name="specific_humidity")
        if specific_humidity.dims != temperature.dims or specific_humidity.shape != temperature.shape:
            raise ValueError("specific_humidity must have the same dimensions and shape as temperature")
        _validate_same_coords(temperature, specific_humidity)

    eff_ntrunc: int | None = None
    if needs_ectrans:
        assert grid is not None and horizontal_dims is not None
        _validate_spectral_chunks(temperature, hybrid_dim=hybrid_dim, horizontal_dims=horizontal_dims, chunks=chunks)
        eff_ntrunc = _normalize_ntrunc(grid, ntrunc)
        _, lead_chunks = parse_chunks_arg(chunks, hybrid_dim)
        if lead_chunks is None and auto_stream is not False:
            lead_chunks = resolve_leading_slab_chunks(
                temperature,
                exclude_dims=(hybrid_dim, *horizontal_dims),
                vdim=hybrid_dim,
                n_fields=8,
                vertical_streaming_supported=False,
            )
        selections = list(
            _spectral_chunk_selections(
                temperature, hybrid_dim=hybrid_dim, horizontal_dims=horizontal_dims, chunks=lead_chunks
            )
        )
    else:
        _validate_pressure_data_array(temperature, chunks=chunks, variable_name="temperature")
        _, lead_chunks = parse_chunks_arg(chunks, hybrid_dim)
        if lead_chunks is None and auto_stream is not False:
            lead_chunks = resolve_leading_slab_chunks(
                temperature,
                exclude_dims=(hybrid_dim,),
                vdim=hybrid_dim,
                n_fields=8,
                vertical_streaming_supported=False,
            )
        selections = list(_leading_chunk_selections(temperature, hybrid_dim=hybrid_dim, chunks=lead_chunks))

    _vertical_native = _get_vertical_native()
    nlev = int(temperature.sizes[hybrid_dim])
    single_chunk = len(selections) == 1
    pv_values = None if single_chunk else np.empty(temperature.shape, dtype=np.float64)
    theta_values = None if single_chunk else np.empty(temperature.shape, dtype=np.float64)

    with scoped_threads(num_threads):
        for selection in selections:
            u_b = u.isel(selection) if selection else u
            v_b = v.isel(selection) if selection else v
            t_b = temperature.isel(selection) if selection else temperature
            sp_b = _surface_block(surface_pressure, selection)
            cor_b = _surface_block(coriolis, selection)

            if needs_ectrans:
                assert grid is not None and horizontal_dims is not None and eff_ntrunc is not None
                rv_arr, tm_arr, tl_arr, spm_arr, spl_arr = _run_ectrans_diagnostics_block(
                    u_b,
                    v_b,
                    t_b,
                    sp_b,
                    grid=grid,
                    horizontal_dims=horizontal_dims,
                    hybrid_dim=hybrid_dim,
                    ntrunc=eff_ntrunc,
                )
                rv_flat = (
                    _flatten_hybrid_columns(relative_vorticity.isel(selection) if selection else relative_vorticity, hybrid_dim)
                    if relative_vorticity is not None
                    else _flatten_hybrid_array(rv_arr, t_b.dims.index(hybrid_dim))
                )
                tm_flat = (
                    _flatten_hybrid_columns(
                        temperature_meridional_gradient.isel(selection) if selection else temperature_meridional_gradient,
                        hybrid_dim,
                    )
                    if temperature_meridional_gradient is not None
                    else _flatten_hybrid_array(tm_arr, t_b.dims.index(hybrid_dim))
                )
                tl_flat = (
                    _flatten_hybrid_columns(
                        temperature_zonal_gradient.isel(selection) if selection else temperature_zonal_gradient,
                        hybrid_dim,
                    )
                    if temperature_zonal_gradient is not None
                    else _flatten_hybrid_array(tl_arr, t_b.dims.index(hybrid_dim))
                )
                spm_flat = (
                    _flatten_surface_columns(_surface_block(spm, selection))
                    if spm is not None
                    else np.ascontiguousarray(spm_arr, dtype=np.float64).reshape(-1)
                )
                spl_flat = (
                    _flatten_surface_columns(_surface_block(spl, selection))
                    if spl is not None
                    else np.ascontiguousarray(spl_arr, dtype=np.float64).reshape(-1)
                )
            else:
                assert (
                    relative_vorticity is not None
                    and temperature_meridional_gradient is not None
                    and temperature_zonal_gradient is not None
                    and spm is not None
                    and spl is not None
                )
                rv_flat = _flatten_hybrid_columns(
                    relative_vorticity.isel(selection) if selection else relative_vorticity, hybrid_dim
                )
                tm_flat = _flatten_hybrid_columns(
                    temperature_meridional_gradient.isel(selection) if selection else temperature_meridional_gradient,
                    hybrid_dim,
                )
                tl_flat = _flatten_hybrid_columns(
                    temperature_zonal_gradient.isel(selection) if selection else temperature_zonal_gradient,
                    hybrid_dim,
                )
                spm_flat = _flatten_surface_columns(_surface_block(spm, selection))
                spl_flat = _flatten_surface_columns(_surface_block(spl, selection))

            if kappa is not None:
                kappa_flat = _flatten_hybrid_columns(kappa.isel(selection) if selection else kappa, hybrid_dim)
            else:
                assert specific_humidity is not None
                q_b = specific_humidity.isel(selection) if selection else specific_humidity
                kappa_flat = _vertical_native.gprcp_kappa(
                    _flatten_hybrid_columns(q_b, hybrid_dim),
                    constants=tc,
                )

            pv_native, theta_native = _vertical_native.diagnose_potential_vorticity(
                _flatten_hybrid_columns(u_b, hybrid_dim),
                _flatten_hybrid_columns(v_b, hybrid_dim),
                _flatten_hybrid_columns(t_b, hybrid_dim),
                rv_flat,
                tm_flat,
                tl_flat,
                spm_flat,
                spl_flat,
                kappa_flat,
                ak,
                bk,
                _flatten_surface_columns(sp_b),
                _flatten_surface_columns(cor_b),
                constants=tc,
            )
            pv_unflat = _unflatten_output_columns(pv_native, t_b, hybrid_dim, nlev)
            theta_unflat = _unflatten_output_columns(theta_native, t_b, hybrid_dim, nlev)
            if single_chunk:
                pv_values = pv_unflat
                theta_values = theta_unflat
            else:
                assert pv_values is not None and theta_values is not None
                target = _output_selection(selection, temperature, hybrid_dim=hybrid_dim, nlevels=nlev)
                pv_values[target] = pv_unflat
                theta_values[target] = theta_unflat

    assert pv_values is not None and theta_values is not None
    pv = _wrap_diagnostic_output(
        temperature,
        pv_values,
        name="potential_vorticity",
        attrs_name="potential_vorticity",
        keep_attrs=keep_attrs,
        constants=tc,
    )
    theta = _wrap_diagnostic_output(
        temperature,
        theta_values,
        name="potential_temperature",
        attrs_name="potential_temperature",
        keep_attrs=keep_attrs,
        constants=tc,
    )
    return PotentialVorticityDiagnostic(potential_vorticity=pv, potential_temperature=theta)


def _flatten_hybrid_array(arr: np.ndarray, h_axis: int) -> np.ndarray:
    moved = arr if h_axis == arr.ndim - 1 else np.moveaxis(arr, h_axis, -1)
    nlev = arr.shape[h_axis]
    if moved.dtype == np.float64 and moved.flags.c_contiguous:
        return moved.reshape((-1, nlev))
    return np.ascontiguousarray(moved, dtype=np.float64).reshape((-1, nlev))


@dataclass(frozen=True, slots=True)
class _PreparedPvFields:
    """Native-ready PV diagnostic fields prepared in Python."""
    relative_vorticity: xr.DataArray
    temperature_meridional_gradient: xr.DataArray
    temperature_zonal_gradient: xr.DataArray
    surface_pressure_meridional_gradient: xr.DataArray
    surface_pressure_zonal_gradient: xr.DataArray


def _validate_pv_core_inputs(
    *,
    u: xr.DataArray,
    v: xr.DataArray,
    temperature: xr.DataArray,
) -> None:
    """Validate the minimal PV inputs before any native diagnostic call."""
    for name, obj in {
        "u": u,
        "v": v,
        "temperature": temperature,
    }.items():
        if not is_dataarray(obj):
            raise TypeError(f"{name} must be an xarray.DataArray")
        _validate_pressure_data_array(obj, chunks=None, variable_name=name)
    for name, obj in {"v": v, "temperature": temperature}.items():
        if obj.dims != u.dims or obj.shape != u.shape:
            raise ValueError(f"{name} must have the same dimensions and shape as u")
        _validate_same_coords(u, obj)


def _validate_pv_prepared_inputs(
    *,
    u: xr.DataArray,
    relative_vorticity: xr.DataArray,
    temperature_meridional_gradient: xr.DataArray,
    temperature_zonal_gradient: xr.DataArray,
) -> None:
    """Validate fields that are already prepared for native GPPVO."""
    for name, obj in {
        "relative_vorticity": relative_vorticity,
        "temperature_meridional_gradient": temperature_meridional_gradient,
        "temperature_zonal_gradient": temperature_zonal_gradient,
    }.items():
        if not is_dataarray(obj):
            raise TypeError(f"{name} must be an xarray.DataArray")
        _validate_pressure_data_array(obj, chunks=None, variable_name=name)
        if obj.dims != u.dims or obj.shape != u.shape:
            raise ValueError(f"{name} must have the same dimensions and shape as u")
        _validate_same_coords(u, obj)


def _needs_ectrans_diagnostics(
    *,
    relative_vorticity,
    temperature_meridional_gradient,
    temperature_zonal_gradient,
    surface_pressure_meridional_gradient,
    surface_pressure_zonal_gradient,
) -> bool:
    """Check whether native ECTRANS diagnostics are still needed."""
    return any(
        obj is None
        for obj in (
            relative_vorticity,
            temperature_meridional_gradient,
            temperature_zonal_gradient,
            surface_pressure_meridional_gradient,
            surface_pressure_zonal_gradient,
        )
    )


def _prepare_ectrans_diagnostics(
    *,
    u: xr.DataArray,
    v: xr.DataArray,
    temperature: xr.DataArray,
    surface_pressure: xr.DataArray,
    grid: GaussianGrid,
    horizontal_dims: tuple[str, ...],
    hybrid_dim: str,
    ntrunc: int | None,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
) -> _PreparedPvFields:
    """Prepare ECTRANS diagnostics in Python before native FULLPOS calls."""
    _validate_spectral_chunks(temperature, hybrid_dim=hybrid_dim, horizontal_dims=horizontal_dims, chunks=chunks)
    ntrunc = _normalize_ntrunc(grid, ntrunc)
    selections = list(
        _spectral_chunk_selections(
            temperature, hybrid_dim=hybrid_dim, horizontal_dims=horizontal_dims, chunks=chunks
        )
    )
    single_chunk = len(selections) == 1
    rel_vort_values = None if single_chunk else np.empty(temperature.shape, dtype=np.float64)
    tm_values = None if single_chunk else np.empty(temperature.shape, dtype=np.float64)
    tl_values = None if single_chunk else np.empty(temperature.shape, dtype=np.float64)
    spm_values = None if single_chunk else np.empty(surface_pressure.shape, dtype=np.float64)
    spl_values = None if single_chunk else np.empty(surface_pressure.shape, dtype=np.float64)

    for selection in selections:
        u_block = u.isel(selection) if selection else u
        v_block = v.isel(selection) if selection else v
        t_block = temperature.isel(selection) if selection else temperature
        sp_block = _surface_selection(surface_pressure, selection)
        rv_b, tm_b, tl_b, spm_b, spl_b = _run_ectrans_diagnostics_block(
            u_block,
            v_block,
            t_block,
            sp_block,
            grid=grid,
            horizontal_dims=horizontal_dims,
            hybrid_dim=hybrid_dim,
            ntrunc=ntrunc,
        )
        if single_chunk:
            rel_vort_values = rv_b
            tm_values = tm_b
            tl_values = tl_b
            spm_values = spm_b
            spl_values = spl_b
        else:
            assert (
                rel_vort_values is not None
                and tm_values is not None
                and tl_values is not None
                and spm_values is not None
                and spl_values is not None
            )
            t_idx = _array_selection(selection, temperature)
            sp_idx = _array_selection(selection, surface_pressure)
            rel_vort_values[t_idx] = rv_b
            tm_values[t_idx] = tm_b
            tl_values[t_idx] = tl_b
            spm_values[sp_idx] = spm_b
            spl_values[sp_idx] = spl_b

    assert (
        rel_vort_values is not None
        and tm_values is not None
        and tl_values is not None
        and spm_values is not None
        and spl_values is not None
    )

    return _PreparedPvFields(
        relative_vorticity=_wrap_prepared_like(
            temperature,
            rel_vort_values,
            name="relative_vorticity",
            diagnostic="relative_vorticity",
            keep_attrs=keep_attrs,
        ),
        temperature_meridional_gradient=_wrap_prepared_like(
            temperature,
            tm_values,
            name="temperature_meridional_gradient",
            diagnostic="temperature_meridional_gradient",
            keep_attrs=keep_attrs,
        ),
        temperature_zonal_gradient=_wrap_prepared_like(
            temperature,
            tl_values,
            name="temperature_zonal_gradient",
            diagnostic="temperature_zonal_gradient",
            keep_attrs=keep_attrs,
        ),
        surface_pressure_meridional_gradient=_wrap_prepared_like(
            surface_pressure,
            spm_values,
            name="surface_pressure_meridional_gradient",
            diagnostic="surface_pressure_meridional_gradient",
            keep_attrs=keep_attrs,
        ),
        surface_pressure_zonal_gradient=_wrap_prepared_like(
            surface_pressure,
            spl_values,
            name="surface_pressure_zonal_gradient",
            diagnostic="surface_pressure_zonal_gradient",
            keep_attrs=keep_attrs,
        ),
    )


def _run_ectrans_diagnostics_block(
    u: xr.DataArray,
    v: xr.DataArray,
    temperature: xr.DataArray,
    surface_pressure: xr.DataArray,
    *,
    grid: GaussianGrid,
    horizontal_dims: tuple[str, ...],
    hybrid_dim: str,
    ntrunc: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one native ECTRANS diagnostic block for PV preparation."""
    _ectrans = _get_ectrans_mod()

    leading_dims = [str(dim) for dim in temperature.dims if dim != hybrid_dim and dim not in horizontal_dims]
    horizontal_shape = tuple(temperature.sizes[dim] for dim in horizontal_dims)
    leading_shape = tuple(temperature.sizes[dim] for dim in leading_dims)
    nlead = int(np.prod(leading_shape, dtype=np.int64)) if leading_shape else 1
    nlev = temperature.sizes[hybrid_dim]
    point_count = int(np.prod(horizontal_shape, dtype=np.int64))
    if point_count != grid.size:
        raise ValueError(f"horizontal dimensions contain {point_count} points, but {grid.name} expects {grid.size}")

    u_flat = _flatten_hybrid_grid(u, leading_dims=leading_dims, hybrid_dim=hybrid_dim, horizontal_dims=horizontal_dims)
    v_flat = _flatten_hybrid_grid(v, leading_dims=leading_dims, hybrid_dim=hybrid_dim, horizontal_dims=horizontal_dims)
    t_flat = _flatten_hybrid_grid(temperature, leading_dims=leading_dims, hybrid_dim=hybrid_dim, horizontal_dims=horizontal_dims)
    sp_flat = _flatten_surface_grid(surface_pressure, leading_dims=leading_dims, horizontal_dims=horizontal_dims)
    if np.any(sp_flat <= 0.0):
        raise ValueError("surface_pressure must be positive to derive ln(surface_pressure) gradients")
    scalars = np.concatenate([t_flat, np.log(sp_flat)], axis=0)

    vort_flat, _div_flat, scalar_ns_flat, scalar_ew_flat = _ectrans.vector_scalar_diagnostics(
        np.ascontiguousarray(u_flat, dtype=np.float64),
        np.ascontiguousarray(v_flat, dtype=np.float64),
        np.ascontiguousarray(scalars, dtype=np.float64),
        _native_pl(grid),
        int(ntrunc),
    )
    scalar_count_3d = nlead * nlev
    tm_flat = np.asarray(scalar_ns_flat[:scalar_count_3d], dtype=np.float64)
    tl_flat = np.asarray(scalar_ew_flat[:scalar_count_3d], dtype=np.float64)
    spm_flat = np.asarray(scalar_ns_flat[scalar_count_3d:], dtype=np.float64) * sp_flat
    spl_flat = np.asarray(scalar_ew_flat[scalar_count_3d:], dtype=np.float64) * sp_flat

    return (
        _unflatten_hybrid_grid(
            np.asarray(vort_flat, dtype=np.float64),
            template=temperature,
            leading_dims=leading_dims,
            hybrid_dim=hybrid_dim,
            horizontal_dims=horizontal_dims,
            leading_shape=leading_shape,
            horizontal_shape=horizontal_shape,
        ),
        _unflatten_hybrid_grid(
            tm_flat,
            template=temperature,
            leading_dims=leading_dims,
            hybrid_dim=hybrid_dim,
            horizontal_dims=horizontal_dims,
            leading_shape=leading_shape,
            horizontal_shape=horizontal_shape,
        ),
        _unflatten_hybrid_grid(
            tl_flat,
            template=temperature,
            leading_dims=leading_dims,
            hybrid_dim=hybrid_dim,
            horizontal_dims=horizontal_dims,
            leading_shape=leading_shape,
            horizontal_shape=horizontal_shape,
        ),
        _unflatten_surface_grid(
            spm_flat,
            template=surface_pressure,
            leading_dims=leading_dims,
            horizontal_dims=horizontal_dims,
            leading_shape=leading_shape,
            horizontal_shape=horizontal_shape,
        ),
        _unflatten_surface_grid(
            spl_flat,
            template=surface_pressure,
            leading_dims=leading_dims,
            horizontal_dims=horizontal_dims,
            leading_shape=leading_shape,
            horizontal_shape=horizontal_shape,
        ),
    )


def _resolve_kappa(
    kappa: xr.DataArray | None,
    *,
    specific_humidity: xr.DataArray | None,
    reference: xr.DataArray,
    hybrid_dim: str,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    constants=None,
) -> xr.DataArray:
    """Resolve kappa before handing moisture information to native GPRCP."""
    if kappa is not None:
        if not is_dataarray(kappa):
            raise TypeError("kappa must be an xarray.DataArray")
        _validate_pressure_data_array(kappa, chunks=None, variable_name="kappa")
        if kappa.dims != reference.dims or kappa.shape != reference.shape:
            raise ValueError("kappa must have the same dimensions and shape as temperature")
        _validate_same_coords(reference, kappa)
        return kappa
    if specific_humidity is None:
        raise ValueError("diagnose_potential_vorticity requires either kappa=... or specific_humidity=... for native FULLPOS GPRCP")
    if not is_dataarray(specific_humidity):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    _validate_pressure_data_array(specific_humidity, chunks=chunks, variable_name="specific_humidity")
    if specific_humidity.dims != reference.dims or specific_humidity.shape != reference.shape:
        raise ValueError("specific_humidity must have the same dimensions and shape as temperature")
    _validate_same_coords(reference, specific_humidity)
    return _compute_gprcp_kappa(
        specific_humidity,
        hybrid_dim=hybrid_dim,
        chunks=chunks,
        keep_attrs=keep_attrs,
        constants=constants,
    )


def _compute_gprcp_kappa(
    specific_humidity: xr.DataArray,
    *,
    hybrid_dim: str,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    constants=None,
) -> xr.DataArray:
    """Compute kappa with the native FULLPOS GPRCP kernel."""
    _vertical_native = _get_vertical_native()

    selections = list(_leading_chunk_selections(specific_humidity, hybrid_dim=hybrid_dim, chunks=chunks))
    single_chunk = len(selections) == 1
    values = None if single_chunk else np.empty(specific_humidity.shape, dtype=np.float64)
    nlev = specific_humidity.sizes[hybrid_dim]
    for selection in selections:
        block = specific_humidity.isel(selection) if selection else specific_humidity
        native = _vertical_native.gprcp_kappa(
            _flatten_hybrid_columns(block, hybrid_dim),
            constants=constants,
        )
        unflat = _unflatten_output_columns(native, block, hybrid_dim, nlev)
        if single_chunk:
            values = unflat
        else:
            assert values is not None
            target = _output_selection(selection, specific_humidity, hybrid_dim=hybrid_dim, nlevels=nlev)
            values[target] = unflat
    assert values is not None
    return _wrap_prepared_like(
        specific_humidity,
        values,
        name="kappa",
        diagnostic="kappa",
        keep_attrs=keep_attrs,
        native_path="GPRCP",
        constants=constants,
    )


def _resolve_grid(obj: xr.DataArray, *, source_grid: str | GaussianGrid | None) -> GaussianGrid:
    """Resolve the Gaussian grid used by the native ECTRANS path."""
    if source_grid is not None:
        resolved = resolve_source_grid(obj, source_grid)
        parsed = resolved if isinstance(resolved, GaussianGrid) else parse_grid(resolved)
    else:
        try:
            resolved = resolve_source_grid(obj, None)
            parsed = resolved if isinstance(resolved, GaussianGrid) else parse_grid(resolved)
        except ValueError:
            parsed = parse_grid(
                infer_grid_name_from_shape(
                    {str(k): int(v) for k, v in obj.sizes.items()},
                    tuple(str(d) for d in obj.dims),
                )
            )
    if not isinstance(parsed, GaussianGrid):
        raise ValueError(f"native ECTRANS PV diagnostics require Gaussian grids, got {parsed!r}")
    return parsed


def _horizontal_dims(obj: xr.DataArray, grid: GaussianGrid) -> tuple[str, ...]:
    """Identify the horizontal dimensions expected by the native grid."""
    if grid.is_reduced:
        return (_find_packed_dim(obj, grid),)
    if "latitude" not in obj.dims or "longitude" not in obj.dims:
        raise ValueError("regular Gaussian PV diagnostics require latitude and longitude dimensions")
    if obj.sizes["latitude"] != grid.nlat or obj.sizes["longitude"] != grid.work_nlon:
        raise ValueError(
            f"regular {grid.name} expects shape ({grid.nlat}, {grid.work_nlon}) "
            "on latitude/longitude dimensions"
        )
    return ("latitude", "longitude")


def _auto_coriolis(
    reference: xr.DataArray,
    *,
    grid: GaussianGrid,
    horizontal_dims: tuple[str, ...],
    hybrid_dim: str,
) -> xr.DataArray:
    """Build a Coriolis field from the grid before native PV diagnostics."""
    xr = import_xarray()
    omega = 7.292115e-5
    lats = gaussian_latitudes(grid.nlat)
    if grid.is_reduced:
        assert grid.pl is not None
        packed_dim = horizontal_dims[0]
        lat_values = np.repeat(lats, np.asarray(grid.pl, dtype=np.int64))
        coriolis = xr.DataArray(
            2.0 * omega * np.sin(np.deg2rad(lat_values)),
            dims=(packed_dim,),
            coords={packed_dim: reference.coords[packed_dim]} if packed_dim in reference.coords else None,
            name="coriolis",
        )
    else:
        coriolis = xr.DataArray(
            2.0 * omega * np.sin(np.deg2rad(lats)),
            dims=("latitude",),
            coords={"latitude": reference.coords["latitude"]} if "latitude" in reference.coords else None,
            name="coriolis",
        )
    return _broadcast_surface_vector(coriolis, reference, hybrid_dim=hybrid_dim, name="coriolis")


def _normalize_ntrunc(grid: GaussianGrid, ntrunc: int | None) -> int:
    """Normalize truncation so native ECTRANS receives a valid integer."""
    from ..spectral import _default_fit_ntrunc

    return _default_fit_ntrunc(grid, ntrunc)


def _validate_spectral_chunks(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    horizontal_dims: tuple[str, ...],
    chunks: dict[str, int] | None,
) -> None:
    """Reject chunking that would split a native spectral diagnostic block."""
    if chunks is None:
        return
    valid = set(obj.dims) - {hybrid_dim, *horizontal_dims}
    invalid = [dim for dim in chunks if dim not in valid]
    if invalid:
        raise ValueError(
            "PV ECTRANS diagnostics require complete vertical columns and complete horizontal grids; "
            f"chunks may only target leading dimensions {sorted(str(d) for d in valid)}, got invalid keys {invalid}"
        )


def _spectral_chunk_selections(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    horizontal_dims: tuple[str, ...],
    chunks: dict[str, int] | None,
):
    """Yield leading-dimension selections for native spectral diagnostics."""
    if chunks is None:
        yield {}
        return
    leading_dims = [dim for dim in obj.dims if dim != hybrid_dim and dim not in horizontal_dims]
    if not leading_dims:
        yield {}
        return
    selections: list[dict[str, slice]] = [{}]
    for dim in leading_dims:
        if dim not in chunks:
            continue
        size = obj.sizes[dim]
        step = int(chunks[dim])
        if step <= 0:
            raise ValueError(f"chunks[{dim!r}] must be a positive integer")
        if step >= size:
            continue
        slices = [slice(start, min(start + step, size)) for start in range(0, size, step)]
        selections = [dict(sel, **{str(dim): slc}) for sel in selections for slc in slices]
    yield from selections


def _surface_selection(obj: xr.DataArray, selection: dict[str, slice]) -> xr.DataArray:
    """Select a surface field chunk matching a spectral selection."""
    if not selection:
        return obj
    surface_selection = {dim: slc for dim, slc in selection.items() if dim in obj.dims}
    return obj.isel(surface_selection) if surface_selection else obj


def _array_selection(selection: dict[str, slice], obj: xr.DataArray) -> tuple:
    """Convert a selection mapping into an index tuple for one array."""
    return tuple(selection.get(str(dim), slice(None)) for dim in obj.dims)


def _flatten_hybrid_grid(
    obj: xr.DataArray,
    *,
    leading_dims: list[str],
    hybrid_dim: str,
    horizontal_dims: tuple[str, ...],
) -> np.ndarray:
    """Flatten a hybrid grid to the native ECTRANS column layout without xarray round-trips."""
    target_dims = (*leading_dims, hybrid_dim, *horizontal_dims)
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    if obj.dims != target_dims:
        perm = tuple(obj.dims.index(d) for d in target_dims)
        moved = np.transpose(raw, perm)
    else:
        moved = raw
    point_count = int(np.prod([obj.sizes[dim] for dim in horizontal_dims], dtype=np.int64))
    if moved.dtype == np.float64 and moved.flags.c_contiguous:
        return moved.reshape((-1, point_count))
    return np.ascontiguousarray(moved, dtype=np.float64).reshape((-1, point_count))


def _flatten_surface_grid(
    obj: xr.DataArray,
    *,
    leading_dims: list[str],
    horizontal_dims: tuple[str, ...],
) -> np.ndarray:
    """Flatten a surface field to the native ECTRANS surface layout without xarray round-trips."""
    target_dims = (*leading_dims, *horizontal_dims)
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    if obj.dims != target_dims:
        perm = tuple(obj.dims.index(d) for d in target_dims)
        moved = np.transpose(raw, perm)
    else:
        moved = raw
    point_count = int(np.prod([obj.sizes[dim] for dim in horizontal_dims], dtype=np.int64))
    if moved.dtype == np.float64 and moved.flags.c_contiguous:
        return moved.reshape((-1, point_count))
    return np.ascontiguousarray(moved, dtype=np.float64).reshape((-1, point_count))


def _unflatten_hybrid_grid(
    values: np.ndarray,
    *,
    template: xr.DataArray,
    leading_dims: list[str],
    hybrid_dim: str,
    horizontal_dims: tuple[str, ...],
    leading_shape: tuple[int, ...],
    horizontal_shape: tuple[int, ...],
) -> np.ndarray:
    """Restore a native hybrid-grid block to the original dimension order."""
    nlev = template.sizes[hybrid_dim]
    arr = np.asarray(values, dtype=np.float64).reshape(leading_shape + (nlev,) + horizontal_shape)
    dims = (*leading_dims, hybrid_dim, *horizontal_dims)
    if dims == template.dims:
        return arr
    perm = tuple(dims.index(d) for d in template.dims)
    return np.transpose(arr, perm)


def _unflatten_surface_grid(
    values: np.ndarray,
    *,
    template: xr.DataArray,
    leading_dims: list[str],
    horizontal_dims: tuple[str, ...],
    leading_shape: tuple[int, ...],
    horizontal_shape: tuple[int, ...],
) -> np.ndarray:
    """Restore a native surface-grid block to the original dimension order."""
    arr = np.asarray(values, dtype=np.float64).reshape(leading_shape + horizontal_shape)
    dims = (*leading_dims, *horizontal_dims)
    if dims == template.dims:
        return arr
    perm = tuple(dims.index(d) for d in template.dims)
    return np.transpose(arr, perm)


def _wrap_prepared_like(
    template: xr.DataArray,
    values: np.ndarray,
    *,
    name: str,
    diagnostic: str,
    keep_attrs: bool,
    native_path: str = "ECTRANS",
    constants=None,
) -> xr.DataArray:
    """Attach Python-side metadata to a prepared native diagnostic field."""
    coords = {dim: template.coords[dim].values for dim in template.dims if dim in template.coords and template.coords[dim].ndim == 1}
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["diagnostic"] = diagnostic
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = native_path
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_potential_vorticity prepare={diagnostic}",
                constants,
            ),
        )
    xr = import_xarray()
    return xr.DataArray(values, dims=template.dims, coords=coords, attrs=attrs, name=name)


def _broadcast_surface_vector(
    obj: xr.DataArray,
    reference: xr.DataArray,
    *,
    hybrid_dim: str,
    name: str,
) -> xr.DataArray:
    """Broadcast a surface vector to the horizontal grid used by native PV."""
    if not is_dataarray(obj):
        raise TypeError(f"{name} must be an xarray.DataArray")
    if hybrid_dim in obj.dims:
        raise ValueError(f"{name} must not include the hybrid dimension")
    base = reference.isel({hybrid_dim: 0}, drop=True)
    try:
        return obj.broadcast_like(base)
    except Exception as exc:
        raise ValueError(f"{name} dimensions must be broadcastable to the input horizontal grid") from exc


def _wrap_diagnostic_output(
    template: xr.DataArray,
    values: np.ndarray,
    *,
    name: str,
    attrs_name: str,
    keep_attrs: bool,
    constants=None,
) -> xr.DataArray:
    """Attach Python-side metadata after native GPPVO output is reshaped."""
    coords = {dim: template.coords[dim].values for dim in template.dims if dim in template.coords and template.coords[dim].ndim == 1}
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["diagnostic"] = attrs_name
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "GPPVO"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_potential_vorticity output={attrs_name}",
                constants,
            ),
        )
    xr = import_xarray()
    return xr.DataArray(values, dims=template.dims, coords=coords, attrs=attrs, name=name)


# ---------------------------------------------------------------------------
# OpenIFS CY49R1 POS Classic Diagnostics (`PPGEOP`, `PPPMER`, `GPRH`)
# ---------------------------------------------------------------------------


def _flatten_vertical_columns_typed(
    obj: xr.DataArray,
    vertical_dim: str,
    dtype: np.dtype,
) -> np.ndarray:
    """Pack `(..., vertical_dim, ...)` columns into C-contiguous `(ncol, nlev)` preserving dtype."""
    v_axis = obj.dims.index(vertical_dim)
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    moved = raw if v_axis == raw.ndim - 1 else np.moveaxis(raw, v_axis, -1)
    nlev = raw.shape[v_axis]
    if moved.dtype == dtype and moved.flags.c_contiguous:
        return moved.reshape((-1, nlev))
    return np.ascontiguousarray(moved, dtype=dtype).reshape((-1, nlev))


def _unflatten_vertical_columns_typed(
    native: np.ndarray,
    source_block: xr.DataArray,
    vertical_dim: str,
    out_vertical_dim: str,
    nlevels: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Restore `(ncol, nlevels)` native output to `source_block`'s dimension order."""
    _ = out_vertical_dim
    v_axis = source_block.dims.index(vertical_dim)
    shape_other = tuple(s for i, s in enumerate(source_block.shape) if i != v_axis)
    arr = (
        native
        if (isinstance(native, np.ndarray) and native.dtype == dtype)
        else np.asarray(native, dtype=dtype)
    )
    arr = arr.reshape(shape_other + (nlevels,))
    if v_axis == source_block.ndim - 1:
        return arr
    return np.moveaxis(arr, -1, v_axis)


def _align_orography_field(
    reference: xr.DataArray,
    orography_geopotential: xr.DataArray,
    *,
    hybrid_dim: str | None,
) -> xr.DataArray:
    """Align surface orography geopotential [m2 s-2] to reference horizontal/time dimensions."""
    if not is_dataarray(orography_geopotential):
        raise TypeError("orography_geopotential must be an xarray.DataArray")
    if hybrid_dim is not None and hybrid_dim in orography_geopotential.dims:
        raise ValueError("orography_geopotential must not include the hybrid dimension")
    orog = orography_geopotential
    if "time" in reference.dims:
        if "time" in orog.dims:
            same_time = (
                "time" in orog.coords
                and "time" in reference.coords
                and orog.sizes["time"] == reference.sizes["time"]
                and (
                    orog.coords["time"].values is reference.coords["time"].values
                    or np.array_equal(orog.coords["time"].values, reference.coords["time"].values)
                )
                and ("time" not in orog.indexes or orog.indexes["time"].is_unique)
            )
            if not same_time:
                try:
                    orog = orog.sel(time=reference["time"])
                except Exception as exc:
                    raise ValueError("orography_geopotential time coordinate does not cover input times") from exc
        else:
            orog = orog.expand_dims({"time": reference["time"]})
    ref_horizontal = tuple(dim for dim in reference.dims if dim != hybrid_dim and dim != "time")
    orog_horizontal = tuple(dim for dim in orog.dims if dim != "time")
    if orog_horizontal != ref_horizontal:
        raise ValueError(
            "orography_geopotential horizontal dimensions must match input horizontal dimensions: "
            f"expected {ref_horizontal}, got {orog_horizontal}"
        )
    for dim in orog_horizontal:
        if orog.sizes[dim] != reference.sizes[dim]:
            raise ValueError(
                f"orography_geopotential dimension {dim!r} has size {orog.sizes[dim]}, expected {reference.sizes[dim]}"
            )
    target_dims = tuple(dim for dim in reference.dims if dim != hybrid_dim)
    return orog if orog.dims == target_dims else orog.transpose(*target_dims)


def _normalize_diagnostic_pressure_levels(levels) -> np.ndarray:
    """Validate positive finite target pressure levels [Pa]."""
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("levels must contain at least one target pressure level")
    if not np.isfinite(arr).all() or np.any(arr <= 0.0):
        raise ValueError("target pressure levels must be positive and finite")
    return np.ascontiguousarray(arr, dtype=np.float64)


def diagnose_geopotential(
    temperature: xr.DataArray,
    *,
    levels,
    surface_pressure: xr.DataArray,
    orography_geopotential: xr.DataArray,
    specific_humidity: xr.DataArray | None = None,
    hybrid_coefficients=None,
    height: bool = False,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
    num_threads: int | None = None,
) -> xr.DataArray:
    """Diagnose geopotential ``z`` [m2 s-2] or geopotential height ``gh`` [m] on pressure levels.

    Uses authentic OpenIFS CY49R1 ``GPHPRE`` + ``GPRCP`` (moist ``R`` when
    ``specific_humidity`` is provided) + ``GPGEO`` + ``CTSTAR`` + ``PPGEOP``
    including ECMWF below-surface lapse-rate extrapolation.
    """
    tc = coerce_constants(constants)
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")
    _validate_pressure_data_array(temperature, chunks=chunks, variable_name="temperature")
    hybrid_dim = _find_hybrid_dim(temperature)
    assert hybrid_dim is not None

    normalized_levels = _normalize_diagnostic_pressure_levels(levels)
    ak, bk = _resolve_hybrid_coefficients(temperature, hybrid_coefficients=hybrid_coefficients)
    expected_half = temperature.sizes[hybrid_dim] + 1
    ak, bk = _select_hybrid_coefficients_for_levels(
        temperature,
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
    ps = _resolve_surface_pressure(temperature, surface_pressure=surface_pressure)
    orog = _align_orography_field(temperature, orography_geopotential, hybrid_dim=hybrid_dim)
    if specific_humidity is not None:
        if not is_dataarray(specific_humidity):
            raise TypeError("specific_humidity must be an xarray.DataArray")
        _validate_pressure_data_array(specific_humidity, chunks=chunks, variable_name="specific_humidity")
        if specific_humidity.dims != temperature.dims or specific_humidity.shape != temperature.shape:
            raise ValueError("specific_humidity must have the same dimensions and shape as temperature")
        _validate_same_coords(temperature, specific_humidity)

    use_f32 = temperature.dtype == np.float32 and (
        specific_humidity is None or specific_humidity.dtype == np.float32
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    out_dims = tuple("pressure" if dim == hybrid_dim else str(dim) for dim in temperature.dims)
    ppgeop_fn = _native_vertical_fn("pressure_ppgeop")

    def _mono(t_b, q_b, ps_b, orog_b, _sel):
        return ppgeop_fn(
            _flatten_vertical_columns_typed(t_b, hybrid_dim, out_dtype),
            ak,
            bk,
            _flatten_surface_columns(ps_b),
            _flatten_surface_columns(orog_b),
            normalized_levels,
            None if q_b is None else _flatten_vertical_columns_typed(q_b, hybrid_dim, out_dtype),
            bool(height),
            constants=tc,
        )

    with scoped_threads(num_threads):
        out_values = dispatch_geopotential_interp(
            temperature,
            specific_humidity=specific_humidity,
            surface_pressure=ps,
            orography_geopotential=orog,
            ak=ak,
            bk=bk,
            hybrid_dim=hybrid_dim,
            nout=normalized_levels.size,
            height=bool(height),
            out_dtype=out_dtype,
            monolithic_fn=_mono,
            target_pressures_fn=lambda *_args: normalized_levels,
            chunks=chunks,
            auto_stream=auto_stream,
            constants=tc,
            operator_name="diagnose_geopotential",
        )

    return _wrap_geopotential_output(
        temperature,
        out_values,
        out_dims,
        "pressure",
        normalized_levels,
        target_name="pressure",
        height=height,
        keep_attrs=keep_attrs,
        constants=tc,
    )


def _wrap_geopotential_output(
    template: xr.DataArray,
    values: np.ndarray,
    dims: tuple[str, ...],
    level_dim: str,
    levels: np.ndarray,
    *,
    target_name: str,
    height: bool,
    keep_attrs: bool,
    name: str | None = None,
    constants=None,
) -> xr.DataArray:
    """Attach standard FULLPOS metadata to diagnosed geopotential (`z` / `gh`)."""
    coords = {}
    for old_dim, new_dim in zip(template.dims, dims):
        if new_dim == level_dim:
            coords[new_dim] = levels
        elif old_dim in template.coords and template.coords[old_dim].ndim == 1:
            coords[new_dim] = template.coords[old_dim].values
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_target"] = target_name
    attrs["vertical_native_path"] = "GPHPRE/GPGEO/PPGEOP"
    if target_name == "pressure":
        attrs["pressure_units"] = "Pa"
    elif target_name == "potential_temperature":
        attrs["potential_temperature_units"] = "K"
    elif target_name == "temperature":
        attrs["temperature_units"] = "K"
    elif target_name in {"height_above_orography", "height_above_sea", "flight_level"}:
        attrs["height_units"] = "FL" if target_name == "flight_level" else "m"
        if target_name == "flight_level":
            attrs["flight_level_units"] = "hundreds of feet"
    attrs["units"] = "m" if height else "m**2 s**-2"
    attrs["long_name"] = "geopotential height" if height else "geopotential"
    attrs["diagnostic"] = "geopotential_height" if height else "geopotential"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_geopotential target={target_name} output={'gh' if height else 'z'}",
                constants,
            ),
        )
    out_name = name or ("gh" if height else "z")
    xr = import_xarray()
    return xr.DataArray(values, dims=dims, coords=coords, attrs=attrs, name=out_name)


def diagnose_msl(
    surface_pressure: xr.DataArray,
    *,
    orography_geopotential: xr.DataArray,
    temperature: xr.DataArray,
    hybrid_coefficients=None,
    qnh: bool = False,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
) -> xr.DataArray:
    """Diagnose mean sea-level pressure (`msl` / `qnh`) [Pa] with OpenIFS CY49R1 ``PPPMER``.

    ``temperature`` may be either a surface/lowest-level temperature array matching
    ``surface_pressure`` horizontal dimensions, or a 3-D hybrid model-level
    temperature array (in which case the lowest model level is extracted and,
    when hybrid coefficients are available, extrapolated to surface temperature
    ``PTSTAR`` via OpenIFS ``CTSTAR`` before ``PPPMER``).
    """
    tc = coerce_constants(constants)
    if not is_dataarray(surface_pressure):
        raise TypeError("surface_pressure must be an xarray.DataArray")
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")

    xr_mod = import_xarray()
    if _is_lnsp_dataarray(surface_pressure) and is_streaming_dataarray(surface_pressure):
        exp_dtype = np.exp(np.empty(0, dtype=surface_pressure.dtype)).dtype
        ps = xr_mod.apply_ufunc(
            np.exp,
            surface_pressure,
            dask="parallelized",
            output_dtypes=[exp_dtype],
        )
        ps.name = "sp"
        ps.attrs = dict(surface_pressure.attrs)
        ps.attrs["GRIB_shortName"] = "sp"
        ps.attrs["long_name"] = "surface pressure"
        ps.attrs["units"] = "Pa"
    else:
        ps = _normalize_surface_pressure(surface_pressure)
    hybrid_dim = _find_hybrid_dim(temperature)
    pbot_ak0 = 0.0
    pbot_bk0 = 0.0
    pbot_ak1 = 0.0
    pbot_bk1 = 1.0
    used_ctstar = False

    if hybrid_dim is not None:
        ps = _align_surface_pressure(temperature, ps)
        t_star = temperature.isel({hybrid_dim: -1}, drop=True)
        orog = _align_orography_field(temperature, orography_geopotential, hybrid_dim=hybrid_dim)
        try:
            ak, bk = _resolve_hybrid_coefficients(temperature, hybrid_coefficients=hybrid_coefficients)
            expected_half = temperature.sizes[hybrid_dim] + 1
            ak, bk = _select_hybrid_coefficients_for_levels(
                temperature,
                hybrid_dim=hybrid_dim,
                ak=ak,
                bk=bk,
                expected_half_levels=expected_half,
            )
            if ak.size == expected_half and bk.size == expected_half:
                pbot_ak0 = float(ak[-2])
                pbot_bk0 = float(bk[-2])
                pbot_ak1 = float(ak[-1])
                pbot_bk1 = float(bk[-1])
                used_ctstar = True
        except ValueError:
            if hybrid_coefficients is not None:
                raise
    else:
        orog = _align_orography_field(ps, orography_geopotential, hybrid_dim=None)
        t_star = _align_orography_field(ps, temperature, hybrid_dim=None)

    if chunks is not None:
        unknown = set(chunks) - set(ps.dims)
        if unknown:
            raise ValueError(f"chunks contains dimensions not present in surface_pressure: {sorted(unknown)}")
        for size in chunks.values():
            if int(size) <= 0:
                raise ValueError("chunk sizes must be positive")

    use_f32 = (
        ps.dtype == np.float32
        and orog.dtype == np.float32
        and t_star.dtype == np.float32
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    eff_chunks = resolve_leading_slab_chunks(
        ps,
        exclude_dims=(),
        n_fields=3,
        itemsize=out_dtype.itemsize,
        vertical_streaming_supported=False,
        explicit_chunks=chunks,
    )
    msl_fn = _native_vertical_fn("diagnose_msl_pressure")
    # Build leading chunk selections over surface dims (omit full-span dims to skip .isel())
    selections: list[dict[str, slice]] = [{}]
    if eff_chunks is not None:
        for dim in ps.dims:
            if dim not in eff_chunks:
                continue
            size = ps.sizes[dim]
            step = int(eff_chunks[dim])
            if step >= size:
                continue
            slices = [slice(start, min(start + step, size)) for start in range(0, size, step)]
            selections = [dict(sel, **{str(dim): slc}) for sel in selections for slc in slices]

    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(ps.shape, dtype=out_dtype)
    with scoped_threads(num_threads):
        for selection in selections:
            ps_block = ps.isel(selection) if selection else ps
            orog_block = orog.isel(selection) if selection else orog
            ts_block = t_star.isel(selection) if selection else t_star
            ps_raw = ps_block.data if isinstance(ps_block.data, np.ndarray) else np.asarray(ps_block.values)
            orog_raw = orog_block.data if isinstance(orog_block.data, np.ndarray) else np.asarray(orog_block.values)
            ts_raw = ts_block.data if isinstance(ts_block.data, np.ndarray) else np.asarray(ts_block.values)
            ps_flat = (
                ps_raw.reshape(-1)
                if (ps_raw.dtype == out_dtype and ps_raw.flags.c_contiguous)
                else np.ascontiguousarray(ps_raw, dtype=out_dtype).reshape(-1)
            )
            orog_flat = (
                orog_raw.reshape(-1)
                if (orog_raw.dtype == out_dtype and orog_raw.flags.c_contiguous)
                else np.ascontiguousarray(orog_raw, dtype=out_dtype).reshape(-1)
            )
            ts_flat = (
                ts_raw.reshape(-1)
                if (ts_raw.dtype == out_dtype and ts_raw.flags.c_contiguous)
                else np.ascontiguousarray(ts_raw, dtype=out_dtype).reshape(-1)
            )
            if used_ctstar:
                ps64 = ps_flat if ps_flat.dtype == np.float64 else ps_flat.astype(np.float64)
                pbot_flat: np.ndarray | None = np.ascontiguousarray(
                    0.5 * ((pbot_ak0 + pbot_bk0 * ps64) + (pbot_ak1 + pbot_bk1 * ps64)),
                    dtype=np.float64,
                )
            else:
                pbot_flat = None
            native = msl_fn(ps_flat, orog_flat, ts_flat, None, pbot_flat, bool(qnh), constants=tc)
            reshaped = (
                native if (isinstance(native, np.ndarray) and native.dtype == out_dtype) else np.asarray(native, dtype=out_dtype)
            ).reshape(ps_block.shape)
            if single_chunk:
                out_values = reshaped
            else:
                assert out_values is not None
                idx = tuple(selection.get(str(dim), slice(None)) for dim in ps.dims)
                out_values[idx] = reshaped
    assert out_values is not None

    coords = {
        dim: ps.coords[dim].values
        for dim in ps.dims
        if dim in ps.coords and ps.coords[dim].ndim == 1
    }
    attrs = dict(ps.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "CTSTAR/PPPMER" if used_ctstar else "PPPMER"
    attrs["units"] = "Pa"
    attrs["long_name"] = "QNH altimeter pressure" if qnh else "mean sea-level pressure"
    attrs["diagnostic"] = "qnh" if qnh else "msl"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_msl mode={'qnh' if qnh else 'msl'}",
                tc,
            ),
        )
    return xr_mod.DataArray(out_values, dims=ps.dims, coords=coords, attrs=attrs, name="qnh" if qnh else "msl")


def _pressure_coord_in_pa(coord: xr.DataArray, dim_name: str) -> np.ndarray:
    """Extract 1-D pressure values in Pa (auto-converting hPa/mb coordinates)."""
    vals = np.asarray(coord.values, dtype=np.float64).reshape(-1)
    units = str(coord.attrs.get("units", "")).strip().lower()
    if dim_name == "isobaricInhPa" or units in {"hpa", "mb", "millibar", "millibars", "hectopascal", "hectopascals"}:
        vals = vals * 100.0
    return np.ascontiguousarray(vals, dtype=np.float64)


def _run_rh_slabbed(
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    *,
    vert_dim: str,
    out_dtype: np.dtype,
    rh_fn: Any,
    water_only: bool,
    clip: bool,
    rh_min: float,
    rh_max: float,
    constants: Any,
    chunks: Any,
    auto_stream: bool | None,
    p_1d: np.ndarray | None = None,
    p_nd: xr.DataArray | None = None,
    ak: np.ndarray | None = None,
    bk: np.ndarray | None = None,
    ps: xr.DataArray | None = None,
) -> np.ndarray:
    """Execute ``GPRH`` over budget-aware leading and/or vertical slabs."""
    nlev = int(temperature.sizes[vert_dim])
    extra = (specific_humidity, p_nd) if p_nd is not None else (specific_humidity,)
    plan = resolve_interp_streaming_plan(
        temperature,
        vdim=vert_dim,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=3 if p_nd is not None else 2,
        n_output_fields=1,
        nout=nlev,
        extra_arrays=extra,
        operator_name="diagnose_relative_humidity",
        has_seam=False,
    )
    selections = list(_leading_chunk_selections(temperature, hybrid_dim=vert_dim, chunks=plan.lead_chunks))
    single_chunk = len(selections) == 1
    out_values: np.ndarray | None = None if (single_chunk and not plan.should_stream) else np.empty(
        temperature.shape, dtype=out_dtype
    )

    def _call_rh(
        t_da: xr.DataArray,
        q_da: xr.DataArray,
        p_arg: Any = None,
        ak_arg: Any = None,
        bk_arg: Any = None,
        ps_arg: Any = None,
    ) -> np.ndarray:
        return rh_fn(
            _flatten_vertical_columns_typed(t_da, vert_dim, out_dtype),
            _flatten_vertical_columns_typed(q_da, vert_dim, out_dtype),
            p_arg,
            ak_arg,
            bk_arg,
            ps_arg,
            bool(water_only),
            bool(clip),
            float(rh_min),
            float(rh_max),
            constants=constants,
        )

    for selection in selections:
        t_block = temperature.isel(selection) if selection else temperature
        q_block = specific_humidity.isel(selection) if selection else specific_humidity
        p_nd_block = (p_nd.isel(selection) if selection else p_nd) if p_nd is not None else None
        ps_block = _surface_block(ps, selection) if ps is not None else None

        if plan.should_stream:
            assert out_values is not None
            ncol_slab = max(1, int(t_block.size) // max(1, nlev))
            slab_op = build_vertical_operator_profile(
                name="diagnose_relative_humidity",
                ncol=ncol_slab,
                nlev=nlev,
                nout=nlev,
                itemsize=out_dtype.itemsize,
                n_input_fields=3 if p_nd is not None else 2,
                has_seam=False,
            )
            k_step = plan.v_chunk_levels or resolve_slab_chunk_size(
                nlev,
                ncol_slab,
                out_dtype.itemsize,
                n_active_fields=3 if p_nd is not None else 2,
                chunk_size="auto",
                operator=slab_op,
                storage_chunk_levels=plan.storage_chunk_levels,
            )
            k_step = min(nlev, max(1, int(k_step)))
            ps_flat = _flatten_surface_columns(ps_block) if ps_block is not None else None
            for ks in range(0, nlev, k_step):
                ke = min(nlev, ks + k_step)
                cl = ke - ks
                v_sel = {vert_dim: slice(ks, ke)}
                t_sub = t_block.isel(v_sel)
                q_sub = q_block.isel(v_sel)
                if p_nd_block is not None:
                    p_arg = _flatten_vertical_columns_typed(p_nd_block.isel(v_sel), vert_dim, np.dtype(np.float64))
                elif p_1d is not None:
                    p_arg = np.ascontiguousarray(p_1d[ks:ke], dtype=np.float64)
                else:
                    assert ak is not None and bk is not None and ps_flat is not None
                    ak_lo = ak[ks + 1 : ke + 1].copy()
                    bk_lo = bk[ks + 1 : ke + 1].copy()
                    if ke == nlev:
                        ak_lo[-1] = 0.0
                        bk_lo[-1] = 1.0
                    p_hi = ak[ks:ke][None, :] + ps_flat[:, None] * bk[ks:ke][None, :]
                    p_lo = ak_lo[None, :] + ps_flat[:, None] * bk_lo[None, :]
                    p_arg = np.ascontiguousarray(0.5 * (p_hi + p_lo), dtype=np.float64)
                native = _call_rh(t_sub, q_sub, p_arg=p_arg)
                unflat = _unflatten_vertical_columns_typed(native, t_sub, vert_dim, vert_dim, cl, out_dtype)
                target = tuple(
                    slice(ks, ke) if dim == vert_dim else selection.get(str(dim), slice(None))
                    for dim in temperature.dims
                )
                out_values[target] = unflat
            continue

        if p_nd_block is not None:
            native = _call_rh(
                t_block,
                q_block,
                p_arg=_flatten_vertical_columns_typed(p_nd_block, vert_dim, np.dtype(np.float64)),
            )
        elif p_1d is not None:
            native = _call_rh(t_block, q_block, p_arg=p_1d)
        else:
            assert ak is not None and bk is not None and ps_block is not None
            native = _call_rh(
                t_block,
                q_block,
                ak_arg=ak,
                bk_arg=bk,
                ps_arg=_flatten_surface_columns(ps_block),
            )
        unflat = _unflatten_vertical_columns_typed(native, t_block, vert_dim, vert_dim, nlev, out_dtype)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            target = _output_selection(selection, temperature, hybrid_dim=vert_dim, nlevels=nlev)
            out_values[target] = unflat

    assert out_values is not None
    return out_values


def diagnose_relative_humidity(
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    *,
    pressure: xr.DataArray | np.ndarray | None = None,
    surface_pressure: xr.DataArray | None = None,
    hybrid_coefficients=None,
    water_only: bool = False,
    clip: bool = True,
    rh_min: float = 0.0,
    rh_max: float = 1.0,
    percent: bool = False,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
    num_threads: int | None = None,
) -> xr.DataArray:
    """Diagnose relative humidity via OpenIFS CY49R1 ``GPRH`` (``FOEEWM`` / ``FOEEWMO``).

    Works seamlessly on:
    - **Hybrid model levels** (provide ``surface_pressure`` and hybrid ``GRIB_pv``/``hybrid_coefficients``;
      full-level pressures are computed on the fly inside cache-resident Rust tiles with zero 3-D pressure copy),
    - **Pressure levels** (automatically detects ``pressure`` / ``plev`` / ``isobaricInhPa`` coordinate),
    - **Explicit ``pressure``** (1-D vertical pressure levels or full N-D pressure array matching ``temperature``).
    """
    tc = coerce_constants(constants)
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")
    if not is_dataarray(specific_humidity):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    if temperature.dims != specific_humidity.dims or temperature.shape != specific_humidity.shape:
        raise ValueError("temperature and specific_humidity must have matching dimensions and shapes")
    _validate_same_coords(temperature, specific_humidity)

    xr = import_xarray()
    if chunks is not None:
        if isinstance(chunks, bool):
            raise ValueError("chunks must be a mapping or positive integer, not bool")
        if isinstance(chunks, int):
            if int(chunks) <= 0:
                raise ValueError("chunk sizes must be positive")
        else:
            unknown = set(chunks) - set(temperature.dims)
            if unknown:
                raise ValueError(f"chunks contains dimensions not present in temperature: {sorted(unknown)}")
            for size in chunks.values():
                if isinstance(size, bool) or int(size) <= 0:
                    raise ValueError("chunk sizes must be positive")

    hybrid_dim = _find_hybrid_dim(temperature)
    pressure_dim = next((d for d in _PRESSURE_DIM_NAMES if d in temperature.dims), None)
    use_f32 = temperature.dtype == np.float32 and specific_humidity.dtype == np.float32
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    rh_fn = _native_vertical_fn("diagnose_relative_humidity")
    rh_kw: dict[str, Any] = {
        "out_dtype": out_dtype,
        "rh_fn": rh_fn,
        "water_only": water_only,
        "clip": clip,
        "rh_min": rh_min,
        "rh_max": rh_max,
        "constants": tc,
        "chunks": chunks,
        "auto_stream": auto_stream,
    }

    with scoped_threads(num_threads):
        # Mode 1: explicit pressure array (1-D or matching N-D)
        if pressure is not None:
            if is_dataarray(pressure):
                if pressure.dims == temperature.dims and pressure.shape == temperature.shape:
                    vert_dim = hybrid_dim or pressure_dim or str(temperature.dims[0])
                    out_values = _run_rh_slabbed(
                        temperature, specific_humidity, vert_dim=vert_dim, p_nd=pressure, **rh_kw
                    )
                elif pressure.ndim == 1 and pressure.dims[0] in temperature.dims:
                    vert_dim = str(pressure.dims[0])
                    p_1d = _pressure_coord_in_pa(pressure, vert_dim)
                    out_values = _run_rh_slabbed(
                        temperature, specific_humidity, vert_dim=vert_dim, p_1d=p_1d, **rh_kw
                    )
                else:
                    raise ValueError(
                        "pressure DataArray must either match temperature dims/shape or be 1-D along a dimension of temperature"
                    )
            else:
                p_arr = np.asarray(pressure, dtype=np.float64)
                if p_arr.ndim == 1:
                    vert_dim = pressure_dim or hybrid_dim or str(temperature.dims[0])
                    if p_arr.size != temperature.sizes[vert_dim]:
                        raise ValueError(
                            f"1-D pressure length ({p_arr.size}) does not match vertical dimension {vert_dim!r} ({temperature.sizes[vert_dim]})"
                        )
                    p_1d = np.ascontiguousarray(p_arr, dtype=np.float64)
                    out_values = _run_rh_slabbed(
                        temperature, specific_humidity, vert_dim=vert_dim, p_1d=p_1d, **rh_kw
                    )
                elif p_arr.shape == temperature.shape:
                    p_da = xr.DataArray(p_arr, dims=temperature.dims, coords=temperature.coords)
                    return diagnose_relative_humidity(
                        temperature,
                        specific_humidity,
                        pressure=p_da,
                        water_only=water_only,
                        clip=clip,
                        rh_min=rh_min,
                        rh_max=rh_max,
                        percent=percent,
                        chunks=chunks,
                        keep_attrs=keep_attrs,
                        constants=tc,
                        auto_stream=auto_stream,
                        num_threads=num_threads,
                    )
                else:
                    raise ValueError(
                        f"pressure array shape {p_arr.shape} must be 1-D or match temperature shape {temperature.shape}"
                    )
        # Mode 2: hybrid model levels -> zero-3D-pressure-copy tiled GPHPRE + GPRH
        elif hybrid_dim is not None:
            ak, bk = _resolve_hybrid_coefficients(temperature, hybrid_coefficients=hybrid_coefficients)
            expected_half = temperature.sizes[hybrid_dim] + 1
            ak, bk = _select_hybrid_coefficients_for_levels(
                temperature,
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
            ps = _resolve_surface_pressure(temperature, surface_pressure=surface_pressure)
            out_values = _run_rh_slabbed(
                temperature, specific_humidity, vert_dim=hybrid_dim, ak=ak, bk=bk, ps=ps, **rh_kw
            )
        # Mode 3: pressure-level DataArray
        elif pressure_dim is not None:
            if pressure_dim not in temperature.coords:
                raise ValueError(f"pressure dimension {pressure_dim!r} has no coordinate values; pass pressure=...")
            p_1d = _pressure_coord_in_pa(temperature.coords[pressure_dim], pressure_dim)
            out_values = _run_rh_slabbed(
                temperature, specific_humidity, vert_dim=pressure_dim, p_1d=p_1d, **rh_kw
            )
        else:
            raise ValueError(
                "diagnose_relative_humidity requires either a hybrid dimension (with surface_pressure), "
                "a pressure coordinate ('pressure'/'plev'/'isobaricInhPa'), or explicit pressure=..."
            )

    assert out_values is not None
    if percent:
        out_values = out_values * np.asarray(100.0, dtype=out_dtype)

    coords = {
        dim: temperature.coords[dim].values
        for dim in temperature.dims
        if dim in temperature.coords and temperature.coords[dim].ndim == 1
    }
    attrs = dict(temperature.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "GPRH"
    attrs["units"] = "%" if percent else "1"
    attrs["long_name"] = "relative humidity"
    attrs["diagnostic"] = "relative_humidity"
    attrs["rh_phase"] = "water_only" if water_only else "mixed_water_ice"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants("fullpos diagnose_relative_humidity", tc),
        )
    return xr.DataArray(out_values, dims=temperature.dims, coords=coords, attrs=attrs, name="r")


# ---------------------------------------------------------------------------
# Shared derived-variable helpers for `vertical_interpolate` (`z`/`gh`, `r`/`rh`)
# ---------------------------------------------------------------------------


def _is_derived_pos_variable(
    obj: xr.Dataset,
    name: str,
    *,
    explicit_variables: bool,
    allow_surface_z_override: bool = False,
) -> bool:
    """Return True when ``name`` should be synthesized via POS diagnostics."""
    if not explicit_variables or name not in DERIVED_POS_VARIABLES:
        return False
    if name in obj.data_vars:
        if _find_hybrid_dim(obj[name]) is not None:
            return False
        # Existing 2-D variable 'z' in Dataset only upgrades to derived 3-D geopotential
        # when the caller explicitly passes orography_geopotential=...; otherwise keep the
        # standard hybrid-dimension validation error for backward compatibility.
        return name == "z" and allow_surface_z_override
    return True


def _derived_var_names(
    obj: xr.Dataset,
    selected: tuple[str, ...],
    *,
    explicit_variables: bool,
    allow_surface_z_override: bool = False,
) -> set[str]:
    """Return the subset of ``selected`` to synthesize via POS diagnostics."""
    return {
        name
        for name in selected
        if _is_derived_pos_variable(
            obj,
            name,
            explicit_variables=explicit_variables,
            allow_surface_z_override=allow_surface_z_override,
        )
    }


def _split_dataset_variables(
    obj: xr.Dataset,
    *,
    variables,
    chunks: dict[str, int] | None,
    allow_surface_z_override: bool = False,
) -> tuple[xr.DataArray, tuple[str, ...], set[str]]:
    """Separate hybrid source variables from on-demand derived POS variables (`z`, `gh`, `r`, `rh`)."""
    explicit_variables = variables is not None
    if variables is None:
        aux_names = _hybrid_aux_var_names(obj)
        non_aux = [str(k) for k in obj.data_vars if str(k) not in aux_names]
        selected = (
            non_aux
            if any(_find_hybrid_dim(obj[k]) is not None for k in non_aux)
            else [str(k) for k in obj.data_vars]
        )
    else:
        selected = [str(v) for v in variables]
    if not selected:
        raise ValueError("variables must select at least one variable")

    derived: set[str] = set()
    source_vars: list[str] = []
    missing: list[str] = []
    for name in selected:
        if _is_derived_pos_variable(
            obj,
            name,
            explicit_variables=explicit_variables,
            allow_surface_z_override=allow_surface_z_override,
        ):
            derived.add(name)
        elif name not in obj.data_vars:
            missing.append(name)
        else:
            source_vars.append(name)

    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")

    for name in source_vars:
        _validate_pressure_data_array(obj[name], chunks=chunks, variable_name=name)

    if source_vars:
        reference = obj[source_vars[0]]
    else:
        # Only derived variables (e.g. variables=["z", "r"]) requested:
        # prefer hybrid 't'/'temperature', else fall back to any hybrid variable in the Dataset.
        ref_candidate: xr.DataArray | None = None
        for cand_name in ("t", "T", "temperature", "ta"):
            if cand_name in obj.data_vars and _find_hybrid_dim(obj[cand_name]) is not None:
                ref_candidate = obj[cand_name]
                break
        if ref_candidate is None:
            for cand_obj in obj.data_vars.values():
                if _find_hybrid_dim(cand_obj) is not None:
                    ref_candidate = cand_obj
                    break
        if ref_candidate is None:
            raise ValueError(
                "requesting derived vertical variables ('z'/'gh'/'r'/'rh') requires at least one hybrid-level variable in the Dataset"
            )
        _validate_pressure_data_array(ref_candidate, chunks=chunks, variable_name=str(ref_candidate.name or ""))
        reference = ref_candidate

    return reference, tuple(selected), derived


def _resolve_derived_orography(
    ds: xr.Dataset,
    reference: xr.DataArray,
    *,
    orography_geopotential,
    hybrid_dim: str,
) -> xr.DataArray:
    """Resolve surface orography geopotential [m2 s-2] for derived `z`/`gh` via `PPGEOP`."""
    if orography_geopotential is None:
        for candidate in ("orography_geopotential", "surface_geopotential", "z", "fis", "phis", "PHIS", "geopotential", "orog"):
            if candidate in ds.data_vars and _find_hybrid_dim(ds[candidate]) is None:
                orography_geopotential = ds[candidate]
                break
    if orography_geopotential is None:
        raise ValueError(
            "orography_geopotential is required to diagnose derived geopotential ('z'/'gh') via FULLPOS PPGEOP; "
            "pass orography_geopotential=... or include a 2-D surface 'z'/'orog' variable in the Dataset"
        )
    return _align_orography_field(reference, orography_geopotential, hybrid_dim=hybrid_dim)


def _resolve_derived_temperature(
    ds: xr.Dataset,
    reference: xr.DataArray,
    *,
    temperature,
    chunks: dict[str, int] | None,
) -> xr.DataArray:
    """Resolve hybrid temperature for derived `z`/`gh`/`r`/`rh`."""
    if temperature is None:
        for candidate in ("t", "T", "temperature", "ta"):
            if candidate in ds.data_vars and _find_hybrid_dim(ds[candidate]) is not None:
                temperature = ds[candidate]
                break
    if temperature is None:
        raise ValueError(
            "temperature is required to diagnose derived 'z'/'gh'/'r'/'rh'; "
            "pass temperature=... or include hybrid variable 't' in the Dataset"
        )
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")
    _validate_pressure_data_array(temperature, chunks=chunks, variable_name="temperature")
    if temperature.dims != reference.dims or temperature.shape != reference.shape:
        raise ValueError("temperature must have the same dimensions and shape as the interpolated fields")
    _validate_same_coords(reference, temperature)
    return temperature


def _resolve_derived_humidity(
    ds: xr.Dataset,
    reference: xr.DataArray,
    *,
    specific_humidity,
    chunks: dict[str, int] | None,
    required: bool,
) -> xr.DataArray | None:
    """Resolve hybrid specific humidity for derived `r`/`rh` (required) or moist `z`/`gh` (optional)."""
    if specific_humidity is None:
        for candidate in ("q", "Q", "specific_humidity", "hus"):
            if candidate in ds.data_vars:
                cand = ds[candidate]
                if cand.dims == reference.dims and cand.shape == reference.shape:
                    specific_humidity = cand
                    break
    if specific_humidity is None:
        if required:
            raise ValueError(
                "specific_humidity is required to diagnose derived relative humidity ('r'/'rh'); "
                "pass specific_humidity=... or include hybrid variable 'q' in the Dataset"
            )
        return None
    if not is_dataarray(specific_humidity):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    _validate_pressure_data_array(specific_humidity, chunks=chunks, variable_name="specific_humidity")
    if specific_humidity.dims != reference.dims or specific_humidity.shape != reference.shape:
        raise ValueError("specific_humidity must have the same dimensions and shape as the interpolated fields")
    _validate_same_coords(reference, specific_humidity)
    return specific_humidity


def _compute_derived_geopotential_column_target(
    *,
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray | None,
    surface_pressure: xr.DataArray,
    orography_geopotential: xr.DataArray,
    ak: np.ndarray,
    bk: np.ndarray,
    hybrid_dim: str,
    target_dim: str,
    target_name: str,
    levels: np.ndarray,
    target_pressures_fn,
    chunks: dict[str, int] | None,
    height: bool,
    var_name: str,
    keep_attrs: bool,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Diagnose derived `z`/`gh` on arbitrary per-column target pressures via native `column_pressure_ppgeop`."""
    tc = coerce_constants(constants)
    out_dims = tuple(target_dim if dim == hybrid_dim else str(dim) for dim in temperature.dims)
    col_ppgeop = _native_vertical_fn("column_pressure_ppgeop")

    def _mono(t_b, q_b, ps_b, orog_b, sel):
        target_pressures = target_pressures_fn(sel, t_b, ps_b, q_b, orog_b)
        return col_ppgeop(
            _flatten_hybrid_columns(t_b, hybrid_dim),
            ak,
            bk,
            _flatten_surface_columns(ps_b),
            _flatten_surface_columns(orog_b),
            target_pressures,
            None if q_b is None else _flatten_hybrid_columns(q_b, hybrid_dim),
            bool(height),
            constants=tc,
        )

    out_values = dispatch_geopotential_interp(
        temperature,
        specific_humidity=specific_humidity,
        surface_pressure=surface_pressure,
        orography_geopotential=orography_geopotential,
        ak=ak,
        bk=bk,
        hybrid_dim=hybrid_dim,
        nout=levels.size,
        height=bool(height),
        out_dtype=np.dtype(np.float64),
        monolithic_fn=_mono,
        target_pressures_fn=target_pressures_fn,
        chunks=chunks,
        auto_stream=auto_stream,
        constants=tc,
        operator_name="derived_ppgeop",
    )

    return _wrap_geopotential_output(
        temperature,
        out_values,
        out_dims,
        target_dim,
        levels,
        target_name=target_name,
        height=height,
        keep_attrs=keep_attrs,
        name=var_name,
        constants=tc,
    )


def _compute_derived_rh_model_levels(
    *,
    temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    surface_pressure: xr.DataArray,
    ak: np.ndarray,
    bk: np.ndarray,
    hybrid_dim: str,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    constants: ThermodynamicConstantsLike = None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Compute model-level RH via native `GPRH` ready for `POS` `PPQ` vertical interpolation."""
    return diagnose_relative_humidity(
        temperature,
        specific_humidity,
        surface_pressure=surface_pressure,
        hybrid_coefficients=(ak, bk),
        water_only=False,
        clip=True,
        rh_min=0.0,
        rh_max=1.0,
        percent=False,
        chunks=chunks,
        keep_attrs=keep_attrs,
        constants=constants,
        auto_stream=auto_stream,
    )


def _finalize_derived_rh_output(
    out: xr.DataArray,
    *,
    var_name: str,
    native_path: str,
) -> xr.DataArray:
    """Stamp consistent FULLPOS metadata on derived `r`/`rh` interpolated via `GPRH + PPQ`."""
    result = out.rename(var_name)
    result.attrs = dict(out.attrs)
    result.attrs["units"] = "1"
    result.attrs["long_name"] = "relative humidity"
    result.attrs["diagnostic"] = "relative_humidity"
    result.attrs["vertical_native_path"] = native_path
    return result
