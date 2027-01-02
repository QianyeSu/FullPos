from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._column_layout import pack_vertical_2d, stitch_target_into
from .._grid_utils import (
    RegularGridOrient,
    _find_packed_dim,
    _native_pl,
    _resolve_regular_grid_orient,
    _validate_regular_coord_alignment,
)
from .._resource_budget import resolve_slab_chunk_size, scoped_threads
from .._units import (
    convert_to_si,
    extract_pint_context,
    merge_pint_context,
    wrap_pint_output,
)
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray
from ..errors import FullposDimensionError

if TYPE_CHECKING:
    import xarray as xr
from ..grids import (
    GaussianGrid,
    gaussian_latitudes,
    infer_grid_name_from_shape,
    parse_grid,
)
from ..metadata import append_history, resolve_source_grid
from ..native import add_native_runtime_dir, get_native_module, load_native_fn
from ._common import pressure_array_in_pa, pressure_to_pa_da
from ._hybrid import (
    _find_hybrid_dim,
    _hybrid_aux_var_names,
    _is_lnsp_dataarray,
    _normalize_surface_pressure,
    _resolve_hybrid_coeffs_from_context,
    _select_hybrid_coefficients_for_levels,
    validate_hybrid_ab_tolerant,
    validate_positive_finite_1d,
)
from ._lazy_blocks import (
    TargetPressureSpec,
    has_lazy_input,
    map_lazy_relative_humidity,
)
from ._level_order import hybrid_levels_reversed
from ._shape_utils import dim_sizes_equal, is_unknown_size, shapes_equal
from ._stream_dispatch import (
    align_surface_pressure,
    build_vertical_operator_profile,
    dispatch_geopotential_interp,
    flatten_hybrid_columns,
    flatten_surface_columns,
    is_streaming_dataarray,
    leading_chunk_selections,
    output_selection,
    pressure_coord_in_pa,
    resolve_interp_streaming_plan,
    resolve_leading_chunks_arg,
    resolve_leading_slab_chunks,
    resolve_surface_pressure,
    slice_aligned,
    unflatten_output_columns,
    validate_hybrid_data_array,
    validate_matching_field,
    validate_same_coords,
)
from .config import PpExtrapConfigLike, coerce_pp_extrap_config
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_configs,
)

DERIVED_POS_VARIABLES = frozenset({"z", "gh", "r", "rh"})
_PRESSURE_DIM_NAMES = ("pressure", "plev", "isobaricInhPa", "isobaricInPa")
_ECTRANS_MOD = None
_FLOAT64_DTYPE: np.dtype[Any] = np.dtype(np.float64)


def _get_ectrans_mod():
    global _ECTRANS_MOD
    if _ECTRANS_MOD is None:
        add_native_runtime_dir()
        from fullpos import _ectrans

        _ECTRANS_MOD = _ectrans
    return _ECTRANS_MOD


def _get_vertical_native():
    """Return the cached native vertical extension module."""
    return get_native_module()


def _native_vertical_fn(name: str):
    """Resolve a native vertical Rust symbol via ``_get_vertical_native`` or ``load_native_fn``."""
    vertical_native = _get_vertical_native()
    fn = getattr(vertical_native, name, None)
    if fn is not None:
        return fn
    return load_native_fn(name)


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


def _resolve_checked_hybrid_coefficients(
    obj: xr.DataArray,
    hybrid_dim: str,
    *,
    hybrid_coefficients=None,
    dataset=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve hybrid coefficients and verify they match ``obj.sizes[hybrid_dim] + 1``."""
    ak, bk = _resolve_hybrid_coefficients(
        obj,
        hybrid_coefficients=hybrid_coefficients,
        dataset=dataset,
    )
    expected_half = obj.sizes[hybrid_dim] + 1
    ak, bk = _select_hybrid_coefficients_for_levels(
        obj,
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
    return ak, bk


def _validate_matching_field(
    field: Any,
    reference: xr.DataArray,
    *,
    name: str,
    ref_label: str,
    validate_hybrid: bool = True,
    chunks: Any = None,
) -> None:
    """Validate that ``field`` is a DataArray matching ``reference`` dims, shape, and coords."""
    validate_matching_field(
        field,
        reference,
        name=name,
        ref_label=ref_label,
        validate_hybrid=validate_hybrid,
        chunks=chunks,
    )


def _extract_1d_coords(template: xr.DataArray) -> dict[str, Any]:
    """Extract 1-D coordinate arrays keyed by dimension name."""
    return {
        str(dim): template.coords[dim].values
        for dim in template.dims
        if dim in template.coords and template.coords[dim].ndim == 1
    }


def _wrap_diagnostic_da(
    template: xr.DataArray,
    values: np.ndarray,
    *,
    dims: tuple[str, ...] | None = None,
    coords: dict[str, Any] | None = None,
    name: str,
    native_path: str,
    attrs_updates: dict[str, Any],
    history_cmd: str,
    keep_attrs: bool,
    constants: Any = None,
    history_configs: tuple[tuple[str, Any], ...] = (),
) -> xr.DataArray:
    """Build a FULLPOS diagnostic ``xr.DataArray`` with standard metadata and history."""
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = native_path
    attrs.update(attrs_updates)
    if keep_attrs:
        attrs = append_history(
            attrs, format_history_with_configs(history_cmd, constants, *history_configs)
        )
    xr_mod = import_xarray()
    return xr_mod.DataArray(
        values,
        dims=template.dims if dims is None else dims,
        coords=_extract_1d_coords(template) if coords is None else coords,
        attrs=attrs,
        name=name,
    )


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
    chunks: dict[str, int] | int | None = None,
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
    u, _ = convert_to_si(u, "wind_speed", name="u")
    v, _ = convert_to_si(v, "wind_speed", name="v")
    temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
    if specific_humidity is not None:
        specific_humidity, _ = convert_to_si(
            specific_humidity, "specific_humidity", name="specific_humidity"
        )
    if coriolis is not None:
        coriolis, _ = convert_to_si(coriolis, "frequency", name="coriolis")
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

    ak, bk = _resolve_checked_hybrid_coefficients(
        temperature, hybrid_dim, hybrid_coefficients=hybrid_coefficients
    )
    surface_pressure = _broadcast_surface_vector(
        surface_pressure, temperature, hybrid_dim=hybrid_dim, name="surface_pressure"
    )
    out_template = temperature
    ps_probe = (
        None
        if is_streaming_dataarray(surface_pressure)
        else np.asarray(surface_pressure.values, dtype=np.float64)
    )
    is_rev = hybrid_levels_reversed(ak, bk, ps_probe)
    if is_rev:
        rev_sel = {hybrid_dim: slice(None, None, -1)}
        ak = ak[::-1].copy()
        bk = bk[::-1].copy()
        u = u.isel(rev_sel)
        v = v.isel(rev_sel)
        temperature = temperature.isel(rev_sel)
        if relative_vorticity is not None:
            relative_vorticity = relative_vorticity.isel(rev_sel)
        if temperature_meridional_gradient is not None:
            temperature_meridional_gradient = temperature_meridional_gradient.isel(
                rev_sel
            )
        if temperature_zonal_gradient is not None:
            temperature_zonal_gradient = temperature_zonal_gradient.isel(rev_sel)
        if kappa is not None:
            kappa = kappa.isel(rev_sel)
        if specific_humidity is not None:
            specific_humidity = specific_humidity.isel(rev_sel)
    if coriolis is None:
        assert grid is not None and horizontal_dims is not None
        coriolis = _auto_coriolis(
            temperature,
            grid=grid,
            horizontal_dims=horizontal_dims,
            hybrid_dim=hybrid_dim,
        )
    else:
        coriolis = _broadcast_surface_vector(
            coriolis, temperature, hybrid_dim=hybrid_dim, name="coriolis"
        )

    # Validate pre-supplied fields before entering slabbed execution.
    for opt_name, opt_da in (
        ("relative_vorticity", relative_vorticity),
        ("temperature_meridional_gradient", temperature_meridional_gradient),
        ("temperature_zonal_gradient", temperature_zonal_gradient),
    ):
        if opt_da is not None:
            _validate_matching_field(opt_da, u, name=opt_name, ref_label="u")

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
        _validate_matching_field(
            kappa, temperature, name="kappa", ref_label="temperature"
        )
    elif specific_humidity is None:
        raise ValueError(
            "diagnose_potential_vorticity requires either kappa=... or specific_humidity=... for native FULLPOS GPRCP"
        )
    else:
        _validate_matching_field(
            specific_humidity,
            temperature,
            name="specific_humidity",
            ref_label="temperature",
            chunks=chunks,
        )

    pv_prog_fields = [
        obj
        for obj in (
            u,
            v,
            temperature,
            relative_vorticity,
            temperature_meridional_gradient,
            temperature_zonal_gradient,
            spm,
            spl,
            kappa,
            specific_humidity,
        )
        if obj is not None
    ]
    use_f32 = all(np.dtype(obj.dtype) == np.float32 for obj in pv_prog_fields)
    work_dtype = np.dtype(np.float32 if use_f32 else np.float64)

    eff_ntrunc: int | None = None
    if needs_ectrans:
        assert grid is not None and horizontal_dims is not None
        _validate_spectral_chunks(
            temperature,
            hybrid_dim=hybrid_dim,
            horizontal_dims=horizontal_dims,
            chunks=chunks,
        )
        eff_ntrunc = _normalize_ntrunc(grid, ntrunc)
        lead_chunks = resolve_leading_chunks_arg(
            chunks,
            temperature.dims,
            vdim=hybrid_dim,
            exclude_dims=horizontal_dims,
            label="temperature",
        )
        if lead_chunks is None and auto_stream is not False:
            lead_chunks = resolve_leading_slab_chunks(
                temperature,
                exclude_dims=(hybrid_dim, *horizontal_dims),
                vdim=hybrid_dim,
                n_fields=8,
                itemsize=work_dtype.itemsize,
                vertical_streaming_supported=False,
                force_stream=(auto_stream is True),
            )
    else:
        validate_hybrid_data_array(
            temperature, chunks=chunks, variable_name="temperature"
        )
        lead_chunks = resolve_leading_chunks_arg(
            chunks,
            temperature.dims,
            vdim=hybrid_dim,
            label="temperature",
        )
        if lead_chunks is None and auto_stream is not False:
            lead_chunks = resolve_leading_slab_chunks(
                temperature,
                exclude_dims=(hybrid_dim,),
                vdim=hybrid_dim,
                n_fields=8,
                itemsize=work_dtype.itemsize,
                vertical_streaming_supported=False,
                force_stream=(auto_stream is True),
            )
    selections = list(
        leading_chunk_selections(temperature, hybrid_dim=hybrid_dim, chunks=lead_chunks)
    )

    _vertical_native = _get_vertical_native()
    nlev = int(temperature.sizes[hybrid_dim])
    single_chunk = len(selections) == 1
    pv_values = None if single_chunk else np.empty(temperature.shape, dtype=work_dtype)
    theta_values = (
        None if single_chunk else np.empty(temperature.shape, dtype=work_dtype)
    )

    def _opt_hybrid_flat(
        opt_da: xr.DataArray | None,
        fallback_arr: np.ndarray | None,
        sel: dict[str, slice],
        h_axis: int,
    ) -> np.ndarray:
        if opt_da is not None:
            return flatten_hybrid_columns(
                opt_da.isel(sel) if sel else opt_da, hybrid_dim, dtype=work_dtype
            )
        assert fallback_arr is not None
        return _flatten_hybrid_array(fallback_arr, h_axis, dtype=work_dtype)

    def _opt_surface_flat(
        opt_da: xr.DataArray | None,
        fallback_arr: np.ndarray | None,
        sel: dict[str, slice],
    ) -> np.ndarray:
        if opt_da is not None:
            return _flatten_surface_typed(slice_aligned(opt_da, sel), work_dtype)
        assert fallback_arr is not None
        return np.ascontiguousarray(fallback_arr, dtype=work_dtype).reshape(-1)

    with scoped_threads(num_threads):
        for selection in selections:
            u_b = u.isel(selection) if selection else u
            v_b = v.isel(selection) if selection else v
            t_b = temperature.isel(selection) if selection else temperature
            sp_b = slice_aligned(surface_pressure, selection)
            cor_b = slice_aligned(coriolis, selection)

            rv_arr = tm_arr = tl_arr = spm_arr = spl_arr = None
            if needs_ectrans:
                assert (
                    grid is not None
                    and horizontal_dims is not None
                    and eff_ntrunc is not None
                )
                rv_arr, tm_arr, tl_arr, spm_arr, spl_arr = (
                    _run_ectrans_diagnostics_block(
                        u_b,
                        v_b,
                        t_b,
                        sp_b,
                        grid=grid,
                        horizontal_dims=horizontal_dims,
                        hybrid_dim=hybrid_dim,
                        ntrunc=eff_ntrunc,
                        work_dtype=work_dtype,
                    )
                )
            h_axis = t_b.dims.index(hybrid_dim)
            rv_flat = _opt_hybrid_flat(relative_vorticity, rv_arr, selection, h_axis)
            tm_flat = _opt_hybrid_flat(
                temperature_meridional_gradient, tm_arr, selection, h_axis
            )
            tl_flat = _opt_hybrid_flat(
                temperature_zonal_gradient, tl_arr, selection, h_axis
            )
            spm_flat = _opt_surface_flat(spm, spm_arr, selection)
            spl_flat = _opt_surface_flat(spl, spl_arr, selection)

            if kappa is not None:
                kappa_flat = flatten_hybrid_columns(
                    kappa.isel(selection) if selection else kappa,
                    hybrid_dim,
                    dtype=work_dtype,
                )
            else:
                assert specific_humidity is not None
                q_b = (
                    specific_humidity.isel(selection)
                    if selection
                    else specific_humidity
                )
                kappa_flat = _vertical_native.gprcp_kappa(
                    flatten_hybrid_columns(q_b, hybrid_dim, dtype=work_dtype),
                    constants=tc,
                )

            pv_native, theta_native = _vertical_native.diagnose_potential_vorticity(
                flatten_hybrid_columns(u_b, hybrid_dim, dtype=work_dtype),
                flatten_hybrid_columns(v_b, hybrid_dim, dtype=work_dtype),
                flatten_hybrid_columns(t_b, hybrid_dim, dtype=work_dtype),
                rv_flat,
                tm_flat,
                tl_flat,
                spm_flat,
                spl_flat,
                kappa_flat,
                ak,
                bk,
                flatten_surface_columns(sp_b),
                flatten_surface_columns(cor_b),
                constants=tc,
            )
            pv_unflat = unflatten_output_columns(pv_native, t_b, hybrid_dim, nlev)
            theta_unflat = unflatten_output_columns(theta_native, t_b, hybrid_dim, nlev)
            if single_chunk:
                pv_values = pv_unflat
                theta_values = theta_unflat
            else:
                assert pv_values is not None and theta_values is not None
                target = output_selection(
                    selection, temperature, hybrid_dim=hybrid_dim, nlevels=nlev
                )
                stitch_target_into(pv_values, pv_unflat, target)
                stitch_target_into(theta_values, theta_unflat, target)

    assert pv_values is not None and theta_values is not None
    if is_rev:
        rev_slices = tuple(
            slice(None, None, -1) if dim == hybrid_dim else slice(None)
            for dim in out_template.dims
        )
        pv_values = np.ascontiguousarray(pv_values[rev_slices])
        theta_values = np.ascontiguousarray(theta_values[rev_slices])
    pv = _wrap_diagnostic_output(
        out_template,
        pv_values,
        name="potential_vorticity",
        attrs_name="potential_vorticity",
        keep_attrs=keep_attrs,
        constants=tc,
    )
    theta = _wrap_diagnostic_output(
        out_template,
        theta_values,
        name="potential_temperature",
        attrs_name="potential_temperature",
        keep_attrs=keep_attrs,
        constants=tc,
    )
    return PotentialVorticityDiagnostic(
        potential_vorticity=pv, potential_temperature=theta
    )


def _flatten_hybrid_array(
    arr: np.ndarray, h_axis: int, dtype: np.dtype = _FLOAT64_DTYPE
) -> np.ndarray:
    return pack_vertical_2d(arr, h_axis, dtype, "col_lev")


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
        validate_hybrid_data_array(obj, chunks=None, variable_name=name)
    for name, obj in {"v": v, "temperature": temperature}.items():
        if obj.dims != u.dims or not shapes_equal(obj.shape, u.shape):
            raise ValueError(f"{name} must have the same dimensions and shape as u")
        validate_same_coords(u, obj)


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
    work_dtype: np.dtype = _FLOAT64_DTYPE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one native ECTRANS diagnostic block for PV preparation."""
    _ectrans = _get_ectrans_mod()

    leading_dims = [
        str(dim)
        for dim in temperature.dims
        if dim != hybrid_dim and dim not in horizontal_dims
    ]
    horizontal_shape = tuple(temperature.sizes[dim] for dim in horizontal_dims)
    leading_shape = tuple(temperature.sizes[dim] for dim in leading_dims)
    nlead = int(np.prod(leading_shape, dtype=np.int64)) if leading_shape else 1
    nlev = temperature.sizes[hybrid_dim]
    point_count = int(np.prod(horizontal_shape, dtype=np.int64))
    if point_count != grid.size:
        raise ValueError(
            f"horizontal dimensions contain {point_count} points, but {grid.name} expects {grid.size}"
        )

    _validate_regular_coord_alignment(
        u, v, horizontal_dims, ref_label="u", other_label="v", grid=grid
    )
    _validate_regular_coord_alignment(
        u,
        temperature,
        horizontal_dims,
        ref_label="u",
        other_label="temperature",
        grid=grid,
    )
    _validate_regular_coord_alignment(
        u,
        surface_pressure,
        horizontal_dims,
        ref_label="u",
        other_label="surface_pressure",
        grid=grid,
    )
    orient = _resolve_regular_grid_orient(temperature, horizontal_dims, grid)

    u_flat = _flatten_grid_block(
        u,
        (*leading_dims, hybrid_dim, *horizontal_dims),
        horizontal_dims,
        dtype=work_dtype,
        orient=orient,
    )
    v_flat = _flatten_grid_block(
        v,
        (*leading_dims, hybrid_dim, *horizontal_dims),
        horizontal_dims,
        dtype=work_dtype,
        orient=orient,
    )
    t_flat = _flatten_grid_block(
        temperature,
        (*leading_dims, hybrid_dim, *horizontal_dims),
        horizontal_dims,
        dtype=work_dtype,
        orient=orient,
    )
    sp_flat = _flatten_grid_block(
        surface_pressure,
        (*leading_dims, *horizontal_dims),
        horizontal_dims,
        dtype=np.dtype(np.float64),
        orient=orient,
    )
    if np.any(sp_flat <= 0.0):
        raise ValueError(
            "surface_pressure must be positive to derive ln(surface_pressure) gradients"
        )
    ln_sp = np.log(sp_flat).astype(work_dtype, copy=False)
    scalars = np.concatenate([t_flat, ln_sp], axis=0)
    sp_scale = sp_flat.astype(work_dtype, copy=False)

    vort_flat, _div_flat, scalar_ns_flat, scalar_ew_flat = (
        _ectrans.vector_scalar_diagnostics(
            np.ascontiguousarray(u_flat, dtype=work_dtype),
            np.ascontiguousarray(v_flat, dtype=work_dtype),
            np.ascontiguousarray(scalars, dtype=work_dtype),
            _native_pl(grid),
            int(ntrunc),
        )
    )
    scalar_count_3d = nlead * nlev
    tm_flat = np.asarray(scalar_ns_flat[:scalar_count_3d], dtype=work_dtype)
    tl_flat = np.asarray(scalar_ew_flat[:scalar_count_3d], dtype=work_dtype)
    spm_flat = np.asarray(scalar_ns_flat[scalar_count_3d:], dtype=work_dtype) * sp_scale
    spl_flat = np.asarray(scalar_ew_flat[scalar_count_3d:], dtype=work_dtype) * sp_scale

    hybrid_dims = (*leading_dims, hybrid_dim, *horizontal_dims)
    hybrid_shape = leading_shape + (nlev,) + horizontal_shape
    surf_dims = (*leading_dims, *horizontal_dims)
    surf_shape = leading_shape + horizontal_shape
    return (
        _unflatten_grid_block(
            np.asarray(vort_flat, dtype=work_dtype),
            temperature,
            hybrid_dims,
            hybrid_shape,
            dtype=work_dtype,
            orient=orient,
        ),
        _unflatten_grid_block(
            tm_flat,
            temperature,
            hybrid_dims,
            hybrid_shape,
            dtype=work_dtype,
            orient=orient,
        ),
        _unflatten_grid_block(
            tl_flat,
            temperature,
            hybrid_dims,
            hybrid_shape,
            dtype=work_dtype,
            orient=orient,
        ),
        _unflatten_grid_block(
            spm_flat,
            surface_pressure,
            surf_dims,
            surf_shape,
            dtype=work_dtype,
            orient=orient,
        ),
        _unflatten_grid_block(
            spl_flat,
            surface_pressure,
            surf_dims,
            surf_shape,
            dtype=work_dtype,
            orient=orient,
        ),
    )


def _resolve_grid(
    obj: xr.DataArray, *, source_grid: str | GaussianGrid | None
) -> GaussianGrid:
    """Resolve the Gaussian grid used by the native ECTRANS path."""
    if source_grid is not None:
        resolved = resolve_source_grid(obj, source_grid)
        parsed = (
            resolved if isinstance(resolved, GaussianGrid) else parse_grid(resolved)
        )
    else:
        try:
            resolved = resolve_source_grid(obj, None)
            parsed = (
                resolved if isinstance(resolved, GaussianGrid) else parse_grid(resolved)
            )
        except ValueError:
            parsed = parse_grid(
                infer_grid_name_from_shape(
                    {str(k): int(v) for k, v in obj.sizes.items()},
                    tuple(str(d) for d in obj.dims),
                )
            )
    if not isinstance(parsed, GaussianGrid):
        raise ValueError(
            f"native ECTRANS PV diagnostics require Gaussian grids, got {parsed!r}"
        )
    return parsed


def _horizontal_dims(obj: xr.DataArray, grid: GaussianGrid) -> tuple[str, ...]:
    """Identify the horizontal dimensions expected by the native grid."""
    if grid.is_reduced:
        return (_find_packed_dim(obj, grid),)
    if "latitude" not in obj.dims or "longitude" not in obj.dims:
        raise ValueError(
            "regular Gaussian PV diagnostics require latitude and longitude dimensions"
        )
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
            coords={packed_dim: reference.coords[packed_dim]}
            if packed_dim in reference.coords
            else None,
            name="coriolis",
        )
    else:
        lat_dim = horizontal_dims[0] if horizontal_dims else "latitude"
        orient = _resolve_regular_grid_orient(reference, horizontal_dims, grid)
        lat_values = lats[::-1] if orient.flip_lat else lats
        coriolis = xr.DataArray(
            2.0 * omega * np.sin(np.deg2rad(lat_values)),
            dims=(lat_dim,),
            coords={lat_dim: reference.coords[lat_dim]}
            if lat_dim in reference.coords
            else None,
            name="coriolis",
        )
    return _broadcast_surface_vector(
        coriolis, reference, hybrid_dim=hybrid_dim, name="coriolis"
    )


def _normalize_ntrunc(grid: GaussianGrid, ntrunc: int | None) -> int:
    """Normalize truncation so native ECTRANS receives a valid integer."""
    from ..spectral import _default_fit_ntrunc

    return _default_fit_ntrunc(grid, ntrunc)


def _validate_spectral_chunks(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    horizontal_dims: tuple[str, ...],
    chunks: Any,
) -> None:
    """Reject chunking that would split a native spectral diagnostic block."""
    if chunks is None:
        return
    if isinstance(chunks, bool):
        raise ValueError("chunks must be a mapping or positive integer, not bool")
    if isinstance(chunks, int):
        if int(chunks) <= 0:
            raise ValueError("chunk sizes must be positive")
        return
    if not isinstance(chunks, Mapping):
        raise TypeError(
            f"chunks must be a mapping, int, or None; got {type(chunks).__name__!r}"
        )
    valid = set(obj.dims) - {hybrid_dim, *horizontal_dims}
    invalid = [
        dim
        for dim, size in chunks.items()
        if size not in (None, -1) and dim not in valid
    ]
    if invalid:
        raise ValueError(
            "PV ECTRANS diagnostics require complete vertical columns and complete horizontal grids; "
            f"chunks may only target leading dimensions {sorted(str(d) for d in valid)}, got invalid keys {invalid}"
        )
    for size in chunks.values():
        if size is None or size == -1:
            continue
        if isinstance(size, bool) or int(size) <= 0:
            raise ValueError("chunk sizes must be positive")


def _flatten_grid_block(
    obj: xr.DataArray,
    target_dims: tuple[str, ...],
    horizontal_dims: tuple[str, ...],
    dtype: np.dtype = _FLOAT64_DTYPE,
    orient: RegularGridOrient | None = None,
) -> np.ndarray:
    """Flatten a grid block to ``(-1, n_horiz)`` in the native ECTRANS layout."""
    target = np.dtype(dtype)
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    moved = (
        raw
        if obj.dims == target_dims
        else np.transpose(raw, tuple(obj.dims.index(d) for d in target_dims))
    )
    if orient is not None and not orient.is_identity:
        moved = orient.to_canonical(moved)
    point_count = int(
        np.prod([obj.sizes[dim] for dim in horizontal_dims], dtype=np.int64)
    )
    if moved.dtype == target and moved.flags.c_contiguous:
        return moved.reshape((-1, point_count))
    return np.ascontiguousarray(moved, dtype=target).reshape((-1, point_count))


def _unflatten_grid_block(
    values: np.ndarray,
    template: xr.DataArray,
    dims: tuple[str, ...],
    shape: tuple[int, ...],
    dtype: np.dtype = _FLOAT64_DTYPE,
    orient: RegularGridOrient | None = None,
) -> np.ndarray:
    """Restore a native ECTRANS block to ``template.dims`` order."""
    arr = np.asarray(values, dtype=np.dtype(dtype)).reshape(shape)
    if orient is not None and not orient.is_identity:
        arr = orient.from_canonical(arr)
    if dims == template.dims:
        return arr
    return np.transpose(arr, tuple(dims.index(d) for d in template.dims))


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
    if set(obj.dims) == set(base.dims):
        aligned = obj if obj.dims == base.dims else obj.transpose(*base.dims)
        if shapes_equal(aligned.shape, base.shape):
            validate_same_coords(base, aligned, label=f"reference and {name}")
            return aligned
    try:
        return obj.broadcast_like(base)
    except Exception as exc:
        raise ValueError(
            f"{name} dimensions must be broadcastable to the input horizontal grid"
        ) from exc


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
    return _wrap_diagnostic_da(
        template,
        values,
        name=name,
        native_path="GPPVO",
        attrs_updates={"diagnostic": attrs_name},
        history_cmd=f"fullpos diagnose_potential_vorticity output={attrs_name}",
        keep_attrs=keep_attrs,
        constants=constants,
    )


# ---------------------------------------------------------------------------
# OpenIFS CY49R1 POS Classic Diagnostics (`PPGEOP`, `PPPMER`, `GPRH`)
# ---------------------------------------------------------------------------


def _flatten_vertical_columns_typed(
    obj: xr.DataArray,
    vertical_dim: str,
    dtype: np.dtype,
) -> np.ndarray:
    """Pack `(..., vertical_dim, ...)` columns into C-contiguous `(ncol, nlev)` preserving dtype."""
    return flatten_hybrid_columns(obj, vertical_dim, dtype=dtype)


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
    arr = (
        native
        if (isinstance(native, np.ndarray) and native.dtype == dtype)
        else np.asarray(native, dtype=dtype)
    )
    return unflatten_output_columns(arr, source_block, vertical_dim, nlevels)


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
                and dim_sizes_equal(orog.sizes["time"], reference.sizes["time"])
                and (
                    orog.coords["time"].values is reference.coords["time"].values
                    or np.array_equal(
                        orog.coords["time"].values, reference.coords["time"].values
                    )
                )
                and ("time" not in orog.indexes or orog.indexes["time"].is_unique)
            )
            if not same_time:
                try:
                    orog = orog.sel(time=reference["time"])
                except Exception as exc:
                    raise ValueError(
                        "orography_geopotential time coordinate does not cover input times"
                    ) from exc
        else:
            if "time" not in reference.coords and is_unknown_size(
                reference.sizes["time"]
            ):
                raise FullposDimensionError(
                    "cannot expand orography_geopotential along 'time' with unknown (nan) "
                    "Dask chunk size; call .compute_chunk_sizes() on the input first"
                )
            orog = orog.expand_dims({"time": reference["time"]})
    ref_horizontal = tuple(
        dim for dim in reference.dims if dim != hybrid_dim and dim != "time"
    )
    orog_horizontal = tuple(dim for dim in orog.dims if dim != "time")
    if orog_horizontal != ref_horizontal:
        raise ValueError(
            "orography_geopotential horizontal dimensions must match input horizontal dimensions: "
            f"expected {ref_horizontal}, got {orog_horizontal}"
        )
    for dim in orog_horizontal:
        if not dim_sizes_equal(orog.sizes[dim], reference.sizes[dim]):
            raise ValueError(
                f"orography_geopotential dimension {dim!r} has size {orog.sizes[dim]}, expected {reference.sizes[dim]}"
            )
    target_dims = tuple(dim for dim in reference.dims if dim != hybrid_dim)
    return orog if orog.dims == target_dims else orog.transpose(*target_dims)


def _normalize_diagnostic_pressure_levels(levels) -> np.ndarray:
    """Validate positive finite target pressure levels [Pa]."""
    arr = pressure_array_in_pa(levels, ravel=True)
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
    extrap_config: PpExtrapConfigLike = None,
) -> xr.DataArray:
    """Diagnose geopotential ``z`` [m2 s-2] or geopotential height ``gh`` [m] on pressure levels.

    Uses authentic OpenIFS CY49R1 ``GPHPRE`` + ``GPRCP`` (moist ``R`` when
    ``specific_humidity`` is provided) + ``GPGEO`` + ``CTSTAR`` + ``PPGEOP``
    including ECMWF below-surface lapse-rate extrapolation.
    """
    tc = coerce_constants(constants)
    extrap = coerce_pp_extrap_config(extrap_config)
    extrap_dict = None if extrap is None else extrap.to_dict()
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")
    validate_hybrid_data_array(temperature, chunks=chunks, variable_name="temperature")
    hybrid_dim = _find_hybrid_dim(temperature)
    assert hybrid_dim is not None

    temperature, pint_ctx = convert_to_si(
        temperature, "temperature", name="temperature"
    )
    pint_ctx = merge_pint_context(pint_ctx, extract_pint_context(surface_pressure))
    normalized_levels = _normalize_diagnostic_pressure_levels(levels)
    ak, bk = _resolve_checked_hybrid_coefficients(
        temperature, hybrid_dim, hybrid_coefficients=hybrid_coefficients
    )
    ps = resolve_surface_pressure(temperature, surface_pressure=surface_pressure)
    orog = _align_orography_field(
        temperature, orography_geopotential, hybrid_dim=hybrid_dim
    )
    orog, orog_pint = convert_to_si(orog, "geopotential", name="orography_geopotential")
    pint_ctx = merge_pint_context(pint_ctx, orog_pint)
    if specific_humidity is not None:
        _validate_matching_field(
            specific_humidity,
            temperature,
            name="specific_humidity",
            ref_label="temperature",
            chunks=chunks,
        )
        specific_humidity, q_pint = convert_to_si(
            specific_humidity, "specific_humidity", name="specific_humidity"
        )
        pint_ctx = merge_pint_context(pint_ctx, q_pint)

    use_f32 = temperature.dtype == np.float32 and (
        specific_humidity is None or specific_humidity.dtype == np.float32
    )
    out_dtype = np.dtype(np.float32 if use_f32 else np.float64)
    out_dims = tuple(
        "pressure" if dim == hybrid_dim else str(dim) for dim in temperature.dims
    )
    ppgeop_fn = _native_vertical_fn("pressure_ppgeop")

    def _mono(t_b, q_b, ps_b, orog_b, _sel):
        extrap_kw = {"extrap_config": extrap_dict} if extrap_dict is not None else {}
        return ppgeop_fn(
            flatten_hybrid_columns(t_b, hybrid_dim, dtype=out_dtype),
            ak,
            bk,
            flatten_surface_columns(ps_b),
            flatten_surface_columns(orog_b),
            normalized_levels,
            None
            if q_b is None
            else flatten_hybrid_columns(q_b, hybrid_dim, dtype=out_dtype),
            bool(height),
            constants=tc,
            **extrap_kw,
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
            extrap_config=extrap_dict,
            lazy_spec=TargetPressureSpec(kind="fixed", levels=normalized_levels),
            lazy_kernel_name="pressure_ppgeop",
        )

    out_da = _wrap_geopotential_output(
        temperature,
        out_values,
        out_dims,
        "pressure",
        normalized_levels,
        target_name="pressure",
        height=height,
        keep_attrs=keep_attrs,
        constants=tc,
        extrap_config=extrap,
    )
    return wrap_pint_output(out_da, pint_ctx, "m" if height else "m2 s-2")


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
    extrap_config: Any = None,
) -> xr.DataArray:
    """Attach standard FULLPOS metadata to diagnosed geopotential (`z` / `gh`)."""
    coords = {
        new_dim: (levels if new_dim == level_dim else template.coords[old_dim].values)
        for old_dim, new_dim in zip(template.dims, dims, strict=False)
        if new_dim == level_dim
        or (old_dim in template.coords and template.coords[old_dim].ndim == 1)
    }
    updates: dict[str, Any] = {
        "vertical_target": target_name,
        "units": "m" if height else "m**2 s**-2",
        "long_name": "geopotential height" if height else "geopotential",
        "diagnostic": "geopotential_height" if height else "geopotential",
    }
    if target_name == "pressure":
        updates["pressure_units"] = "Pa"
    elif target_name == "potential_temperature":
        updates["potential_temperature_units"] = "K"
    elif target_name == "temperature":
        updates["temperature_units"] = "K"
    elif target_name in {"height_above_orography", "height_above_sea", "flight_level"}:
        updates["height_units"] = "FL" if target_name == "flight_level" else "m"
        if target_name == "flight_level":
            updates["flight_level_units"] = "hundreds of feet"
    return _wrap_diagnostic_da(
        template,
        values,
        dims=dims,
        coords=coords,
        name=name or ("gh" if height else "z"),
        native_path="GPHPRE/GPGEO/PPGEOP",
        attrs_updates=updates,
        history_cmd=f"fullpos diagnose_geopotential target={target_name} output={'gh' if height else 'z'}",
        keep_attrs=keep_attrs,
        constants=constants,
        history_configs=(("extrap_config", extrap_config),),
    )


def _flatten_surface_typed(obj: xr.DataArray, out_dtype: np.dtype) -> np.ndarray:
    """Pack a surface DataArray into a 1-D C-contiguous array of ``out_dtype``."""
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    if raw.dtype == out_dtype and raw.flags.c_contiguous:
        return raw.reshape(-1)
    return np.ascontiguousarray(raw, dtype=out_dtype).reshape(-1)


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
    extrap_config: PpExtrapConfigLike = None,
) -> xr.DataArray:
    """Diagnose mean sea-level pressure (`msl` / `qnh`) [Pa] with OpenIFS CY49R1 ``PPPMER``.

    ``temperature`` may be either a surface/lowest-level temperature array matching
    ``surface_pressure`` horizontal dimensions, or a 3-D hybrid model-level
    temperature array (in which case the lowest model level is extracted and,
    when hybrid coefficients are available, extrapolated to surface temperature
    ``PTSTAR`` via OpenIFS ``CTSTAR`` before ``PPPMER``).
    """
    tc = coerce_constants(constants)
    extrap = coerce_pp_extrap_config(extrap_config)
    extrap_dict = None if extrap is None else extrap.to_dict()
    if not is_dataarray(surface_pressure):
        raise TypeError("surface_pressure must be an xarray.DataArray")
    if not is_dataarray(temperature):
        raise TypeError("temperature must be an xarray.DataArray")

    temperature, pint_ctx = convert_to_si(
        temperature, "temperature", name="temperature"
    )
    orography_geopotential, orog_pint = convert_to_si(
        orography_geopotential, "geopotential", name="orography_geopotential"
    )
    pint_ctx = merge_pint_context(
        pint_ctx,
        orog_pint,
        extract_pint_context(surface_pressure),
    )

    xr_mod = import_xarray()
    if _is_lnsp_dataarray(surface_pressure) and is_streaming_dataarray(
        surface_pressure
    ):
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
        ps = align_surface_pressure(temperature, ps)
        orog = _align_orography_field(
            temperature, orography_geopotential, hybrid_dim=hybrid_dim
        )
        is_rev = False
        try:
            ak, bk = _resolve_checked_hybrid_coefficients(
                temperature, hybrid_dim, hybrid_coefficients=hybrid_coefficients
            )
            ps_rev_probe = (
                None
                if is_streaming_dataarray(ps)
                else np.asarray(ps.values, dtype=np.float64)
            )
            is_rev = hybrid_levels_reversed(ak, bk, ps_rev_probe)
            if is_rev:
                pbot_ak0 = float(ak[1])
                pbot_bk0 = float(bk[1])
                pbot_ak1 = float(ak[0])
                pbot_bk1 = float(bk[0])
            else:
                pbot_ak0 = float(ak[-2])
                pbot_bk0 = float(bk[-2])
                pbot_ak1 = float(ak[-1])
                pbot_bk1 = float(bk[-1])
            used_ctstar = True
        except ValueError:
            if hybrid_coefficients is not None:
                raise
        t_star = temperature.isel({hybrid_dim: 0 if is_rev else -1}, drop=True)
    else:
        orog = _align_orography_field(ps, orography_geopotential, hybrid_dim=None)
        t_star = _align_orography_field(ps, temperature, hybrid_dim=None)

    valid_chunk_dims = (
        (*ps.dims, hybrid_dim)
        if (hybrid_dim is not None and hybrid_dim not in ps.dims)
        else ps.dims
    )
    chunks = resolve_leading_chunks_arg(
        chunks,
        valid_chunk_dims,
        vdim=hybrid_dim,
        label="surface_pressure",
    )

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
    selections = list(leading_chunk_selections(ps, chunks=eff_chunks))

    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(ps.shape, dtype=out_dtype)
    with scoped_threads(num_threads):
        for selection in selections:
            ps_block = slice_aligned(ps, selection)
            orog_block = slice_aligned(orog, selection)
            ts_block = slice_aligned(t_star, selection)
            ps_flat = _flatten_surface_typed(ps_block, out_dtype)
            orog_flat = _flatten_surface_typed(orog_block, out_dtype)
            ts_flat = _flatten_surface_typed(ts_block, out_dtype)
            if used_ctstar:
                ps64 = (
                    ps_flat
                    if ps_flat.dtype == np.float64
                    else ps_flat.astype(np.float64)
                )
                pbot_flat: np.ndarray | None = np.ascontiguousarray(
                    0.5 * ((pbot_ak0 + pbot_bk0 * ps64) + (pbot_ak1 + pbot_bk1 * ps64)),
                    dtype=np.float64,
                )
            else:
                pbot_flat = None
            extrap_kw = (
                {"extrap_config": extrap_dict} if extrap_dict is not None else {}
            )
            native = msl_fn(
                ps_flat,
                orog_flat,
                ts_flat,
                None,
                pbot_flat,
                bool(qnh),
                constants=tc,
                **extrap_kw,
            )
            reshaped = (
                native
                if (isinstance(native, np.ndarray) and native.dtype == out_dtype)
                else np.asarray(native, dtype=out_dtype)
            ).reshape(ps_block.shape)
            if single_chunk:
                out_values = reshaped
            else:
                assert out_values is not None
                idx = tuple(selection.get(str(dim), slice(None)) for dim in ps.dims)
                out_values[idx] = reshaped
    assert out_values is not None

    mode_name = "qnh" if qnh else "msl"
    out_da = _wrap_diagnostic_da(
        ps,
        out_values,
        name=mode_name,
        native_path="CTSTAR/PPPMER" if used_ctstar else "PPPMER",
        attrs_updates={
            "units": "Pa",
            "long_name": "QNH altimeter pressure" if qnh else "mean sea-level pressure",
            "diagnostic": mode_name,
        },
        history_cmd=f"fullpos diagnose_msl mode={mode_name}",
        keep_attrs=keep_attrs,
        constants=tc,
        history_configs=(("extrap_config", extrap),),
    )
    return wrap_pint_output(out_da, pint_ctx, "Pa")


_pressure_coord_in_pa = pressure_coord_in_pa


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
) -> Any:
    """Execute ``GPRH`` over budget-aware leading and/or vertical slabs (or lazily via Dask)."""
    if has_lazy_input(temperature, specific_humidity, p_nd, ps):
        return map_lazy_relative_humidity(
            temperature,
            specific_humidity,
            v_axis=temperature.dims.index(vert_dim),
            out_dtype=out_dtype,
            water_only=water_only,
            clip=clip,
            rh_min=rh_min,
            rh_max=rh_max,
            constants=constants,
            p_1d=p_1d,
            p_nd=p_nd,
            ak=ak,
            bk=bk,
            ps=ps,
        )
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
    selections = list(
        leading_chunk_selections(
            temperature, hybrid_dim=vert_dim, chunks=plan.lead_chunks
        )
    )
    single_chunk = len(selections) == 1
    out_values: np.ndarray | None = (
        None
        if (single_chunk and not plan.should_stream)
        else np.empty(temperature.shape, dtype=out_dtype)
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
            flatten_hybrid_columns(t_da, vert_dim, dtype=out_dtype),
            flatten_hybrid_columns(q_da, vert_dim, dtype=out_dtype),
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
        t_block = slice_aligned(temperature, selection)
        q_block = slice_aligned(specific_humidity, selection)
        p_nd_block = slice_aligned(p_nd, selection) if p_nd is not None else None
        ps_block = slice_aligned(ps, selection) if ps is not None else None

        if t_block.size == 0:
            if ak is not None and bk is not None:
                ps_flat_empty = (
                    np.empty(0, dtype=np.float64)
                    if ps_block is None
                    else flatten_surface_columns(ps_block)
                )
                validate_hybrid_ab_tolerant(ak, bk, ps_flat_empty)
            elif p_1d is not None:
                validate_positive_finite_1d(p_1d, label="pressure levels")
            unflat = np.empty(t_block.shape, dtype=out_dtype)
            if single_chunk:
                out_values = unflat
            else:
                assert out_values is not None
                target = output_selection(
                    selection, temperature, hybrid_dim=vert_dim, nlevels=nlev
                )
                stitch_target_into(out_values, unflat, target)
            continue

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
            ps_flat = (
                flatten_surface_columns(ps_block) if ps_block is not None else None
            )
            for ks in range(0, nlev, k_step):
                ke = min(nlev, ks + k_step)
                cl = ke - ks
                v_sel = {vert_dim: slice(ks, ke)}
                t_sub = t_block.isel(v_sel)
                q_sub = q_block.isel(v_sel)
                if p_nd_block is not None:
                    p_arg = flatten_hybrid_columns(
                        p_nd_block.isel(v_sel), vert_dim, dtype=np.float64
                    )
                elif p_1d is not None:
                    p_arg = np.ascontiguousarray(p_1d[ks:ke], dtype=np.float64)
                else:
                    assert ak is not None and bk is not None and ps_flat is not None
                    ak_lo = ak[ks + 1 : ke + 1]
                    bk_lo = bk[ks + 1 : ke + 1]
                    ak_mid = 0.5 * (ak[ks:ke] + ak_lo)
                    bk_mid = 0.5 * (bk[ks:ke] + bk_lo)
                    p_arg = np.ascontiguousarray(
                        ak_mid[None, :] + ps_flat[:, None] * bk_mid[None, :],
                        dtype=np.float64,
                    )
                native = _call_rh(t_sub, q_sub, p_arg=p_arg)
                unflat = _unflatten_vertical_columns_typed(
                    native, t_sub, vert_dim, vert_dim, cl, out_dtype
                )
                target = tuple(
                    slice(ks, ke)
                    if dim == vert_dim
                    else selection.get(str(dim), slice(None))
                    for dim in temperature.dims
                )
                stitch_target_into(out_values, unflat, target)
            continue

        if p_nd_block is not None:
            native = _call_rh(
                t_block,
                q_block,
                p_arg=flatten_hybrid_columns(p_nd_block, vert_dim, dtype=np.float64),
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
                ps_arg=flatten_surface_columns(ps_block),
            )
        unflat = _unflatten_vertical_columns_typed(
            native, t_block, vert_dim, vert_dim, nlev, out_dtype
        )
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            target = output_selection(
                selection, temperature, hybrid_dim=vert_dim, nlevels=nlev
            )
            stitch_target_into(out_values, unflat, target)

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
    _validate_matching_field(
        specific_humidity,
        temperature,
        name="specific_humidity",
        ref_label="temperature",
        validate_hybrid=False,
    )

    temperature, pint_ctx = convert_to_si(
        temperature, "temperature", name="temperature"
    )
    specific_humidity, q_pint = convert_to_si(
        specific_humidity, "specific_humidity", name="specific_humidity"
    )
    pint_ctx = merge_pint_context(pint_ctx, q_pint)

    xr = import_xarray()
    resolve_leading_chunks_arg(chunks, temperature.dims, label="temperature")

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
                pint_ctx = merge_pint_context(pint_ctx, extract_pint_context(pressure))
                if pressure.dims == temperature.dims and shapes_equal(
                    pressure.shape, temperature.shape
                ):
                    vert_dim = hybrid_dim or pressure_dim or str(temperature.dims[0])
                    out_values = _run_rh_slabbed(
                        temperature,
                        specific_humidity,
                        vert_dim=vert_dim,
                        p_nd=pressure_to_pa_da(pressure, dim_name=vert_dim),
                        **rh_kw,
                    )
                elif pressure.ndim == 1 and pressure.dims[0] in temperature.dims:
                    vert_dim = str(pressure.dims[0])
                    p_1d = pressure_coord_in_pa(pressure, vert_dim)
                    out_values = _run_rh_slabbed(
                        temperature,
                        specific_humidity,
                        vert_dim=vert_dim,
                        p_1d=p_1d,
                        **rh_kw,
                    )
                else:
                    raise ValueError(
                        "pressure DataArray must either match temperature dims/shape or be 1-D along a dimension of temperature"
                    )
            else:
                p_si, p_pint = convert_to_si(pressure, "pressure", name="pressure")
                pint_ctx = merge_pint_context(pint_ctx, p_pint)
                if is_dask_array(p_si) and getattr(p_si, "ndim", 0) > 1:
                    if not shapes_equal(tuple(p_si.shape), tuple(temperature.shape)):
                        raise ValueError(
                            f"pressure array shape {tuple(p_si.shape)} must be 1-D or match temperature shape {temperature.shape}"
                        )
                    vert_dim = hybrid_dim or pressure_dim or str(temperature.dims[0])
                    p_da = xr.DataArray(
                        p_si, dims=temperature.dims, coords=temperature.coords
                    )
                    out_values = _run_rh_slabbed(
                        temperature,
                        specific_humidity,
                        vert_dim=vert_dim,
                        p_nd=p_da,
                        **rh_kw,
                    )
                else:
                    p_arr = np.asarray(p_si, dtype=np.float64)
                    if p_arr.ndim == 1:
                        vert_dim = (
                            pressure_dim or hybrid_dim or str(temperature.dims[0])
                        )
                        if p_arr.size != temperature.sizes[vert_dim]:
                            raise ValueError(
                                f"1-D pressure length ({p_arr.size}) does not match vertical dimension {vert_dim!r} ({temperature.sizes[vert_dim]})"
                            )
                        p_1d = np.ascontiguousarray(p_arr, dtype=np.float64)
                        out_values = _run_rh_slabbed(
                            temperature,
                            specific_humidity,
                            vert_dim=vert_dim,
                            p_1d=p_1d,
                            **rh_kw,
                        )
                    elif shapes_equal(p_arr.shape, temperature.shape):
                        vert_dim = (
                            hybrid_dim or pressure_dim or str(temperature.dims[0])
                        )
                        p_da = xr.DataArray(
                            p_arr, dims=temperature.dims, coords=temperature.coords
                        )
                        out_values = _run_rh_slabbed(
                            temperature,
                            specific_humidity,
                            vert_dim=vert_dim,
                            p_nd=p_da,
                            **rh_kw,
                        )
                    else:
                        raise ValueError(
                            f"pressure array shape {p_arr.shape} must be 1-D or match temperature shape {temperature.shape}"
                        )
        # Mode 2: hybrid model levels -> zero-3D-pressure-copy tiled GPHPRE + GPRH
        elif hybrid_dim is not None:
            pint_ctx = merge_pint_context(
                pint_ctx, extract_pint_context(surface_pressure)
            )
            ak, bk = _resolve_checked_hybrid_coefficients(
                temperature, hybrid_dim, hybrid_coefficients=hybrid_coefficients
            )
            ps = resolve_surface_pressure(
                temperature, surface_pressure=surface_pressure
            )
            out_values = _run_rh_slabbed(
                temperature,
                specific_humidity,
                vert_dim=hybrid_dim,
                ak=ak,
                bk=bk,
                ps=ps,
                **rh_kw,
            )
        # Mode 3: pressure-level DataArray
        elif pressure_dim is not None:
            if pressure_dim not in temperature.coords:
                raise ValueError(
                    f"pressure dimension {pressure_dim!r} has no coordinate values; pass pressure=..."
                )
            pint_ctx = merge_pint_context(
                pint_ctx, extract_pint_context(temperature.coords[pressure_dim])
            )
            p_1d = pressure_coord_in_pa(temperature.coords[pressure_dim], pressure_dim)
            out_values = _run_rh_slabbed(
                temperature,
                specific_humidity,
                vert_dim=pressure_dim,
                p_1d=p_1d,
                **rh_kw,
            )
        else:
            raise ValueError(
                "diagnose_relative_humidity requires either a hybrid dimension (with surface_pressure), "
                "a pressure coordinate ('pressure'/'plev'/'isobaricInhPa'), or explicit pressure=..."
            )

    assert out_values is not None
    if percent:
        out_values = out_values * np.asarray(100.0, dtype=out_dtype)

    out_da = _wrap_diagnostic_da(
        temperature,
        out_values,
        name="r",
        native_path="GPRH",
        attrs_updates={
            "units": "%" if percent else "1",
            "long_name": "relative humidity",
            "diagnostic": "relative_humidity",
            "rh_phase": "water_only" if water_only else "mixed_water_ice",
        },
        history_cmd="fullpos diagnose_relative_humidity",
        keep_attrs=keep_attrs,
        constants=tc,
    )
    return wrap_pint_output(out_da, pint_ctx, "%" if percent else "1")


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
        validate_hybrid_data_array(obj[name], chunks=chunks, variable_name=name)

    if source_vars:
        reference = obj[source_vars[0]]
    else:
        # Only derived variables (e.g. variables=["z", "r"]) requested:
        # prefer hybrid 't'/'temperature', else fall back to any hybrid variable in the Dataset.
        ref_candidate: xr.DataArray | None = None
        for cand_name in ("t", "T", "temperature", "ta"):
            if (
                cand_name in obj.data_vars
                and _find_hybrid_dim(obj[cand_name]) is not None
            ):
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
        validate_hybrid_data_array(
            ref_candidate, chunks=chunks, variable_name=str(ref_candidate.name or "")
        )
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
        for candidate in (
            "orography_geopotential",
            "surface_geopotential",
            "z",
            "fis",
            "phis",
            "PHIS",
            "geopotential",
            "orog",
        ):
            if candidate in ds.data_vars and _find_hybrid_dim(ds[candidate]) is None:
                orography_geopotential = ds[candidate]
                break
    if orography_geopotential is None:
        raise ValueError(
            "orography_geopotential is required to diagnose derived geopotential ('z'/'gh') via FULLPOS PPGEOP; "
            "pass orography_geopotential=... or include a 2-D surface 'z'/'orog' variable in the Dataset"
        )
    return _align_orography_field(
        reference, orography_geopotential, hybrid_dim=hybrid_dim
    )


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
            if (
                candidate in ds.data_vars
                and _find_hybrid_dim(ds[candidate]) is not None
            ):
                temperature = ds[candidate]
                break
    if temperature is None:
        raise ValueError(
            "temperature is required to diagnose derived 'z'/'gh'/'r'/'rh'; "
            "pass temperature=... or include hybrid variable 't' in the Dataset"
        )
    _validate_matching_field(
        temperature,
        reference,
        name="temperature",
        ref_label="the interpolated fields",
        chunks=chunks,
    )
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
                if cand.dims == reference.dims and shapes_equal(
                    cand.shape, reference.shape
                ):
                    specific_humidity = cand
                    break
    if specific_humidity is None:
        if required:
            raise ValueError(
                "specific_humidity is required to diagnose derived relative humidity ('r'/'rh'); "
                "pass specific_humidity=... or include hybrid variable 'q' in the Dataset"
            )
        return None
    _validate_matching_field(
        specific_humidity,
        reference,
        name="specific_humidity",
        ref_label="the interpolated fields",
        chunks=chunks,
    )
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
    extrap_config: PpExtrapConfigLike = None,
    lazy_spec: TargetPressureSpec | None = None,
    lazy_aux: Sequence[tuple[Any, bool]] = (),
) -> xr.DataArray:
    """Diagnose derived `z`/`gh` on arbitrary per-column target pressures via native `column_pressure_ppgeop`."""
    tc = coerce_constants(constants)
    extrap = coerce_pp_extrap_config(extrap_config)
    extrap_dict = None if extrap is None else extrap.to_dict()
    temperature, _ = convert_to_si(temperature, "temperature", name="temperature")
    orography_geopotential, _ = convert_to_si(
        orography_geopotential, "geopotential", name="orography_geopotential"
    )
    if specific_humidity is not None:
        specific_humidity, _ = convert_to_si(
            specific_humidity, "specific_humidity", name="specific_humidity"
        )
    out_dims = tuple(
        target_dim if dim == hybrid_dim else str(dim) for dim in temperature.dims
    )
    col_ppgeop = _native_vertical_fn("column_pressure_ppgeop")

    def _mono(t_b, q_b, ps_b, orog_b, sel):
        target_pressures = target_pressures_fn(sel, t_b, ps_b, q_b, orog_b)
        extrap_kw = {"extrap_config": extrap_dict} if extrap_dict is not None else {}
        return col_ppgeop(
            flatten_hybrid_columns(t_b, hybrid_dim),
            ak,
            bk,
            flatten_surface_columns(ps_b),
            flatten_surface_columns(orog_b),
            target_pressures,
            None if q_b is None else flatten_hybrid_columns(q_b, hybrid_dim),
            bool(height),
            constants=tc,
            **extrap_kw,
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
        extrap_config=extrap_dict,
        lazy_spec=lazy_spec,
        lazy_aux=lazy_aux,
        lazy_kernel_name="column_pressure_ppgeop",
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
        extrap_config=extrap,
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
