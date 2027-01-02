from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._units import convert_to_si
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..grids import GaussianGrid, _gaussian_latitudes_ecmwf_ro, parse_grid
from ..native import get_native_module
from ._hybrid import _find_hybrid_dim
from ._lazy_blocks import TargetPressureSpec
from ._level_order import hybrid_levels_reversed
from ._shape_utils import shapes_equal
from ._stream_dispatch import (
    TargetPressureCache,
    apply_column_pressure_scalar,
    apply_column_pressure_wind_pair,
    dispatch_request_dataset,
    flatten_hybrid_columns,
    flatten_surface_columns,
    is_streaming_dataarray,
    native_float_dtype,
    resolve_hybrid_target_geometry,
    resolve_leading_chunks_arg,
    slice_aligned,
    validate_hybrid_data_array,
    validate_hybrid_target_request,
    validate_same_coords,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
)

if TYPE_CHECKING:
    import xarray as xr

_EARTH_OMEGA = 7.2921150e-5


@dataclass(frozen=True, slots=True)
class PotentialVorticityRequest:
    """Validated PV-surface interpolation request for native FULLPOS."""

    levels: np.ndarray
    hybrid_dim: str
    ak: np.ndarray
    bk: np.ndarray
    surface_pressure: xr.DataArray
    potential_vorticity: xr.DataArray
    coriolis: xr.DataArray
    variables: tuple[str, ...] | None


def interpolate_to_potential_vorticity(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    potential_vorticity=None,
    coriolis=None,
    source_grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    specific_humidity=None,
    temperature=None,
    orography_geopotential=None,
    constants: ThermodynamicConstantsLike = None,
    keep_attrs: bool = True,
    auto_stream: bool | None = None,
):
    """Interpolate fields to iso-PV surfaces with native FULLPOS.

    This target uses the native FULLPOS ``PPLTP`` locator on either a provided
    full-level potential-vorticity field or a PV field diagnosed from
    ``u``/``v``/``t``/``q`` with native ECTRANS + FULLPOS ``GPRCP``/``GPPVO``.
    The requested variables are then interpolated with the same native
    ``PPQ``/``PPUV``/``PPT`` kernels used by the other vertical targets.
    Dataset inputs may also request derived POS variables ``"z"``/``"gh"``
    (via ``PPGEOP``) and ``"r"``/``"rh"`` (via ``GPRH`` + ``PPQ``).
    """
    tc = coerce_constants(constants)
    request = prepare_potential_vorticity_request(
        values,
        levels=levels,
        variables=variables,
        chunks=chunks,
        surface_pressure=surface_pressure,
        hybrid_coefficients=hybrid_coefficients,
        potential_vorticity=potential_vorticity,
        coriolis=coriolis,
        source_grid=source_grid,
        ntrunc=ntrunc,
        specific_humidity=specific_humidity,
        orography_geopotential=orography_geopotential,
        constants=tc,
        keep_attrs=keep_attrs,
        auto_stream=auto_stream,
    )
    if is_dataset(values):
        from .diagnostics import (
            _compute_derived_geopotential_column_target,
            _resolve_derived_humidity,
            _resolve_derived_orography,
            _resolve_derived_temperature,
        )

        selected = request.variables or tuple(str(k) for k in values.data_vars)

        def _derive_geopotential(name: str, cache: TargetPressureCache) -> xr.DataArray:
            temp = _resolve_derived_temperature(
                values,
                request.potential_vorticity,
                temperature=temperature,
                chunks=chunks,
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

            def _geop_tp(
                sel: dict[str, slice], _t: Any, ps_b: Any, _q: Any, _o: Any
            ) -> np.ndarray:
                return cache.get_or_compute(
                    sel,
                    lambda: _pv_target_pressures(
                        slice_aligned(request.potential_vorticity, sel),
                        request=request,
                        ps_block=ps_b,
                        coriolis_block=slice_aligned(request.coriolis, sel),
                    ),
                )

            lazy_spec, lazy_aux = _lazy_target_args(request)
            return _compute_derived_geopotential_column_target(
                temperature=temp,
                specific_humidity=hum,
                surface_pressure=request.surface_pressure,
                orography_geopotential=orog,
                ak=request.ak,
                bk=request.bk,
                hybrid_dim=request.hybrid_dim,
                target_dim="potential_vorticity",
                target_name="potential_vorticity",
                levels=request.levels,
                target_pressures_fn=_geop_tp,
                chunks=chunks,
                auto_stream=auto_stream,
                height=(name == "gh"),
                var_name=name,
                constants=tc,
                keep_attrs=keep_attrs,
                lazy_spec=lazy_spec,
                lazy_aux=lazy_aux,
                tp_cache=cache,
            )

        def _derive_rh_inputs() -> tuple[xr.DataArray, xr.DataArray]:
            temp = _resolve_derived_temperature(
                values,
                request.potential_vorticity,
                temperature=temperature,
                chunks=chunks,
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

        return dispatch_request_dataset(
            values,
            request=request,
            selected=selected,
            interpolate_data_array=_interpolate_data_array,
            interpolate_wind_pair=_interpolate_wind_pair,
            interpolate_rh=lambda rh_ml, cache: _apply_native_scalar_kernel(
                rh_ml,
                request=request,
                chunks=chunks,
                keep_attrs=keep_attrs,
                tp_cache=cache,
                native_constants=None,
                history_constants=tc,
                auto_stream=auto_stream,
                is_temp=False,
            ),
            derive_geopotential=_derive_geopotential,
            derive_rh_inputs=_derive_rh_inputs,
            history_line=_pv_history_line(request.levels),
            rh_native_path="GPRH + PPLTP + PPINIT/PPFLEV/PPQ",
            constants=tc,
            chunks=chunks,
            keep_attrs=keep_attrs,
            auto_stream=auto_stream,
            explicit_variables=(variables is not None),
            allow_surface_z_override=(orography_geopotential is not None),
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


def prepare_potential_vorticity_request(
    values,
    *,
    levels,
    variables=None,
    chunks: dict[str, int] | None = None,
    surface_pressure=None,
    hybrid_coefficients=None,
    potential_vorticity=None,
    coriolis=None,
    source_grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    specific_humidity=None,
    orography_geopotential=None,
    constants: ThermodynamicConstantsLike = None,
    keep_attrs: bool = True,
    auto_stream: bool | None = None,
) -> PotentialVorticityRequest:
    """Normalize an iso-PV request before native FULLPOS interpolation."""
    tc = coerce_constants(constants)
    normalized_levels = _normalize_pv_levels(levels)
    reference, selected = validate_hybrid_target_request(
        values,
        target_label="potential-vorticity",
        variables=variables,
        chunks=chunks,
        allow_derived=True,
        allow_surface_z_override=(orography_geopotential is not None),
    )
    hybrid_dim, ak, bk, ps = resolve_hybrid_target_geometry(
        values,
        reference,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
    )
    corio = _resolve_coriolis(
        reference, hybrid_dim=hybrid_dim, coriolis=coriolis, source_grid=source_grid
    )
    pv = _resolve_pv_field(
        values,
        reference,
        potential_vorticity=potential_vorticity,
        chunks=chunks,
        surface_pressure=ps,
        coriolis=corio,
        hybrid_coefficients=hybrid_coefficients,
        source_grid=source_grid,
        ntrunc=ntrunc,
        specific_humidity=specific_humidity,
        constants=tc,
        keep_attrs=keep_attrs,
        auto_stream=auto_stream,
    )
    return PotentialVorticityRequest(
        levels=normalized_levels,
        hybrid_dim=hybrid_dim,
        ak=ak,
        bk=bk,
        surface_pressure=ps,
        potential_vorticity=pv,
        coriolis=corio,
        variables=selected,
    )


def _pv_history_line(levels: np.ndarray) -> str:
    return f"fullpos vertical_interpolate target=potential_vorticity levels={','.join(f'{x:g}' for x in levels)}"


_PV_EXTRA_ATTRS = {"vertical_native_path": "PPLTP + PPINIT/PPFLEV/PPQ-PPUV-PPT"}


def _pv_target_pressures_for_sel(
    request: PotentialVorticityRequest,
    sel: dict[str, slice],
    ps_b: xr.DataArray,
    ps_f: np.ndarray,
) -> np.ndarray:
    return _pv_target_pressures(
        slice_aligned(request.potential_vorticity, sel),
        request=request,
        ps_block=ps_b,
        coriolis_block=slice_aligned(request.coriolis, sel),
        ps_flat=ps_f,
    )


def _resolve_pv_field(
    values,
    reference: xr.DataArray,
    *,
    potential_vorticity,
    chunks: dict[str, int] | None,
    surface_pressure: xr.DataArray,
    coriolis: xr.DataArray,
    hybrid_coefficients,
    source_grid: str | GaussianGrid | None,
    ntrunc: int | None,
    specific_humidity,
    constants: Any = None,
    keep_attrs: bool,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Resolve the PV field used by native FULLPOS iso-PV interpolation."""
    if potential_vorticity is None:
        if is_dataset(values):
            for name in ("potential_vorticity", "pv"):
                if name in values:
                    potential_vorticity = values[name]
                    break
        elif is_dataarray(values) and str(values.name or "").lower() in {
            "potential_vorticity",
            "pv",
        }:
            potential_vorticity = values
    if potential_vorticity is None:
        potential_vorticity = _diagnose_pv_from_dataset(
            values,
            reference=reference,
            surface_pressure=surface_pressure,
            coriolis=coriolis,
            chunks=chunks,
            hybrid_coefficients=hybrid_coefficients,
            source_grid=source_grid,
            ntrunc=ntrunc,
            specific_humidity=specific_humidity,
            constants=constants,
            keep_attrs=keep_attrs,
            auto_stream=auto_stream,
        )
    if potential_vorticity is None:
        raise ValueError(
            "potential_vorticity is required to locate iso-PV surfaces; pass potential_vorticity=... "
            "provide a Dataset containing a 'pv' or 'potential_vorticity' variable, or provide a Dataset "
            "with native diagnostic inputs 'u', 'v', 't'/'temperature', and 'q'/'specific_humidity'"
        )
    if not is_dataarray(potential_vorticity):
        raise TypeError("potential_vorticity must be an xarray.DataArray")
    validate_hybrid_data_array(
        potential_vorticity, chunks=chunks, variable_name="potential_vorticity"
    )
    if potential_vorticity.dims != reference.dims or not shapes_equal(
        potential_vorticity.shape, reference.shape
    ):
        raise ValueError(
            "potential_vorticity must have the same dimensions and shape as the interpolated fields"
        )
    validate_same_coords(reference, potential_vorticity)
    potential_vorticity, _ = convert_to_si(
        potential_vorticity,
        "potential_vorticity",
        name="potential_vorticity",
    )
    return potential_vorticity


def _diagnose_pv_from_dataset(
    values,
    *,
    reference: xr.DataArray,
    surface_pressure: xr.DataArray,
    coriolis: xr.DataArray,
    chunks: dict[str, int] | None,
    hybrid_coefficients,
    source_grid: str | GaussianGrid | None,
    ntrunc: int | None,
    specific_humidity,
    constants: Any = None,
    keep_attrs: bool,
    auto_stream: bool | None = None,
) -> xr.DataArray | None:
    """Diagnose PV from Dataset inputs when an explicit PV field is absent."""
    if not is_dataset(values):
        return None
    u = _find_dataset_field(
        values, ("u", "U", "ua", "eastward_wind", "u_component_of_wind")
    )
    v = _find_dataset_field(
        values, ("v", "V", "va", "northward_wind", "v_component_of_wind")
    )
    temperature = _find_dataset_field(
        values, ("t", "T", "ta", "temperature", "air_temperature")
    )
    humidity = (
        specific_humidity
        if specific_humidity is not None
        else _find_dataset_field(values, ("q", "Q", "hus", "specific_humidity"))
    )
    if u is None or v is None or temperature is None or humidity is None:
        return None
    for name, obj in {"u": u, "v": v, "temperature": temperature}.items():
        if obj.dims != reference.dims or not shapes_equal(obj.shape, reference.shape):
            raise ValueError(
                f"automatic PV diagnostic field {name!r} must match the interpolated field dimensions and shape"
            )
        validate_same_coords(reference, obj)
    if not is_dataarray(humidity):
        raise TypeError("specific_humidity must be an xarray.DataArray")
    if humidity.dims != reference.dims or not shapes_equal(
        humidity.shape, reference.shape
    ):
        raise ValueError(
            "automatic PV diagnostic field 'specific_humidity' must match the interpolated field dimensions and shape"
        )
    validate_same_coords(reference, humidity)
    temperature = _with_reference_attrs_for_diagnostic(temperature, reference)

    from .diagnostics import (
        _resolve_checked_hybrid_coefficients,
        diagnose_potential_vorticity,
    )

    vdim = _find_hybrid_dim(reference)
    pv_chunks = resolve_leading_chunks_arg(
        chunks, reference.dims, vdim=vdim, label="reference"
    )
    eff_hyb = hybrid_coefficients
    is_rev = False
    if vdim is not None:
        ak, bk = _resolve_checked_hybrid_coefficients(
            temperature, vdim, hybrid_coefficients=hybrid_coefficients
        )
        ps_probe = (
            None
            if is_streaming_dataarray(surface_pressure)
            else np.asarray(surface_pressure.values, dtype=np.float64)
        )
        is_rev = hybrid_levels_reversed(ak, bk, ps_probe)
        if is_rev:
            rev_sel = {vdim: slice(None, None, -1)}
            u = u.isel(rev_sel)
            v = v.isel(rev_sel)
            temperature = temperature.isel(rev_sel)
            humidity = humidity.isel(rev_sel)
            eff_hyb = (ak[::-1].copy(), bk[::-1].copy())
    diagnostic = diagnose_potential_vorticity(
        u=u,
        v=v,
        temperature=temperature,
        surface_pressure=surface_pressure,
        coriolis=coriolis,
        specific_humidity=humidity,
        source_grid=source_grid,
        ntrunc=ntrunc,
        chunks=pv_chunks,
        hybrid_coefficients=eff_hyb,
        constants=constants,
        keep_attrs=keep_attrs,
        auto_stream=auto_stream,
    )
    pv_da = diagnostic.potential_vorticity
    if is_rev and vdim is not None:
        pv_da = pv_da.isel({vdim: slice(None, None, -1)})
    return pv_da


def _with_reference_attrs_for_diagnostic(
    temperature: xr.DataArray, reference: xr.DataArray
) -> xr.DataArray:
    """Copy selected GRIB metadata onto a diagnostic field for native use."""
    missing = [
        name
        for name in (
            "GRIB_pv",
            "GRIB_gridType",
            "GRIB_N",
            "GRIB_numberOfPoints",
            "GRIB_pl",
        )
        if name in reference.attrs and name not in temperature.attrs
    ]
    if not missing:
        return temperature
    out = temperature.copy(deep=False)
    attrs = dict(temperature.attrs)
    for name in missing:
        attrs[name] = reference.attrs[name]
    out.attrs = attrs
    return out


def _find_dataset_field(ds: xr.Dataset, names: tuple[str, ...]) -> xr.DataArray | None:
    """Find a dataset variable by name, GRIB short name, or standard name."""
    normalized = {name.lower() for name in names}
    for name in names:
        if name in ds:
            return ds[name]
    for var_name, obj in ds.data_vars.items():
        candidates = {
            str(var_name).lower(),
            str(obj.name or "").lower(),
            str(obj.attrs.get("GRIB_shortName", "")).lower(),
            str(obj.attrs.get("standard_name", "")).lower(),
        }
        if candidates & normalized:
            return obj
    return None


def _resolve_coriolis(
    reference: xr.DataArray,
    *,
    hybrid_dim: str,
    coriolis,
    source_grid: str | GaussianGrid | None = None,
) -> xr.DataArray:
    """Resolve the Coriolis field required by native PV interpolation."""
    if coriolis is None:
        coriolis = _infer_coriolis_from_coords(reference)
        if coriolis is None and source_grid is not None:
            coriolis = _infer_coriolis_from_grid(
                reference, hybrid_dim=hybrid_dim, source_grid=source_grid
            )
        if coriolis is None:
            raise ValueError(
                "coriolis is required when it cannot be inferred from latitude coordinates; "
                "pass coriolis=..., source_grid=..., or provide lat/latitude coordinates"
            )
    if not is_dataarray(coriolis):
        raise TypeError("coriolis must be an xarray.DataArray")
    if hybrid_dim in coriolis.dims:
        raise ValueError("coriolis must not include the hybrid dimension")
    base = reference.isel({hybrid_dim: 0}, drop=True)
    if set(coriolis.dims) == set(base.dims):
        aligned = (
            coriolis if coriolis.dims == base.dims else coriolis.transpose(*base.dims)
        )
        if shapes_equal(aligned.shape, base.shape):
            validate_same_coords(base, aligned, label="reference and coriolis")
            return aligned
    try:
        aligned = coriolis.broadcast_like(base)
    except Exception as exc:
        raise ValueError(
            "coriolis dimensions must be broadcastable to the input horizontal grid"
        ) from exc
    return aligned


def _infer_coriolis_from_coords(reference: xr.DataArray) -> xr.DataArray | None:
    """Infer a Coriolis field from latitude coordinates when possible."""
    lat = None
    for name in ("latitude", "lat"):
        if name in reference.coords:
            lat = reference.coords[name]
            break
    if lat is None:
        return None
    xr = import_xarray()
    values = (
        2.0
        * _EARTH_OMEGA
        * np.sin(np.deg2rad(np.asarray(lat.values, dtype=np.float64)))
    )
    return xr.DataArray(values, dims=lat.dims, coords=lat.coords, name="coriolis")


def _infer_coriolis_from_grid(
    reference: xr.DataArray,
    *,
    hybrid_dim: str,
    source_grid: str | GaussianGrid,
) -> xr.DataArray | None:
    """Infer a Coriolis field from the declared Gaussian grid."""
    grid = (
        source_grid
        if isinstance(source_grid, GaussianGrid)
        else parse_grid(str(source_grid))
    )
    if not isinstance(grid, GaussianGrid):
        return None
    xr = import_xarray()
    lats = _gaussian_latitudes_ecmwf_ro(grid.nlat)
    base = reference.isel({hybrid_dim: 0}, drop=True)
    if grid.is_reduced:
        assert grid.pl is not None
        for dim in base.dims:
            if base.sizes[dim] == grid.size:
                lat_values = np.repeat(lats, np.asarray(grid.pl, dtype=np.int64))
                coords = {dim: base.coords[dim]} if dim in base.coords else None
                return xr.DataArray(
                    2.0 * _EARTH_OMEGA * np.sin(np.deg2rad(lat_values)),
                    dims=(dim,),
                    coords=coords,
                    name="coriolis",
                )
        return None
    lat_dim: str | None = None
    for candidate in ("latitude", "lat"):
        if candidate in base.dims and base.sizes[candidate] == grid.nlat:
            lat_dim = candidate
            break
    if lat_dim is None:
        for dim in base.dims:
            if base.sizes[dim] == grid.nlat:
                lat_dim = str(dim)
                break
    if lat_dim is None:
        return None
    coords = {lat_dim: base.coords[lat_dim]} if lat_dim in base.coords else None
    return xr.DataArray(
        2.0 * _EARTH_OMEGA * np.sin(np.deg2rad(lats)),
        dims=(lat_dim,),
        coords=coords,
        name="coriolis",
    )


def _normalize_pv_levels(levels) -> np.ndarray:
    """Normalize positive PV targets before native dispatch."""
    levels_si, _ = convert_to_si(levels, "potential_vorticity", name="levels")
    arr = np.asarray(levels_si, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(
            "potential-vorticity interpolation requires at least one target level"
        )
    if not np.isfinite(arr).all():
        raise ValueError("potential-vorticity levels must be finite")
    if np.any(arr <= 0.0):
        raise ValueError("potential-vorticity levels must be positive")
    return arr


def _interpolate_data_array(
    obj: xr.DataArray,
    *,
    request: PotentialVorticityRequest,
    chunks: dict[str, int] | None,
    variable_name: str,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    """Dispatch a scalar field to the native iso-PV pressure kernel."""
    is_temp = str(variable_name or "").lower() in {"t", "temperature", "ta"}
    return _apply_native_scalar_kernel(
        obj,
        request=request,
        chunks=chunks,
        keep_attrs=keep_attrs,
        variable_name=variable_name,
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
    request: PotentialVorticityRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    tp_cache: TargetPressureCache | None = None,
    constants: Any = None,
    auto_stream: bool | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Dispatch a wind pair to the native iso-PV PPUV kernel."""
    return apply_column_pressure_wind_pair(
        u,
        v,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="potential_vorticity",
        levels=request.levels,
        target_pressures_fn=lambda sel, ps_b, ps_f: _pv_target_pressures_for_sel(
            request, sel, ps_b, ps_f
        ),
        get_native=get_native_module,
        chunks=chunks,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=constants,
        auto_stream=auto_stream,
        extra_arrays=(request.potential_vorticity,),
        operator_name="pv_ppuv",
        extra_attrs=_PV_EXTRA_ATTRS,
        history_line=_pv_history_line(request.levels),
        lazy_spec=(_lazy := _lazy_target_args(request))[0],
        lazy_aux=_lazy[1],
    )


def _lazy_target_args(
    request: PotentialVorticityRequest,
) -> tuple[TargetPressureSpec, tuple[tuple[Any, bool], ...]]:
    """Build the lazy ``TargetPressureSpec`` and auxiliary tuple for iso-PV targets."""
    return (
        TargetPressureSpec(
            kind="potential_vorticity",
            levels=request.levels,
        ),
        (
            (request.potential_vorticity, True),
            (request.coriolis, False),
        ),
    )


def _apply_native_scalar_kernel(
    obj: xr.DataArray,
    *,
    request: PotentialVorticityRequest,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    kernel: Any = None,
    variable_name: str = "",
    tp_cache: TargetPressureCache | None = None,
    native_constants: Any = None,
    history_constants: Any = None,
    auto_stream: bool | None = None,
    is_temp: bool | None = None,
) -> xr.DataArray:
    """Apply a native scalar iso-PV kernel block-by-block or via vertical streaming."""
    lazy_spec, lazy_aux = _lazy_target_args(request)
    return apply_column_pressure_scalar(
        obj,
        hybrid_dim=request.hybrid_dim,
        ak=request.ak,
        bk=request.bk,
        surface_pressure=request.surface_pressure,
        target_dim="potential_vorticity",
        levels=request.levels,
        target_pressures_fn=lambda sel, ps_b, ps_f: _pv_target_pressures_for_sel(
            request, sel, ps_b, ps_f
        ),
        get_native=get_native_module,
        chunks=chunks,
        variable_name=variable_name,
        keep_attrs=keep_attrs,
        tp_cache=tp_cache,
        constants=native_constants,
        history_constants=history_constants
        if history_constants is not None
        else native_constants,
        auto_stream=auto_stream,
        is_temp=is_temp,
        extra_arrays=(request.potential_vorticity,),
        operator_prefix="pv",
        extra_attrs=_PV_EXTRA_ATTRS,
        history_line=_pv_history_line(request.levels),
        kernel=kernel,
        lazy_spec=lazy_spec,
        lazy_aux=lazy_aux,
    )


def _pv_target_pressures(
    pv: xr.DataArray,
    *,
    request: PotentialVorticityRequest,
    ps_block: xr.DataArray,
    coriolis_block: xr.DataArray,
    ps_flat: np.ndarray | None = None,
) -> np.ndarray:
    """Compute native target pressures for iso-PV surfaces."""
    return get_native_module().potential_vorticity_pressures(
        flatten_hybrid_columns(pv, request.hybrid_dim, dtype=native_float_dtype(pv)),
        request.ak,
        request.bk,
        ps_flat if ps_flat is not None else flatten_surface_columns(ps_block),
        flatten_surface_columns(coriolis_block),
        request.levels,
    )
