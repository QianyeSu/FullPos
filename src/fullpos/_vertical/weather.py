"""OpenIFS weather diagnostics: freezing level (``FPZ0``), 10 m wind gust (``FPGUST``),
precipitation type (``PTYPE`` / WMO 4.201), and cloud base / ceiling height.

All numerical kernels execute in the standalone Pure-Rust ``fullpos-vertical``
engine via zero-copy strided NumPy borrows, native ``float32``/``float64``,
GIL release, and 256-column cache-resident Rayon parallelism.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import append_history
from ..native import add_native_runtime_dir
from .config import PtypeThresholds, coerce_ptype_thresholds
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
    gravity_for_constants,
)

_RG = 9.80665
_NATIVE_WEATHER_CACHE: dict[str, Any] = {}

_HEIGHT_DIM_CANDIDATES: tuple[str, ...] = (
    "height",
    "altitude",
    "z",
    "level",
    "lev",
)
_PRESSURE_DIM_CANDIDATES: tuple[str, ...] = (
    "pressure",
    "plev",
    "isobaricInhPa",
    "isobaricInPa",
)
_HYBRID_DIM_CANDIDATES: tuple[str, ...] = (
    "hybrid",
    "model_level",
    "lev",
    "level",
    "eta",
)


def _native_fn(name: str) -> Any:
    fn = _NATIVE_WEATHER_CACHE.get(name)
    if fn is not None:
        return fn
    add_native_runtime_dir()
    from fullpos import _vertical_native

    fn = getattr(_vertical_native, name, None)
    if fn is None:
        from fullpos import _fullpos_rs

        fn = getattr(_fullpos_rs, name)
    _NATIVE_WEATHER_CACHE[name] = fn
    return fn


def _resolve_numpy_axis(arr: np.ndarray, axis: int | None, nlev_hint: int | None = None) -> int:
    if axis is not None:
        return int(axis)
    if arr.ndim == 1:
        return 0
    if nlev_hint is not None:
        if arr.shape[-1] == nlev_hint:
            return -1
        if arr.shape[0] == nlev_hint:
            return 0
        if arr.ndim >= 3 and arr.shape[1] == nlev_hint:
            return 1
    return -1


def _as_np_or_none(val: Any) -> np.ndarray | None:
    if val is None:
        return None
    if is_dataarray(val):
        return np.asarray(val.values)
    return np.asarray(val)


def _detect_vertical_dim(da: Any, dim: str | None) -> str:
    if dim is not None:
        if dim not in da.dims:
            raise ValueError(f"vertical dimension {dim!r} not found in {da.dims}")
        return dim
    for candidate in (
        *_HYBRID_DIM_CANDIDATES,
        *_PRESSURE_DIM_CANDIDATES,
        *_HEIGHT_DIM_CANDIDATES,
    ):
        if candidate in da.dims:
            return candidate
    if da.ndim == 1:
        return str(da.dims[0])
    raise ValueError(
        f"could not infer vertical dimension from dims {da.dims}; pass dim=..."
    )


def _collapse_surface_coords(
    template: Any,
    vert_dim: str,
) -> tuple[tuple[str, ...], dict[str, Any], dict[str, Any]]:
    """Build surface `(dims, coords, grid_mapping_vars)` after collapsing `vert_dim`."""
    surf_dims = tuple(d for d in template.dims if d != vert_dim)
    surf_set = set(surf_dims)
    coords: dict[str, Any] = {}
    for name, coord in template.coords.items():
        if vert_dim in coord.dims:
            continue
        if all(d in surf_set for d in coord.dims):
            coords[name] = (tuple(coord.dims), coord.values, dict(coord.attrs))
    return surf_dims, coords, _grid_mapping_attr(template)


def _grid_mapping_attr(template: Any) -> dict[str, Any]:
    gm = template.attrs.get("grid_mapping")
    return {"grid_mapping": gm} if isinstance(gm, str) else {}


def _preserve_ds_grid_mapping(ds: Any, out_vars: dict[str, Any], gm_names: set[str]) -> None:
    for gm in gm_names:
        if gm in ds.data_vars and gm not in out_vars and ds[gm].ndim == 0:
            out_vars[gm] = ds[gm].copy(deep=False)


def _pick_var(ds: Any, explicit: Any, candidates: tuple[str, ...], *, require_dim: str | None = None) -> Any:
    if explicit is not None:
        if isinstance(explicit, str):
            if explicit in ds.data_vars:
                return ds[explicit]
            if explicit in ds.coords:
                return ds.coords[explicit]
            raise ValueError(f"variable {explicit!r} not found in Dataset")
        return explicit
    for name in candidates:
        if name in ds.data_vars:
            da = ds[name]
            if require_dim is None or require_dim in da.dims:
                return da
    return None


def _resolve_surface_z_sfc(
    *,
    z_sfc: Any,
    orography_geopotential: Any,
    ds: Any = None,
    vert_dim: str | None = None,
    g_val: float = _RG,
) -> np.ndarray | None:
    if z_sfc is not None and orography_geopotential is not None:
        raise ValueError("pass either z_sfc (m) or orography_geopotential (m2 s-2), not both")
    if z_sfc is not None:
        return _as_np_or_none(
            ds[z_sfc] if (ds is not None and isinstance(z_sfc, str)) else z_sfc
        )
    if orography_geopotential is not None:
        arr = _as_np_or_none(
            ds[orography_geopotential]
            if (ds is not None and isinstance(orography_geopotential, str))
            else orography_geopotential
        )
        assert arr is not None
        return arr / g_val
    if ds is not None:
        for name in ("z_sfc", "orog", "surface_altitude", "hgt_sfc"):
            if name in ds.data_vars and (vert_dim is None or vert_dim not in ds[name].dims):
                return np.asarray(ds[name].values)
        if "z" in ds.data_vars and (vert_dim is None or vert_dim not in ds["z"].dims):
            return np.asarray(ds["z"].values) / g_val
    return None


def _pressure_to_pa_array(p_da: Any) -> np.ndarray:
    vals = np.asarray(p_da.values)
    units = str(p_da.attrs.get("units", "")).strip().lower()
    if units in {"hpa", "mb", "mbar", "millibar", "millibars"}:
        return vals * np.asarray(100.0, dtype=vals.dtype if vals.dtype == np.float32 else np.float64)
    return vals


def _resolve_xr_hybrid(
    template: Any,
    vert_dim: str,
    *,
    hybrid_coefficients: Any,
    surface_pressure: Any,
    ds: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from .pressure import (
        _normalize_surface_pressure,
        _resolve_hybrid_coefficients,
        _select_hybrid_coefficients_for_levels,
    )

    if hybrid_coefficients is None and ds is not None and "hyai" in ds and "hybi" in ds:
        hybrid_coefficients = ds
    ak, bk = _resolve_hybrid_coefficients(template, hybrid_coefficients=hybrid_coefficients)
    ak, bk = _select_hybrid_coefficients_for_levels(
        template,
        hybrid_dim=vert_dim,
        ak=ak,
        bk=bk,
        expected_half_levels=template.sizes[vert_dim] + 1,
    )
    sp_obj = surface_pressure
    if sp_obj is None and ds is not None:
        sp_obj = _pick_var(ds, None, ("sp", "surface_pressure", "ps", "lnsp"))
    if sp_obj is None:
        raise ValueError("surface_pressure is required for hybrid model-level diagnostics")
    if is_dataarray(sp_obj):
        sp_obj = _normalize_surface_pressure(sp_obj)
        expected_dims = tuple(d for d in template.dims if d != vert_dim)
        if tuple(sp_obj.dims) != expected_dims and set(sp_obj.dims) == set(expected_dims):
            sp_obj = sp_obj.transpose(*expected_dims)
        sp_arr = np.asarray(sp_obj.values)
    else:
        sp_arr = np.asarray(sp_obj)
    return ak, bk, sp_arr


def _align_xr_field(
    val: Any,
    template_dims: tuple[str, ...],
    vert_dim: str | None = None,
) -> np.ndarray | None:
    if val is None:
        return None
    if is_dataarray(val):
        if tuple(val.dims) == template_dims:
            return np.asarray(val.values)
        if set(val.dims) == set(template_dims):
            return np.asarray(val.transpose(*template_dims).values)
        if vert_dim is not None:
            surf_dims = tuple(d for d in template_dims if d != vert_dim)
            if tuple(val.dims) == surf_dims:
                return np.asarray(val.values)
            if set(val.dims) == set(surf_dims):
                return np.asarray(val.transpose(*surf_dims).values)
        return np.asarray(val.values)
    return np.asarray(val)


# ===========================================================================
# 1. OpenIFS `FPZ0` — 0°C Isotherm / Freezing Level
# ===========================================================================


def diagnose_freezing_level(
    temperature: Any,
    *,
    pressure: Any = None,
    geopotential_height: Any = None,
    specific_humidity: Any = None,
    ak: Any = None,
    bk: Any = None,
    surface_pressure: Any = None,
    hybrid_coefficients: Any = None,
    z_sfc: Any = None,
    orography_geopotential: Any = None,
    target_temp: float = 273.15,
    crossing_mode: str = "highest",
    subfreezing_mode: str = "nan",
    axis: int | None = None,
    dim: str | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
) -> Any:
    """Diagnose 0°C isotherm / freezing level height and pressure (OpenIFS ``FPZ0``).

    Supports both hybrid model levels (``ak``, ``bk``, ``surface_pressure`` or
    ``hybrid_coefficients``) and pressure levels (``pressure`` + optional
    ``geopotential_height``) for NumPy arrays and ``xarray.DataArray`` /
    ``xarray.Dataset`` inputs.

    Parameters
    ----------
    temperature : ndarray, xarray.DataArray, or xarray.Dataset
        Air temperature [K].
    target_temp : float, default 273.15
        Target isotherm temperature [K] (default 0°C = 273.15 K).
    crossing_mode : {"highest", "lowest", "surface_zero"}, default "highest"
        Handling of multiple inversions / crossings.
    subfreezing_mode : {"nan", "surface"}, default "nan"
        Value returned when the entire column is colder than ``target_temp``.

    Returns
    -------
    dict[str, ndarray] or xarray.Dataset
        Contains ``"height"`` [m MSL], ``"height_above_orography"`` [m AGL],
        and ``"pressure"`` [Pa].
    """
    tc = coerce_constants(constants)
    g_val = gravity_for_constants(tc)
    fn = _native_fn("diagnose_freezing_level")

    if is_dataset(temperature):
        xr = import_xarray()
        ds = temperature
        t_da = _pick_var(ds, None, ("t", "temperature", "temp", "ta"))
        if t_da is None:
            raise ValueError("Dataset must contain temperature variable ('t' or 'temperature')")
        vdim = _detect_vertical_dim(t_da, dim)
        q_da = _pick_var(ds, specific_humidity, ("q", "specific_humidity", "hus"), require_dim=vdim)
        gh_da = _pick_var(ds, geopotential_height, ("gh", "height", "geopotential_height"), require_dim=vdim)
        if gh_da is None and "z" in ds.data_vars and vdim in ds["z"].dims:
            gh_da = ds["z"] / g_val
        zs_arr = _resolve_surface_z_sfc(
            z_sfc=z_sfc,
            orography_geopotential=orography_geopotential,
            ds=ds,
            vert_dim=vdim,
            g_val=g_val,
        )
        return _freezing_level_xarray(
            t_da,
            vdim=vdim,
            pressure=pressure,
            geopotential_height=gh_da,
            specific_humidity=q_da,
            ak=ak,
            bk=bk,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            zs_arr=zs_arr,
            target_temp=target_temp,
            crossing_mode=crossing_mode,
            subfreezing_mode=subfreezing_mode,
            keep_attrs=keep_attrs,
            ds=ds,
            fn=fn,
            xr=xr,
            constants=tc,
        )

    if is_dataarray(temperature):
        xr = import_xarray()
        vdim = _detect_vertical_dim(temperature, dim)
        zs_arr = _resolve_surface_z_sfc(
            z_sfc=z_sfc,
            orography_geopotential=orography_geopotential,
            g_val=g_val,
        )
        return _freezing_level_xarray(
            temperature,
            vdim=vdim,
            pressure=pressure,
            geopotential_height=geopotential_height,
            specific_humidity=specific_humidity,
            ak=ak,
            bk=bk,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            zs_arr=zs_arr,
            target_temp=target_temp,
            crossing_mode=crossing_mode,
            subfreezing_mode=subfreezing_mode,
            keep_attrs=keep_attrs,
            ds=None,
            fn=fn,
            xr=xr,
            constants=tc,
        )

    t_arr = np.asarray(temperature)
    if hybrid_coefficients is not None and (ak is None or bk is None):
        from .pressure import _coefficients_from_source

        ak, bk = _coefficients_from_source(hybrid_coefficients)
    ak_np = _as_np_or_none(ak)
    bk_np = _as_np_or_none(bk)
    p_np = _as_np_or_none(pressure)
    nlev_hint = (
        int(ak_np.size - 1)
        if ak_np is not None
        else (int(p_np.size) if (p_np is not None and p_np.ndim == 1) else None)
    )
    ax = _resolve_numpy_axis(t_arr, axis, nlev_hint)
    zs_arr = _resolve_surface_z_sfc(
        z_sfc=z_sfc,
        orography_geopotential=orography_geopotential,
        g_val=g_val,
    )
    h, h_agl, p = fn(
        t_arr,
        pressure=p_np,
        geopotential_height=_as_np_or_none(geopotential_height),
        specific_humidity=_as_np_or_none(specific_humidity),
        ak=ak_np,
        bk=bk_np,
        surface_pressure=_as_np_or_none(surface_pressure),
        z_sfc=zs_arr,
        axis=ax,
        target_temp=float(target_temp),
        crossing_mode=str(crossing_mode),
        subfreezing_mode=str(subfreezing_mode),
        constants=tc,
    )
    return {
        "height": h,
        "height_above_orography": h_agl,
        "pressure": p,
    }


def _freezing_level_xarray(
    t_da: Any,
    *,
    vdim: str,
    pressure: Any,
    geopotential_height: Any,
    specific_humidity: Any,
    ak: Any,
    bk: Any,
    surface_pressure: Any,
    hybrid_coefficients: Any,
    zs_arr: np.ndarray | None,
    target_temp: float,
    crossing_mode: str,
    subfreezing_mode: str,
    keep_attrs: bool,
    ds: Any,
    fn: Any,
    xr: Any,
    constants: Any = None,
) -> Any:
    t_dims = tuple(t_da.dims)
    ax = t_dims.index(vdim)
    t_arr = np.asarray(t_da.values)
    q_arr = _align_xr_field(specific_humidity, t_dims, vdim)
    gh_arr = _align_xr_field(geopotential_height, t_dims, vdim)

    ak_np: np.ndarray | None
    bk_np: np.ndarray | None
    sp_arr: np.ndarray | None
    p_arr: np.ndarray | None
    if ak is not None and bk is not None and surface_pressure is not None:
        ak_np = np.asarray(ak, dtype=np.float64)
        bk_np = np.asarray(bk, dtype=np.float64)
        sp_arr = _align_xr_field(surface_pressure, t_dims, vdim)
        p_arr = None
    elif pressure is not None:
        p_arr = _pressure_to_pa_array(pressure) if is_dataarray(pressure) else np.asarray(pressure)
        ak_np = bk_np = sp_arr = None
    elif vdim in _PRESSURE_DIM_CANDIDATES or (
        vdim in t_da.coords
        and str(t_da.coords[vdim].attrs.get("units", "")).strip().lower() in {"pa", "hpa", "mb"}
    ):
        p_arr = _pressure_to_pa_array(t_da.coords[vdim])
        ak_np = bk_np = sp_arr = None
    else:
        ak_np, bk_np, sp_arr = _resolve_xr_hybrid(
            t_da,
            vdim,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds=ds,
        )
        p_arr = None

    h, h_agl, p = fn(
        t_arr,
        pressure=p_arr,
        geopotential_height=gh_arr,
        specific_humidity=q_arr,
        ak=ak_np,
        bk=bk_np,
        surface_pressure=sp_arr,
        z_sfc=zs_arr,
        axis=ax,
        target_temp=float(target_temp),
        crossing_mode=str(crossing_mode),
        subfreezing_mode=str(subfreezing_mode),
        constants=constants,
    )

    surf_dims, coords, gm_attr = _collapse_surface_coords(t_da, vdim)
    base_gm = gm_attr if keep_attrs else {}
    out_vars: dict[str, Any] = {
        "height": xr.DataArray(
            h,
            dims=surf_dims,
            coords=coords,
            attrs={
                "standard_name": "freezing_level_altitude",
                "long_name": "0 degC isotherm height above sea level",
                "units": "m",
                "vertical_native_path": "FPZ0",
                **base_gm,
            },
        ),
        "height_above_orography": xr.DataArray(
            h_agl,
            dims=surf_dims,
            coords=coords,
            attrs={
                "long_name": "0 degC isotherm height above orography",
                "units": "m",
                "vertical_native_path": "FPZ0",
                **base_gm,
            },
        ),
        "pressure": xr.DataArray(
            p,
            dims=surf_dims,
            coords=coords,
            attrs={
                "standard_name": "air_pressure_at_freezing_level",
                "long_name": "0 degC isotherm pressure",
                "units": "Pa",
                "vertical_native_path": "FPZ0",
                **base_gm,
            },
        ),
    }
    if keep_attrs and ds is not None and "grid_mapping" in gm_attr:
        _preserve_ds_grid_mapping(ds, out_vars, {gm_attr["grid_mapping"]})

    attrs = dict(ds.attrs if ds is not None else t_da.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "FPZ0"
    attrs["target_temp_k"] = float(target_temp)
    attrs["crossing_mode"] = str(crossing_mode)
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_freezing_level target_temp={target_temp:g} mode={crossing_mode}",
                constants,
            ),
        )
    return xr.Dataset(out_vars, coords=coords, attrs=attrs)


# ===========================================================================
# 2. OpenIFS `FPGUST` / `FG10` — 10 m Wind Gust
# ===========================================================================


def diagnose_wind_gust(
    u10: Any,
    v10: Any = None,
    *,
    u_star: Any = None,
    roughness_length: Any = None,
    obukhov_length: Any = None,
    t2m: Any = None,
    t_skin: Any = None,
    u850: Any = None,
    v850: Any = None,
    u950: Any = None,
    v950: Any = None,
    convective_precip: Any = None,
    c_ugn: float = 7.71,
    c_conv: float = 0.6,
    pbl_height: float = 1000.0,
    default_roughness: float = 0.03,
    conv_precip_threshold: float = 0.0,
    conv_precip_scale: float = 0.0,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    von_karman: float = 0.4,
) -> Any:
    """Diagnose 10 m wind gust [m s-1] via ECMWF IFS Cy49r1 / OpenIFS ``FPGUST`` (``FG10``).

    Combines 10 m sustained wind speed, turbulent friction-velocity scaling
    (Panofsky et al. 1977), boundary-layer stability (Monin–Obukhov length ``L``
    or ``t2m``/``t_skin`` thermal proxy), and optional Bechtold & Bidlot (2009)
    deep-convective downdraft wind-shear boost ``max(0, |u850| - |u950|)``.
    Strictly enforces ``gust >= |u10|``.
    """
    tc = coerce_constants(constants)
    fn = _native_fn("diagnose_wind_gust")

    template = None
    if is_dataset(u10):
        ds = u10
        u10_da = _pick_var(ds, None, ("u10", "10u", "u_10m", "wind_10", "uas"))
        if u10_da is None:
            raise ValueError("Dataset must contain 'u10' (or '10u'/'uas')")
        template = u10_da
        v10_da = _pick_var(ds, v10, ("v10", "10v", "v_10m", "vas"))
        ust_da = _pick_var(ds, u_star, ("u_star", "ustar", "zust"))
        z0_da = _pick_var(ds, roughness_length, ("roughness_length", "z0", "z0m", "fsr"))
        ob_da = _pick_var(ds, obukhov_length, ("obukhov_length", "L"))
        t2_da = _pick_var(ds, t2m, ("t2m", "2t", "tas"))
        ts_da = _pick_var(ds, t_skin, ("t_skin", "skt", "ts"))
        u8_da = _pick_var(ds, u850, ("u850",))
        v8_da = _pick_var(ds, v850, ("v850",))
        u9_da = _pick_var(ds, u950, ("u950",))
        v9_da = _pick_var(ds, v950, ("v950",))
        cp_da = _pick_var(ds, convective_precip, ("convective_precip", "cp", "crr"))
        u10_in, v10_in, ust_in, z0_in, ob_in, t2_in, ts_in, u8_in, v8_in, u9_in, v9_in, cp_in = (
            u10_da,
            v10_da,
            ust_da,
            z0_da,
            ob_da,
            t2_da,
            ts_da,
            u8_da,
            v8_da,
            u9_da,
            v9_da,
            cp_da,
        )
    else:
        if is_dataarray(u10):
            template = u10
        u10_in, v10_in, ust_in, z0_in, ob_in, t2_in, ts_in, u8_in, v8_in, u9_in, v9_in, cp_in = (
            u10,
            v10,
            u_star,
            roughness_length,
            obukhov_length,
            t2m,
            t_skin,
            u850,
            v850,
            u950,
            v950,
            convective_precip,
        )

    out = fn(
        _as_np_or_none(u10_in),
        _as_np_or_none(v10_in),
        u_star=_as_np_or_none(ust_in),
        roughness_length=_as_np_or_none(z0_in),
        obukhov_length=_as_np_or_none(ob_in),
        t2m=_as_np_or_none(t2_in),
        t_skin=_as_np_or_none(ts_in),
        u850=_as_np_or_none(u8_in),
        v850=_as_np_or_none(v8_in),
        u950=_as_np_or_none(u9_in),
        v950=_as_np_or_none(v9_in),
        convective_precip=_as_np_or_none(cp_in),
        c_ugn=float(c_ugn),
        c_conv=float(c_conv),
        pbl_height=float(pbl_height),
        default_roughness=float(default_roughness),
        conv_precip_threshold=float(conv_precip_threshold),
        conv_precip_scale=float(conv_precip_scale),
        constants=tc,
        von_karman=float(von_karman),
    )

    if template is None:
        return out

    xr = import_xarray()
    attrs = dict(template.attrs) if keep_attrs else {}
    for stale in ("standard_name", "long_name", "units"):
        attrs.pop(stale, None)
    attrs["standard_name"] = "wind_speed_of_gust"
    attrs["long_name"] = "10 metre wind gust"
    attrs["units"] = "m s-1"
    attrs["vertical_native_path"] = "FPGUST"
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_wind_gust c_ugn={c_ugn:g} c_conv={c_conv:g}",
                tc,
            ),
        )
    coords = {
        k: (tuple(c.dims), c.values, dict(c.attrs)) for k, c in template.coords.items()
    }
    return xr.DataArray(out, dims=template.dims, coords=coords, attrs=attrs, name="fg10")


# ===========================================================================
# 3. OpenIFS `PTYPE` (WMO 4.201) — Precipitation Type
# ===========================================================================


def diagnose_precipitation_type(
    temperature: Any,
    *,
    pressure: Any = None,
    specific_humidity: Any = None,
    ak: Any = None,
    bk: Any = None,
    surface_pressure: Any = None,
    hybrid_coefficients: Any = None,
    t_sfc: Any = None,
    precip: Any = None,
    use_wet_bulb: bool = True,
    precip_threshold: float = 0.0,
    axis: int | None = None,
    dim: str | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    thresholds: PtypeThresholds | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose precipitation type (OpenIFS ``PTYPE`` / WMO Code-Table 4.201).

    Returns integer WMO 4.201 codes:
    - ``0``: dry / no precipitation (when ``precip <= precip_threshold``)
    - ``1``: rain
    - ``3``: freezing rain
    - ``5``: snow
    - ``6``: wet snow
    - ``7``: mixture of rain and snow (sleet)
    - ``8``: ice pellets
    """
    tc = coerce_constants(constants)
    if thresholds is None:
        thresh_dict = None
    else:
        thresh_obj = coerce_ptype_thresholds(thresholds)
        thresh_dict = None if thresh_obj is None else thresh_obj.to_dict()
    fn = _native_fn("diagnose_precipitation_type")

    if is_dataset(temperature):
        xr = import_xarray()
        ds = temperature
        t_da = _pick_var(ds, None, ("t", "temperature", "temp", "ta"))
        if t_da is None:
            raise ValueError("Dataset must contain temperature variable ('t' or 'temperature')")
        vdim = _detect_vertical_dim(t_da, dim)
        q_da = _pick_var(ds, specific_humidity, ("q", "specific_humidity", "hus"), require_dim=vdim)
        ts_da = _pick_var(ds, t_sfc, ("t2m", "2t", "t_sfc", "skt", "ts"))
        pr_da = _pick_var(ds, precip, ("tp", "precip", "pr"))
        return _ptype_xarray(
            t_da,
            vdim=vdim,
            pressure=pressure,
            specific_humidity=q_da,
            ak=ak,
            bk=bk,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            t_sfc=ts_da,
            precip=pr_da,
            use_wet_bulb=use_wet_bulb,
            precip_threshold=precip_threshold,
            keep_attrs=keep_attrs,
            ds=ds,
            fn=fn,
            xr=xr,
            constants=tc,
            thresholds=thresh_dict,
        )

    if is_dataarray(temperature):
        xr = import_xarray()
        vdim = _detect_vertical_dim(temperature, dim)
        return _ptype_xarray(
            temperature,
            vdim=vdim,
            pressure=pressure,
            specific_humidity=specific_humidity,
            ak=ak,
            bk=bk,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            t_sfc=t_sfc,
            precip=precip,
            use_wet_bulb=use_wet_bulb,
            precip_threshold=precip_threshold,
            keep_attrs=keep_attrs,
            ds=None,
            fn=fn,
            xr=xr,
            constants=tc,
            thresholds=thresh_dict,
        )

    t_arr = np.asarray(temperature)
    if hybrid_coefficients is not None and (ak is None or bk is None):
        from .pressure import _coefficients_from_source

        ak, bk = _coefficients_from_source(hybrid_coefficients)
    ak_np = _as_np_or_none(ak)
    bk_np = _as_np_or_none(bk)
    p_np = _as_np_or_none(pressure)
    nlev_hint = (
        int(ak_np.size - 1)
        if ak_np is not None
        else (int(p_np.size) if (p_np is not None and p_np.ndim == 1) else None)
    )
    ax = _resolve_numpy_axis(t_arr, axis, nlev_hint)
    return fn(
        t_arr,
        pressure=p_np,
        specific_humidity=_as_np_or_none(specific_humidity),
        ak=ak_np,
        bk=bk_np,
        surface_pressure=_as_np_or_none(surface_pressure),
        t_sfc=_as_np_or_none(t_sfc),
        precip=_as_np_or_none(precip),
        axis=ax,
        use_wet_bulb=bool(use_wet_bulb),
        precip_threshold=float(precip_threshold),
        constants=tc,
        thresholds=thresh_dict,
    )


def _ptype_xarray(
    t_da: Any,
    *,
    vdim: str,
    pressure: Any,
    specific_humidity: Any,
    ak: Any,
    bk: Any,
    surface_pressure: Any,
    hybrid_coefficients: Any,
    t_sfc: Any,
    precip: Any,
    use_wet_bulb: bool,
    precip_threshold: float,
    keep_attrs: bool,
    ds: Any,
    fn: Any,
    xr: Any,
    constants: Any = None,
    thresholds: dict[str, float] | None = None,
) -> Any:
    t_dims = tuple(t_da.dims)
    ax = t_dims.index(vdim)
    t_arr = np.asarray(t_da.values)
    q_arr = _align_xr_field(specific_humidity, t_dims, vdim)
    ts_arr = _align_xr_field(t_sfc, t_dims, vdim)
    pr_arr = _align_xr_field(precip, t_dims, vdim)

    ak_np: np.ndarray | None
    bk_np: np.ndarray | None
    sp_arr: np.ndarray | None
    p_arr: np.ndarray | None
    if ak is not None and bk is not None and surface_pressure is not None:
        ak_np = np.asarray(ak, dtype=np.float64)
        bk_np = np.asarray(bk, dtype=np.float64)
        sp_arr = _align_xr_field(surface_pressure, t_dims, vdim)
        p_arr = None
    elif pressure is not None:
        p_arr = _pressure_to_pa_array(pressure) if is_dataarray(pressure) else np.asarray(pressure)
        ak_np = bk_np = sp_arr = None
    elif vdim in _PRESSURE_DIM_CANDIDATES or (
        vdim in t_da.coords
        and str(t_da.coords[vdim].attrs.get("units", "")).strip().lower() in {"pa", "hpa", "mb"}
    ):
        p_arr = _pressure_to_pa_array(t_da.coords[vdim])
        ak_np = bk_np = sp_arr = None
    else:
        ak_np, bk_np, sp_arr = _resolve_xr_hybrid(
            t_da,
            vdim,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds=ds,
        )
        p_arr = None

    out = fn(
        t_arr,
        pressure=p_arr,
        specific_humidity=q_arr,
        ak=ak_np,
        bk=bk_np,
        surface_pressure=sp_arr,
        t_sfc=ts_arr,
        precip=pr_arr,
        axis=ax,
        use_wet_bulb=bool(use_wet_bulb),
        precip_threshold=float(precip_threshold),
        constants=constants,
        thresholds=thresholds,
    )

    surf_dims, coords, gm_attr = _collapse_surface_coords(t_da, vdim)
    attrs = dict(t_da.attrs) if keep_attrs else {}
    for stale in ("standard_name", "long_name", "units"):
        attrs.pop(stale, None)
    attrs.update(
        {
            "standard_name": "precipitation_type",
            "long_name": "WMO 4.201 precipitation type",
            "units": "1",
            "flag_values": np.array([0, 1, 3, 5, 6, 7, 8], dtype=np.int32),
            "flag_meanings": "no_precipitation rain freezing_rain snow wet_snow mixture_of_rain_and_snow ice_pellets",
            "vertical_native_path": "PTYPE",
            **(gm_attr if keep_attrs else {}),
        }
    )
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_precipitation_type use_wet_bulb={bool(use_wet_bulb)}",
                constants,
            ),
        )
    return xr.DataArray(out, dims=surf_dims, coords=coords, attrs=attrs, name="ptype")


# ===========================================================================
# 4. Cloud Base & BKN Ceiling Height
# ===========================================================================


def diagnose_cloud_base(
    cloud_cover: Any,
    *,
    pressure: Any = None,
    height: Any = None,
    temperature: Any = None,
    specific_humidity: Any = None,
    ak: Any = None,
    bk: Any = None,
    surface_pressure: Any = None,
    hybrid_coefficients: Any = None,
    z_sfc: Any = None,
    orography_geopotential: Any = None,
    base_threshold: float = 0.01,
    ceiling_threshold: float = 0.5,
    lcl_fallback: bool = False,
    interpolate: bool = False,
    axis: int | None = None,
    dim: str | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
) -> Any:
    """Diagnose cloud base and BKN (> 4 octas) ceiling height [m].

    Supports hybrid model levels, pressure levels (hydrostatic height via ``t``/``q``
    or standard atmosphere), and explicit geometric/geopotential ``height`` levels.
    Clear-sky columns return ``NaN`` unless ``lcl_fallback=True`` (which computes
    the surface Lifted Condensation Level when ``temperature`` and
    ``specific_humidity`` are supplied).
    """
    tc = coerce_constants(constants)
    g_val = gravity_for_constants(tc)
    fn = _native_fn("diagnose_cloud_base")

    if is_dataset(cloud_cover):
        xr = import_xarray()
        ds = cloud_cover
        cc_da = _pick_var(ds, None, ("cc", "cl", "cloud_cover", "clt"))
        if cc_da is None:
            raise ValueError("Dataset must contain cloud fraction variable ('cc' or 'cloud_cover')")
        vdim = _detect_vertical_dim(cc_da, dim)
        t_da = _pick_var(ds, temperature, ("t", "temperature", "temp", "ta"), require_dim=vdim)
        q_da = _pick_var(ds, specific_humidity, ("q", "specific_humidity", "hus"), require_dim=vdim)
        h_da = _pick_var(ds, height, ("gh", "height", "geopotential_height"), require_dim=vdim)
        if h_da is None and "z" in ds.data_vars and vdim in ds["z"].dims:
            h_da = ds["z"] / g_val
        zs_arr = _resolve_surface_z_sfc(
            z_sfc=z_sfc,
            orography_geopotential=orography_geopotential,
            ds=ds,
            vert_dim=vdim,
            g_val=g_val,
        )
        return _cloud_base_xarray(
            cc_da,
            vdim=vdim,
            pressure=pressure,
            height=h_da,
            temperature=t_da,
            specific_humidity=q_da,
            ak=ak,
            bk=bk,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            zs_arr=zs_arr,
            base_threshold=base_threshold,
            ceiling_threshold=ceiling_threshold,
            lcl_fallback=lcl_fallback,
            interpolate=interpolate,
            keep_attrs=keep_attrs,
            ds=ds,
            fn=fn,
            xr=xr,
            constants=tc,
        )

    if is_dataarray(cloud_cover):
        xr = import_xarray()
        vdim = _detect_vertical_dim(cloud_cover, dim)
        zs_arr = _resolve_surface_z_sfc(
            z_sfc=z_sfc,
            orography_geopotential=orography_geopotential,
            g_val=g_val,
        )
        return _cloud_base_xarray(
            cloud_cover,
            vdim=vdim,
            pressure=pressure,
            height=height,
            temperature=temperature,
            specific_humidity=specific_humidity,
            ak=ak,
            bk=bk,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            zs_arr=zs_arr,
            base_threshold=base_threshold,
            ceiling_threshold=ceiling_threshold,
            lcl_fallback=lcl_fallback,
            interpolate=interpolate,
            keep_attrs=keep_attrs,
            ds=None,
            fn=fn,
            xr=xr,
            constants=tc,
        )

    cc_arr = np.asarray(cloud_cover)
    if hybrid_coefficients is not None and (ak is None or bk is None):
        from .pressure import _coefficients_from_source

        ak, bk = _coefficients_from_source(hybrid_coefficients)
    ak_np = _as_np_or_none(ak)
    bk_np = _as_np_or_none(bk)
    p_np = _as_np_or_none(pressure)
    h_np = _as_np_or_none(height)
    nlev_hint = (
        int(ak_np.size - 1)
        if ak_np is not None
        else (
            int(p_np.size)
            if (p_np is not None and p_np.ndim == 1)
            else (int(h_np.size) if (h_np is not None and h_np.ndim == 1) else None)
        )
    )
    ax = _resolve_numpy_axis(cc_arr, axis, nlev_hint)
    zs_arr = _resolve_surface_z_sfc(
        z_sfc=z_sfc,
        orography_geopotential=orography_geopotential,
        g_val=g_val,
    )
    zb, zc, zba, zca, pb, pc = fn(
        cc_arr,
        pressure=p_np,
        height=h_np,
        temperature=_as_np_or_none(temperature),
        specific_humidity=_as_np_or_none(specific_humidity),
        ak=ak_np,
        bk=bk_np,
        surface_pressure=_as_np_or_none(surface_pressure),
        z_sfc=zs_arr,
        axis=ax,
        base_threshold=float(base_threshold),
        ceiling_threshold=float(ceiling_threshold),
        lcl_fallback=bool(lcl_fallback),
        interpolate=bool(interpolate),
        constants=tc,
    )
    out: dict[str, np.ndarray] = {
        "cloud_base": zb,
        "ceiling": zc,
        "cloud_base_above_orography": zba,
        "ceiling_above_orography": zca,
    }
    if pb is not None:
        out["cloud_base_pressure"] = pb
    if pc is not None:
        out["ceiling_pressure"] = pc
    return out


def _cloud_base_xarray(
    cc_da: Any,
    *,
    vdim: str,
    pressure: Any,
    height: Any,
    temperature: Any,
    specific_humidity: Any,
    ak: Any,
    bk: Any,
    surface_pressure: Any,
    hybrid_coefficients: Any,
    zs_arr: np.ndarray | None,
    base_threshold: float,
    ceiling_threshold: float,
    lcl_fallback: bool,
    interpolate: bool,
    keep_attrs: bool,
    ds: Any,
    fn: Any,
    xr: Any,
    constants: Any = None,
) -> Any:
    cc_dims = tuple(cc_da.dims)
    ax = cc_dims.index(vdim)
    cc_arr = np.asarray(cc_da.values)
    h_arr = _align_xr_field(height, cc_dims, vdim)
    t_arr = _align_xr_field(temperature, cc_dims, vdim)
    q_arr = _align_xr_field(specific_humidity, cc_dims, vdim)

    ak_np: np.ndarray | None
    bk_np: np.ndarray | None
    sp_arr: np.ndarray | None
    p_arr: np.ndarray | None
    if ak is not None and bk is not None and surface_pressure is not None:
        ak_np = np.asarray(ak, dtype=np.float64)
        bk_np = np.asarray(bk, dtype=np.float64)
        sp_arr = _align_xr_field(surface_pressure, cc_dims, vdim)
        p_arr = None
    elif pressure is not None:
        p_arr = _pressure_to_pa_array(pressure) if is_dataarray(pressure) else np.asarray(pressure)
        ak_np = bk_np = sp_arr = None
    elif h_arr is not None:
        p_arr = ak_np = bk_np = sp_arr = None
    elif vdim in _PRESSURE_DIM_CANDIDATES or (
        vdim in cc_da.coords
        and str(cc_da.coords[vdim].attrs.get("units", "")).strip().lower() in {"pa", "hpa", "mb"}
    ):
        p_arr = _pressure_to_pa_array(cc_da.coords[vdim])
        ak_np = bk_np = sp_arr = None
    elif vdim in _HEIGHT_DIM_CANDIDATES and vdim in cc_da.coords:
        h_arr = np.asarray(cc_da.coords[vdim].values)
        p_arr = ak_np = bk_np = sp_arr = None
    else:
        ak_np, bk_np, sp_arr = _resolve_xr_hybrid(
            cc_da,
            vdim,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds=ds,
        )
        p_arr = None

    zb, zc, zba, zca, pb, pc = fn(
        cc_arr,
        pressure=p_arr,
        height=h_arr,
        temperature=t_arr,
        specific_humidity=q_arr,
        ak=ak_np,
        bk=bk_np,
        surface_pressure=sp_arr,
        z_sfc=zs_arr,
        axis=ax,
        base_threshold=float(base_threshold),
        ceiling_threshold=float(ceiling_threshold),
        lcl_fallback=bool(lcl_fallback),
        interpolate=bool(interpolate),
        constants=constants,
    )

    surf_dims, coords, gm_attr = _collapse_surface_coords(cc_da, vdim)
    base_gm = gm_attr if keep_attrs else {}
    out_vars: dict[str, Any] = {
        "cloud_base": xr.DataArray(
            zb,
            dims=surf_dims,
            coords=coords,
            attrs={
                "standard_name": "cloud_base_altitude",
                "long_name": "Cloud base height above sea level",
                "units": "m",
                "vertical_native_path": "CBASE",
                **base_gm,
            },
        ),
        "ceiling": xr.DataArray(
            zc,
            dims=surf_dims,
            coords=coords,
            attrs={
                "standard_name": "cloud_ceiling_altitude",
                "long_name": "Broken-sky ceiling height above sea level",
                "units": "m",
                "vertical_native_path": "CBASE",
                **base_gm,
            },
        ),
        "cloud_base_above_orography": xr.DataArray(
            zba,
            dims=surf_dims,
            coords=coords,
            attrs={
                "long_name": "Cloud base height above orography",
                "units": "m",
                "vertical_native_path": "CBASE",
                **base_gm,
            },
        ),
        "ceiling_above_orography": xr.DataArray(
            zca,
            dims=surf_dims,
            coords=coords,
            attrs={
                "long_name": "Broken-sky ceiling height above orography",
                "units": "m",
                "vertical_native_path": "CBASE",
                **base_gm,
            },
        ),
    }
    if pb is not None:
        out_vars["cloud_base_pressure"] = xr.DataArray(
            pb,
            dims=surf_dims,
            coords=coords,
            attrs={
                "long_name": "Cloud base pressure",
                "units": "Pa",
                "vertical_native_path": "CBASE",
                **base_gm,
            },
        )
    if pc is not None:
        out_vars["ceiling_pressure"] = xr.DataArray(
            pc,
            dims=surf_dims,
            coords=coords,
            attrs={
                "long_name": "Broken-sky ceiling pressure",
                "units": "Pa",
                "vertical_native_path": "CBASE",
                **base_gm,
            },
        )
    if keep_attrs and ds is not None and "grid_mapping" in gm_attr:
        _preserve_ds_grid_mapping(ds, out_vars, {gm_attr["grid_mapping"]})

    attrs = dict(ds.attrs if ds is not None else cc_da.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_native_path"] = "CBASE"
    attrs["base_threshold"] = float(base_threshold)
    attrs["ceiling_threshold"] = float(ceiling_threshold)
    if keep_attrs:
        attrs = append_history(
            attrs,
            format_history_with_constants(
                f"fullpos diagnose_cloud_base base={base_threshold:g} ceiling={ceiling_threshold:g} lcl_fallback={bool(lcl_fallback)}",
                constants,
            ),
        )
    return xr.Dataset(out_vars, coords=coords, attrs=attrs)


__all__ = [
    "diagnose_cloud_base",
    "diagnose_freezing_level",
    "diagnose_precipitation_type",
    "diagnose_wind_gust",
]
