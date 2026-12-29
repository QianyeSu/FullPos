"""Core vertical diagnostics ``.fp`` accessor mixins for DataArray and Dataset."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .constants import ThermodynamicConstantsLike

_DEFAULT_CHUNK_SIZE: Literal["auto"] = "auto"

_TEMP_CANDIDATES = ("t", "temperature", "temp", "ta")
_HUMIDITY_CANDIDATES = ("q", "specific_humidity", "hus")
_PRESSURE_CANDIDATES = ("p", "pressure", "pres", "plev")
_SP_CANDIDATES = ("sp", "ps", "PS", "lnsp", "surface_pressure")
_OROG_CANDIDATES = ("z", "orog", "orography_geopotential", "phis", "fis", "geopotential_sfc")
_U_CANDIDATES = ("u", "u_wind", "ua", "u_component_of_wind")
_V_CANDIDATES = ("v", "v_wind", "va", "v_component_of_wind")
_CLOUD_COVER_CANDIDATES = ("cc", "cl", "cloud_cover", "cldfra", "tcc")
_U10_CANDIDATES = ("u10", "u10m", "10u", "u_10m")
_V10_CANDIDATES = ("v10", "v10m", "10v", "v_10m")
_W_CANDIDATES = ("w", "omega", "vervel", "wap", "vertical_velocity")
_GEOP_CANDIDATES = ("geopotential", "phi", "gp", "gh")
_HEIGHT_CANDIDATES = ("height", "z_height", "h", "geopotential_height", "zg")
_PV_CANDIDATES = ("pv", "potential_vorticity")
_CORIOLIS_CANDIDATES = ("f", "coriolis")
_TARGET_P_CANDIDATES = ("target_pressures", "p", "pressure", "pres", "plev", "level")

_CAPE_LEGACY_MSG = (
    ".fp.diagnose_cape_cin() now delegates to top-level "
    "fullpos.diagnose_cape_cin(temperature, specific_humidity, *, pressure=...). "
    "For the CY49R1 CUANCAPE2 physics routine taking (p_h, t, q), "
    "use .fp.physics.diagnose_cape_cin(...) instead."
)


def _resolve_opt_ds_candidates(
    ds: Any,
    val: Any,
    candidates: tuple[str, ...],
    label: str,
) -> Any:
    """Resolve an optional Dataset variable by explicit value, string name, or standard names."""
    if isinstance(val, str):
        if val not in ds.data_vars and val not in ds.coords:
            raise KeyError(f"{label} variable {val!r} not found in Dataset")
        return ds[val]
    if val is not None:
        return val
    for name in candidates:
        if name in ds.data_vars:
            return ds[name]
    for name in candidates:
        if name in ds.coords:
            return ds.coords[name]
    return None


def _resolve_hybrid_from_ds(ds: Any, hybrid_coefficients: Any) -> Any:
    if hybrid_coefficients is not None:
        return hybrid_coefficients
    from ._hybrid import _resolve_hybrid_coeffs_from_context

    resolved = _resolve_hybrid_coeffs_from_context(None, dataset=ds)
    if resolved is not None:
        return resolved
    for da in ds.data_vars.values():
        if "GRIB_pv" in getattr(da, "attrs", {}):
            return _resolve_hybrid_coeffs_from_context(da, dataset=ds)
    return None


def _resolve_ds_pressure_coords(
    ds: Any,
    *,
    pressure: Any = None,
    surface_pressure: Any = None,
    hybrid_coefficients: Any = None,
    ak: Any = None,
    bk: Any = None,
) -> tuple[Any, Any, Any]:
    """Auto-resolve mutually exclusive pressure vs hybrid (sp, hybrid_coefficients) on a Dataset."""
    explicit_hybrid = (
        surface_pressure is not None
        or hybrid_coefficients is not None
        or ak is not None
        or bk is not None
    )
    if pressure is not None:
        p_val = _resolve_opt_ds_candidates(ds, pressure, _PRESSURE_CANDIDATES, "pressure")
        sp_val = (
            _resolve_opt_ds_candidates(ds, surface_pressure, _SP_CANDIDATES, "surface_pressure")
            if surface_pressure is not None
            else None
        )
        return p_val, sp_val, hybrid_coefficients

    if explicit_hybrid:
        sp_val = _resolve_opt_ds_candidates(
            ds, surface_pressure, _SP_CANDIDATES, "surface_pressure"
        )
        hc_val = (
            hybrid_coefficients
            if (ak is not None or bk is not None)
            else _resolve_hybrid_from_ds(ds, hybrid_coefficients)
        )
        return None, sp_val, hc_val

    p_auto = _resolve_opt_ds_candidates(ds, None, _PRESSURE_CANDIDATES, "pressure")
    if p_auto is not None:
        return p_auto, None, None

    sp_auto = _resolve_opt_ds_candidates(ds, None, _SP_CANDIDATES, "surface_pressure")
    hc_auto = _resolve_hybrid_from_ds(ds, None)
    return None, sp_auto, hc_auto


class _VerticalDiagnosticsDataArrayMixin:
    """Core vertical diagnostics ``.fp`` methods for ``xarray.DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_vertical_diag: Callable[..., Any]

    def diagnose_msl(
        self,
        *,
        orography_geopotential: Any,
        temperature: Any,
        hybrid_coefficients: Any = None,
        qnh: bool = False,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
        extrap_config: Any = None,
    ) -> Any:
        """Diagnose mean sea-level pressure from surface pressure ``self`` via :func:`fullpos.diagnose_msl`."""
        return self._call_vertical_diag(
            "._vertical.diagnostics", "diagnose_msl", self._obj,
            orography_geopotential=orography_geopotential, temperature=temperature,
            hybrid_coefficients=hybrid_coefficients, qnh=qnh,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, keep_attrs=keep_attrs,
            constants=constants, num_threads=num_threads, extrap_config=extrap_config,
        )

    def diagnose_relative_humidity(
        self,
        specific_humidity: Any,
        *,
        pressure: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
        water_only: bool = False,
        clip: bool = True,
        rh_min: float = 0.0,
        rh_max: float = 1.0,
        percent: bool = False,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> Any:
        """Diagnose relative humidity from temperature ``self`` via :func:`fullpos.diagnose_relative_humidity`."""
        return self._call_vertical_diag(
            "._vertical.diagnostics", "diagnose_relative_humidity", self._obj, specific_humidity,
            pressure=pressure, surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients, water_only=water_only,
            clip=clip, rh_min=rh_min, rh_max=rh_max, percent=percent,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, keep_attrs=keep_attrs,
            constants=constants, num_threads=num_threads,
        )

    def diagnose_tropopause(
        self,
        *,
        surface_pressure: Any = None,
        pressure: Any = None,
        specific_humidity: Any = None,
        orography_geopotential: Any = None,
        geopotential: Any = None,
        hybrid_coefficients: Any = None,
        method: str = "wmo",
        potential_vorticity: Any = None,
        coriolis: Any = None,
        pv_threshold: float = 2e-6,
        source_grid: Any = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        config: Any = None,
    ) -> Any:
        """Diagnose tropopause from temperature ``self`` via :func:`fullpos.diagnose_tropopause`."""
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_tropopause", self._obj,
            surface_pressure=surface_pressure, pressure=pressure,
            specific_humidity=specific_humidity, orography_geopotential=orography_geopotential,
            geopotential=geopotential, hybrid_coefficients=hybrid_coefficients,
            method=method, potential_vorticity=potential_vorticity, coriolis=coriolis,
            pv_threshold=pv_threshold, source_grid=source_grid,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, config=config,
        )

    def diagnose_srh(
        self,
        v: Any,
        *,
        orography_geopotential: Any,
        temperature: Any = None,
        specific_humidity: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
        geopotential: Any = None,
        pressure: Any = None,
        delp_neg: Any = None,
        top_height: float = 3000.0,
        storm_motion: str | None = None,
        storm_motion_height: float = 6000.0,
        storm_u: Any = None,
        storm_v: Any = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        storm_deviation: float = 7.5,
        bunkers_config: Any = None,
    ) -> Any:
        """Diagnose storm-relative helicity from zonal wind ``self`` via :func:`fullpos.diagnose_srh`."""
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_srh", self._obj, v,
            orography_geopotential=orography_geopotential, temperature=temperature,
            specific_humidity=specific_humidity, surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients, geopotential=geopotential,
            pressure=pressure, delp_neg=delp_neg, top_height=top_height,
            storm_motion=storm_motion, storm_motion_height=storm_motion_height,
            storm_u=storm_u, storm_v=storm_v,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, storm_deviation=storm_deviation,
            bunkers_config=bunkers_config,
        )

    def diagnose_geopotential(
        self,
        *,
        levels: Any,
        surface_pressure: Any,
        orography_geopotential: Any,
        specific_humidity: Any = None,
        hybrid_coefficients: Any = None,
        height: bool = False,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
        extrap_config: Any = None,
    ) -> Any:
        """Diagnose geopotential on pressure levels from temperature ``self`` via :func:`fullpos.diagnose_geopotential`."""
        return self._call_vertical_diag(
            "._vertical.diagnostics", "diagnose_geopotential", self._obj,
            levels=levels, surface_pressure=surface_pressure,
            orography_geopotential=orography_geopotential,
            specific_humidity=specific_humidity, hybrid_coefficients=hybrid_coefficients,
            height=height, chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, keep_attrs=keep_attrs,
            constants=constants, num_threads=num_threads, extrap_config=extrap_config,
        )

    def diagnose_potential_vorticity(
        self,
        v: Any,
        *,
        temperature: Any,
        surface_pressure: Any,
        coriolis: Any = None,
        relative_vorticity: Any = None,
        temperature_meridional_gradient: Any = None,
        temperature_zonal_gradient: Any = None,
        surface_pressure_meridional_gradient: Any = None,
        surface_pressure_zonal_gradient: Any = None,
        kappa: Any = None,
        specific_humidity: Any = None,
        source_grid: Any = None,
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        hybrid_coefficients: Any = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
    ) -> Any:
        """Diagnose Ertel potential vorticity from zonal wind ``self`` via :func:`fullpos.diagnose_potential_vorticity`."""
        return self._call_vertical_diag(
            "._vertical.diagnostics", "diagnose_potential_vorticity",
            u=self._obj, v=v, temperature=temperature, surface_pressure=surface_pressure,
            coriolis=coriolis, relative_vorticity=relative_vorticity,
            temperature_meridional_gradient=temperature_meridional_gradient,
            temperature_zonal_gradient=temperature_zonal_gradient,
            surface_pressure_meridional_gradient=surface_pressure_meridional_gradient,
            surface_pressure_zonal_gradient=surface_pressure_zonal_gradient,
            kappa=kappa, specific_humidity=specific_humidity, source_grid=source_grid,
            ntrunc=ntrunc, chunk_size=chunk_size, chunks=chunks,
            hybrid_coefficients=hybrid_coefficients, keep_attrs=keep_attrs,
            constants=constants, auto_stream=auto_stream, max_mem=max_mem,
            clamp_low_ram=clamp_low_ram, num_threads=num_threads,
        )

    def diagnose_freezing_level(
        self,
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
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> Any:
        """Diagnose freezing level from temperature ``self`` via :func:`fullpos.diagnose_freezing_level`."""
        return self._call_vertical_diag(
            "._vertical.weather", "diagnose_freezing_level", self._obj,
            pressure=pressure, geopotential_height=geopotential_height,
            specific_humidity=specific_humidity, ak=ak, bk=bk,
            surface_pressure=surface_pressure, hybrid_coefficients=hybrid_coefficients,
            z_sfc=z_sfc, orography_geopotential=orography_geopotential,
            target_temp=target_temp, crossing_mode=crossing_mode,
            subfreezing_mode=subfreezing_mode, axis=axis, dim=dim,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants,
        )

    def diagnose_cloud_base(
        self,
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
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: Any = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> Any:
        """Diagnose cloud base and ceiling from cloud cover ``self`` via :func:`fullpos.diagnose_cloud_base`."""
        return self._call_vertical_diag(
            "._vertical.weather", "diagnose_cloud_base", self._obj,
            pressure=pressure, height=height, temperature=temperature,
            specific_humidity=specific_humidity, ak=ak, bk=bk,
            surface_pressure=surface_pressure, hybrid_coefficients=hybrid_coefficients,
            z_sfc=z_sfc, orography_geopotential=orography_geopotential,
            base_threshold=base_threshold, ceiling_threshold=ceiling_threshold,
            lcl_fallback=lcl_fallback, interpolate=interpolate, axis=axis, dim=dim,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants,
        )

    def diagnose_precipitation_type(
        self,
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
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: Any = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        thresholds: Any = None,
    ) -> Any:
        """Diagnose WMO precipitation type from temperature ``self`` via :func:`fullpos.diagnose_precipitation_type`."""
        return self._call_vertical_diag(
            "._vertical.weather", "diagnose_precipitation_type", self._obj,
            pressure=pressure, specific_humidity=specific_humidity, ak=ak, bk=bk,
            surface_pressure=surface_pressure, hybrid_coefficients=hybrid_coefficients,
            t_sfc=t_sfc, precip=precip, use_wet_bulb=use_wet_bulb,
            precip_threshold=precip_threshold, axis=axis, dim=dim,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, thresholds=thresholds,
        )

    def diagnose_wind_gust(
        self,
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
        u: Any = None,
        v: Any = None,
        ak: Any = None,
        bk: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
        axis: int | None = None,
        dim: str | None = None,
        c_ugn: float = 7.71,
        c_conv: float = 0.3,
        pbl_height: float = 1000.0,
        default_roughness: float = 0.03,
        conv_precip_threshold: float = 0.0,
        conv_precip_scale: float = 0.0,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: Any = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        von_karman: float = 0.4,
        config: Any = None,
    ) -> Any:
        """Diagnose 10 m wind gust from 10 m zonal wind ``self`` via :func:`fullpos.diagnose_wind_gust`."""
        return self._call_vertical_diag(
            "._vertical.weather", "diagnose_wind_gust", self._obj, v10,
            u_star=u_star, roughness_length=roughness_length, obukhov_length=obukhov_length,
            t2m=t2m, t_skin=t_skin, u850=u850, v850=v850, u950=u950, v950=v950,
            convective_precip=convective_precip, u=u, v=v, ak=ak, bk=bk,
            surface_pressure=surface_pressure, hybrid_coefficients=hybrid_coefficients,
            axis=axis, dim=dim, c_ugn=c_ugn, c_conv=c_conv, pbl_height=pbl_height,
            default_roughness=default_roughness, conv_precip_threshold=conv_precip_threshold,
            conv_precip_scale=conv_precip_scale,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, von_karman=von_karman,
            config=config,
        )

    def diagnose_seapre(
        self,
        *,
        standard_pressures: Any = None,
        hybrid_coefficients: Any = None,
        reference_surface_pressure: float | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: Any = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        constants: ThermodynamicConstantsLike = None,
    ) -> Any:
        """Diagnose standard-atmosphere pressure heights from target pressures ``self`` via :func:`fullpos.diagnose_seapre`."""
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_seapre", self._obj,
            standard_pressures=standard_pressures, hybrid_coefficients=hybrid_coefficients,
            reference_surface_pressure=reference_surface_pressure,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            constants=constants,
        )

    def diagnose_wet_bulb_potential_temperature(
        self,
        specific_humidity: Any,
        *,
        pressure: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
        ql: Any = None,
        qi: Any = None,
        lneige: bool = True,
        nbiter: int = 5,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        config: Any = None,
    ) -> Any:
        """Diagnose wet-bulb potential temperature from temperature ``self`` via :func:`fullpos.diagnose_wet_bulb_potential_temperature`."""
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_wet_bulb_potential_temperature",
            self._obj, specific_humidity,
            pressure=pressure, surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients, ql=ql, qi=qi,
            lneige=lneige, nbiter=nbiter,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, config=config,
        )

    def diagnose_vertical_velocity(
        self,
        *,
        levels: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        surface_pressure: Any = None,
        pressure: Any = None,
        hybrid_coefficients: Any = None,
        omega_over_p: bool = False,
        output: str = "omega",
        input_kind: str = "omega",
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> Any:
        """Interpolate/convert vertical velocity ``self`` via :func:`fullpos.diagnose_vertical_velocity`."""
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_vertical_velocity", self._obj,
            levels=levels, temperature=temperature, specific_humidity=specific_humidity,
            surface_pressure=surface_pressure, pressure=pressure,
            hybrid_coefficients=hybrid_coefficients, omega_over_p=omega_over_p,
            output=output, input_kind=input_kind,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants,
        )

    def diagnose_cape_cin(
        self,
        specific_humidity: Any,
        *extra_args: Any,
        pressure: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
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
        t_cls: Any = None,
        p_cls: Any = None,
        rh_cls: Any = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        bounds: Any = None,
        config: Any = None,
        ladae_rh_factor: float = 1.3,
    ) -> Any:
        """Diagnose CAPE/CIN from temperature ``self`` via :func:`fullpos.diagnose_cape_cin`."""
        if extra_args:
            raise TypeError(_CAPE_LEGACY_MSG)
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_cape_cin", self._obj, specific_humidity,
            pressure=pressure, surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients, parcel=parcel,
            cape_type=cape_type, ldmul=ldmul, entrainment=entrainment,
            mixed_layer_depth=mixed_layer_depth, ncapeiter=ncapeiter, ntcvim=ntcvim,
            gcapepsd=gcapepsd, ncapepsd=ncapepsd, ladae=ladae, gcapemin=gcapemin,
            gcinmax=gcinmax, gmiscinv=gmiscinv, lneige=lneige,
            t_cls=t_cls, p_cls=p_cls, rh_cls=rh_cls,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, bounds=bounds,
            config=config, ladae_rh_factor=ladae_rh_factor,
        )


class _VerticalDiagnosticsDatasetMixin:
    """Core vertical diagnostics ``.fp`` methods for ``xarray.Dataset`` with variable auto-resolution."""

    __slots__ = ()
    _obj: Any
    _call_vertical_diag: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]
    _resolve_ds_var: Callable[..., Any]

    def diagnose_msl(
        self,
        *,
        surface_pressure: Any = None,
        orography_geopotential: Any = None,
        temperature: Any = None,
        hybrid_coefficients: Any = None,
        qnh: bool = False,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
        extrap_config: Any = None,
    ) -> Any:
        """Diagnose mean sea-level pressure from variables in this ``Dataset``."""
        sp_da, orog_da, t_da = self._resolve_ds((
            (surface_pressure, _SP_CANDIDATES, "surface_pressure"),
            (orography_geopotential, _OROG_CANDIDATES, "orography_geopotential"),
            (temperature, _TEMP_CANDIDATES, "temperature"),
        ))
        hc = _resolve_hybrid_from_ds(self._obj, hybrid_coefficients)
        return self._call_vertical_diag(
            "._vertical.diagnostics", "diagnose_msl", sp_da,
            orography_geopotential=orog_da, temperature=t_da,
            hybrid_coefficients=hc, qnh=qnh,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, keep_attrs=keep_attrs,
            constants=constants, num_threads=num_threads, extrap_config=extrap_config,
        )

    def diagnose_relative_humidity(
        self,
        *,
        temperature: Any = None,
        specific_humidity: Any = None,
        pressure: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
        water_only: bool = False,
        clip: bool = True,
        rh_min: float = 0.0,
        rh_max: float = 1.0,
        percent: bool = False,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
    ) -> Any:
        """Diagnose relative humidity from variables in this ``Dataset``."""
        t_da, q_da = self._resolve_ds((
            (temperature, _TEMP_CANDIDATES, "temperature"),
            (specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"),
        ))
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
        )
        return self._call_vertical_diag(
            "._vertical.diagnostics", "diagnose_relative_humidity", t_da, q_da,
            pressure=p_val, surface_pressure=sp_val, hybrid_coefficients=hc_val,
            water_only=water_only, clip=clip, rh_min=rh_min, rh_max=rh_max,
            percent=percent, chunk_size=chunk_size, chunks=chunks,
            auto_stream=auto_stream, max_mem=max_mem, clamp_low_ram=clamp_low_ram,
            keep_attrs=keep_attrs, constants=constants, num_threads=num_threads,
        )

    def diagnose_tropopause(
        self,
        *,
        temperature: Any = None,
        surface_pressure: Any = None,
        pressure: Any = None,
        specific_humidity: Any = None,
        orography_geopotential: Any = None,
        geopotential: Any = None,
        hybrid_coefficients: Any = None,
        method: str = "wmo",
        potential_vorticity: Any = None,
        coriolis: Any = None,
        pv_threshold: float = 2e-6,
        source_grid: Any = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        config: Any = None,
    ) -> Any:
        """Diagnose tropopause from variables in this ``Dataset``."""
        t_da = self._resolve_ds_var(temperature, _TEMP_CANDIDATES, "temperature")
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
        )
        q_val = _resolve_opt_ds_candidates(
            self._obj, specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"
        )
        orog_val = (
            self._resolve_opt_ds(orography_geopotential, "orography_geopotential")
            if p_val is not None
            else _resolve_opt_ds_candidates(
                self._obj, orography_geopotential, _OROG_CANDIDATES, "orography_geopotential"
            )
        )
        geop_val = _resolve_opt_ds_candidates(
            self._obj, geopotential, _GEOP_CANDIDATES, "geopotential"
        )
        pv_val = _resolve_opt_ds_candidates(
            self._obj, potential_vorticity, _PV_CANDIDATES, "potential_vorticity"
        )
        cor_val = _resolve_opt_ds_candidates(
            self._obj, coriolis, _CORIOLIS_CANDIDATES, "coriolis"
        )
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_tropopause", t_da,
            surface_pressure=sp_val, pressure=p_val, specific_humidity=q_val,
            orography_geopotential=orog_val, geopotential=geop_val,
            hybrid_coefficients=hc_val, method=method, potential_vorticity=pv_val,
            coriolis=cor_val, pv_threshold=pv_threshold, source_grid=source_grid,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, config=config,
        )

    def diagnose_srh(
        self,
        *,
        u: Any = None,
        v: Any = None,
        orography_geopotential: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
        geopotential: Any = None,
        pressure: Any = None,
        delp_neg: Any = None,
        top_height: float = 3000.0,
        storm_motion: str | None = None,
        storm_motion_height: float = 6000.0,
        storm_u: Any = None,
        storm_v: Any = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        storm_deviation: float = 7.5,
        bunkers_config: Any = None,
    ) -> Any:
        """Diagnose storm-relative helicity from variables in this ``Dataset``."""
        u_da, v_da, orog_da = self._resolve_ds((
            (u, _U_CANDIDATES, "u"),
            (v, _V_CANDIDATES, "v"),
            (orography_geopotential, _OROG_CANDIDATES, "orography_geopotential"),
        ))
        geop_val = _resolve_opt_ds_candidates(
            self._obj, geopotential, _GEOP_CANDIDATES, "geopotential"
        )
        t_val = _resolve_opt_ds_candidates(self._obj, temperature, _TEMP_CANDIDATES, "temperature")
        q_val = _resolve_opt_ds_candidates(
            self._obj, specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"
        )
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
        )
        delp_val = self._resolve_opt_ds(delp_neg, "delp_neg")
        su_val = self._resolve_opt_ds(storm_u, "storm_u")
        sv_val = self._resolve_opt_ds(storm_v, "storm_v")
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_srh", u_da, v_da,
            orography_geopotential=orog_da, temperature=t_val, specific_humidity=q_val,
            surface_pressure=sp_val, hybrid_coefficients=hc_val, geopotential=geop_val,
            pressure=p_val, delp_neg=delp_val, top_height=top_height,
            storm_motion=storm_motion, storm_motion_height=storm_motion_height,
            storm_u=su_val, storm_v=sv_val,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, storm_deviation=storm_deviation,
            bunkers_config=bunkers_config,
        )

    def diagnose_geopotential(
        self,
        *,
        levels: Any,
        temperature: Any = None,
        surface_pressure: Any = None,
        orography_geopotential: Any = None,
        specific_humidity: Any = None,
        hybrid_coefficients: Any = None,
        height: bool = False,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        num_threads: int | None = None,
        extrap_config: Any = None,
    ) -> Any:
        """Diagnose geopotential on pressure levels from variables in this ``Dataset``."""
        t_da, sp_da, orog_da = self._resolve_ds((
            (temperature, _TEMP_CANDIDATES, "temperature"),
            (surface_pressure, _SP_CANDIDATES, "surface_pressure"),
            (orography_geopotential, _OROG_CANDIDATES, "orography_geopotential"),
        ))
        q_val = _resolve_opt_ds_candidates(
            self._obj, specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"
        )
        hc = _resolve_hybrid_from_ds(self._obj, hybrid_coefficients)
        return self._call_vertical_diag(
            "._vertical.diagnostics", "diagnose_geopotential", t_da,
            levels=levels, surface_pressure=sp_da, orography_geopotential=orog_da,
            specific_humidity=q_val, hybrid_coefficients=hc, height=height,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, keep_attrs=keep_attrs,
            constants=constants, num_threads=num_threads, extrap_config=extrap_config,
        )

    def diagnose_potential_vorticity(
        self,
        *,
        u: Any = None,
        v: Any = None,
        temperature: Any = None,
        surface_pressure: Any = None,
        coriolis: Any = None,
        relative_vorticity: Any = None,
        temperature_meridional_gradient: Any = None,
        temperature_zonal_gradient: Any = None,
        surface_pressure_meridional_gradient: Any = None,
        surface_pressure_zonal_gradient: Any = None,
        kappa: Any = None,
        specific_humidity: Any = None,
        source_grid: Any = None,
        ntrunc: int | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        hybrid_coefficients: Any = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
    ) -> Any:
        """Diagnose Ertel potential vorticity from variables in this ``Dataset``."""
        u_da, v_da, t_da, sp_da = self._resolve_ds((
            (u, _U_CANDIDATES, "u"),
            (v, _V_CANDIDATES, "v"),
            (temperature, _TEMP_CANDIDATES, "temperature"),
            (surface_pressure, _SP_CANDIDATES, "surface_pressure"),
        ))
        hc = _resolve_hybrid_from_ds(self._obj, hybrid_coefficients)
        return self._call_vertical_diag(
            "._vertical.diagnostics", "diagnose_potential_vorticity",
            u=u_da, v=v_da, temperature=t_da, surface_pressure=sp_da,
            coriolis=_resolve_opt_ds_candidates(self._obj, coriolis, _CORIOLIS_CANDIDATES, "coriolis"),
            relative_vorticity=self._resolve_opt_ds(relative_vorticity, "relative_vorticity"),
            temperature_meridional_gradient=self._resolve_opt_ds(
                temperature_meridional_gradient, "temperature_meridional_gradient"
            ),
            temperature_zonal_gradient=self._resolve_opt_ds(
                temperature_zonal_gradient, "temperature_zonal_gradient"
            ),
            surface_pressure_meridional_gradient=self._resolve_opt_ds(
                surface_pressure_meridional_gradient, "surface_pressure_meridional_gradient"
            ),
            surface_pressure_zonal_gradient=self._resolve_opt_ds(
                surface_pressure_zonal_gradient, "surface_pressure_zonal_gradient"
            ),
            kappa=self._resolve_opt_ds(kappa, "kappa"),
            specific_humidity=_resolve_opt_ds_candidates(
                self._obj, specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"
            ),
            source_grid=source_grid, ntrunc=ntrunc, chunk_size=chunk_size, chunks=chunks,
            hybrid_coefficients=hc, keep_attrs=keep_attrs, constants=constants,
            auto_stream=auto_stream, max_mem=max_mem, clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
        )

    def diagnose_freezing_level(
        self,
        *,
        temperature: Any = None,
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
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> Any:
        """Diagnose freezing level from variables in this ``Dataset``."""
        t_da = self._resolve_ds_var(temperature, _TEMP_CANDIDATES, "temperature")
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            ak=ak,
            bk=bk,
        )
        gh_val = _resolve_opt_ds_candidates(
            self._obj, geopotential_height, _HEIGHT_CANDIDATES, "geopotential_height"
        )
        q_val = _resolve_opt_ds_candidates(
            self._obj, specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"
        )
        zsfc_val = self._resolve_opt_ds(z_sfc, "z_sfc")
        orog_val = (
            None
            if zsfc_val is not None
            else _resolve_opt_ds_candidates(
                self._obj, orography_geopotential, _OROG_CANDIDATES, "orography_geopotential"
            )
        )
        return self._call_vertical_diag(
            "._vertical.weather", "diagnose_freezing_level", t_da,
            pressure=p_val, geopotential_height=gh_val, specific_humidity=q_val,
            ak=ak, bk=bk, surface_pressure=sp_val, hybrid_coefficients=hc_val,
            z_sfc=zsfc_val, orography_geopotential=orog_val, target_temp=target_temp,
            crossing_mode=crossing_mode, subfreezing_mode=subfreezing_mode,
            axis=axis, dim=dim, chunk_size=chunk_size, chunks=chunks,
            auto_stream=auto_stream, max_mem=max_mem, clamp_low_ram=clamp_low_ram,
            num_threads=num_threads, keep_attrs=keep_attrs, constants=constants,
        )

    def diagnose_cloud_base(
        self,
        *,
        cloud_cover: Any = None,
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
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: Any = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> Any:
        """Diagnose cloud base and ceiling from variables in this ``Dataset``."""
        cc_da = self._resolve_ds_var(cloud_cover, _CLOUD_COVER_CANDIDATES, "cloud_cover")
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            ak=ak,
            bk=bk,
        )
        h_val = _resolve_opt_ds_candidates(self._obj, height, _HEIGHT_CANDIDATES, "height")
        t_val = _resolve_opt_ds_candidates(self._obj, temperature, _TEMP_CANDIDATES, "temperature")
        q_val = _resolve_opt_ds_candidates(
            self._obj, specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"
        )
        zsfc_val = self._resolve_opt_ds(z_sfc, "z_sfc")
        orog_val = (
            None
            if zsfc_val is not None
            else _resolve_opt_ds_candidates(
                self._obj, orography_geopotential, _OROG_CANDIDATES, "orography_geopotential"
            )
        )
        return self._call_vertical_diag(
            "._vertical.weather", "diagnose_cloud_base", cc_da,
            pressure=p_val, height=h_val, temperature=t_val, specific_humidity=q_val,
            ak=ak, bk=bk, surface_pressure=sp_val, hybrid_coefficients=hc_val,
            z_sfc=zsfc_val, orography_geopotential=orog_val,
            base_threshold=base_threshold, ceiling_threshold=ceiling_threshold,
            lcl_fallback=lcl_fallback, interpolate=interpolate, axis=axis, dim=dim,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants,
        )

    def diagnose_precipitation_type(
        self,
        *,
        temperature: Any = None,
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
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: Any = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        thresholds: Any = None,
    ) -> Any:
        """Diagnose WMO precipitation type from variables in this ``Dataset``."""
        t_da = self._resolve_ds_var(temperature, _TEMP_CANDIDATES, "temperature")
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
            ak=ak,
            bk=bk,
        )
        q_val = _resolve_opt_ds_candidates(
            self._obj, specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"
        )
        tsfc_val = _resolve_opt_ds_candidates(self._obj, t_sfc, ("t_sfc", "t2m", "2t", "skt"), "t_sfc")
        precip_val = _resolve_opt_ds_candidates(self._obj, precip, ("precip", "tp", "pr"), "precip")
        return self._call_vertical_diag(
            "._vertical.weather", "diagnose_precipitation_type", t_da,
            pressure=p_val, specific_humidity=q_val, ak=ak, bk=bk,
            surface_pressure=sp_val, hybrid_coefficients=hc_val,
            t_sfc=tsfc_val, precip=precip_val, use_wet_bulb=use_wet_bulb,
            precip_threshold=precip_threshold, axis=axis, dim=dim,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, thresholds=thresholds,
        )

    def diagnose_wind_gust(
        self,
        *,
        u10: Any = None,
        v10: Any = None,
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
        u: Any = None,
        v: Any = None,
        ak: Any = None,
        bk: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
        axis: int | None = None,
        dim: str | None = None,
        c_ugn: float = 7.71,
        c_conv: float = 0.3,
        pbl_height: float = 1000.0,
        default_roughness: float = 0.03,
        conv_precip_threshold: float = 0.0,
        conv_precip_scale: float = 0.0,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: Any = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        von_karman: float = 0.4,
        config: Any = None,
    ) -> Any:
        """Diagnose 10 m wind gust from variables in this ``Dataset``."""
        u10_da = self._resolve_ds_var(u10, _U10_CANDIDATES, "u10")
        v10_val = _resolve_opt_ds_candidates(self._obj, v10, _V10_CANDIDATES, "v10")
        u_val = self._resolve_opt_ds(u, "u")
        v_val = self._resolve_opt_ds(v, "v")
        sp_val = (
            _resolve_opt_ds_candidates(self._obj, surface_pressure, _SP_CANDIDATES, "surface_pressure")
            if (surface_pressure is not None or u_val is not None or ak is not None or hybrid_coefficients is not None)
            else None
        )
        hc_val = (
            _resolve_hybrid_from_ds(self._obj, hybrid_coefficients)
            if (ak is None and bk is None and sp_val is not None)
            else hybrid_coefficients
        )
        return self._call_vertical_diag(
            "._vertical.weather", "diagnose_wind_gust", u10_da, v10_val,
            u_star=self._resolve_opt_ds(u_star, "u_star"),
            roughness_length=self._resolve_opt_ds(roughness_length, "roughness_length"),
            obukhov_length=self._resolve_opt_ds(obukhov_length, "obukhov_length"),
            t2m=self._resolve_opt_ds(t2m, "t2m"),
            t_skin=self._resolve_opt_ds(t_skin, "t_skin"),
            u850=self._resolve_opt_ds(u850, "u850"),
            v850=self._resolve_opt_ds(v850, "v850"),
            u950=self._resolve_opt_ds(u950, "u950"),
            v950=self._resolve_opt_ds(v950, "v950"),
            convective_precip=self._resolve_opt_ds(convective_precip, "convective_precip"),
            u=u_val, v=v_val, ak=ak, bk=bk, surface_pressure=sp_val,
            hybrid_coefficients=hc_val, axis=axis, dim=dim, c_ugn=c_ugn,
            c_conv=c_conv, pbl_height=pbl_height, default_roughness=default_roughness,
            conv_precip_threshold=conv_precip_threshold, conv_precip_scale=conv_precip_scale,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, von_karman=von_karman,
            config=config,
        )

    def diagnose_seapre(
        self,
        *,
        target_pressures: Any = None,
        standard_pressures: Any = None,
        hybrid_coefficients: Any = None,
        reference_surface_pressure: float | None = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: Any = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        constants: ThermodynamicConstantsLike = None,
    ) -> Any:
        """Diagnose standard-atmosphere pressure heights from variables in this ``Dataset``."""
        tp_val = self._resolve_ds_var(target_pressures, _TARGET_P_CANDIDATES, "target_pressures")
        sp_std = self._resolve_opt_ds(standard_pressures, "standard_pressures")
        hc = (
            _resolve_hybrid_from_ds(self._obj, hybrid_coefficients)
            if sp_std is None
            else hybrid_coefficients
        )
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_seapre", tp_val,
            standard_pressures=sp_std, hybrid_coefficients=hc,
            reference_surface_pressure=reference_surface_pressure,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            constants=constants,
        )

    def diagnose_wet_bulb_potential_temperature(
        self,
        *,
        temperature: Any = None,
        specific_humidity: Any = None,
        pressure: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
        ql: Any = None,
        qi: Any = None,
        lneige: bool = True,
        nbiter: int = 5,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        config: Any = None,
    ) -> Any:
        """Diagnose wet-bulb potential temperature from variables in this ``Dataset``."""
        t_da, q_da = self._resolve_ds((
            (temperature, _TEMP_CANDIDATES, "temperature"),
            (specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"),
        ))
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
        )
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_wet_bulb_potential_temperature",
            t_da, q_da,
            pressure=p_val, surface_pressure=sp_val, hybrid_coefficients=hc_val,
            ql=self._resolve_opt_ds(ql, "ql"), qi=self._resolve_opt_ds(qi, "qi"),
            lneige=lneige, nbiter=nbiter,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, config=config,
        )

    def diagnose_vertical_velocity(
        self,
        *,
        vertical_velocity: Any = None,
        levels: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        surface_pressure: Any = None,
        pressure: Any = None,
        hybrid_coefficients: Any = None,
        omega_over_p: bool = False,
        output: str = "omega",
        input_kind: str = "omega",
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
    ) -> Any:
        """Interpolate/convert vertical velocity from variables in this ``Dataset``."""
        w_da = self._resolve_ds_var(vertical_velocity, _W_CANDIDATES, "vertical_velocity")
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
        )
        t_val = _resolve_opt_ds_candidates(self._obj, temperature, _TEMP_CANDIDATES, "temperature")
        q_val = _resolve_opt_ds_candidates(
            self._obj, specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"
        )
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_vertical_velocity", w_da,
            levels=levels, temperature=t_val, specific_humidity=q_val,
            surface_pressure=sp_val, pressure=p_val, hybrid_coefficients=hc_val,
            omega_over_p=omega_over_p, output=output, input_kind=input_kind,
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants,
        )

    def diagnose_cape_cin(
        self,
        *extra_args: Any,
        temperature: Any = None,
        specific_humidity: Any = None,
        pressure: Any = None,
        surface_pressure: Any = None,
        hybrid_coefficients: Any = None,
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
        t_cls: Any = None,
        p_cls: Any = None,
        rh_cls: Any = None,
        chunk_size: int | Literal["auto"] | None = _DEFAULT_CHUNK_SIZE,
        chunks: dict[str, int] | int | None = None,
        auto_stream: bool | None = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        constants: ThermodynamicConstantsLike = None,
        bounds: Any = None,
        config: Any = None,
        ladae_rh_factor: float = 1.3,
    ) -> Any:
        """Diagnose CAPE/CIN from variables in this ``Dataset`` via :func:`fullpos.diagnose_cape_cin`."""
        if extra_args:
            raise TypeError(_CAPE_LEGACY_MSG)
        t_da, q_da = self._resolve_ds((
            (temperature, _TEMP_CANDIDATES, "temperature"),
            (specific_humidity, _HUMIDITY_CANDIDATES, "specific_humidity"),
        ))
        p_val, sp_val, hc_val = _resolve_ds_pressure_coords(
            self._obj,
            pressure=pressure,
            surface_pressure=surface_pressure,
            hybrid_coefficients=hybrid_coefficients,
        )
        return self._call_vertical_diag(
            "._vertical.thermodynamics", "diagnose_cape_cin", t_da, q_da,
            pressure=p_val, surface_pressure=sp_val, hybrid_coefficients=hc_val,
            parcel=parcel, cape_type=cape_type, ldmul=ldmul, entrainment=entrainment,
            mixed_layer_depth=mixed_layer_depth, ncapeiter=ncapeiter, ntcvim=ntcvim,
            gcapepsd=gcapepsd, ncapepsd=ncapepsd, ladae=ladae, gcapemin=gcapemin,
            gcinmax=gcinmax, gmiscinv=gmiscinv, lneige=lneige,
            t_cls=self._resolve_opt_ds(t_cls, "t_cls"),
            p_cls=self._resolve_opt_ds(p_cls, "p_cls"),
            rh_cls=self._resolve_opt_ds(rh_cls, "rh_cls"),
            chunk_size=chunk_size, chunks=chunks, auto_stream=auto_stream,
            max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
            keep_attrs=keep_attrs, constants=constants, bounds=bounds,
            config=config, ladae_rh_factor=ladae_rh_factor,
        )
