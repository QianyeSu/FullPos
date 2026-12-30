"""Extracted moist-thermodynamic and surface-layer ``.fp`` accessor mixins."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import xarray as xr

    from .._vertical.constants import ThermodynamicConstantsLike


class _ThermoSurfaceDataArrayMixin:
    """Moist-thermo and surface-layer ``.fp`` methods for ``xarray.DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]

    def diagnose_satur(
        self,
        temperature: Any,
        *,
        flag: str | int = "cloud",
        linear_mixed: bool = False,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> xr.DataArray:
        """Compute saturation specific humidity via :func:`fullpos.physics.diagnose_satur`."""
        return self._call_physics(
            "diagnose_satur",
            self._obj,
            temperature,
            flag=flag,
            linear_mixed=linear_mixed,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def diagnose_cuadjtq(
        self,
        temperature: Any,
        specific_humidity: Any,
        *,
        mode: str | int = "moist_masked",
        linear_mixed: bool = False,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Compute ``CUADJTQ`` adjustment via :func:`fullpos.physics.diagnose_cuadjtq`."""
        return self._call_physics(
            "diagnose_cuadjtq",
            self._obj,
            temperature,
            specific_humidity,
            mode=mode,
            linear_mixed=linear_mixed,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def diagnose_wet_bulb_temperature(
        self,
        temperature: Any,
        specific_humidity: Any,
        *,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> xr.DataArray:
        """Compute wet-bulb temperature via :func:`fullpos.physics.diagnose_wet_bulb_temperature`."""
        return self._call_physics(
            "diagnose_wet_bulb_temperature",
            self._obj,
            temperature,
            specific_humidity,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def diagnose_lcl(
        self,
        temperature: Any,
        specific_humidity: Any,
        *,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Compute Lifting Condensation Level via :func:`fullpos.physics.diagnose_lcl`."""
        return self._call_physics(
            "diagnose_lcl",
            self._obj,
            temperature,
            specific_humidity,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def clip_supersaturation(
        self,
        temperature: Any,
        specific_humidity: Any,
        *,
        flag: str | int = "cloud",
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> xr.DataArray:
        """Clip specific humidity to saturation via :func:`fullpos.physics.clip_supersaturation`."""
        return self._call_physics(
            "clip_supersaturation",
            self._obj,
            temperature,
            specific_humidity,
            flag=flag,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def diagnose_monin_obukhov_from_fluxes(
        self,
        slhf: Any,
        ewss: Any,
        nsss: Any,
        temperature: Any,
        specific_humidity: Any,
        pressure: Any,
        height_m: Any,
        *,
        flux_sign: str = "ecmwf_downward",
        accum_seconds: float = 1.0,
        pbl_height_m: float | None = None,
        include_wstar_gustiness: bool = True,
        charnock: float | None = None,
        config: Any = None,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Diagnose Monin-Obukhov scales from surface fluxes via ``fullpos.physics``."""
        return self._call_physics(
            "diagnose_monin_obukhov_from_fluxes",
            self._obj,
            slhf,
            ewss,
            nsss,
            temperature,
            specific_humidity,
            pressure,
            height_m,
            flux_sign=flux_sign,
            accum_seconds=accum_seconds,
            pbl_height_m=pbl_height_m,
            include_wstar_gustiness=include_wstar_gustiness,
            charnock=charnock,
            config=config,
            constants=constants,
            surface_constants=surface_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_monin_obukhov_from_profile(
        self,
        v: Any,
        temperature: Any,
        specific_humidity: Any,
        pressure: Any,
        geopotential: Any,
        dry_static_energy: Any,
        surface_dry_static_energy: Any,
        surface_specific_humidity: Any,
        z0m: Any,
        z0h: Any,
        z0q: Any,
        buoyancy_flux: Any,
        *,
        u_curr: Any = None,
        v_curr: Any = None,
        init_zdl: Any = None,
        kitt: int = 3,
        pbl_height_m: float | None = None,
        config: Any = None,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Diagnose Monin-Obukhov exchange coefficients via ``VEXCS``."""
        return self._call_physics(
            "diagnose_monin_obukhov_from_profile",
            self._obj,
            v,
            temperature,
            specific_humidity,
            pressure,
            geopotential,
            dry_static_energy,
            surface_dry_static_energy,
            surface_specific_humidity,
            z0m,
            z0h,
            z0q,
            buoyancy_flux,
            u_curr=u_curr,
            v_curr=v_curr,
            init_zdl=init_zdl,
            kitt=kitt,
            pbl_height_m=pbl_height_m,
            config=config,
            constants=constants,
            surface_constants=surface_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_sea_roughness(
        self,
        *,
        charnock: float | None = None,
        sea_state_heat: bool = False,
        charnock_hq: float | None = None,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
        """Compute sea roughness lengths ``(z0m, z0h, z0q)`` via ``fullpos.physics``."""
        return self._call_physics(
            "diagnose_sea_roughness",
            self._obj,
            charnock=charnock,
            sea_state_heat=sea_state_heat,
            charnock_hq=charnock_hq,
            constants=constants,
            surface_constants=surface_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_screen_level(
        self,
        v: Any,
        specific_humidity: Any,
        geopotential: Any,
        surface_dry_static_energy: Any,
        dry_static_energy: Any,
        pressure: Any,
        z0m: Any,
        zdl_wind: Any,
        z0ms: Any,
        z0h: Any,
        z0q: Any,
        zdl: Any,
        surface_specific_humidity: Any,
        *,
        pblend: Any = None,
        fblend: Any = None,
        u_curr: Any = None,
        v_curr: Any = None,
        compute_wind: bool = True,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Compute screen-level 10 m winds and 2 m T/Td/q via ``SPPCFL``."""
        return self._call_physics(
            "diagnose_screen_level",
            self._obj,
            v,
            specific_humidity,
            geopotential,
            surface_dry_static_energy,
            dry_static_energy,
            pressure,
            z0m,
            zdl_wind,
            z0ms,
            z0h,
            z0q,
            zdl,
            surface_specific_humidity,
            pblend=pblend,
            fblend=fblend,
            u_curr=u_curr,
            v_curr=v_curr,
            compute_wind=compute_wind,
            constants=constants,
            surface_constants=surface_constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_ocean_skin_temperature(
        self,
        slr: Any,
        sshf: Any,
        slhf: Any,
        ewss: Any,
        nsss: Any,
        u: Any,
        v: Any,
        t_skin_prev: Any,
        sst: Any,
        *,
        u_stokes: Any = None,
        v_stokes: Any = None,
        dt_seconds: float = 900.0,
        cool_skin: bool = True,
        warm_layer: bool = True,
        langmuir: bool = True,
        config: Any = None,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Compute ocean cool-skin / warm-layer skin temperature via ``VOSKIN``."""
        return self._call_physics(
            "diagnose_ocean_skin_temperature",
            self._obj,
            slr,
            sshf,
            slhf,
            ewss,
            nsss,
            u,
            v,
            t_skin_prev,
            sst,
            u_stokes=u_stokes,
            v_stokes=v_stokes,
            dt_seconds=dt_seconds,
            cool_skin=cool_skin,
            warm_layer=warm_layer,
            langmuir=langmuir,
            config=config,
            constants=constants,
            surface_constants=surface_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )


class _ThermoSurfaceDatasetMixin:
    """Moist-thermo and surface-layer ``.fp`` methods for ``xarray.Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]
    _resolve_ds_var: Callable[..., Any]

    def diagnose_satur(
        self,
        *,
        pressure: Any = None,
        temperature: Any = None,
        flag: str | int = "cloud",
        linear_mixed: bool = False,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> xr.DataArray:
        """Compute saturation specific humidity from variables in this ``Dataset``."""
        p_da, t_da = self._resolve_ds(
            (
                (pressure, ("pressure", "p", "pres", "sp", "level"), "pressure"),
                (temperature, ("temperature", "t", "temp", "t2m"), "temperature"),
            )
        )
        return self._call_physics(
            "diagnose_satur",
            p_da,
            t_da,
            flag=flag,
            linear_mixed=linear_mixed,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def diagnose_cuadjtq(
        self,
        *,
        pressure: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        mode: str | int = "moist_masked",
        linear_mixed: bool = False,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Compute ``CUADJTQ`` adjustment from variables in this ``Dataset``."""
        p_da, t_da, q_da = self._resolve_ds(
            (
                (pressure, ("pressure", "p", "pres", "sp", "level"), "pressure"),
                (temperature, ("temperature", "t", "temp", "t2m"), "temperature"),
                (
                    specific_humidity,
                    ("specific_humidity", "q", "hus", "q2m"),
                    "specific_humidity",
                ),
            )
        )
        return self._call_physics(
            "diagnose_cuadjtq",
            p_da,
            t_da,
            q_da,
            mode=mode,
            linear_mixed=linear_mixed,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def diagnose_wet_bulb_temperature(
        self,
        *,
        pressure: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> xr.DataArray:
        """Compute wet-bulb temperature from variables in this ``Dataset``."""
        p_da, t_da, q_da = self._resolve_ds(
            (
                (pressure, ("pressure", "p", "pres", "sp", "level"), "pressure"),
                (temperature, ("temperature", "t", "temp", "t2m"), "temperature"),
                (
                    specific_humidity,
                    ("specific_humidity", "q", "hus", "q2m"),
                    "specific_humidity",
                ),
            )
        )
        return self._call_physics(
            "diagnose_wet_bulb_temperature",
            p_da,
            t_da,
            q_da,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def diagnose_lcl(
        self,
        *,
        pressure: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Compute LCL ``(p_lcl, t_lcl)`` from variables in this ``Dataset``."""
        p_da, t_da, q_da = self._resolve_ds(
            (
                (pressure, ("pressure", "p", "pres", "sp", "level"), "pressure"),
                (temperature, ("temperature", "t", "temp", "t2m"), "temperature"),
                (
                    specific_humidity,
                    ("specific_humidity", "q", "hus", "q2m"),
                    "specific_humidity",
                ),
            )
        )
        return self._call_physics(
            "diagnose_lcl",
            p_da,
            t_da,
            q_da,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def clip_supersaturation(
        self,
        *,
        pressure: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        flag: str | int = "cloud",
        constants: ThermodynamicConstantsLike = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
    ) -> xr.DataArray:
        """Clip specific humidity to saturation from variables in this ``Dataset``."""
        p_da, t_da, q_da = self._resolve_ds(
            (
                (pressure, ("pressure", "p", "pres", "sp", "level"), "pressure"),
                (temperature, ("temperature", "t", "temp", "t2m"), "temperature"),
                (
                    specific_humidity,
                    ("specific_humidity", "q", "hus", "q2m"),
                    "specific_humidity",
                ),
            )
        )
        return self._call_physics(
            "clip_supersaturation",
            p_da,
            t_da,
            q_da,
            flag=flag,
            constants=constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
        )

    def diagnose_monin_obukhov_from_fluxes(
        self,
        *,
        sshf: Any = None,
        slhf: Any = None,
        ewss: Any = None,
        nsss: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        pressure: Any = None,
        height_m: Any = None,
        flux_sign: str = "ecmwf_downward",
        accum_seconds: float = 1.0,
        pbl_height_m: float | None = None,
        include_wstar_gustiness: bool = True,
        charnock: float | None = None,
        config: Any = None,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Diagnose Monin-Obukhov scales from surface flux variables in this ``Dataset``."""
        args = self._resolve_ds(
            (
                (sshf, ("sshf", "hfss"), "sshf"),
                (slhf, ("slhf", "hfls"), "slhf"),
                (ewss, ("ewss", "tauu"), "ewss"),
                (nsss, ("nsss", "tauv"), "nsss"),
                (temperature, ("temperature", "t", "t2m"), "temperature"),
                (
                    specific_humidity,
                    ("specific_humidity", "q", "q2m"),
                    "specific_humidity",
                ),
                (pressure, ("pressure", "sp", "ps", "p"), "pressure"),
                (height_m, ("height_m", "z_m", "z"), "height_m"),
            )
        )
        return self._call_physics(
            "diagnose_monin_obukhov_from_fluxes",
            *args,
            flux_sign=flux_sign,
            accum_seconds=accum_seconds,
            pbl_height_m=pbl_height_m,
            include_wstar_gustiness=include_wstar_gustiness,
            charnock=charnock,
            config=config,
            constants=constants,
            surface_constants=surface_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_monin_obukhov_from_profile(
        self,
        *,
        u: Any = None,
        v: Any = None,
        temperature: Any = None,
        specific_humidity: Any = None,
        pressure: Any = None,
        geopotential: Any = None,
        dry_static_energy: Any = None,
        surface_dry_static_energy: Any = None,
        surface_specific_humidity: Any = None,
        z0m: Any = None,
        z0h: Any = None,
        z0q: Any = None,
        buoyancy_flux: Any = None,
        u_curr: Any = None,
        v_curr: Any = None,
        init_zdl: Any = None,
        kitt: int = 3,
        pbl_height_m: float | None = None,
        config: Any = None,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Diagnose Monin-Obukhov exchange coefficients from profile variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u", "uas"), "u"),
                (v, ("v", "vas"), "v"),
                (temperature, ("temperature", "t"), "temperature"),
                (specific_humidity, ("specific_humidity", "q"), "specific_humidity"),
                (pressure, ("pressure", "sp", "ps", "p"), "pressure"),
                (geopotential, ("geopotential", "z", "geomlev"), "geopotential"),
                (
                    dry_static_energy,
                    ("dry_static_energy", "cptgzlev"),
                    "dry_static_energy",
                ),
                (
                    surface_dry_static_energy,
                    ("surface_dry_static_energy", "cpts"),
                    "surface_dry_static_energy",
                ),
                (
                    surface_specific_humidity,
                    ("surface_specific_humidity", "qsam", "qsa"),
                    "surface_specific_humidity",
                ),
                (z0m, ("z0m",), "z0m"),
                (z0h, ("z0h",), "z0h"),
                (z0q, ("z0q",), "z0q"),
                (buoyancy_flux, ("buoyancy_flux", "buom"), "buoyancy_flux"),
            )
        )
        return self._call_physics(
            "diagnose_monin_obukhov_from_profile",
            *req,
            u_curr=self._resolve_opt_ds(u_curr, "u_curr"),
            v_curr=self._resolve_opt_ds(v_curr, "v_curr"),
            init_zdl=self._resolve_opt_ds(init_zdl, "init_zdl"),
            kitt=kitt,
            pbl_height_m=pbl_height_m,
            config=config,
            constants=constants,
            surface_constants=surface_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_sea_roughness(
        self,
        *,
        u_star: Any = None,
        charnock: float | None = None,
        sea_state_heat: bool = False,
        charnock_hq: float | None = None,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
        """Compute sea roughness lengths ``(z0m, z0h, z0q)`` from ``u_star`` in this ``Dataset``."""
        u_star_da = self._resolve_ds_var(u_star, ("u_star", "ustar"), "u_star")
        return self._call_physics(
            "diagnose_sea_roughness",
            u_star_da,
            charnock=charnock,
            sea_state_heat=sea_state_heat,
            charnock_hq=charnock_hq,
            constants=constants,
            surface_constants=surface_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_screen_level(
        self,
        *,
        u: Any = None,
        v: Any = None,
        specific_humidity: Any = None,
        geopotential: Any = None,
        surface_dry_static_energy: Any = None,
        dry_static_energy: Any = None,
        pressure: Any = None,
        z0m: Any = None,
        zdl_wind: Any = None,
        z0ms: Any = None,
        z0h: Any = None,
        z0q: Any = None,
        zdl: Any = None,
        surface_specific_humidity: Any = None,
        pblend: Any = None,
        fblend: Any = None,
        u_curr: Any = None,
        v_curr: Any = None,
        compute_wind: bool = True,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        moist_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Compute screen-level 10 m winds and 2 m T/Td/q from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (specific_humidity, ("specific_humidity", "q"), "specific_humidity"),
                (geopotential, ("geopotential", "z", "geomlev"), "geopotential"),
                (
                    surface_dry_static_energy,
                    ("surface_dry_static_energy", "cpts"),
                    "surface_dry_static_energy",
                ),
                (
                    dry_static_energy,
                    ("dry_static_energy", "cptgzlev"),
                    "dry_static_energy",
                ),
                (pressure, ("pressure", "sp", "ps", "p"), "pressure"),
                (z0m, ("z0m",), "z0m"),
                (zdl_wind, ("zdl_wind", "zdl", "zeta"), "zdl_wind"),
                (z0ms, ("z0ms", "z0m"), "z0ms"),
                (z0h, ("z0h",), "z0h"),
                (z0q, ("z0q",), "z0q"),
                (zdl, ("zdl", "zeta"), "zdl"),
                (
                    surface_specific_humidity,
                    ("surface_specific_humidity", "qsa", "qsam"),
                    "surface_specific_humidity",
                ),
            )
        )
        return self._call_physics(
            "diagnose_screen_level",
            *req,
            pblend=self._resolve_opt_ds(pblend, "pblend"),
            fblend=self._resolve_opt_ds(fblend, "fblend"),
            u_curr=self._resolve_opt_ds(u_curr, "u_curr"),
            v_curr=self._resolve_opt_ds(v_curr, "v_curr"),
            compute_wind=compute_wind,
            constants=constants,
            surface_constants=surface_constants,
            moist_constants=moist_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_ocean_skin_temperature(
        self,
        *,
        ssr: Any = None,
        slr: Any = None,
        sshf: Any = None,
        slhf: Any = None,
        ewss: Any = None,
        nsss: Any = None,
        u: Any = None,
        v: Any = None,
        t_skin_prev: Any = None,
        sst: Any = None,
        u_stokes: Any = None,
        v_stokes: Any = None,
        dt_seconds: float = 900.0,
        cool_skin: bool = True,
        warm_layer: bool = True,
        langmuir: bool = True,
        config: Any = None,
        constants: ThermodynamicConstantsLike = None,
        surface_constants: Any = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> xr.Dataset:
        """Compute ocean cool-skin / warm-layer skin temperature from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (ssr, ("ssr",), "ssr"),
                (slr, ("slr",), "slr"),
                (sshf, ("sshf", "hfss"), "sshf"),
                (slhf, ("slhf", "hfls"), "slhf"),
                (ewss, ("ewss", "tauu"), "ewss"),
                (nsss, ("nsss", "tauv"), "nsss"),
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (t_skin_prev, ("t_skin_prev", "skt"), "t_skin_prev"),
                (sst, ("sst", "tos"), "sst"),
            )
        )
        return self._call_physics(
            "diagnose_ocean_skin_temperature",
            *req,
            u_stokes=self._resolve_opt_ds(u_stokes, "u_stokes"),
            v_stokes=self._resolve_opt_ds(v_stokes, "v_stokes"),
            dt_seconds=dt_seconds,
            cool_skin=cool_skin,
            warm_layer=warm_layer,
            langmuir=langmuir,
            config=config,
            constants=constants,
            surface_constants=surface_constants,
            chunks=chunks,
            max_mem=max_mem,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )
