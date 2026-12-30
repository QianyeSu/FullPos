"""xarray ``.fp`` accessor mixins for Météo-France visibility/precip, ACRANEB cloud optics, and McICA."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from .._resource_budget import PlannerPolicy, ResourceBudget
from .._vertical.constants import ThermodynamicConstantsLike

if TYPE_CHECKING:
    from .cloud_optics_mcica import (
        Acraneb2CloudOpticsConstantsLike,
        AcranebCloudOpticsConstantsLike,
        McicaConstantsLike,
        MeteoFrancePrecipConstantsLike,
        MeteoFranceVisibilityConstantsLike,
    )


class _CloudOpticsMcicaDataArrayMixin:
    """Météo-France visibility/precip, ACRANEB cloud optics, and McICA ``.fp`` methods for ``DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]

    def diagnose_hydrometeor_visibility(
        self,
        qr: Any,
        qi: Any,
        qs: Any,
        qg: Any,
        *,
        beta_cloud_km: Any = None,
        visibility_constants: MeteoFranceVisibilityConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Diagnose Stoelinga-Warner hydrometeor visibility via :func:`fullpos.physics.diagnose_hydrometeor_visibility`."""
        return self._call_physics(
            "diagnose_hydrometeor_visibility",
            self._obj,
            qr,
            qi,
            qs,
            qg,
            beta_cloud_km=beta_cloud_km,
            visibility_constants=visibility_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_dprecips_xfu(
        self,
        *,
        stat: str | int = "frequent",
        reset: bool = True,
        precip_constants: MeteoFrancePrecipConstantsLike = None,
        dim: str | None = None,
        axis: int = 0,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Aggregate Météo-France ``DPRECIPS_XFU`` precipitation type via :func:`fullpos.physics.diagnose_dprecips_xfu`."""
        return self._call_physics(
            "diagnose_dprecips_xfu",
            self._obj,
            stat=stat,
            reset=reset,
            precip_constants=precip_constants,
            dim=dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_ac_cloud_model(
        self,
        pneb: Any,
        pqi: Any,
        pql: Any,
        pr: Any,
        paprsf: Any,
        pt: Any,
        *,
        pepsneb: float = 1.0e-12,
        optics_constants: AcranebCloudOpticsConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Diagnose ACRANEB cloud optics via :func:`fullpos.physics.diagnose_ac_cloud_model`."""
        return self._call_physics(
            "diagnose_ac_cloud_model",
            self._obj,
            pneb,
            pqi,
            pql,
            pr,
            paprsf,
            pt,
            pepsneb=pepsneb,
            optics_constants=optics_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_ac_cloud_model2(
        self,
        pneb: Any,
        pqi: Any,
        pql: Any,
        pr: Any,
        paprsf: Any,
        pt: Any,
        pdeosa: Any,
        *,
        daylight_mask: Any = None,
        optics_constants: Acraneb2CloudOpticsConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Diagnose ACRANEB2 cloud optics via :func:`fullpos.physics.diagnose_ac_cloud_model2`."""
        return self._call_physics(
            "diagnose_ac_cloud_model2",
            self._obj,
            pneb,
            pqi,
            pql,
            pr,
            paprsf,
            pt,
            pdeosa,
            daylight_mask=daylight_mask,
            optics_constants=optics_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_mcica_clouds(
        self,
        pliqwcin: Any,
        picewcin: Any,
        psnowcin: Any,
        prlc_cf: Any,
        prlc_cw: Any,
        pglat: Any,
        pglon: Any,
        psigma_qcw: Any,
        pt: Any,
        pap: Any,
        *,
        nx_loc: int = 150,
        ldpph: bool = False,
        ldmaxran: bool = True,
        xcw: Any = None,
        mcica_constants: McicaConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        subcolumn_dim: str = "subcolumn",
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Generate McICA cloud subcolumns via :func:`fullpos.physics.diagnose_mcica_clouds`."""
        return self._call_physics(
            "diagnose_mcica_clouds",
            self._obj,
            pliqwcin,
            picewcin,
            psnowcin,
            prlc_cf,
            prlc_cw,
            pglat,
            pglon,
            psigma_qcw,
            pt,
            pap,
            nx_loc=nx_loc,
            ldpph=ldpph,
            ldmaxran=ldmaxran,
            xcw=xcw,
            mcica_constants=mcica_constants,
            constants=constants,
            subcolumn_dim=subcolumn_dim,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_mcica_generator(
        self,
        pavg_cf: Any,
        pavg_qlw: Any,
        pavg_qiw: Any,
        pavg_qsw: Any,
        pglat: Any,
        pglon: Any,
        prlc_cf: Any,
        prlc_cw: Any,
        psigma_qcw: Any,
        *,
        nx_loc: int = 150,
        ldpph: bool = False,
        ldmaxran: bool = True,
        xcw: Any = None,
        mcica_constants: McicaConstantsLike = None,
        subcolumn_dim: str = "subcolumn",
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Generate McICA cloud subcolumns via :func:`fullpos.physics.diagnose_mcica_generator`."""
        return self._call_physics(
            "diagnose_mcica_generator",
            self._obj,
            pavg_cf,
            pavg_qlw,
            pavg_qiw,
            pavg_qsw,
            pglat,
            pglon,
            prlc_cf,
            prlc_cw,
            psigma_qcw,
            nx_loc=nx_loc,
            ldpph=ldpph,
            ldmaxran=ldmaxran,
            xcw=xcw,
            mcica_constants=mcica_constants,
            subcolumn_dim=subcolumn_dim,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def tabulate_mcica_xcw(
        self,
        nmci1: int = 1000,
        nmci2: int = 140,
        *,
        mcica_constants: McicaConstantsLike = None,
        num_threads: int | None = None,
    ) -> Any:
        """Tabulate McICA Gamma-PDF quantile table via :func:`fullpos.physics.tabulate_mcica_xcw`."""
        from .cloud_optics_mcica import tabulate_mcica_xcw as _tabulate

        return _tabulate(
            nmci1,
            nmci2,
            mcica_constants=mcica_constants,
            num_threads=num_threads,
        )


class _CloudOpticsMcicaDatasetMixin:
    """Météo-France visibility/precip, ACRANEB cloud optics, and McICA ``.fp`` methods for ``Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]

    def diagnose_hydrometeor_visibility(
        self,
        *,
        rho: Any = None,
        qr: Any = None,
        qi: Any = None,
        qs: Any = None,
        qg: Any = None,
        beta_cloud_km: Any = None,
        visibility_constants: MeteoFranceVisibilityConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Diagnose Stoelinga-Warner hydrometeor visibility from variables in this ``Dataset``."""
        rho_da, qr_da, qi_da, qs_da, qg_da = self._resolve_ds(
            (
                (rho, ("rho", "air_density", "density"), "rho"),
                (qr, ("qr", "q_rain", "crwc"), "qr"),
                (qi, ("qi", "q_ice", "ciwc"), "qi"),
                (qs, ("qs", "q_snow", "cswc"), "qs"),
                (qg, ("qg", "q_graupel", "cgrwc", "grwc"), "qg"),
            )
        )
        return self._call_physics(
            "diagnose_hydrometeor_visibility",
            rho_da,
            qr_da,
            qi_da,
            qs_da,
            qg_da,
            beta_cloud_km=self._resolve_opt_ds(beta_cloud_km, "beta_cloud_km"),
            visibility_constants=visibility_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_dprecips_xfu(
        self,
        *,
        dprecips: Any = None,
        stat: str | int = "frequent",
        reset: bool = True,
        precip_constants: MeteoFrancePrecipConstantsLike = None,
        dim: str | None = None,
        axis: int = 0,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Aggregate Météo-France ``DPRECIPS_XFU`` precipitation type from this ``Dataset``."""
        (dp_da,) = self._resolve_ds(
            ((dprecips, ("dprecips", "precip_type"), "dprecips"),)
        )
        return self._call_physics(
            "diagnose_dprecips_xfu",
            dp_da,
            stat=stat,
            reset=reset,
            precip_constants=precip_constants,
            dim=dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_ac_cloud_model(
        self,
        *,
        pdelp: Any = None,
        pneb: Any = None,
        pqi: Any = None,
        pql: Any = None,
        pr: Any = None,
        paprsf: Any = None,
        pt: Any = None,
        pepsneb: float = 1.0e-12,
        optics_constants: AcranebCloudOpticsConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Diagnose ACRANEB cloud optics from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (pdelp, ("pdelp", "delp", "dp"), "pdelp"),
                (pneb, ("pneb", "neb", "cc", "cloud_frac", "a"), "pneb"),
                (pqi, ("pqi", "qi", "q_ice", "ciwc"), "pqi"),
                (pql, ("pql", "ql", "q_liq", "clwc"), "pql"),
                (pr, ("pr", "r", "r_moist"), "pr"),
                (paprsf, ("paprsf", "pap", "p", "pressure", "pres"), "paprsf"),
                (pt, ("pt", "t", "temperature", "temp"), "pt"),
            )
        )
        return self._call_physics(
            "diagnose_ac_cloud_model",
            *req,
            pepsneb=pepsneb,
            optics_constants=optics_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_ac_cloud_model2(
        self,
        *,
        pdelp: Any = None,
        pneb: Any = None,
        pqi: Any = None,
        pql: Any = None,
        pr: Any = None,
        paprsf: Any = None,
        pt: Any = None,
        pdeosa: Any = None,
        daylight_mask: Any = None,
        optics_constants: Acraneb2CloudOpticsConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Diagnose ACRANEB2 cloud optics from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (pdelp, ("pdelp", "delp", "dp"), "pdelp"),
                (pneb, ("pneb", "neb", "cc", "cloud_frac", "a"), "pneb"),
                (pqi, ("pqi", "qi", "q_ice", "ciwc"), "pqi"),
                (pql, ("pql", "ql", "q_liq", "clwc"), "pql"),
                (pr, ("pr", "r", "r_moist"), "pr"),
                (paprsf, ("paprsf", "pap", "p", "pressure", "pres"), "paprsf"),
                (pt, ("pt", "t", "temperature", "temp"), "pt"),
                (pdeosa, ("pdeosa", "deosa"), "pdeosa"),
            )
        )
        return self._call_physics(
            "diagnose_ac_cloud_model2",
            *req,
            daylight_mask=self._resolve_opt_ds(daylight_mask, "daylight_mask"),
            optics_constants=optics_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_mcica_clouds(
        self,
        *,
        pnua: Any = None,
        pliqwcin: Any = None,
        picewcin: Any = None,
        psnowcin: Any = None,
        prlc_cf: Any = None,
        prlc_cw: Any = None,
        pglat: Any = None,
        pglon: Any = None,
        psigma_qcw: Any = None,
        pt: Any = None,
        pap: Any = None,
        nx_loc: int = 150,
        ldpph: bool = False,
        ldmaxran: bool = True,
        xcw: Any = None,
        mcica_constants: McicaConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        subcolumn_dim: str = "subcolumn",
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Generate McICA cloud subcolumns from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (pnua, ("pnua", "cc", "cloud_frac", "a"), "pnua"),
                (pliqwcin, ("pliqwcin", "ql", "q_liq", "clwc"), "pliqwcin"),
                (picewcin, ("picewcin", "qi", "q_ice", "ciwc"), "picewcin"),
                (psnowcin, ("psnowcin", "qs", "q_snow", "cswc"), "psnowcin"),
                (prlc_cf, ("prlc_cf", "rlc_cf"), "prlc_cf"),
                (prlc_cw, ("prlc_cw", "rlc_cw"), "prlc_cw"),
                (pglat, ("pglat", "lat", "latitude"), "pglat"),
                (pglon, ("pglon", "lon", "longitude"), "pglon"),
                (psigma_qcw, ("psigma_qcw", "sigma_qcw"), "psigma_qcw"),
                (pt, ("pt", "t", "temperature", "temp"), "pt"),
                (pap, ("pap", "p", "pressure", "pres"), "pap"),
            )
        )
        return self._call_physics(
            "diagnose_mcica_clouds",
            *req,
            nx_loc=nx_loc,
            ldpph=ldpph,
            ldmaxran=ldmaxran,
            xcw=self._resolve_opt_ds(xcw, "xcw"),
            mcica_constants=mcica_constants,
            constants=constants,
            subcolumn_dim=subcolumn_dim,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_mcica_generator(
        self,
        *,
        pzf: Any = None,
        pavg_cf: Any = None,
        pavg_qlw: Any = None,
        pavg_qiw: Any = None,
        pavg_qsw: Any = None,
        pglat: Any = None,
        pglon: Any = None,
        prlc_cf: Any = None,
        prlc_cw: Any = None,
        psigma_qcw: Any = None,
        nx_loc: int = 150,
        ldpph: bool = False,
        ldmaxran: bool = True,
        xcw: Any = None,
        mcica_constants: McicaConstantsLike = None,
        subcolumn_dim: str = "subcolumn",
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Generate McICA cloud subcolumns from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (pzf, ("pzf", "zf", "dz"), "pzf"),
                (pavg_cf, ("pavg_cf", "pnua", "cc", "cloud_frac", "a"), "pavg_cf"),
                (pavg_qlw, ("pavg_qlw", "qlw"), "pavg_qlw"),
                (pavg_qiw, ("pavg_qiw", "qiw"), "pavg_qiw"),
                (pavg_qsw, ("pavg_qsw", "qsw"), "pavg_qsw"),
                (pglat, ("pglat", "lat", "latitude"), "pglat"),
                (pglon, ("pglon", "lon", "longitude"), "pglon"),
                (prlc_cf, ("prlc_cf", "rlc_cf"), "prlc_cf"),
                (prlc_cw, ("prlc_cw", "rlc_cw"), "prlc_cw"),
                (psigma_qcw, ("psigma_qcw", "sigma_qcw"), "psigma_qcw"),
            )
        )
        return self._call_physics(
            "diagnose_mcica_generator",
            *req,
            nx_loc=nx_loc,
            ldpph=ldpph,
            ldmaxran=ldmaxran,
            xcw=self._resolve_opt_ds(xcw, "xcw"),
            mcica_constants=mcica_constants,
            subcolumn_dim=subcolumn_dim,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def tabulate_mcica_xcw(
        self,
        nmci1: int = 1000,
        nmci2: int = 140,
        *,
        mcica_constants: McicaConstantsLike = None,
        num_threads: int | None = None,
    ) -> Any:
        """Tabulate McICA Gamma-PDF quantile table via :func:`fullpos.physics.tabulate_mcica_xcw`."""
        from .cloud_optics_mcica import tabulate_mcica_xcw as _tabulate

        return _tabulate(
            nmci1,
            nmci2,
            mcica_constants=mcica_constants,
            num_threads=num_threads,
        )
