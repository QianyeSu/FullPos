"""Extracted hybrid-dynamics and spherical mass-correction ``.fp`` accessor mixins."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from ..mass_correction import MassCorrectionConstantsLike
    from .constants import ThermodynamicConstantsLike
    from .hybrid_dynamics import HybridDynamicsConstantsLike

_SP_CANDIDATES = ("sp", "ps", "PS", "lnsp", "surface_pressure")


def _resolve_ds_hybrid_coeffs(
    ds: Any, ak: Any, bk: Any, hybrid_coefficients: Any
) -> tuple[Any, Any, Any]:
    if ak is not None or bk is not None or hybrid_coefficients is not None:
        return ak, bk, hybrid_coefficients
    from ._hybrid import _resolve_hybrid_coeffs_from_context

    resolved = _resolve_hybrid_coeffs_from_context(None, dataset=ds)
    if resolved is not None:
        return resolved[0], resolved[1], None
    return None, None, None


class _HybridDynamicsDataArrayMixin:
    """Hybrid-level dynamics and mass-correction ``.fp`` methods for ``xarray.DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_hybrid_dyn: Callable[..., Any]
    _call_mass_corr: Callable[..., Any]

    def diagnose_gphpre_extended(
        self,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        laprxpk: bool = True,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Compute extended CY49R1 ``GPHPRE`` pressures via :func:`fullpos.diagnose_gphpre_extended`."""
        return self._call_hybrid_dyn(
            "diagnose_gphpre_extended",
            self._obj,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            laprxpk=laprxpk,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpgrxyb(
        self,
        prel: Any,
        prem: Any,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GPGRXYB`` derivatives via :func:`fullpos.diagnose_gpgrxyb`."""
        return self._call_hybrid_dyn(
            "diagnose_gpgrxyb",
            self._obj,
            prel,
            prem,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpgrgeo(
        self,
        rtl: Any,
        rtm: Any,
        lnpr: Any,
        alph: Any,
        lnprl_der: Any,
        lnprm_der: Any,
        alphl_der: Any,
        alphm_der: Any,
        orogl: Any,
        orogm: Any,
        *,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GPGRGEO`` geopotential gradients via :func:`fullpos.diagnose_gpgrgeo`."""
        return self._call_hybrid_dyn(
            "diagnose_gpgrgeo",
            self._obj,
            rtl,
            rtm,
            lnpr,
            alph,
            lnprl_der,
            lnprm_der,
            alphl_der,
            alphm_der,
            orogl,
            orogm,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpgrp(
        self,
        rtl: Any,
        rtm: Any,
        alph: Any,
        alphpll_der: Any,
        alphplm_der: Any,
        phihl: Any,
        phihm: Any,
        *,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GPGRP`` pressure gradient force via :func:`fullpos.diagnose_gpgrp`."""
        return self._call_hybrid_dyn(
            "diagnose_gpgrp",
            self._obj,
            rtl,
            rtm,
            alph,
            alphpll_der,
            alphplm_der,
            phihl,
            phihm,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_geopotential_gradient(
        self,
        tl: Any,
        tm: Any,
        prel: Any,
        prem: Any,
        orogl: Any,
        orogm: Any,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        ps: Any = None,
        q: Any = None,
        ql: Any = None,
        qm: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Fused ``GPGRGEO`` geopotential gradient via :func:`fullpos.diagnose_geopotential_gradient`."""
        return self._call_hybrid_dyn(
            "diagnose_geopotential_gradient",
            self._obj,
            tl,
            tm,
            prel,
            prem,
            orogl,
            orogm,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ps=ps,
            q=q,
            ql=ql,
            qm=qm,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_pressure_gradient_force(
        self,
        tl: Any,
        tm: Any,
        prel: Any,
        prem: Any,
        orogl: Any,
        orogm: Any,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        ps: Any = None,
        q: Any = None,
        ql: Any = None,
        qm: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Fused ``GPGRP`` pressure gradient force via :func:`fullpos.diagnose_pressure_gradient_force`."""
        return self._call_hybrid_dyn(
            "diagnose_pressure_gradient_force",
            self._obj,
            tl,
            tm,
            prel,
            prem,
            orogl,
            orogm,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ps=ps,
            q=q,
            ql=ql,
            qm=qm,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpcty(
        self,
        v: Any,
        div: Any,
        prel: Any,
        prem: Any,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        ps: Any = None,
        pevt: Any = None,
        dphycty: Any = None,
        ldrubc: bool = False,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GPCTY`` continuity fields via :func:`fullpos.diagnose_gpcty`."""
        return self._call_hybrid_dyn(
            "diagnose_gpcty",
            self._obj,
            v,
            div,
            prel,
            prem,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ps=ps,
            pevt=pevt,
            dphycty=dphycty,
            ldrubc=ldrubc,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gppwc(
        self,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        ps: Any = None,
        presh: Any = None,
        half_pressures: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose CY49R1 ``GPPWC`` cumulative tracer mass via :func:`fullpos.diagnose_gppwc`."""
        return self._call_hybrid_dyn(
            "diagnose_gppwc",
            self._obj,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ps=ps,
            presh=presh,
            half_pressures=half_pressures,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gptco3(
        self,
        *,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        surface_pressure: Any = None,
        ps: Any = None,
        delp: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose CY49R1 ``GPTCO3`` total column tracer mass via :func:`fullpos.diagnose_gptco3`."""
        return self._call_hybrid_dyn(
            "diagnose_gptco3",
            self._obj,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ps=ps,
            delp=delp,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def solve_spherical_poisson(
        self,
        *,
        grid: Any = None,
        ntrunc: int | None = None,
        include_chi: bool = True,
        constants: MassCorrectionConstantsLike = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = "auto",
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Solve global spherical Poisson equation via :func:`fullpos.solve_spherical_poisson`."""
        return self._call_mass_corr(
            "solve_spherical_poisson",
            self._obj,
            grid=grid,
            ntrunc=ntrunc,
            include_chi=include_chi,
            constants=constants,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def spectral_flux_divergence(
        self,
        fy: Any,
        *,
        grid: Any = None,
        ntrunc: int | None = None,
        constants: MassCorrectionConstantsLike = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = "auto",
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Compute spherical horizontal flux divergence via :func:`fullpos.spectral_flux_divergence`."""
        return self._call_mass_corr(
            "spectral_flux_divergence",
            self._obj,
            fy,
            grid=grid,
            ntrunc=ntrunc,
            constants=constants,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpmasscor(
        self,
        *,
        grid: Any = None,
        orog: Any = None,
        mass_target: Any,
        mass_current: Any = None,
        mode: str | int = "weighted",
        ntrunc: int | None = None,
        constants: MassCorrectionConstantsLike = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = "auto",
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Apply CY49R1 ``GPMASSCOR`` surface-pressure mass conservation via :func:`fullpos.diagnose_gpmasscor`."""
        return self._call_mass_corr(
            "diagnose_gpmasscor",
            self._obj,
            grid=grid,
            orog=orog,
            mass_target=mass_target,
            mass_current=mass_current,
            mode=mode,
            ntrunc=ntrunc,
            constants=constants,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )


class _HybridDynamicsDatasetMixin:
    """Hybrid-level dynamics and mass-correction ``.fp`` methods for ``xarray.Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_hybrid_dyn: Callable[..., Any]
    _call_mass_corr: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]
    _resolve_ds_var: Callable[..., Any]

    def _resolve_sp_da(self, surface_pressure: Any, sp: Any) -> Any:
        return self._resolve_ds_var(
            surface_pressure if surface_pressure is not None else sp,
            _SP_CANDIDATES,
            "surface_pressure",
        )

    def diagnose_gphpre_extended(
        self,
        *,
        sp: Any = None,
        surface_pressure: Any = None,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        laprxpk: bool = True,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Compute extended CY49R1 ``GPHPRE`` pressures from variables in this ``Dataset``."""
        sp_da = self._resolve_sp_da(surface_pressure, sp)
        ak_r, bk_r, hc_r = _resolve_ds_hybrid_coeffs(
            self._obj, ak, bk, hybrid_coefficients
        )
        return self._call_hybrid_dyn(
            "diagnose_gphpre_extended",
            sp_da,
            ak=ak_r,
            bk=bk_r,
            hybrid_coefficients=hc_r,
            laprxpk=laprxpk,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpgrxyb(
        self,
        *,
        sp: Any = None,
        surface_pressure: Any = None,
        prel: Any = None,
        prem: Any = None,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GPGRXYB`` derivatives from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (
                    surface_pressure if surface_pressure is not None else sp,
                    _SP_CANDIDATES,
                    "surface_pressure",
                ),
                (prel, ("prel", "dps_dx", "spl"), "prel"),
                (prem, ("prem", "dps_dy", "spm"), "prem"),
            )
        )
        ak_r, bk_r, hc_r = _resolve_ds_hybrid_coeffs(
            self._obj, ak, bk, hybrid_coefficients
        )
        return self._call_hybrid_dyn(
            "diagnose_gpgrxyb",
            *req,
            ak=ak_r,
            bk=bk_r,
            hybrid_coefficients=hc_r,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpgrgeo(
        self,
        *,
        rt: Any = None,
        rtl: Any = None,
        rtm: Any = None,
        lnpr: Any = None,
        alph: Any = None,
        lnprl_der: Any = None,
        lnprm_der: Any = None,
        alphl_der: Any = None,
        alphm_der: Any = None,
        orogl: Any = None,
        orogm: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GPGRGEO`` geopotential gradients from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (rt, ("rt",), "rt"),
                (rtl, ("rtl",), "rtl"),
                (rtm, ("rtm",), "rtm"),
                (lnpr, ("lnpr",), "lnpr"),
                (alph, ("alph",), "alph"),
                (lnprl_der, ("lnprl_der", "lnprl"), "lnprl_der"),
                (lnprm_der, ("lnprm_der", "lnprm"), "lnprm_der"),
                (alphl_der, ("alphl_der", "alphl"), "alphl_der"),
                (alphm_der, ("alphm_der", "alphm"), "alphm_der"),
                (orogl, ("orogl",), "orogl"),
                (orogm, ("orogm",), "orogm"),
            )
        )
        return self._call_hybrid_dyn(
            "diagnose_gpgrgeo",
            *req,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpgrp(
        self,
        *,
        rt: Any = None,
        rtl: Any = None,
        rtm: Any = None,
        alph: Any = None,
        alphpll_der: Any = None,
        alphplm_der: Any = None,
        phihl: Any = None,
        phihm: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GPGRP`` pressure gradient force from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (rt, ("rt",), "rt"),
                (rtl, ("rtl",), "rtl"),
                (rtm, ("rtm",), "rtm"),
                (alph, ("alph",), "alph"),
                (alphpll_der, ("alphpll_der", "alphpll"), "alphpll_der"),
                (alphplm_der, ("alphplm_der", "alphplm"), "alphplm_der"),
                (phihl, ("phihl",), "phihl"),
                (phihm, ("phihm",), "phihm"),
            )
        )
        return self._call_hybrid_dyn(
            "diagnose_gpgrp",
            *req,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def _run_ds_fused_geo_pgf(
        self,
        op: str,
        *,
        t: Any,
        tl: Any,
        tm: Any,
        prel: Any,
        prem: Any,
        orogl: Any,
        orogm: Any,
        sp: Any,
        surface_pressure: Any,
        ak: Any,
        bk: Any,
        hybrid_coefficients: Any,
        q: Any,
        ql: Any,
        qm: Any,
        vertical_dim: str | None,
        half_level_dim: str | None,
        axis: int,
        chunks: Any,
        constants: ThermodynamicConstantsLike,
        hd_constants: HybridDynamicsConstantsLike,
        max_mem: int | float | str | None,
        clamp_low_ram: bool | None,
        num_threads: int | None,
        keep_attrs: bool,
    ) -> dict[str, Any]:
        req = self._resolve_ds(
            (
                (t, ("t", "temperature", "temp"), "t"),
                (tl, ("tl", "dt_dx"), "tl"),
                (tm, ("tm", "dt_dy"), "tm"),
                (prel, ("prel", "dps_dx", "spl"), "prel"),
                (prem, ("prem", "dps_dy", "spm"), "prem"),
                (orogl, ("orogl",), "orogl"),
                (orogm, ("orogm",), "orogm"),
            )
        )
        sp_da = self._resolve_sp_da(surface_pressure, sp)
        ak_r, bk_r, hc_r = _resolve_ds_hybrid_coeffs(
            self._obj, ak, bk, hybrid_coefficients
        )
        return self._call_hybrid_dyn(
            op,
            *req,
            ak=ak_r,
            bk=bk_r,
            hybrid_coefficients=hc_r,
            surface_pressure=sp_da,
            q=self._resolve_opt_ds(q, "q"),
            ql=self._resolve_opt_ds(ql, "ql"),
            qm=self._resolve_opt_ds(qm, "qm"),
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_geopotential_gradient(
        self,
        *,
        t: Any = None,
        tl: Any = None,
        tm: Any = None,
        prel: Any = None,
        prem: Any = None,
        orogl: Any = None,
        orogm: Any = None,
        sp: Any = None,
        surface_pressure: Any = None,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        q: Any = None,
        ql: Any = None,
        qm: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Fused ``GPGRGEO`` geopotential gradient from variables in this ``Dataset``."""
        return self._run_ds_fused_geo_pgf(
            "diagnose_geopotential_gradient",
            t=t,
            tl=tl,
            tm=tm,
            prel=prel,
            prem=prem,
            orogl=orogl,
            orogm=orogm,
            sp=sp,
            surface_pressure=surface_pressure,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            q=q,
            ql=ql,
            qm=qm,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_pressure_gradient_force(
        self,
        *,
        t: Any = None,
        tl: Any = None,
        tm: Any = None,
        prel: Any = None,
        prem: Any = None,
        orogl: Any = None,
        orogm: Any = None,
        sp: Any = None,
        surface_pressure: Any = None,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        q: Any = None,
        ql: Any = None,
        qm: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Fused ``GPGRP`` pressure gradient force from variables in this ``Dataset``."""
        return self._run_ds_fused_geo_pgf(
            "diagnose_pressure_gradient_force",
            t=t,
            tl=tl,
            tm=tm,
            prel=prel,
            prem=prem,
            orogl=orogl,
            orogm=orogm,
            sp=sp,
            surface_pressure=surface_pressure,
            ak=ak,
            bk=bk,
            hybrid_coefficients=hybrid_coefficients,
            q=q,
            ql=ql,
            qm=qm,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpcty(
        self,
        *,
        u: Any = None,
        v: Any = None,
        div: Any = None,
        prel: Any = None,
        prem: Any = None,
        sp: Any = None,
        surface_pressure: Any = None,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        pevt: Any = None,
        dphycty: Any = None,
        ldrubc: bool = False,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        hd_constants: HybridDynamicsConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GPCTY`` continuity fields from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u", "U", "ua"), "u"),
                (v, ("v", "V", "va"), "v"),
                (div, ("div", "d", "divergence"), "div"),
                (prel, ("prel", "dps_dx", "spl"), "prel"),
                (prem, ("prem", "dps_dy", "spm"), "prem"),
            )
        )
        sp_da = self._resolve_sp_da(surface_pressure, sp)
        ak_r, bk_r, hc_r = _resolve_ds_hybrid_coeffs(
            self._obj, ak, bk, hybrid_coefficients
        )
        return self._call_hybrid_dyn(
            "diagnose_gpcty",
            *req,
            ak=ak_r,
            bk=bk_r,
            hybrid_coefficients=hc_r,
            surface_pressure=sp_da,
            pevt=self._resolve_opt_ds(pevt, "pevt"),
            dphycty=self._resolve_opt_ds(dphycty, "dphycty"),
            ldrubc=ldrubc,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            hd_constants=hd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gppwc(
        self,
        *,
        q: Any = None,
        sp: Any = None,
        surface_pressure: Any = None,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        presh: Any = None,
        half_pressures: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose CY49R1 ``GPPWC`` cumulative tracer mass from variables in this ``Dataset``."""
        q_da = self._resolve_ds_var(q, ("q", "Q", "hus", "specific_humidity"), "q")
        ph_arg = self._resolve_opt_ds(
            presh if presh is not None else half_pressures, "presh"
        )
        if ph_arg is not None:
            return self._call_hybrid_dyn(
                "diagnose_gppwc",
                q_da,
                presh=ph_arg,
                vertical_dim=vertical_dim,
                half_level_dim=half_level_dim,
                axis=axis,
                chunks=chunks,
                constants=constants,
                max_mem=max_mem,
                clamp_low_ram=clamp_low_ram,
                num_threads=num_threads,
                keep_attrs=keep_attrs,
            )
        sp_da = self._resolve_sp_da(surface_pressure, sp)
        ak_r, bk_r, hc_r = _resolve_ds_hybrid_coeffs(
            self._obj, ak, bk, hybrid_coefficients
        )
        return self._call_hybrid_dyn(
            "diagnose_gppwc",
            q_da,
            ak=ak_r,
            bk=bk_r,
            hybrid_coefficients=hc_r,
            surface_pressure=sp_da,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gptco3(
        self,
        *,
        o3: Any = None,
        sp: Any = None,
        surface_pressure: Any = None,
        ak: Any = None,
        bk: Any = None,
        hybrid_coefficients: Any = None,
        delp: Any = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Diagnose CY49R1 ``GPTCO3`` total column tracer mass from variables in this ``Dataset``."""
        o3_da = self._resolve_ds_var(o3, ("o3", "O3", "go3", "q"), "o3")
        dp_arg = self._resolve_opt_ds(delp, "delp")
        if dp_arg is not None:
            return self._call_hybrid_dyn(
                "diagnose_gptco3",
                o3_da,
                delp=dp_arg,
                vertical_dim=vertical_dim,
                axis=axis,
                chunks=chunks,
                constants=constants,
                max_mem=max_mem,
                clamp_low_ram=clamp_low_ram,
                num_threads=num_threads,
                keep_attrs=keep_attrs,
            )
        sp_da = self._resolve_sp_da(surface_pressure, sp)
        ak_r, bk_r, hc_r = _resolve_ds_hybrid_coeffs(
            self._obj, ak, bk, hybrid_coefficients
        )
        return self._call_hybrid_dyn(
            "diagnose_gptco3",
            o3_da,
            ak=ak_r,
            bk=bk_r,
            hybrid_coefficients=hc_r,
            surface_pressure=sp_da,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def solve_spherical_poisson(
        self,
        *,
        rhs: Any = None,
        grid: Any = None,
        ntrunc: int | None = None,
        include_chi: bool = True,
        constants: MassCorrectionConstantsLike = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = "auto",
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Solve global spherical Poisson equation from a variable in this ``Dataset``."""
        rhs_da = self._resolve_ds_var(rhs, ("rhs", "div", "residual"), "rhs")
        return self._call_mass_corr(
            "solve_spherical_poisson",
            rhs_da,
            grid=grid,
            ntrunc=ntrunc,
            include_chi=include_chi,
            constants=constants,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def spectral_flux_divergence(
        self,
        *,
        fx: Any = None,
        fy: Any = None,
        grid: Any = None,
        ntrunc: int | None = None,
        constants: MassCorrectionConstantsLike = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = "auto",
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> Any:
        """Compute spherical horizontal flux divergence from variables in this ``Dataset``."""
        fx_da, fy_da = self._resolve_ds(
            ((fx, ("fx", "f_u", "u"), "fx"), (fy, ("fy", "f_v", "v"), "fy"))
        )
        return self._call_mass_corr(
            "spectral_flux_divergence",
            fx_da,
            fy_da,
            grid=grid,
            ntrunc=ntrunc,
            constants=constants,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_gpmasscor(
        self,
        *,
        lnsp: Any = None,
        orog: Any = None,
        grid: Any = None,
        mass_target: Any,
        mass_current: Any = None,
        mode: str | int = "weighted",
        ntrunc: int | None = None,
        constants: MassCorrectionConstantsLike = None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | Literal["auto"] | None = "auto",
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Apply CY49R1 ``GPMASSCOR`` surface-pressure mass conservation on this ``Dataset``."""
        lnsp_da = self._resolve_ds_var(lnsp, ("lnsp", "LNSP"), "lnsp")
        return self._call_mass_corr(
            "diagnose_gpmasscor",
            lnsp_da,
            grid=grid,
            orog=self._resolve_opt_ds(orog, "orog"),
            mass_target=mass_target,
            mass_current=mass_current,
            mode=mode,
            ntrunc=ntrunc,
            constants=constants,
            axis=axis,
            chunk_size=chunk_size,
            forward_chunk_size=True,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )
