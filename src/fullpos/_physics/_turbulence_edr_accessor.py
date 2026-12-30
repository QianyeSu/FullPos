"""xarray ``.fp`` accessor mixins for upper-level ``DIAG_TURB`` and 3-layer ``SUEDRD`` EDR."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass


class _TurbulenceEdrDataArrayMixin:
    """Upper-level and multi-layer turbulence EDR ``.fp`` methods for ``DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]

    def diagnose_upper_level_edr(
        self,
        v: Any,
        tend_udif: Any,
        tend_vdif: Any,
        tenogw_u: Any,
        tenogw_v: Any,
        disscu: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Diagnose OpenIFS CY50R1 ``DIAG_TURB`` upper-level EDR via :func:`fullpos.physics.diagnose_upper_level_edr`."""
        return self._call_physics(
            "diagnose_upper_level_edr",
            self._obj,
            v,
            tend_udif,
            tend_vdif,
            tenogw_u,
            tenogw_v,
            disscu,
            **kwargs,
        )

    def diagnose_multilayer_edr(self, **kwargs: Any) -> dict[str, Any]:
        """Diagnose OpenIFS CY50R1 ``SUEDRD`` multi-layer CAT EDR using this pressure ``DataArray``."""
        return self._call_physics("diagnose_multilayer_edr", self._obj, **kwargs)


class _TurbulenceEdrDatasetMixin:
    """Upper-level and multi-layer turbulence EDR ``.fp`` methods for ``Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]

    def diagnose_upper_level_edr(
        self,
        *,
        u: Any = None,
        v: Any = None,
        tend_udif: Any = None,
        tend_vdif: Any = None,
        tenogw_u: Any = None,
        tenogw_v: Any = None,
        disscu: Any = None,
        compute_ellrod: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Diagnose OpenIFS CY50R1 ``DIAG_TURB`` upper-level EDR from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (tend_udif, ("tend_udif",), "tend_udif"),
                (tend_vdif, ("tend_vdif",), "tend_vdif"),
                (tenogw_u, ("tenogw_u",), "tenogw_u"),
                (tenogw_v, ("tenogw_v",), "tenogw_v"),
                (disscu, ("disscu", "pdisscu"), "disscu"),
            )
        )
        dtdx_v = self._resolve_opt_ds(kwargs.pop("dtdx", None), "dtdx")
        dtdy_v = self._resolve_opt_ds(kwargs.pop("dtdy", None), "dtdy")
        f3d_active = (dtdx_v is not None) or (dtdy_v is not None)
        need_grad = bool(compute_ellrod) or f3d_active

        if need_grad:
            grad_specs = (
                (kwargs.pop("t", None), ("t", "temperature", "temp"), "t"),
                (kwargs.pop("p", None), ("p", "pressure", "pres"), "p"),
                (
                    kwargs.pop("geom", None),
                    ("geom", "geopotential", "z", "phi"),
                    "geom",
                ),
                (kwargs.pop("dudx", None), ("dudx", "pudx"), "dudx"),
                (kwargs.pop("dvdx", None), ("dvdx", "pvdx"), "dvdx"),
                (kwargs.pop("vor", None), ("vor", "vo", "pvor"), "vor"),
                (kwargs.pop("div", None), ("div", "d", "pdiv"), "div"),
            )
            for name, val in zip(
                ("t", "p", "geom", "dudx", "dvdx", "vor", "div"),
                self._resolve_ds(grad_specs),
                strict=False,
            ):
                kwargs[name] = val

        opt_names: list[str] = []
        if any(
            kwargs.get(k) is not None
            for k in (
                "k_type",
                "k_launch",
                "k_heat_top",
                "k_heat_bot",
                "tend_t",
                "paph",
            )
        ) or all(k in self._obj.data_vars for k in ("k_type", "tend_t", "paph")):
            opt_names.extend(["k_type", "tend_t", "paph"])
        if compute_ellrod:
            opt_names.append("ri")
        if f3d_active:
            kwargs["dtdx"] = dtdx_v
            kwargs["dtdy"] = dtdy_v
            opt_names.extend(["orog", "orog_std", "uv_low"])
        for name in opt_names:
            resolved_v = self._resolve_opt_ds(kwargs.pop(name, None), name)
            if resolved_v is not None:
                kwargs[name] = resolved_v

        return self._call_physics(
            "diagnose_upper_level_edr",
            *req,
            compute_ellrod=compute_ellrod,
            **kwargs,
        )

    def diagnose_multilayer_edr(
        self,
        *,
        pressure: Any = None,
        dfr: Any = None,
        edr: Any = None,
        tke: Any = None,
        invritw: Any = None,
        vvsq: Any = None,
        wnd: Any = None,
        dut: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Diagnose OpenIFS CY50R1 ``SUEDRD`` multi-layer CAT EDR from variables in this ``Dataset``."""
        (p_da,) = self._resolve_ds(
            ((pressure, ("pressure", "p", "pres", "pap"), "pressure"),)
        )
        explicit = [dfr, edr, tke, invritw, vvsq, wnd, dut]
        names = ("dfr", "edr", "tke", "invritw", "vvsq", "wnd", "dut")
        if all(v is None for v in explicit):
            resolved = {
                name: (self._obj[name] if name in self._obj.data_vars else None)
                for name in names
            }
        else:
            resolved = {
                name: self._resolve_opt_ds(val, name)
                for name, val in zip(names, explicit, strict=False)
            }
        return self._call_physics(
            "diagnose_multilayer_edr",
            p_da,
            **resolved,
            **kwargs,
        )
