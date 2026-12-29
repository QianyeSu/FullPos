"""Lazy ``.fp.physics`` domain sub-accessors for DataArray and Dataset."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._cloud_optics_mcica_accessor import (
    _CloudOpticsMcicaDataArrayMixin,
    _CloudOpticsMcicaDatasetMixin,
)
from ._convection_accessor import (
    _ConvectionDataArrayMixin,
    _ConvectionDatasetMixin,
)
from ._thermo_surface_accessor import (
    _ThermoSurfaceDataArrayMixin,
    _ThermoSurfaceDatasetMixin,
)
from ._turbulence_edr_accessor import (
    _TurbulenceEdrDataArrayMixin,
    _TurbulenceEdrDatasetMixin,
)
from .aerosol import _AerosolDataArrayMixin, _AerosolDatasetMixin
from .clouds_fog import _CloudsFogDataArrayMixin, _CloudsFogDatasetMixin
from .gravity_wave import (
    _GravityWaveDataArrayMixin,
    _GravityWaveDatasetMixin,
)
from .pbl import _PblDataArrayMixin, _PblDatasetMixin
from .radiation_microphysics import (
    _RadiationMicrophysicsDataArrayMixin,
    _RadiationMicrophysicsDatasetMixin,
)

if TYPE_CHECKING:
    import xarray as xr

    from .land_surface import LandSurfaceConstantsLike


class _PhysicsAccessorBase:
    """Shared base for ``.fp.physics`` DataArray and Dataset sub-accessors."""

    __slots__ = ()
    _obj: Any

    def physics_capabilities(self) -> dict[str, Any]:
        """Return runtime physics capabilities via :func:`fullpos.physics.physics_capabilities`."""
        from ..xarray_accessor import _get_fn

        return _get_fn(".physics", "physics_capabilities")()

    def _call_pbl(self, op_name: str, *args: Any, **kwargs: Any) -> Any:
        from ..xarray_accessor import _call_op

        return _call_op(".physics", op_name, *args, **kwargs)

    def _call_physics(self, op_name: str, *args: Any, **kwargs: Any) -> Any:
        from ..xarray_accessor import _call_op

        return _call_op(".physics", op_name, *args, **kwargs)


class FullposPhysicsDataArrayAccessor(
    _ThermoSurfaceDataArrayMixin,
    _PblDataArrayMixin,
    _CloudsFogDataArrayMixin,
    _CloudOpticsMcicaDataArrayMixin,
    _AerosolDataArrayMixin,
    _ConvectionDataArrayMixin,
    _GravityWaveDataArrayMixin,
    _RadiationMicrophysicsDataArrayMixin,
    _TurbulenceEdrDataArrayMixin,
    _PhysicsAccessorBase,
):
    """CY49R1/CY50R1 physics sub-accessor exposed at ``DataArray.fp.physics``."""

    __slots__ = ("_obj",)

    def __init__(self, xarray_obj: xr.DataArray) -> None:
        self._obj = xarray_obj

    def diagnose_surface_gust(
        self,
        buom: Any,
        ustar: Any,
        u10m: Any,
        v10m: Any,
        *,
        land_constants: LandSurfaceConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> Any:
        """Diagnose 10 m turbulent wind gust from roughness ``self`` via :func:`fullpos.physics.diagnose_surface_gust`."""
        return self._call_physics(
            "diagnose_surface_gust",
            self._obj,
            buom,
            ustar,
            u10m,
            v10m,
            land_constants=land_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )


class FullposPhysicsDatasetAccessor(
    _ThermoSurfaceDatasetMixin,
    _PblDatasetMixin,
    _CloudsFogDatasetMixin,
    _CloudOpticsMcicaDatasetMixin,
    _AerosolDatasetMixin,
    _ConvectionDatasetMixin,
    _GravityWaveDatasetMixin,
    _RadiationMicrophysicsDatasetMixin,
    _TurbulenceEdrDatasetMixin,
    _PhysicsAccessorBase,
):
    """CY49R1/CY50R1 physics sub-accessor exposed at ``Dataset.fp.physics``."""

    __slots__ = ("_obj",)

    def __init__(self, xarray_obj: xr.Dataset) -> None:
        self._obj = xarray_obj

    def _resolve_ds(self, specs: tuple[tuple[Any, tuple[str, ...], str], ...]) -> list[Any]:
        from ..xarray_accessor import _resolve_ds_specs

        return _resolve_ds_specs(self._obj, specs)

    def _resolve_opt_ds(self, val: Any, label: str) -> Any:
        from ..xarray_accessor import _resolve_opt_ds_var

        return _resolve_opt_ds_var(self._obj, val, label)

    def _resolve_ds_var(self, val: Any, candidates: tuple[str, ...], label: str) -> Any:
        from ..xarray_accessor import _resolve_ds_var

        return _resolve_ds_var(self._obj, val, candidates, label)

    def diagnose_surface_gust(
        self,
        *,
        z0m: Any = None,
        buom: Any = None,
        ustar: Any = None,
        u10m: Any = None,
        v10m: Any = None,
        land_constants: LandSurfaceConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: Any = None,
        policy: Any = None,
    ) -> Any:
        """Diagnose 10 m turbulent wind gust from variables in this ``Dataset``."""
        req = self._resolve_ds((
            (z0m, ("z0m", "roughness_length", "z0"), "z0m"),
            (buom, ("buom", "buoyancy_flux", "wstar_buom"), "buom"),
            (ustar, ("ustar", "u_star", "friction_velocity"), "ustar"),
            (u10m, ("u10m", "u10", "10u"), "u10m"),
            (v10m, ("v10m", "v10", "10v"), "v10m"),
        ))
        return self._call_physics(
            "diagnose_surface_gust",
            *req,
            land_constants=land_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )


__all__ = [
    "FullposPhysicsDataArrayAccessor",
    "FullposPhysicsDatasetAccessor",
]
