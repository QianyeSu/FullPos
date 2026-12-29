"""Legacy OpenIFS / ARPEGE Fortran-named compatibility aliases.

All symbols in this module are lazy PEP 562 deprecation shims that emit
:class:`DeprecationWarning` when called and delegate to their plain-English
counterparts in :mod:`fullpos`.

Prefer importing the plain-English primary names directly from :mod:`fullpos`:

.. list-table:: Legacy Fortran Alias Mapping
   :header-rows: 1

   * - Legacy Fortran Name
     - Plain-English Replacement
   * - ``ctvtot``
     - :func:`fullpos.convert_virtual_temperature`
   * - ``gpept``
     - :func:`fullpos.diagnose_equivalent_potential_temperature`
   * - ``gpiet``
     - :func:`fullpos.diagnose_isobaric_equivalent_temperature`
   * - ``pressure_pp2dint``
     - :func:`fullpos.interpolate_pressure_2d`
   * - ``diagnose_seapre``
     - :func:`fullpos.find_standard_pressure_level`
   * - ``fpuv2kp``
     - :func:`fullpos.diagnose_wind_potentials`
   * - ``verderfe``
     - :func:`fullpos.vertical_finite_element_derivative`
   * - ``verints``
     - :func:`fullpos.vertical_finite_element_integral`
   * - ``diagnose_gpcty``
     - :func:`fullpos.diagnose_continuity_vertical_velocity`
   * - ``diagnose_gpgrxyb``
     - :func:`fullpos.diagnose_hybrid_pressure_gradient_factors`
   * - ``diagnose_gphpre_extended``
     - :func:`fullpos.diagnose_hybrid_level_pressures`
   * - ``diagnose_gppwc``
     - :func:`fullpos.diagnose_cumulative_column_tracer_mass`
   * - ``diagnose_gptco3``
     - :func:`fullpos.diagnose_total_column_tracer_mass`
   * - ``diagnose_gpgrgeo``
     - :func:`fullpos.diagnose_hybrid_geopotential_gradient`
   * - ``diagnose_gpgrp``
     - :func:`fullpos.diagnose_hybrid_pressure_gradient_force`
   * - ``diagnose_gpmasscor``
     - :func:`fullpos.diagnose_global_mass_correction`
   * - ``diagnose_surface_achmt``
     - :func:`fullpos.diagnose_surface_screen_level`
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from ._deprecation import make_deprecated_alias

# Maps legacy Fortran-coded name -> (owning_module, plain_english_name)
_LEGACY_ALIAS_TARGETS: dict[str, tuple[str, str]] = {
    "ctvtot": ("fullpos.vertical", "convert_virtual_temperature"),
    "diagnose_gpcty": ("fullpos.vertical", "diagnose_continuity_vertical_velocity"),
    "diagnose_gpgrgeo": ("fullpos.vertical", "diagnose_hybrid_geopotential_gradient"),
    "diagnose_gpgrp": ("fullpos.vertical", "diagnose_hybrid_pressure_gradient_force"),
    "diagnose_gpgrxyb": ("fullpos.vertical", "diagnose_hybrid_pressure_gradient_factors"),
    "diagnose_gphpre_extended": ("fullpos.vertical", "diagnose_hybrid_level_pressures"),
    "diagnose_gpmasscor": ("fullpos.mass_correction", "diagnose_global_mass_correction"),
    "diagnose_gppwc": ("fullpos.vertical", "diagnose_cumulative_column_tracer_mass"),
    "diagnose_gptco3": ("fullpos.vertical", "diagnose_total_column_tracer_mass"),
    "diagnose_seapre": ("fullpos.vertical", "find_standard_pressure_level"),
    "diagnose_surface_achmt": ("fullpos.surface", "diagnose_surface_screen_level"),
    "fpuv2kp": ("fullpos.spectral", "diagnose_wind_potentials"),
    "gpept": ("fullpos.vertical", "diagnose_equivalent_potential_temperature"),
    "gpiet": ("fullpos.vertical", "diagnose_isobaric_equivalent_temperature"),
    "pressure_pp2dint": ("fullpos.vertical", "interpolate_pressure_2d"),
    "verderfe": ("fullpos.vertical", "vertical_finite_element_derivative"),
    "verints": ("fullpos.vertical", "vertical_finite_element_integral"),
}

LEGACY_ALIAS_MAP: dict[str, str] = {
    legacy: plain for legacy, (_, plain) in _LEGACY_ALIAS_TARGETS.items()
}

__all__ = sorted((*_LEGACY_ALIAS_TARGETS, "LEGACY_ALIAS_MAP"))


def __getattr__(name: str) -> Any:
    target = _LEGACY_ALIAS_TARGETS.get(name)
    if target is not None:
        module_name, plain_name = target
        primary_fn = getattr(import_module(module_name), plain_name)
        shim = make_deprecated_alias(primary_fn, name, plain_name)
        globals()[name] = shim
        return shim
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
