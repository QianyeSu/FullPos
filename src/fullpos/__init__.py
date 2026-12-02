"""Top-level package for fullpos.

Public convenience exports are resolved lazily so ``import fullpos`` stays
lightweight and does not import compiled extensions until they are needed.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any

try:
    __version__ = version("fullpos")
except PackageNotFoundError:  # pragma: no cover - local source tree fallback
    __version__ = "0.2.0a0"

_OBJECT_EXPORTS = {
    "Regridder": ("fullpos.regridder", "Regridder"),
    "RegularLatLonGrid": ("fullpos.grids", "RegularLatLonGrid"),
    "SpectralFilter": ("fullpos.filters", "SpectralFilter"),
    "StretchedSpectralFilter": ("fullpos.filters", "StretchedSpectralFilter"),
    "apply_stretched_filter": ("fullpos.filters", "apply_stretched_filter"),
    "average_interpolate": ("fullpos.interpolation", "average_interpolate"),
    "backend_info": ("fullpos.diagnostics", "backend_info"),
    "bilinear_interpolate": ("fullpos.interpolation", "bilinear_interpolate"),
    "build_stretched_filter_matrix": ("fullpos.filters", "build_stretched_filter_matrix"),
    "capabilities": ("fullpos.diagnostics", "capabilities"),
    "diagnose_geopotential": ("fullpos.vertical", "diagnose_geopotential"),
    "diagnose_msl": ("fullpos.vertical", "diagnose_msl"),
    "diagnose_potential_vorticity": ("fullpos.vertical", "diagnose_potential_vorticity"),
    "diagnose_relative_humidity": ("fullpos.vertical", "diagnose_relative_humidity"),
    "doctor": ("fullpos.diagnostics", "doctor"),
    "filter_spectral_coefficients": ("fullpos.filters", "filter_spectral_coefficients"),
    "fpfilter_profile": ("fullpos.filters", "fpfilter_profile"),
    "fpint4x_kernel": ("fullpos.interpolation.kernels", "fpint4x_kernel"),
    "gaussian_filter_profile": ("fullpos.filters", "gaussian_filter_profile"),
    "generic_spectral_filter": ("fullpos.filters", "generic_spectral_filter"),
    "grid_latitudes": ("fullpos.grids", "grid_latitudes"),
    "grid_longitudes": ("fullpos.grids", "grid_longitudes"),
    "horizontal_interpolate": ("fullpos.interpolation", "horizontal_interpolate"),
    "horizontal_masked_regular_kernel": ("fullpos.interpolation.kernels", "horizontal_masked_regular_kernel"),
    "horizontal_masked_regular_kernel_batch": (
        "fullpos.interpolation.kernels",
        "horizontal_masked_regular_kernel_batch",
    ),
    "is_regular_latlon_grid": ("fullpos.grids", "is_regular_latlon_grid"),
    "land_sea_mask_to_grid": ("fullpos.masks", "land_sea_mask_to_grid"),
    "level_specific_spectral_filter": ("fullpos.filters", "level_specific_spectral_filter"),
    "load_filter_matrix": ("fullpos.filters", "load_filter_matrix"),
    "load_spectral_filter": ("fullpos.filters", "load_spectral_filter"),
    "low_pass_filter_profile": ("fullpos.filters", "low_pass_filter_profile"),
    "masked_surface_interpolate": ("fullpos.masks", "masked_surface_interpolate"),
    "nearest_interpolate": ("fullpos.interpolation", "nearest_interpolate"),
    "parse_regular_latlon_grid": ("fullpos.grids", "parse_regular_latlon_grid"),
    "quadratic12_interpolate": ("fullpos.interpolation", "quadratic12_interpolate"),
    "regrid": ("fullpos.api", "regrid"),
    "regrid_values": ("fullpos.api", "regrid_values"),
    "regular_latlon_grid": ("fullpos.grids", "regular_latlon_grid"),
    "save_filter_matrix": ("fullpos.filters", "save_filter_matrix"),
    "save_spectral_filter": ("fullpos.filters", "save_spectral_filter"),
    "spectral_filter": ("fullpos.filters", "spectral_filter"),
    "spectral_filter_fused": ("fullpos.filters", "spectral_filter_fused"),
    "spectral_fit": ("fullpos.spectral", "spectral_fit"),
    "spectral_fit_values": ("fullpos.spectral", "spectral_fit_values"),
    "spectral_interpolate": ("fullpos.api", "spectral_interpolate"),
    "spectral_interpolate_values": ("fullpos.api", "spectral_interpolate_values"),
    "spectral_regrid": ("fullpos.api", "spectral_regrid"),
    "spectral_regrid_values": ("fullpos.api", "spectral_regrid_values"),
    "spectral_synthesis": ("fullpos.spectral", "spectral_synthesis"),
    "spectral_synthesis_values": ("fullpos.spectral", "spectral_synthesis_values"),
    "spectral_wind_synthesis": ("fullpos.spectral", "spectral_wind_synthesis"),
    "to_grib": ("fullpos.grib", "to_grib"),
    "vertical_capabilities": ("fullpos.vertical", "vertical_capabilities"),
    "vertical_interpolate": ("fullpos.vertical", "vertical_interpolate"),
}

__all__ = sorted((*_OBJECT_EXPORTS, "__version__"))


def __getattr__(name: str) -> Any:
    if name in _OBJECT_EXPORTS:
        module_name, object_name = _OBJECT_EXPORTS[name]
        value = getattr(import_module(module_name), object_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
