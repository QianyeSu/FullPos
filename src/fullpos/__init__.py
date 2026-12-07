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
    __version__ = "0.2.1"

_OBJECT_EXPORTS = {
    "ArakawaCGrid": ("fullpos.ocean_cgrid", "ArakawaCGrid"),
    "CubedSphereGrid": ("fullpos.grids", "CubedSphereGrid"),
    "CurvilinearGrid": ("fullpos.grids", "CurvilinearGrid"),
    "HealpixGrid": ("fullpos.grids", "HealpixGrid"),
    "LamSpectralTransform": ("fullpos.spectral", "LamSpectralTransform"),
    "ProjectedGrid": ("fullpos.grids", "ProjectedGrid"),
    "Regridder": ("fullpos.regridder", "Regridder"),
    "RegularLatLonGrid": ("fullpos.grids", "RegularLatLonGrid"),
    "SpectralFilter": ("fullpos.filters", "SpectralFilter"),
    "StretchedSpectralFilter": ("fullpos.filters", "StretchedSpectralFilter"),
    "UnstructuredGrid": ("fullpos.grids", "UnstructuredGrid"),
    "agrid_to_cgrid": ("fullpos.ocean_cgrid", "agrid_to_cgrid"),
    "apply_stretched_filter": ("fullpos.filters", "apply_stretched_filter"),
    "average_interpolate": ("fullpos.interpolation", "average_interpolate"),
    "backend_info": ("fullpos.diagnostics", "backend_info"),
    "bandpass_spectral_filter": ("fullpos.filters", "bandpass_spectral_filter"),
    "bilinear_interpolate": ("fullpos.interpolation", "bilinear_interpolate"),
    "build_stretched_filter_matrix": ("fullpos.filters", "build_stretched_filter_matrix"),
    "cap_saturation_humidity": ("fullpos.vertical", "cap_saturation_humidity"),
    "cartesian_3d_to_uv": ("fullpos.interpolation", "cartesian_3d_to_uv"),
    "capabilities": ("fullpos.diagnostics", "capabilities"),
    "cesaro_filter_profile": ("fullpos.filters", "cesaro_filter_profile"),
    "cesaro_summation_filter": ("fullpos.filters", "cesaro_summation_filter"),
    "cgrid_divergence": ("fullpos.ocean_cgrid", "cgrid_divergence"),
    "cgrid_to_agrid": ("fullpos.ocean_cgrid", "cgrid_to_agrid"),
    "cgrid_vorticity": ("fullpos.ocean_cgrid", "cgrid_vorticity"),
    "clip_physical_fields": ("fullpos.surface", "clip_physical_fields"),
    "column_integral": ("fullpos.vertical", "column_integral"),
    "conservative_interpolate": ("fullpos.interpolation", "conservative_interpolate"),
    "correct_surface_orography": ("fullpos.surface", "correct_surface_orography"),
    "crop_area": ("fullpos.area", "crop_area"),
    "ctvtot": ("fullpos.vertical", "ctvtot"),
    "cubed_sphere_grid": ("fullpos.grids", "cubed_sphere_grid"),
    "curvilinear_grid": ("fullpos.grids", "curvilinear_grid"),
    "diagnose_cape_cin": ("fullpos.vertical", "diagnose_cape_cin"),
    "diagnose_cloud_base": ("fullpos.vertical", "diagnose_cloud_base"),
    "diagnose_column_energy": ("fullpos.vertical", "diagnose_column_energy"),
    "diagnose_freezing_level": ("fullpos.vertical", "diagnose_freezing_level"),
    "diagnose_geopotential": ("fullpos.vertical", "diagnose_geopotential"),
    "diagnose_ivt": ("fullpos.vertical", "diagnose_ivt"),
    "diagnose_msl": ("fullpos.vertical", "diagnose_msl"),
    "diagnose_potential_vorticity": ("fullpos.vertical", "diagnose_potential_vorticity"),
    "diagnose_precipitation_type": ("fullpos.vertical", "diagnose_precipitation_type"),
    "diagnose_relative_humidity": ("fullpos.vertical", "diagnose_relative_humidity"),
    "diagnose_seapre": ("fullpos.vertical", "diagnose_seapre"),
    "diagnose_srh": ("fullpos.vertical", "diagnose_srh"),
    "diagnose_surface_achmt": ("fullpos.surface", "diagnose_surface_achmt"),
    "diagnose_tcwv": ("fullpos.vertical", "diagnose_tcwv"),
    "diagnose_tropopause": ("fullpos.vertical", "diagnose_tropopause"),
    "diagnose_vertical_velocity": ("fullpos.vertical", "diagnose_vertical_velocity"),
    "diagnose_wet_bulb_potential_temperature": (
        "fullpos.vertical",
        "diagnose_wet_bulb_potential_temperature",
    ),
    "diagnose_wind_gust": ("fullpos.vertical", "diagnose_wind_gust"),
    "doctor": ("fullpos.diagnostics", "doctor"),
    "fe_interpolate": ("fullpos.interpolation", "fe_interpolate"),
    "fe_longest_diagonal": ("fullpos.interpolation", "fe_longest_diagonal"),
    "filter_spectral_coefficients": ("fullpos.filters", "filter_spectral_coefficients"),
    "fpfilter_profile": ("fullpos.filters", "fpfilter_profile"),
    "fpint4x_kernel": ("fullpos.interpolation.kernels", "fpint4x_kernel"),
    "fpuv2kp": ("fullpos.spectral", "fpuv2kp"),
    "frame_expand": ("fullpos.filters", "frame_expand"),
    "frame_filter": ("fullpos.filters", "frame_filter"),
    "frame_indices": ("fullpos.filters", "frame_indices"),
    "gaussian_filter_profile": ("fullpos.filters", "gaussian_filter_profile"),
    "generic_spectral_filter": ("fullpos.filters", "generic_spectral_filter"),
    "gpept": ("fullpos.vertical", "gpept"),
    "gpiet": ("fullpos.vertical", "gpiet"),
    "grid_cell_areas": ("fullpos.interpolation", "grid_cell_areas"),
    "gridbox_statistics": ("fullpos.interpolation", "gridbox_statistics"),
    "grid_latitudes": ("fullpos.grids", "grid_latitudes"),
    "grid_longitudes": ("fullpos.grids", "grid_longitudes"),
    "healpix_fit": ("fullpos.spectral", "healpix_fit"),
    "healpix_grid": ("fullpos.grids", "healpix_grid"),
    "healpix_interpolate": ("fullpos.interpolation", "healpix_interpolate"),
    "healpix_reorder": ("fullpos.interpolation", "healpix_reorder"),
    "healpix_synthesis": ("fullpos.spectral", "healpix_synthesis"),
    "healpix_vordiv_synthesis": ("fullpos.spectral", "healpix_vordiv_synthesis"),
    "helmholtz_decomposition": ("fullpos.spectral", "helmholtz_decomposition"),
    "horizontal_interpolate": ("fullpos.interpolation", "horizontal_interpolate"),
    "horizontal_masked_regular_kernel": (
        "fullpos.interpolation.kernels",
        "horizontal_masked_regular_kernel",
    ),
    "horizontal_masked_regular_kernel_batch": (
        "fullpos.interpolation.kernels",
        "horizontal_masked_regular_kernel_batch",
    ),
    "interpolate_3d_points": ("fullpos.vertical", "interpolate_3d_points"),
    "is_cubed_sphere_grid": ("fullpos.grids", "is_cubed_sphere_grid"),
    "is_curvilinear_grid": ("fullpos.grids", "is_curvilinear_grid"),
    "is_healpix_grid": ("fullpos.grids", "is_healpix_grid"),
    "is_projected_grid": ("fullpos.grids", "is_projected_grid"),
    "is_regular_latlon_grid": ("fullpos.grids", "is_regular_latlon_grid"),
    "is_unstructured_grid": ("fullpos.grids", "is_unstructured_grid"),
    "kinetic_energy_spectrum": ("fullpos.spectral", "kinetic_energy_spectrum"),
    "knn_interpolate": ("fullpos.interpolation", "knn_interpolate"),
    "laea_grid": ("fullpos.grids", "laea_grid"),
    "lam_crop_ci_domain": ("fullpos.lam_ezone", "lam_crop_ci_domain"),
    "lam_derivatives": ("fullpos.spectral", "lam_derivatives"),
    "lam_derivatives_spectral": ("fullpos.spectral", "lam_derivatives_spectral"),
    "lam_extend_ezone": ("fullpos.lam_ezone", "lam_extend_ezone"),
    "lam_fit": ("fullpos.spectral", "lam_fit"),
    "lam_geometry_info": ("fullpos.spectral", "lam_geometry_info"),
    "lam_next_fft_size": ("fullpos.lam_ezone", "lam_next_fft_size"),
    "lam_spectral_filter": ("fullpos.spectral", "lam_spectral_filter"),
    "lam_spectral_filter_coeffs": ("fullpos.spectral", "lam_spectral_filter_coeffs"),
    "lam_spectral_norms": ("fullpos.spectral", "lam_spectral_norms"),
    "lam_synthesis": ("fullpos.spectral", "lam_synthesis"),
    "lam_uv_to_vordiv": ("fullpos.spectral", "lam_uv_to_vordiv"),
    "lam_vordiv_to_uv": ("fullpos.spectral", "lam_vordiv_to_uv"),
    "lambert_conformal_grid": ("fullpos.grids", "lambert_conformal_grid"),
    "land_sea_mask_to_grid": ("fullpos.masks", "land_sea_mask_to_grid"),
    "level_specific_spectral_filter": ("fullpos.filters", "level_specific_spectral_filter"),
    "load_esmf_weights": ("fullpos.interpolation.weights_io", "load_esmf_weights"),
    "load_filter_matrix": ("fullpos.filters", "load_filter_matrix"),
    "load_scrip_weights": ("fullpos.interpolation.weights_io", "load_scrip_weights"),
    "load_spectral_filter": ("fullpos.filters", "load_spectral_filter"),
    "load_weights": ("fullpos.regridder", "load_weights"),
    "low_pass_filter_profile": ("fullpos.filters", "low_pass_filter_profile"),
    "masked_surface_interpolate": ("fullpos.masks", "masked_surface_interpolate"),
    "mass_weighted_conservative_interpolate": (
        "fullpos.interpolation",
        "mass_weighted_conservative_interpolate",
    ),
    "mercator_grid": ("fullpos.grids", "mercator_grid"),
    "modify_precipitation_field": ("fullpos.surface", "modify_precipitation_field"),
    "nabla_curl": ("fullpos.operators", "nabla_curl"),
    "nabla_divergence": ("fullpos.operators", "nabla_divergence"),
    "nabla_gradient": ("fullpos.operators", "nabla_gradient"),
    "nabla_laplacian": ("fullpos.operators", "nabla_laplacian"),
    "nearest_interpolate": ("fullpos.interpolation", "nearest_interpolate"),
    "ocean_potential_density": ("fullpos.ocean", "ocean_potential_density"),
    "ocean_vertical_interpolate": ("fullpos.ocean", "ocean_vertical_interpolate"),
    "parse_healpix_grid": ("fullpos.grids", "parse_healpix_grid"),
    "parse_regular_latlon_grid": ("fullpos.grids", "parse_regular_latlon_grid"),
    "polar_stereographic_grid": ("fullpos.grids", "polar_stereographic_grid"),
    "pressure_pp2dint": ("fullpos.vertical", "pressure_pp2dint"),
    "quadratic12_interpolate": ("fullpos.interpolation", "quadratic12_interpolate"),
    "regrid": ("fullpos.api", "regrid"),
    "regrid_staggered_vector": ("fullpos.ocean_cgrid", "regrid_staggered_vector"),
    "regrid_values": ("fullpos.api", "regrid_values"),
    "regrid_vector": ("fullpos.interpolation", "regrid_vector"),
    "regular_latlon_grid": ("fullpos.grids", "regular_latlon_grid"),
    "restructure_interpolate": ("fullpos.interpolation", "restructure_interpolate"),
    "rotate_tensor_field": ("fullpos.interpolation.horizontal", "rotate_tensor_field"),
    "rotate_vector_field": ("fullpos.interpolation.horizontal", "rotate_vector_field"),
    "rotate_winds_to_grid": ("fullpos.interpolation.horizontal", "rotate_winds_to_grid"),
    "rotated_latlon_grid": ("fullpos.grids", "rotated_latlon_grid"),
    "sample_trajectories": ("fullpos.vertical", "sample_trajectories"),
    "save_esmf_weights": ("fullpos.interpolation.weights_io", "save_esmf_weights"),
    "save_filter_matrix": ("fullpos.filters", "save_filter_matrix"),
    "save_scrip_weights": ("fullpos.interpolation.weights_io", "save_scrip_weights"),
    "save_spectral_filter": ("fullpos.filters", "save_spectral_filter"),
    "save_weights": ("fullpos.regridder", "save_weights"),
    "schmidt_coordinates": ("fullpos.schmidt", "schmidt_coordinates"),
    "schmidt_map_factor": ("fullpos.schmidt", "schmidt_map_factor"),
    "schmidt_rotate_winds": ("fullpos.schmidt", "schmidt_rotate_winds"),
    "schmidt_spectral_fit": ("fullpos.schmidt", "schmidt_spectral_fit"),
    "schmidt_spectral_regrid": ("fullpos.schmidt", "schmidt_spectral_regrid"),
    "schmidt_spectral_regrid_vector": ("fullpos.schmidt", "schmidt_spectral_regrid_vector"),
    "schmidt_spectral_synthesis": ("fullpos.schmidt", "schmidt_spectral_synthesis"),
    "shift_longitude": ("fullpos.area", "shift_longitude"),
    "space_view_grid": ("fullpos.grids", "space_view_grid"),
    "spectral_filter": ("fullpos.filters", "spectral_filter"),
    "spectral_filter_fused": ("fullpos.filters", "spectral_filter_fused"),
    "spectral_fit": ("fullpos.spectral", "spectral_fit"),
    "spectral_fit_values": ("fullpos.spectral", "spectral_fit_values"),
    "spectral_norms": ("fullpos.spectral", "spectral_norms"),
    "spectral_regrid": ("fullpos.api", "spectral_regrid"),
    "spectral_regrid_values": ("fullpos.api", "spectral_regrid_values"),
    "spectral_streamfunction_velocity_potential": (
        "fullpos.spectral",
        "spectral_streamfunction_velocity_potential",
    ),
    "spectral_synthesis": ("fullpos.spectral", "spectral_synthesis"),
    "spectral_synthesis_values": ("fullpos.spectral", "spectral_synthesis_values"),
    "spectral_vordiv": ("fullpos.spectral", "spectral_vordiv"),
    "spectral_wind_synthesis": ("fullpos.spectral", "spectral_wind_synthesis"),
    "stretched_map_factor": ("fullpos.spectral", "stretched_map_factor"),
    "unstructured_grid": ("fullpos.grids", "unstructured_grid"),
    "uv_to_cartesian_3d": ("fullpos.interpolation", "uv_to_cartesian_3d"),
    "vector_interpolate": ("fullpos.interpolation", "vector_interpolate"),
    "vertical_capabilities": ("fullpos.vertical", "vertical_capabilities"),
    "vertical_conservative_remap": ("fullpos.vertical", "vertical_conservative_remap"),
    "vertical_interpolate": ("fullpos.vertical", "vertical_interpolate"),
    "voronoi_interpolate": ("fullpos.interpolation", "voronoi_interpolate"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "api",
        "area",
        "diagnostics",
        "filters",
        "grids",
        "interpolation",
        "lam_ezone",
        "masks",
        "metadata",
        "ocean",
        "ocean_cgrid",
        "operators",
        "regridder",
        "schmidt",
        "spectral",
        "surface",
        "vertical",
    }
)

__all__ = sorted((*_OBJECT_EXPORTS, "__version__"))


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        module_name, object_name = target
        value = getattr(import_module(module_name), object_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))
