"""PEP 562 lazy public API re-export module for ``fullpos.api``."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "CubedSphereGrid": (".grids", "CubedSphereGrid"),
    "CurvilinearGrid": (".grids", "CurvilinearGrid"),
    "HealpixGrid": (".grids", "HealpixGrid"),
    "LamSpectralTransform": (".spectral", "LamSpectralTransform"),
    "ProjectedGrid": (".grids", "ProjectedGrid"),
    "RegularLatLonGrid": (".grids", "RegularLatLonGrid"),
    "StretchedSpectralFilter": (".filters", "StretchedSpectralFilter"),
    "UnstructuredGrid": (".grids", "UnstructuredGrid"),
    "apply_stretched_filter": (".filters", "apply_stretched_filter"),
    "build_stretched_filter_matrix": (".filters", "build_stretched_filter_matrix"),
    "caas_filter": (".interpolation.conservative", "caas_filter"),
    "cap_saturation_humidity": (".vertical", "cap_saturation_humidity"),
    "clip_physical_fields": (".surface", "clip_physical_fields"),
    "column_integral": (".vertical", "column_integral"),
    "conservative_interpolate": (".interpolation.conservative", "conservative_interpolate"),
    "correct_surface_orography": (".surface", "correct_surface_orography"),
    "crop_area": (".area", "crop_area"),
    "ctvtot": (".vertical", "ctvtot"),
    "cubed_sphere_grid": (".grids", "cubed_sphere_grid"),
    "curvilinear_grid": (".grids", "curvilinear_grid"),
    "diagnose_cape_cin": (".vertical", "diagnose_cape_cin"),
    "diagnose_column_energy": (".vertical", "diagnose_column_energy"),
    "diagnose_geopotential": (".vertical", "diagnose_geopotential"),
    "diagnose_ivt": (".vertical", "diagnose_ivt"),
    "diagnose_msl": (".vertical", "diagnose_msl"),
    "diagnose_relative_humidity": (".vertical", "diagnose_relative_humidity"),
    "diagnose_seapre": (".vertical", "diagnose_seapre"),
    "diagnose_srh": (".vertical", "diagnose_srh"),
    "diagnose_surface_achmt": (".surface", "diagnose_surface_achmt"),
    "diagnose_tcwv": (".vertical", "diagnose_tcwv"),
    "diagnose_tropopause": (".vertical", "diagnose_tropopause"),
    "diagnose_vertical_velocity": (".vertical", "diagnose_vertical_velocity"),
    "diagnose_wet_bulb_potential_temperature": (
        ".vertical",
        "diagnose_wet_bulb_potential_temperature",
    ),
    "fe_interpolate": (".interpolation.unstructured", "fe_interpolate"),
    "fe_longest_diagonal": (".interpolation.unstructured", "fe_longest_diagonal"),
    "fpint4x_kernel": (".interpolation.kernels", "fpint4x_kernel"),
    "fpuv2kp": (".spectral", "fpuv2kp"),
    "frame_expand": (".filters", "frame_expand"),
    "frame_filter": (".filters", "frame_filter"),
    "frame_indices": (".filters", "frame_indices"),
    "gpept": (".vertical", "gpept"),
    "gpiet": (".vertical", "gpiet"),
    "grid_cell_areas": (".interpolation.conservative", "grid_cell_areas"),
    "gridbox_statistics": (".interpolation.gridbox_stats", "gridbox_statistics"),
    "grid_latitudes": (".grids", "grid_latitudes"),
    "grid_longitudes": (".grids", "grid_longitudes"),
    "healpix_fit": (".spectral", "healpix_fit"),
    "healpix_grid": (".grids", "healpix_grid"),
    "healpix_interpolate": (".interpolation.conservative", "healpix_interpolate"),
    "healpix_reorder": (".interpolation.conservative", "healpix_reorder"),
    "healpix_synthesis": (".spectral", "healpix_synthesis"),
    "healpix_vordiv_synthesis": (".spectral", "healpix_vordiv_synthesis"),
    "helmholtz_decomposition": (".spectral", "helmholtz_decomposition"),
    "horizontal_masked_regular_kernel": (
        ".interpolation.kernels",
        "horizontal_masked_regular_kernel",
    ),
    "horizontal_masked_regular_kernel_batch": (
        ".interpolation.kernels",
        "horizontal_masked_regular_kernel_batch",
    ),
    "interpolate_3d_points": (".vertical", "interpolate_3d_points"),
    "is_cubed_sphere_grid": (".grids", "is_cubed_sphere_grid"),
    "is_curvilinear_grid": (".grids", "is_curvilinear_grid"),
    "is_healpix_grid": (".grids", "is_healpix_grid"),
    "is_projected_grid": (".grids", "is_projected_grid"),
    "is_regular_latlon_grid": (".grids", "is_regular_latlon_grid"),
    "is_unstructured_grid": (".grids", "is_unstructured_grid"),
    "knn_interpolate": (".interpolation.unstructured", "knn_interpolate"),
    "laea_grid": (".grids", "laea_grid"),
    "lam_crop_ci_domain": (".lam_ezone", "lam_crop_ci_domain"),
    "lam_derivatives": (".spectral", "lam_derivatives"),
    "lam_derivatives_spectral": (".spectral", "lam_derivatives_spectral"),
    "lam_extend_ezone": (".lam_ezone", "lam_extend_ezone"),
    "lam_fit": (".spectral", "lam_fit"),
    "lam_geometry_info": (".spectral", "lam_geometry_info"),
    "lam_next_fft_size": (".lam_ezone", "lam_next_fft_size"),
    "lam_spectral_filter": (".spectral", "lam_spectral_filter"),
    "lam_spectral_filter_coeffs": (".spectral", "lam_spectral_filter_coeffs"),
    "lam_spectral_norms": (".spectral", "lam_spectral_norms"),
    "lam_synthesis": (".spectral", "lam_synthesis"),
    "lam_uv_to_vordiv": (".spectral", "lam_uv_to_vordiv"),
    "lam_vordiv_to_uv": (".spectral", "lam_vordiv_to_uv"),
    "lambert_conformal_grid": (".grids", "lambert_conformal_grid"),
    "level_specific_spectral_filter": (".filters", "level_specific_spectral_filter"),
    "mass_weighted_conservative_interpolate": (
        ".interpolation.conservative",
        "mass_weighted_conservative_interpolate",
    ),
    "mercator_grid": (".grids", "mercator_grid"),
    "modify_precipitation_field": (".surface", "modify_precipitation_field"),
    "parse_healpix_grid": (".grids", "parse_healpix_grid"),
    "parse_regular_latlon_grid": (".grids", "parse_regular_latlon_grid"),
    "polar_stereographic_grid": (".grids", "polar_stereographic_grid"),
    "pressure_pp2dint": (".vertical", "pressure_pp2dint"),
    "regrid": (".interpolation.api", "regrid"),
    "regrid_values": (".interpolation.api", "regrid_values"),
    "regular_latlon_grid": (".grids", "regular_latlon_grid"),
    "restructure_interpolate": (".interpolation.unstructured", "restructure_interpolate"),
    "rotate_tensor_field": (".interpolation.horizontal", "rotate_tensor_field"),
    "rotate_vector_field": (".interpolation.horizontal", "rotate_vector_field"),
    "rotate_winds_to_grid": (".interpolation.horizontal", "rotate_winds_to_grid"),
    "rotated_latlon_grid": (".grids", "rotated_latlon_grid"),
    "sample_trajectories": (".vertical", "sample_trajectories"),
    "schmidt_coordinates": (".schmidt", "schmidt_coordinates"),
    "schmidt_map_factor": (".schmidt", "schmidt_map_factor"),
    "schmidt_rotate_winds": (".schmidt", "schmidt_rotate_winds"),
    "schmidt_spectral_fit": (".schmidt", "schmidt_spectral_fit"),
    "schmidt_spectral_regrid": (".schmidt", "schmidt_spectral_regrid"),
    "schmidt_spectral_regrid_vector": (".schmidt", "schmidt_spectral_regrid_vector"),
    "schmidt_spectral_synthesis": (".schmidt", "schmidt_spectral_synthesis"),
    "shift_longitude": (".area", "shift_longitude"),
    "space_view_grid": (".grids", "space_view_grid"),
    "spectral_filter_fused": (".filters", "spectral_filter_fused"),
    "spectral_norms": (".spectral", "spectral_norms"),
    "spectral_regrid": (".interpolation.api", "spectral_regrid"),
    "spectral_regrid_values": (".interpolation.api", "spectral_regrid_values"),
    "spectral_streamfunction_velocity_potential": (
        ".spectral",
        "spectral_streamfunction_velocity_potential",
    ),
    "spectral_vordiv": (".spectral", "spectral_vordiv"),
    "stretched_map_factor": (".spectral", "stretched_map_factor"),
    "unstructured_grid": (".grids", "unstructured_grid"),
    "voronoi_interpolate": (".interpolation.unstructured", "voronoi_interpolate"),
}

__all__ = sorted(_OBJECT_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __package__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
