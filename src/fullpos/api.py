"""PEP 562 lazy public API re-export module for ``fullpos.api``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "CubedSphereGrid": (".grids", "CubedSphereGrid"),
    "CurvilinearGrid": (".grids", "CurvilinearGrid"),
    "FullposDataArrayAccessor": (".xarray_accessor", "FullposDataArrayAccessor"),
    "FullposDatasetAccessor": (".xarray_accessor", "FullposDatasetAccessor"),
    "HealpixGrid": (".grids", "HealpixGrid"),
    "LamSpectralTransform": (".spectral", "LamSpectralTransform"),
    "ProjectedGrid": (".grids", "ProjectedGrid"),
    "RegularLatLonGrid": (".grids", "RegularLatLonGrid"),
    "StreamRegridPlan": (".interpolation.zarr_io", "StreamRegridPlan"),
    "StreamingColumnCumsumAccumulator": (".vertical", "StreamingColumnCumsumAccumulator"),
    "StreamingMassStreamfunctionAccumulator": (
        ".vertical",
        "StreamingMassStreamfunctionAccumulator",
    ),
    "StreamingVerticalVelocityAccumulator": (
        ".vertical",
        "StreamingVerticalVelocityAccumulator",
    ),
    "StretchedSpectralFilter": (".filters", "StretchedSpectralFilter"),
    "UnstructuredGrid": (".grids", "UnstructuredGrid"),
    "WorkerPoolPlan": (".interpolation.zarr_io", "WorkerPoolPlan"),
    "apache_pressure_interpolate": (".vertical", "apache_pressure_interpolate"),
    "apply_stretched_filter": (".filters", "apply_stretched_filter"),
    "build_stretched_filter_matrix": (".filters", "build_stretched_filter_matrix"),
    "caas_filter": (".interpolation.conservative", "caas_filter"),
    "cap_saturation_humidity": (".vertical", "cap_saturation_humidity"),
    "clip_physical_fields": (".surface", "clip_physical_fields"),
    "column_cumsum": (".vertical", "column_cumsum"),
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
    "mass_streamfunction": (".vertical", "mass_streamfunction"),
    "mass_weighted_conservative_interpolate": (
        ".interpolation.conservative",
        "mass_weighted_conservative_interpolate",
    ),
    "mercator_grid": (".grids", "mercator_grid"),
    "modify_precipitation_field": (".surface", "modify_precipitation_field"),
    "parse_healpix_grid": (".grids", "parse_healpix_grid"),
    "parse_regular_latlon_grid": (".grids", "parse_regular_latlon_grid"),
    "plan_stream_regrid": (".interpolation.zarr_io", "plan_stream_regrid"),
    "plan_worker_pool": (".interpolation.zarr_io", "plan_worker_pool"),
    "polar_stereographic_grid": (".grids", "polar_stereographic_grid"),
    "pressure_pp2dint": (".vertical", "pressure_pp2dint"),
    "probe_system_memory": (".interpolation.zarr_io", "probe_system_memory"),
    "regrid": (".interpolation.api", "regrid"),
    "regrid_values": (".interpolation.api", "regrid_values"),
    "regrid_zarr": (".interpolation.zarr_io", "regrid_zarr"),
    "register_xarray_accessor": ("._xarray_compat", "register_xarray_accessor"),
    "regular_latlon_grid": (".grids", "regular_latlon_grid"),
    "remap_model_levels_3d": (".vertical", "remap_model_levels_3d"),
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
    "stream_regrid": (".interpolation.zarr_io", "stream_regrid"),
    "stretched_map_factor": (".spectral", "stretched_map_factor"),
    "unstructured_grid": (".grids", "unstructured_grid"),
    "vertical_velocity": (".vertical", "vertical_velocity"),
    "voronoi_interpolate": (".interpolation.unstructured", "voronoi_interpolate"),
}

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from ._xarray_compat import (
        register_xarray_accessor as register_xarray_accessor,
    )
    from .area import (
        crop_area as crop_area,
        shift_longitude as shift_longitude,
    )
    from .filters import (
        StretchedSpectralFilter as StretchedSpectralFilter,
        apply_stretched_filter as apply_stretched_filter,
        build_stretched_filter_matrix as build_stretched_filter_matrix,
        frame_expand as frame_expand,
        frame_filter as frame_filter,
        frame_indices as frame_indices,
        level_specific_spectral_filter as level_specific_spectral_filter,
        spectral_filter_fused as spectral_filter_fused,
    )
    from .grids import (
        CubedSphereGrid as CubedSphereGrid,
        CurvilinearGrid as CurvilinearGrid,
        HealpixGrid as HealpixGrid,
        ProjectedGrid as ProjectedGrid,
        RegularLatLonGrid as RegularLatLonGrid,
        UnstructuredGrid as UnstructuredGrid,
        cubed_sphere_grid as cubed_sphere_grid,
        curvilinear_grid as curvilinear_grid,
        grid_latitudes as grid_latitudes,
        grid_longitudes as grid_longitudes,
        healpix_grid as healpix_grid,
        is_cubed_sphere_grid as is_cubed_sphere_grid,
        is_curvilinear_grid as is_curvilinear_grid,
        is_healpix_grid as is_healpix_grid,
        is_projected_grid as is_projected_grid,
        is_regular_latlon_grid as is_regular_latlon_grid,
        is_unstructured_grid as is_unstructured_grid,
        laea_grid as laea_grid,
        lambert_conformal_grid as lambert_conformal_grid,
        mercator_grid as mercator_grid,
        parse_healpix_grid as parse_healpix_grid,
        parse_regular_latlon_grid as parse_regular_latlon_grid,
        polar_stereographic_grid as polar_stereographic_grid,
        regular_latlon_grid as regular_latlon_grid,
        rotated_latlon_grid as rotated_latlon_grid,
        space_view_grid as space_view_grid,
        unstructured_grid as unstructured_grid,
    )
    from .interpolation.api import (
        regrid as regrid,
        regrid_values as regrid_values,
        spectral_regrid as spectral_regrid,
        spectral_regrid_values as spectral_regrid_values,
    )
    from .interpolation.conservative import (
        caas_filter as caas_filter,
        conservative_interpolate as conservative_interpolate,
        grid_cell_areas as grid_cell_areas,
        healpix_interpolate as healpix_interpolate,
        healpix_reorder as healpix_reorder,
        mass_weighted_conservative_interpolate as mass_weighted_conservative_interpolate,
    )
    from .interpolation.gridbox_stats import (
        gridbox_statistics as gridbox_statistics,
    )
    from .interpolation.horizontal import (
        rotate_tensor_field as rotate_tensor_field,
        rotate_vector_field as rotate_vector_field,
        rotate_winds_to_grid as rotate_winds_to_grid,
    )
    from .interpolation.kernels import (
        fpint4x_kernel as fpint4x_kernel,
        horizontal_masked_regular_kernel as horizontal_masked_regular_kernel,
        horizontal_masked_regular_kernel_batch as horizontal_masked_regular_kernel_batch,
    )
    from .interpolation.unstructured import (
        fe_interpolate as fe_interpolate,
        fe_longest_diagonal as fe_longest_diagonal,
        knn_interpolate as knn_interpolate,
        restructure_interpolate as restructure_interpolate,
        voronoi_interpolate as voronoi_interpolate,
    )
    from .interpolation.zarr_io import (
        StreamRegridPlan as StreamRegridPlan,
        WorkerPoolPlan as WorkerPoolPlan,
        plan_stream_regrid as plan_stream_regrid,
        plan_worker_pool as plan_worker_pool,
        probe_system_memory as probe_system_memory,
        regrid_zarr as regrid_zarr,
        stream_regrid as stream_regrid,
    )
    from .lam_ezone import (
        lam_crop_ci_domain as lam_crop_ci_domain,
        lam_extend_ezone as lam_extend_ezone,
        lam_next_fft_size as lam_next_fft_size,
    )
    from .schmidt import (
        schmidt_coordinates as schmidt_coordinates,
        schmidt_map_factor as schmidt_map_factor,
        schmidt_rotate_winds as schmidt_rotate_winds,
        schmidt_spectral_fit as schmidt_spectral_fit,
        schmidt_spectral_regrid as schmidt_spectral_regrid,
        schmidt_spectral_regrid_vector as schmidt_spectral_regrid_vector,
        schmidt_spectral_synthesis as schmidt_spectral_synthesis,
    )
    from .spectral import (
        LamSpectralTransform as LamSpectralTransform,
        fpuv2kp as fpuv2kp,
        healpix_fit as healpix_fit,
        healpix_synthesis as healpix_synthesis,
        healpix_vordiv_synthesis as healpix_vordiv_synthesis,
        helmholtz_decomposition as helmholtz_decomposition,
        lam_derivatives as lam_derivatives,
        lam_derivatives_spectral as lam_derivatives_spectral,
        lam_fit as lam_fit,
        lam_geometry_info as lam_geometry_info,
        lam_spectral_filter as lam_spectral_filter,
        lam_spectral_filter_coeffs as lam_spectral_filter_coeffs,
        lam_spectral_norms as lam_spectral_norms,
        lam_synthesis as lam_synthesis,
        lam_uv_to_vordiv as lam_uv_to_vordiv,
        lam_vordiv_to_uv as lam_vordiv_to_uv,
        spectral_norms as spectral_norms,
        spectral_streamfunction_velocity_potential as spectral_streamfunction_velocity_potential,
        spectral_vordiv as spectral_vordiv,
        stretched_map_factor as stretched_map_factor,
    )
    from .surface import (
        clip_physical_fields as clip_physical_fields,
        correct_surface_orography as correct_surface_orography,
        diagnose_surface_achmt as diagnose_surface_achmt,
        modify_precipitation_field as modify_precipitation_field,
    )
    from .vertical import (
        StreamingColumnCumsumAccumulator as StreamingColumnCumsumAccumulator,
        StreamingMassStreamfunctionAccumulator as StreamingMassStreamfunctionAccumulator,
        StreamingVerticalVelocityAccumulator as StreamingVerticalVelocityAccumulator,
        apache_pressure_interpolate as apache_pressure_interpolate,
        cap_saturation_humidity as cap_saturation_humidity,
        column_cumsum as column_cumsum,
        column_integral as column_integral,
        ctvtot as ctvtot,
        diagnose_cape_cin as diagnose_cape_cin,
        diagnose_column_energy as diagnose_column_energy,
        diagnose_geopotential as diagnose_geopotential,
        diagnose_ivt as diagnose_ivt,
        diagnose_msl as diagnose_msl,
        diagnose_relative_humidity as diagnose_relative_humidity,
        diagnose_seapre as diagnose_seapre,
        diagnose_srh as diagnose_srh,
        diagnose_tcwv as diagnose_tcwv,
        diagnose_tropopause as diagnose_tropopause,
        diagnose_vertical_velocity as diagnose_vertical_velocity,
        diagnose_wet_bulb_potential_temperature as diagnose_wet_bulb_potential_temperature,
        gpept as gpept,
        gpiet as gpiet,
        interpolate_3d_points as interpolate_3d_points,
        mass_streamfunction as mass_streamfunction,
        pressure_pp2dint as pressure_pp2dint,
        remap_model_levels_3d as remap_model_levels_3d,
        sample_trajectories as sample_trajectories,
        vertical_velocity as vertical_velocity,
    )
    from .xarray_accessor import (
        FullposDataArrayAccessor as FullposDataArrayAccessor,
        FullposDatasetAccessor as FullposDatasetAccessor,
    )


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
