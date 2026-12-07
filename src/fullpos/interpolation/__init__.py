"""PEP 562 lazy subpackage for ``fullpos.interpolation``."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_CHUNK_SIZE": (".regridder", "DEFAULT_CHUNK_SIZE"),
    "Regridder": (".regridder", "Regridder"),
    "StreamRegridPlan": (".zarr_io", "StreamRegridPlan"),
    "average_interpolate": (".horizontal", "average_interpolate"),
    "bilinear_interpolate": (".horizontal", "bilinear_interpolate"),
    "caas_filter": (".conservative", "caas_filter"),
    "cartesian_3d_to_uv": (".vector", "cartesian_3d_to_uv"),
    "clip_physical_field_kernel": (".kernels", "clip_physical_field_kernel"),
    "conservative_interpolate": (".conservative", "conservative_interpolate"),
    "correct_surface_orography_kernel": (".kernels", "correct_surface_orography_kernel"),
    "diagnose_surface_achmt_kernel": (".kernels", "diagnose_surface_achmt_kernel"),
    "fe_interpolate": (".unstructured", "fe_interpolate"),
    "fe_longest_diagonal": (".unstructured", "fe_longest_diagonal"),
    "fpavg_kernel": (".kernels", "fpavg_kernel"),
    "fphor12_clip_kernel": (".kernels", "fphor12_clip_kernel"),
    "fpint4_kernel": (".kernels", "fpint4_kernel"),
    "fpint4x_kernel": (".kernels", "fpint4x_kernel"),
    "fpint12_kernel": (".kernels", "fpint12_kernel"),
    "fpnear_kernel": (".kernels", "fpnear_kernel"),
    "grid_cell_areas": (".conservative", "grid_cell_areas"),
    "gridbox_statistics": (".gridbox_stats", "gridbox_statistics"),
    "healpix_interpolate": (".conservative", "healpix_interpolate"),
    "healpix_reorder": (".conservative", "healpix_reorder"),
    "horizontal_halo_kernel": (".kernels", "horizontal_halo_kernel"),
    "horizontal_interpolate": (".horizontal", "horizontal_interpolate"),
    "horizontal_masked_regular_kernel": (".kernels", "horizontal_masked_regular_kernel"),
    "horizontal_masked_regular_kernel_batch": (".kernels", "horizontal_masked_regular_kernel_batch"),
    "horizontal_regular_kernel": (".kernels", "horizontal_regular_kernel"),
    "knn_interpolate": (".unstructured", "knn_interpolate"),
    "land_sea_mask_to_grid": ("fullpos.masks", "land_sea_mask_to_grid"),
    "load_esmf_weights": (".weights_io", "load_esmf_weights"),
    "load_scrip_weights": (".weights_io", "load_scrip_weights"),
    "load_weights": (".regridder", "load_weights"),
    "masked_regrid_chunks": ("fullpos.surface", "masked_regrid_chunks"),
    "masked_regrid_data_array": ("fullpos.surface", "masked_regrid_data_array"),
    "masked_regrid_values": ("fullpos.surface", "masked_regrid_values"),
    "masked_surface_interpolate": ("fullpos.masks", "masked_surface_interpolate"),
    "mass_weighted_conservative_interpolate": (
        ".conservative",
        "mass_weighted_conservative_interpolate",
    ),
    "nearest_interpolate": (".horizontal", "nearest_interpolate"),
    "normalize_nonlinear_policy": ("._policy", "normalize_nonlinear_policy"),
    "plan_stream_regrid": (".zarr_io", "plan_stream_regrid"),
    "probe_system_memory": (".zarr_io", "probe_system_memory"),
    "projected_grid_forward_kernel": (".kernels", "projected_grid_forward_kernel"),
    "projected_grid_latlon_and_rotation_kernel": (
        ".kernels",
        "projected_grid_latlon_and_rotation_kernel",
    ),
    "quadratic12_interpolate": (".horizontal", "quadratic12_interpolate"),
    "regrid": (".api", "regrid"),
    "regrid_values": (".api", "regrid_values"),
    "regrid_vector": (".vector", "regrid_vector"),
    "regrid_zarr": (".zarr_io", "regrid_zarr"),
    "restructure_interpolate": (".unstructured", "restructure_interpolate"),
    "rotate_tensor_field": (".horizontal", "rotate_tensor_field"),
    "rotate_tensor_field_kernel": (".kernels", "rotate_tensor_field_kernel"),
    "rotate_vector_field": (".horizontal", "rotate_vector_field"),
    "rotate_vector_field_kernel": (".kernels", "rotate_vector_field_kernel"),
    "rotate_winds_to_grid": (".horizontal", "rotate_winds_to_grid"),
    "save_esmf_weights": (".weights_io", "save_esmf_weights"),
    "save_scrip_weights": (".weights_io", "save_scrip_weights"),
    "save_weights": (".regridder", "save_weights"),
    "spectral_regrid": (".api", "spectral_regrid"),
    "spectral_regrid_batch": ("fullpos.spectral", "spectral_regrid_batch"),
    "spectral_regrid_chunks": ("fullpos.spectral", "spectral_regrid_chunks"),
    "spectral_regrid_values": (".api", "spectral_regrid_values"),
    "stream_regrid": (".zarr_io", "stream_regrid"),
    "uv_to_cartesian_3d": (".vector", "uv_to_cartesian_3d"),
    "vector_interpolate": (".vector", "vector_interpolate"),
    "voronoi_interpolate": (".unstructured", "voronoi_interpolate"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "api",
        "conservative",
        "gridbox_stats",
        "horizontal",
        "kernels",
        "regridder",
        "unstructured",
        "vector",
        "weights_io",
        "xarray",
        "zarr_io",
    }
)

__all__ = sorted(_OBJECT_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = import_module(mod_name, __name__) if mod_name.startswith(".") else import_module(mod_name)
        value = getattr(mod, attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))
