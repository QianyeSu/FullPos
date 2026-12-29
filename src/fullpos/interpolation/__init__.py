"""PEP 562 lazy subpackage for ``fullpos.interpolation``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "CooperativeHostLease": (".zarr_io", "CooperativeHostLease"),
    "CooperativeLedgerSnapshot": (".zarr_io", "CooperativeLedgerSnapshot"),
    "DEFAULT_CHUNK_SIZE": (".regridder", "DEFAULT_CHUNK_SIZE"),
    "FiniteElementOptions": (".unstructured", "FiniteElementOptions"),
    "FiniteElementOptionsLike": (".unstructured", "FiniteElementOptionsLike"),
    "KnnOptions": (".unstructured", "KnnOptions"),
    "KnnOptionsLike": (".unstructured", "KnnOptionsLike"),
    "Regridder": (".regridder", "Regridder"),
    "StreamRegridOptions": (".zarr_io", "StreamRegridOptions"),
    "StreamRegridOptionsLike": (".zarr_io", "StreamRegridOptionsLike"),
    "StreamRegridPlan": (".zarr_io", "StreamRegridPlan"),
    "WorkerPoolPlan": (".zarr_io", "WorkerPoolPlan"),
    "average_interpolate": (".horizontal", "average_interpolate"),
    "bilinear_interpolate": (".horizontal", "bilinear_interpolate"),
    "caas_filter": (".conservative", "caas_filter"),
    "cartesian_3d_to_uv": (".vector", "cartesian_3d_to_uv"),
    "clip_physical_field_kernel": (".kernels", "clip_physical_field_kernel"),
    "conservative_interpolate": (".conservative", "conservative_interpolate"),
    "correct_surface_orography_kernel": (".kernels", "correct_surface_orography_kernel"),
    "diagnose_sim_ref_max_kernel": (".kernels", "diagnose_sim_ref_max_kernel"),
    "diagnose_simulated_reflectivity_kernel": (".kernels", "diagnose_simulated_reflectivity_kernel"),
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
    "plan_worker_pool": (".zarr_io", "plan_worker_pool"),
    "probe_system_memory": (".zarr_io", "probe_system_memory"),
    "read_cooperative_ledger": (".zarr_io", "read_cooperative_ledger"),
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

if TYPE_CHECKING:
    from ..masks import (
        land_sea_mask_to_grid as land_sea_mask_to_grid,
        masked_surface_interpolate as masked_surface_interpolate,
    )
    from ..spectral import (
        spectral_regrid_batch as spectral_regrid_batch,
        spectral_regrid_chunks as spectral_regrid_chunks,
    )
    from ..surface import (
        masked_regrid_chunks as masked_regrid_chunks,
        masked_regrid_data_array as masked_regrid_data_array,
        masked_regrid_values as masked_regrid_values,
    )
    from . import (
        api as api,
        conservative as conservative,
        gridbox_stats as gridbox_stats,
        horizontal as horizontal,
        kernels as kernels,
        regridder as regridder,
        unstructured as unstructured,
        vector as vector,
        weights_io as weights_io,
        xarray as xarray,
        zarr_io as zarr_io,
    )
    from ._policy import (
        normalize_nonlinear_policy as normalize_nonlinear_policy,
    )
    from .api import (
        regrid as regrid,
        regrid_values as regrid_values,
        spectral_regrid as spectral_regrid,
        spectral_regrid_values as spectral_regrid_values,
    )
    from .conservative import (
        caas_filter as caas_filter,
        conservative_interpolate as conservative_interpolate,
        grid_cell_areas as grid_cell_areas,
        healpix_interpolate as healpix_interpolate,
        healpix_reorder as healpix_reorder,
        mass_weighted_conservative_interpolate as mass_weighted_conservative_interpolate,
    )
    from .gridbox_stats import (
        gridbox_statistics as gridbox_statistics,
    )
    from .horizontal import (
        average_interpolate as average_interpolate,
        bilinear_interpolate as bilinear_interpolate,
        horizontal_interpolate as horizontal_interpolate,
        nearest_interpolate as nearest_interpolate,
        quadratic12_interpolate as quadratic12_interpolate,
        rotate_tensor_field as rotate_tensor_field,
        rotate_vector_field as rotate_vector_field,
        rotate_winds_to_grid as rotate_winds_to_grid,
    )
    from .kernels import (
        clip_physical_field_kernel as clip_physical_field_kernel,
        correct_surface_orography_kernel as correct_surface_orography_kernel,
        diagnose_sim_ref_max_kernel as diagnose_sim_ref_max_kernel,
        diagnose_simulated_reflectivity_kernel as diagnose_simulated_reflectivity_kernel,
        diagnose_surface_achmt_kernel as diagnose_surface_achmt_kernel,
        fpavg_kernel as fpavg_kernel,
        fphor12_clip_kernel as fphor12_clip_kernel,
        fpint4_kernel as fpint4_kernel,
        fpint4x_kernel as fpint4x_kernel,
        fpint12_kernel as fpint12_kernel,
        fpnear_kernel as fpnear_kernel,
        horizontal_halo_kernel as horizontal_halo_kernel,
        horizontal_masked_regular_kernel as horizontal_masked_regular_kernel,
        horizontal_masked_regular_kernel_batch as horizontal_masked_regular_kernel_batch,
        horizontal_regular_kernel as horizontal_regular_kernel,
        projected_grid_forward_kernel as projected_grid_forward_kernel,
        projected_grid_latlon_and_rotation_kernel as projected_grid_latlon_and_rotation_kernel,
        rotate_tensor_field_kernel as rotate_tensor_field_kernel,
        rotate_vector_field_kernel as rotate_vector_field_kernel,
    )
    from .regridder import (
        DEFAULT_CHUNK_SIZE as DEFAULT_CHUNK_SIZE,
        Regridder as Regridder,
        load_weights as load_weights,
        save_weights as save_weights,
    )
    from .unstructured import (
        FiniteElementOptions as FiniteElementOptions,
        FiniteElementOptionsLike as FiniteElementOptionsLike,
        KnnOptions as KnnOptions,
        KnnOptionsLike as KnnOptionsLike,
        fe_interpolate as fe_interpolate,
        fe_longest_diagonal as fe_longest_diagonal,
        knn_interpolate as knn_interpolate,
        restructure_interpolate as restructure_interpolate,
        voronoi_interpolate as voronoi_interpolate,
    )
    from .vector import (
        cartesian_3d_to_uv as cartesian_3d_to_uv,
        regrid_vector as regrid_vector,
        uv_to_cartesian_3d as uv_to_cartesian_3d,
        vector_interpolate as vector_interpolate,
    )
    from .weights_io import (
        load_esmf_weights as load_esmf_weights,
        load_scrip_weights as load_scrip_weights,
        save_esmf_weights as save_esmf_weights,
        save_scrip_weights as save_scrip_weights,
    )
    from .zarr_io import (
        CooperativeHostLease as CooperativeHostLease,
        CooperativeLedgerSnapshot as CooperativeLedgerSnapshot,
        StreamRegridOptions as StreamRegridOptions,
        StreamRegridOptionsLike as StreamRegridOptionsLike,
        StreamRegridPlan as StreamRegridPlan,
        WorkerPoolPlan as WorkerPoolPlan,
        plan_stream_regrid as plan_stream_regrid,
        plan_worker_pool as plan_worker_pool,
        probe_system_memory as probe_system_memory,
        read_cooperative_ledger as read_cooperative_ledger,
        regrid_zarr as regrid_zarr,
        stream_regrid as stream_regrid,
    )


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
