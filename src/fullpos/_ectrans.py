"""Thin compatibility shim forwarding ``fullpos._ectrans`` to ``fullpos._fullpos_rs``.

Re-exports all horizontal and spectral symbols (including Phase 3A masked
``SUHOWLSM``/``FPINT4X`` and Phase 3C fused/stretched ``FPFILTER`` entry points)
plus ``gaussian_latitudes_ecmwf``, ``clear_caches``, and ``backend_info`` from
the standalone Pure-Rust OpenIFS CY49R1 extension module ``fullpos._fullpos_rs``.
"""

from __future__ import annotations

from ._fullpos_rs import (
    apply_stretched_filter_grid,
    apply_stretched_filter_spectral,
    backend_info,
    build_stretched_filter_matrix,
    clear_caches,
    fit,
    fpavg_kernel,
    fpint4_kernel,
    fpint4x_kernel,
    fpint12_kernel,
    fpnear_kernel,
    gaussian_latitudes_ecmwf,
    horizontal_halo_kernel,
    horizontal_halo_kernel_batch,
    horizontal_masked_regular_kernel,
    horizontal_masked_regular_kernel_batch,
    horizontal_regular_kernel,
    horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major,
    regrid,
    spectral_filter_fused,
    stretched_filter_fused,
    synthesis,
    vector_scalar_diagnostics,
    vordiv_synthesis,
)

__all__ = [
    "apply_stretched_filter_grid",
    "apply_stretched_filter_spectral",
    "backend_info",
    "build_stretched_filter_matrix",
    "clear_caches",
    "fit",
    "fpavg_kernel",
    "fpint4_kernel",
    "fpint4x_kernel",
    "fpint12_kernel",
    "fpnear_kernel",
    "gaussian_latitudes_ecmwf",
    "horizontal_halo_kernel",
    "horizontal_halo_kernel_batch",
    "horizontal_masked_regular_kernel",
    "horizontal_masked_regular_kernel_batch",
    "horizontal_regular_kernel",
    "horizontal_regular_kernel_batch",
    "horizontal_regular_kernel_batch_field_major",
    "regrid",
    "spectral_filter_fused",
    "stretched_filter_fused",
    "synthesis",
    "vector_scalar_diagnostics",
    "vordiv_synthesis",
]
