"""Thin compatibility shim forwarding ``fullpos._ectrans`` to ``fullpos._fullpos_rs``.

Re-exports all 14 legacy ``_ectrans`` spectral/horizontal symbols plus
``gaussian_latitudes_ecmwf``, ``clear_caches``, and ``backend_info`` from the
standalone Pure-Rust OpenIFS CY49R1 extension module ``fullpos._fullpos_rs``.
"""

from __future__ import annotations

from ._fullpos_rs import (
    backend_info,
    clear_caches,
    fit,
    fpavg_kernel,
    fpint4_kernel,
    fpint12_kernel,
    fpnear_kernel,
    gaussian_latitudes_ecmwf,
    horizontal_halo_kernel,
    horizontal_halo_kernel_batch,
    horizontal_regular_kernel,
    horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major,
    regrid,
    synthesis,
    vector_scalar_diagnostics,
    vordiv_synthesis,
)

__all__ = [
    "backend_info",
    "clear_caches",
    "fit",
    "fpavg_kernel",
    "fpint4_kernel",
    "fpint12_kernel",
    "fpnear_kernel",
    "gaussian_latitudes_ecmwf",
    "horizontal_halo_kernel",
    "horizontal_halo_kernel_batch",
    "horizontal_regular_kernel",
    "horizontal_regular_kernel_batch",
    "horizontal_regular_kernel_batch_field_major",
    "regrid",
    "synthesis",
    "vector_scalar_diagnostics",
    "vordiv_synthesis",
]
