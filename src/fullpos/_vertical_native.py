"""Thin compatibility shim forwarding ``fullpos._vertical_native`` to ``fullpos._fullpos_rs``.

Re-exports all 22 OpenIFS CY49R1 vertical interpolation and POS diagnostic
symbols (including Phase 3D ``PPGEOP``, ``PPPMER``, and ``GPRH`` entry points)
from the standalone Pure-Rust extension module ``fullpos._fullpos_rs``.
"""

from __future__ import annotations

from ._fullpos_rs import (
    apache_column_pressure_tuvq,
    column_pressure_ppgeop,
    column_pressure_ppq,
    column_pressure_ppt,
    column_pressure_ppuv,
    diagnose_msl_pressure,
    diagnose_potential_vorticity,
    diagnose_relative_humidity,
    eta_pressures,
    gprcp_kappa,
    height_above_orography_pressures,
    height_above_sea_pressures,
    hybrid_pressure_ppq,
    hybrid_pressure_ppt,
    hybrid_pressure_ppuv,
    potential_vorticity_pressures,
    pressure_ppgeop,
    pressure_ppq,
    pressure_ppt,
    pressure_ppuv,
    temperature_pressures,
    theta_pressures,
)

__all__ = [
    "apache_column_pressure_tuvq",
    "column_pressure_ppgeop",
    "column_pressure_ppq",
    "column_pressure_ppt",
    "column_pressure_ppuv",
    "diagnose_msl_pressure",
    "diagnose_potential_vorticity",
    "diagnose_relative_humidity",
    "eta_pressures",
    "gprcp_kappa",
    "height_above_orography_pressures",
    "height_above_sea_pressures",
    "hybrid_pressure_ppq",
    "hybrid_pressure_ppt",
    "hybrid_pressure_ppuv",
    "potential_vorticity_pressures",
    "pressure_ppgeop",
    "pressure_ppq",
    "pressure_ppt",
    "pressure_ppuv",
    "temperature_pressures",
    "theta_pressures",
]
