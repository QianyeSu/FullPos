"""Thin compatibility shim forwarding ``fullpos._vertical_native`` to ``fullpos._fullpos_rs``.

Re-exports all 30 OpenIFS CY49R1 vertical interpolation and POS diagnostic
symbols (including Phase 3D ``PPGEOP``/``PPPMER``/``GPRH`` and Phase 4A
``SEAPRE``/``TROPLEV``/``PPVVEL``/``PPTHPW``/``FPCINCAPE``/``FPCICA``/``FPSRH``)
from the standalone Pure-Rust extension module ``fullpos._fullpos_rs``.
"""

from __future__ import annotations

from ._fullpos_rs import (
    apache_column_pressure_tuvq,
    column_pressure_ppgeop,
    column_pressure_ppq,
    column_pressure_ppt,
    column_pressure_ppuv,
    column_pressure_ppvvel,
    convert_vertical_velocity,
    diagnose_cape_cin,
    diagnose_msl_pressure,
    diagnose_potential_vorticity,
    diagnose_relative_humidity,
    diagnose_srh,
    diagnose_tropopause_pressure,
    diagnose_wet_bulb_potential_temperature,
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
    pressure_ppvvel,
    seapre_level_search,
    temperature_pressures,
    theta_pressures,
)

__all__ = [
    "apache_column_pressure_tuvq",
    "column_pressure_ppgeop",
    "column_pressure_ppq",
    "column_pressure_ppt",
    "column_pressure_ppuv",
    "column_pressure_ppvvel",
    "convert_vertical_velocity",
    "diagnose_cape_cin",
    "diagnose_msl_pressure",
    "diagnose_potential_vorticity",
    "diagnose_relative_humidity",
    "diagnose_srh",
    "diagnose_tropopause_pressure",
    "diagnose_wet_bulb_potential_temperature",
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
    "pressure_ppvvel",
    "seapre_level_search",
    "temperature_pressures",
    "theta_pressures",
]
