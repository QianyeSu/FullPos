"""Thin compatibility shim forwarding ``fullpos._vertical_native`` to ``fullpos._fullpos_rs``.

Re-exports all 39 OpenIFS CY49R1 vertical interpolation and POS diagnostic
symbols (including Phase 3D ``PPGEOP``/``PPPMER``/``GPRH``, Phase 4A
``SEAPRE``/``TROPLEV``/``PPVVEL``/``PPTHPW``/``FPCINCAPE``/``FPCICA``/``FPSRH``,
and Phase 6 ``PP2DINT``/``FPSATURCAP``/``GPEPT``/``GPIET``/``CTVTOT``) from the
standalone Pure-Rust extension module ``fullpos._fullpos_rs``.
"""

from __future__ import annotations

from ._fullpos_rs import (
    Sl3dPlan,
    ThermodynamicConstants,
    apache_pressure_interpolate as _rs_apache_pressure_interpolate,
    apache_remap_927,
    cap_saturation_humidity,
    cap_saturation_humidity_hybrid,
    column_integral,
    column_pressure_pp2dint,
    column_pressure_ppgeop,
    column_pressure_ppq,
    column_pressure_ppt,
    column_pressure_ppuv,
    column_pressure_ppvvel,
    convert_vertical_velocity,
    ctvtot,
    diagnose_cape_cin,
    diagnose_cloud_base,
    diagnose_column_energy,
    diagnose_freezing_level,
    diagnose_ivt,
    diagnose_msl_pressure,
    diagnose_potential_vorticity,
    diagnose_precipitation_type,
    diagnose_relative_humidity,
    diagnose_srh,
    diagnose_tcwv,
    diagnose_tropopause_pressure,
    diagnose_wet_bulb_potential_temperature,
    diagnose_wind_gust,
    eta_pressures,
    fpps_terrain_ps,
    gpept,
    gpept_hybrid,
    gpiet,
    gpiet_hybrid,
    gprcp_kappa,
    height_above_orography_pressures,
    height_above_sea_pressures,
    hybrid_pressure_ppq,
    hybrid_pressure_ppt,
    hybrid_pressure_ppuv,
    ocean_conservative_remap_depth,
    ocean_potential_density,
    ocean_sigma_to_depth,
    ocean_vertical_interp_depth,
    ocean_vertical_interp_isopycnal,
    ocean_vertical_interp_sigma,
    potential_vorticity_pressures,
    pressure_pp2dint,
    pressure_ppgeop,
    pressure_ppq,
    pressure_ppt,
    pressure_ppuv,
    pressure_ppvvel,
    seapre_level_search,
    sl3d_interpolate_hybrid,
    sl3d_interpolate_hybrid_many,
    sl3d_interpolate_pressure,
    sl3d_interpolate_pressure_many,
    temperature_pressures,
    theta_pressures,
    vertical_conservative_remap_hybrid,
    vertical_conservative_remap_hybrid_to_pressures,
    vertical_conservative_remap_pressures,
    vertical_conservative_remap_pressures_to_hybrid,
)

_RG = 9.80665


def apache_pressure_interpolate(
    t,
    u,
    v,
    q,
    ak,
    bk,
    ps,
    targets,
    target_ps=None,
    enable_lescale=None,
    *,
    source_orography=None,
    target_orography=None,
    pdpblc: float = 0.0,
    orography_is_geopotential: bool = True,
    constants=None,
):
    """Interpolate ``(T, U, V, Q)`` to per-column target pressures via OpenIFS CY49R1 ``APACHE``."""
    from ._vertical.constants import coerce_constants, gravity_for_constants

    tc = coerce_constants(constants)
    if (
        source_orography is None
        and target_orography is None
        and float(pdpblc) == 0.0
        and orography_is_geopotential
    ):
        return _rs_apache_pressure_interpolate(
            t, u, v, q, ak, bk, ps, targets, target_ps, enable_lescale, constants=tc
        )

    if isinstance(target_ps, bool) and enable_lescale is None:
        eff_target_ps = None
        eff_lescale = target_ps
    else:
        eff_target_ps = target_ps
        eff_lescale = bool(enable_lescale) if enable_lescale is not None else False

    if not orography_is_geopotential:
        import numpy as np

        g_val = gravity_for_constants(tc)
        oro1 = (
            None
            if source_orography is None
            else np.asarray(source_orography, dtype=np.float64) * g_val
        )
        oro2 = (
            None
            if target_orography is None
            else np.asarray(target_orography, dtype=np.float64) * g_val
        )
    else:
        oro1 = source_orography
        oro2 = target_orography

    t_out, u_out, v_out, q_out, _ = apache_remap_927(
        t,
        ak,
        bk,
        ps,
        u=u,
        v=v,
        q=q,
        target_pressures=targets,
        target_ps=eff_target_ps,
        source_orography=oro1,
        target_orography=oro2,
        enable_lescale=bool(eff_lescale),
        pdpblc=float(pdpblc),
        constants=tc,
    )
    return t_out, u_out, v_out, q_out


__all__ = [
    "Sl3dPlan",
    "ThermodynamicConstants",
    "apache_pressure_interpolate",
    "apache_remap_927",
    "cap_saturation_humidity",
    "cap_saturation_humidity_hybrid",
    "column_integral",
    "column_pressure_pp2dint",
    "column_pressure_ppgeop",
    "column_pressure_ppq",
    "column_pressure_ppt",
    "column_pressure_ppuv",
    "column_pressure_ppvvel",
    "convert_vertical_velocity",
    "ctvtot",
    "diagnose_cape_cin",
    "diagnose_cloud_base",
    "diagnose_column_energy",
    "diagnose_freezing_level",
    "diagnose_ivt",
    "diagnose_msl_pressure",
    "diagnose_potential_vorticity",
    "diagnose_precipitation_type",
    "diagnose_relative_humidity",
    "diagnose_srh",
    "diagnose_tcwv",
    "diagnose_tropopause_pressure",
    "diagnose_wet_bulb_potential_temperature",
    "diagnose_wind_gust",
    "eta_pressures",
    "fpps_terrain_ps",
    "gpept",
    "gpept_hybrid",
    "gpiet",
    "gpiet_hybrid",
    "gprcp_kappa",
    "height_above_orography_pressures",
    "height_above_sea_pressures",
    "hybrid_pressure_ppq",
    "hybrid_pressure_ppt",
    "hybrid_pressure_ppuv",
    "ocean_conservative_remap_depth",
    "ocean_potential_density",
    "ocean_sigma_to_depth",
    "ocean_vertical_interp_depth",
    "ocean_vertical_interp_isopycnal",
    "ocean_vertical_interp_sigma",
    "potential_vorticity_pressures",
    "pressure_pp2dint",
    "pressure_ppgeop",
    "pressure_ppq",
    "pressure_ppt",
    "pressure_ppuv",
    "pressure_ppvvel",
    "seapre_level_search",
    "sl3d_interpolate_hybrid",
    "sl3d_interpolate_hybrid_many",
    "sl3d_interpolate_pressure",
    "sl3d_interpolate_pressure_many",
    "temperature_pressures",
    "theta_pressures",
    "vertical_conservative_remap_hybrid",
    "vertical_conservative_remap_hybrid_to_pressures",
    "vertical_conservative_remap_pressures",
    "vertical_conservative_remap_pressures_to_hybrid",
]
