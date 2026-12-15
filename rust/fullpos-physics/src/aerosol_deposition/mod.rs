//! Pure-Rust ECMWF OpenIFS CY50R1 EQSAM4clim aerosol thermodynamics and
//! aerosol/gas dry deposition + gravitational settling diagnostics.

pub mod dry_deposition;
pub mod eqsam4clim;

#[cfg(test)]
mod tests;

pub use dry_deposition::{
    diagnose_aerosol_dry_deposition_velocity_batch_with_constants,
    diagnose_aerosol_gravitational_settling_batch_with_constants,
    diagnose_drydep_laminar_resistance_batch_with_constants,
    diagnose_drydep_season_landuse_batch_with_constants,
    diagnose_drydep_surface_resistance_batch_with_constants,
    diagnose_gas_dry_deposition_velocity_batch_with_constants, AerosolDryDepBatch,
    AerosolDryDepScheme, DryDepSeasonLanduseBatch, DryDepSeasonScheme, DryDepositionConstants,
    GasDryDepScheme, LaminarResScheme, SurfResScheme,
};
pub use eqsam4clim::{
    diagnose_eqsam4clim_batch_with_constants, diagnose_eqsam4clim_ifs_batch_with_constants,
    Eqsam4ClimBatch, Eqsam4ClimConstants, Eqsam4ClimIfsBatch, Eqsam4ClimInput, Eqsam4ClimPoint,
    RDDGROWTH_RHTAB, RNI1GROWTH_RHTAB, RNI2GROWTH_RHTAB, ROMGROWTH_RHTAB, RSO4GROWTH_RHTAB,
    RSOAAGROWTH_RHTAB, RSOABGROWTH_RHTAB,
};
