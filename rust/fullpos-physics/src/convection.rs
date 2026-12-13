//! Convective diagnostic configuration parameters.

/// Configuration for convective plume and CAPE/CIN trigger diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvectionDiagConfig {
    /// Fractional lateral entrainment rate [m-1] (default `1.0e-4`).
    pub entrainment_rate: f64,
    /// Minimum CAPE threshold for convective activity [J kg-1] (default `100.0`).
    pub cape_threshold_j_kg: f64,
}

impl Default for ConvectionDiagConfig {
    #[inline]
    fn default() -> Self {
        Self {
            entrainment_rate: 1.0e-4,
            cape_threshold_j_kg: 100.0,
        }
    }
}
