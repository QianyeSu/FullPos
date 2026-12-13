//! Planetary boundary layer (PBL) height and turbulent mixing configuration.

/// Configuration for bulk-Richardson / parcel-excess PBL height diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PblHeightConfig {
    /// Critical bulk Richardson number `Ri_c` [1] (default `0.25`).
    pub ri_crit: f64,
    /// Unstable convective surface parcel virtual potential temperature excess [K] (default `0.5`).
    pub parcel_excess_k: f64,
}

impl Default for PblHeightConfig {
    #[inline]
    fn default() -> Self {
        Self {
            ri_crit: 0.25,
            parcel_excess_k: 0.5,
        }
    }
}
