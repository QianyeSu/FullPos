//! Orographic and non-orographic gravity-wave drag configuration.

/// Configuration for subgrid gravity-wave stress and breaking diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GravityWaveConfig {
    /// Include non-orographic gravity-wave spectrum forcing (default `true`).
    pub include_non_orographic: bool,
    /// Critical Froude number separating blocked flow from propagating waves (default `0.5`).
    pub critical_froude: f64,
}

impl Default for GravityWaveConfig {
    #[inline]
    fn default() -> Self {
        Self {
            include_non_orographic: true,
            critical_froude: 0.5,
        }
    }
}
