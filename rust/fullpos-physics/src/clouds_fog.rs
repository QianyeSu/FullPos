//! Cloud overlap assumptions and meteorological visibility thresholds.

/// Vertical cloud-overlap assumption used for total/low/mid/high cloud diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CloudOverlapScheme {
    /// ECMWF IFS maximum-random overlap between contiguous/separated cloud layers.
    #[default]
    MaximumRandom,
    /// Maximum overlap across all cloud layers.
    Maximum,
    /// Independent random overlap across all cloud layers.
    Random,
}

/// Koschmieder visibility regime thresholds [m] and visual contrast ratio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibilityThresholds {
    /// Dense fog threshold [m] (default `200.0`).
    pub dense_fog_m: f64,
    /// Fog threshold [m] (default `1000.0`).
    pub fog_m: f64,
    /// Mist / haze threshold [m] (default `10000.0`).
    pub mist_m: f64,
    /// Visual contrast threshold `\epsilon` in Koschmieder's law (default `0.02`).
    pub contrast_threshold: f64,
}

impl Default for VisibilityThresholds {
    #[inline]
    fn default() -> Self {
        Self {
            dense_fog_m: 200.0,
            fog_m: 1000.0,
            mist_m: 10000.0,
            contrast_threshold: 0.02,
        }
    }
}
