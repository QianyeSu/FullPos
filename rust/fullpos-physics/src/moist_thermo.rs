//! Moist thermodynamic primitives re-exported from `fullpos-core` and saturation state types.

pub use fullpos_core::thermo::*;
pub use fullpos_core::ThermodynamicConstants;

use fullpos_core::{FullposError, Result};

/// Pointwise thermodynamic saturation state at `(T, p)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SaturationState {
    /// Saturation vapor pressure `e_s` [Pa].
    pub es: f64,
    /// Saturation specific humidity `q_s` [kg kg-1].
    pub qs: f64,
    /// Temperature derivative `d(q_s) / dT` [kg kg-1 K-1].
    pub dqs_dt: f64,
}

/// Evaluate [`SaturationState`] `(e_s, q_s, dq_s/dT)` at `(t [K], p [Pa])` for phase weight
/// `delta` (`0.0` liquid, `1.0` ice) using default or custom [`ThermodynamicConstants`].
#[inline]
pub fn saturation_state_with_constants(
    t: f64,
    p: f64,
    delta: f64,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SaturationState> {
    if !t.is_finite() || !p.is_finite() || p <= 0.0 || !delta.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "invalid thermodynamic state (t={t}, p={p}, delta={delta})"
        )));
    }
    let (es, qs, dqs_dt) = match constants {
        Some(c) => {
            let es = foew_with_constants(t, delta, c)?;
            let pesp = es / p;
            let qs = foqs_with_constants(pesp, c)?;
            let dlew = fodlew_with_constants(t, delta, c)?;
            let dqs_dt = fodqs_with_constants(qs, pesp, dlew, c)?;
            (es, qs, dqs_dt)
        }
        None => {
            let es = foew(t, delta);
            let pesp = es / p;
            let qs = foqs(pesp);
            let dlew = fodlew(t, delta);
            let dqs_dt = fodqs(qs, pesp, dlew);
            (es, qs, dqs_dt)
        }
    };
    Ok(SaturationState { es, qs, dqs_dt })
}
