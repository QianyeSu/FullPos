//! Aerosol optical extinction trait and zero-aerosol baseline model.

/// Hygroscopic aerosol optical extinction coefficient parameterization [m-1].
pub trait AerosolExtinctionModel: Sync {
    /// Return aerosol extinction coefficient [m-1] given fractional relative humidity `rh`
    /// and dry aerosol mass concentration `mass_conc` [kg m-3].
    fn extinction_coeff(&self, rh: f64, mass_conc: f64) -> f64;
}

/// Zero-aerosol baseline returning `0.0` extinction for clean-air visibility calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ZeroAerosolExtinction;

impl AerosolExtinctionModel for ZeroAerosolExtinction {
    #[inline]
    fn extinction_coeff(&self, _rh: f64, _mass_conc: f64) -> f64 {
        0.0
    }
}
