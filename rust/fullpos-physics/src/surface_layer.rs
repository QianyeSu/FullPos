//! Surface-layer Monin-Obukhov similarity state and turbulent flux sign conventions.

/// Sign convention for turbulent surface fluxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FluxSignConvention {
    /// ECMWF IFS convention: downward fluxes into the surface are positive.
    #[default]
    EcmwfDownward,
    /// Atmospheric convention: upward fluxes from surface to atmosphere are positive.
    UpwardPositive,
}

impl FluxSignConvention {
    /// Multiplicative factor converting an ECMWF downward flux into this convention.
    #[inline]
    pub const fn from_ecmwf_sign(self) -> f64 {
        match self {
            Self::EcmwfDownward => 1.0,
            Self::UpwardPositive => -1.0,
        }
    }
}

/// Monin-Obukhov surface-layer exchange and stability state.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MoninObukhovState {
    /// Friction velocity `u_*` [m s-1].
    pub u_star: f64,
    /// Convective velocity scale `w_*` [m s-1].
    pub w_star: f64,
    /// Obukhov length `L` [m].
    pub obukhov_length: f64,
    /// Momentum drag coefficient `C_D` [1].
    pub cd: f64,
    /// Heat exchange coefficient `C_H` [1].
    pub ch: f64,
    /// Moisture exchange coefficient `C_Q` [1].
    pub cq: f64,
    /// Integrated momentum stability function `\Psi_m` [1].
    pub psi_m: f64,
    /// Integrated heat/moisture stability function `\Psi_h` [1].
    pub psi_h: f64,
    /// Momentum roughness length `z_{0m}` [m].
    pub z0m: f64,
    /// Thermal roughness length `z_{0h}` [m].
    pub z0h: f64,
}
