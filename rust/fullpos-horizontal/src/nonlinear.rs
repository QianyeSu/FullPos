//! Canonical ECMWF `MIR 1.30.2` `NonLinear` missing-value policies (`src/mir/method/nonlinear/*.cc`).

/// Missing-value / `NaN` treatment policy matching ECMWF `MIR` `src/mir/method/nonlinear/*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MissingValueMode {
    /// Zero-weight missing inputs and linearly renormalize valid weights; output `NaN` only if all
    /// stencil inputs are missing (or valid weight sum is ~0).
    Renormalize,
    /// Output `NaN` if ANY nonzero-weight stencil input is missing (`missing-if-any-missing`).
    MissingIfAny,
    /// Output `NaN` if the heaviest-weighted stencil input (or all inputs) is missing; otherwise
    /// renormalize over valid inputs (`missing-if-heaviest-missing`, `MIR` default).
    #[default]
    MissingIfHeaviest,
    /// Output `NaN` only if ALL stencil inputs are missing; otherwise renormalize over valid
    /// inputs (`missing-if-all-missing`).
    MissingIfAll,
    /// Snap unconditionally to the single stencil source entry with maximum weight using strict `<`
    /// tie-breaking (`MIR` `Heaviest`: weight `1.0` for heaviest entry, `0.0` for all others, even
    /// when all inputs are finite; emits `NaN` if that heaviest entry is missing/masked).
    Heaviest,
}

impl MissingValueMode {
    /// Return `true` if this policy renormalizes over valid weights (`Renormalize` or `MissingIfAll`).
    #[inline]
    pub const fn is_renormalize(self) -> bool {
        matches!(self, Self::Renormalize | Self::MissingIfAll)
    }
}

/// Find the index of the heaviest weight in `weights` using exact `MIR 1.30.2` strict `<`
/// tie-breaking (`if best_w < w`), returning `None` if `weights` is empty.
#[inline]
pub(crate) fn heaviest_weight_index(weights: &[f64]) -> Option<usize> {
    let mut best_idx = None;
    let mut best_w = f64::NEG_INFINITY;
    for (idx, &w) in weights.iter().enumerate() {
        if best_w < w {
            best_w = w;
            best_idx = Some(idx);
        }
    }
    best_idx
}
