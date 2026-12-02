//! Error types shared across all Pure-Rust FULLPOS crates.

use thiserror::Error;

/// Unified error type for `fullpos-*` Rust crates.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FullposError {
    /// Caller supplied an invalid parameter value or unsupported option.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Input array lengths, shapes, or grid sizes do not match.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: String, actual: String },

    /// Invalid Gaussian grid definition (`nlat`, `nloen`, truncation, etc.).
    #[error("invalid grid specification: {0}")]
    InvalidGrid(String),

    /// Numerical failure (non-finite value, non-convergence, singular bracket, etc.).
    #[error("numerical error: {0}")]
    NumericalError(String),

    /// Phase 1 scaffold placeholder returned before Phase 2 numerical kernels land.
    #[error("{component} is not yet implemented ({detail})")]
    NotImplemented {
        component: &'static str,
        detail: &'static str,
    },
}

/// Convenience `Result` alias using [`FullposError`].
pub type Result<T> = core::result::Result<T, FullposError>;

impl FullposError {
    /// Construct a [`FullposError::DimensionMismatch`] with formatted descriptions.
    pub fn dim_mismatch(expected: impl Into<String>, actual: impl Into<String>) -> Self {
        Self::DimensionMismatch {
            expected: expected.into(),
            actual: actual.into(),
        }
    }

    /// Construct a [`FullposError::NotImplemented`] scaffold error.
    pub const fn not_implemented(component: &'static str, detail: &'static str) -> Self {
        Self::NotImplemented { component, detail }
    }
}
