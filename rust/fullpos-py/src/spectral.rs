//! PyO3 bindings for the 5 spectral `_ectrans` functions plus `gaussian_latitudes_ecmwf`.
//!
//! Owned by the Phase 2 `spectral` worker. Signatures match `legacy/src/_ectrans.c`
//! and `src/fullpos/spectral.py` 1:1.

use fullpos_core::FullposError;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::error_to_py;

/// Transform global Gaussian scalar field(s) to ECMWF `ecTrans` spectral coefficients.
#[pyfunction]
#[pyo3(signature = (values, pl, trunc))]
fn fit<'py>(
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, pl);
    if trunc < 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "trunc must be non-negative".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.fit",
        "Phase 2 spectral ecTrans worker",
    )))
}

/// Transform ECMWF `ecTrans` spectral coefficients to global Gaussian scalar field(s).
#[pyfunction]
#[pyo3(signature = (coefficients, pl, trunc))]
fn synthesis<'py>(
    coefficients: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (coefficients, pl);
    if trunc < 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "trunc must be non-negative".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.synthesis",
        "Phase 2 spectral ecTrans worker",
    )))
}

/// Regrid global Gaussian scalar field(s) between Gaussian grids via spectral coefficients.
#[pyfunction]
#[pyo3(signature = (values, source_pl, target_pl, trunc))]
fn regrid<'py>(
    values: &Bound<'py, PyAny>,
    source_pl: &Bound<'py, PyAny>,
    target_pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, source_pl, target_pl);
    if trunc < 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "trunc must be non-negative".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.regrid",
        "Phase 2 spectral ecTrans worker",
    )))
}

/// Transform spectral `(vorticity, divergence)` coefficients to `(u, v)` grid-point wind.
#[pyfunction]
#[pyo3(signature = (vorticity, divergence, pl, trunc))]
fn vordiv_synthesis<'py>(
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (vorticity, divergence, pl);
    if trunc < 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "trunc must be non-negative".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.vordiv_synthesis",
        "Phase 2 spectral ecTrans worker",
    )))
}

/// Diagnose grid-point `(vorticity, divergence, scalar_ns, scalar_ew)` from `(u, v, scalars)`.
#[pyfunction]
#[pyo3(signature = (u, v, scalars, pl, trunc))]
fn vector_scalar_diagnostics<'py>(
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    scalars: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)> {
    let _ = (u, v, scalars, pl);
    if trunc < 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "trunc must be non-negative".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.vector_scalar_diagnostics",
        "Phase 2 spectral ecTrans worker",
    )))
}

/// Return ECMWF `SUGAW` Gaussian latitudes in degrees (north-to-south) for `nlat` rings.
#[pyfunction]
#[pyo3(signature = (nlat))]
fn gaussian_latitudes_ecmwf<'py>(
    py: Python<'py>,
    nlat: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let lats = fullpos_spectral::gaussian_latitudes_ecmwf(nlat).map_err(error_to_py)?;
    Ok(lats.into_pyarray(py))
}

/// Register all 5 spectral `_ectrans` functions + `gaussian_latitudes_ecmwf` onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(regrid, m)?)?;
    m.add_function(wrap_pyfunction!(vordiv_synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(vector_scalar_diagnostics, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_latitudes_ecmwf, m)?)?;
    Ok(())
}
