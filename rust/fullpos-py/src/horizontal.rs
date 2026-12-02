//! PyO3 bindings for the 9 horizontal interpolation `_ectrans` functions.
//!
//! Owned by the Phase 2 `horizontal` worker. Signatures match `legacy/src/_ectrans.c`
//! and `src/fullpos/interpolation/kernels.py` 1:1.

use fullpos_core::FullposError;
use fullpos_horizontal::{InterpolationMethod, MonotonicMode};
use pyo3::prelude::*;

use crate::{error_to_py, extract_truthy};

/// Call the OpenIFS/FULLPOS `FPINT4` 4-point bilinear interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, kl0, pwxx, pwxy, kbox, kder, kdmp, ldnrst, ldmask, ldml=0, pundef=1.0e20))]
#[allow(clippy::too_many_arguments)]
fn fpint4_kernel<'py>(
    pbuf: &Bound<'py, PyAny>,
    kl0: &Bound<'py, PyAny>,
    pwxx: &Bound<'py, PyAny>,
    pwxy: &Bound<'py, PyAny>,
    kbox: &Bound<'py, PyAny>,
    kder: &Bound<'py, PyAny>,
    kdmp: &Bound<'py, PyAny>,
    ldnrst: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    ldml: i32,
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (
        pbuf, kl0, pwxx, pwxy, kbox, kder, kdmp, ldnrst, ldmask, ldml != 0, pundef,
    );
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.fpint4_kernel",
        "Phase 2 horizontal interpolation worker (OpenIFS FPINT4)",
    )))
}

/// Call the OpenIFS/FULLPOS `FPINT12` 12-point bi-quadratic interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, kl0, pwxx, pwxy, kbox, kder, kdmp, ldnrst, ldmono, ldmask, ldml=0, pundef=1.0e20))]
#[allow(clippy::too_many_arguments)]
fn fpint12_kernel<'py>(
    pbuf: &Bound<'py, PyAny>,
    kl0: &Bound<'py, PyAny>,
    pwxx: &Bound<'py, PyAny>,
    pwxy: &Bound<'py, PyAny>,
    kbox: &Bound<'py, PyAny>,
    kder: &Bound<'py, PyAny>,
    kdmp: &Bound<'py, PyAny>,
    ldnrst: &Bound<'py, PyAny>,
    ldmono: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    ldml: i32,
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (
        pbuf, kl0, pwxx, pwxy, kbox, kder, kdmp, ldnrst, ldmono, ldmask, ldml != 0, pundef,
    );
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.fpint12_kernel",
        "Phase 2 horizontal interpolation worker (OpenIFS FPINT12)",
    )))
}

/// Call the OpenIFS/FULLPOS `FPAVG` halo average interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, ks0, pmask, kmask, ldmask, pundef=1.0e20))]
fn fpavg_kernel<'py>(
    pbuf: &Bound<'py, PyAny>,
    ks0: &Bound<'py, PyAny>,
    pmask: &Bound<'py, PyAny>,
    kmask: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (pbuf, ks0, pmask, kmask, ldmask, pundef);
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.fpavg_kernel",
        "Phase 2 horizontal interpolation worker (OpenIFS FPAVG)",
    )))
}

/// Call the OpenIFS/FULLPOS `FPNEAR` halo nearest-neighbour interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, ks0, pmask, kmask, ldmask, pundef=1.0e20))]
fn fpnear_kernel<'py>(
    pbuf: &Bound<'py, PyAny>,
    ks0: &Bound<'py, PyAny>,
    pmask: &Bound<'py, PyAny>,
    kmask: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (pbuf, ks0, pmask, kmask, ldmask, pundef);
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.fpnear_kernel",
        "Phase 2 horizontal interpolation worker (OpenIFS FPNEAR)",
    )))
}

/// Call OpenIFS/FULLPOS `SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12` for a single global field.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None))]
fn horizontal_regular_kernel<'py>(
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, nloen, source_lats, target_lats, target_lons);
    let parsed_method = InterpolationMethod::parse_regular(method).map_err(error_to_py)?;
    let mono = MonotonicMode::from(extract_truthy(monotonic, false)?);
    if mono == MonotonicMode::Clamp4Point && parsed_method != InterpolationMethod::Quadratic12 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "monotonic=True is only supported with method='quadratic12'".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.horizontal_regular_kernel",
        "Phase 2 horizontal interpolation worker",
    )))
}

/// Call OpenIFS/FULLPOS `SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12` for a point-major batch `(nsrc, nfields)`.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None))]
fn horizontal_regular_kernel_batch<'py>(
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, nloen, source_lats, target_lats, target_lons);
    let parsed_method = InterpolationMethod::parse_regular(method).map_err(error_to_py)?;
    let mono = MonotonicMode::from(extract_truthy(monotonic, false)?);
    if mono == MonotonicMode::Clamp4Point && parsed_method != InterpolationMethod::Quadratic12 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "monotonic=True is only supported with method='quadratic12'".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.horizontal_regular_kernel_batch",
        "Phase 2 horizontal interpolation worker",
    )))
}

/// Call OpenIFS/FULLPOS `SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12` for a C-contiguous field-major batch `(nfields, nsrc)`.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None))]
fn horizontal_regular_kernel_batch_field_major<'py>(
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, nloen, source_lats, target_lats, target_lons);
    let parsed_method = InterpolationMethod::parse_regular(method).map_err(error_to_py)?;
    let mono = MonotonicMode::from(extract_truthy(monotonic, false)?);
    if mono == MonotonicMode::Clamp4Point && parsed_method != InterpolationMethod::Quadratic12 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "monotonic=True is only supported with method='quadratic12'".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.horizontal_regular_kernel_batch_field_major",
        "Phase 2 horizontal interpolation worker",
    )))
}

/// Call OpenIFS/FULLPOS `SUHOX1` + `FPNEAR`/`FPAVG` for a single global field.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="nearest", kslwide=1))]
fn horizontal_halo_kernel<'py>(
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    kslwide: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, nloen, source_lats, target_lats, target_lons);
    let _ = InterpolationMethod::parse_halo(method).map_err(error_to_py)?;
    if kslwide <= 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "kslwide must be positive".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.horizontal_halo_kernel",
        "Phase 2 horizontal interpolation worker",
    )))
}

/// Call OpenIFS/FULLPOS `SUHOX1` + `FPNEAR`/`FPAVG` for a point-major batch `(nsrc, nfields)`.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="nearest", kslwide=1))]
fn horizontal_halo_kernel_batch<'py>(
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    kslwide: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, nloen, source_lats, target_lats, target_lons);
    let _ = InterpolationMethod::parse_halo(method).map_err(error_to_py)?;
    if kslwide <= 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "kslwide must be positive".to_string(),
        )));
    }
    Err(error_to_py(FullposError::not_implemented(
        "fullpos._fullpos_rs.horizontal_halo_kernel_batch",
        "Phase 2 horizontal interpolation worker",
    )))
}

/// Register all 9 horizontal interpolation functions onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fpint4_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpint12_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpavg_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpnear_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_regular_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_regular_kernel_batch, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_regular_kernel_batch_field_major, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_halo_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_halo_kernel_batch, m)?)?;
    Ok(())
}
