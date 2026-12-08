//! PyO3 bindings for Pure-Rust OpenIFS/ALADIN LAM bi-periodic extension zone
//! (`E-zone`, `FPGELZ0` / `EBI_GRID` / Boyd & Davies blending).

use fullpos_core::FullposFloat;
use fullpos_spectral::{
    auto_ezone_total_dim, lam_crop_ci_domain_into as rs_lam_crop_ci_domain_into, next_fft_smooth,
    EzoneMethod, LamEzonePlan, DEFAULT_MIN_EZONE_WIDTH,
};
use numpy::{Element, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ffi::{
    borrow_nd_c_min_ndim, is_f32_ndarray, leading_count, parse_nonneg_usize as parse_nonneg,
    parse_opt_nonneg_usize as parse_opt_nonneg, BufND,
};
use crate::{detach_scoped, error_to_py};

type NdLamExtract<'py, T> = (BufND<'py, T>, Vec<usize>, usize, usize, usize);

fn extract_nd_lam<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    fn_name: &str,
) -> PyResult<NdLamExtract<'py, T>> {
    let buf = borrow_nd_c_min_ndim::<T>(py, obj, dtype_name, 2, fn_name)?;
    let shape = buf.shape();
    let ndim = shape.len();
    let ny = shape[ndim - 2];
    let nx = shape[ndim - 1];
    let leading = shape[..ndim - 2].to_vec();
    let nfields = leading_count(&leading, fn_name)?;
    Ok((buf, leading, nfields, ny, nx))
}

fn resolve_axis_ezone(n_ci: usize, e_opt: Option<usize>, fft_friendly: bool) -> PyResult<usize> {
    match e_opt {
        None => {
            if fft_friendly {
                Ok(auto_ezone_total_dim(n_ci, None).saturating_sub(n_ci))
            } else {
                Ok(n_ci.div_ceil(10).max(DEFAULT_MIN_EZONE_WIDTH))
            }
        }
        Some(e_req) => {
            if fft_friendly {
                let target = n_ci.checked_add(e_req).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "LAM E-zone dimension overflow for n_ci={n_ci}, e={e_req}"
                    ))
                })?;
                Ok(next_fft_smooth(target).saturating_sub(n_ci))
            } else {
                Ok(e_req)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lam_extend_ezone_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ey: Option<usize>,
    ex: Option<usize>,
    method: EzoneMethod,
    fft_friendly: bool,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, leading, nfields, ny_ci, nx_ci) =
        extract_nd_lam::<T>(py, values, dtype_name, "lam_extend_ezone")?;
    let ey_res = resolve_axis_ezone(ny_ci, ey, fft_friendly)?;
    let ex_res = resolve_axis_ezone(nx_ci, ex, fft_friendly)?;
    let plan = LamEzonePlan::new(ny_ci, nx_ci, ey_res, ex_res, method).map_err(error_to_py)?;

    let mut out_shape = leading;
    out_shape.push(plan.geometry.ny_ext);
    out_shape.push(plan.geometry.nx_ext);

    let out = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err("output buffer must be C-contiguous"));
    }
    if nfields > 0 {
        let in_slice = arr.as_slice();
        let mut rw = out.readwrite();
        let out_slice = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
        detach_scoped(py, || plan.extend_into(in_slice, nfields, out_slice))
            .map_err(error_to_py)?;
    }
    Ok(out.into_any())
}

/// Extend regional LAM `C+I` field(s) `(..., ny, nx)` into a bi-periodic `C+I+E` domain
/// `(..., ny_ext, nx_ext)` via Boyd (`erf`/`tanh`), OpenIFS `FPGELZ0` cubic Hermite spline,
/// or Davies cosine-bell blending.
#[pyfunction]
#[pyo3(signature = (values, *, ey=None, ex=None, method="boyd", boyd_scale=None, fft_friendly=false))]
fn lam_extend_ezone<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ey: Option<i64>,
    ex: Option<i64>,
    method: &str,
    boyd_scale: Option<f64>,
    fft_friendly: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ey_u = parse_opt_nonneg(ey, "ey")?;
    let ex_u = parse_opt_nonneg(ex, "ex")?;
    let ez_method = EzoneMethod::parse(method, boyd_scale).map_err(error_to_py)?;
    if is_f32_ndarray(py, values) {
        lam_extend_ezone_typed::<f32>(py, values, ey_u, ex_u, ez_method, fft_friendly, "float32")
    } else {
        lam_extend_ezone_typed::<f64>(py, values, ey_u, ex_u, ez_method, fft_friendly, "float64")
    }
}

#[allow(clippy::too_many_arguments)]
fn lam_crop_ci_domain_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ny_ci: usize,
    nx_ci: usize,
    offset_y: usize,
    offset_x: usize,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, leading, nfields, ny_ext, nx_ext) =
        extract_nd_lam::<T>(py, values, dtype_name, "lam_crop_ci_domain")?;

    let mut out_shape = leading;
    out_shape.push(ny_ci);
    out_shape.push(nx_ci);

    let out = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err("output buffer must be C-contiguous"));
    }
    let in_slice = arr.as_slice();
    let mut rw = out.readwrite();
    let out_slice = rw
        .as_slice_mut()
        .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
    detach_scoped(py, || {
        rs_lam_crop_ci_domain_into(
            in_slice, nfields, ny_ext, nx_ext, ny_ci, nx_ci, offset_y, offset_x, out_slice,
        )
    })
    .map_err(error_to_py)?;
    Ok(out.into_any())
}

/// Crop bi-periodic LAM `C+I+E` field(s) `(..., ny_ext, nx_ext)` back to the physical `C+I`
/// subdomain `(..., ny_ci, nx_ci)` starting at `(offset_y, offset_x)`.
#[pyfunction]
#[pyo3(signature = (values, ny_ci, nx_ci, *, offset_y=0, offset_x=0))]
fn lam_crop_ci_domain<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ny_ci: i64,
    nx_ci: i64,
    offset_y: i64,
    offset_x: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let ny_u = parse_nonneg(ny_ci, "ny_ci")?;
    let nx_u = parse_nonneg(nx_ci, "nx_ci")?;
    let oy_u = parse_nonneg(offset_y, "offset_y")?;
    let ox_u = parse_nonneg(offset_x, "offset_x")?;
    if is_f32_ndarray(py, values) {
        lam_crop_ci_domain_typed::<f32>(py, values, ny_u, nx_u, oy_u, ox_u, "float32")
    } else {
        lam_crop_ci_domain_typed::<f64>(py, values, ny_u, nx_u, oy_u, ox_u, "float64")
    }
}

/// Return the smallest even 5-smooth (`2^a * 3^b * 5^c`) FFT-friendly dimension `>= n`.
#[pyfunction]
#[pyo3(signature = (n))]
fn lam_next_fft_size(n: i64) -> PyResult<usize> {
    let n_u = parse_nonneg(n, "n")?;
    Ok(next_fft_smooth(n_u))
}

/// Register LAM E-zone extension and cropping entry points onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lam_extend_ezone, m)?)?;
    m.add_function(wrap_pyfunction!(lam_crop_ci_domain, m)?)?;
    m.add_function(wrap_pyfunction!(lam_next_fft_size, m)?)?;
    Ok(())
}
