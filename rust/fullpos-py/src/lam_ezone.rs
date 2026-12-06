//! PyO3 bindings for Pure-Rust OpenIFS/ALADIN LAM bi-periodic extension zone
//! (`E-zone`, `FPGELZ0` / `EBI_GRID` / Boyd & Davies blending).

use fullpos_core::FullposFloat;
use fullpos_spectral::{
    auto_ezone_total_dim, lam_crop_ci_domain_into as rs_lam_crop_ci_domain_into, next_fft_smooth,
    EzoneMethod, LamEzonePlan, DEFAULT_MIN_EZONE_WIDTH,
};
use numpy::{
    dtype, Element, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error_to_py;

/// Return `true` when `obj` is a NumPy array whose element dtype is `float32`.
fn is_f32_ndarray<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> bool {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        return arr.dtype().is_equiv_to(&dtype::<f32>(py));
    }
    false
}

/// Validate and convert a signed integer argument into `usize`.
fn parse_nonneg(val: i64, name: &str) -> PyResult<usize> {
    if val < 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be non-negative, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| PyValueError::new_err(format!("{name} {val} overflows usize")))
}

/// Validate and convert an optional signed integer argument into `Option<usize>`.
fn parse_opt_nonneg(val: Option<i64>, name: &str) -> PyResult<Option<usize>> {
    match val {
        None => Ok(None),
        Some(v) => Ok(Some(parse_nonneg(v, name)?)),
    }
}

/// Borrow a C-contiguous slice from a `PyArrayDyn<T>`.
fn borrow_c_slice<'a, T: Element>(
    arr: &Bound<'_, PyArrayDyn<T>>,
    ro: &'a PyReadonlyArrayDyn<'_, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    ro.as_slice()
        .map_err(|e| PyValueError::new_err(format!("{name} must be C-contiguous: {e}")))
}

/// Borrow (zero-copy when already C-contiguous with matching dtype) or coerce an ND (`>= 2D`)
/// array `(..., ny, nx)` of `T`.
///
/// Returns `(contiguous_array, leading_shape, nfields, ny, nx)`.
type NdLamExtract<'py, T> = (Bound<'py, PyArrayDyn<T>>, Vec<usize>, usize, usize, usize);

fn extract_nd_lam<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    fn_name: &str,
) -> PyResult<NdLamExtract<'py, T>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() < 2 {
            return Err(PyValueError::new_err(format!(
                "{fn_name} expects at least a 2D array (..., ny, nx), got {}D",
                untyped.ndim()
            )));
        }
    }

    let arr: Bound<'py, PyArrayDyn<T>> = if let Ok(existing) = obj.cast::<PyArrayDyn<T>>() {
        if existing.is_c_contiguous() {
            existing.clone()
        } else {
            let np = py.import("numpy")?;
            let dt = np.getattr(dtype_name)?;
            let coerced = np.call_method1("ascontiguousarray", (obj, dt))?;
            coerced
                .cast::<PyArrayDyn<T>>()
                .map_err(|_| {
                    PyValueError::new_err(format!(
                        "{fn_name} values must be convertible to a {dtype_name} array"
                    ))
                })?
                .clone()
        }
    } else {
        let np = py.import("numpy")?;
        let dt = np.getattr(dtype_name)?;
        let coerced = np.call_method1("ascontiguousarray", (obj, dt))?;
        coerced
            .cast::<PyArrayDyn<T>>()
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "{fn_name} values must be convertible to a {dtype_name} array"
                ))
            })?
            .clone()
    };

    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{fn_name} values must be C-contiguous"
        )));
    }
    let shape = arr.shape();
    let ndim = shape.len();
    if ndim < 2 {
        return Err(PyValueError::new_err(format!(
            "{fn_name} expects at least a 2D array (..., ny, nx), got {ndim}D"
        )));
    }
    let ny = shape[ndim - 2];
    let nx = shape[ndim - 1];
    let leading = shape[..ndim - 2].to_vec();
    let mut nfields = 1_usize;
    for &d in &leading {
        nfields = nfields.checked_mul(d).ok_or_else(|| {
            PyValueError::new_err(format!("{fn_name} leading batch dimensions overflow usize"))
        })?;
    }
    Ok((arr, leading, nfields, ny, nx))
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
        let ro = arr.readonly();
        let in_slice = borrow_c_slice(&arr, &ro, "values")?;
        let mut rw = out.readwrite();
        let out_slice = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
        py.detach(|| plan.extend_into(in_slice, nfields, out_slice))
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
    let ro = arr.readonly();
    let in_slice = borrow_c_slice(&arr, &ro, "values")?;
    let mut rw = out.readwrite();
    let out_slice = rw
        .as_slice_mut()
        .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
    py.detach(|| {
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
