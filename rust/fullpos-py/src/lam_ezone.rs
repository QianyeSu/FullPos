//! PyO3 bindings for Pure-Rust OpenIFS/ALADIN LAM bi-periodic extension zone
//! (`E-zone`, `FPGELZ0` / `EBI_GRID` / Boyd & Davies blending).

use fullpos_spectral::{
    auto_ezone_total_dim, lam_crop_ci_domain_into_f32, lam_crop_ci_domain_into_f64,
    next_fft_smooth, EzoneMethod, LamEzonePlan, DEFAULT_MIN_EZONE_WIDTH,
};
use numpy::{PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ffi::{
    borrow_nd_c_min_ndim, is_f32_ndarray, leading_count, parse_nonneg_usize as parse_nonneg,
    parse_opt_nonneg_usize as parse_opt_nonneg, value_err, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

type NdLamExtract<'py, T> = (BufND<'py, T>, Vec<usize>, usize, usize, usize);

fn extract_nd_lam<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    fn_name: &str,
) -> PyResult<NdLamExtract<'py, T>> {
    let buf = borrow_nd_c_min_ndim::<T>(py, obj, T::DTYPE_NAME, 2, fn_name)?;
    let shape = buf.shape();
    let ndim = shape.len();
    let ny = shape[ndim - 2];
    let nx = shape[ndim - 1];
    let leading = shape[..ndim - 2].to_vec();
    let nfields = leading_count(&leading, fn_name)?;
    Ok((buf, leading, nfields, ny, nx))
}

fn run_lam_out<'py, T: FfiFloat>(
    py: Python<'py>,
    leading: Vec<usize>,
    out_ny: usize,
    out_nx: usize,
    run_kernel: bool,
    op: impl FnOnce(&mut [T]) -> fullpos_core::Result<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let mut out_shape = leading;
    out_shape.push(out_ny);
    out_shape.push(out_nx);

    crate::ffi::check_numpy_shape_bytes::<T>(&out_shape)?;
    let out = PyArrayDyn::<T>::zeros(py, out_shape.as_slice(), false);
    if !out.is_c_contiguous() {
        return Err(value_err("output buffer must be C-contiguous".to_string()));
    }
    if run_kernel {
        let mut rw = out.readwrite();
        let out_slice = rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("output buffer error: {e}")))?;
        detach_scoped(py, || op(out_slice)).map_err(error_to_py)?;
    }
    Ok(out.into_any())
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

fn lam_extend_ezone_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ey: Option<usize>,
    ex: Option<usize>,
    method: EzoneMethod,
    fft_friendly: bool,
    extend_fn: fn(&LamEzonePlan, &[T], usize, &mut [T]) -> fullpos_core::Result<()>,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, leading, nfields, ny_ci, nx_ci) =
        extract_nd_lam::<T>(py, values, "lam_extend_ezone")?;
    let ey_res = resolve_axis_ezone(ny_ci, ey, fft_friendly)?;
    let ex_res = resolve_axis_ezone(nx_ci, ex, fft_friendly)?;
    let plan = LamEzonePlan::new(ny_ci, nx_ci, ey_res, ex_res, method).map_err(error_to_py)?;
    let in_slice = arr.as_slice();
    run_lam_out::<T>(
        py,
        leading,
        plan.geometry.ny_ext,
        plan.geometry.nx_ext,
        nfields > 0,
        |out_slice| extend_fn(&plan, in_slice, nfields, out_slice),
    )
}

/// Extend regional LAM `C+I` field(s) `(..., ny, nx)` into a bi-periodic `C+I+E` domain
/// `(..., ny_ext, nx_ext)` via Boyd (`erf`/`tanh`), `ESEAM` (`seam`), OpenIFS `FPGELZ0`
/// cubic Hermite spline, or Davies cosine-bell blending.
#[pyfunction]
#[pyo3(signature = (values, *, ey=None, ex=None, method="boyd", boyd_scale=None, seam_width=None, seam_mix_scale=None, fft_friendly=false))]
#[allow(clippy::too_many_arguments)]
fn lam_extend_ezone<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ey: Option<i64>,
    ex: Option<i64>,
    method: &str,
    boyd_scale: Option<f64>,
    seam_width: Option<i64>,
    seam_mix_scale: Option<f64>,
    fft_friendly: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ey_u = parse_opt_nonneg(ey, "ey")?;
    let ex_u = parse_opt_nonneg(ex, "ex")?;
    let seam_w = parse_opt_nonneg(seam_width, "seam_width")?;
    let ez_method = EzoneMethod::parse_with_seam(method, boyd_scale, seam_w, seam_mix_scale)
        .map_err(error_to_py)?;
    if is_f32_ndarray(py, values) {
        lam_extend_ezone_typed::<f32>(
            py,
            values,
            ey_u,
            ex_u,
            ez_method,
            fft_friendly,
            LamEzonePlan::extend_into_f32,
        )
    } else {
        lam_extend_ezone_typed::<f64>(
            py,
            values,
            ey_u,
            ex_u,
            ez_method,
            fft_friendly,
            LamEzonePlan::extend_into_f64,
        )
    }
}

fn lam_crop_ci_domain_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ny_ci: usize,
    nx_ci: usize,
    offset_y: usize,
    offset_x: usize,
    crop_fn: fn(
        &[T],
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        &mut [T],
    ) -> fullpos_core::Result<()>,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, leading, nfields, ny_ext, nx_ext) =
        extract_nd_lam::<T>(py, values, "lam_crop_ci_domain")?;
    let in_slice = arr.as_slice();
    run_lam_out::<T>(py, leading, ny_ci, nx_ci, true, |out_slice| {
        crop_fn(
            in_slice, nfields, ny_ext, nx_ext, ny_ci, nx_ci, offset_y, offset_x, out_slice,
        )
    })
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
        lam_crop_ci_domain_typed::<f32>(
            py,
            values,
            ny_u,
            nx_u,
            oy_u,
            ox_u,
            lam_crop_ci_domain_into_f32,
        )
    } else {
        lam_crop_ci_domain_typed::<f64>(
            py,
            values,
            ny_u,
            nx_u,
            oy_u,
            ox_u,
            lam_crop_ci_domain_into_f64,
        )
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
