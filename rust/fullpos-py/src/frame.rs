//! PyO3 zero-copy bindings for ECMWF `MIR` `FrameFilter` boundary ring extraction,
//! masking, expansion, and boundary index lookup (`fullpos_horizontal::frame`).

use fullpos_core::FullposFloat;
use fullpos_horizontal::frame::{
    frame_count_2d, frame_count_reduced, frame_expand_2d_batch, frame_expand_reduced_batch,
    frame_extract_2d_batch, frame_extract_reduced_batch, frame_indices_2d as rs_frame_indices_2d,
    frame_indices_reduced as rs_frame_indices_reduced, frame_mask_2d_batch,
    frame_mask_reduced_batch,
};
use fullpos_horizontal::vector::ZeroAllocFloat;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ffi::{
    borrow_nd_c_min_ndim, borrow_nonneg_usize_1d, dispatch_f32_f64, into_pyarray_dyn,
    is_f32_ndarray, leading_count, parse_pos_usize, value_err, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

fn parse_pl(py: Python<'_>, pl_obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let out = borrow_nonneg_usize_1d(py, pl_obj, "pl", false)?;
    if out.is_empty() {
        return Err(value_err("pl must not be empty".to_string()));
    }
    Ok(out)
}

fn vec_usize_to_i64(src: Vec<usize>, name: &str) -> PyResult<Vec<i64>> {
    let mut out = Vec::with_capacity(src.len());
    for v in src {
        let iv = i64::try_from(v)
            .map_err(|_| PyValueError::new_err(format!("{name} index {v} overflows int64")))?;
        out.push(iv);
    }
    Ok(out)
}

fn replace_tail_dim(shape: &[usize], tail: usize) -> Vec<usize> {
    let mut out = shape[..shape.len() - 1].to_vec();
    out.push(tail);
    out
}

fn run_frame_2d<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    fn_name: &str,
    build_out_shape: impl FnOnce(&[usize], usize, usize) -> PyResult<Vec<usize>>,
    kernel: impl FnOnce(&[T], usize, usize, usize) -> fullpos_core::Result<Vec<T>> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let borrowed = borrow_nd_c_min_ndim::<T>(py, values, T::DTYPE_NAME, 2, fn_name)?;
    let shape = borrowed.shape().to_vec();
    let ndim = shape.len();
    let (ny, nx) = (shape[ndim - 2], shape[ndim - 1]);
    let nfields = leading_count(&shape[..ndim - 2], fn_name)?;
    let out_shape = build_out_shape(&shape, ny, nx)?;
    let in_slice = borrowed.as_slice();
    let out = detach_scoped(py, || kernel(in_slice, nfields, ny, nx)).map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &out_shape)
}

fn run_frame_1d<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    fn_name: &str,
    build_out_shape: impl FnOnce(&[usize], usize) -> PyResult<Vec<usize>>,
    kernel: impl FnOnce(&[T], usize) -> fullpos_core::Result<Vec<T>> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let borrowed = borrow_nd_c_min_ndim::<T>(py, values, T::DTYPE_NAME, 1, fn_name)?;
    let shape = borrowed.shape().to_vec();
    let ndim = shape.len();
    let n_tail = shape[ndim - 1];
    let nfields = leading_count(&shape[..ndim - 1], fn_name)?;
    let out_shape = build_out_shape(&shape, n_tail)?;
    let in_slice = borrowed.as_slice();
    let out = detach_scoped(py, || kernel(in_slice, nfields)).map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &out_shape)
}

/// Mask the interior of a 2D structured array `(..., ny, nx)` outside an outer `frame`-wide
/// boundary ring with `fill_value` (`NaN` by default).
#[pyfunction]
#[pyo3(signature = (values, frame, *, fill_value=f64::NAN))]
fn frame_mask_2d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    frame: crate::ffi::StrictI64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    dispatch_f32_f64!(is_f32_ndarray(py, values), |T| run_frame_2d::<T>(
        py,
        values,
        "frame_mask_2d",
        |shape, _, _| Ok(shape.to_vec()),
        |s, nfields, ny, nx| frame_mask_2d_batch(s, nfields, ny, nx, f, T::from_f64(fill_value)),
    ))
}

/// Extract compact 1D boundary-ring values `(..., n_frame)` in row-major order from `(..., ny, nx)`.
#[pyfunction]
#[pyo3(signature = (values, frame))]
fn frame_extract_2d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    frame: crate::ffi::StrictI64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    dispatch_f32_f64!(is_f32_ndarray(py, values), |T| run_frame_2d::<T>(
        py,
        values,
        "frame_extract_2d",
        |shape, ny, nx| {
            let n_frame = frame_count_2d(ny, nx, f).map_err(error_to_py)?;
            let mut out = shape[..shape.len() - 2].to_vec();
            out.push(n_frame);
            Ok(out)
        },
        |s, nfields, ny, nx| frame_extract_2d_batch(s, nfields, ny, nx, f),
    ))
}

/// Expand compact 1D boundary-ring values `(..., n_frame)` back to `(..., ny, nx)` with `fill_value`
/// in the interior.
#[pyfunction]
#[pyo3(signature = (values, ny, nx, frame, *, fill_value=f64::NAN))]
fn frame_expand_2d<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    ny: crate::ffi::StrictI64,
    nx: crate::ffi::StrictI64,
    frame: crate::ffi::StrictI64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let ny_u = parse_pos_usize(ny, "ny")?;
    let nx_u = parse_pos_usize(nx, "nx")?;
    let f = parse_pos_usize(frame, "frame")?;
    dispatch_f32_f64!(is_f32_ndarray(py, values), |T| run_frame_1d::<T>(
        py,
        values,
        "frame_expand_2d",
        |shape, n_frame| {
            let expected_frame = frame_count_2d(ny_u, nx_u, f).map_err(error_to_py)?;
            if n_frame != expected_frame {
                return Err(value_err(format!(
                    "frame_expand_2d expected trailing dimension {expected_frame} for shape ({ny_u}, {nx_u}) and frame={f}, got {n_frame}"
                )));
            }
            let mut out = shape[..shape.len() - 1].to_vec();
            out.push(ny_u);
            out.push(nx_u);
            Ok(out)
        },
        |s, nfields| frame_expand_2d_batch(s, nfields, ny_u, nx_u, f, T::from_f64(fill_value)),
    ))
}

/// Mask the interior of a reduced Gaussian array `(..., npoints)` outside an outer `frame`-ring
/// boundary with `fill_value`.
#[pyfunction]
#[pyo3(signature = (values, pl, frame, *, fill_value=f64::NAN))]
fn frame_mask_reduced<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    frame: crate::ffi::StrictI64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    let pl_vec = parse_pl(py, pl)?;
    dispatch_f32_f64!(is_f32_ndarray(py, values), |T| run_frame_1d::<T>(
        py,
        values,
        "frame_mask_reduced",
        |shape, _| Ok(shape.to_vec()),
        |s, nfields| frame_mask_reduced_batch(s, nfields, &pl_vec, f, T::from_f64(fill_value)),
    ))
}

/// Extract compact 1D boundary-ring values `(..., n_frame)` from a reduced Gaussian array
/// `(..., npoints)`.
#[pyfunction]
#[pyo3(signature = (values, pl, frame))]
fn frame_extract_reduced<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    frame: crate::ffi::StrictI64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    let pl_vec = parse_pl(py, pl)?;
    dispatch_f32_f64!(is_f32_ndarray(py, values), |T| run_frame_1d::<T>(
        py,
        values,
        "frame_extract_reduced",
        |shape, _| {
            let n_frame = frame_count_reduced(&pl_vec, f).map_err(error_to_py)?;
            Ok(replace_tail_dim(shape, n_frame))
        },
        |s, nfields| frame_extract_reduced_batch(s, nfields, &pl_vec, f),
    ))
}

/// Expand compact 1D boundary-ring values `(..., n_frame)` back into a full reduced Gaussian
/// array `(..., npoints)` with `fill_value` in the interior.
#[pyfunction]
#[pyo3(signature = (values, pl, frame, *, fill_value=f64::NAN))]
fn frame_expand_reduced<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    frame: crate::ffi::StrictI64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let f = parse_pos_usize(frame, "frame")?;
    let pl_vec = parse_pl(py, pl)?;
    let npoints: usize = pl_vec.iter().sum();
    dispatch_f32_f64!(is_f32_ndarray(py, values), |T| run_frame_1d::<T>(
        py,
        values,
        "frame_expand_reduced",
        |shape, _| Ok(replace_tail_dim(shape, npoints)),
        |s, nfields| frame_expand_reduced_batch(s, nfields, &pl_vec, f, T::from_f64(fill_value)),
    ))
}

type FrameIndicesTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

fn pack_frame_indices<'py>(
    py: Python<'py>,
    flat: Vec<usize>,
    second: Vec<usize>,
    third: Vec<usize>,
    second_name: &str,
    third_name: &str,
) -> PyResult<FrameIndicesTuple<'py>> {
    Ok((
        vec_usize_to_i64(flat, "flat")?.into_pyarray(py),
        vec_usize_to_i64(second, second_name)?.into_pyarray(py),
        vec_usize_to_i64(third, third_name)?.into_pyarray(py),
    ))
}

/// Return deterministic row-major boundary `(flat_index, row_index, col_index)` arrays for `(ny, nx)`.
#[pyfunction]
#[pyo3(signature = (ny, nx, frame))]
fn frame_indices_2d<'py>(
    py: Python<'py>,
    ny: crate::ffi::StrictI64,
    nx: crate::ffi::StrictI64,
    frame: crate::ffi::StrictI64,
) -> PyResult<FrameIndicesTuple<'py>> {
    let ny_u = parse_pos_usize(ny, "ny")?;
    let nx_u = parse_pos_usize(nx, "nx")?;
    let f = parse_pos_usize(frame, "frame")?;
    let (flat, rows, cols) =
        crate::detach_serial(py, || rs_frame_indices_2d(ny_u, nx_u, f)).map_err(error_to_py)?;
    pack_frame_indices(py, flat, rows, cols, "row", "col")
}

/// Return deterministic row-major boundary `(flat_index, ring_index, lon_index)` arrays for `pl`.
#[pyfunction]
#[pyo3(signature = (pl, frame))]
fn frame_indices_reduced<'py>(
    py: Python<'py>,
    pl: &Bound<'py, PyAny>,
    frame: crate::ffi::StrictI64,
) -> PyResult<FrameIndicesTuple<'py>> {
    let f = parse_pos_usize(frame, "frame")?;
    let pl_vec = parse_pl(py, pl)?;
    let (flat, rings, cols) =
        crate::detach_serial(py, || rs_frame_indices_reduced(&pl_vec, f)).map_err(error_to_py)?;
    pack_frame_indices(py, flat, rings, cols, "ring", "lon")
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(frame_mask_2d, m)?)?;
    m.add_function(wrap_pyfunction!(frame_extract_2d, m)?)?;
    m.add_function(wrap_pyfunction!(frame_expand_2d, m)?)?;
    m.add_function(wrap_pyfunction!(frame_mask_reduced, m)?)?;
    m.add_function(wrap_pyfunction!(frame_extract_reduced, m)?)?;
    m.add_function(wrap_pyfunction!(frame_expand_reduced, m)?)?;
    m.add_function(wrap_pyfunction!(frame_indices_2d, m)?)?;
    m.add_function(wrap_pyfunction!(frame_indices_reduced, m)?)?;
    Ok(())
}
