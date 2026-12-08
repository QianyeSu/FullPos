//! PyO3 bindings for general vertical mass-weighted column integrals (`fullpos-vertical`).
//!
//! Exposes four GIL-released (`py.detach`), native `f32`/`f64`, zero-copy entry points
//! supporting both 2D `(ncol, nlev)` and 3D strided `(n_outer, nlev, n_inner)` layouts:
//! - `column_integral`
//! - `diagnose_tcwv`
//! - `diagnose_ivt`
//! - `diagnose_column_energy`

use fullpos_vertical::{
    column_integral_strided, column_integral_strided_with_constants,
    diagnose_column_energy_strided, diagnose_column_energy_strided_with_constants,
    diagnose_ivt_strided, diagnose_ivt_strided_with_constants, diagnose_tcwv_strided,
    diagnose_tcwv_strided_with_constants, BoundSpec, ColumnIntegralConfig, VerticalCoord,
};
use numpy::ndarray::{Array1, Array2};
use numpy::{
    Element, IntoPyArray, PyArray0, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::{detach_scoped, error_to_py, extract_truthy};

enum Buf1D<'py, T: Element> {
    Borrowed(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf1D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(ro) => ro
                .as_slice()
                .expect("Buf1D::Borrowed is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

enum Buf2Or3D<'py, T: Element> {
    Borrowed2(PyReadonlyArray2<'py, T>),
    Borrowed3(PyReadonlyArray3<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf2Or3D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed2(ro) => ro
                .as_slice()
                .expect("Buf2Or3D::Borrowed2 is guaranteed C-contiguous"),
            Self::Borrowed3(ro) => ro
                .as_slice()
                .expect("Buf2Or3D::Borrowed3 is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

enum Buf1Or2Or3D<'py, T: Element> {
    Borrowed1(PyReadonlyArray1<'py, T>),
    Borrowed2(PyReadonlyArray2<'py, T>),
    Borrowed3(PyReadonlyArray3<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf1Or2Or3D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed1(ro) => ro
                .as_slice()
                .expect("Buf1Or2Or3D::Borrowed1 is guaranteed C-contiguous"),
            Self::Borrowed2(ro) => ro
                .as_slice()
                .expect("Buf1Or2Or3D::Borrowed2 is guaranteed C-contiguous"),
            Self::Borrowed3(ro) => ro
                .as_slice()
                .expect("Buf1Or2Or3D::Borrowed3 is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

enum BoundBuf<'py> {
    None,
    Scalar(f64),
    Borrowed1(PyReadonlyArray1<'py, f64>),
    Borrowed2(PyReadonlyArray2<'py, f64>),
    Owned(Vec<f64>),
}

impl BoundBuf<'_> {
    #[inline]
    fn as_spec(&self) -> BoundSpec<'_> {
        match self {
            Self::None => BoundSpec::None,
            Self::Scalar(v) => BoundSpec::Scalar(*v),
            Self::Borrowed1(ro) => BoundSpec::PerColumn(
                ro.as_slice()
                    .expect("BoundBuf::Borrowed1 is guaranteed C-contiguous"),
            ),
            Self::Borrowed2(ro) => BoundSpec::PerColumn(
                ro.as_slice()
                    .expect("BoundBuf::Borrowed2 is guaranteed C-contiguous"),
            ),
            Self::Owned(v) => BoundSpec::PerColumn(v.as_slice()),
        }
    }
}

#[inline]
fn is_f32_values(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray2<f32>>().is_ok() || obj.cast::<PyArray3<f32>>().is_ok()
}

#[inline]
fn is_f32_pressures(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray1<f32>>().is_ok()
        || obj.cast::<PyArray2<f32>>().is_ok()
        || obj.cast::<PyArray3<f32>>().is_ok()
}

fn copy_2d_row_major<T: Element + Copy>(
    ro: &PyReadonlyArray2<'_, T>,
    rows: usize,
    cols: usize,
) -> Vec<T> {
    let view = ro.as_array();
    let mut v = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            v.push(view[[r, c]]);
        }
    }
    v
}

fn copy_3d_row_major<T: Element + Copy>(
    ro: &PyReadonlyArray3<'_, T>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> Vec<T> {
    let view = ro.as_array();
    let mut v = Vec::with_capacity(d0 * d1 * d2);
    for i0 in 0..d0 {
        for i1 in 0..d1 {
            for i2 in 0..d2 {
                v.push(view[[i0, i1, i2]]);
            }
        }
    }
    v
}

fn extract_1d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf1D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok(Buf1D::Borrowed(ro));
        }
        return Ok(Buf1D::Owned(ro.as_array().iter().copied().collect()));
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let untyped = conv.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} could not be converted to a 1D {dtype_name} array"
        ))
    })?;
    if untyped.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D array, got {}D",
            untyped.ndim()
        )));
    }
    let arr = conv.cast::<PyArray1<T>>()?;
    let ro = arr.readonly();
    if arr.is_c_contiguous() && ro.as_slice().is_ok() {
        Ok(Buf1D::Borrowed(ro))
    } else {
        Ok(Buf1D::Owned(ro.as_array().iter().copied().collect()))
    }
}

fn extract_values_2d_or_3d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(bool, usize, usize, usize, Buf2Or3D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((false, s[0], s[1], 1, Buf2Or3D::Borrowed2(ro)));
        }
        return Ok((
            false,
            s[0],
            s[1],
            1,
            Buf2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
        ));
    }
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((true, s[0], s[1], s[2], Buf2Or3D::Borrowed3(ro)));
        }
        return Ok((
            true,
            s[0],
            s[1],
            s[2],
            Buf2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2])),
        ));
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let untyped = conv.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} could not be converted to a 2D or 3D {dtype_name} array"
        ))
    })?;
    match untyped.ndim() {
        2 => {
            let arr = conv.cast::<PyArray2<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((false, s[0], s[1], 1, Buf2Or3D::Borrowed2(ro)))
            } else {
                Ok((
                    false,
                    s[0],
                    s[1],
                    1,
                    Buf2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
                ))
            }
        }
        3 => {
            let arr = conv.cast::<PyArray3<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((true, s[0], s[1], s[2], Buf2Or3D::Borrowed3(ro)))
            } else {
                Ok((
                    true,
                    s[0],
                    s[1],
                    s[2],
                    Buf2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2])),
                ))
            }
        }
        ndim => Err(PyValueError::new_err(format!(
            "{name} must be 2D (ncol, nlev) or 3D (n_outer, nlev, n_inner), got {ndim}D"
        ))),
    }
}

fn extract_pressures_1_2_3d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(usize, usize, usize, usize, Buf1Or2Or3D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        let n = arr.shape()[0];
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((1, 1, n, 1, Buf1Or2Or3D::Borrowed1(ro)));
        }
        return Ok((
            1,
            1,
            n,
            1,
            Buf1Or2Or3D::Owned(ro.as_array().iter().copied().collect()),
        ));
    }
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((2, s[0], s[1], 1, Buf1Or2Or3D::Borrowed2(ro)));
        }
        return Ok((
            2,
            s[0],
            s[1],
            1,
            Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
        ));
    }
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok((3, s[0], s[1], s[2], Buf1Or2Or3D::Borrowed3(ro)));
        }
        return Ok((
            3,
            s[0],
            s[1],
            s[2],
            Buf1Or2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2])),
        ));
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let untyped = conv.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} could not be converted to a 1D/2D/3D {dtype_name} array"
        ))
    })?;
    match untyped.ndim() {
        1 => {
            let arr = conv.cast::<PyArray1<T>>()?;
            let n = arr.shape()[0];
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((1, 1, n, 1, Buf1Or2Or3D::Borrowed1(ro)))
            } else {
                Ok((
                    1,
                    1,
                    n,
                    1,
                    Buf1Or2Or3D::Owned(ro.as_array().iter().copied().collect()),
                ))
            }
        }
        2 => {
            let arr = conv.cast::<PyArray2<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((2, s[0], s[1], 1, Buf1Or2Or3D::Borrowed2(ro)))
            } else {
                Ok((
                    2,
                    s[0],
                    s[1],
                    1,
                    Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1])),
                ))
            }
        }
        3 => {
            let arr = conv.cast::<PyArray3<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok((3, s[0], s[1], s[2], Buf1Or2Or3D::Borrowed3(ro)))
            } else {
                Ok((
                    3,
                    s[0],
                    s[1],
                    s[2],
                    Buf1Or2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2])),
                ))
            }
        }
        ndim => Err(PyValueError::new_err(format!(
            "{name} must be 1D, 2D, or 3D, got {ndim}D"
        ))),
    }
}

fn extract_bound_arg<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    is_3d: bool,
    n_outer: usize,
    n_inner: usize,
    name: &str,
) -> PyResult<BoundBuf<'py>> {
    let Some(val) = obj else {
        return Ok(BoundBuf::None);
    };
    if let Ok(scalar) = val.extract::<f64>() {
        return Ok(BoundBuf::Scalar(scalar));
    }
    if let Ok(arr0) = val.cast::<PyArray0<f64>>() {
        let v = *arr0.readonly().as_array().first().unwrap();
        return Ok(BoundBuf::Scalar(v));
    }
    if let Ok(arr1) = val.cast::<PyArray1<f64>>() {
        let expected = n_outer * n_inner;
        if arr1.shape()[0] != expected {
            return Err(PyValueError::new_err(format!(
                "{name} length {} does not match ncol ({expected})",
                arr1.shape()[0]
            )));
        }
        let ro = arr1.readonly();
        if arr1.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok(BoundBuf::Borrowed1(ro));
        }
        return Ok(BoundBuf::Owned(ro.as_array().iter().copied().collect()));
    }
    if let Ok(arr2) = val.cast::<PyArray2<f64>>() {
        let s = arr2.shape();
        if !is_3d || s[0] != n_outer || s[1] != n_inner {
            return Err(PyValueError::new_err(format!(
                "{name} shape ({}, {}) does not match ({n_outer}, {n_inner})",
                s[0], s[1]
            )));
        }
        let ro = arr2.readonly();
        if arr2.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok(BoundBuf::Borrowed2(ro));
        }
        return Ok(BoundBuf::Owned(copy_2d_row_major(&ro, s[0], s[1])));
    }
    let np = py.import("numpy")?;
    let conv = np.call_method1("ascontiguousarray", (val, "float64"))?;
    let untyped = conv.cast::<PyUntypedArray>()?;
    match untyped.ndim() {
        0 => {
            let arr0 = conv.cast::<PyArray0<f64>>()?;
            let v = *arr0.readonly().as_array().first().unwrap();
            Ok(BoundBuf::Scalar(v))
        }
        1 => {
            let arr1 = conv.cast::<PyArray1<f64>>()?;
            let expected = n_outer * n_inner;
            if arr1.shape()[0] != expected {
                return Err(PyValueError::new_err(format!(
                    "{name} length {} does not match ncol ({expected})",
                    arr1.shape()[0]
                )));
            }
            let ro = arr1.readonly();
            if arr1.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok(BoundBuf::Borrowed1(ro))
            } else {
                Ok(BoundBuf::Owned(ro.as_array().iter().copied().collect()))
            }
        }
        2 => {
            let arr2 = conv.cast::<PyArray2<f64>>()?;
            let s = arr2.shape();
            if !is_3d || s[0] != n_outer || s[1] != n_inner {
                return Err(PyValueError::new_err(format!(
                    "{name} shape ({}, {}) does not match ({n_outer}, {n_inner})",
                    s[0], s[1]
                )));
            }
            let ro = arr2.readonly();
            if arr2.is_c_contiguous() && ro.as_slice().is_ok() {
                Ok(BoundBuf::Borrowed2(ro))
            } else {
                Ok(BoundBuf::Owned(copy_2d_row_major(&ro, s[0], s[1])))
            }
        }
        ndim => Err(PyValueError::new_err(format!(
            "{name} must be a scalar, 1D, or 2D array, got {ndim}D"
        ))),
    }
}

fn extract_ps_required<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    ncol: usize,
) -> PyResult<Buf1D<'py, f64>> {
    let ps_obj = obj.ok_or_else(|| {
        PyValueError::new_err("surface_pressure (ps) is required for hybrid coordinates")
    })?;
    let buf = extract_1d::<f64>(py, ps_obj, "ps", "float64")?;
    if buf.as_slice().len() != ncol {
        return Err(PyValueError::new_err(format!(
            "ps length {} must equal ncol ({ncol})",
            buf.as_slice().len()
        )));
    }
    Ok(buf)
}

fn extract_ps_optional<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    ncol: usize,
) -> PyResult<Option<Buf1D<'py, f64>>> {
    match obj {
        None => Ok(None),
        Some(ps_obj) => {
            let buf = extract_1d::<f64>(py, ps_obj, "ps", "float64")?;
            if buf.as_slice().len() != ncol {
                return Err(PyValueError::new_err(format!(
                    "ps length {} must equal ncol ({ncol})",
                    buf.as_slice().len()
                )));
            }
            Ok(Some(buf))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_nd_pressure_layout(
    p_ndim: usize,
    p_outer: usize,
    p_nlev: usize,
    p_inner: usize,
    val_is_3d: bool,
    val_outer: usize,
    val_inner: usize,
    expected_p_nlev: usize,
    name: &str,
) -> PyResult<bool> {
    if p_nlev != expected_p_nlev {
        return Err(PyValueError::new_err(format!(
            "{name} vertical axis size {p_nlev} must equal {expected_p_nlev}"
        )));
    }
    if p_ndim == 1 {
        return Ok(true);
    }
    if val_is_3d {
        if p_ndim != 3 || p_outer != val_outer || p_inner != val_inner {
            return Err(PyValueError::new_err(format!(
                "{name} shape ({p_outer}, {p_nlev}, {p_inner}) must match values non-vertical shape ({val_outer}, ..., {val_inner})"
            )));
        }
    } else if p_ndim != 2 || p_outer != val_outer {
        return Err(PyValueError::new_err(format!(
            "{name} shape must match 2D values ({val_outer}, ...)"
        )));
    }
    Ok(false)
}

fn vec_to_collapsed_pyarray<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    is_3d: bool,
    n_outer: usize,
    n_inner: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if is_3d {
        let arr = Array2::from_shape_vec((n_outer, n_inner), data).map_err(|e| {
            PyValueError::new_err(format!("failed to shape ({n_outer}, {n_inner}) array: {e}"))
        })?;
        Ok(arr.into_pyarray(py).into_any())
    } else {
        let arr = Array1::from_shape_vec((n_outer,), data).map_err(|e| {
            PyValueError::new_err(format!("failed to shape ({n_outer},) array: {e}"))
        })?;
        Ok(arr.into_pyarray(py).into_any())
    }
}

enum CoordKind {
    Hybrid,
    HalfPressures,
    FullPressures,
}

fn resolve_coord_kind(
    p_half: Option<&Bound<'_, PyAny>>,
    p_full: Option<&Bound<'_, PyAny>>,
    ak: Option<&Bound<'_, PyAny>>,
    bk: Option<&Bound<'_, PyAny>>,
) -> PyResult<CoordKind> {
    let has_hybrid = ak.is_some() || bk.is_some();
    if has_hybrid && (ak.is_none() || bk.is_none()) {
        return Err(PyValueError::new_err(
            "both ak and bk must be provided together",
        ));
    }
    let count =
        usize::from(p_half.is_some()) + usize::from(p_full.is_some()) + usize::from(has_hybrid);
    if count != 1 {
        return Err(PyValueError::new_err(
            "specify exactly one coordinate mode: (ak, bk, ps), p_half, or p_full",
        ));
    }
    if has_hybrid {
        Ok(CoordKind::Hybrid)
    } else if p_half.is_some() {
        Ok(CoordKind::HalfPressures)
    } else {
        Ok(CoordKind::FullPressures)
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_matching_shape(
    name: &str,
    a_is_3d: bool,
    a_o: usize,
    a_l: usize,
    a_i: usize,
    b_is_3d: bool,
    b_o: usize,
    b_l: usize,
    b_i: usize,
) -> PyResult<()> {
    if a_is_3d != b_is_3d || a_o != b_o || a_l != b_l || a_i != b_i {
        return Err(PyValueError::new_err(format!(
            "{name} shape ({b_o}, {b_l}, {b_i}) does not match reference shape ({a_o}, {a_l}, {a_i})"
        )));
    }
    Ok(())
}

/// Generic strided column integral `(1/g) * integral_{p_top}^{p_bottom} X dp`.
#[pyfunction]
#[pyo3(signature = (
    values,
    *,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    divide_by_g=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn column_integral<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    divide_by_g: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc_opt = extract_constants(py, constants)?;
    let cfg = ColumnIntegralConfig {
        divide_by_g: extract_truthy(divide_by_g, true)?,
        skipna: extract_truthy(skipna, false)?,
    };
    let val_f32 = is_f32_values(values);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, val_buf) =
                extract_values_2d_or_3d::<$T>(py, values, "values", $dt_name)?;
            let ncol = n_outer * n_inner;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
            let val_s = val_buf.as_slice();
            let pt_s = pt_buf.as_spec();
            let pb_s = pb_buf.as_spec();

            let out: Vec<$T> = match kind {
                CoordKind::Hybrid => {
                    let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                    let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                    let ps_b = extract_ps_required(py, ps, ncol)?;
                    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
                    detach_scoped(py, || {
                        let coord = VerticalCoord::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        match tc_opt.as_ref() {
                            Some(tc) => column_integral_strided_with_constants::<$T, f64>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, tc,
                            ),
                            None => column_integral_strided::<$T, f64>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
                }
                CoordKind::HalfPressures | CoordKind::FullPressures => {
                    let is_full = matches!(kind, CoordKind::FullPressures);
                    let p_obj = if is_full {
                        p_full.unwrap()
                    } else {
                        p_half.unwrap()
                    };
                    let expected_p = nlev + usize::from(!is_full);
                    let ps_opt = extract_ps_optional(py, ps, ncol)?;
                    let ps_opt_s = ps_opt.as_ref().map(|b| b.as_slice());
                    let p_f32 = is_f32_pressures(p_obj);
                    if p_f32 {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f32>(py, p_obj, "pressure", "float32")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, "pressure",
                        )?;
                        let p_s = pb.as_slice();
                        detach_scoped(py, || {
                            let coord = if is_full {
                                VerticalCoord::FullPressures {
                                    p_full: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            } else {
                                VerticalCoord::HalfPressures {
                                    p_half: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            };
                            match tc_opt.as_ref() {
                                Some(tc) => column_integral_strided_with_constants::<$T, f32>(
                                    val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, tc,
                                ),
                                None => column_integral_strided::<$T, f32>(
                                    val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg,
                                ),
                            }
                        })
                        .map_err(error_to_py)?
                    } else {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f64>(py, p_obj, "pressure", "float64")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, "pressure",
                        )?;
                        let p_s = pb.as_slice();
                        detach_scoped(py, || {
                            let coord = if is_full {
                                VerticalCoord::FullPressures {
                                    p_full: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            } else {
                                VerticalCoord::HalfPressures {
                                    p_half: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            };
                            match tc_opt.as_ref() {
                                Some(tc) => column_integral_strided_with_constants::<$T, f64>(
                                    val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, tc,
                                ),
                                None => column_integral_strided::<$T, f64>(
                                    val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg,
                                ),
                            }
                        })
                        .map_err(error_to_py)?
                    }
                }
            };
            vec_to_collapsed_pyarray(py, out, is_3d, n_outer, n_inner)
        }};
    }

    if val_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
}

/// Fused Total Column Water Vapor `TCWV = (1/g) * integral q dp` [`kg m-2`].
#[pyfunction]
#[pyo3(signature = (
    q,
    *,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_tcwv<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc_opt = extract_constants(py, constants)?;
    let skipna_b = extract_truthy(skipna, false)?;
    let val_f32 = is_f32_values(q);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, q_buf) =
                extract_values_2d_or_3d::<$T>(py, q, "q", $dt_name)?;
            let ncol = n_outer * n_inner;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
            let q_s = q_buf.as_slice();
            let pt_s = pt_buf.as_spec();
            let pb_s = pb_buf.as_spec();

            let out: Vec<$T> = match kind {
                CoordKind::Hybrid => {
                    let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                    let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                    let ps_b = extract_ps_required(py, ps, ncol)?;
                    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
                    detach_scoped(py, || {
                        let coord = VerticalCoord::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_tcwv_strided_with_constants::<$T, f64>(
                                q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b, tc,
                            ),
                            None => diagnose_tcwv_strided::<$T, f64>(
                                q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
                }
                CoordKind::HalfPressures | CoordKind::FullPressures => {
                    let is_full = matches!(kind, CoordKind::FullPressures);
                    let p_obj = if is_full {
                        p_full.unwrap()
                    } else {
                        p_half.unwrap()
                    };
                    let expected_p = nlev + usize::from(!is_full);
                    let ps_opt = extract_ps_optional(py, ps, ncol)?;
                    let ps_opt_s = ps_opt.as_ref().map(|b| b.as_slice());
                    if is_f32_pressures(p_obj) {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f32>(py, p_obj, "pressure", "float32")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, "pressure",
                        )?;
                        let p_s = pb.as_slice();
                        detach_scoped(py, || {
                            let coord = if is_full {
                                VerticalCoord::FullPressures {
                                    p_full: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            } else {
                                VerticalCoord::HalfPressures {
                                    p_half: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            };
                            match tc_opt.as_ref() {
                                Some(tc) => diagnose_tcwv_strided_with_constants::<$T, f32>(
                                    q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b, tc,
                                ),
                                None => diagnose_tcwv_strided::<$T, f32>(
                                    q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                                ),
                            }
                        })
                        .map_err(error_to_py)?
                    } else {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f64>(py, p_obj, "pressure", "float64")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, "pressure",
                        )?;
                        let p_s = pb.as_slice();
                        detach_scoped(py, || {
                            let coord = if is_full {
                                VerticalCoord::FullPressures {
                                    p_full: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            } else {
                                VerticalCoord::HalfPressures {
                                    p_half: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            };
                            match tc_opt.as_ref() {
                                Some(tc) => diagnose_tcwv_strided_with_constants::<$T, f64>(
                                    q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b, tc,
                                ),
                                None => diagnose_tcwv_strided::<$T, f64>(
                                    q_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                                ),
                            }
                        })
                        .map_err(error_to_py)?
                    }
                }
            };
            vec_to_collapsed_pyarray(py, out, is_3d, n_outer, n_inner)
        }};
    }

    if val_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
}

/// Fused single-pass Integrated Vapor Transport `(ivt_u, ivt_v, ivt)` [`kg m-1 s-1`].
#[pyfunction]
#[pyo3(signature = (
    q,
    u,
    v,
    *,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_ivt<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc_opt = extract_constants(py, constants)?;
    let skipna_b = extract_truthy(skipna, false)?;
    let all_f32 = is_f32_values(q) && is_f32_values(u) && is_f32_values(v);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, q_buf) =
                extract_values_2d_or_3d::<$T>(py, q, "q", $dt_name)?;
            let (u3, uo, ul, ui, u_buf) = extract_values_2d_or_3d::<$T>(py, u, "u", $dt_name)?;
            let (v3, vo, vl, vi, v_buf) = extract_values_2d_or_3d::<$T>(py, v, "v", $dt_name)?;
            validate_matching_shape("u", is_3d, n_outer, nlev, n_inner, u3, uo, ul, ui)?;
            validate_matching_shape("v", is_3d, n_outer, nlev, n_inner, v3, vo, vl, vi)?;
            let ncol = n_outer * n_inner;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
            let (q_s, u_s, v_s) = (q_buf.as_slice(), u_buf.as_slice(), v_buf.as_slice());
            let (pt_s, pb_s) = (pt_buf.as_spec(), pb_buf.as_spec());

            let (iu, iv, im) = match kind {
                CoordKind::Hybrid => {
                    let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                    let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                    let ps_b = extract_ps_required(py, ps, ncol)?;
                    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
                    detach_scoped(py, || {
                        let coord = VerticalCoord::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_ivt_strided_with_constants::<$T, f64>(
                                q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                                tc,
                            ),
                            None => diagnose_ivt_strided::<$T, f64>(
                                q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
                }
                CoordKind::HalfPressures | CoordKind::FullPressures => {
                    let is_full = matches!(kind, CoordKind::FullPressures);
                    let p_obj = if is_full {
                        p_full.unwrap()
                    } else {
                        p_half.unwrap()
                    };
                    let expected_p = nlev + usize::from(!is_full);
                    let ps_opt = extract_ps_optional(py, ps, ncol)?;
                    let ps_opt_s = ps_opt.as_ref().map(|b| b.as_slice());
                    if is_f32_pressures(p_obj) {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f32>(py, p_obj, "pressure", "float32")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, "pressure",
                        )?;
                        let p_s = pb.as_slice();
                        detach_scoped(py, || {
                            let coord = if is_full {
                                VerticalCoord::FullPressures {
                                    p_full: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            } else {
                                VerticalCoord::HalfPressures {
                                    p_half: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            };
                            match tc_opt.as_ref() {
                                Some(tc) => diagnose_ivt_strided_with_constants::<$T, f32>(
                                    q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s,
                                    skipna_b, tc,
                                ),
                                None => diagnose_ivt_strided::<$T, f32>(
                                    q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s,
                                    skipna_b,
                                ),
                            }
                        })
                        .map_err(error_to_py)?
                    } else {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f64>(py, p_obj, "pressure", "float64")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, "pressure",
                        )?;
                        let p_s = pb.as_slice();
                        detach_scoped(py, || {
                            let coord = if is_full {
                                VerticalCoord::FullPressures {
                                    p_full: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            } else {
                                VerticalCoord::HalfPressures {
                                    p_half: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            };
                            match tc_opt.as_ref() {
                                Some(tc) => diagnose_ivt_strided_with_constants::<$T, f64>(
                                    q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s,
                                    skipna_b, tc,
                                ),
                                None => diagnose_ivt_strided::<$T, f64>(
                                    q_s, u_s, v_s, n_outer, nlev, n_inner, coord, pt_s, pb_s,
                                    skipna_b,
                                ),
                            }
                        })
                        .map_err(error_to_py)?
                    }
                }
            };
            Ok((
                vec_to_collapsed_pyarray(py, iu, is_3d, n_outer, n_inner)?,
                vec_to_collapsed_pyarray(py, iv, is_3d, n_outer, n_inner)?,
                vec_to_collapsed_pyarray(py, im, is_3d, n_outer, n_inner)?,
            ))
        }};
    }

    if all_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
}

type EnergyPyOutput<'py> = (
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
);

/// Fused single-pass Dry/Moist Static Energy and optional Kinetic Energy column integrals.
#[pyfunction]
#[pyo3(signature = (
    t,
    q=None,
    *,
    phi=None,
    u=None,
    v=None,
    orog=None,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_column_energy<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    phi: Option<&Bound<'py, PyAny>>,
    u: Option<&Bound<'py, PyAny>>,
    v: Option<&Bound<'py, PyAny>>,
    orog: Option<&Bound<'py, PyAny>>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<EnergyPyOutput<'py>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc_opt = extract_constants(py, constants)?;
    let skipna_b = extract_truthy(skipna, false)?;
    if u.is_some() != v.is_some() {
        return Err(PyValueError::new_err(
            "u and v must both be provided together to compute kinetic energy",
        ));
    }
    let all_f32 = is_f32_values(t)
        && q.is_none_or(is_f32_values)
        && phi.is_none_or(is_f32_values)
        && u.is_none_or(is_f32_values)
        && v.is_none_or(is_f32_values);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, t_buf) =
                extract_values_2d_or_3d::<$T>(py, t, "t", $dt_name)?;
            let q_buf = match q {
                Some(qb) => {
                    let (q3, qo, ql, qi, buf) =
                        extract_values_2d_or_3d::<$T>(py, qb, "q", $dt_name)?;
                    validate_matching_shape("q", is_3d, n_outer, nlev, n_inner, q3, qo, ql, qi)?;
                    Some(buf)
                }
                None => None,
            };
            let phi_buf = match phi {
                Some(pb) => {
                    let (p3, po, pl, pi, buf) =
                        extract_values_2d_or_3d::<$T>(py, pb, "phi", $dt_name)?;
                    validate_matching_shape("phi", is_3d, n_outer, nlev, n_inner, p3, po, pl, pi)?;
                    Some(buf)
                }
                None => None,
            };
            let u_buf = match u {
                Some(ub) => {
                    let (u3, uo, ul, ui, buf) =
                        extract_values_2d_or_3d::<$T>(py, ub, "u", $dt_name)?;
                    validate_matching_shape("u", is_3d, n_outer, nlev, n_inner, u3, uo, ul, ui)?;
                    Some(buf)
                }
                None => None,
            };
            let v_buf = match v {
                Some(vb) => {
                    let (v3, vo, vl, vi, buf) =
                        extract_values_2d_or_3d::<$T>(py, vb, "v", $dt_name)?;
                    validate_matching_shape("v", is_3d, n_outer, nlev, n_inner, v3, vo, vl, vi)?;
                    Some(buf)
                }
                None => None,
            };
            let ncol = n_outer * n_inner;
            let orog_buf = extract_bound_arg(py, orog, is_3d, n_outer, n_inner, "orog")?;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
            let t_s = t_buf.as_slice();
            let q_s = q_buf.as_ref().map(|b| b.as_slice());
            let phi_s = phi_buf.as_ref().map(|b| b.as_slice());
            let u_s = u_buf.as_ref().map(|b| b.as_slice());
            let v_s = v_buf.as_ref().map(|b| b.as_slice());
            let (orog_s, pt_s, pb_s) = (orog_buf.as_spec(), pt_buf.as_spec(), pb_buf.as_spec());

            let res = match kind {
                CoordKind::Hybrid => {
                    let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                    let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                    let ps_b = extract_ps_required(py, ps, ncol)?;
                    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
                    detach_scoped(py, || {
                        let coord = VerticalCoord::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        match tc_opt.as_ref() {
                            Some(tc) => diagnose_column_energy_strided_with_constants::<$T, f64>(
                                t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, coord,
                                pt_s, pb_s, skipna_b, tc,
                            ),
                            None => diagnose_column_energy_strided::<$T, f64>(
                                t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner, coord,
                                pt_s, pb_s, skipna_b,
                            ),
                        }
                    })
                    .map_err(error_to_py)?
                }
                CoordKind::HalfPressures | CoordKind::FullPressures => {
                    let is_full = matches!(kind, CoordKind::FullPressures);
                    let p_obj = if is_full {
                        p_full.unwrap()
                    } else {
                        p_half.unwrap()
                    };
                    let expected_p = nlev + usize::from(!is_full);
                    let ps_opt = extract_ps_optional(py, ps, ncol)?;
                    let ps_opt_s = ps_opt.as_ref().map(|b| b.as_slice());
                    if is_f32_pressures(p_obj) {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f32>(py, p_obj, "pressure", "float32")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, "pressure",
                        )?;
                        let p_s = pb.as_slice();
                        detach_scoped(py, || {
                            let coord = if is_full {
                                VerticalCoord::FullPressures {
                                    p_full: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            } else {
                                VerticalCoord::HalfPressures {
                                    p_half: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            };
                            match tc_opt.as_ref() {
                                Some(tc) => {
                                    diagnose_column_energy_strided_with_constants::<$T, f32>(
                                        t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner,
                                        coord, pt_s, pb_s, skipna_b, tc,
                                    )
                                }
                                None => diagnose_column_energy_strided::<$T, f32>(
                                    t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner,
                                    coord, pt_s, pb_s, skipna_b,
                                ),
                            }
                        })
                        .map_err(error_to_py)?
                    } else {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f64>(py, p_obj, "pressure", "float64")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, "pressure",
                        )?;
                        let p_s = pb.as_slice();
                        detach_scoped(py, || {
                            let coord = if is_full {
                                VerticalCoord::FullPressures {
                                    p_full: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            } else {
                                VerticalCoord::HalfPressures {
                                    p_half: p_s,
                                    is_1d,
                                    ps: ps_opt_s,
                                }
                            };
                            match tc_opt.as_ref() {
                                Some(tc) => {
                                    diagnose_column_energy_strided_with_constants::<$T, f64>(
                                        t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner,
                                        coord, pt_s, pb_s, skipna_b, tc,
                                    )
                                }
                                None => diagnose_column_energy_strided::<$T, f64>(
                                    t_s, q_s, phi_s, u_s, v_s, orog_s, n_outer, nlev, n_inner,
                                    coord, pt_s, pb_s, skipna_b,
                                ),
                            }
                        })
                        .map_err(error_to_py)?
                    }
                }
            };
            let dse_py = vec_to_collapsed_pyarray(py, res.dse, is_3d, n_outer, n_inner)?;
            let mse_py = match res.mse {
                Some(v) => Some(vec_to_collapsed_pyarray(py, v, is_3d, n_outer, n_inner)?),
                None => None,
            };
            let ke_py = match res.ke {
                Some(v) => Some(vec_to_collapsed_pyarray(py, v, is_3d, n_outer, n_inner)?),
                None => None,
            };
            Ok((dse_py, mse_py, ke_py))
        }};
    }

    if all_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(column_integral, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_tcwv, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_ivt, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_column_energy, m)?)?;
    Ok(())
}
