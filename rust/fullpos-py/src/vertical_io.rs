//! Shared NumPy / PyO3 marshaling helpers for `circulation` and `column_integral`.

use fullpos_core::FullposFloat;
use fullpos_vertical::{BoundSpec, VerticalCoord};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    Element, IntoPyArray, PyArray0, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) enum Buf1D<'py, T: Element> {
    Borrowed(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf1D<'_, T> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(ro) => ro
                .as_slice()
                .expect("Buf1D::Borrowed is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

pub(crate) enum Buf2Or3D<'py, T: Element> {
    Borrowed2(PyReadonlyArray2<'py, T>),
    Borrowed3(PyReadonlyArray3<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf2Or3D<'_, T> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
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

pub(crate) enum Buf1Or2Or3D<'py, T: Element> {
    Borrowed1(PyReadonlyArray1<'py, T>),
    Borrowed2(PyReadonlyArray2<'py, T>),
    Borrowed3(PyReadonlyArray3<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf1Or2Or3D<'_, T> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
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

pub(crate) enum BoundBuf<'py> {
    None,
    Scalar(f64),
    Borrowed1(PyReadonlyArray1<'py, f64>),
    Borrowed2(PyReadonlyArray2<'py, f64>),
    Owned(Vec<f64>),
}

impl BoundBuf<'_> {
    #[inline]
    pub(crate) fn as_spec(&self) -> BoundSpec<'_> {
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
pub(crate) fn is_f32_values(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray2<f32>>().is_ok() || obj.cast::<PyArray3<f32>>().is_ok()
}

#[inline]
pub(crate) fn is_f32_pressures(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyArray1<f32>>().is_ok()
        || obj.cast::<PyArray2<f32>>().is_ok()
        || obj.cast::<PyArray3<f32>>().is_ok()
}

pub(crate) fn copy_2d_row_major<T: Element + Copy>(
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

pub(crate) fn copy_3d_row_major<T: Element + Copy>(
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

pub(crate) fn extract_1d<'py, T: Element + Copy>(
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

pub(crate) fn extract_values_2d_or_3d<'py, T: Element + Copy>(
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

pub(crate) fn extract_pressures_1_2_3d<'py, T: Element + Copy>(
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

pub(crate) fn extract_bound_arg<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    is_3d: bool,
    n_outer: usize,
    n_inner: usize,
    name: &str,
) -> PyResult<BoundBuf<'py>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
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

pub(crate) fn extract_ps_required<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    ncol: usize,
) -> PyResult<Buf1D<'py, f64>> {
    let ps_obj = obj.filter(|o| !o.is_none()).ok_or_else(|| {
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

pub(crate) fn extract_ps_optional<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    ncol: usize,
) -> PyResult<Option<Buf1D<'py, f64>>> {
    match obj.filter(|o| !o.is_none()) {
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
pub(crate) fn validate_nd_pressure_layout(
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

pub(crate) fn vec_to_vertical_pyarray<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    is_3d: bool,
    n_outer: usize,
    out_nlev: usize,
    n_inner: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if is_3d {
        let arr = Array3::from_shape_vec((n_outer, out_nlev, n_inner), data).map_err(|e| {
            PyValueError::new_err(format!(
                "failed to shape ({n_outer}, {out_nlev}, {n_inner}) array: {e}"
            ))
        })?;
        Ok(arr.into_pyarray(py).into_any())
    } else {
        let arr = Array2::from_shape_vec((n_outer, out_nlev), data).map_err(|e| {
            PyValueError::new_err(format!(
                "failed to shape ({n_outer}, {out_nlev}) array: {e}"
            ))
        })?;
        Ok(arr.into_pyarray(py).into_any())
    }
}

pub(crate) fn vec_to_collapsed_pyarray<'py, T: Element>(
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

pub(crate) enum CoordKind {
    Hybrid,
    HalfPressures,
    FullPressures,
}

pub(crate) fn resolve_coord_kind(
    p_half: Option<&Bound<'_, PyAny>>,
    p_full: Option<&Bound<'_, PyAny>>,
    ak: Option<&Bound<'_, PyAny>>,
    bk: Option<&Bound<'_, PyAny>>,
) -> PyResult<CoordKind> {
    let p_half = p_half.filter(|v| !v.is_none());
    let p_full = p_full.filter(|v| !v.is_none());
    let ak = ak.filter(|v| !v.is_none());
    let bk = bk.filter(|v| !v.is_none());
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
pub(crate) fn validate_matching_shape(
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

pub(crate) enum ExtractedCoord<'py> {
    Hybrid {
        ak: Buf1D<'py, f64>,
        bk: Buf1D<'py, f64>,
        ps: Buf1D<'py, f64>,
    },
    PressuresF32 {
        is_full: bool,
        is_1d: bool,
        p: Buf1Or2Or3D<'py, f32>,
        ps: Option<Buf1D<'py, f64>>,
    },
    PressuresF64 {
        is_full: bool,
        is_1d: bool,
        p: Buf1Or2Or3D<'py, f64>,
        ps: Option<Buf1D<'py, f64>>,
    },
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_vertical_coord<'py>(
    py: Python<'py>,
    kind: &CoordKind,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    is_3d: bool,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    allow_f32_pressure: bool,
    pressure_name_by_kind: bool,
) -> PyResult<ExtractedCoord<'py>> {
    let ncol = n_outer * n_inner;
    match kind {
        CoordKind::Hybrid => Ok(ExtractedCoord::Hybrid {
            ak: extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?,
            bk: extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?,
            ps: extract_ps_required(py, ps, ncol)?,
        }),
        CoordKind::HalfPressures | CoordKind::FullPressures => {
            let is_full = matches!(kind, CoordKind::FullPressures);
            let p_obj = if is_full {
                p_full.unwrap()
            } else {
                p_half.unwrap()
            };
            let pname = if pressure_name_by_kind {
                if is_full {
                    "p_full"
                } else {
                    "p_half"
                }
            } else {
                "pressure"
            };
            let expected_p = nlev + usize::from(!is_full);
            let ps_opt = extract_ps_optional(py, ps, ncol)?;
            if allow_f32_pressure && is_f32_pressures(p_obj) {
                let (pn, po, pl, pi, pb) =
                    extract_pressures_1_2_3d::<f32>(py, p_obj, pname, "float32")?;
                let is_1d = validate_nd_pressure_layout(
                    pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, pname,
                )?;
                Ok(ExtractedCoord::PressuresF32 {
                    is_full,
                    is_1d,
                    p: pb,
                    ps: ps_opt,
                })
            } else {
                let (pn, po, pl, pi, pb) =
                    extract_pressures_1_2_3d::<f64>(py, p_obj, pname, "float64")?;
                let is_1d = validate_nd_pressure_layout(
                    pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, pname,
                )?;
                Ok(ExtractedCoord::PressuresF64 {
                    is_full,
                    is_1d,
                    p: pb,
                    ps: ps_opt,
                })
            }
        }
    }
}

#[inline]
pub(crate) fn build_pressure_coord<'a, P: FullposFloat>(
    is_full: bool,
    p_s: &'a [P],
    is_1d: bool,
    ps_s: Option<&'a [f64]>,
) -> VerticalCoord<'a, P> {
    if is_full {
        VerticalCoord::FullPressures {
            p_full: p_s,
            is_1d,
            ps: ps_s,
        }
    } else {
        VerticalCoord::HalfPressures {
            p_half: p_s,
            is_1d,
            ps: ps_s,
        }
    }
}
