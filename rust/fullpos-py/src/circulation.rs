//! PyO3 bindings for `column_cumsum`, multi-grid `mass_streamfunction`, continuity
//! `vertical_velocity`, and zero-3D `Streaming*Accumulator` classes (`fullpos-vertical`).

use fullpos_horizontal::{global_nabla_cache, FeMesh, NablaGrid};
use fullpos_vertical::{
    column_cumsum_strided_with_constants, mass_streamfunction_hybrid,
    mass_streamfunction_pressure_1d, vertical_velocity_strided, BelowSurfacePolicy, BoundSpec,
    ColumnCumsumConfig, CumsumDirection, LevelLocation, MsfAxis, MsfHorizontalMap,
    StreamingAccumulator, StreamingColumnCumsumState, StreamingMassStreamfunctionState,
    StreamingMemoryEstimate, StreamingVerticalVelocityState, VerticalCoord, VerticalVelocityConfig,
    VerticalVelocityOutput, DEFAULT_EARTH_RADIUS,
};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    Element, IntoPyArray, PyArray0, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::{error_to_py, extract_truthy};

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
    if val.is_none() {
        return Ok(BoundBuf::None);
    }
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

fn extract_ps_optional<'py>(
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

fn parse_direction(raw: &str) -> PyResult<CumsumDirection> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "top_down" | "top-down" | "topdown" | "down" => Ok(CumsumDirection::TopDown),
        "bottom_up" | "bottom-up" | "bottomup" | "up" => Ok(CumsumDirection::BottomUp),
        other => Err(PyValueError::new_err(format!(
            "unsupported direction {other:?}; expected 'top_down' or 'bottom_up'"
        ))),
    }
}

fn parse_level_location(raw: &str) -> PyResult<LevelLocation> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "full" | "full_levels" | "center" | "centers" => Ok(LevelLocation::Full),
        "half" | "half_levels" | "interface" | "interfaces" => Ok(LevelLocation::Half),
        other => Err(PyValueError::new_err(format!(
            "unsupported level_location {other:?}; expected 'full' or 'half'"
        ))),
    }
}

fn parse_msf_axis(raw: &str) -> PyResult<MsfAxis> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "meridional" | "lat" | "latitude" | "hadley" => Ok(MsfAxis::Meridional),
        "zonal" | "lon" | "longitude" | "walker" => Ok(MsfAxis::Zonal),
        other => Err(PyValueError::new_err(format!(
            "unsupported axis {other:?}; expected 'meridional' or 'zonal'"
        ))),
    }
}

fn parse_below_surface(raw: &str) -> PyResult<BelowSurfacePolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mask" | "nan" => Ok(BelowSurfacePolicy::Mask),
        "clamp" | "extrapolate" => Ok(BelowSurfacePolicy::Clamp),
        "zero" => Ok(BelowSurfacePolicy::Zero),
        other => Err(PyValueError::new_err(format!(
            "unsupported below_surface policy {other:?}; expected 'mask', 'clamp', or 'zero'"
        ))),
    }
}

fn parse_vvel_output(raw: &str) -> PyResult<VerticalVelocityOutput> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "omega" => Ok(VerticalVelocityOutput::Omega),
        "w" => Ok(VerticalVelocityOutput::W),
        "sigma_dot" | "sigmadot" | "eta_dot" | "etadot" => Ok(VerticalVelocityOutput::SigmaDot),
        other => Err(PyValueError::new_err(format!(
            "unsupported output {other:?}; expected 'omega', 'w', or 'sigma_dot'"
        ))),
    }
}

fn vec_to_vertical_pyarray<'py, T: Element>(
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

fn mem_est_to_pydict<'py>(
    py: Python<'py>,
    est: StreamingMemoryEstimate,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("state_bytes", est.state_bytes)?;
    d.set_item("per_level_input_bytes", est.per_level_input_bytes)?;
    d.set_item("per_chunk_input_bytes", est.per_chunk_input_bytes)?;
    d.set_item("tile_scratch_bytes", est.tile_scratch_bytes)?;
    d.set_item("peak_bytes", est.peak_bytes)?;
    d.set_item("ncol", est.ncol)?;
    d.set_item("nlev", est.nlev)?;
    d.set_item("chunk_levels", est.chunk_levels)?;
    Ok(d)
}

fn parse_msf_horizontal_map(
    py: Python<'_>,
    spec: &Bound<'_, PyDict>,
    axis: MsfAxis,
    lat_min_deg: f64,
    lat_max_deg: f64,
    n_bins: Option<usize>,
    bin_edges: Option<&Bound<'_, PyAny>>,
    radius: f64,
) -> PyResult<MsfHorizontalMap> {
    let kind_str: String = spec
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("grid_spec requires 'kind'"))?
        .extract()?;
    let bin_edges_buf = match bin_edges.filter(|o| !o.is_none()) {
        Some(obj) => Some(extract_1d::<f64>(py, obj, "bin_edges", "float64")?),
        None => None,
    };
    let bin_edges_s = bin_edges_buf.as_ref().map(|b| b.as_slice());

    match kind_str.trim().to_ascii_lowercase().as_str() {
        "regular_2d" => {
            let lats_obj = spec
                .get_item("lats_deg")?
                .ok_or_else(|| PyValueError::new_err("regular_2d requires 'lats_deg'"))?;
            let lons_obj = spec
                .get_item("lons_deg")?
                .ok_or_else(|| PyValueError::new_err("regular_2d requires 'lons_deg'"))?;
            let lats = extract_1d::<f64>(py, &lats_obj, "lats_deg", "float64")?;
            let lons = extract_1d::<f64>(py, &lons_obj, "lons_deg", "float64")?;
            let lat_bounds = match spec.get_item("lat_bounds_deg")?.filter(|v| !v.is_none()) {
                Some(obj) => Some(extract_1d::<f64>(py, &obj, "lat_bounds_deg", "float64")?),
                None => None,
            };
            MsfHorizontalMap::from_regular_2d(
                lats.as_slice(),
                lons.as_slice(),
                axis,
                lat_min_deg,
                lat_max_deg,
                radius,
                lat_bounds.as_ref().map(|b| b.as_slice()),
            )
            .map_err(error_to_py)
        }
        "reduced_gaussian" => {
            let lats_obj = spec
                .get_item("lats_deg")?
                .ok_or_else(|| PyValueError::new_err("reduced_gaussian requires 'lats_deg'"))?;
            let pl_obj = spec
                .get_item("pl")?
                .ok_or_else(|| PyValueError::new_err("reduced_gaussian requires 'pl'"))?;
            let lats = extract_1d::<f64>(py, &lats_obj, "lats_deg", "float64")?;
            let pl_i64 = extract_1d::<i64>(py, &pl_obj, "pl", "int64")?;
            let mut pl = Vec::with_capacity(pl_i64.as_slice().len());
            for (r, &v) in pl_i64.as_slice().iter().enumerate() {
                if v <= 0 {
                    return Err(PyValueError::new_err(format!("pl[{r}] must be positive")));
                }
                pl.push(v as usize);
            }
            let lat_bounds = match spec.get_item("lat_bounds_deg")?.filter(|v| !v.is_none()) {
                Some(obj) => Some(extract_1d::<f64>(py, &obj, "lat_bounds_deg", "float64")?),
                None => None,
            };
            MsfHorizontalMap::from_reduced_gaussian(
                lats.as_slice(),
                &pl,
                axis,
                lat_min_deg,
                lat_max_deg,
                bin_edges_s,
                n_bins,
                radius,
                lat_bounds.as_ref().map(|b| b.as_slice()),
            )
            .map_err(error_to_py)
        }
        "area_binned" => {
            let lats_obj = spec
                .get_item("lats_deg")?
                .ok_or_else(|| PyValueError::new_err("area_binned requires 'lats_deg'"))?;
            let lons_obj = spec
                .get_item("lons_deg")?
                .ok_or_else(|| PyValueError::new_err("area_binned requires 'lons_deg'"))?;
            let areas_obj = spec
                .get_item("cell_areas_sr")?
                .ok_or_else(|| PyValueError::new_err("area_binned requires 'cell_areas_sr'"))?;
            let is_global = match spec.get_item("is_global")?.filter(|v| !v.is_none()) {
                Some(v) => v.is_truthy()?,
                None => true,
            };
            let lats = extract_1d::<f64>(py, &lats_obj, "lats_deg", "float64")?;
            let lons = extract_1d::<f64>(py, &lons_obj, "lons_deg", "float64")?;
            let areas = extract_1d::<f64>(py, &areas_obj, "cell_areas_sr", "float64")?;
            MsfHorizontalMap::from_area_binned(
                lats.as_slice(),
                lons.as_slice(),
                areas.as_slice(),
                axis,
                bin_edges_s,
                n_bins,
                lat_min_deg,
                lat_max_deg,
                is_global,
                radius,
            )
            .map_err(error_to_py)
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported grid_spec kind {other:?}"
        ))),
    }
}

/// Cumulative pressure-weighted vertical column integral (`column_cumsum`).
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
    direction="top_down",
    level_location="full",
    divide_by_g=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn column_cumsum<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    direction: &str,
    level_location: &str,
    divide_by_g: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let dir = parse_direction(direction)?;
    let loc = parse_level_location(level_location)?;
    let cfg = ColumnCumsumConfig {
        direction: dir,
        level_location: loc,
        divide_by_g: extract_truthy(divide_by_g, true)?,
        skipna: extract_truthy(skipna, false)?,
    };
    let val_f32 = is_f32_values(values);

    macro_rules! run_typed {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, val_buf) =
                extract_values_2d_or_3d::<$T>(py, values, "values", $dt_name)?;
            let ncol = n_outer * n_inner;
            let out_nlev = match loc {
                LevelLocation::Full => nlev,
                LevelLocation::Half => nlev + 1,
            };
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
                    py.detach(|| {
                        let coord = VerticalCoord::<f64>::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        column_cumsum_strided_with_constants::<$T, f64>(
                            val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, &tc,
                        )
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
                    let pname = if is_full { "p_full" } else { "p_half" };
                    let expected_p_nlev = nlev + usize::from(!is_full);
                    let ps_opt = extract_ps_optional(py, ps, ncol)?;
                    let ps_s = ps_opt.as_ref().map(Buf1D::as_slice);
                    if is_f32_pressures(p_obj) {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f32>(py, p_obj, pname, "float32")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn,
                            po,
                            pl,
                            pi,
                            is_3d,
                            n_outer,
                            n_inner,
                            expected_p_nlev,
                            pname,
                        )?;
                        let p_s = pb.as_slice();
                        py.detach(|| {
                            let coord = if is_full {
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
                            };
                            column_cumsum_strided_with_constants::<$T, f32>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, &tc,
                            )
                        })
                        .map_err(error_to_py)?
                    } else {
                        let (pn, po, pl, pi, pb) =
                            extract_pressures_1_2_3d::<f64>(py, p_obj, pname, "float64")?;
                        let is_1d = validate_nd_pressure_layout(
                            pn,
                            po,
                            pl,
                            pi,
                            is_3d,
                            n_outer,
                            n_inner,
                            expected_p_nlev,
                            pname,
                        )?;
                        let p_s = pb.as_slice();
                        py.detach(|| {
                            let coord = if is_full {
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
                            };
                            column_cumsum_strided_with_constants::<$T, f64>(
                                val_s, n_outer, nlev, n_inner, coord, pt_s, pb_s, cfg, &tc,
                            )
                        })
                        .map_err(error_to_py)?
                    }
                }
            };
            vec_to_vertical_pyarray(py, out, is_3d, n_outer, out_nlev, n_inner)
        }};
    }

    if val_f32 {
        run_typed!(f32, "float32")
    } else {
        run_typed!(f64, "float64")
    }
}

/// Multi-grid overturning mass streamfunction (`mass_streamfunction_native`).
#[pyfunction]
#[pyo3(signature = (
    wind,
    *,
    grid_spec,
    ak=None,
    bk=None,
    p_half=None,
    p_full=None,
    ps=None,
    target_pressures=None,
    axis="meridional",
    lat_min=-5.0,
    lat_max=5.0,
    n_bins=None,
    bin_edges=None,
    radius=DEFAULT_EARTH_RADIUS,
    below_surface="mask",
    skipna=None,
    barotropic_wind=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn mass_streamfunction_native<'py>(
    py: Python<'py>,
    wind: &Bound<'py, PyAny>,
    grid_spec: &Bound<'py, PyDict>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    target_pressures: Option<&Bound<'py, PyAny>>,
    axis: &str,
    lat_min: f64,
    lat_max: f64,
    n_bins: Option<usize>,
    bin_edges: Option<&Bound<'py, PyAny>>,
    radius: f64,
    below_surface: &str,
    skipna: Option<&Bound<'py, PyAny>>,
    barotropic_wind: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let msf_axis = parse_msf_axis(axis)?;
    let bs_policy = parse_below_surface(below_surface)?;
    let skipna_b = extract_truthy(skipna, false)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let hmap = parse_msf_horizontal_map(
        py, grid_spec, msf_axis, lat_min, lat_max, n_bins, bin_edges, radius,
    )?;

    let targets_buf = match target_pressures.filter(|v| !v.is_none()) {
        Some(obj) => Some(extract_1d::<f64>(py, obj, "target_pressures", "float64")?),
        None => None,
    };

    let wind_f32 = is_f32_values(wind);
    let (is_3d, n_outer, nlev, n_inner) = {
        let untyped = wind.cast::<PyUntypedArray>().ok();
        if let Some(u) = untyped {
            let s = u.shape();
            match s.len() {
                2 => (false, 1_usize, s[0], s[1]),
                3 => (true, s[0], s[1], s[2]),
                _ => {
                    return Err(PyValueError::new_err(
                        "wind must be 2D (nlev, npoints) or 3D (n_outer, nlev, npoints)",
                    ))
                }
            }
        } else {
            return Err(PyValueError::new_err(
                "wind must be a 2D (nlev, npoints) or 3D (n_outer, nlev, npoints) array",
            ));
        }
    };
    if n_inner != hmap.npoints() {
        return Err(PyValueError::new_err(format!(
            "wind horizontal size {n_inner} does not match grid npoints {}",
            hmap.npoints()
        )));
    }
    let total_cols = n_outer * n_inner;
    let ps_opt = extract_ps_optional(py, ps, total_cols)?;
    let bw_opt = match barotropic_wind.filter(|v| !v.is_none()) {
        Some(obj) => {
            let b = extract_1d::<f64>(py, obj, "barotropic_wind", "float64")?;
            if b.as_slice().len() != total_cols {
                return Err(PyValueError::new_err(format!(
                    "barotropic_wind length {} does not match {total_cols}",
                    b.as_slice().len()
                )));
            }
            Some(b)
        }
        None => None,
    };

    let n_axis = hmap.n_axis();
    let axis_coords = hmap.axis_coords_deg().to_vec();

    macro_rules! run_msf {
        ($T:ty, $dt_name:expr) => {{
            let (_, _, _, _, w_buf) = extract_values_2d_or_3d::<$T>(py, wind, "wind", $dt_name)?;
            let w_s = w_buf.as_slice();
            let ps_s = ps_opt.as_ref().map(Buf1D::as_slice);
            let bw_s = bw_opt.as_ref().map(Buf1D::as_slice);
            let out_nlev;
            let out_vec: Vec<f64> = match kind {
                CoordKind::Hybrid => {
                    let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                    let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                    let ps_req = ps_s.ok_or_else(|| {
                        PyValueError::new_err(
                            "surface_pressure (ps) is required for hybrid coordinates",
                        )
                    })?;
                    let targets = targets_buf.as_ref().ok_or_else(|| {
                        PyValueError::new_err(
                            "target_pressures is required for hybrid mass_streamfunction",
                        )
                    })?;
                    out_nlev = targets.as_slice().len();
                    let ak_s = ak_b.as_slice();
                    let bk_s = bk_b.as_slice();
                    let tgt_s = targets.as_slice();
                    py.detach(|| {
                        mass_streamfunction_hybrid::<$T>(
                            w_s, n_outer, nlev, &hmap, ak_s, bk_s, ps_req, tgt_s, bs_policy,
                            skipna_b, bw_s, &tc,
                        )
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
                    let p_b = extract_1d::<f64>(py, p_obj, "pressure", "float64")?;
                    let p_s = p_b.as_slice();
                    let tgt_s = targets_buf.as_ref().map(Buf1D::as_slice);
                    out_nlev = tgt_s.map_or(nlev, |t| t.len());
                    py.detach(|| {
                        mass_streamfunction_pressure_1d::<$T, f64>(
                            w_s, n_outer, nlev, &hmap, p_s, is_full, ps_s, tgt_s, bs_policy,
                            skipna_b, bw_s, &tc,
                        )
                    })
                    .map_err(error_to_py)?
                }
            };
            let psi_arr = if is_3d {
                vec_to_vertical_pyarray(py, out_vec, true, n_outer, out_nlev, n_axis)?
            } else {
                vec_to_vertical_pyarray(py, out_vec, false, out_nlev, n_axis, 1)?
            };
            let ax_arr = PyArray1::from_vec(py, axis_coords).into_any();
            PyTuple::new(py, [psi_arr, ax_arr])
        }};
    }

    if wind_f32 {
        run_msf!(f32, "float32")
    } else {
        run_msf!(f64, "float64")
    }
}

/// Continuity-based vertical velocity (`omega`, `w`, or `sigma_dot`) built atop `column_cumsum`.
#[pyfunction]
#[pyo3(signature = (
    div,
    *,
    u_grad_lnps=None,
    dlnps_dt=None,
    temperature=None,
    specific_humidity=None,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    output="omega",
    level_location="full",
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn vertical_velocity_continuity<'py>(
    py: Python<'py>,
    div: &Bound<'py, PyAny>,
    u_grad_lnps: Option<&Bound<'py, PyAny>>,
    dlnps_dt: Option<&Bound<'py, PyAny>>,
    temperature: Option<&Bound<'py, PyAny>>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    output: &str,
    level_location: &str,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let out_kind = parse_vvel_output(output)?;
    let loc = parse_level_location(level_location)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let cfg = VerticalVelocityConfig {
        output: out_kind,
        level_location: loc,
        skipna: extract_truthy(skipna, false)?,
    };
    let div_f32 = is_f32_values(div);

    macro_rules! run_vvel {
        ($T:ty, $dt_name:expr) => {{
            let (is_3d, n_outer, nlev, n_inner, div_buf) =
                extract_values_2d_or_3d::<$T>(py, div, "div", $dt_name)?;
            let ncol = n_outer * n_inner;
            let out_nlev = match loc {
                LevelLocation::Full => nlev,
                LevelLocation::Half => nlev + 1,
            };
            let ug_buf = match u_grad_lnps.filter(|v| !v.is_none()) {
                Some(obj) => {
                    Some(extract_values_2d_or_3d::<$T>(py, obj, "u_grad_lnps", $dt_name)?.4)
                }
                None => None,
            };
            let dt_buf = match dlnps_dt.filter(|v| !v.is_none()) {
                Some(obj) => Some(extract_1d::<f64>(py, obj, "dlnps_dt", "float64")?),
                None => None,
            };
            let t_buf = match temperature.filter(|v| !v.is_none()) {
                Some(obj) => {
                    Some(extract_values_2d_or_3d::<$T>(py, obj, "temperature", $dt_name)?.4)
                }
                None => None,
            };
            let q_buf = match specific_humidity.filter(|v| !v.is_none()) {
                Some(obj) => {
                    Some(extract_values_2d_or_3d::<$T>(py, obj, "specific_humidity", $dt_name)?.4)
                }
                None => None,
            };
            let div_s = div_buf.as_slice();
            let ug_s = ug_buf.as_ref().map(Buf2Or3D::as_slice);
            let dt_s = dt_buf.as_ref().map(Buf1D::as_slice);
            let t_s = t_buf.as_ref().map(Buf2Or3D::as_slice);
            let q_s = q_buf.as_ref().map(Buf2Or3D::as_slice);

            let out: Vec<$T> = match kind {
                CoordKind::Hybrid => {
                    let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                    let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                    let ps_b = extract_ps_required(py, ps, ncol)?;
                    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
                    py.detach(|| {
                        let coord = VerticalCoord::<f64>::Hybrid {
                            ak: ak_s,
                            bk: bk_s,
                            ps: ps_s,
                        };
                        vertical_velocity_strided::<$T, f64>(
                            div_s, ug_s, dt_s, t_s, q_s, n_outer, nlev, n_inner, coord, cfg, &tc,
                        )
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
                    let pname = if is_full { "p_full" } else { "p_half" };
                    let expected_p_nlev = nlev + usize::from(!is_full);
                    let ps_opt = extract_ps_optional(py, ps, ncol)?;
                    let ps_s = ps_opt.as_ref().map(Buf1D::as_slice);
                    let (pn, po, pl, pi, pb) =
                        extract_pressures_1_2_3d::<f64>(py, p_obj, pname, "float64")?;
                    let is_1d = validate_nd_pressure_layout(
                        pn,
                        po,
                        pl,
                        pi,
                        is_3d,
                        n_outer,
                        n_inner,
                        expected_p_nlev,
                        pname,
                    )?;
                    let p_s = pb.as_slice();
                    py.detach(|| {
                        let coord = if is_full {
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
                        };
                        vertical_velocity_strided::<$T, f64>(
                            div_s, ug_s, dt_s, t_s, q_s, n_outer, nlev, n_inner, coord, cfg, &tc,
                        )
                    })
                    .map_err(error_to_py)?
                }
            };
            vec_to_vertical_pyarray(py, out, is_3d, n_outer, out_nlev, n_inner)
        }};
    }

    if div_f32 {
        run_vvel!(f32, "float32")
    } else {
        run_vvel!(f64, "float64")
    }
}

/// Zero-3D cross-chunk cumulative vertical integration accumulator.
#[pyclass(name = "StreamingColumnCumsumAccumulator")]
pub struct PyStreamingColumnCumsumAccumulator {
    inner: StreamingColumnCumsumState,
    is_3d: bool,
    is_f32: bool,
}

#[pymethods]
impl PyStreamingColumnCumsumAccumulator {
    #[new]
    #[pyo3(signature = (
        n_outer,
        nlev,
        n_inner=1,
        *,
        p_half=None,
        p_full=None,
        ak=None,
        bk=None,
        ps=None,
        p_top=None,
        p_bottom=None,
        direction="top_down",
        level_location="full",
        divide_by_g=true,
        skipna=false,
        dtype="float64",
        is_3d=true,
        constants=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        p_half: Option<&Bound<'_, PyAny>>,
        p_full: Option<&Bound<'_, PyAny>>,
        ak: Option<&Bound<'_, PyAny>>,
        bk: Option<&Bound<'_, PyAny>>,
        ps: Option<&Bound<'_, PyAny>>,
        p_top: Option<&Bound<'_, PyAny>>,
        p_bottom: Option<&Bound<'_, PyAny>>,
        direction: &str,
        level_location: &str,
        divide_by_g: bool,
        skipna: bool,
        dtype: &str,
        is_3d: bool,
        constants: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
        let dir = parse_direction(direction)?;
        let loc = parse_level_location(level_location)?;
        let cfg = ColumnCumsumConfig {
            direction: dir,
            level_location: loc,
            divide_by_g,
            skipna,
        };
        let tc = extract_constants(py, constants)?.unwrap_or_default();
        let is_f32 = match dtype.trim().to_ascii_lowercase().as_str() {
            "float32" | "f32" => true,
            "float64" | "f64" => false,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported dtype {other:?}; expected 'float32' or 'float64'"
                )))
            }
        };
        let ncol = n_outer * n_inner;
        let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
        let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;

        let state = match kind {
            CoordKind::Hybrid => {
                let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                let ps_b = extract_ps_required(py, ps, ncol)?;
                StreamingColumnCumsumState::new_hybrid(
                    n_outer,
                    nlev,
                    n_inner,
                    ak_b.as_slice(),
                    bk_b.as_slice(),
                    ps_b.as_slice(),
                    pt_buf.as_spec(),
                    pb_buf.as_spec(),
                    cfg,
                    tc,
                )
                .map_err(error_to_py)?
            }
            CoordKind::HalfPressures | CoordKind::FullPressures => {
                let is_full = matches!(kind, CoordKind::FullPressures);
                let p_obj = if is_full {
                    p_full.unwrap()
                } else {
                    p_half.unwrap()
                };
                let p_b = extract_1d::<f64>(py, p_obj, "pressure", "float64")?;
                let ps_opt = extract_ps_optional(py, ps, ncol)?;
                StreamingColumnCumsumState::new_pressure_1d(
                    n_outer,
                    nlev,
                    n_inner,
                    p_b.as_slice(),
                    is_full,
                    ps_opt.as_ref().map(Buf1D::as_slice),
                    pt_buf.as_spec(),
                    pb_buf.as_spec(),
                    cfg,
                    tc,
                )
                .map_err(error_to_py)?
            }
        }
        .with_input_is_f32(is_f32);

        Ok(Self {
            inner: state,
            is_3d,
            is_f32,
        })
    }

    #[pyo3(signature = (chunk_levels=1))]
    fn estimate_memory_bytes<'py>(
        &self,
        py: Python<'py>,
        chunk_levels: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let est = self
            .inner
            .estimate_memory_bytes(chunk_levels)
            .map_err(error_to_py)?;
        mem_est_to_pydict(py, est)
    }

    #[pyo3(signature = (chunk, *, k_start=None, k_stop=None))]
    fn update<'py>(
        &mut self,
        py: Python<'py>,
        chunk: &Bound<'py, PyAny>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.is_f32 {
            let (in_3d, n_outer, chunk_levels, n_inner, buf) =
                extract_values_2d_or_3d::<f32>(py, chunk, "chunk", "float32")?;
            if in_3d != self.is_3d
                || n_outer != self.inner.n_outer()
                || n_inner != self.inner.n_inner()
            {
                return Err(PyValueError::new_err(format!(
                    "chunk shape ({n_outer}, {chunk_levels}, {n_inner}) does not match accumulator ({}, ..., {})",
                    self.inner.n_outer(),
                    self.inner.n_inner()
                )));
            }
            let s = buf.as_slice();
            let out = py
                .detach(|| {
                    self.inner
                        .update_chunk::<f32>(s, chunk_levels, k_start, k_stop)
                })
                .map_err(error_to_py)?;
            let out_nlev = out.len() / self.inner.ncol().max(1);
            vec_to_vertical_pyarray(py, out, self.is_3d, n_outer, out_nlev, n_inner)
        } else {
            let (in_3d, n_outer, chunk_levels, n_inner, buf) =
                extract_values_2d_or_3d::<f64>(py, chunk, "chunk", "float64")?;
            if in_3d != self.is_3d
                || n_outer != self.inner.n_outer()
                || n_inner != self.inner.n_inner()
            {
                return Err(PyValueError::new_err(format!(
                    "chunk shape ({n_outer}, {chunk_levels}, {n_inner}) does not match accumulator ({}, ..., {})",
                    self.inner.n_outer(),
                    self.inner.n_inner()
                )));
            }
            let s = buf.as_slice();
            let out = py
                .detach(|| {
                    self.inner
                        .update_chunk::<f64>(s, chunk_levels, k_start, k_stop)
                })
                .map_err(error_to_py)?;
            let out_nlev = out.len() / self.inner.ncol().max(1);
            vec_to_vertical_pyarray(py, out, self.is_3d, n_outer, out_nlev, n_inner)
        }
    }

    #[pyo3(signature = (consume=false))]
    fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyAny>> {
        if self.is_f32 {
            let out = self
                .inner
                .finalize_with_consume::<f32>(consume)
                .map_err(error_to_py)?;
            vec_to_collapsed_pyarray(
                py,
                out,
                self.is_3d,
                self.inner.n_outer(),
                self.inner.n_inner(),
            )
        } else {
            let out = self
                .inner
                .finalize_f64_with_consume(consume)
                .map_err(error_to_py)?;
            vec_to_collapsed_pyarray(
                py,
                out,
                self.is_3d,
                self.inner.n_outer(),
                self.inner.n_inner(),
            )
        }
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[getter]
    fn steps_done(&self) -> usize {
        self.inner.steps_done()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }
}

/// Zero-3D cross-chunk multi-grid overturning mass streamfunction accumulator.
#[pyclass(name = "StreamingMassStreamfunctionAccumulator")]
pub struct PyStreamingMassStreamfunctionAccumulator {
    inner: StreamingMassStreamfunctionState,
    is_3d: bool,
    n_outer: usize,
}

#[pymethods]
impl PyStreamingMassStreamfunctionAccumulator {
    #[new]
    #[pyo3(signature = (
        n_outer,
        nlev,
        grid_spec,
        target_pressures,
        *,
        ak=None,
        bk=None,
        p_half=None,
        p_full=None,
        ps=None,
        axis="meridional",
        lat_min=-5.0,
        lat_max=5.0,
        n_bins=None,
        bin_edges=None,
        radius=DEFAULT_EARTH_RADIUS,
        direction="top_down",
        below_surface="mask",
        skipna=false,
        dtype="float64",
        is_3d=true,
        constants=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n_outer: usize,
        nlev: usize,
        grid_spec: &Bound<'_, PyDict>,
        target_pressures: &Bound<'_, PyAny>,
        ak: Option<&Bound<'_, PyAny>>,
        bk: Option<&Bound<'_, PyAny>>,
        p_half: Option<&Bound<'_, PyAny>>,
        p_full: Option<&Bound<'_, PyAny>>,
        ps: Option<&Bound<'_, PyAny>>,
        axis: &str,
        lat_min: f64,
        lat_max: f64,
        n_bins: Option<usize>,
        bin_edges: Option<&Bound<'_, PyAny>>,
        radius: f64,
        direction: &str,
        below_surface: &str,
        skipna: bool,
        dtype: &str,
        is_3d: bool,
        constants: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
        let msf_axis = parse_msf_axis(axis)?;
        let dir = parse_direction(direction)?;
        let bs_policy = parse_below_surface(below_surface)?;
        let tc = extract_constants(py, constants)?.unwrap_or_default();
        let is_f32 = match dtype.trim().to_ascii_lowercase().as_str() {
            "float32" | "f32" => true,
            "float64" | "f64" => false,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported dtype {other:?}; expected 'float32' or 'float64'"
                )))
            }
        };
        let hmap = parse_msf_horizontal_map(
            py, grid_spec, msf_axis, lat_min, lat_max, n_bins, bin_edges, radius,
        )?;
        let targets_b = extract_1d::<f64>(py, target_pressures, "target_pressures", "float64")?;
        let total_cols = n_outer * hmap.npoints();

        let state = match kind {
            CoordKind::Hybrid => {
                let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                let ps_b = extract_ps_required(py, ps, total_cols)?;
                StreamingMassStreamfunctionState::new_hybrid(
                    n_outer,
                    nlev,
                    hmap,
                    ak_b.as_slice(),
                    bk_b.as_slice(),
                    ps_b.as_slice(),
                    targets_b.as_slice(),
                    dir,
                    bs_policy,
                    skipna,
                    tc,
                )
                .map_err(error_to_py)?
            }
            CoordKind::HalfPressures | CoordKind::FullPressures => {
                let is_full = matches!(kind, CoordKind::FullPressures);
                let p_obj = if is_full {
                    p_full.unwrap()
                } else {
                    p_half.unwrap()
                };
                let p_b = extract_1d::<f64>(py, p_obj, "pressure", "float64")?;
                let ps_opt = extract_ps_optional(py, ps, total_cols)?;
                StreamingMassStreamfunctionState::new_pressure_1d(
                    n_outer,
                    nlev,
                    hmap,
                    p_b.as_slice(),
                    is_full,
                    ps_opt.as_ref().map(Buf1D::as_slice),
                    targets_b.as_slice(),
                    dir,
                    bs_policy,
                    skipna,
                    tc,
                )
                .map_err(error_to_py)?
            }
        }
        .with_input_is_f32(is_f32);

        Ok(Self {
            inner: state,
            is_3d,
            n_outer,
        })
    }

    #[pyo3(signature = (chunk_levels=1))]
    fn estimate_memory_bytes<'py>(
        &self,
        py: Python<'py>,
        chunk_levels: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let est = self
            .inner
            .estimate_memory_bytes(chunk_levels)
            .map_err(error_to_py)?;
        mem_est_to_pydict(py, est)
    }

    #[pyo3(signature = (wind_chunk, *, k_start=None, k_stop=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        wind_chunk: &Bound<'_, PyAny>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<()> {
        let f32_in = is_f32_values(wind_chunk);
        if f32_in {
            let (in_3d, n_outer, chunk_levels, n_inner, buf) =
                extract_values_2d_or_3d::<f32>(py, wind_chunk, "wind_chunk", "float32")?;
            let eff_outer = if in_3d { n_outer } else { 1 };
            let eff_lev = if in_3d { chunk_levels } else { n_outer };
            let eff_npts = if in_3d { n_inner } else { chunk_levels };
            let _ = (eff_outer, eff_lev, eff_npts);
            let (eo, el) = if in_3d {
                (n_outer, chunk_levels)
            } else {
                (1, n_outer)
            };
            if eo != self.n_outer {
                return Err(PyValueError::new_err(format!(
                    "wind_chunk outer size {eo} does not match {}",
                    self.n_outer
                )));
            }
            let s = buf.as_slice();
            py.detach(|| self.inner.update_chunk::<f32>(s, el, k_start, k_stop))
                .map_err(error_to_py)
        } else {
            let (in_3d, n_outer, chunk_levels, _n_inner, buf) =
                extract_values_2d_or_3d::<f64>(py, wind_chunk, "wind_chunk", "float64")?;
            let (eo, el) = if in_3d {
                (n_outer, chunk_levels)
            } else {
                (1, n_outer)
            };
            if eo != self.n_outer {
                return Err(PyValueError::new_err(format!(
                    "wind_chunk outer size {eo} does not match {}",
                    self.n_outer
                )));
            }
            let s = buf.as_slice();
            py.detach(|| self.inner.update_chunk::<f64>(s, el, k_start, k_stop))
                .map_err(error_to_py)
        }
    }

    #[pyo3(signature = (consume=false, *, barotropic_wind=None))]
    fn finalize<'py>(
        &mut self,
        py: Python<'py>,
        consume: bool,
        barotropic_wind: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let bw_opt = match barotropic_wind.filter(|v| !v.is_none()) {
            Some(obj) => Some(extract_1d::<f64>(py, obj, "barotropic_wind", "float64")?),
            None => None,
        };
        let bw_s = bw_opt.as_ref().map(Buf1D::as_slice);
        let out_vec = py
            .detach(|| self.inner.finalize_with_barotropic_consume(bw_s, consume))
            .map_err(error_to_py)?;
        let psi_arr = if self.is_3d {
            vec_to_vertical_pyarray(
                py,
                out_vec,
                true,
                self.n_outer,
                self.inner.n_plev(),
                self.inner.n_axis(),
            )?
        } else {
            vec_to_vertical_pyarray(
                py,
                out_vec,
                false,
                self.inner.n_plev(),
                self.inner.n_axis(),
                1,
            )?
        };
        let ax_arr = PyArray1::from_vec(py, self.inner.axis_coords_deg().to_vec()).into_any();
        PyTuple::new(py, [psi_arr, ax_arr])
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[getter]
    fn axis_coords_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.axis_coords_deg().to_vec())
    }
}

/// Zero-3D cross-chunk continuity vertical velocity accumulator.
#[pyclass(name = "StreamingVerticalVelocityAccumulator")]
pub struct PyStreamingVerticalVelocityAccumulator {
    inner: StreamingVerticalVelocityState,
    is_3d: bool,
    is_f32: bool,
}

#[pymethods]
impl PyStreamingVerticalVelocityAccumulator {
    #[new]
    #[pyo3(signature = (
        n_outer,
        nlev,
        n_inner=1,
        *,
        p_half=None,
        p_full=None,
        ak=None,
        bk=None,
        ps=None,
        dlnps_dt=None,
        output="omega",
        level_location="full",
        skipna=false,
        dtype="float64",
        is_3d=true,
        constants=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        p_half: Option<&Bound<'_, PyAny>>,
        p_full: Option<&Bound<'_, PyAny>>,
        ak: Option<&Bound<'_, PyAny>>,
        bk: Option<&Bound<'_, PyAny>>,
        ps: Option<&Bound<'_, PyAny>>,
        dlnps_dt: Option<&Bound<'_, PyAny>>,
        output: &str,
        level_location: &str,
        skipna: bool,
        dtype: &str,
        is_3d: bool,
        constants: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
        let out_kind = parse_vvel_output(output)?;
        let loc = parse_level_location(level_location)?;
        let cfg = VerticalVelocityConfig {
            output: out_kind,
            level_location: loc,
            skipna,
        };
        let tc = extract_constants(py, constants)?.unwrap_or_default();
        let is_f32 = match dtype.trim().to_ascii_lowercase().as_str() {
            "float32" | "f32" => true,
            "float64" | "f64" => false,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported dtype {other:?}; expected 'float32' or 'float64'"
                )))
            }
        };
        let ncol = n_outer * n_inner;
        let dt_opt = match dlnps_dt.filter(|v| !v.is_none()) {
            Some(obj) => Some(extract_1d::<f64>(py, obj, "dlnps_dt", "float64")?),
            None => None,
        };

        let state = match kind {
            CoordKind::Hybrid => {
                let ak_b = extract_1d::<f64>(py, ak.unwrap(), "ak", "float64")?;
                let bk_b = extract_1d::<f64>(py, bk.unwrap(), "bk", "float64")?;
                let ps_b = extract_ps_required(py, ps, ncol)?;
                StreamingVerticalVelocityState::new_hybrid(
                    n_outer,
                    nlev,
                    n_inner,
                    ak_b.as_slice(),
                    bk_b.as_slice(),
                    ps_b.as_slice(),
                    dt_opt.as_ref().map(Buf1D::as_slice),
                    cfg,
                    tc,
                )
                .map_err(error_to_py)?
            }
            CoordKind::HalfPressures | CoordKind::FullPressures => {
                let is_full = matches!(kind, CoordKind::FullPressures);
                let p_obj = if is_full {
                    p_full.unwrap()
                } else {
                    p_half.unwrap()
                };
                let p_b = extract_1d::<f64>(py, p_obj, "pressure", "float64")?;
                let ps_opt = extract_ps_optional(py, ps, ncol)?;
                StreamingVerticalVelocityState::new_pressure_1d(
                    n_outer,
                    nlev,
                    n_inner,
                    p_b.as_slice(),
                    is_full,
                    ps_opt.as_ref().map(Buf1D::as_slice),
                    cfg,
                    tc,
                )
                .map_err(error_to_py)?
            }
        }
        .with_input_is_f32(is_f32);

        Ok(Self {
            inner: state,
            is_3d,
            is_f32,
        })
    }

    #[pyo3(signature = (chunk_levels=1))]
    fn estimate_memory_bytes<'py>(
        &self,
        py: Python<'py>,
        chunk_levels: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let est = self
            .inner
            .estimate_memory_bytes(chunk_levels)
            .map_err(error_to_py)?;
        mem_est_to_pydict(py, est)
    }

    #[pyo3(signature = (
        div_chunk,
        *,
        u_grad_lnps_chunk=None,
        temperature_chunk=None,
        specific_humidity_chunk=None,
        k_start=None,
        k_stop=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn update<'py>(
        &mut self,
        py: Python<'py>,
        div_chunk: &Bound<'py, PyAny>,
        u_grad_lnps_chunk: Option<&Bound<'py, PyAny>>,
        temperature_chunk: Option<&Bound<'py, PyAny>>,
        specific_humidity_chunk: Option<&Bound<'py, PyAny>>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.is_f32 {
            let (in_3d, n_outer, chunk_levels, n_inner, div_buf) =
                extract_values_2d_or_3d::<f32>(py, div_chunk, "div_chunk", "float32")?;
            if in_3d != self.is_3d
                || n_outer != self.inner.n_outer()
                || n_inner != self.inner.n_inner()
            {
                return Err(PyValueError::new_err(
                    "div_chunk shape does not match StreamingVerticalVelocityAccumulator",
                ));
            }
            let ug_buf = match u_grad_lnps_chunk.filter(|v| !v.is_none()) {
                Some(o) => {
                    Some(extract_values_2d_or_3d::<f32>(py, o, "u_grad_lnps_chunk", "float32")?.4)
                }
                None => None,
            };
            let t_buf = match temperature_chunk.filter(|v| !v.is_none()) {
                Some(o) => {
                    Some(extract_values_2d_or_3d::<f32>(py, o, "temperature_chunk", "float32")?.4)
                }
                None => None,
            };
            let q_buf = match specific_humidity_chunk.filter(|v| !v.is_none()) {
                Some(o) => Some(
                    extract_values_2d_or_3d::<f32>(py, o, "specific_humidity_chunk", "float32")?.4,
                ),
                None => None,
            };
            let div_s = div_buf.as_slice();
            let ug_s = ug_buf.as_ref().map(Buf2Or3D::as_slice);
            let t_s = t_buf.as_ref().map(Buf2Or3D::as_slice);
            let q_s = q_buf.as_ref().map(Buf2Or3D::as_slice);
            let out = py
                .detach(|| {
                    self.inner.update_chunk::<f32>(
                        div_s,
                        ug_s,
                        t_s,
                        q_s,
                        chunk_levels,
                        k_start,
                        k_stop,
                    )
                })
                .map_err(error_to_py)?;
            let out_nlev = out.len() / (n_outer * n_inner).max(1);
            vec_to_vertical_pyarray(py, out, self.is_3d, n_outer, out_nlev, n_inner)
        } else {
            let (in_3d, n_outer, chunk_levels, n_inner, div_buf) =
                extract_values_2d_or_3d::<f64>(py, div_chunk, "div_chunk", "float64")?;
            if in_3d != self.is_3d
                || n_outer != self.inner.n_outer()
                || n_inner != self.inner.n_inner()
            {
                return Err(PyValueError::new_err(
                    "div_chunk shape does not match StreamingVerticalVelocityAccumulator",
                ));
            }
            let ug_buf = match u_grad_lnps_chunk.filter(|v| !v.is_none()) {
                Some(o) => {
                    Some(extract_values_2d_or_3d::<f64>(py, o, "u_grad_lnps_chunk", "float64")?.4)
                }
                None => None,
            };
            let t_buf = match temperature_chunk.filter(|v| !v.is_none()) {
                Some(o) => {
                    Some(extract_values_2d_or_3d::<f64>(py, o, "temperature_chunk", "float64")?.4)
                }
                None => None,
            };
            let q_buf = match specific_humidity_chunk.filter(|v| !v.is_none()) {
                Some(o) => Some(
                    extract_values_2d_or_3d::<f64>(py, o, "specific_humidity_chunk", "float64")?.4,
                ),
                None => None,
            };
            let div_s = div_buf.as_slice();
            let ug_s = ug_buf.as_ref().map(Buf2Or3D::as_slice);
            let t_s = t_buf.as_ref().map(Buf2Or3D::as_slice);
            let q_s = q_buf.as_ref().map(Buf2Or3D::as_slice);
            let out = py
                .detach(|| {
                    self.inner.update_chunk::<f64>(
                        div_s,
                        ug_s,
                        t_s,
                        q_s,
                        chunk_levels,
                        k_start,
                        k_stop,
                    )
                })
                .map_err(error_to_py)?;
            let out_nlev = out.len() / (n_outer * n_inner).max(1);
            vec_to_vertical_pyarray(py, out, self.is_3d, n_outer, out_nlev, n_inner)
        }
    }

    #[pyo3(signature = (consume=false))]
    fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyAny>> {
        let out = self
            .inner
            .finalize_with_consume(consume)
            .map_err(error_to_py)?;
        vec_to_collapsed_pyarray(
            py,
            out,
            self.is_3d,
            self.inner.n_outer(),
            self.inner.n_inner(),
        )
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[getter]
    fn steps_done(&self) -> usize {
        self.inner.steps_done()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }
}

/// Compute unit-sphere dual cell solid angles [steradians] for curvilinear or unstructured grids.
#[pyfunction]
fn mesh_cell_areas_sr<'py>(
    py: Python<'py>,
    grid_spec: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kind: String = grid_spec
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("grid_spec requires 'kind'"))?
        .extract()?;
    let lats_obj = grid_spec
        .get_item("lats_rad")?
        .ok_or_else(|| PyValueError::new_err("grid_spec requires 'lats_rad'"))?;
    let lons_obj = grid_spec
        .get_item("lons_rad")?
        .ok_or_else(|| PyValueError::new_err("grid_spec requires 'lons_rad'"))?;
    let lats_rad = extract_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
        .as_slice()
        .to_vec();
    let lons_rad = extract_1d::<f64>(py, &lons_obj, "lons_rad", "float64")?
        .as_slice()
        .to_vec();

    let ngrid = match kind.trim().to_ascii_lowercase().as_str() {
        "curvilinear" => {
            let ny: usize = grid_spec
                .get_item("ny")?
                .ok_or_else(|| PyValueError::new_err("curvilinear requires 'ny'"))?
                .extract()?;
            let nx: usize = grid_spec
                .get_item("nx")?
                .ok_or_else(|| PyValueError::new_err("curvilinear requires 'nx'"))?
                .extract()?;
            let periodic_x = match grid_spec.get_item("periodic_x")?.filter(|v| !v.is_none()) {
                Some(v) => v.is_truthy()?,
                None => false,
            };
            let tripolar_north = match grid_spec
                .get_item("tripolar_north")?
                .filter(|v| !v.is_none())
            {
                Some(v) => v.is_truthy()?,
                None => false,
            };
            NablaGrid::Curvilinear {
                lats_rad,
                lons_rad,
                ny,
                nx,
                periodic_x,
                tripolar_north,
            }
        }
        "unstructured" => {
            let off_opt = grid_spec.get_item("cell_offsets")?.filter(|v| !v.is_none());
            let vert_opt = grid_spec
                .get_item("cell_vertices")?
                .filter(|v| !v.is_none());
            let tris_opt = grid_spec.get_item("triangles")?.filter(|v| !v.is_none());
            let quads_opt = grid_spec.get_item("quads")?.filter(|v| !v.is_none());
            if let (Some(off), Some(vert)) = (off_opt, vert_opt) {
                let offsets = extract_1d::<u32>(py, &off, "cell_offsets", "uint32")?
                    .as_slice()
                    .to_vec();
                let vertices = extract_1d::<u32>(py, &vert, "cell_vertices", "uint32")?
                    .as_slice()
                    .to_vec();
                let mesh = FeMesh::from_mixed(lats_rad, lons_rad, offsets, vertices)
                    .map_err(error_to_py)?;
                NablaGrid::UnstructuredMesh(mesh)
            } else if let Some(t_obj) = tris_opt {
                let np = py.import("numpy")?;
                let c = np.call_method1("ascontiguousarray", (&t_obj, "uint32"))?;
                let arr = c.extract::<PyReadonlyArray2<'_, u32>>()?;
                let s = arr.shape();
                if s[1] != 3 {
                    return Err(PyValueError::new_err("triangles must have shape (n, 3)"));
                }
                let sl = arr.as_slice()?;
                let tris: Vec<[u32; 3]> = (0..s[0])
                    .map(|i| [sl[3 * i], sl[3 * i + 1], sl[3 * i + 2]])
                    .collect();
                let mesh = FeMesh::from_triangles(lats_rad, lons_rad, tris).map_err(error_to_py)?;
                NablaGrid::UnstructuredMesh(mesh)
            } else if let Some(q_obj) = quads_opt {
                let np = py.import("numpy")?;
                let c = np.call_method1("ascontiguousarray", (&q_obj, "uint32"))?;
                let arr = c.extract::<PyReadonlyArray2<'_, u32>>()?;
                let s = arr.shape();
                if s[1] != 4 {
                    return Err(PyValueError::new_err("quads must have shape (n, 4)"));
                }
                let sl = arr.as_slice()?;
                let quads: Vec<[u32; 4]> = (0..s[0])
                    .map(|i| [sl[4 * i], sl[4 * i + 1], sl[4 * i + 2], sl[4 * i + 3]])
                    .collect();
                let mesh = FeMesh::from_quads(lats_rad, lons_rad, quads).map_err(error_to_py)?;
                NablaGrid::UnstructuredMesh(mesh)
            } else {
                NablaGrid::UnstructuredPoints { lats_rad, lons_rad }
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "mesh_cell_areas_sr expects 'curvilinear' or 'unstructured', got {other:?}"
            )))
        }
    };

    let areas = py
        .detach(|| {
            let plan = global_nabla_cache().get_or_build(&ngrid)?;
            Ok::<Vec<f64>, fullpos_core::FullposError>(plan.cell_areas_unit())
        })
        .map_err(error_to_py)?;
    Ok(PyArray1::from_vec(py, areas))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(column_cumsum, m)?)?;
    m.add_function(wrap_pyfunction!(mass_streamfunction_native, m)?)?;
    m.add_function(wrap_pyfunction!(vertical_velocity_continuity, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_cell_areas_sr, m)?)?;
    m.add_class::<PyStreamingColumnCumsumAccumulator>()?;
    m.add_class::<PyStreamingMassStreamfunctionAccumulator>()?;
    m.add_class::<PyStreamingVerticalVelocityAccumulator>()?;
    Ok(())
}
