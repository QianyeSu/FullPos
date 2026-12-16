//! Unified PyO3 / NumPy marshaling, zero-copy borrowing, shape validation, and output boxing.
//!
//! Cold NumPy coercion (`numpy.ascontiguousarray` / `numpy.asfortranarray`) and `PyValueError`
//! construction live in non-generic `#[inline(never)]` helpers so monomorphized element wrappers
//! remain small and `.text` size stays minimal.

use std::borrow::Cow;

use fullpos_core::streaming::StreamingMemoryEstimate;
use fullpos_core::{FullposFloat, GaussianGridSpec};
use numpy::ndarray::{Array2, Array3, ArrayD, IxDyn, ShapeBuilder};
use numpy::{
    dtype, Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDescrMethods, PyArrayDyn,
    PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyReadwriteArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple};

// ============================================================================
// Float Element Trait & Precision Dispatch Macros
// ============================================================================

pub(crate) trait FfiFloat: Element + FullposFloat {
    const DTYPE_NAME: &'static str;
}

impl FfiFloat for f32 {
    const DTYPE_NAME: &'static str = "float32";
}

impl FfiFloat for f64 {
    const DTYPE_NAME: &'static str = "float64";
}

macro_rules! dispatch_f32_f64 {
    ($is_f32:expr, $($func:ident)::+, ($($arg:expr),* $(,)?)) => {
        if $is_f32 {
            $($func)::+::<f32>($($arg),*)
        } else {
            $($func)::+::<f64>($($arg),*)
        }
    };
    ($is_f32:expr, |$T:ident| $body:expr) => {
        if $is_f32 {
            type $T = f32;
            $body
        } else {
            type $T = f64;
            $body
        }
    };
}
pub(crate) use dispatch_f32_f64;

macro_rules! dispatch_float_vec {
    ($py:expr, $slice:expr, |$s:ident| $kernel:expr) => {
        match $slice {
            $crate::ffi::FloatSlice::F32($s) => $crate::ffi::OwnedFloatVec::F32(
                $crate::detach_scoped($py, || $kernel).map_err($crate::error_to_py)?,
            ),
            $crate::ffi::FloatSlice::F64($s) => $crate::ffi::OwnedFloatVec::F64(
                $crate::detach_scoped($py, || $kernel).map_err($crate::error_to_py)?,
            ),
        }
    };
}
pub(crate) use dispatch_float_vec;

macro_rules! dispatch_float_2vec {
    ($py:expr, $s1:expr, $s2:expr, |$a:ident, $b:ident| $kernel:expr) => {
        match ($s1, $s2) {
            ($crate::ffi::FloatSlice::F32($a), $crate::ffi::FloatSlice::F32($b)) => {
                $crate::ffi::OwnedFloatVec::F32(
                    $crate::detach_scoped($py, || $kernel).map_err($crate::error_to_py)?,
                )
            }
            ($crate::ffi::FloatSlice::F64($a), $crate::ffi::FloatSlice::F64($b)) => {
                $crate::ffi::OwnedFloatVec::F64(
                    $crate::detach_scoped($py, || $kernel).map_err($crate::error_to_py)?,
                )
            }
            _ => unreachable!("mismatched float buffer precision"),
        }
    };
}
pub(crate) use dispatch_float_2vec;

macro_rules! dispatch_float_2pair {
    ($py:expr, $s1:expr, $s2:expr, |$a:ident, $b:ident| $kernel:expr) => {
        match ($s1, $s2) {
            ($crate::ffi::FloatSlice::F32($a), $crate::ffi::FloatSlice::F32($b)) => {
                let (o1, o2) =
                    $crate::detach_scoped($py, || $kernel).map_err($crate::error_to_py)?;
                (
                    $crate::ffi::OwnedFloatVec::F32(o1),
                    $crate::ffi::OwnedFloatVec::F32(o2),
                )
            }
            ($crate::ffi::FloatSlice::F64($a), $crate::ffi::FloatSlice::F64($b)) => {
                let (o1, o2) =
                    $crate::detach_scoped($py, || $kernel).map_err($crate::error_to_py)?;
                (
                    $crate::ffi::OwnedFloatVec::F64(o1),
                    $crate::ffi::OwnedFloatVec::F64(o2),
                )
            }
            _ => unreachable!("mismatched float buffer precision"),
        }
    };
}
pub(crate) use dispatch_float_2pair;

// ============================================================================
// Buffer Abstractions (Zero-Copy C/F-Contiguous Borrow or Owned Fallback)
// ============================================================================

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

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.as_slice().len()
    }
}

pub(crate) enum Buf2D<'py, T: Element> {
    Borrowed {
        arr: PyReadonlyArray2<'py, T>,
        nrows: usize,
        ncols: usize,
    },
    Owned {
        data: Vec<T>,
        nrows: usize,
        ncols: usize,
    },
}

impl<T: Element> Buf2D<'_, T> {
    #[inline]
    pub(crate) fn shape(&self) -> (usize, usize) {
        match self {
            Self::Borrowed { nrows, ncols, .. } | Self::Owned { nrows, ncols, .. } => {
                (*nrows, *ncols)
            }
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed { arr, .. } => arr
                .as_slice()
                .expect("Buf2D::Borrowed is guaranteed contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

pub(crate) enum Buf3D<'py, T: Element> {
    Borrowed {
        arr: PyReadonlyArray3<'py, T>,
        shape: (usize, usize, usize),
    },
    Owned {
        data: Vec<T>,
        shape: (usize, usize, usize),
    },
}

impl<T: Element> Buf3D<'_, T> {
    #[inline]
    pub(crate) fn shape(&self) -> (usize, usize, usize) {
        match self {
            Self::Borrowed { shape, .. } | Self::Owned { shape, .. } => *shape,
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed { arr, .. } => arr
                .as_slice()
                .expect("Buf3D::Borrowed is guaranteed contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

pub(crate) enum BufND<'py, T: Element> {
    Borrowed {
        arr: PyReadonlyArrayDyn<'py, T>,
        shape: Vec<usize>,
    },
    Owned {
        data: Vec<T>,
        shape: Vec<usize>,
    },
}

impl<T: Element> BufND<'_, T> {
    #[inline]
    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Self::Borrowed { shape, .. } | Self::Owned { shape, .. } => shape.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed { arr, .. } => arr
                .as_slice()
                .expect("BufND::Borrowed is guaranteed C-contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

pub(crate) enum Buf1Or2D<'py, T: Element> {
    Borrowed1(PyReadonlyArray1<'py, T>),
    Borrowed2(PyReadonlyArray2<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element> Buf1Or2D<'_, T> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed1(ro) => ro
                .as_slice()
                .expect("Buf1Or2D::Borrowed1 is guaranteed C-contiguous"),
            Self::Borrowed2(ro) => ro
                .as_slice()
                .expect("Buf1Or2D::Borrowed2 is guaranteed C-contiguous"),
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

pub(crate) enum BufBoolMask<'py> {
    Borrowed1(PyReadonlyArray1<'py, bool>),
    Borrowed2(PyReadonlyArray2<'py, bool>),
    Owned(Vec<bool>),
}

impl BufBoolMask<'_> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[bool] {
        match self {
            Self::Borrowed1(ro) => ro
                .as_slice()
                .expect("BufBoolMask::Borrowed1 is guaranteed C-contiguous"),
            Self::Borrowed2(ro) => ro
                .as_slice()
                .expect("BufBoolMask::Borrowed2 is guaranteed C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

// ============================================================================
// Type-Erased Float Buffers & Slices (For De-Monomorphized PyO3 Wrappers)
// ============================================================================

#[derive(Copy, Clone)]
pub(crate) enum FloatSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> FloatSlice<'a> {
    #[inline]
    pub(crate) fn is_f32(self) -> bool {
        matches!(self, Self::F32(_))
    }

    #[inline]
    pub(crate) fn as_f32(self) -> &'a [f32] {
        match self {
            Self::F32(s) => s,
            Self::F64(_) => panic!("expected f32 slice"),
        }
    }

    #[inline]
    pub(crate) fn as_f64(self) -> &'a [f64] {
        match self {
            Self::F64(s) => s,
            Self::F32(_) => panic!("expected f64 slice"),
        }
    }

    #[inline]
    pub(crate) fn as_f64_cow(self) -> Cow<'a, [f64]> {
        match self {
            Self::F64(s) => Cow::Borrowed(s),
            Self::F32(s) => Cow::Owned(s.iter().map(|&x| f64::from(x)).collect()),
        }
    }
}

pub(crate) enum OwnedFloatVec {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

pub(crate) enum FloatBuf1D<'py> {
    F32(Buf1D<'py, f32>),
    F64(Buf1D<'py, f64>),
}

impl FloatBuf1D<'_> {
    #[inline]
    pub(crate) fn as_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::F32(b) => FloatSlice::F32(b.as_slice()),
            Self::F64(b) => FloatSlice::F64(b.as_slice()),
        }
    }
}

pub(crate) enum FloatBuf2D<'py> {
    F32(Buf2D<'py, f32>),
    F64(Buf2D<'py, f64>),
}

impl FloatBuf2D<'_> {
    #[inline]
    pub(crate) fn shape(&self) -> (usize, usize) {
        match self {
            Self::F32(b) => b.shape(),
            Self::F64(b) => b.shape(),
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::F32(b) => FloatSlice::F32(b.as_slice()),
            Self::F64(b) => FloatSlice::F64(b.as_slice()),
        }
    }
}

pub(crate) enum FloatBuf2Or3D<'py> {
    F32(Buf2Or3D<'py, f32>),
    F64(Buf2Or3D<'py, f64>),
}

impl FloatBuf2Or3D<'_> {
    #[inline]
    pub(crate) fn as_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::F32(b) => FloatSlice::F32(b.as_slice()),
            Self::F64(b) => FloatSlice::F64(b.as_slice()),
        }
    }
}

pub(crate) enum FloatBufND<'py> {
    F32(BufND<'py, f32>),
    F64(BufND<'py, f64>),
}

impl FloatBufND<'_> {
    #[inline]
    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Self::F32(b) => b.shape(),
            Self::F64(b) => b.shape(),
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::F32(b) => FloatSlice::F32(b.as_slice()),
            Self::F64(b) => FloatSlice::F64(b.as_slice()),
        }
    }
}

// ============================================================================
// Non-Generic Out-of-Line Coercion, Dtype, Rank, and Validation Helpers
// ============================================================================

#[inline(never)]
pub(crate) fn value_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

#[inline(never)]
pub(crate) fn len_mismatch_err(name: &str, actual: usize, expected: usize) -> PyErr {
    PyValueError::new_err(format!("{name} has {actual} elements, expected {expected}"))
}

#[inline(never)]
pub(crate) fn unknown_key_err(type_name: &str, key: &str, allowed: &[&str]) -> PyErr {
    PyValueError::new_err(format!(
        "unknown {type_name} field {key:?}; expected one of {}",
        allowed.join(", ")
    ))
}

#[inline(never)]
pub(crate) fn type_name_str(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "object".to_string())
}

#[inline(never)]
pub(crate) fn is_auto_str(obj: &Bound<'_, PyAny>) -> bool {
    obj.extract::<&str>()
        .map(|s| s.trim().eq_ignore_ascii_case("auto"))
        .unwrap_or(false)
}

#[inline(never)]
pub(crate) fn extract_req_f64(val: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a real float, got bool"
        )));
    }
    let f: f64 = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be a finite float, got {}",
            type_name_str(val)
        ))
    })?;
    if !f.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{field} must be a finite float, got {f}"
        )));
    }
    Ok(f)
}

#[inline(never)]
pub(crate) fn extract_opt_f64(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<f64>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(None);
    }
    extract_req_f64(val, field).map(Some)
}

#[inline(never)]
pub(crate) fn extract_opt_fixed_vec<T>(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
    expected_len: usize,
    kind_label: &str,
    mut parse_elem: impl FnMut(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Option<Vec<T>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(None);
    }
    if val.is_instance_of::<PyString>()
        || val.is_instance_of::<PyBytes>()
        || val.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a {expected_len}-element {kind_label} sequence, got {}",
            type_name_str(val)
        )));
    }
    let iter = val.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be a {expected_len}-element {kind_label} sequence, got {}",
            type_name_str(val)
        ))
    })?;
    let mut out = Vec::with_capacity(expected_len);
    for item in iter {
        let item = item?;
        out.push(parse_elem(&item)?);
    }
    if out.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{field} must have {expected_len} elements, got {}",
            out.len()
        )));
    }
    Ok(Some(out))
}

#[inline(never)]
pub(crate) fn extract_opt_f64_vec(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
    expected_len: usize,
) -> PyResult<Option<Vec<f64>>> {
    extract_opt_fixed_vec(obj, field, expected_len, "float", |item| {
        extract_req_f64(item, field)
    })
}

pub(crate) fn extract_opt_f64_array<const N: usize>(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<[f64; N]>> {
    let Some(vec) = extract_opt_f64_vec(obj, field, N)? else {
        return Ok(None);
    };
    let mut arr = [0.0_f64; N];
    arr.copy_from_slice(&vec);
    Ok(Some(arr))
}

pub(crate) fn extract_req_nonneg_usize(val: &Bound<'_, PyAny>, field: &str) -> PyResult<usize> {
    if val.is_none() || is_auto_str(val) {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a non-negative integer, got {}",
            type_name_str(val)
        )));
    }
    let u = extract_opt_u64(Some(val), field)?.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{field} must be a non-negative integer, got {}",
            type_name_str(val)
        ))
    })?;
    usize::try_from(u)
        .map_err(|_| PyValueError::new_err(format!("{field} value {u} exceeds usize::MAX")))
}

pub(crate) fn extract_opt_nonneg_usize(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<usize>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    extract_req_nonneg_usize(val, field).map(Some)
}

#[inline(never)]
pub(crate) fn extract_opt_usize(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<usize>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a positive integer, got bool"
        )));
    }
    let v: i128 = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be a positive integer, got {}",
            type_name_str(val)
        ))
    })?;
    if v <= 0 {
        return Err(PyValueError::new_err(format!(
            "{field} must be >= 1, got {v}"
        )));
    }
    usize::try_from(v)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("{field} value {v} exceeds usize::MAX")))
}

#[inline(never)]
pub(crate) fn extract_opt_u64(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<u64>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a non-negative integer, got bool"
        )));
    }
    let v: i128 = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be a non-negative integer, got {}",
            type_name_str(val)
        ))
    })?;
    if v < 0 {
        return Err(PyValueError::new_err(format!(
            "{field} must be >= 0, got {v}"
        )));
    }
    u64::try_from(v)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("{field} value {v} exceeds u64::MAX")))
}

#[inline(never)]
pub(crate) fn extract_opt_mem_bytes(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<u64>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be an integer or memory size string, got bool"
        )));
    }
    if let Ok(s) = val.extract::<&str>() {
        return fullpos_core::planner::parse_memory_size_string(s, false)
            .map(Some)
            .ok_or_else(|| {
                PyValueError::new_err(format!("{field}: invalid memory size string {s:?}"))
            });
    }
    let v: i128 = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be an integer or memory size string, got {}",
            type_name_str(val)
        ))
    })?;
    if v < 0 {
        return Err(PyValueError::new_err(format!(
            "{field} must be >= 0, got {v}"
        )));
    }
    u64::try_from(v)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("{field} value {v} exceeds u64::MAX")))
}

#[inline(never)]
pub(crate) fn extract_mapping_items<'py>(
    py: Python<'py>,
    mapping: &Bound<'py, PyAny>,
    type_name: &str,
) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    if let Ok(d) = mapping.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            let ks: String = k.extract().map_err(|_| {
                PyTypeError::new_err(format!("{type_name} mapping keys must be str"))
            })?;
            out.push((ks, v));
        }
        return Ok(out);
    }
    let abc = py.import("collections.abc")?;
    let mapping_cls = abc.getattr("Mapping")?;
    if !mapping.is_instance(&mapping_cls)? {
        return Err(PyTypeError::new_err(format!(
            "{type_name} must be a mapping or None, got {}",
            type_name_str(mapping)
        )));
    }
    let items_obj = mapping.call_method0("items")?;
    let mut out = Vec::new();
    for pair in items_obj.try_iter()? {
        let pair = pair?;
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
        let ks: String = k
            .extract()
            .map_err(|_| PyTypeError::new_err(format!("{type_name} mapping keys must be str")))?;
        out.push((ks, v));
    }
    Ok(out)
}

fn unsigned_dtype_max(dtype_name: &str) -> Option<i128> {
    match dtype_name {
        "uint8" => Some(u8::MAX as i128),
        "uint32" => Some(u32::MAX as i128),
        _ => None,
    }
}

fn is_matching_unsigned_dtype(
    py: Python<'_>,
    arr: &Bound<'_, PyUntypedArray>,
    dtype_name: &str,
) -> bool {
    match dtype_name {
        "uint8" => arr.dtype().is_equiv_to(&dtype::<u8>(py)),
        "uint32" => arr.dtype().is_equiv_to(&dtype::<u32>(py)),
        _ => false,
    }
}

#[inline(never)]
fn validate_and_coerce_unsigned<'py>(
    py: Python<'py>,
    np: &Bound<'py, PyModule>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    method: &str,
    fortran: bool,
    u_max: i128,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if is_matching_unsigned_dtype(py, untyped, dtype_name) {
            let is_ok = if fortran {
                untyped.is_fortran_contiguous()
            } else {
                untyped.is_c_contiguous()
            };
            if is_ok {
                return Ok(obj.clone());
            }
            return np.call_method1(method, (obj, dtype_name));
        }
    }
    let arr_obj = np.call_method1("asarray", (obj,))?;
    let arr = arr_obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("expected an integer array for {dtype_name}")))?;
    if is_matching_unsigned_dtype(py, arr, dtype_name) {
        return np.call_method1(method, (&arr_obj, dtype_name));
    }
    let dt = arr.dtype();
    let kind: String = dt.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" {
        return Err(PyTypeError::new_err(format!(
            "expected integer values for {dtype_name}, got dtype {dt}"
        )));
    }
    let size: usize = arr.shape().iter().copied().product();
    if size > 0 {
        let min_val: i128 = arr_obj
            .call_method0("min")?
            .call_method0("item")?
            .extract()?;
        let max_val: i128 = arr_obj
            .call_method0("max")?
            .call_method0("item")?
            .extract()?;
        if min_val < 0 || max_val > u_max {
            return Err(PyValueError::new_err(format!(
                "{dtype_name} values must be in 0..={u_max}, got range {min_val}..={max_val}"
            )));
        }
    }
    np.call_method1(method, (&arr_obj, dtype_name))
}

#[inline(never)]
pub(crate) fn coerce_contiguous<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    fortran: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let method = if fortran {
        "asfortranarray"
    } else {
        "ascontiguousarray"
    };
    if let Some(u_max) = unsigned_dtype_max(dtype_name) {
        return validate_and_coerce_unsigned(py, &np, obj, dtype_name, method, fortran, u_max);
    }
    np.call_method1(method, (obj, dtype_name))
}

#[inline(never)]
pub(crate) fn check_untyped_ndim_eq(
    obj: &Bound<'_, PyAny>,
    expected_ndim: usize,
    label: &str,
) -> PyResult<()> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        let ndim = untyped.ndim();
        if ndim != expected_ndim {
            return Err(PyValueError::new_err(format!(
                "{label} must be a {expected_ndim}D array, got {ndim}D"
            )));
        }
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn check_untyped_ndim_min(
    obj: &Bound<'_, PyAny>,
    min_ndim: usize,
    label: &str,
) -> PyResult<()> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        let ndim = untyped.ndim();
        if ndim < min_ndim {
            return Err(PyValueError::new_err(format!(
                "{label} expects at least a {min_ndim}D array, got {ndim}D"
            )));
        }
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn check_untyped_ndim_range(
    obj: &Bound<'_, PyAny>,
    min_ndim: usize,
    max_ndim: usize,
    label: &str,
) -> PyResult<()> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        let ndim = untyped.ndim();
        if ndim < min_ndim || ndim > max_ndim {
            return Err(PyValueError::new_err(format!(
                "{label} must be {min_ndim}D..={max_ndim}D, got {ndim}D"
            )));
        }
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn coerce_contiguous_ndim<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    expected_ndim: usize,
    label: &str,
    fortran: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let coerced = coerce_contiguous(py, obj, dtype_name, fortran)?;
    let untyped = coerced.cast::<PyUntypedArray>().map_err(|_| {
        PyValueError::new_err(format!(
            "{label} could not be converted to a {expected_ndim}D {dtype_name} array"
        ))
    })?;
    let ndim = untyped.ndim();
    if ndim != expected_ndim {
        return Err(PyValueError::new_err(format!(
            "{label} must be a {expected_ndim}D array, got {ndim}D"
        )));
    }
    Ok(coerced)
}

#[inline(never)]
pub(crate) fn coerce_contiguous_dyn<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    label: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let coerced = coerce_contiguous(py, obj, dtype_name, false)?;
    if coerced.cast::<PyUntypedArray>().is_err() {
        return Err(PyValueError::new_err(format!(
            "{label} could not be converted to a {dtype_name} array"
        )));
    }
    Ok(coerced)
}

#[inline(never)]
pub(crate) fn is_f32_ndarray(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        return arr.dtype().is_equiv_to(&dtype::<f32>(py));
    }
    false
}

#[inline(never)]
pub(crate) fn is_f32_array(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        return arr.dtype().is_equiv_to(&dtype::<f32>(py));
    }
    if let Ok(dt) = obj.getattr("dtype") {
        if let Ok(name) = dt.getattr("name").and_then(|n| n.extract::<String>()) {
            return name == "float32";
        }
    }
    false
}

#[inline(never)]
pub(crate) fn is_f32_ndim(py: Python<'_>, obj: &Bound<'_, PyAny>, expected_ndim: usize) -> bool {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        return arr.ndim() == expected_ndim && arr.dtype().is_equiv_to(&dtype::<f32>(py));
    }
    false
}

#[inline(never)]
pub(crate) fn is_f32_ndim_range(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    min_ndim: usize,
    max_ndim: usize,
) -> bool {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        let ndim = arr.ndim();
        return ndim >= min_ndim && ndim <= max_ndim && arr.dtype().is_equiv_to(&dtype::<f32>(py));
    }
    false
}

#[inline(never)]
pub(crate) fn parse_pos_usize(val: i64, name: &str) -> PyResult<usize> {
    if val <= 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be >= 1, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| PyValueError::new_err(format!("{name} {val} overflows usize")))
}

#[inline(never)]
pub(crate) fn parse_nonneg_usize(val: i64, name: &str) -> PyResult<usize> {
    if val < 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be non-negative, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| PyValueError::new_err(format!("{name} {val} overflows usize")))
}

#[inline(never)]
pub(crate) fn parse_opt_nonneg_usize(val: Option<i64>, name: &str) -> PyResult<Option<usize>> {
    match val {
        None => Ok(None),
        Some(v) => Ok(Some(parse_nonneg_usize(v, name)?)),
    }
}

#[inline(never)]
pub(crate) fn normalize_axis(axis: isize, ndim: usize, context: &str) -> PyResult<usize> {
    if ndim == 0 {
        return Err(PyValueError::new_err(format!(
            "{context} requires at least a 1D array"
        )));
    }
    let nd = ndim as isize;
    let resolved = if axis < 0 { axis + nd } else { axis };
    if resolved < 0 || resolved >= nd {
        return Err(PyValueError::new_err(format!(
            "axis {axis} is out of bounds for array of dimension {ndim}"
        )));
    }
    Ok(resolved as usize)
}

#[inline(never)]
pub(crate) fn leading_count(leading: &[usize], fn_name: &str) -> PyResult<usize> {
    let mut nfields = 1_usize;
    for &d in leading {
        nfields = nfields.checked_mul(d).ok_or_else(|| {
            PyValueError::new_err(format!("{fn_name} leading dimensions overflow usize"))
        })?;
    }
    Ok(nfields)
}

#[inline(never)]
pub(crate) fn split_outer_tail_2d(
    shape: &[usize],
    nlat: usize,
    nlon: usize,
) -> PyResult<(Vec<usize>, usize)> {
    if shape.len() < 2 {
        return Err(PyValueError::new_err(format!(
            "expected at least 2D array ending in ({nlat}, {nlon}), got shape {shape:?}"
        )));
    }
    let nd = shape.len();
    if shape[nd - 2] != nlat || shape[nd - 1] != nlon {
        return Err(PyValueError::new_err(format!(
            "expected trailing horizontal shape ({nlat}, {nlon}), got {shape:?}"
        )));
    }
    let leading = shape[..nd - 2].to_vec();
    let n_outer: usize = leading.iter().copied().product();
    Ok((leading, n_outer))
}

#[inline(never)]
pub(crate) fn check_shape_2d(
    expected: (usize, usize),
    actual: (usize, usize),
    name: &str,
) -> PyResult<()> {
    if expected != actual {
        return Err(PyValueError::new_err(format!(
            "{name} shape ({}, {}) does not match expected ({}, {})",
            actual.0, actual.1, expected.0, expected.1
        )));
    }
    Ok(())
}

// ============================================================================
// Contiguous Layout Copy Helpers
// ============================================================================

pub(crate) fn copy_2d_row_major<T: Element + Copy>(
    ro: &PyReadonlyArray2<'_, T>,
    rows: usize,
    cols: usize,
) -> Vec<T> {
    let view = ro.as_array();
    if let Some(slice) = view.as_slice() {
        if slice.len() == rows * cols {
            return slice.to_vec();
        }
    }
    if ro.is_fortran_contiguous() {
        if let Ok(slice) = ro.as_slice() {
            if slice.len() == rows * cols {
                return fullpos_core::transpose_2d_row_to_col(slice, cols, rows);
            }
        }
    }
    let mut v = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            v.push(view[[r, c]]);
        }
    }
    v
}

pub(crate) fn copy_2d_col_major<T: Element + Copy>(
    ro: &PyReadonlyArray2<'_, T>,
    rows: usize,
    cols: usize,
) -> Vec<T> {
    if ro.is_fortran_contiguous() {
        if let Ok(slice) = ro.as_slice() {
            if slice.len() == rows * cols {
                return slice.to_vec();
            }
        }
    }
    let view = ro.as_array();
    if let Some(slice) = view.as_slice() {
        if slice.len() == rows * cols {
            return fullpos_core::transpose_2d_row_to_col(slice, rows, cols);
        }
    }
    let mut v = Vec::with_capacity(rows * cols);
    for c in 0..cols {
        for r in 0..rows {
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
    if let Some(slice) = view.as_slice() {
        if slice.len() == d0 * d1 * d2 {
            return slice.to_vec();
        }
    }
    if ro.is_fortran_contiguous() {
        if let Ok(slice) = ro.as_slice() {
            if slice.len() == d0 * d1 * d2 {
                return fullpos_core::transpose_3d_row_to_col(slice, d2, d1, d0);
            }
        }
    }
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

pub(crate) fn copy_3d_col_major<T: Element + Copy>(
    ro: &PyReadonlyArray3<'_, T>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> Vec<T> {
    if ro.is_fortran_contiguous() {
        if let Ok(slice) = ro.as_slice() {
            if slice.len() == d0 * d1 * d2 {
                return slice.to_vec();
            }
        }
    }
    let view = ro.as_array();
    if let Some(slice) = view.as_slice() {
        if slice.len() == d0 * d1 * d2 {
            return fullpos_core::transpose_3d_row_to_col(slice, d0, d1, d2);
        }
    }
    let mut v = Vec::with_capacity(d0 * d1 * d2);
    for k in 0..d2 {
        for j in 0..d1 {
            for i in 0..d0 {
                v.push(view[[i, j, k]]);
            }
        }
    }
    v
}

// ============================================================================
// Typed Array Borrowing & Coercion
// ============================================================================

#[inline]
fn finish_1d<'py, T: Element + Copy>(arr: &Bound<'py, PyArray1<T>>) -> Buf1D<'py, T> {
    let ro = arr.readonly();
    if arr.is_c_contiguous() && ro.as_slice().is_ok() {
        Buf1D::Borrowed(ro)
    } else {
        Buf1D::Owned(ro.as_array().iter().copied().collect())
    }
}

pub(crate) fn borrow_1d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf1D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        return Ok(finish_1d(arr));
    }
    check_untyped_ndim_eq(obj, 1, name)?;
    let conv = coerce_contiguous_ndim(py, obj, dtype_name, 1, name, false)?;
    let arr = conv.cast::<PyArray1<T>>()?;
    Ok(finish_1d(arr))
}

#[inline]
fn finish_2d_c<'py, T: Element + Copy>(arr: &Bound<'py, PyArray2<T>>) -> Buf2D<'py, T> {
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    let ro = arr.readonly();
    // NOTE: rust-numpy's `ro.as_slice()` returns `Ok` for BOTH C- and F-contiguous
    // arrays; guard with `arr.is_c_contiguous()` so Fortran-ordered inputs are never
    // borrowed in transposed storage order.
    if arr.is_c_contiguous() && ro.as_slice().is_ok() {
        Buf2D::Borrowed {
            arr: ro,
            nrows,
            ncols,
        }
    } else {
        Buf2D::Owned {
            data: copy_2d_row_major(&ro, nrows, ncols),
            nrows,
            ncols,
        }
    }
}

pub(crate) fn borrow_2d_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf2D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        return Ok(finish_2d_c(arr));
    }
    check_untyped_ndim_eq(obj, 2, name)?;
    let conv = coerce_contiguous_ndim(py, obj, dtype_name, 2, name, false)?;
    let arr = conv.cast::<PyArray2<T>>()?;
    Ok(finish_2d_c(arr))
}

pub(crate) fn borrow_2d_c_checked<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
    expected: (usize, usize),
) -> PyResult<Buf2D<'py, T>> {
    let buf = borrow_2d_c::<T>(py, obj, name, dtype_name)?;
    check_shape_2d(expected, buf.shape(), name)?;
    Ok(buf)
}

pub(crate) fn borrow_opt_2d_c_checked<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    dtype_name: &str,
    expected: (usize, usize),
) -> PyResult<Option<Buf2D<'py, T>>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    Ok(Some(borrow_2d_c_checked::<T>(
        py, val, name, dtype_name, expected,
    )?))
}

#[inline]
fn finish_2d_fortran<'py, T: Element + Copy>(arr: &Bound<'py, PyArray2<T>>) -> Buf2D<'py, T> {
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    let ro = arr.readonly();
    if arr.is_fortran_contiguous() && ro.as_slice().is_ok() {
        Buf2D::Borrowed {
            arr: ro,
            nrows,
            ncols,
        }
    } else {
        Buf2D::Owned {
            data: copy_2d_col_major(&ro, nrows, ncols),
            nrows,
            ncols,
        }
    }
}

pub(crate) fn borrow_2d_fortran<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf2D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        return Ok(finish_2d_fortran(arr));
    }
    check_untyped_ndim_eq(obj, 2, name)?;
    let conv = coerce_contiguous_ndim(py, obj, dtype_name, 2, name, true)?;
    let arr = conv.cast::<PyArray2<T>>()?;
    Ok(finish_2d_fortran(arr))
}

#[inline]
fn finish_3d_fortran<'py, T: Element + Copy>(arr: &Bound<'py, PyArray3<T>>) -> Buf3D<'py, T> {
    let s = arr.shape();
    let shape = (s[0], s[1], s[2]);
    let ro = arr.readonly();
    if arr.is_fortran_contiguous() && ro.as_slice().is_ok() {
        Buf3D::Borrowed { arr: ro, shape }
    } else {
        Buf3D::Owned {
            data: copy_3d_col_major(&ro, shape.0, shape.1, shape.2),
            shape,
        }
    }
}

pub(crate) fn borrow_3d_fortran<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf3D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        return Ok(finish_3d_fortran(arr));
    }
    check_untyped_ndim_eq(obj, 3, name)?;
    let conv = coerce_contiguous_ndim(py, obj, dtype_name, 3, name, true)?;
    let arr = conv.cast::<PyArray3<T>>()?;
    Ok(finish_3d_fortran(arr))
}

#[inline]
fn finish_nd_c<'py, T: Element + Copy>(arr: &Bound<'py, PyArrayDyn<T>>) -> BufND<'py, T> {
    let shape = arr.shape().to_vec();
    let ro = arr.readonly();
    if arr.is_c_contiguous() && ro.as_slice().is_ok() {
        BufND::Borrowed { arr: ro, shape }
    } else {
        BufND::Owned {
            data: ro.as_array().iter().copied().collect(),
            shape,
        }
    }
}

pub(crate) fn borrow_nd_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<BufND<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArrayDyn<T>>() {
        return Ok(finish_nd_c(arr));
    }
    let conv = coerce_contiguous_dyn(py, obj, dtype_name, name)?;
    let arr = conv.cast::<PyArrayDyn<T>>()?;
    Ok(finish_nd_c(arr))
}

pub(crate) fn borrow_nd_c_min_ndim<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    min_ndim: usize,
    name: &str,
) -> PyResult<BufND<'py, T>> {
    check_untyped_ndim_min(obj, min_ndim, name)?;
    let buf = borrow_nd_c::<T>(py, obj, name, dtype_name)?;
    if buf.shape().len() < min_ndim {
        return Err(value_err(format!(
            "{name} expects at least a {min_ndim}D array, got {}D",
            buf.shape().len()
        )));
    }
    Ok(buf)
}

pub(crate) fn borrow_opt_nd_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Option<BufND<'py, T>>> {
    match obj {
        Some(v) if !v.is_none() => Ok(Some(borrow_nd_c::<T>(py, v, name, dtype_name)?)),
        _ => Ok(None),
    }
}

pub(crate) fn borrow_1d_or_2d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(bool, usize, usize, Buf1Or2D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        let len = arr.shape()[0];
        let ro = arr.readonly();
        let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Buf1Or2D::Borrowed1(ro)
        } else {
            Buf1Or2D::Owned(ro.as_array().iter().copied().collect())
        };
        return Ok((false, len, 1, buf));
    }
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Buf1Or2D::Borrowed2(ro)
        } else {
            Buf1Or2D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
        };
        return Ok((true, s[0], s[1], buf));
    }
    check_untyped_ndim_range(obj, 1, 2, name)?;
    let conv = coerce_contiguous_dyn(py, obj, dtype_name, name)?;
    let ndim = conv.cast::<PyUntypedArray>()?.ndim();
    match ndim {
        1 => {
            let arr = conv.cast::<PyArray1<T>>()?;
            let len = arr.shape()[0];
            let ro = arr.readonly();
            let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Buf1Or2D::Borrowed1(ro)
            } else {
                Buf1Or2D::Owned(ro.as_array().iter().copied().collect())
            };
            Ok((false, len, 1, buf))
        }
        2 => {
            let arr = conv.cast::<PyArray2<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Buf1Or2D::Borrowed2(ro)
            } else {
                Buf1Or2D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
            };
            Ok((true, s[0], s[1], buf))
        }
        _ => Err(value_err(format!(
            "{name} must be a 1D or 2D array, got {ndim}D"
        ))),
    }
}

pub(crate) fn borrow_2d_or_3d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(bool, usize, usize, usize, Buf2Or3D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Buf2Or3D::Borrowed2(ro)
        } else {
            Buf2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
        };
        return Ok((false, s[0], s[1], 1, buf));
    }
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Buf2Or3D::Borrowed3(ro)
        } else {
            Buf2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2]))
        };
        return Ok((true, s[0], s[1], s[2], buf));
    }
    check_untyped_ndim_range(obj, 2, 3, name)?;
    let conv = coerce_contiguous_dyn(py, obj, dtype_name, name)?;
    let ndim = conv.cast::<PyUntypedArray>()?.ndim();
    match ndim {
        2 => {
            let arr = conv.cast::<PyArray2<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Buf2Or3D::Borrowed2(ro)
            } else {
                Buf2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
            };
            Ok((false, s[0], s[1], 1, buf))
        }
        3 => {
            let arr = conv.cast::<PyArray3<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Buf2Or3D::Borrowed3(ro)
            } else {
                Buf2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2]))
            };
            Ok((true, s[0], s[1], s[2], buf))
        }
        _ => Err(value_err(format!(
            "{name} must be 2D (ncol, nlev) or 3D (n_outer, nlev, n_inner), got {ndim}D"
        ))),
    }
}

pub(crate) fn borrow_1_2_3d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(usize, usize, usize, usize, Buf1Or2Or3D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        let n = arr.shape()[0];
        let ro = arr.readonly();
        let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Buf1Or2Or3D::Borrowed1(ro)
        } else {
            Buf1Or2Or3D::Owned(ro.as_array().iter().copied().collect())
        };
        return Ok((1, 1, n, 1, buf));
    }
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Buf1Or2Or3D::Borrowed2(ro)
        } else {
            Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
        };
        return Ok((2, s[0], s[1], 1, buf));
    }
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        let s = arr.shape();
        let ro = arr.readonly();
        let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Buf1Or2Or3D::Borrowed3(ro)
        } else {
            Buf1Or2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2]))
        };
        return Ok((3, s[0], s[1], s[2], buf));
    }
    check_untyped_ndim_range(obj, 1, 3, name)?;
    let conv = coerce_contiguous_dyn(py, obj, dtype_name, name)?;
    let ndim = conv.cast::<PyUntypedArray>()?.ndim();
    match ndim {
        1 => {
            let arr = conv.cast::<PyArray1<T>>()?;
            let n = arr.shape()[0];
            let ro = arr.readonly();
            let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Buf1Or2Or3D::Borrowed1(ro)
            } else {
                Buf1Or2Or3D::Owned(ro.as_array().iter().copied().collect())
            };
            Ok((1, 1, n, 1, buf))
        }
        2 => {
            let arr = conv.cast::<PyArray2<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Buf1Or2Or3D::Borrowed2(ro)
            } else {
                Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
            };
            Ok((2, s[0], s[1], 1, buf))
        }
        3 => {
            let arr = conv.cast::<PyArray3<T>>()?;
            let s = arr.shape();
            let ro = arr.readonly();
            let buf = if arr.is_c_contiguous() && ro.as_slice().is_ok() {
                Buf1Or2Or3D::Borrowed3(ro)
            } else {
                Buf1Or2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2]))
            };
            Ok((3, s[0], s[1], s[2], buf))
        }
        _ => Err(value_err(format!(
            "{name} must be 1D, 2D, or 3D, got {ndim}D"
        ))),
    }
}

// ============================================================================
// Non-Generic Float-Erased Borrowing Helpers
// ============================================================================

#[inline(never)]
pub(crate) fn borrow_float_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    use_f32: bool,
) -> PyResult<FloatBuf1D<'py>> {
    if use_f32 {
        Ok(FloatBuf1D::F32(borrow_1d::<f32>(py, obj, name, "float32")?))
    } else {
        Ok(FloatBuf1D::F64(borrow_1d::<f64>(py, obj, name, "float64")?))
    }
}

#[inline(never)]
pub(crate) fn borrow_float_2d_c<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    use_f32: bool,
) -> PyResult<FloatBuf2D<'py>> {
    if use_f32 {
        Ok(FloatBuf2D::F32(borrow_2d_c::<f32>(
            py, obj, name, "float32",
        )?))
    } else {
        Ok(FloatBuf2D::F64(borrow_2d_c::<f64>(
            py, obj, name, "float64",
        )?))
    }
}

#[inline(never)]
pub(crate) fn borrow_float_2d_c_checked<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected: (usize, usize),
    use_f32: bool,
) -> PyResult<FloatBuf2D<'py>> {
    let buf = borrow_float_2d_c(py, obj, name, use_f32)?;
    check_shape_2d(expected, buf.shape(), name)?;
    Ok(buf)
}

#[inline(never)]
pub(crate) fn borrow_opt_float_2d_c_checked<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    expected: (usize, usize),
    use_f32: bool,
) -> PyResult<Option<FloatBuf2D<'py>>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    Ok(Some(borrow_float_2d_c_checked(
        py, val, name, expected, use_f32,
    )?))
}

#[inline(never)]
pub(crate) fn borrow_float_nd_c<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    use_f32: bool,
) -> PyResult<FloatBufND<'py>> {
    if use_f32 {
        Ok(FloatBufND::F32(borrow_nd_c::<f32>(
            py, obj, name, "float32",
        )?))
    } else {
        Ok(FloatBufND::F64(borrow_nd_c::<f64>(
            py, obj, name, "float64",
        )?))
    }
}

// ============================================================================
// Specialized Mask & Integer Index Borrows
// ============================================================================

#[inline(never)]
pub(crate) fn borrow_optional_bool_mask_1d<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    expected_len: usize,
    name: &str,
) -> PyResult<Option<BufBoolMask<'py>>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(arr) = val.cast::<PyArray1<bool>>() {
        if arr.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "{name} must have length {expected_len}, got {}",
                arr.len()
            )));
        }
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok(Some(BufBoolMask::Borrowed1(ro)));
        }
        return Ok(Some(BufBoolMask::Owned(
            ro.as_array().iter().copied().collect(),
        )));
    }
    let coerced = coerce_contiguous(py, val, "bool", false)?;
    let flat = coerced.call_method1("reshape", (-1_i32,))?;
    let arr = flat.cast::<PyArray1<bool>>()?;
    if arr.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{name} must have length {expected_len}, got {}",
            arr.len()
        )));
    }
    let ro = arr.readonly();
    if arr.is_c_contiguous() && ro.as_slice().is_ok() {
        Ok(Some(BufBoolMask::Borrowed1(ro)))
    } else {
        Ok(Some(BufBoolMask::Owned(
            ro.as_array().iter().copied().collect(),
        )))
    }
}

#[inline(never)]
pub(crate) fn borrow_optional_bool_mask_batch<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    nfields: usize,
    nsrc: usize,
    name: &str,
) -> PyResult<Option<BufBoolMask<'py>>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(arr) = val.cast::<PyArray1<bool>>() {
        if arr.len() != nsrc {
            return Err(PyValueError::new_err(format!(
                "1D {name} must have length {nsrc}, got {}",
                arr.len()
            )));
        }
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok(Some(BufBoolMask::Borrowed1(ro)));
        }
        return Ok(Some(BufBoolMask::Owned(
            ro.as_array().iter().copied().collect(),
        )));
    }
    if let Ok(arr) = val.cast::<PyArray2<bool>>() {
        let s = arr.shape();
        if s[0] != nfields || s[1] != nsrc {
            return Err(PyValueError::new_err(format!(
                "2D {name} must have shape ({nfields}, {nsrc}), got ({}, {})",
                s[0], s[1]
            )));
        }
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            return Ok(Some(BufBoolMask::Borrowed2(ro)));
        }
        return Ok(Some(BufBoolMask::Owned(copy_2d_row_major(
            &ro, nfields, nsrc,
        ))));
    }
    let coerced = coerce_contiguous(py, val, "bool", false)?;
    let ndim = coerced.cast::<PyUntypedArray>()?.ndim();
    if ndim == 1 {
        let arr = coerced.cast::<PyArray1<bool>>()?;
        if arr.len() != nsrc {
            return Err(PyValueError::new_err(format!(
                "1D {name} must have length {nsrc}, got {}",
                arr.len()
            )));
        }
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Ok(Some(BufBoolMask::Borrowed1(ro)))
        } else {
            Ok(Some(BufBoolMask::Owned(
                ro.as_array().iter().copied().collect(),
            )))
        }
    } else if ndim == 2 {
        let arr = coerced.cast::<PyArray2<bool>>()?;
        let s = arr.shape();
        if s[0] != nfields || s[1] != nsrc {
            return Err(PyValueError::new_err(format!(
                "2D {name} must have shape ({nfields}, {nsrc}), got ({}, {})",
                s[0], s[1]
            )));
        }
        let ro = arr.readonly();
        if arr.is_c_contiguous() && ro.as_slice().is_ok() {
            Ok(Some(BufBoolMask::Borrowed2(ro)))
        } else {
            Ok(Some(BufBoolMask::Owned(copy_2d_row_major(
                &ro, nfields, nsrc,
            ))))
        }
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be 1D or 2D, got {ndim}D"
        )))
    }
}

#[inline(never)]
pub(crate) fn check_optional_matching_shape(
    s: &[usize],
    leading: &[usize],
    nfields: usize,
    n_pts: usize,
    arg_name: &str,
) -> PyResult<()> {
    if s == [n_pts] {
        return Ok(());
    }
    if !leading.is_empty()
        && (s == [nfields, n_pts]
            || (s.len() == leading.len() + 1
                && &s[..leading.len()] == leading
                && s[leading.len()] == n_pts))
    {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{arg_name} shape {s:?} does not match ({n_pts},) or ({nfields}, {n_pts})"
    )))
}

#[inline(never)]
pub(crate) fn borrow_optional_bool_mask_nd<'py>(
    py: Python<'py>,
    mask_obj: Option<&Bound<'py, PyAny>>,
    leading: &[usize],
    nfields: usize,
    n_src: usize,
    arg_name: &str,
) -> PyResult<Option<BufND<'py, bool>>> {
    let Some(obj) = mask_obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    let borrowed = borrow_nd_c_min_ndim::<bool>(py, obj, "bool", 1, arg_name)?;
    check_optional_matching_shape(borrowed.shape(), leading, nfields, n_src, arg_name)?;
    Ok(Some(borrowed))
}

#[inline(never)]
pub(crate) fn ensure_int_1d_obj<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    label: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{label} must be a 1D array, got {}D",
                arr.ndim()
            )));
        }
        let dt = arr.dtype();
        let kind: String = dt.getattr("kind")?.extract()?;
        if kind != "i" && kind != "u" {
            return Err(PyValueError::new_err(format!(
                "{label} must be an integer array, got dtype {dt}"
            )));
        }
        return Ok(Some(obj.clone()));
    }
    if obj.cast::<PyList>().is_ok() || obj.cast::<PyTuple>().is_ok() {
        if obj.len()? == 0 {
            return Ok(None);
        }
        for item in obj.try_iter()? {
            if item?.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "{label} must be an integer array, got bool"
                )));
            }
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj,))?;
    let arr = arr_obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{label} must be a 1D integer array")))?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must be a 1D array, got {}D",
            arr.ndim()
        )));
    }
    let dt = arr.dtype();
    let kind: String = dt.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" {
        return Err(PyValueError::new_err(format!(
            "{label} must be an integer array, got dtype {dt}"
        )));
    }
    Ok(Some(arr_obj))
}

#[inline(never)]
pub(crate) fn borrow_nonneg_usize_1d(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    label: &str,
    allow_zero: bool,
) -> PyResult<Vec<usize>> {
    if let Ok(arr) = obj.cast::<PyArray1<i64>>() {
        let ro = arr.readonly();
        let mut out = Vec::with_capacity(arr.len());
        for (idx, &v) in ro.as_array().iter().enumerate() {
            if v < 0 || (!allow_zero && v == 0) {
                let kind = if allow_zero {
                    "non-negative"
                } else {
                    "positive"
                };
                return Err(PyValueError::new_err(format!(
                    "{label}[{idx}] must be {kind}, got {v}"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.cast::<PyArray1<i32>>() {
        let ro = arr.readonly();
        let mut out = Vec::with_capacity(arr.len());
        for (idx, &v) in ro.as_array().iter().enumerate() {
            if v < 0 || (!allow_zero && v == 0) {
                let kind = if allow_zero {
                    "non-negative"
                } else {
                    "positive"
                };
                return Err(PyValueError::new_err(format!(
                    "{label}[{idx}] must be {kind}, got {v}"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    let Some(checked) = ensure_int_1d_obj(py, obj, label)? else {
        return Ok(Vec::new());
    };
    if let Ok(arr) = checked.cast::<PyArray1<u64>>() {
        let ro = arr.readonly();
        let mut out = Vec::with_capacity(arr.len());
        for (idx, &v) in ro.as_array().iter().enumerate() {
            if !allow_zero && v == 0 {
                return Err(PyValueError::new_err(format!(
                    "{label}[{idx}] must be positive, got 0"
                )));
            }
            let u = usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("{label}[{idx}]={v} overflows usize"))
            })?;
            out.push(u);
        }
        return Ok(out);
    }
    let coerced = coerce_contiguous_ndim(py, &checked, "int64", 1, label, false)?;
    let arr = coerced.cast::<PyArray1<i64>>()?;
    let ro = arr.readonly();
    let mut out = Vec::with_capacity(arr.len());
    for (idx, &v) in ro.as_array().iter().enumerate() {
        if v < 0 || (!allow_zero && v == 0) {
            let kind = if allow_zero {
                "non-negative"
            } else {
                "positive"
            };
            return Err(PyValueError::new_err(format!(
                "{label}[{idx}] must be {kind}, got {v}"
            )));
        }
        out.push(v as usize);
    }
    Ok(out)
}

// ============================================================================
// NumPy Output Array Constructors
// ============================================================================

#[inline]
pub(crate) fn into_pyarray1<'py, T: Element>(py: Python<'py>, data: Vec<T>) -> Bound<'py, PyAny> {
    data.into_pyarray(py).into_any()
}

pub(crate) fn into_c_pyarray2<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array2::from_shape_vec((nrows, ncols), data).map_err(|e| {
        value_err(format!(
            "failed to shape ({nrows}, {ncols}) output array: {e}"
        ))
    })?;
    Ok(arr.into_pyarray(py).into_any())
}

pub(crate) fn into_fortran_pyarray2<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array2::from_shape_vec((nrows, ncols).f(), data).map_err(|e| {
        value_err(format!(
            "failed to shape ({nrows}, {ncols}) F-contiguous output array: {e}"
        ))
    })?;
    Ok(arr.into_pyarray(py).into_any())
}

pub(crate) fn into_c_pyarray3<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array3::from_shape_vec((d0, d1, d2).set_f(false), data).map_err(|e| {
        value_err(format!(
            "failed to shape ({d0}, {d1}, {d2}) output array: {e}"
        ))
    })?;
    Ok(arr.into_pyarray(py).into_any())
}

pub(crate) fn into_pyarray_dyn<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| value_err(format!("output shape {shape:?} error: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

pub(crate) fn into_pyarray_1d_or_2d<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    ndim: usize,
    nfld: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if ndim == 1 {
        Ok(into_pyarray1(py, data))
    } else {
        into_c_pyarray2(py, data, nfld, cols)
    }
}

pub(crate) fn into_pyarray_2d_or_3d<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    is_3d: bool,
    n_outer: usize,
    nout: usize,
    n_inner: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if is_3d {
        into_c_pyarray3(py, data, n_outer, nout, n_inner)
    } else {
        into_c_pyarray2(py, data, n_outer, nout)
    }
}

pub(crate) fn into_pyarray_collapsed<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    is_3d: bool,
    n_outer: usize,
    n_inner: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if is_3d {
        into_c_pyarray2(py, data, n_outer, n_inner)
    } else {
        Ok(into_pyarray1(py, data))
    }
}

#[inline(never)]
pub(crate) fn into_pyarray_float_1d<'py>(
    py: Python<'py>,
    data: OwnedFloatVec,
) -> Bound<'py, PyAny> {
    match data {
        OwnedFloatVec::F32(v) => into_pyarray1(py, v),
        OwnedFloatVec::F64(v) => into_pyarray1(py, v),
    }
}

#[inline(never)]
pub(crate) fn into_pyarray_float_2d<'py>(
    py: Python<'py>,
    data: OwnedFloatVec,
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    match data {
        OwnedFloatVec::F32(v) => into_c_pyarray2(py, v, nrows, ncols),
        OwnedFloatVec::F64(v) => into_c_pyarray2(py, v, nrows, ncols),
    }
}

#[inline(never)]
pub(crate) fn into_pyarray_float_dyn<'py>(
    py: Python<'py>,
    data: OwnedFloatVec,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    match data {
        OwnedFloatVec::F32(v) => into_pyarray_dyn(py, v, shape),
        OwnedFloatVec::F64(v) => into_pyarray_dyn(py, v, shape),
    }
}

// ============================================================================
// Shared Promoted Helpers (Grid Specs, Writable Buffers, Direct Output Runners)
// ============================================================================

#[inline(never)]
pub(crate) fn extract_opt_1d_f64<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
) -> PyResult<Option<Buf1D<'py, f64>>> {
    match obj.filter(|o| !o.is_none()) {
        Some(o) => Ok(Some(borrow_1d::<f64>(py, o, name, "float64")?)),
        None => Ok(None),
    }
}

#[inline(never)]
pub(crate) fn extract_opt_float_1d<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    use_f32: bool,
) -> PyResult<Option<FloatBuf1D<'py>>> {
    match obj.filter(|o| !o.is_none()) {
        Some(o) => Ok(Some(borrow_float_1d(py, o, name, use_f32)?)),
        None => Ok(None),
    }
}

#[inline(never)]
pub(crate) fn extract_grid_spec(
    py: Python<'_>,
    pl_obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<GaussianGridSpec> {
    if let Ok(arr32) = pl_obj.cast::<PyArray1<i32>>() {
        if arr32.is_c_contiguous() {
            let ro = arr32.readonly();
            let slice = ro
                .as_slice()
                .map_err(|e| PyValueError::new_err(format!("{name} must be contiguous: {e}")))?;
            return GaussianGridSpec::from_nloen_i32(slice).map_err(crate::error_to_py);
        }
    }
    let nloen = borrow_nonneg_usize_1d(py, pl_obj, name, false)?;
    GaussianGridSpec::from_nloen(nloen).map_err(crate::error_to_py)
}

#[inline(never)]
pub(crate) fn borrow_mut_c_array<'py, T: Element>(
    out: &Bound<'py, PyAny>,
    dtype_name: &str,
    name: &str,
    expected_len: usize,
) -> PyResult<PyReadwriteArrayDyn<'py, T>> {
    let arr = out.cast::<PyArrayDyn<T>>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a {dtype_name} NumPy ndarray"))
    })?;
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} buffer must be C-contiguous"
        )));
    }
    let len = arr.len();
    if len != expected_len {
        return Err(len_mismatch_err(name, len, expected_len));
    }
    arr.try_readwrite().map_err(|e| {
        PyValueError::new_err(format!("{name} buffer must be writable and unaliased: {e}"))
    })
}

#[inline]
fn alloc_c_1d_or_2d<'py, T: Element>(
    py: Python<'py>,
    ndim: usize,
    nfld: usize,
    out_cols: usize,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let out = if ndim == 1 {
        PyArrayDyn::<T>::zeros(py, IxDyn(&[out_cols]), false)
    } else {
        PyArrayDyn::<T>::zeros(py, IxDyn(&[nfld, out_cols]), false)
    };
    if !out.is_c_contiguous() {
        return Err(value_err("output buffer must be C-contiguous".to_string()));
    }
    Ok(out)
}

pub(crate) fn run_into_c_1d_or_2d<'py, T, F>(
    py: Python<'py>,
    ndim: usize,
    nfld: usize,
    out_cols: usize,
    op: F,
) -> PyResult<Bound<'py, PyAny>>
where
    T: Element + FullposFloat,
    F: FnOnce(&mut [T]) -> fullpos_core::Result<()> + Send,
{
    let out = alloc_c_1d_or_2d::<T>(py, ndim, nfld, out_cols)?;
    {
        let mut rw = out.readwrite();
        let slice = rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("output buffer error: {e}")))?;
        crate::detach_scoped(py, || op(slice)).map_err(crate::error_to_py)?;
    }
    Ok(out.into_any())
}

pub(crate) fn run_into_c_pair_1d_or_2d<'py, T, F>(
    py: Python<'py>,
    ndim: usize,
    nfld: usize,
    out_cols: usize,
    op: F,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>
where
    T: Element + FullposFloat,
    F: FnOnce(&mut [T], &mut [T]) -> fullpos_core::Result<()> + Send,
{
    let out_a = alloc_c_1d_or_2d::<T>(py, ndim, nfld, out_cols)?;
    let out_b = alloc_c_1d_or_2d::<T>(py, ndim, nfld, out_cols)?;
    {
        let mut rw_a = out_a.readwrite();
        let mut rw_b = out_b.readwrite();
        let slice_a = rw_a
            .as_slice_mut()
            .map_err(|e| value_err(format!("output buffer error: {e}")))?;
        let slice_b = rw_b
            .as_slice_mut()
            .map_err(|e| value_err(format!("output buffer error: {e}")))?;
        crate::detach_scoped(py, || op(slice_a, slice_b)).map_err(crate::error_to_py)?;
    }
    Ok((out_a.into_any(), out_b.into_any()))
}

#[inline(never)]
pub(crate) fn mem_est_to_pydict<'py>(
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
