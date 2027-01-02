//! Unified PyO3 / NumPy marshaling, zero-copy borrowing, shape validation, and output boxing.
//!
//! Cold NumPy coercion (`numpy.ascontiguousarray` / `numpy.asfortranarray`) and domain error
//! construction live in non-generic `#[inline(never)]` helpers so monomorphized element wrappers
//! remain small and `.text` size stays minimal.

#[cfg(feature = "physics")]
use std::borrow::Cow;
use std::mem::MaybeUninit;

use fullpos_core::streaming::StreamingMemoryEstimate;
use fullpos_core::streaming::{par_chunks_mut, par_for_each_range_dyn};
use fullpos_core::{FullposError, FullposFloat, GaussianGridSpec};
use numpy::ndarray::{
    Array2, Array3, ArrayD, ArrayView1, ArrayView2, ArrayView3, ArrayViewD, IxDyn, ShapeBuilder,
};
use numpy::{
    dtype, Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDescrMethods, PyArrayDyn,
    PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyReadwriteArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple};
#[cfg(feature = "physics")]
use pyo3::types::{PyBytes, PyString};

// ============================================================================
// Float Element Trait & Precision Dispatch Macros
// ============================================================================

pub(crate) trait FfiFloat: Element + FullposFloat {
    const DTYPE_NAME: &'static str;
    fn slice_from_float_slice(s: FloatSlice<'_>) -> Result<&[Self], fullpos_core::FullposError>;
    fn into_owned_float_vec(v: Vec<Self>) -> OwnedFloatVec;
}

impl FfiFloat for f32 {
    const DTYPE_NAME: &'static str = "float32";
    fn slice_from_float_slice(s: FloatSlice<'_>) -> Result<&[Self], fullpos_core::FullposError> {
        s.as_f32()
    }
    fn into_owned_float_vec(v: Vec<Self>) -> OwnedFloatVec {
        OwnedFloatVec::F32(v)
    }
}

impl FfiFloat for f64 {
    const DTYPE_NAME: &'static str = "float64";
    fn slice_from_float_slice(s: FloatSlice<'_>) -> Result<&[Self], fullpos_core::FullposError> {
        s.as_f64()
    }
    fn into_owned_float_vec(v: Vec<Self>) -> OwnedFloatVec {
        OwnedFloatVec::F64(v)
    }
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed variant is only constructed after verifying contiguity and ro.as_slice().is_ok()"
    )]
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed variant is only constructed after verifying contiguity and ro.as_slice().is_ok()"
    )]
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed variant is only constructed after verifying contiguity and ro.as_slice().is_ok()"
    )]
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed variant is only constructed after verifying contiguity and ro.as_slice().is_ok()"
    )]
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed variant is only constructed after verifying contiguity and ro.as_slice().is_ok()"
    )]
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed variant is only constructed after verifying contiguity and ro.as_slice().is_ok()"
    )]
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed variant is only constructed after verifying contiguity and ro.as_slice().is_ok()"
    )]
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed variant is only constructed after verifying contiguity and ro.as_slice().is_ok()"
    )]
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
    pub(crate) fn as_core_ref(self) -> fullpos_core::FloatSliceRef<'a> {
        match self {
            Self::F32(s) => fullpos_core::FloatSliceRef::F32(s),
            Self::F64(s) => fullpos_core::FloatSliceRef::F64(s),
        }
    }

    #[inline]
    pub(crate) fn as_f32(self) -> fullpos_core::Result<&'a [f32]> {
        match self {
            Self::F32(s) => Ok(s),
            Self::F64(_) => Err(FullposError::InvalidArgument(
                "expected float32 buffer".to_owned(),
            )),
        }
    }

    #[inline]
    pub(crate) fn as_f64(self) -> fullpos_core::Result<&'a [f64]> {
        match self {
            Self::F64(s) => Ok(s),
            Self::F32(_) => Err(FullposError::InvalidArgument(
                "expected float64 buffer".to_owned(),
            )),
        }
    }

    #[cfg(feature = "physics")]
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

    #[inline]
    pub(crate) fn as_slice_ref(&self) -> fullpos_core::FloatSliceRef<'_> {
        match self {
            Self::F32(b) => fullpos_core::FloatSliceRef::F32(b.as_slice()),
            Self::F64(b) => fullpos_core::FloatSliceRef::F64(b.as_slice()),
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

    #[inline]
    pub(crate) fn as_slice_ref(&self) -> fullpos_core::FloatSliceRef<'_> {
        match self {
            Self::F32(b) => fullpos_core::FloatSliceRef::F32(b.as_slice()),
            Self::F64(b) => fullpos_core::FloatSliceRef::F64(b.as_slice()),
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
    crate::argument_err(msg)
}

#[inline(never)]
pub(crate) fn len_mismatch_err(name: &str, actual: usize, expected: usize) -> PyErr {
    crate::dimension_err(format!("{name} has {actual} elements, expected {expected}"))
}

#[inline(never)]
pub(crate) fn unknown_key_err(type_name: &str, key: &str, allowed: &[&str]) -> PyErr {
    crate::argument_err(format!(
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
    reject_bool_like(val, field)?;
    let f: f64 = val.extract().map_err(|_| {
        crate::type_err(format!(
            "{field} must be a finite float, got {}",
            type_name_str(val)
        ))
    })?;
    if !f.is_finite() {
        return Err(crate::argument_err(format!(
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

const MAX_OBJECT_SCALAR_UNWRAP_DEPTH: usize = 8;

fn has_bool_dtype_bounded(val: &Bound<'_, PyAny>, remaining_depth: usize) -> PyResult<bool> {
    if let Some(dt) = val.getattr_opt("dtype")? {
        let kind = dt
            .getattr_opt("kind")?
            .and_then(|k| k.extract::<String>().ok());
        if kind.as_deref() == Some("b") {
            return Ok(true);
        }
        if kind.as_deref() == Some("O") {
            let is_zero_d = val
                .getattr_opt("ndim")?
                .and_then(|n| n.extract::<usize>().ok())
                == Some(0);
            if is_zero_d {
                if let Ok(inner) = val.call_method0("item") {
                    if inner.is_instance_of::<PyBool>() {
                        return Ok(true);
                    }
                    if inner.is_instance_of::<PyFloat>() || inner.is_instance_of::<PyInt>() {
                        return Ok(false);
                    }
                    if inner.is(val) || remaining_depth == 0 {
                        return Err(crate::type_err(String::from(
                            "nested 0-D object scalar exceeds maximum unwrapping depth",
                        )));
                    }
                    return has_bool_dtype_bounded(&inner, remaining_depth - 1);
                }
            }
        }
    }
    Ok(false)
}

/// Return `true` if `val` exposes a NumPy-like `dtype.kind == "b"`, or is a 0-D
/// `dtype.kind == "O"` scalar wrapper (such as `np.array(True, dtype=object)` or
/// `xr.DataArray(np.array(True, dtype=object))`) whose unwrapped `.item()` is
/// boolean-typed.
#[inline(never)]
pub(crate) fn has_bool_dtype(val: &Bound<'_, PyAny>) -> PyResult<bool> {
    has_bool_dtype_bounded(val, MAX_OBJECT_SCALAR_UNWRAP_DEPTH)
}

/// Reject Python `bool`, objects with `dtype.kind == "b"` (e.g. `numpy.bool_`),
/// and 0-D `dtype.kind == "O"` wrappers containing booleans for strict PyO3
/// numeric parameters.
#[inline(never)]
fn reject_strict_bool(obj: &Bound<'_, PyAny>, expected: &str) -> PyResult<()> {
    if obj.is_instance_of::<PyBool>() {
        return Err(crate::type_err(format!("expected {expected}, got bool")));
    }
    if obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>() {
        return Ok(());
    }
    if has_bool_dtype(obj)? {
        return Err(crate::type_err(format!(
            "expected {expected}, got {}",
            type_name_str(obj)
        )));
    }
    Ok(())
}

macro_rules! define_strict_extract_fn {
    ($inner:ty, $helper:ident, $expected:literal) => {
        #[inline(never)]
        pub(crate) fn $helper(obj: &Bound<'_, PyAny>) -> PyResult<$inner> {
            reject_strict_bool(obj, $expected)?;
            obj.extract::<$inner>()
        }
    };
}

macro_rules! define_strict_numeric {
    ($(#[$meta:meta])* $name:ident, $inner:ty, $helper:ident, $expected:literal) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
        pub(crate) struct $name(pub(crate) $inner);

        define_strict_extract_fn!($inner, $helper, $expected);

        impl<'a, 'py> FromPyObject<'a, 'py> for $name {
            type Error = PyErr;

            fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
                $helper(&obj).map(Self)
            }
        }
    };
}

define_strict_numeric!(StrictF64, f64, extract_strict_f64, "a float");
define_strict_numeric!(StrictI64, i64, extract_strict_i64, "an integer");
define_strict_numeric!(StrictI32, i32, extract_strict_i32, "an integer");
define_strict_numeric!(StrictIsize, isize, extract_strict_isize, "an integer");
define_strict_numeric!(
    StrictUsize,
    usize,
    extract_strict_usize,
    "a non-negative integer"
);
define_strict_numeric!(StrictU64, u64, extract_strict_u64, "a non-negative integer");
define_strict_numeric!(
    StrictU128,
    u128,
    extract_strict_u128,
    "a non-negative integer"
);
define_strict_extract_fn!(i8, extract_strict_i8, "an integer");
define_strict_extract_fn!(u8, extract_strict_u8, "a non-negative integer");

/// Extract an optional strict boolean accepting `None`, Python `bool`, and 0-D
/// NumPy boolean scalars (`ndim == 0` and `dtype.kind == "b"`).
#[inline(never)]
pub(crate) fn extract_opt_bool(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<bool>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if val.is_instance_of::<PyBool>() {
        return val.extract::<bool>().map(Some);
    }
    if let (Some(dt), Some(ndim_obj)) = (val.getattr_opt("dtype")?, val.getattr_opt("ndim")?) {
        let ndim = ndim_obj.extract::<usize>().ok();
        let kind = dt
            .getattr_opt("kind")?
            .and_then(|k| k.extract::<String>().ok());
        if ndim == Some(0) && kind.as_deref() == Some("b") {
            return val.call_method0("item")?.extract::<bool>().map(Some);
        }
    }
    Err(crate::type_err(format!(
        "{field} must be a bool or None, got {}",
        type_name_str(val)
    )))
}

/// Extract an optional strict boolean key from a `PyDict`, accepting absent keys,
/// `None`, Python `bool`, and 0-D NumPy boolean scalars (`ndim == 0`, `dtype.kind == "b"`).
#[inline(never)]
pub(crate) fn extract_dict_opt_bool(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<bool>> {
    extract_opt_bool(dict.get_item(key)?.as_ref(), key)
}

/// Extract a defaulted strict boolean key from a `PyDict`, returning `default`
/// when the key is absent or `None`.
#[inline(never)]
pub(crate) fn extract_dict_bool_or(
    dict: &Bound<'_, PyDict>,
    key: &str,
    default: bool,
) -> PyResult<bool> {
    Ok(extract_dict_opt_bool(dict, key)?.unwrap_or(default))
}

/// Return `true` for Python `bool`, `np.bool_`, boolean `ndarray`/`DataArray` (`dtype.kind == "b"`),
/// 0-D `object`-dtype scalar wrappers containing booleans, or `list`/`tuple` containing any
/// bool-like element.
#[inline(never)]
pub(crate) fn is_bool_like(val: &Bound<'_, PyAny>) -> PyResult<bool> {
    if val.is_instance_of::<PyBool>() {
        return Ok(true);
    }
    if val.is_instance_of::<PyFloat>() || val.is_instance_of::<PyInt>() {
        return Ok(false);
    }
    if has_bool_dtype(val)? {
        return Ok(true);
    }
    if val.is_instance_of::<PyList>() || val.is_instance_of::<PyTuple>() {
        for item in val.try_iter()? {
            if is_bool_like(&item?)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Reject Python `bool`, `np.bool_`, boolean `ndarray`, boolean `DataArray`
/// (anything exposing `dtype.kind == "b"`), 0-D `object`-dtype boolean wrappers,
/// and `list`/`tuple` of bools with `TypeError`.
#[inline(never)]
pub(crate) fn reject_bool_like(val: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if is_bool_like(val)? {
        return Err(crate::type_err(format!(
            "{name} must be a real float or float array, got bool"
        )));
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn try_extract_scalar_f64(val: &Bound<'_, PyAny>) -> Option<f64> {
    if val.is_instance_of::<PyBool>() {
        return None;
    }
    if !(val.is_instance_of::<PyFloat>() || val.is_instance_of::<PyInt>()) {
        if has_bool_dtype(val).unwrap_or(true) {
            return None;
        }
        // ndarray, DataArray and other array-likes with ndim > 0 are never scalars,
        // even when they hold a single element.
        let ndim = val
            .getattr_opt("ndim")
            .ok()
            .flatten()
            .and_then(|n| n.extract::<usize>().ok());
        if ndim.is_some_and(|n| n > 0) {
            return None;
        }
    }
    val.extract::<f64>().ok()
}

/// Boolean-rejecting wrapper around [`try_extract_scalar_f64`].
#[inline(never)]
pub(crate) fn extract_scalar_f64_checked(
    val: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Option<f64>> {
    reject_bool_like(val, name)?;
    Ok(try_extract_scalar_f64(val))
}

#[cfg(feature = "physics")]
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
        return Err(crate::type_err(format!(
            "{field} must be a {expected_len}-element {kind_label} sequence, got {}",
            type_name_str(val)
        )));
    }
    let iter = val.try_iter().map_err(|_| {
        crate::type_err(format!(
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
        return Err(crate::dimension_err(format!(
            "{field} must have {expected_len} elements, got {}",
            out.len()
        )));
    }
    Ok(Some(out))
}

#[cfg(feature = "physics")]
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

#[cfg(feature = "physics")]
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

#[inline(never)]
pub(crate) fn extract_req_nonneg_usize(val: &Bound<'_, PyAny>, field: &str) -> PyResult<usize> {
    if val.is_none() || is_auto_str(val) {
        return Err(crate::type_err(format!(
            "{field} must be a non-negative integer, got {}",
            type_name_str(val)
        )));
    }
    let u = extract_opt_u64(Some(val), field)?.ok_or_else(|| {
        crate::type_err(format!(
            "{field} must be a non-negative integer, got {}",
            type_name_str(val)
        ))
    })?;
    usize::try_from(u)
        .map_err(|_| crate::argument_err(format!("{field} value {u} exceeds usize::MAX")))
}

#[inline(never)]
pub(crate) fn extract_opt_nonneg_usize(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<usize>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    extract_req_nonneg_usize(val, field).map(Some)
}

#[inline]
fn is_integer_dtype_kind(kind: &str) -> bool {
    kind == "i" || kind == "u"
}

/// Extract an exact integer scalar as `i128` from Python `int`, `__index__`
/// scalars (such as NumPy integer scalars and 0-d integer `ndarray`s), or 0-d
/// integer array-likes (such as 0-d `xarray.DataArray` objects).
///
/// Rejects booleans, floats, non-integer dtypes, and arrays with `ndim > 0` by
/// returning `Ok(None)`.
#[inline(never)]
pub(crate) fn try_extract_scalar_i128(val: &Bound<'_, PyAny>) -> PyResult<Option<i128>> {
    if is_bool_like(val)? {
        return Ok(None);
    }
    if val.is_instance_of::<PyInt>() {
        return Ok(val.extract::<i128>().ok());
    }
    if val.is_instance_of::<PyFloat>() {
        return Ok(None);
    }
    // Array-likes with ndim > 0 are never scalar integers, even when size == 1.
    let ndim = val
        .getattr_opt("ndim")?
        .and_then(|n| n.extract::<usize>().ok());
    if ndim.is_some_and(|n| n > 0) {
        return Ok(None);
    }
    // Fast path for objects implementing `__index__` (e.g., NumPy integer scalars,
    // 0-d integer `ndarray`, or custom `__index__` objects).
    if let Ok(v) = val.extract::<i128>() {
        return Ok(Some(v));
    }
    // Fallback for 0-d integer array-likes without `__index__` (e.g., 0-d `xarray.DataArray`).
    if ndim == Some(0) {
        let is_int_dtype = val
            .getattr_opt("dtype")?
            .and_then(|dt| dt.getattr_opt("kind").ok().flatten())
            .and_then(|k| k.extract::<String>().ok())
            .is_some_and(|k| is_integer_dtype_kind(&k));
        if is_int_dtype {
            if let Ok(item) = val.call_method0("item") {
                if !is_bool_like(&item)? {
                    if let Ok(v) = item.extract::<i128>() {
                        return Ok(Some(v));
                    }
                }
            }
        }
    }
    Ok(None)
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
    if is_bool_like(val)? {
        return Err(crate::type_err(format!(
            "{field} must be a positive integer, got bool"
        )));
    }
    let Some(v) = try_extract_scalar_i128(val)? else {
        return Err(crate::type_err(format!(
            "{field} must be a positive integer, got {}",
            type_name_str(val)
        )));
    };
    if v <= 0 {
        return Err(crate::argument_err(format!(
            "{field} must be >= 1, got {v}"
        )));
    }
    usize::try_from(v)
        .map(Some)
        .map_err(|_| crate::argument_err(format!("{field} value {v} exceeds usize::MAX")))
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
    if is_bool_like(val)? {
        return Err(crate::type_err(format!(
            "{field} must be a non-negative integer, got bool"
        )));
    }
    let Some(v) = try_extract_scalar_i128(val)? else {
        return Err(crate::type_err(format!(
            "{field} must be a non-negative integer, got {}",
            type_name_str(val)
        )));
    };
    if v < 0 {
        return Err(crate::argument_err(format!(
            "{field} must be >= 0, got {v}"
        )));
    }
    u64::try_from(v)
        .map(Some)
        .map_err(|_| crate::argument_err(format!("{field} value {v} exceeds u64::MAX")))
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
    if is_bool_like(val)? {
        return Err(crate::type_err(format!(
            "{field} must be an integer or memory size string, got bool"
        )));
    }
    if let Ok(s) = val.extract::<&str>() {
        return fullpos_core::planner::parse_memory_size_string(s, false)
            .map(Some)
            .ok_or_else(|| {
                crate::argument_err(format!("{field}: invalid memory size string {s:?}"))
            });
    }
    let Some(v) = try_extract_scalar_i128(val)? else {
        return Err(crate::type_err(format!(
            "{field} must be an integer or memory size string, got {}",
            type_name_str(val)
        )));
    };
    if v < 0 {
        return Err(crate::argument_err(format!(
            "{field} must be >= 0, got {v}"
        )));
    }
    u64::try_from(v)
        .map(Some)
        .map_err(|_| crate::argument_err(format!("{field} value {v} exceeds u64::MAX")))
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
            let ks: String = k
                .extract()
                .map_err(|_| crate::type_err(format!("{type_name} mapping keys must be str")))?;
            out.push((ks, v));
        }
        return Ok(out);
    }
    let abc = py.import("collections.abc")?;
    let mapping_cls = abc.getattr("Mapping")?;
    if !mapping.is_instance(&mapping_cls)? {
        return Err(crate::type_err(format!(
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
            .map_err(|_| crate::type_err(format!("{type_name} mapping keys must be str")))?;
        out.push((ks, v));
    }
    Ok(out)
}

#[inline(never)]
pub(crate) fn apply_f64_usize_mapping_overrides(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
    type_name: &str,
    f64_fields: &mut [(&'static str, &mut f64)],
    usize_fields: &mut [(&'static str, &mut usize)],
) -> PyResult<bool> {
    let Some(val) = obj else {
        return Ok(false);
    };
    if val.is_none() || is_auto_str(val) {
        return Ok(false);
    }
    let items = extract_mapping_items(py, val, type_name)?;
    for (k, v) in items {
        if let Some((canon, slot)) = f64_fields.iter_mut().find(|(name, _)| *name == k) {
            if let Some(parsed) = extract_opt_f64(Some(&v), canon)? {
                **slot = parsed;
            }
        } else if let Some((canon, slot)) = usize_fields.iter_mut().find(|(name, _)| *name == k) {
            if let Some(parsed) = extract_opt_usize(Some(&v), canon)? {
                **slot = parsed;
            }
        } else {
            let allowed: Vec<&str> = f64_fields
                .iter()
                .map(|(n, _)| *n)
                .chain(usize_fields.iter().map(|(n, _)| *n))
                .collect();
            return Err(unknown_key_err(type_name, &k, &allowed));
        }
    }
    Ok(true)
}

#[inline(never)]
pub(crate) fn apply_f64_mapping_overrides(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
    type_name: &str,
    f64_fields: &mut [(&'static str, &mut f64)],
) -> PyResult<bool> {
    apply_f64_usize_mapping_overrides(py, obj, type_name, f64_fields, &mut [])
}

fn int_dtype_bounds(dtype_name: &str) -> Option<(i128, i128)> {
    match dtype_name {
        "uint8" => Some((0, i128::from(u8::MAX))),
        "uint16" => Some((0, i128::from(u16::MAX))),
        "uint32" => Some((0, i128::from(u32::MAX))),
        "uint64" => Some((0, i128::from(u64::MAX))),
        "int8" => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
        "int16" => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
        "int32" => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        "int64" => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
        _ => None,
    }
}

fn is_matching_int_dtype(
    py: Python<'_>,
    arr: &Bound<'_, PyUntypedArray>,
    dtype_name: &str,
) -> bool {
    match dtype_name {
        "uint8" => arr.dtype().is_equiv_to(&dtype::<u8>(py)),
        "uint16" => arr.dtype().is_equiv_to(&dtype::<u16>(py)),
        "uint32" => arr.dtype().is_equiv_to(&dtype::<u32>(py)),
        "uint64" => arr.dtype().is_equiv_to(&dtype::<u64>(py)),
        "int8" => arr.dtype().is_equiv_to(&dtype::<i8>(py)),
        "int16" => arr.dtype().is_equiv_to(&dtype::<i16>(py)),
        "int32" => arr.dtype().is_equiv_to(&dtype::<i32>(py)),
        "int64" => arr.dtype().is_equiv_to(&dtype::<i64>(py)),
        _ => false,
    }
}

fn is_real_float_dtype(dtype_name: &str) -> bool {
    matches!(dtype_name, "float32" | "float64")
}

fn is_matching_float_dtype(
    py: Python<'_>,
    arr: &Bound<'_, PyUntypedArray>,
    dtype_name: &str,
) -> bool {
    match dtype_name {
        "float32" => arr.dtype().is_equiv_to(&dtype::<f32>(py)),
        "float64" => arr.dtype().is_equiv_to(&dtype::<f64>(py)),
        _ => false,
    }
}

fn is_contiguous_for(arr: &Bound<'_, PyUntypedArray>, fortran: bool) -> bool {
    if fortran {
        arr.is_fortran_contiguous()
    } else {
        arr.is_c_contiguous()
    }
}

fn format_target_name(label: Option<&str>, dtype_name: &str) -> String {
    match label {
        Some(name) if !name.is_empty() && name != dtype_name => format!("{name} ({dtype_name})"),
        _ => dtype_name.to_owned(),
    }
}

#[inline(never)]
fn validate_and_coerce_int<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    method: &str,
    fortran: bool,
    i_min: i128,
    i_max: i128,
    label: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if is_matching_int_dtype(py, untyped, dtype_name) {
            if is_contiguous_for(untyped, fortran) {
                return Ok(obj.clone());
            }
            let np = py.import("numpy")?;
            return np.call_method1(method, (obj, dtype_name));
        }
    }
    let target = format_target_name(label, dtype_name);
    if is_bool_like(obj)? {
        return Err(crate::type_err(format!(
            "expected integer values for {target}, got bool; pass an integer array with values in {i_min}..={i_max}"
        )));
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj,))?;
    let arr = arr_obj.cast::<PyUntypedArray>().map_err(|_| {
        crate::type_err(format!(
            "expected integer values for {target}; pass an integer array with values in {i_min}..={i_max}"
        ))
    })?;
    if is_matching_int_dtype(py, arr, dtype_name) {
        if is_contiguous_for(arr, fortran) {
            return Ok(arr_obj);
        }
        return np.call_method1(method, (&arr_obj, dtype_name));
    }
    let dt = arr.dtype();
    let kind: String = dt.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" {
        return Err(crate::type_err(format!(
            "expected integer values for {target}, got dtype {dt}; convert to an integer array (for example, np.asarray(x, dtype={dtype_name}))"
        )));
    }
    if !arr.shape().contains(&0) {
        let min_val: i128 = arr_obj
            .call_method0("min")?
            .call_method0("item")?
            .extract()?;
        let max_val: i128 = arr_obj
            .call_method0("max")?
            .call_method0("item")?
            .extract()?;
        if min_val < i_min || max_val > i_max {
            let prefix = match label {
                Some(name) if !name.is_empty() && name != dtype_name => {
                    format!("{name}: {dtype_name}")
                }
                _ => dtype_name.to_owned(),
            };
            return Err(crate::argument_err(format!(
                "{prefix} values must be in {i_min}..={i_max}, got range {min_val}..={max_val}; clip or cast values into the target integer range"
            )));
        }
    }
    np.call_method1(method, (&arr_obj, dtype_name))
}

#[inline(never)]
fn validate_and_coerce_float<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    method: &str,
    fortran: bool,
    label: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if is_matching_float_dtype(py, untyped, dtype_name) {
            if is_contiguous_for(untyped, fortran) {
                return Ok(obj.clone());
            }
            let np = py.import("numpy")?;
            return np.call_method1(method, (obj, dtype_name));
        }
    }
    let target = format_target_name(label, dtype_name);
    if is_bool_like(obj)? {
        return Err(crate::type_err(format!(
            "{target} must be a real numeric array, got bool; pass a float or integer array (for example, np.asarray(x, dtype={dtype_name}))"
        )));
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj,))?;
    let arr = arr_obj.cast::<PyUntypedArray>().map_err(|_| {
        crate::type_err(format!(
            "{target} must be a real numeric array; pass a float or integer array (for example, np.asarray(x, dtype={dtype_name}))"
        ))
    })?;
    if is_matching_float_dtype(py, arr, dtype_name) {
        if is_contiguous_for(arr, fortran) {
            return Ok(arr_obj);
        }
        return np.call_method1(method, (&arr_obj, dtype_name));
    }
    let dt = arr.dtype();
    let kind: String = dt.getattr("kind")?.extract()?;
    if kind != "f" && kind != "i" && kind != "u" {
        let hint = if kind == "c" {
            "pass a real-valued array (for example, np.real(x) or np.abs(x))"
        } else {
            "pass a real float or integer array"
        };
        return Err(crate::type_err(format!(
            "expected real numeric values for {target}, got dtype {dt}; {hint}"
        )));
    }
    np.call_method1(method, (&arr_obj, dtype_name))
}

#[inline(never)]
fn validate_and_coerce_bool<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    method: &str,
    fortran: bool,
    label: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.dtype().is_equiv_to(&dtype::<bool>(py)) {
            if is_contiguous_for(untyped, fortran) {
                return Ok(obj.clone());
            }
            let np = py.import("numpy")?;
            return np.call_method1(method, (obj, "bool"));
        }
    }
    let target = format_target_name(label, "bool");
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj,))?;
    let arr = arr_obj.cast::<PyUntypedArray>().map_err(|_| {
        crate::type_err(format!(
            "{target} must be a boolean or binary (0/1) integer array; convert float or NaN masks explicitly (for example, np.isfinite(mask) & (mask >= 0.5))"
        ))
    })?;
    let dt = arr.dtype();
    let kind: String = dt.getattr("kind")?.extract()?;
    if kind == "b" {
        if is_contiguous_for(arr, fortran) {
            return Ok(arr_obj);
        }
        return np.call_method1(method, (&arr_obj, "bool"));
    }
    if kind == "i" || kind == "u" {
        if !arr.shape().contains(&0) {
            let min_val: i128 = arr_obj
                .call_method0("min")?
                .call_method0("item")?
                .extract()?;
            let max_val: i128 = arr_obj
                .call_method0("max")?
                .call_method0("item")?
                .extract()?;
            if min_val < 0 || max_val > 1 {
                return Err(crate::argument_err(format!(
                    "{target} integer mask values must be binary (0 or 1), got range {min_val}..={max_val}; pass a boolean mask or convert explicitly (for example, mask != 0)"
                )));
            }
        }
        return np.call_method1(method, (&arr_obj, "bool"));
    }
    Err(crate::type_err(format!(
        "{target} must be a boolean or binary (0/1) integer array, got dtype {dt}; convert float or NaN masks explicitly (for example, np.isfinite(mask) & (mask >= 0.5))"
    )))
}

#[inline(never)]
pub(crate) fn coerce_contiguous_labeled<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    fortran: bool,
    label: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let method = if fortran {
        "asfortranarray"
    } else {
        "ascontiguousarray"
    };
    if let Some((i_min, i_max)) = int_dtype_bounds(dtype_name) {
        return validate_and_coerce_int(py, obj, dtype_name, method, fortran, i_min, i_max, label);
    }
    if is_real_float_dtype(dtype_name) {
        return validate_and_coerce_float(py, obj, dtype_name, method, fortran, label);
    }
    if dtype_name == "bool" {
        return validate_and_coerce_bool(py, obj, method, fortran, label);
    }
    reject_bool_like(obj, label.unwrap_or(dtype_name))?;
    let np = py.import("numpy")?;
    np.call_method1(method, (obj, dtype_name))
}

#[inline(never)]
pub(crate) fn coerce_contiguous<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    fortran: bool,
) -> PyResult<Bound<'py, PyAny>> {
    coerce_contiguous_labeled(py, obj, dtype_name, fortran, None)
}

#[inline(never)]
fn reject_bool_for_dtype(obj: &Bound<'_, PyAny>, dtype_name: &str, label: &str) -> PyResult<()> {
    if dtype_name == "bool" {
        return Ok(());
    }
    if let Some((i_min, i_max)) = int_dtype_bounds(dtype_name) {
        if is_bool_like(obj)? {
            let target = format_target_name(Some(label), dtype_name);
            return Err(crate::type_err(format!(
                "expected integer values for {target}, got bool; pass an integer array with values in {i_min}..={i_max}"
            )));
        }
        return Ok(());
    }
    reject_bool_like(obj, label)
}

#[inline(never)]
pub(crate) fn check_nonbool_ndim_eq(
    obj: &Bound<'_, PyAny>,
    dtype_name: &str,
    expected_ndim: usize,
    label: &str,
) -> PyResult<()> {
    reject_bool_for_dtype(obj, dtype_name, label)?;
    check_untyped_ndim_eq(obj, expected_ndim, label)
}

#[inline(never)]
pub(crate) fn check_nonbool_ndim_min(
    obj: &Bound<'_, PyAny>,
    dtype_name: &str,
    min_ndim: usize,
    label: &str,
) -> PyResult<()> {
    reject_bool_for_dtype(obj, dtype_name, label)?;
    check_untyped_ndim_min(obj, min_ndim, label)
}

#[inline(never)]
pub(crate) fn check_nonbool_ndim_range(
    obj: &Bound<'_, PyAny>,
    dtype_name: &str,
    min_ndim: usize,
    max_ndim: usize,
    label: &str,
) -> PyResult<()> {
    reject_bool_for_dtype(obj, dtype_name, label)?;
    check_untyped_ndim_range(obj, min_ndim, max_ndim, label)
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
            return Err(crate::dimension_err(format!(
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
            return Err(crate::dimension_err(format!(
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
            return Err(crate::dimension_err(format!(
                "{label} must be {min_ndim}D..={max_ndim}D, got {ndim}D"
            )));
        }
        return Ok(());
    }
    if min_ndim > 0 && (obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>()) {
        return Err(crate::dimension_err(format!(
            "{label} must be {min_ndim}D..={max_ndim}D, got 0D"
        )));
    }
    if let Some(ndim) = obj
        .getattr_opt("ndim")?
        .and_then(|n| n.extract::<usize>().ok())
    {
        if ndim < min_ndim || ndim > max_ndim {
            return Err(crate::dimension_err(format!(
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
    reject_bool_for_dtype(obj, dtype_name, label)?;
    let coerced = coerce_contiguous_labeled(py, obj, dtype_name, fortran, Some(label))?;
    let untyped = coerced.cast::<PyUntypedArray>().map_err(|_| {
        crate::argument_err(format!(
            "{label} could not be converted to a {expected_ndim}D {dtype_name} array"
        ))
    })?;
    let ndim = untyped.ndim();
    if ndim != expected_ndim {
        return Err(crate::dimension_err(format!(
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
    reject_bool_for_dtype(obj, dtype_name, label)?;
    let coerced = coerce_contiguous_labeled(py, obj, dtype_name, false, Some(label))?;
    if coerced.cast::<PyUntypedArray>().is_err() {
        return Err(crate::argument_err(format!(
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

/// Strictly classify a NumPy ndarray as `float32` (`Some(true)`), `float64`
/// (`Some(false)`), or other/non-ndarray (`None`).
#[inline(never)]
pub(crate) fn ndarray_is_f32_strict(py: Python<'_>, obj: &Bound<'_, PyAny>) -> Option<bool> {
    let arr = obj.cast::<PyUntypedArray>().ok()?;
    let dt = arr.dtype();
    if dt.is_equiv_to(&dtype::<f32>(py)) {
        Some(true)
    } else if dt.is_equiv_to(&dtype::<f64>(py)) {
        Some(false)
    } else {
        None
    }
}

/// Resolve a pair of inputs to `f32` (`true`) or `f64` (`false`), rejecting
/// mixed `float32`/`float64` NumPy ndarray pairs instead of silently promoting.
#[inline(never)]
pub(crate) fn resolve_pair_f32_strict(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    name_a: &str,
    name_b: &str,
) -> PyResult<bool> {
    match (ndarray_is_f32_strict(py, a), ndarray_is_f32_strict(py, b)) {
        (Some(true), Some(true)) => Ok(true),
        (Some(false), Some(false)) => Ok(false),
        (Some(true), Some(false)) | (Some(false), Some(true)) => Err(crate::argument_err(format!(
            "{name_a} and {name_b} must have matching float32 or float64 dtypes"
        ))),
        _ => Ok(false),
    }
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
pub(crate) fn parse_pos_usize(val: StrictI64, name: &str) -> PyResult<usize> {
    let val = val.0;
    if val <= 0 {
        return Err(crate::argument_err(format!(
            "{name} must be >= 1, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| crate::argument_err(format!("{name} {val} overflows usize")))
}

#[inline(never)]
pub(crate) fn parse_nonneg_usize(val: StrictI64, name: &str) -> PyResult<usize> {
    let val = val.0;
    if val < 0 {
        return Err(crate::argument_err(format!(
            "{name} must be non-negative, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| crate::argument_err(format!("{name} {val} overflows usize")))
}

#[inline(never)]
pub(crate) fn parse_opt_nonneg_usize(
    val: Option<StrictI64>,
    name: &str,
) -> PyResult<Option<usize>> {
    match val {
        None => Ok(None),
        Some(v) => Ok(Some(parse_nonneg_usize(v, name)?)),
    }
}

#[inline(never)]
pub(crate) fn normalize_axis(axis: isize, ndim: usize, context: &str) -> PyResult<usize> {
    if ndim == 0 {
        return Err(crate::dimension_err(format!(
            "{context} requires at least a 1D array"
        )));
    }
    let nd = ndim as isize;
    let resolved = if axis < 0 { axis + nd } else { axis };
    if resolved < 0 || resolved >= nd {
        return Err(crate::argument_err(format!(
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
            crate::dimension_err(format!("{fn_name} leading dimensions overflow usize"))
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
        return Err(crate::dimension_err(format!(
            "expected at least 2D array ending in ({nlat}, {nlon}), got shape {shape:?}"
        )));
    }
    let nd = shape.len();
    if shape[nd - 2] != nlat || shape[nd - 1] != nlon {
        return Err(crate::dimension_err(format!(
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
        return Err(crate::dimension_err(format!(
            "{name} shape ({}, {}) does not match expected ({}, {})",
            actual.0, actual.1, expected.0, expected.1
        )));
    }
    Ok(())
}

// ============================================================================
// Contiguous Layout Copy Helpers (Parallel & Cache-Tiled)
// ============================================================================

const PAR_COPY_THRESHOLD: usize = 65_536;
const TILE_CONTIG: usize = 64;
const TILE_STRIDED: usize = 8;
const PAR_CHUNK_ELEMS: usize = 4_096;

#[derive(Copy, Clone)]
struct SendConstPtr<T>(*const T);
// SAFETY: Read-only view over a pinned NumPy buffer for the duration of the copy.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Read-only view over a pinned NumPy buffer for the duration of the copy.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    fn ptr(self) -> *const T {
        self.0
    }
}

#[derive(Copy, Clone)]
struct SendMutUninitPtr<T>(*mut MaybeUninit<T>);
// SAFETY: Callers partition output indices into strictly disjoint ranges or tiles.
unsafe impl<T: Send> Send for SendMutUninitPtr<T> {}
// SAFETY: Callers partition output indices into strictly disjoint ranges or tiles.
unsafe impl<T: Send> Sync for SendMutUninitPtr<T> {}
impl<T> SendMutUninitPtr<T> {
    #[inline]
    fn ptr(self) -> *mut MaybeUninit<T> {
        self.0
    }
}

fn run_copy_maybe_par<R: Send>(
    py: Option<Python<'_>>,
    total: usize,
    f: impl FnOnce(bool) -> R + Send,
) -> R {
    if total >= PAR_COPY_THRESHOLD {
        if let Some(py) = py {
            return crate::detach_scoped(py, || f(fullpos_core::active_rayon_threads() > 1));
        }
        let scoped = fullpos_core::current_scoped_threads();
        return fullpos_core::run_with_resolved(scoped, || {
            f(fullpos_core::active_rayon_threads() > 1)
        });
    }
    f(false)
}

#[inline]
fn is_ptr_aligned<T>(ptr: *const T) -> bool {
    (ptr as usize) % std::mem::align_of::<T>() == 0
}

#[inline]
unsafe fn read_elem<T: Copy>(ptr: *const T, aligned: bool) -> T {
    if aligned {
        // SAFETY: Caller guarantees `ptr` is aligned and valid for `T`.
        unsafe { *ptr }
    } else {
        // SAFETY: Caller guarantees `ptr` is valid for `size_of::<T>()` bytes.
        unsafe { ptr.read_unaligned() }
    }
}

#[inline]
unsafe fn copy_elems<T: Copy>(src: *const T, dst: *mut T, len: usize, aligned: bool) {
    if aligned {
        // SAFETY: Caller guarantees `src` is aligned and both ranges are valid & non-overlapping.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    } else {
        for i in 0..len {
            // SAFETY: Unaligned element copy within valid `len`-element range.
            unsafe { *dst.add(i) = src.add(i).read_unaligned() };
        }
    }
}

fn init_vec_chunks<T: Copy + Send + Sync>(
    total: usize,
    chunk_len: usize,
    use_par: bool,
    fill_chunk: impl Fn(usize, &mut [MaybeUninit<T>]) + Sync,
) -> Vec<T> {
    if total == 0 {
        return Vec::new();
    }
    let mut dst: Vec<T> = Vec::with_capacity(total);
    let uninit = &mut dst.spare_capacity_mut()[..total];
    par_chunks_mut(uninit, chunk_len, use_par, |start, chunk| {
        fill_chunk(start / chunk_len, chunk);
    });
    // SAFETY: `fill_chunk` initializes every slot in `0..total`.
    unsafe { dst.set_len(total) };
    dst
}

fn init_vec_strips<T: Copy + Send + Sync>(
    total: usize,
    n_strips: usize,
    use_par: bool,
    fill_strip: impl Fn(usize, SendMutUninitPtr<T>) + Sync,
) -> Vec<T> {
    if total == 0 {
        return Vec::new();
    }
    let mut dst: Vec<T> = Vec::with_capacity(total);
    let dst_ptr = SendMutUninitPtr(dst.spare_capacity_mut()[..total].as_mut_ptr());
    par_for_each_range_dyn(n_strips, 1, use_par, &|start, end| {
        for s in start..end {
            fill_strip(s, dst_ptr);
        }
    });
    // SAFETY: `fill_strip` partitions `0..total` into disjoint initialized strips.
    unsafe { dst.set_len(total) };
    dst
}

fn copy_contiguous_slice<T: Copy + Send + Sync>(
    src: *const T,
    len: usize,
    use_par: bool,
) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let aligned = is_ptr_aligned(src);
    if !use_par && aligned {
        // SAFETY: Caller guarantees `src` is valid and aligned for `len` contiguous `T` elements.
        return unsafe { std::slice::from_raw_parts(src, len) }.to_vec();
    }
    let src = SendConstPtr(src);
    let chunk_elems = PAR_CHUNK_ELEMS * 4;
    init_vec_chunks(len, chunk_elems, use_par, |ci, chunk| {
        let offset = ci * chunk_elems;
        // SAFETY: Disjoint chunks within `[0..len]` and valid source range.
        unsafe {
            copy_elems(
                src.ptr().add(offset),
                chunk.as_mut_ptr().cast::<T>(),
                chunk.len(),
                aligned,
            );
        }
    })
}

fn fill_scalar_vec<T: Copy + Send + Sync>(val: T, len: usize, use_par: bool) -> Vec<T> {
    if !use_par {
        return vec![val; len];
    }
    init_vec_chunks(len, PAR_CHUNK_ELEMS * 4, true, |_, chunk| {
        for slot in chunk {
            slot.write(val);
        }
    })
}

fn copy_1d_view<T: Copy + Send + Sync>(view: ArrayView1<'_, T>, use_par: bool) -> Vec<T> {
    let n = view.len();
    if n == 0 {
        return Vec::new();
    }
    let s0 = view.strides()[0];
    let src = SendConstPtr(view.as_ptr());
    let aligned = is_ptr_aligned(src.ptr());
    if s0 == 1 {
        return copy_contiguous_slice(src.ptr(), n, use_par);
    }
    if s0 == 0 {
        // SAFETY: `n > 0`, so `src.ptr()` points to the broadcast scalar.
        return fill_scalar_vec(unsafe { read_elem(src.ptr(), aligned) }, n, use_par);
    }
    init_vec_chunks(n, PAR_CHUNK_ELEMS, use_par, |ci, chunk| {
        let base = ci * PAR_CHUNK_ELEMS;
        for (k, slot) in chunk.iter_mut().enumerate() {
            // SAFETY: Index `base + k < n` is within the valid NumPy view.
            slot.write(unsafe { read_elem(src.ptr().offset((base + k) as isize * s0), aligned) });
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn copy_tiled_transpose_planes<T: Copy + Send + Sync>(
    src: SendConstPtr<T>,
    aligned: bool,
    total: usize,
    n_planes: usize,
    src_plane_stride: isize,
    dst_plane_stride: usize,
    nrows: usize,
    ncols: usize,
    col_stride: isize,
    dst_row_stride: usize,
    use_par: bool,
) -> Vec<T> {
    let n_rstrips = nrows.div_ceil(TILE_CONTIG);
    let n_strips = n_planes * n_rstrips;
    init_vec_strips(total, n_strips, use_par, |strip_idx, dst_ptr| {
        let plane = strip_idx / n_rstrips;
        let rt = strip_idx % n_rstrips;
        let r0 = rt * TILE_CONTIG;
        let nr = (r0 + TILE_CONTIG).min(nrows) - r0;
        let src_plane = plane as isize * src_plane_stride + r0 as isize;
        let dst_plane = plane * dst_plane_stride;
        let mut tile = [MaybeUninit::<T>::uninit(); TILE_CONTIG * TILE_STRIDED];

        for c0 in (0..ncols).step_by(TILE_STRIDED) {
            let nc = (c0 + TILE_STRIDED).min(ncols) - c0;
            for dc in 0..nc {
                // SAFETY: Column `c0 + dc` is unit-stride contiguous along `r0..r0+nr`.
                let col_ptr = unsafe {
                    src.ptr()
                        .offset(src_plane + (c0 + dc) as isize * col_stride)
                };
                for dr in 0..nr {
                    // SAFETY: `dr < nr` is within column `c0 + dc`.
                    tile[dr * TILE_STRIDED + dc]
                        .write(unsafe { read_elem(col_ptr.add(dr), aligned) });
                }
            }
            for dr in 0..nr {
                let dst_off = dst_plane + (r0 + dr) * dst_row_stride + c0;
                // SAFETY: Disjoint `(plane, r0+dr, c0..c0+nc)` output slice.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile.as_ptr().add(dr * TILE_STRIDED).cast::<T>(),
                        dst_ptr.ptr().add(dst_off).cast::<T>(),
                        nc,
                    );
                }
            }
        }
    })
}

fn copy_2d_row_major_view<T: Copy + Send + Sync>(
    view: ArrayView2<'_, T>,
    rows: usize,
    cols: usize,
    use_par: bool,
) -> Vec<T> {
    let total = view.len();
    if total == 0 {
        return Vec::new();
    }
    let strides = view.strides();
    let (sr, sc) = (strides[0], strides[1]);
    let src = SendConstPtr(view.as_ptr());
    let aligned = is_ptr_aligned(src.ptr());

    if sc == 1 {
        if sr == cols as isize {
            return copy_contiguous_slice(src.ptr(), total, use_par);
        }
        let chunk_rows = (PAR_CHUNK_ELEMS / cols.max(1)).max(1);
        let chunk_elems = chunk_rows * cols;
        return init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
            let r_start = ci * chunk_rows;
            let nr = chunk.len() / cols;
            for dr in 0..nr {
                // SAFETY: Each row `r_start + dr` has `cols` contiguous elements.
                unsafe {
                    copy_elems(
                        src.ptr().offset((r_start + dr) as isize * sr),
                        chunk.as_mut_ptr().add(dr * cols).cast::<T>(),
                        cols,
                        aligned,
                    );
                }
            }
        });
    }

    if sr == 1 {
        return copy_tiled_transpose_planes(
            src, aligned, total, 1, 0, 0, rows, cols, sc, cols, use_par,
        );
    }

    let chunk_rows = (PAR_CHUNK_ELEMS / cols.max(1)).max(1);
    let chunk_elems = chunk_rows * cols;
    init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
        let r_start = ci * chunk_rows;
        let nr = chunk.len() / cols;
        for dr in 0..nr {
            let r_off = (r_start + dr) as isize * sr;
            let dst_row = &mut chunk[dr * cols..(dr + 1) * cols];
            for (c, slot) in dst_row.iter_mut().enumerate() {
                // SAFETY: `(r_start + dr, c)` is within the valid NumPy view.
                slot.write(unsafe {
                    read_elem(src.ptr().offset(r_off + c as isize * sc), aligned)
                });
            }
        }
    })
}

fn copy_3d_row_major_view<T: Copy + Send + Sync>(
    view: ArrayView3<'_, T>,
    d0: usize,
    d1: usize,
    d2: usize,
    use_par: bool,
) -> Vec<T> {
    let total = view.len();
    if total == 0 {
        return Vec::new();
    }
    let strides = view.strides();
    let (s0, s1, s2) = (strides[0], strides[1], strides[2]);
    let src = SendConstPtr(view.as_ptr());
    let aligned = is_ptr_aligned(src.ptr());

    if s2 == 1 {
        if s1 == d2 as isize && s0 == (d1 * d2) as isize {
            return copy_contiguous_slice(src.ptr(), total, use_par);
        }
        let chunk_fibers = (PAR_CHUNK_ELEMS / d2.max(1)).max(1);
        let chunk_elems = chunk_fibers * d2;
        return init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
            let f_start = ci * chunk_fibers;
            let nf = chunk.len() / d2;
            for df in 0..nf {
                let fiber = f_start + df;
                let i0 = fiber / d1;
                let i1 = fiber % d1;
                // SAFETY: Each `(i0, i1, 0..d2)` fiber is contiguous.
                unsafe {
                    copy_elems(
                        src.ptr().offset(i0 as isize * s0 + i1 as isize * s1),
                        chunk.as_mut_ptr().add(df * d2).cast::<T>(),
                        d2,
                        aligned,
                    );
                }
            }
        });
    }

    if s1 == 1 {
        return copy_tiled_transpose_planes(
            src,
            aligned,
            total,
            d0,
            s0,
            d1 * d2,
            d1,
            d2,
            s2,
            d2,
            use_par,
        );
    }

    if s0 == 1 {
        return copy_tiled_transpose_planes(
            src,
            aligned,
            total,
            d1,
            s1,
            d2,
            d0,
            d2,
            s2,
            d1 * d2,
            use_par,
        );
    }

    let chunk_fibers = (PAR_CHUNK_ELEMS / d2.max(1)).max(1);
    let chunk_elems = chunk_fibers * d2;
    init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
        let f_start = ci * chunk_fibers;
        let nf = chunk.len() / d2;
        for df in 0..nf {
            let fiber = f_start + df;
            let i0 = fiber / d1;
            let i1 = fiber % d1;
            let base_off = i0 as isize * s0 + i1 as isize * s1;
            let dst_row = &mut chunk[df * d2..(df + 1) * d2];
            for (k, slot) in dst_row.iter_mut().enumerate() {
                // SAFETY: `(i0, i1, k)` is within the valid NumPy view.
                slot.write(unsafe {
                    read_elem(src.ptr().offset(base_off + k as isize * s2), aligned)
                });
            }
        }
    })
}

fn copy_nd_c_view<T: Copy + Send + Sync>(view: ArrayViewD<'_, T>, use_par: bool) -> Vec<T> {
    let shape = view.shape();
    let ndim = shape.len();
    let total = view.len();
    if total == 0 {
        return Vec::new();
    }
    match ndim {
        0 => {
            let ptr = view.as_ptr();
            // SAFETY: 0D array has exactly 1 element at `ptr`.
            return vec![unsafe { read_elem(ptr, is_ptr_aligned(ptr)) }];
        }
        1 => {
            if let Ok(v1) = view.clone().into_dimensionality::<numpy::ndarray::Ix1>() {
                return copy_1d_view(v1, use_par);
            }
        }
        2 => {
            if let Ok(v2) = view.clone().into_dimensionality::<numpy::ndarray::Ix2>() {
                return copy_2d_row_major_view(v2, shape[0], shape[1], use_par);
            }
        }
        3 => {
            if let Ok(v3) = view.clone().into_dimensionality::<numpy::ndarray::Ix3>() {
                return copy_3d_row_major_view(v3, shape[0], shape[1], shape[2], use_par);
            }
        }
        _ => {}
    }
    let strides = view.strides();
    let mut inner_contig = 1usize;
    let mut outer_ndim = ndim;
    while outer_ndim > 0 && strides[outer_ndim - 1] == inner_contig as isize {
        inner_contig *= shape[outer_ndim - 1];
        outer_ndim -= 1;
    }
    if outer_ndim == 0 {
        return copy_contiguous_slice(view.as_ptr(), total, use_par);
    }
    let outer_shape = &shape[..outer_ndim];
    let outer_strides = &strides[..outer_ndim];
    let src = SendConstPtr(view.as_ptr());
    let aligned = is_ptr_aligned(src.ptr());
    let chunk_outer = (PAR_CHUNK_ELEMS / inner_contig.max(1)).max(1);
    let chunk_elems = chunk_outer * inner_contig;

    init_vec_chunks(total, chunk_elems, use_par, |ci, chunk| {
        let start_outer = ci * chunk_outer;
        let n_outer = chunk.len() / inner_contig;
        let mut idx_stack = [0usize; 32];
        let mut idx_heap = if outer_ndim > 32 {
            vec![0usize; outer_ndim]
        } else {
            Vec::new()
        };
        let idx: &mut [usize] = if outer_ndim <= 32 {
            &mut idx_stack[..outer_ndim]
        } else {
            &mut idx_heap
        };
        let mut rem = start_outer;
        let mut off = 0isize;
        for d in (0..outer_ndim).rev() {
            let dim = outer_shape[d];
            let coord = rem % dim;
            rem /= dim;
            idx[d] = coord;
            off += coord as isize * outer_strides[d];
        }
        for step in 0..n_outer {
            if inner_contig == 1 {
                // SAFETY: `off` points to a valid element within the NumPy view.
                chunk[step].write(unsafe { read_elem(src.ptr().offset(off), aligned) });
            } else {
                // SAFETY: `inner_contig` elements starting at `off` are contiguous.
                unsafe {
                    copy_elems(
                        src.ptr().offset(off),
                        chunk.as_mut_ptr().add(step * inner_contig).cast::<T>(),
                        inner_contig,
                        aligned,
                    );
                }
            }
            if step + 1 < n_outer {
                for d in (0..outer_ndim).rev() {
                    idx[d] += 1;
                    off += outer_strides[d];
                    if idx[d] < outer_shape[d] {
                        break;
                    }
                    off -= outer_shape[d] as isize * outer_strides[d];
                    idx[d] = 0;
                }
            }
        }
    })
}

#[inline]
fn is_bool_type<T>() -> bool {
    std::any::type_name::<T>() == "bool"
}

#[inline]
pub(crate) fn all_bool_bytes_canonical(arr: &Bound<'_, PyUntypedArray>) -> bool {
    let nelem = arr.len();
    if nelem == 0 {
        return true;
    }
    if !arr.is_c_contiguous() && !arr.is_fortran_contiguous() {
        return false;
    }
    // SAFETY: `arr` is non-empty and C- or F-contiguous, pinned for `py`.
    let ptr = unsafe { (*arr.as_array_ptr()).fields.data.cast::<u8>() };
    if ptr.is_null() {
        return false;
    }
    // SAFETY: `ptr` is non-null and valid for `nelem` contiguous bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, nelem) };
    bytes.iter().all(|&b| b <= 1)
}

unsafe fn copy_nd_erased_as<T: Copy + Send + Sync, W: Copy + Send + Sync>(
    view: ArrayViewD<'_, T>,
    use_par: bool,
) -> Vec<T> {
    if view.is_empty() {
        return Vec::new();
    }
    let strides = view.strides();
    let is_bool = is_bool_type::<T>();
    if strides.iter().any(|&s| s < 0)
        || !(view.as_ptr() as usize).is_multiple_of(std::mem::align_of::<W>())
    {
        if is_bool {
            return copy_raw_bytes_from_ptr::<T>(
                None,
                view.as_ptr().cast::<u8>(),
                view.shape(),
                strides,
            );
        }
        return copy_nd_c_view(view, use_par);
    }
    let mut stack_strides = [0usize; 8];
    let heap_strides: Vec<usize>;
    let strides_usize: &[usize] = if strides.len() <= stack_strides.len() {
        for (dst, &src) in stack_strides.iter_mut().zip(strides.iter()) {
            *dst = src as usize;
        }
        &stack_strides[..strides.len()]
    } else {
        heap_strides = strides.iter().map(|&s| s as usize).collect();
        heap_strides.as_slice()
    };
    let shape_builder = IxDyn(view.shape()).strides(IxDyn(strides_usize));
    // SAFETY: Caller verified `size_of::<T>() == size_of::<W>()`,
    // `align_of::<T>() == align_of::<W>()`, `!needs_drop::<T>()`,
    // all strides are non-negative, and `view`'s buffer is valid for `shape_builder`.
    let w_view: ArrayViewD<'_, W> =
        unsafe { ArrayViewD::from_shape_ptr(shape_builder, view.as_ptr().cast::<W>()) };
    let mut w_vec = std::mem::ManuallyDrop::new(copy_nd_c_view(w_view, use_par));
    if is_bool {
        // SAFETY: When `T` is `bool`, `W` is `u8` (1-byte, 1-byte aligned).
        // Normalize non-{0, 1} bytes before reconstructing `Vec<bool>`.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(w_vec.as_mut_ptr().cast::<u8>(), w_vec.len()) };
        for b in bytes {
            *b = u8::from(*b != 0);
        }
    }
    // SAFETY: Same size, alignment, and allocator layout between `W` and `T`.
    unsafe {
        Vec::from_raw_parts(
            w_vec.as_mut_ptr().cast::<T>(),
            w_vec.len(),
            w_vec.capacity(),
        )
    }
}

fn copy_nd_c_width_erased<T: Copy + Send + Sync>(view: ArrayViewD<'_, T>, use_par: bool) -> Vec<T> {
    let sz = std::mem::size_of::<T>();
    let al = std::mem::align_of::<T>();
    if !std::mem::needs_drop::<T>() && sz == al {
        match sz {
            // SAFETY: Size and alignment match `u8` and `T` is `Copy`.
            1 => return unsafe { copy_nd_erased_as::<T, u8>(view, use_par) },
            // SAFETY: Size and alignment match `u32` and `T` is `Copy`.
            4 => return unsafe { copy_nd_erased_as::<T, u32>(view, use_par) },
            // SAFETY: Size and alignment match `u64` and `T` is `Copy`.
            8 => return unsafe { copy_nd_erased_as::<T, u64>(view, use_par) },
            _ => {}
        }
    }
    copy_nd_c_view(view, use_par)
}

#[inline(never)]
fn is_untyped_aligned_strict_layout(
    arr: &Bound<'_, PyUntypedArray>,
    elem_size: usize,
    elem_align: usize,
) -> bool {
    if arr.is_empty() || elem_size == 0 || elem_align == 0 {
        return false;
    }
    // SAFETY: `arr` is a valid non-empty `PyUntypedArray`; reading `fields.data` is valid.
    let ptr = unsafe { (*arr.as_array_ptr()).fields.data.cast::<u8>() };
    if ptr.is_null() || !(ptr as usize).is_multiple_of(elem_align) {
        return false;
    }
    let Ok(elem_size_isize) = isize::try_from(elem_size) else {
        return false;
    };
    let shape = arr.shape();
    let strides = arr.strides();
    // Verify byte-stride divisibility on every active axis so rust-numpy `as_array()`
    // integer division never truncates sub-element structured strides.
    if elem_size.is_power_of_two() {
        let mask = elem_size_isize - 1;
        shape
            .iter()
            .zip(strides.iter())
            .all(|(&dim, &st)| dim <= 1 || (st & mask) == 0)
    } else {
        shape
            .iter()
            .zip(strides.iter())
            .all(|(&dim, &st)| dim <= 1 || st % elem_size_isize == 0)
    }
}

#[inline]
pub(crate) fn is_untyped_aligned_strict<T>(arr: &Bound<'_, PyUntypedArray>) -> bool {
    is_untyped_aligned_strict_layout(arr, std::mem::size_of::<T>(), std::mem::align_of::<T>())
}

#[inline]
pub(crate) fn can_borrow_contiguous<T>(arr: &Bound<'_, PyUntypedArray>, contig_ok: bool) -> bool {
    contig_ok
        && !arr.is_empty()
        && is_untyped_aligned_strict::<T>(arr)
        && (!is_bool_type::<T>() || all_bool_bytes_canonical(arr))
}

#[inline]
pub(crate) fn read_0d_scalar<T: Element + Copy>(arr: &Bound<'_, PyUntypedArray>) -> PyResult<T> {
    if arr.is_empty() {
        return Err(crate::argument_err("0D scalar array is empty".to_string()));
    }
    // SAFETY: `arr` is a valid non-empty `PyUntypedArray` bound to `py`; reading `fields.data` is valid.
    let ptr = unsafe { (*arr.as_array_ptr()).fields.data.cast::<T>() };
    if ptr.is_null() {
        return Err(crate::argument_err(
            "0D scalar array data pointer is null".to_string(),
        ));
    }
    // SAFETY: `ptr` points to a valid `T` element; `read_unaligned` supports arbitrary alignment.
    Ok(unsafe { std::ptr::read_unaligned(ptr) })
}

fn copy_byte_strided_from_ptr<T: Copy + Send + Sync>(
    py: Option<Python<'_>>,
    ptr: *const u8,
    shape: &[usize],
    byte_strides: &[isize],
) -> Vec<T> {
    let total: usize = shape.iter().product();
    if total == 0 {
        return Vec::new();
    }
    let src = SendConstPtr(ptr);
    let ndim = shape.len();
    run_copy_maybe_par(py, total, |use_par| {
        if ndim == 0 {
            // SAFETY: 0D array has 1 element at `src.ptr()`.
            return vec![unsafe { std::ptr::read_unaligned(src.ptr().cast::<T>()) }];
        }
        init_vec_chunks(total, PAR_CHUNK_ELEMS, use_par, |ci, chunk| {
            let start = ci * PAR_CHUNK_ELEMS;
            let mut idx_stack = [0usize; 32];
            let mut idx_heap = if ndim > 32 {
                vec![0usize; ndim]
            } else {
                Vec::new()
            };
            let idx: &mut [usize] = if ndim <= 32 {
                &mut idx_stack[..ndim]
            } else {
                &mut idx_heap
            };
            let mut rem = start;
            let mut off = 0isize;
            for d in (0..ndim).rev() {
                let dim = shape[d];
                let coord = rem % dim;
                rem /= dim;
                idx[d] = coord;
                off += coord as isize * byte_strides[d];
            }
            let n = chunk.len();
            for (step, slot) in chunk.iter_mut().enumerate() {
                // SAFETY: `off` points to a valid element inside the caller buffer.
                slot.write(unsafe { std::ptr::read_unaligned(src.ptr().offset(off).cast::<T>()) });
                if step + 1 < n {
                    for d in (0..ndim).rev() {
                        idx[d] += 1;
                        off += byte_strides[d];
                        if idx[d] < shape[d] {
                            break;
                        }
                        off -= shape[d] as isize * byte_strides[d];
                        idx[d] = 0;
                    }
                }
            }
        })
    })
}

#[inline]
fn is_c_contiguous_byte_strides(shape: &[usize], byte_strides: &[isize]) -> bool {
    if shape.len() != byte_strides.len() {
        return false;
    }
    let mut expected: isize = 1;
    for (&dim, &st) in shape.iter().rev().zip(byte_strides.iter().rev()) {
        if dim > 1 && st != expected {
            return false;
        }
        let Ok(dim_isize) = isize::try_from(dim) else {
            return false;
        };
        let Some(next) = expected.checked_mul(dim_isize) else {
            return false;
        };
        expected = next;
    }
    true
}

fn copy_bool_bytes_normalized(
    py: Option<Python<'_>>,
    ptr: *const u8,
    shape: &[usize],
    byte_strides: &[isize],
) -> Vec<u8> {
    const BOOL_PAR_BYTES: usize = PAR_COPY_THRESHOLD * 8;
    let total: usize = shape.iter().product();
    if total == 0 {
        return Vec::new();
    }
    if is_c_contiguous_byte_strides(shape, byte_strides) {
        if total < BOOL_PAR_BYTES {
            // SAFETY: `shape` and `byte_strides` describe `total` C-contiguous bytes starting at `ptr`.
            let src_bytes = unsafe { std::slice::from_raw_parts(ptr, total) };
            return src_bytes.iter().map(|&b| u8::from(b != 0)).collect();
        }
        let src = SendConstPtr(ptr);
        return run_copy_maybe_par(py, total, |use_par| {
            init_vec_chunks(total, PAR_CHUNK_ELEMS * 4, use_par, |ci, chunk| {
                let off = ci * (PAR_CHUNK_ELEMS * 4);
                // SAFETY: `off + chunk.len() <= total` stays within the pinned source array.
                let slice = unsafe { std::slice::from_raw_parts(src.ptr().add(off), chunk.len()) };
                for (slot, &b) in chunk.iter_mut().zip(slice.iter()) {
                    slot.write(u8::from(b != 0));
                }
            })
        });
    }
    if shape.len() == 1 {
        let n = shape[0];
        let s0 = byte_strides[0];
        if n < BOOL_PAR_BYTES {
            return (0..n)
                .map(|i| {
                    // SAFETY: `i < n` and `ptr` is valid for all strided offsets in `shape`.
                    let b = unsafe { *ptr.offset(i as isize * s0) };
                    u8::from(b != 0)
                })
                .collect();
        }
        let src = SendConstPtr(ptr);
        return run_copy_maybe_par(py, n, |use_par| {
            init_vec_chunks(n, PAR_CHUNK_ELEMS * 4, use_par, |ci, chunk| {
                let base = ci * (PAR_CHUNK_ELEMS * 4);
                for (k, slot) in chunk.iter_mut().enumerate() {
                    // SAFETY: `base + k < n` and `ptr` is valid for all strided offsets in `shape`.
                    let b = unsafe { *src.ptr().offset((base + k) as isize * s0) };
                    slot.write(u8::from(b != 0));
                }
            })
        });
    }
    let mut bytes = copy_byte_strided_from_ptr::<u8>(py, ptr, shape, byte_strides);
    for b in &mut bytes {
        *b = u8::from(*b != 0);
    }
    bytes
}

fn copy_raw_bytes_from_ptr<T: Copy + Send + Sync>(
    py: Option<Python<'_>>,
    ptr: *const u8,
    shape: &[usize],
    byte_strides: &[isize],
) -> Vec<T> {
    if is_bool_type::<T>() {
        debug_assert_eq!(std::mem::size_of::<T>(), 1);
        debug_assert_eq!(std::mem::align_of::<T>(), 1);
        let bytes = copy_bool_bytes_normalized(py, ptr, shape, byte_strides);
        let mut md = std::mem::ManuallyDrop::new(bytes);
        // SAFETY: `T` is `bool` (size 1, align 1) and every byte was normalized to `0` or `1`.
        return unsafe {
            Vec::from_raw_parts(md.as_mut_ptr().cast::<T>(), md.len(), md.capacity())
        };
    }
    copy_byte_strided_from_ptr(py, ptr, shape, byte_strides)
}

fn copy_bytes_strided<T: Copy + Send + Sync>(
    py: Option<Python<'_>>,
    arr: &Bound<'_, PyUntypedArray>,
    shape: &[usize],
    byte_strides: &[isize],
) -> Vec<T> {
    if arr.is_empty() {
        return Vec::new();
    }
    // SAFETY: `arr` is non-empty; reading `fields.data` is valid for `py`.
    let ptr = unsafe { (*arr.as_array_ptr()).fields.data.cast::<u8>() };
    copy_raw_bytes_from_ptr(py, ptr, shape, byte_strides)
}

fn copy_strided_or_view<'a, T: Element + Copy + Send + Sync + 'a>(
    py: Option<Python<'_>>,
    arr: &Bound<'_, PyUntypedArray>,
    shape: &[usize],
    byte_strides: &[isize],
    total: usize,
    make_view: impl FnOnce() -> ArrayViewD<'a, T>,
) -> Vec<T> {
    if is_bool_type::<T>() || !is_untyped_aligned_strict::<T>(arr) {
        return copy_bytes_strided::<T>(py, arr, shape, byte_strides);
    }
    let view = make_view();
    run_copy_maybe_par(py, total, |use_par| copy_nd_c_width_erased(view, use_par))
}

pub(crate) fn copy_1d_c<T: Element + Copy + Send + Sync>(
    py: Python<'_>,
    ro: &PyReadonlyArray1<'_, T>,
) -> Vec<T> {
    copy_strided_or_view(
        Some(py),
        ro.as_untyped(),
        ro.shape(),
        ro.strides(),
        ro.len(),
        || ro.as_array().into_dyn(),
    )
}

fn copy_2d_f<T: Element + Copy + Send + Sync>(
    py: Python<'_>,
    ro: &PyReadonlyArray2<'_, T>,
    rows: usize,
    cols: usize,
) -> Vec<T> {
    let st = ro.strides();
    copy_strided_or_view(
        Some(py),
        ro.as_untyped(),
        &[cols, rows],
        &[st[1], st[0]],
        rows.saturating_mul(cols),
        || ro.as_array().reversed_axes().into_dyn(),
    )
}

fn copy_3d_f<T: Element + Copy + Send + Sync>(
    py: Python<'_>,
    ro: &PyReadonlyArray3<'_, T>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> Vec<T> {
    let st = ro.strides();
    copy_strided_or_view(
        Some(py),
        ro.as_untyped(),
        &[d2, d1, d0],
        &[st[2], st[1], st[0]],
        d0.saturating_mul(d1).saturating_mul(d2),
        || ro.as_array().permuted_axes([2, 1, 0]).into_dyn(),
    )
}

pub(crate) fn copy_nd_c<T: Element + Copy + Send + Sync>(
    py: Python<'_>,
    ro: &PyReadonlyArrayDyn<'_, T>,
) -> Vec<T> {
    copy_strided_or_view(
        Some(py),
        ro.as_untyped(),
        ro.shape(),
        ro.strides(),
        ro.len(),
        || ro.as_array(),
    )
}

pub(crate) fn copy_2d_row_major<T: Element + Copy + Send + Sync>(
    ro: &PyReadonlyArray2<'_, T>,
    rows: usize,
    cols: usize,
) -> Vec<T> {
    copy_strided_or_view(
        Some(ro.py()),
        ro.as_untyped(),
        ro.shape(),
        ro.strides(),
        rows.saturating_mul(cols),
        || ro.as_array().into_dyn(),
    )
}

pub(crate) fn copy_3d_row_major<T: Element + Copy + Send + Sync>(
    ro: &PyReadonlyArray3<'_, T>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> Vec<T> {
    copy_strided_or_view(
        Some(ro.py()),
        ro.as_untyped(),
        ro.shape(),
        ro.strides(),
        d0.saturating_mul(d1).saturating_mul(d2),
        || ro.as_array().into_dyn(),
    )
}

// ============================================================================
// Typed Array Borrowing & Coercion
// ============================================================================

#[inline]
fn finish_1d<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    arr: &Bound<'py, PyArray1<T>>,
) -> Buf1D<'py, T> {
    let ro = arr.readonly();
    if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous()) && ro.as_slice().is_ok()
    {
        Buf1D::Borrowed(ro)
    } else {
        Buf1D::Owned(copy_1d_c(py, &ro))
    }
}

pub(crate) fn borrow_1d<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf1D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        return Ok(finish_1d(py, arr));
    }
    check_nonbool_ndim_eq(obj, dtype_name, 1, name)?;
    let conv = coerce_contiguous_ndim(py, obj, dtype_name, 1, name, false)?;
    let arr = conv.cast::<PyArray1<T>>()?;
    Ok(finish_1d(py, arr))
}

#[inline]
fn finish_2d_c<'py, T: Element + Copy + Send + Sync>(
    _py: Python<'py>,
    arr: &Bound<'py, PyArray2<T>>,
) -> Buf2D<'py, T> {
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    let ro = arr.readonly();
    // NOTE: rust-numpy's `ro.as_slice()` returns `Ok` for BOTH C- and F-contiguous
    // arrays; guard with `arr.is_c_contiguous()` so Fortran-ordered inputs are never
    // borrowed in transposed storage order.
    if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous()) && ro.as_slice().is_ok()
    {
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

pub(crate) fn borrow_2d_c<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf2D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        return Ok(finish_2d_c(py, arr));
    }
    check_nonbool_ndim_eq(obj, dtype_name, 2, name)?;
    let conv = coerce_contiguous_ndim(py, obj, dtype_name, 2, name, false)?;
    let arr = conv.cast::<PyArray2<T>>()?;
    Ok(finish_2d_c(py, arr))
}

pub(crate) fn borrow_2d_c_checked<'py, T: Element + Copy + Send + Sync>(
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

pub(crate) fn borrow_opt_2d_c_checked<'py, T: Element + Copy + Send + Sync>(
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
fn finish_2d_fortran<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    arr: &Bound<'py, PyArray2<T>>,
) -> Buf2D<'py, T> {
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    let ro = arr.readonly();
    if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_fortran_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf2D::Borrowed {
            arr: ro,
            nrows,
            ncols,
        }
    } else {
        Buf2D::Owned {
            data: copy_2d_f(py, &ro, nrows, ncols),
            nrows,
            ncols,
        }
    }
}

pub(crate) fn borrow_2d_fortran<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf2D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        return Ok(finish_2d_fortran(py, arr));
    }
    check_nonbool_ndim_eq(obj, dtype_name, 2, name)?;
    let conv = coerce_contiguous_ndim(py, obj, dtype_name, 2, name, true)?;
    let arr = conv.cast::<PyArray2<T>>()?;
    Ok(finish_2d_fortran(py, arr))
}

#[inline]
fn finish_3d_fortran<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    arr: &Bound<'py, PyArray3<T>>,
) -> Buf3D<'py, T> {
    let s = arr.shape();
    let shape = (s[0], s[1], s[2]);
    let ro = arr.readonly();
    if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_fortran_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf3D::Borrowed { arr: ro, shape }
    } else {
        Buf3D::Owned {
            data: copy_3d_f(py, &ro, shape.0, shape.1, shape.2),
            shape,
        }
    }
}

pub(crate) fn borrow_3d_fortran<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<Buf3D<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        return Ok(finish_3d_fortran(py, arr));
    }
    check_nonbool_ndim_eq(obj, dtype_name, 3, name)?;
    let conv = coerce_contiguous_ndim(py, obj, dtype_name, 3, name, true)?;
    let arr = conv.cast::<PyArray3<T>>()?;
    Ok(finish_3d_fortran(py, arr))
}

#[inline]
fn finish_nd_c<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    arr: &Bound<'py, PyArrayDyn<T>>,
) -> BufND<'py, T> {
    let shape = arr.shape().to_vec();
    let ro = arr.readonly();
    if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous()) && ro.as_slice().is_ok()
    {
        BufND::Borrowed { arr: ro, shape }
    } else {
        BufND::Owned {
            data: copy_nd_c(py, &ro),
            shape,
        }
    }
}

pub(crate) fn borrow_nd_c<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<BufND<'py, T>> {
    if let Ok(arr) = obj.cast::<PyArrayDyn<T>>() {
        return Ok(finish_nd_c(py, arr));
    }
    let conv = coerce_contiguous_dyn(py, obj, dtype_name, name)?;
    let arr = conv.cast::<PyArrayDyn<T>>()?;
    Ok(finish_nd_c(py, arr))
}

pub(crate) fn borrow_nd_c_min_ndim<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    min_ndim: usize,
    name: &str,
) -> PyResult<BufND<'py, T>> {
    check_nonbool_ndim_min(obj, dtype_name, min_ndim, name)?;
    let buf = borrow_nd_c::<T>(py, obj, name, dtype_name)?;
    if buf.shape().len() < min_ndim {
        return Err(value_err(format!(
            "{name} expects at least a {min_ndim}D array, got {}D",
            buf.shape().len()
        )));
    }
    Ok(buf)
}

pub(crate) fn borrow_opt_nd_c<'py, T: Element + Copy + Send + Sync>(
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

#[inline]
fn finish_1d_or_2d_arr1<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    arr: &Bound<'py, PyArray1<T>>,
) -> (bool, usize, usize, Buf1Or2D<'py, T>) {
    let len = arr.shape()[0];
    let ro = arr.readonly();
    let buf = if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf1Or2D::Borrowed1(ro)
    } else {
        Buf1Or2D::Owned(copy_1d_c(py, &ro))
    };
    (false, len, 1, buf)
}

#[inline]
fn finish_1d_or_2d_arr2<'py, T: Element + Copy + Send + Sync>(
    arr: &Bound<'py, PyArray2<T>>,
) -> (bool, usize, usize, Buf1Or2D<'py, T>) {
    let s = arr.shape();
    let ro = arr.readonly();
    let buf = if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf1Or2D::Borrowed2(ro)
    } else {
        Buf1Or2D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
    };
    (true, s[0], s[1], buf)
}

pub(crate) fn borrow_1d_or_2d<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(bool, usize, usize, Buf1Or2D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        return Ok(finish_1d_or_2d_arr1(py, arr));
    }
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        return Ok(finish_1d_or_2d_arr2(arr));
    }
    check_nonbool_ndim_range(obj, dtype_name, 1, 2, name)?;
    let conv = coerce_contiguous_dyn(py, obj, dtype_name, name)?;
    let ndim = conv.cast::<PyUntypedArray>()?.ndim();
    match ndim {
        1 => Ok(finish_1d_or_2d_arr1(py, conv.cast::<PyArray1<T>>()?)),
        2 => Ok(finish_1d_or_2d_arr2(conv.cast::<PyArray2<T>>()?)),
        _ => Err(crate::dimension_err(format!(
            "{name} must be a 1D or 2D array, got {ndim}D"
        ))),
    }
}

#[inline]
fn finish_2d_or_3d_arr2<'py, T: Element + Copy + Send + Sync>(
    arr: &Bound<'py, PyArray2<T>>,
) -> (bool, usize, usize, usize, Buf2Or3D<'py, T>) {
    let s = arr.shape();
    let ro = arr.readonly();
    let buf = if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf2Or3D::Borrowed2(ro)
    } else {
        Buf2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
    };
    (false, s[0], s[1], 1, buf)
}

#[inline]
fn finish_2d_or_3d_arr3<'py, T: Element + Copy + Send + Sync>(
    arr: &Bound<'py, PyArray3<T>>,
) -> (bool, usize, usize, usize, Buf2Or3D<'py, T>) {
    let s = arr.shape();
    let ro = arr.readonly();
    let buf = if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf2Or3D::Borrowed3(ro)
    } else {
        Buf2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2]))
    };
    (true, s[0], s[1], s[2], buf)
}

pub(crate) fn borrow_2d_or_3d<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(bool, usize, usize, usize, Buf2Or3D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        return Ok(finish_2d_or_3d_arr2(arr));
    }
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        return Ok(finish_2d_or_3d_arr3(arr));
    }
    check_nonbool_ndim_range(obj, dtype_name, 2, 3, name)?;
    let conv = coerce_contiguous_dyn(py, obj, dtype_name, name)?;
    let ndim = conv.cast::<PyUntypedArray>()?.ndim();
    match ndim {
        2 => Ok(finish_2d_or_3d_arr2(conv.cast::<PyArray2<T>>()?)),
        3 => Ok(finish_2d_or_3d_arr3(conv.cast::<PyArray3<T>>()?)),
        _ => Err(crate::dimension_err(format!(
            "{name} must be 2D (ncol, nlev) or 3D (n_outer, nlev, n_inner), got {ndim}D"
        ))),
    }
}

#[inline]
fn finish_123_arr1<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    arr: &Bound<'py, PyArray1<T>>,
) -> (usize, usize, usize, usize, Buf1Or2Or3D<'py, T>) {
    let n = arr.shape()[0];
    let ro = arr.readonly();
    let buf = if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf1Or2Or3D::Borrowed1(ro)
    } else {
        Buf1Or2Or3D::Owned(copy_1d_c(py, &ro))
    };
    (1, 1, n, 1, buf)
}

#[inline]
fn finish_123_arr2<'py, T: Element + Copy + Send + Sync>(
    arr: &Bound<'py, PyArray2<T>>,
) -> (usize, usize, usize, usize, Buf1Or2Or3D<'py, T>) {
    let s = arr.shape();
    let ro = arr.readonly();
    let buf = if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf1Or2Or3D::Borrowed2(ro)
    } else {
        Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, s[0], s[1]))
    };
    (2, s[0], s[1], 1, buf)
}

#[inline]
fn finish_123_arr3<'py, T: Element + Copy + Send + Sync>(
    arr: &Bound<'py, PyArray3<T>>,
) -> (usize, usize, usize, usize, Buf1Or2Or3D<'py, T>) {
    let s = arr.shape();
    let ro = arr.readonly();
    let buf = if can_borrow_contiguous::<T>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf1Or2Or3D::Borrowed3(ro)
    } else {
        Buf1Or2Or3D::Owned(copy_3d_row_major(&ro, s[0], s[1], s[2]))
    };
    (3, s[0], s[1], s[2], buf)
}

pub(crate) fn borrow_1_2_3d<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dtype_name: &str,
) -> PyResult<(usize, usize, usize, usize, Buf1Or2Or3D<'py, T>)> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>() {
        return Ok(finish_123_arr1(py, arr));
    }
    if let Ok(arr) = obj.cast::<PyArray2<T>>() {
        return Ok(finish_123_arr2(arr));
    }
    if let Ok(arr) = obj.cast::<PyArray3<T>>() {
        return Ok(finish_123_arr3(arr));
    }
    check_nonbool_ndim_range(obj, dtype_name, 1, 3, name)?;
    let conv = coerce_contiguous_dyn(py, obj, dtype_name, name)?;
    let ndim = conv.cast::<PyUntypedArray>()?.ndim();
    match ndim {
        1 => Ok(finish_123_arr1(py, conv.cast::<PyArray1<T>>()?)),
        2 => Ok(finish_123_arr2(conv.cast::<PyArray2<T>>()?)),
        3 => Ok(finish_123_arr3(conv.cast::<PyArray3<T>>()?)),
        _ => Err(crate::dimension_err(format!(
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
pub(crate) fn borrow_float_2d_or_3d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    use_f32: bool,
) -> PyResult<(bool, usize, usize, usize, FloatBuf2Or3D<'py>)> {
    if use_f32 {
        let (is_3d, d0, d1, d2, buf) = borrow_2d_or_3d::<f32>(py, obj, name, "float32")?;
        Ok((is_3d, d0, d1, d2, FloatBuf2Or3D::F32(buf)))
    } else {
        let (is_3d, d0, d1, d2, buf) = borrow_2d_or_3d::<f64>(py, obj, name, "float64")?;
        Ok((is_3d, d0, d1, d2, FloatBuf2Or3D::F64(buf)))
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

#[inline(never)]
pub(crate) fn borrow_opt_float_nd_c<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
) -> PyResult<Option<FloatBufND<'py>>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let use_f32 = is_f32_array(py, val);
    Ok(Some(borrow_float_nd_c(py, val, name, use_f32)?))
}

// ============================================================================
// Specialized Mask & Integer Index Borrows
// ============================================================================

#[inline]
fn finish_bool_mask_1d<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyArray1<bool>>,
    expected_len: usize,
    msg: &str,
) -> PyResult<BufBoolMask<'py>> {
    if arr.len() != expected_len {
        return Err(crate::dimension_err(format!(
            "{msg} {expected_len}, got {}",
            arr.len()
        )));
    }
    let ro = arr.readonly();
    if can_borrow_contiguous::<bool>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Ok(BufBoolMask::Borrowed1(ro))
    } else {
        Ok(BufBoolMask::Owned(copy_1d_c(py, &ro)))
    }
}

#[inline]
fn finish_bool_mask_2d<'py>(
    arr: &Bound<'py, PyArray2<bool>>,
    nfields: usize,
    nsrc: usize,
    name: &str,
) -> PyResult<BufBoolMask<'py>> {
    let s = arr.shape();
    if s[0] != nfields || s[1] != nsrc {
        return Err(crate::dimension_err(format!(
            "2D {name} must have shape ({nfields}, {nsrc}), got ({}, {})",
            s[0], s[1]
        )));
    }
    let ro = arr.readonly();
    if can_borrow_contiguous::<bool>(arr.as_untyped(), arr.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Ok(BufBoolMask::Borrowed2(ro))
    } else {
        Ok(BufBoolMask::Owned(copy_2d_row_major(&ro, nfields, nsrc)))
    }
}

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
    let msg = format!("{name} must have length");
    if let Ok(arr) = val.cast::<PyArray1<bool>>() {
        return Ok(Some(finish_bool_mask_1d(py, arr, expected_len, &msg)?));
    }
    if let Ok(arr) = val.cast::<PyArrayDyn<bool>>() {
        if arr.len() != expected_len {
            return Err(crate::dimension_err(format!(
                "{name} must have length {expected_len}, got {}",
                arr.len()
            )));
        }
        let ro = arr.readonly();
        return Ok(Some(BufBoolMask::Owned(copy_nd_c(py, &ro))));
    }
    let coerced = coerce_contiguous_labeled(py, val, "bool", false, Some(name))?;
    let flat = coerced.call_method1("reshape", (-1_i32,))?;
    let arr = flat.cast::<PyArray1<bool>>()?;
    Ok(Some(finish_bool_mask_1d(py, arr, expected_len, &msg)?))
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
    let msg_1d = format!("1D {name} must have length");
    if let Ok(arr) = val.cast::<PyArray1<bool>>() {
        return Ok(Some(finish_bool_mask_1d(py, arr, nsrc, &msg_1d)?));
    }
    if let Ok(arr) = val.cast::<PyArray2<bool>>() {
        return Ok(Some(finish_bool_mask_2d(arr, nfields, nsrc, name)?));
    }
    let coerced = coerce_contiguous_labeled(py, val, "bool", false, Some(name))?;
    let ndim = coerced.cast::<PyUntypedArray>()?.ndim();
    match ndim {
        1 => Ok(Some(finish_bool_mask_1d(
            py,
            coerced.cast::<PyArray1<bool>>()?,
            nsrc,
            &msg_1d,
        )?)),
        2 => Ok(Some(finish_bool_mask_2d(
            coerced.cast::<PyArray2<bool>>()?,
            nfields,
            nsrc,
            name,
        )?)),
        _ => Err(crate::dimension_err(format!(
            "{name} must be 1D or 2D, got {ndim}D"
        ))),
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
    Err(crate::dimension_err(format!(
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
            return Err(crate::dimension_err(format!(
                "{label} must be a 1D array, got {}D",
                arr.ndim()
            )));
        }
        let dt = arr.dtype();
        let kind: String = dt.getattr("kind")?.extract()?;
        if kind != "i" && kind != "u" {
            return Err(crate::argument_err(format!(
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
                return Err(crate::argument_err(format!(
                    "{label} must be an integer array, got bool"
                )));
            }
        }
    }
    let np = py.import("numpy")?;
    let arr_obj = np.call_method1("asarray", (obj,))?;
    let arr = arr_obj
        .cast::<PyUntypedArray>()
        .map_err(|_| crate::argument_err(format!("{label} must be a 1D integer array")))?;
    if arr.ndim() != 1 {
        return Err(crate::dimension_err(format!(
            "{label} must be a 1D array, got {}D",
            arr.ndim()
        )));
    }
    let dt = arr.dtype();
    let kind: String = dt.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" {
        return Err(crate::argument_err(format!(
            "{label} must be an integer array, got dtype {dt}"
        )));
    }
    Ok(Some(arr_obj))
}

fn signed_slice_to_nonneg_usize<T: Copy + Into<i64> + std::fmt::Display>(
    slice: &[T],
    label: &str,
    allow_zero: bool,
) -> PyResult<Vec<usize>> {
    let mut out = Vec::with_capacity(slice.len());
    for (idx, &raw) in slice.iter().enumerate() {
        let v: i64 = raw.into();
        if v < 0 || (!allow_zero && v == 0) {
            let kind = if allow_zero {
                "non-negative"
            } else {
                "positive"
            };
            return Err(crate::argument_err(format!(
                "{label}[{idx}] must be {kind}, got {raw}"
            )));
        }
        out.push(v as usize);
    }
    Ok(out)
}

#[inline(never)]
pub(crate) fn borrow_nonneg_usize_1d(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    label: &str,
    allow_zero: bool,
) -> PyResult<Vec<usize>> {
    if let Ok(arr) = obj.cast::<PyArray1<i64>>() {
        let buf = finish_1d(py, arr);
        return signed_slice_to_nonneg_usize(buf.as_slice(), label, allow_zero);
    }
    if let Ok(arr) = obj.cast::<PyArray1<i32>>() {
        let buf = finish_1d(py, arr);
        return signed_slice_to_nonneg_usize(buf.as_slice(), label, allow_zero);
    }
    let Some(checked) = ensure_int_1d_obj(py, obj, label)? else {
        return Ok(Vec::new());
    };
    if let Ok(arr) = checked.cast::<PyArray1<u64>>() {
        let buf = finish_1d(py, arr);
        let slice = buf.as_slice();
        let mut out = Vec::with_capacity(slice.len());
        for (idx, &v) in slice.iter().enumerate() {
            if !allow_zero && v == 0 {
                return Err(crate::argument_err(format!(
                    "{label}[{idx}] must be positive, got 0"
                )));
            }
            let u = usize::try_from(v)
                .map_err(|_| crate::argument_err(format!("{label}[{idx}]={v} overflows usize")))?;
            out.push(u);
        }
        return Ok(out);
    }
    let coerced = coerce_contiguous_ndim(py, &checked, "int64", 1, label, false)?;
    let arr = coerced.cast::<PyArray1<i64>>()?;
    let buf = finish_1d(py, arr);
    signed_slice_to_nonneg_usize(buf.as_slice(), label, allow_zero)
}

// ============================================================================
// NumPy Output Array Constructors
// ============================================================================

/// Validate that the byte size of all non-zero dimensions fits in `isize::MAX` so
/// `rust-numpy` / NumPy C `PyArray_NewFromDescr` cannot overflow `npy_intp` strides and return `NULL`.
#[inline]
pub(crate) fn check_numpy_shape_bytes<T>(shape: &[usize]) -> PyResult<()> {
    let elem_bytes = std::mem::size_of::<T>().max(1);
    let total_bytes = shape
        .iter()
        .copied()
        .filter(|&d| d > 0)
        .try_fold(elem_bytes, usize::checked_mul);
    match total_bytes {
        Some(bytes) if isize::try_from(bytes).is_ok() => Ok(()),
        _ => Err(value_err(format!(
            "output shape {shape:?} byte size overflows isize::MAX"
        ))),
    }
}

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
    check_numpy_shape_bytes::<T>(&[nrows, ncols])?;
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
    check_numpy_shape_bytes::<T>(&[nrows, ncols])?;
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
    check_numpy_shape_bytes::<T>(&[d0, d1, d2])?;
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
    check_numpy_shape_bytes::<T>(shape)?;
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
        if can_borrow_contiguous::<i32>(arr32.as_untyped(), arr32.is_c_contiguous()) {
            let ro = arr32.readonly();
            if let Ok(slice) = ro.as_slice() {
                return GaussianGridSpec::from_nloen_i32(slice).map_err(crate::error_to_py);
            }
        }
    }
    let nloen = borrow_nonneg_usize_1d(py, pl_obj, name, false)?;
    GaussianGridSpec::from_nloen(nloen).map_err(crate::error_to_py)
}

/// Raw byte range of a live borrowed buffer used for overlap checks before
/// acquiring any mutable NumPy borrow.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ByteSpan<'a> {
    ptr: *const u8,
    byte_len: usize,
    name: &'a str,
}

impl<'a> ByteSpan<'a> {
    /// Construct a `ByteSpan` from a live typed Rust slice `&[T]`.
    #[inline]
    pub(crate) fn from_slice<T>(name: &'a str, slice: &[T]) -> Self {
        Self {
            ptr: slice.as_ptr().cast::<u8>(),
            byte_len: std::mem::size_of_val(slice),
            name,
        }
    }

    /// Construct a `ByteSpan` from a raw pointer and byte length.
    #[cfg(test)]
    #[inline]
    pub(crate) fn from_raw(name: &'a str, ptr: *const u8, byte_len: usize) -> Self {
        Self {
            ptr,
            byte_len,
            name,
        }
    }

    /// Construct a `ByteSpan` from a raw `PyUntypedArray` and element byte size.
    #[inline]
    pub(crate) fn from_untyped_array(
        name: &'a str,
        arr: &Bound<'_, PyUntypedArray>,
        elem_bytes: usize,
    ) -> PyResult<Self> {
        let byte_len = arr.len().checked_mul(elem_bytes).ok_or_else(|| {
            crate::argument_err(format!("{name} buffer byte length overflows usize"))
        })?;
        let ptr = if byte_len == 0 {
            std::ptr::null()
        } else {
            untyped_array_data_ptr(arr)?
        };
        Ok(Self {
            ptr,
            byte_len,
            name,
        })
    }
}

/// Verify two contiguous raw byte spans do not overlap, using checked
/// address arithmetic before any mutable borrow or slice creation.
#[inline(never)]
pub(crate) fn check_disjoint_byte_spans(a: ByteSpan<'_>, b: ByteSpan<'_>) -> PyResult<()> {
    if a.byte_len == 0 || b.byte_len == 0 {
        return Ok(());
    }
    if a.ptr.is_null() || b.ptr.is_null() {
        return Err(crate::argument_err(
            "array data buffer pointer is null".to_string(),
        ));
    }
    let a_start = a.ptr as usize;
    let b_start = b.ptr as usize;
    let a_end = a_start.checked_add(a.byte_len).ok_or_else(|| {
        crate::argument_err(format!("{} buffer address range overflows usize", a.name))
    })?;
    let b_end = b_start.checked_add(b.byte_len).ok_or_else(|| {
        crate::argument_err(format!("{} buffer address range overflows usize", b.name))
    })?;
    if a_start < b_end && b_start < a_end {
        return Err(crate::argument_err(format!(
            "{} buffer must not overlap {}",
            b.name, a.name
        )));
    }
    Ok(())
}

/// Return the raw data pointer of a non-empty `PyUntypedArray` (or null when empty).
#[inline]
fn untyped_array_data_ptr(arr: &Bound<'_, PyUntypedArray>) -> PyResult<*const u8> {
    if arr.is_empty() {
        return Ok(std::ptr::null());
    }
    // SAFETY: `arr` is a valid non-empty `PyUntypedArray`; reading `fields.data` is valid.
    let ptr = unsafe { (*arr.as_array_ptr()).fields.data.cast::<u8>() };
    if ptr.is_null() {
        return Err(crate::argument_err(
            "array data buffer pointer is null".to_string(),
        ));
    }
    Ok(ptr)
}

/// Verify an output buffer has exact shape `(out_cols,)` for 1D inputs or
/// `(nfld, out_cols)` for 2D inputs.
#[inline(never)]
pub(crate) fn check_out_shape_1d_or_2d(
    out_shape: &[usize],
    ndim: usize,
    nfld: usize,
    out_cols: usize,
    name: &str,
) -> PyResult<()> {
    let valid = match ndim {
        1 => out_shape == [out_cols],
        2 => out_shape == [nfld, out_cols],
        _ => false,
    };
    if !valid {
        let expected_shape = if ndim == 1 {
            format!("({out_cols},)")
        } else {
            format!("({nfld}, {out_cols})")
        };
        let expected_len = nfld.saturating_mul(out_cols);
        return Err(crate::dimension_err(format!(
            "{name} must have shape {expected_shape} (expected {expected_len} elements), got {out_shape:?}"
        )));
    }
    Ok(())
}

#[inline(never)]
fn validate_mut_c_array<'py, 'out, 'name, T: Element>(
    out: &'out Bound<'py, PyAny>,
    dtype_name: &str,
    name: &'name str,
    expected_len: usize,
) -> PyResult<(&'out Bound<'py, PyArrayDyn<T>>, ByteSpan<'name>)> {
    let arr = out
        .cast::<PyArrayDyn<T>>()
        .map_err(|_| crate::argument_err(format!("{name} must be a {dtype_name} NumPy ndarray")))?;
    if !arr.is_c_contiguous() {
        return Err(crate::argument_err(format!(
            "{name} buffer must be C-contiguous"
        )));
    }
    let len = arr.len();
    if len != expected_len {
        return Err(len_mismatch_err(name, len, expected_len));
    }
    let aligned_ok = if expected_len > 0 {
        is_untyped_aligned_strict::<T>(arr.as_untyped())
    } else {
        // SAFETY: `arr` is a valid `PyArrayDyn<T>`; reading `fields.data` checks
        // pointer non-nullness and alignment before creating any `&mut [T]` slice.
        let ptr = unsafe { (*arr.as_untyped().as_array_ptr()).fields.data.cast::<u8>() };
        !ptr.is_null() && (ptr as usize).is_multiple_of(std::mem::align_of::<T>())
    };
    if !aligned_ok {
        return Err(crate::argument_err(format!(
            "{name} buffer must be properly aligned for {dtype_name}"
        )));
    }
    let span = ByteSpan::from_untyped_array(name, arr.as_untyped(), std::mem::size_of::<T>())?;
    Ok((arr, span))
}

#[inline(never)]
fn borrow_mut_c_array<'py, T: Element>(
    arr: &Bound<'py, PyArrayDyn<T>>,
    name: &str,
) -> PyResult<PyReadwriteArrayDyn<'py, T>> {
    arr.try_readwrite().map_err(|e| {
        crate::argument_err(format!("{name} buffer must be writable and unaliased: {e}"))
    })
}

/// Validate C-contiguity, element count, alignment, and raw byte-span
/// disjointness against all live `inputs` before acquiring a mutable borrow.
#[inline(never)]
pub(crate) fn borrow_mut_c_array_disjoint<'py, T: Element>(
    out: &Bound<'py, PyAny>,
    dtype_name: &str,
    name: &str,
    expected_len: usize,
    inputs: &[ByteSpan<'_>],
) -> PyResult<PyReadwriteArrayDyn<'py, T>> {
    let (arr, out_span) = validate_mut_c_array::<T>(out, dtype_name, name, expected_len)?;
    for &in_span in inputs {
        check_disjoint_byte_spans(in_span, out_span)?;
    }
    borrow_mut_c_array(arr, name)
}

/// Validate C-contiguity, element count, alignment, input-output disjointness,
/// and pairwise output disjointness for a sequence of output buffers before
/// acquiring any mutable borrow.
#[inline(never)]
pub(crate) fn borrow_many_mut_c_arrays_disjoint<'py, T: Element>(
    outs: &[(&Bound<'py, PyAny>, &str, usize)],
    dtype_name: &str,
    inputs: &[ByteSpan<'_>],
) -> PyResult<Vec<PyReadwriteArrayDyn<'py, T>>> {
    let mut validated = Vec::with_capacity(outs.len());
    for &(out, name, expected_len) in outs {
        validated.push(validate_mut_c_array::<T>(
            out,
            dtype_name,
            name,
            expected_len,
        )?);
    }
    for &(_, out_span) in &validated {
        for &in_span in inputs {
            check_disjoint_byte_spans(in_span, out_span)?;
        }
    }
    for (i, &(_, span_a)) in validated.iter().enumerate() {
        for &(_, span_b) in validated.iter().skip(i + 1) {
            check_disjoint_byte_spans(span_a, span_b)?;
        }
    }
    let mut rws = Vec::with_capacity(validated.len());
    for (arr, out_span) in validated {
        rws.push(borrow_mut_c_array(arr, out_span.name)?);
    }
    Ok(rws)
}

#[inline]
fn alloc_c_1d_or_2d<'py, T: Element>(
    py: Python<'py>,
    ndim: usize,
    nfld: usize,
    out_cols: usize,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let out = if ndim == 1 {
        check_numpy_shape_bytes::<T>(&[out_cols])?;
        PyArrayDyn::<T>::zeros(py, IxDyn(&[out_cols]), false)
    } else {
        check_numpy_shape_bytes::<T>(&[nfld, out_cols])?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::{ArrayD, IxDyn, Slice};

    fn assert_nd_parity<T: Copy + PartialEq + std::fmt::Debug + Send + Sync>(
        view: ArrayViewD<'_, T>,
    ) {
        let expected: Vec<T> = view.iter().copied().collect();
        let got_seq = copy_nd_c_view(view.clone(), false);
        let got_par = copy_nd_c_view(view, true);
        assert_eq!(got_seq, expected, "seq parity mismatch");
        assert_eq!(got_par, expected, "par parity mismatch");
    }

    #[test]
    fn copy_nd_handles_empty_0d_1d_and_negative_strides() {
        let empty = ArrayD::<f32>::zeros(IxDyn(&[3, 0, 4]));
        assert_eq!(copy_nd_c_view(empty.view(), false), Vec::<f32>::new());
        assert_eq!(copy_nd_c_view(empty.view(), true), Vec::<f32>::new());

        let scalar = ArrayD::from_elem(IxDyn(&[]), 42.5_f64);
        assert_nd_parity(scalar.view());

        let v1: Vec<f64> = (0..70_000).map(|i| i as f64 * 0.25).collect();
        let a1 = ArrayD::from_shape_vec(IxDyn(&[70_000]), v1).unwrap();
        let rev = a1.slice(numpy::ndarray::s![..;-1]).into_dyn();
        assert_nd_parity(rev);
        let strided = a1.slice(numpy::ndarray::s![..;3]).into_dyn();
        assert_nd_parity(strided);
    }

    #[test]
    fn copy_nd_handles_broadcast_and_2d_3d_transposes() {
        let base_1d = ArrayD::from_shape_vec(
            IxDyn(&[1, 1, 137]),
            (0..137).map(|i| i as f32 * 1.5).collect(),
        )
        .unwrap();
        let bcast = base_1d.broadcast(IxDyn(&[40, 50, 137])).unwrap();
        assert_nd_parity(bcast);

        // 2D Fortran/transposed above PAR_COPY_THRESHOLD (non-multiple of COPY_TILE=32)
        let (r, c) = (257usize, 301usize);
        let a2 =
            ArrayD::from_shape_vec(IxDyn(&[r, c]), (0..r * c).map(|i| i as f32).collect()).unwrap();
        assert_nd_parity(a2.view().reversed_axes());

        // 3D (nlev, nlat, nlon) <-> (nlat, nlon, nlev) above PAR_COPY_THRESHOLD
        let (nlev, nlat, nlon) = (37usize, 43usize, 47usize);
        let a3 = ArrayD::from_shape_vec(
            IxDyn(&[nlev, nlat, nlon]),
            (0..nlev * nlat * nlon).map(|i| i as f64).collect(),
        )
        .unwrap();
        // s1 == 1 case: (nlat, nlon, nlev)
        assert_nd_parity(a3.view().permuted_axes(IxDyn(&[1, 2, 0])));
        // s0 == 1 case: (nlev, nlon, nlat)
        assert_nd_parity(a3.view().permuted_axes(IxDyn(&[0, 2, 1])));
        // Negative + strided 3D
        let s3 = a3.slice_each_axis(|ax| match ax.axis.index() {
            0 => Slice::new(0, None, -1),
            1 => Slice::new(0, None, 2),
            _ => Slice::new(0, None, -2),
        });
        assert_nd_parity(s3);
    }

    #[test]
    fn copy_nd_handles_4d_5d_and_bool_masks() {
        let a4 = ArrayD::from_shape_vec(
            IxDyn(&[4, 17, 19, 53]),
            (0..4 * 17 * 19 * 53).map(|i| (i % 7) == 0).collect(),
        )
        .unwrap();
        assert_nd_parity(a4.view().permuted_axes(IxDyn(&[0, 2, 3, 1])));

        let a5 = ArrayD::from_shape_vec(
            IxDyn(&[3, 5, 7, 11, 13]),
            (0..3 * 5 * 7 * 11 * 13).map(|i| i as f32).collect(),
        )
        .unwrap();
        assert_nd_parity(a5.view().permuted_axes(IxDyn(&[4, 2, 0, 3, 1])));
    }

    #[test]
    fn copy_nd_handles_unaligned_0d_2d_3d_4d() {
        use numpy::ndarray::ShapeBuilder;

        // Allocate an unaligned byte buffer (+1 byte offset) and construct f64 views
        let total_4d = 4 * 17 * 19 * 53;
        let max_elems = total_4d.max(300 * 260);
        let max_bytes = max_elems * 8 + 8;
        let mut raw = vec![0u8; max_bytes];
        // SAFETY: `max_bytes = max_elems * 8 + 8` ensures offset `+1` leaves at least `max_elems * 8` valid bytes.
        let base_ptr = unsafe { raw.as_mut_ptr().add(1) };
        assert_ne!((base_ptr as usize) % std::mem::align_of::<f64>(), 0);

        for idx in 0..max_elems {
            let val = (idx as f64) * 0.125 + 1.0;
            // SAFETY: `idx < max_elems`, so unaligned write at byte offset `1 + idx * 8` stays within `raw`.
            unsafe {
                std::ptr::write_unaligned(base_ptr.cast::<f64>().add(idx), val);
            }
        }

        // SAFETY: `base_ptr` covers `max_elems` `f64` elements (`total_4d` and `300 * 260`), matching all test view shapes/strides below.
        unsafe {
            // 0D unaligned
            let v0 = ArrayViewD::from_shape_ptr(IxDyn(&[]), base_ptr.cast::<f64>());
            assert_eq!(copy_nd_c_width_erased(v0, false), vec![1.0_f64]);

            // 2D unaligned Fortran-strided
            let (r, c) = (300, 260);
            let v2 = ArrayViewD::from_shape_ptr(IxDyn(&[r, c]).f(), base_ptr.cast::<f64>());
            let expected2: Vec<f64> = (0..r)
                .flat_map(|ri| (0..c).map(move |ci| (ci * r + ri) as f64 * 0.125 + 1.0))
                .collect();
            assert_eq!(copy_nd_c_width_erased(v2.clone(), false), expected2);
            assert_eq!(copy_nd_c_width_erased(v2, true), expected2);

            // 3D unaligned transposed
            let (d0, d1, d2) = (35, 41, 49);
            let v3 = ArrayViewD::from_shape_ptr(
                IxDyn(&[d0, d1, d2]).strides(IxDyn(&[d1, 1, d0 * d1])),
                base_ptr.cast::<f64>(),
            );
            let expected3: Vec<f64> = (0..d0)
                .flat_map(|i| {
                    (0..d1).flat_map(move |j| {
                        (0..d2).map(move |k| ((k * d0 * d1 + i * d1 + j) as f64) * 0.125 + 1.0)
                    })
                })
                .collect();
            assert_eq!(copy_nd_c_width_erased(v3.clone(), false), expected3);
            assert_eq!(copy_nd_c_width_erased(v3, true), expected3);

            // 4D unaligned strided
            let v4 = ArrayViewD::from_shape_ptr(
                IxDyn(&[4, 17, 19, 53]).strides(IxDyn(&[17 * 19 * 53, 19 * 53, 53, 1])),
                base_ptr.cast::<f64>(),
            );
            let expected4: Vec<f64> = (0..total_4d).map(|i| (i as f64) * 0.125 + 1.0).collect();
            assert_eq!(copy_nd_c_width_erased(v4.clone(), false), expected4);
            assert_eq!(copy_nd_c_width_erased(v4, true), expected4);
        }
    }

    #[test]
    fn copy_bool_bytes_normalized_fast_and_strided_paths() {
        let small = vec![0_u8, 1, 2, 255, 0, 3];
        assert_eq!(
            copy_bool_bytes_normalized(None, small.as_ptr(), &[6], &[1]),
            vec![0, 1, 1, 1, 0, 1]
        );
        assert_eq!(
            copy_bool_bytes_normalized(None, small.as_ptr(), &[2, 3], &[3, 1]),
            vec![0, 1, 1, 1, 0, 1]
        );
        // 1D positive stride
        assert_eq!(
            copy_bool_bytes_normalized(None, small.as_ptr(), &[3], &[2]),
            vec![0, 1, 0]
        );
        // 1D negative stride starting at last byte
        // SAFETY: `small.as_ptr().add(5)` is the last element; stepping by `-2` stays in bounds `[5, 3, 1]`.
        let rev_ptr = unsafe { small.as_ptr().add(5) };
        assert_eq!(
            copy_bool_bytes_normalized(None, rev_ptr, &[3], &[-2]),
            vec![1, 1, 1]
        );
        // 2D non-contiguous strided
        assert_eq!(
            copy_bool_bytes_normalized(None, small.as_ptr(), &[2, 2], &[3, 2]),
            vec![0, 1, 1, 1]
        );

        // Exercise >= BOOL_PAR_BYTES parallel paths for C-contiguous and 1D strided
        let big_len = PAR_COPY_THRESHOLD * 8 + 17;
        let big: Vec<u8> = (0..big_len * 2)
            .map(|i| if i % 3 == 0 { 0 } else { ((i % 254) + 1) as u8 })
            .collect();
        let expected_c: Vec<u8> = big[..big_len].iter().map(|&b| u8::from(b != 0)).collect();
        assert_eq!(
            copy_bool_bytes_normalized(None, big.as_ptr(), &[big_len], &[1]),
            expected_c
        );
        let expected_s: Vec<u8> = (0..big_len).map(|i| u8::from(big[i * 2] != 0)).collect();
        assert_eq!(
            copy_bool_bytes_normalized(None, big.as_ptr(), &[big_len], &[2]),
            expected_s
        );
    }

    #[test]
    fn check_numpy_shape_bytes_guards_zero_size_overflow() {
        assert!(check_numpy_shape_bytes::<f64>(&[]).is_ok());
        assert!(check_numpy_shape_bytes::<f64>(&[0]).is_ok());
        assert!(check_numpy_shape_bytes::<f64>(&[0, 5, 4]).is_ok());
        assert!(check_numpy_shape_bytes::<u8>(&[0, 2, 1_000_000_000, 1_000_000_000]).is_ok());

        let max_f64_dim = (isize::MAX as usize) / std::mem::size_of::<f64>();
        assert!(check_numpy_shape_bytes::<f64>(&[0, max_f64_dim]).is_ok());
        assert!(check_numpy_shape_bytes::<f64>(&[0, max_f64_dim + 1]).is_err());

        assert!(check_numpy_shape_bytes::<f64>(&[0, 2, 1_000_000_000, 1_000_000_000]).is_err());
        assert!(check_numpy_shape_bytes::<f32>(&[0, 3, 1_000_000_000, 1_000_000_000]).is_err());
        assert!(check_numpy_shape_bytes::<f32>(&[0, 2, 10_000_000_000, 10_000_000_000]).is_err());
    }

    #[test]
    fn int_dtype_bounds_covers_signed_and_unsigned() {
        assert_eq!(int_dtype_bounds("uint8"), Some((0, i128::from(u8::MAX))));
        assert_eq!(int_dtype_bounds("uint16"), Some((0, i128::from(u16::MAX))));
        assert_eq!(int_dtype_bounds("uint32"), Some((0, i128::from(u32::MAX))));
        assert_eq!(int_dtype_bounds("uint64"), Some((0, i128::from(u64::MAX))));
        assert_eq!(
            int_dtype_bounds("int8"),
            Some((i128::from(i8::MIN), i128::from(i8::MAX)))
        );
        assert_eq!(
            int_dtype_bounds("int16"),
            Some((i128::from(i16::MIN), i128::from(i16::MAX)))
        );
        assert_eq!(
            int_dtype_bounds("int32"),
            Some((i128::from(i32::MIN), i128::from(i32::MAX)))
        );
        assert_eq!(
            int_dtype_bounds("int64"),
            Some((i128::from(i64::MIN), i128::from(i64::MAX)))
        );
        assert_eq!(int_dtype_bounds("float64"), None);
        assert_eq!(int_dtype_bounds("bool"), None);
    }

    #[test]
    fn is_real_float_dtype_only_accepts_float32_and_float64() {
        assert!(is_real_float_dtype("float32"));
        assert!(is_real_float_dtype("float64"));
        assert!(!is_real_float_dtype("complex128"));
        assert!(!is_real_float_dtype("int32"));
        assert!(!is_real_float_dtype("bool"));
    }

    #[test]
    fn is_integer_dtype_kind_rejects_bool_float_and_non_numeric() {
        assert!(is_integer_dtype_kind("i"));
        assert!(is_integer_dtype_kind("u"));
        assert!(!is_integer_dtype_kind("b"));
        assert!(!is_integer_dtype_kind("f"));
        assert!(!is_integer_dtype_kind("c"));
        assert!(!is_integer_dtype_kind("U"));
        assert!(!is_integer_dtype_kind("O"));
    }

    #[test]
    fn check_disjoint_byte_spans_rejects_overlap_null_and_overflow() {
        pyo3::Python::initialize();
        let buf = [0_u8; 64];
        let base = buf.as_ptr();
        let first_half = ByteSpan::from_raw("in", base, 32);
        let second_half = ByteSpan::from_raw("out", buf[32..].as_ptr(), 32);
        // Disjoint adjacent ranges pass.
        assert!(check_disjoint_byte_spans(first_half, second_half).is_ok());

        // Empty ranges always pass, even with identical or null pointers.
        let empty_same = ByteSpan::from_raw("empty", base, 0);
        let empty_null = ByteSpan::from_raw("empty_null", std::ptr::null(), 0);
        assert!(check_disjoint_byte_spans(empty_same, first_half).is_ok());
        assert!(check_disjoint_byte_spans(first_half, empty_null).is_ok());

        // Partial sub-range overlap rejected.
        let overlapping = ByteSpan::from_raw("out", buf[24..].as_ptr(), 32);
        assert!(check_disjoint_byte_spans(first_half, overlapping).is_err());

        // Cross-dtype heterogeneous slices (`f32`, `f64`, `u64`, `u32`, `u8`, `bool`).
        let f64_arr = [0.0_f64; 4];
        let f32_arr = [0.0_f32; 4];
        let u64_arr = [0_u64; 4];
        let u32_arr = [0_u32; 4];
        let u8_arr = [0_u8; 4];
        let bool_arr = [false; 4];
        assert!(check_disjoint_byte_spans(
            ByteSpan::from_slice("f64", &f64_arr),
            ByteSpan::from_slice("f32", &f32_arr),
        )
        .is_ok());
        assert!(check_disjoint_byte_spans(
            ByteSpan::from_slice("u64", &u64_arr),
            ByteSpan::from_slice("u32", &u32_arr),
        )
        .is_ok());
        assert!(check_disjoint_byte_spans(
            ByteSpan::from_slice("u8", &u8_arr),
            ByteSpan::from_slice("bool", &bool_arr),
        )
        .is_ok());
        let cross_overlap = ByteSpan::from_raw(
            "out_f32",
            f64_arr.as_ptr().cast::<u8>().wrapping_add(4),
            std::mem::size_of::<f32>(),
        );
        assert!(
            check_disjoint_byte_spans(ByteSpan::from_slice("in_f64", &f64_arr), cross_overlap)
                .is_err()
        );

        // Non-empty null pointer rejected cleanly.
        let non_empty_null = ByteSpan::from_raw("null_buf", std::ptr::null(), 8);
        assert!(check_disjoint_byte_spans(non_empty_null, first_half).is_err());

        // Address range overflow rejected cleanly.
        let overflowing = ByteSpan::from_raw("overflow", base, usize::MAX);
        assert!(check_disjoint_byte_spans(overflowing, first_half).is_err());
    }
}
