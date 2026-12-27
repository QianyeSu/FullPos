//! Vertical-domain NumPy / PyO3 marshaling facade over `crate::ffi`.

use fullpos_core::FullposFloat;
use fullpos_vertical::{BoundSpec, VerticalCoord};
use numpy::{
    PyArray0, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ffi::FfiFloat;
pub(crate) use crate::ffi::{
    borrow_1_2_3d as extract_pressures_1_2_3d, borrow_1d as extract_1d,
    borrow_2d_or_3d as extract_values_2d_or_3d, copy_2d_row_major,
    into_pyarray_2d_or_3d as vec_to_vertical_pyarray,
    into_pyarray_collapsed as vec_to_collapsed_pyarray, Buf1D, Buf1Or2Or3D, Buf2Or3D,
};

#[inline]
pub(crate) fn is_f32_values(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    crate::ffi::is_f32_ndim_range(py, obj, 2, 3)
}

#[inline]
pub(crate) fn is_f32_pressures(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    crate::ffi::is_f32_ndim_range(py, obj, 1, 3)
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
    #[expect(
        clippy::expect_used,
        reason = "Borrowed1/Borrowed2 variants are only constructed after verifying C-contiguity and ro.as_slice().is_ok()"
    )]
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
fn finish_bound_0d<'py>(arr0: &Bound<'py, PyArray0<f64>>) -> PyResult<BoundBuf<'py>> {
    Ok(BoundBuf::Scalar(crate::ffi::read_0d_scalar::<f64>(
        arr0.as_untyped(),
    )?))
}

#[inline]
fn finish_bound_1d<'py>(
    arr1: &Bound<'py, PyArray1<f64>>,
    n_outer: usize,
    n_inner: usize,
    name: &str,
) -> PyResult<BoundBuf<'py>> {
    let expected = n_outer * n_inner;
    if arr1.shape()[0] != expected {
        return Err(PyValueError::new_err(format!(
            "{name} length {} does not match ncol ({expected})",
            arr1.shape()[0]
        )));
    }
    let ro = arr1.readonly();
    if crate::ffi::can_borrow_contiguous::<f64>(arr1.as_untyped(), arr1.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Ok(BoundBuf::Borrowed1(ro))
    } else {
        Ok(BoundBuf::Owned(crate::ffi::copy_1d_c(arr1.py(), &ro)))
    }
}

#[inline]
fn finish_bound_2d<'py>(
    arr2: &Bound<'py, PyArray2<f64>>,
    is_3d: bool,
    n_outer: usize,
    n_inner: usize,
    name: &str,
) -> PyResult<BoundBuf<'py>> {
    let s = arr2.shape();
    if !is_3d || s[0] != n_outer || s[1] != n_inner {
        return Err(PyValueError::new_err(format!(
            "{name} shape ({}, {}) does not match ({n_outer}, {n_inner})",
            s[0], s[1]
        )));
    }
    let ro = arr2.readonly();
    if crate::ffi::can_borrow_contiguous::<f64>(arr2.as_untyped(), arr2.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Ok(BoundBuf::Borrowed2(ro))
    } else {
        Ok(BoundBuf::Owned(copy_2d_row_major(&ro, s[0], s[1])))
    }
}

#[inline(never)]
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
    if let Some(scalar) = crate::ffi::extract_scalar_f64_checked(val, name)? {
        return Ok(BoundBuf::Scalar(scalar));
    }
    if let Ok(arr0) = val.cast::<PyArray0<f64>>() {
        return finish_bound_0d(arr0);
    }
    if let Ok(arr1) = val.cast::<PyArray1<f64>>() {
        return finish_bound_1d(arr1, n_outer, n_inner, name);
    }
    if let Ok(arr2) = val.cast::<PyArray2<f64>>() {
        return finish_bound_2d(arr2, is_3d, n_outer, n_inner, name);
    }
    let conv = crate::ffi::coerce_contiguous(py, val, "float64", false)?;
    let untyped = conv.cast::<PyUntypedArray>()?;
    match untyped.ndim() {
        0 => finish_bound_0d(conv.cast::<PyArray0<f64>>()?),
        1 => finish_bound_1d(conv.cast::<PyArray1<f64>>()?, n_outer, n_inner, name),
        2 => finish_bound_2d(conv.cast::<PyArray2<f64>>()?, is_3d, n_outer, n_inner, name),
        ndim => Err(PyValueError::new_err(format!(
            "{name} must be a scalar, 1D, or 2D array, got {ndim}D"
        ))),
    }
}

#[inline(never)]
fn extract_ps_checked<'py>(
    py: Python<'py>,
    ps_obj: &Bound<'py, PyAny>,
    ncol: usize,
) -> PyResult<Buf1D<'py, f64>> {
    let buf = extract_1d::<f64>(py, ps_obj, "ps", "float64")?;
    if buf.as_slice().len() != ncol {
        return Err(PyValueError::new_err(format!(
            "ps length {} must equal ncol ({ncol})",
            buf.as_slice().len()
        )));
    }
    Ok(buf)
}

#[inline(never)]
pub(crate) fn extract_ps_required<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    ncol: usize,
) -> PyResult<Buf1D<'py, f64>> {
    let ps_obj = obj.filter(|o| !o.is_none()).ok_or_else(|| {
        PyValueError::new_err("surface_pressure (ps) is required for hybrid coordinates")
    })?;
    extract_ps_checked(py, ps_obj, ncol)
}

#[inline(never)]
pub(crate) fn extract_ps_optional<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    ncol: usize,
) -> PyResult<Option<Buf1D<'py, f64>>> {
    obj.filter(|o| !o.is_none())
        .map(|ps_obj| extract_ps_checked(py, ps_obj, ncol))
        .transpose()
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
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

pub(crate) enum CoordKind {
    Hybrid,
    HalfPressures,
    FullPressures,
}

#[inline(never)]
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
#[inline(never)]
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
fn extract_pressure_typed<'py, P: FfiFloat>(
    py: Python<'py>,
    p_obj: &Bound<'py, PyAny>,
    is_3d: bool,
    n_outer: usize,
    n_inner: usize,
    expected_p: usize,
    pname: &str,
) -> PyResult<(bool, Buf1Or2Or3D<'py, P>)> {
    let (pn, po, pl, pi, pb) = extract_pressures_1_2_3d::<P>(py, p_obj, pname, P::DTYPE_NAME)?;
    let is_1d =
        validate_nd_pressure_layout(pn, po, pl, pi, is_3d, n_outer, n_inner, expected_p, pname)?;
    Ok((is_1d, pb))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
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
        CoordKind::Hybrid => {
            let ak_obj =
                ak.ok_or_else(|| PyValueError::new_err("ak is required for hybrid coordinates"))?;
            let bk_obj =
                bk.ok_or_else(|| PyValueError::new_err("bk is required for hybrid coordinates"))?;
            Ok(ExtractedCoord::Hybrid {
                ak: extract_1d::<f64>(py, ak_obj, "ak", "float64")?,
                bk: extract_1d::<f64>(py, bk_obj, "bk", "float64")?,
                ps: extract_ps_required(py, ps, ncol)?,
            })
        }
        CoordKind::HalfPressures | CoordKind::FullPressures => {
            let is_full = matches!(kind, CoordKind::FullPressures);
            let p_obj = if is_full { p_full } else { p_half }.ok_or_else(|| {
                PyValueError::new_err(if is_full {
                    "p_full is required for full-pressure coordinates"
                } else {
                    "p_half is required for half-pressure coordinates"
                })
            })?;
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
            if allow_f32_pressure && is_f32_pressures(py, p_obj) {
                let (is_1d, p) = extract_pressure_typed::<f32>(
                    py, p_obj, is_3d, n_outer, n_inner, expected_p, pname,
                )?;
                Ok(ExtractedCoord::PressuresF32 {
                    is_full,
                    is_1d,
                    p,
                    ps: ps_opt,
                })
            } else {
                let (is_1d, p) = extract_pressure_typed::<f64>(
                    py, p_obj, is_3d, n_outer, n_inner, expected_p, pname,
                )?;
                Ok(ExtractedCoord::PressuresF64 {
                    is_full,
                    is_1d,
                    p,
                    ps: ps_opt,
                })
            }
        }
    }
}

macro_rules! run_coord {
    ($py:expr, $coord:expr, |$c:ident| $call:expr) => {
        match $coord {
            $crate::vertical_io::ExtractedCoord::Hybrid { ak, bk, ps } => {
                let (ak_s, bk_s, ps_s) = (ak.as_slice(), bk.as_slice(), ps.as_slice());
                $crate::detach_scoped($py, || {
                    let $c = fullpos_vertical::VerticalCoord::<f64>::Hybrid {
                        ak: ak_s,
                        bk: bk_s,
                        ps: ps_s,
                    };
                    $call
                })
                .map_err($crate::error_to_py)
            }
            $crate::vertical_io::ExtractedCoord::PressuresF32 {
                is_full,
                is_1d,
                p,
                ps,
            } => {
                let p_s = p.as_slice();
                let ps_s = ps.as_ref().map($crate::vertical_io::Buf1D::as_slice);
                $crate::detach_scoped($py, || {
                    let $c = $crate::vertical_io::build_pressure_coord(*is_full, p_s, *is_1d, ps_s);
                    $call
                })
                .map_err($crate::error_to_py)
            }
            $crate::vertical_io::ExtractedCoord::PressuresF64 {
                is_full,
                is_1d,
                p,
                ps,
            } => {
                let p_s = p.as_slice();
                let ps_s = ps.as_ref().map($crate::vertical_io::Buf1D::as_slice);
                $crate::detach_scoped($py, || {
                    let $c = $crate::vertical_io::build_pressure_coord(*is_full, p_s, *is_1d, ps_s);
                    $call
                })
                .map_err($crate::error_to_py)
            }
        }
    };
    (f64_only, $py:expr, $coord:expr, |$c:ident| $call:expr) => {
        match $coord {
            $crate::vertical_io::ExtractedCoord::Hybrid { ak, bk, ps } => {
                let (ak_s, bk_s, ps_s) = (ak.as_slice(), bk.as_slice(), ps.as_slice());
                $crate::detach_scoped($py, || {
                    let $c = fullpos_vertical::VerticalCoord::<f64>::Hybrid {
                        ak: ak_s,
                        bk: bk_s,
                        ps: ps_s,
                    };
                    $call
                })
                .map_err($crate::error_to_py)
            }
            $crate::vertical_io::ExtractedCoord::PressuresF64 {
                is_full,
                is_1d,
                p,
                ps,
            } => {
                let p_s = p.as_slice();
                let ps_s = ps.as_ref().map($crate::vertical_io::Buf1D::as_slice);
                $crate::detach_scoped($py, || {
                    let $c = $crate::vertical_io::build_pressure_coord(*is_full, p_s, *is_1d, ps_s);
                    $call
                })
                .map_err($crate::error_to_py)
            }
            $crate::vertical_io::ExtractedCoord::PressuresF32 { .. } => {
                unreachable!("allow_f32_pressure=false")
            }
        }
    };
}
pub(crate) use run_coord;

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
