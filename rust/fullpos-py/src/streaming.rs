//! PyO3 bindings for vertical chunk-streaming accumulators and memory-budget estimation.

use fullpos_core::FullposError;
use fullpos_vertical::{
    finalize_budget as rs_finalize_budget, BoundSpec, BudgetConfig, BudgetFormulation,
    BudgetMomentResult, CapeConfig, ChunkSeamState as RsChunkSeamState, ConservativeRemapConfig,
    ConservativeRemapMethod, FinalizedBudgetResult, FreezingCrossingMode,
    HydrostaticStreamState as RsHydrostaticStreamState, IsopycnalInversionMode,
    MergeableAccumulator, OceanDepthMethod, OceanEos, OceanExtrapolateMode, OceanStreamMode,
    OutOfBoundsPolicy, PtypeOptions as RsPtypeOptions, StreamDirection, StreamingAccumulator,
    StreamingBudgetAccumulator as RsStreamingBudgetAccumulator,
    StreamingCapeCinAccumulator as RsStreamingCapeCinAccumulator,
    StreamingCloudBaseAccumulator as RsStreamingCloudBaseAccumulator,
    StreamingColumnIntegralAccumulator as RsStreamingColumnIntegralAccumulator,
    StreamingColumnIntegralMode, StreamingColumnIntegralOutput,
    StreamingConservativeRemapAccumulator as RsStreamingConservativeRemapAccumulator,
    StreamingFreezingLevelAccumulator as RsStreamingFreezingLevelAccumulator,
    StreamingMemoryEstimate as RsStreamingMemoryEstimate,
    StreamingOceanVerticalAccumulator as RsStreamingOceanVerticalAccumulator,
    StreamingPrecipitationTypeAccumulator as RsStreamingPrecipitationTypeAccumulator,
    StreamingSrhAccumulator as RsStreamingSrhAccumulator,
    StreamingTropopauseAccumulator as RsStreamingTropopauseAccumulator,
    StreamingVerticalInterpAccumulator as RsStreamingVerticalInterpAccumulator,
    StreamingWindGustAccumulator as RsStreamingWindGustAccumulator, SubfreezingMode,
    ThermodynamicConstants as RsThermodynamicConstants, TropopauseOptions as RsTropopauseOptions,
    VerticalStreamInterpMode, WindGustOptions as RsWindGustOptions,
};
use numpy::ndarray::Array1;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{
    can_borrow_contiguous, copy_1d_c, copy_2d_row_major, copy_3d_row_major, into_c_pyarray2,
    into_pyarray1, value_err, Buf1Or2Or3D, Buf2Or3D, FloatBuf2Or3D, FloatSlice,
};
use crate::{detach_scoped, error_to_py};

enum Vec1Or2<'py> {
    F32(Buf1Or2Or3D<'py, f32>),
    F64(Buf1Or2Or3D<'py, f64>),
}

impl Vec1Or2<'_> {
    #[inline]
    fn as_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::F32(b) => FloatSlice::F32(b.as_slice()),
            Self::F64(b) => FloatSlice::F64(b.as_slice()),
        }
    }
}

#[inline(never)]
fn check_strided_2d_shape(
    sh: &[usize],
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<()> {
    if sh[0] != expected_ncol || sh[1] != expected_cl {
        return Err(value_err(format!(
            "{name} shape ({}, {}) does not match expected ({expected_ncol}, {expected_cl})",
            sh[0], sh[1]
        )));
    }
    Ok(())
}

#[inline(never)]
fn check_strided_3d_shape(
    sh: &[usize],
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<(usize, usize)> {
    if sh[0] * sh[2] != expected_ncol || sh[1] != expected_cl {
        return Err(value_err(format!(
            "{name} shape ({}, {}, {}) does not match ncol={expected_ncol}, chunk_levels={expected_cl}",
            sh[0], sh[1], sh[2]
        )));
    }
    Ok((sh[0], sh[2]))
}

#[inline(never)]
fn check_coord_1d_len(len: usize, name: &str, expected_lev: usize) -> PyResult<()> {
    if len != expected_lev {
        return Err(value_err(format!(
            "{name} 1D len {len} != expected {expected_lev}"
        )));
    }
    Ok(())
}

#[inline(never)]
fn check_coord_2d_shape(
    sh: &[usize],
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<()> {
    if sh[0] != expected_ncol || sh[1] != expected_lev {
        return Err(value_err(format!(
            "{name} 2D shape ({}, {}) != ({expected_ncol}, {expected_lev})",
            sh[0], sh[1]
        )));
    }
    Ok(())
}

#[inline(never)]
fn check_coord_3d_shape(
    sh: &[usize],
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<(usize, usize)> {
    if sh[0] * sh[2] != expected_ncol || sh[1] != expected_lev {
        return Err(value_err(format!(
            "{name} 3D shape ({}, {}, {}) != ncol={expected_ncol}, levels={expected_lev}",
            sh[0], sh[1], sh[2]
        )));
    }
    Ok((sh[0], sh[2]))
}

fn finish_strided_2d<'py, T: Element + Copy + Send + Sync>(
    ro: PyReadonlyArray2<'py, T>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<(Buf2Or3D<'py, T>, usize, usize)> {
    let sh = ro.shape();
    check_strided_2d_shape(sh, name, expected_ncol, expected_cl)?;
    let buf = if can_borrow_contiguous::<T>(ro.as_untyped(), ro.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf2Or3D::Borrowed2(ro)
    } else {
        Buf2Or3D::Owned(copy_2d_row_major(&ro, sh[0], sh[1]))
    };
    Ok((buf, expected_ncol, 1))
}

fn finish_strided_3d<'py, T: Element + Copy + Send + Sync>(
    ro: PyReadonlyArray3<'py, T>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<(Buf2Or3D<'py, T>, usize, usize)> {
    let sh = ro.shape();
    let (no, ni) = check_strided_3d_shape(sh, name, expected_ncol, expected_cl)?;
    let buf = if can_borrow_contiguous::<T>(ro.as_untyped(), ro.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf2Or3D::Borrowed3(ro)
    } else {
        Buf2Or3D::Owned(copy_3d_row_major(&ro, sh[0], sh[1], sh[2]))
    };
    Ok((buf, no, ni))
}

fn extract_strided_chunk<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<(FloatBuf2Or3D<'py>, usize, usize)> {
    macro_rules! try_cast {
        ($arr:ty, $variant:ident, $finish:ident) => {
            if obj.cast::<$arr>().is_ok() {
                let ro = obj.extract()?;
                let (buf, no, ni) = $finish(ro, name, expected_ncol, expected_cl)?;
                return Ok((FloatBuf2Or3D::$variant(buf), no, ni));
            }
        };
    }
    try_cast!(PyArray2<f32>, F32, finish_strided_2d);
    try_cast!(PyArray3<f32>, F32, finish_strided_3d);
    try_cast!(PyArray2<f64>, F64, finish_strided_2d);
    try_cast!(PyArray3<f64>, F64, finish_strided_3d);
    if let Ok(ro) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let (buf, no, ni) = finish_strided_2d(ro, name, expected_ncol, expected_cl)?;
        return Ok((FloatBuf2Or3D::F64(buf), no, ni));
    }
    let ro3 = obj.extract::<PyReadonlyArray3<'py, f64>>().map_err(|_| {
        value_err(format!(
            "{name} must be a 2D (ncol, chunk_levels) or 3D (n_outer, chunk_levels, n_inner) float32/float64 array"
        ))
    })?;
    let (buf, no, ni) = finish_strided_3d(ro3, name, expected_ncol, expected_cl)?;
    Ok((FloatBuf2Or3D::F64(buf), no, ni))
}

fn ensure_chunk_layout(
    got: (usize, usize),
    expected: (usize, usize),
    name: &str,
    primary_name: &str,
) -> PyResult<()> {
    if got != expected {
        return Err(value_err(format!(
            "{name} chunk layout ({}, {}) must match {primary_name} chunk layout ({}, {})",
            got.0, got.1, expected.0, expected.1
        )));
    }
    Ok(())
}

fn extract_strided_chunk_matching<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
    expected_layout: (usize, usize),
    primary_name: &str,
) -> PyResult<FloatBuf2Or3D<'py>> {
    let (buf, no, ni) = extract_strided_chunk(obj, name, expected_ncol, expected_cl)?;
    ensure_chunk_layout((no, ni), expected_layout, name, primary_name)?;
    Ok(buf)
}

fn extract_opt_strided_chunk_matching<'py>(
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
    expected_layout: (usize, usize),
    primary_name: &str,
) -> PyResult<Option<FloatBuf2Or3D<'py>>> {
    let Some(val) = obj.filter(|x| !x.is_none()) else {
        return Ok(None);
    };
    Ok(Some(extract_strided_chunk_matching(
        val,
        name,
        expected_ncol,
        expected_cl,
        expected_layout,
        primary_name,
    )?))
}

fn extract_t_and_checked_opt_q<'py>(
    t: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    ncol: usize,
    cl: usize,
) -> PyResult<(FloatBuf2Or3D<'py>, Option<FloatBuf2Or3D<'py>>, usize, usize)> {
    let (tb, no, ni) = extract_strided_chunk(t, "t", ncol, cl)?;
    let q_ext = extract_opt_strided_chunk_matching(q, "q", ncol, cl, (no, ni), "t")?;
    Ok((tb, q_ext, no, ni))
}

fn finish_coord_1d<'py, T: Element + Copy + Send + Sync>(
    ro: PyReadonlyArray1<'py, T>,
    name: &str,
    expected_lev: usize,
) -> PyResult<Buf1Or2Or3D<'py, T>> {
    check_coord_1d_len(ro.len(), name, expected_lev)?;
    if can_borrow_contiguous::<T>(ro.as_untyped(), ro.is_c_contiguous()) && ro.as_slice().is_ok() {
        Ok(Buf1Or2Or3D::Borrowed1(ro))
    } else {
        Ok(Buf1Or2Or3D::Owned(copy_1d_c(ro.py(), &ro)))
    }
}

fn finish_coord_2d<'py, T: Element + Copy + Send + Sync>(
    ro: PyReadonlyArray2<'py, T>,
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<(Buf1Or2Or3D<'py, T>, (usize, usize))> {
    let sh = ro.shape();
    check_coord_2d_shape(sh, name, expected_ncol, expected_lev)?;
    let buf = if can_borrow_contiguous::<T>(ro.as_untyped(), ro.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf1Or2Or3D::Borrowed2(ro)
    } else {
        Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, sh[0], sh[1]))
    };
    Ok((buf, (expected_ncol, 1)))
}

fn finish_coord_3d<'py, T: Element + Copy + Send + Sync>(
    ro: PyReadonlyArray3<'py, T>,
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<(Buf1Or2Or3D<'py, T>, (usize, usize))> {
    let sh = ro.shape();
    let (no, ni) = check_coord_3d_shape(sh, name, expected_ncol, expected_lev)?;
    let buf = if can_borrow_contiguous::<T>(ro.as_untyped(), ro.is_c_contiguous())
        && ro.as_slice().is_ok()
    {
        Buf1Or2Or3D::Borrowed3(ro)
    } else {
        Buf1Or2Or3D::Owned(copy_3d_row_major(&ro, sh[0], sh[1], sh[2]))
    };
    Ok((buf, (no, ni)))
}

fn extract_coord_chunk<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<(Vec1Or2<'py>, bool, Option<(usize, usize)>)> {
    macro_rules! try_cast_1d {
        ($arr:ty, $variant:ident) => {
            if obj.cast::<$arr>().is_ok() {
                let ro = obj.extract()?;
                return Ok((
                    Vec1Or2::$variant(finish_coord_1d(ro, name, expected_lev)?),
                    true,
                    None,
                ));
            }
        };
    }
    macro_rules! try_cast_nd {
        ($arr:ty, $variant:ident, $finish:ident) => {
            if obj.cast::<$arr>().is_ok() {
                let ro = obj.extract()?;
                let (buf, layout) = $finish(ro, name, expected_ncol, expected_lev)?;
                return Ok((Vec1Or2::$variant(buf), false, Some(layout)));
            }
        };
    }
    try_cast_1d!(PyArray1<f32>, F32);
    try_cast_1d!(PyArray1<f64>, F64);
    try_cast_nd!(PyArray2<f32>, F32, finish_coord_2d);
    try_cast_nd!(PyArray3<f32>, F32, finish_coord_3d);
    try_cast_nd!(PyArray2<f64>, F64, finish_coord_2d);
    try_cast_nd!(PyArray3<f64>, F64, finish_coord_3d);
    if let Ok(ro1) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        return Ok((
            Vec1Or2::F64(finish_coord_1d(ro1, name, expected_lev)?),
            true,
            None,
        ));
    }
    if let Ok(ro2) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let (buf, layout) = finish_coord_2d(ro2, name, expected_ncol, expected_lev)?;
        return Ok((Vec1Or2::F64(buf), false, Some(layout)));
    }
    let ro3 = obj
        .extract::<PyReadonlyArray3<'py, f64>>()
        .map_err(|_| value_err(format!("{name} must be a 1D/2D/3D float32/float64 array")))?;
    let (buf, layout) = finish_coord_3d(ro3, name, expected_ncol, expected_lev)?;
    Ok((Vec1Or2::F64(buf), false, Some(layout)))
}

#[inline(never)]
fn infer_shape_lev(obj: &Bound<'_, PyAny>, default_cl: usize) -> usize {
    obj.getattr("shape")
        .and_then(|s| {
            let dims: Vec<usize> = s.extract()?;
            Ok(*dims.get(1).or(dims.first()).unwrap_or(&default_cl))
        })
        .unwrap_or(default_cl)
}

fn extract_coord_chunk_matching<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
    expected_layout: (usize, usize),
    primary_name: &str,
) -> PyResult<(Vec1Or2<'py>, bool)> {
    let (buf, is_1d, layout) = extract_coord_chunk(obj, name, expected_ncol, expected_lev)?;
    if let Some(got) = layout {
        ensure_chunk_layout(got, expected_layout, name, primary_name)?;
    }
    Ok((buf, is_1d))
}

fn extract_coord_inferred_matching<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    ncol: usize,
    default_cl: usize,
    expected_layout: (usize, usize),
    primary_name: &str,
) -> PyResult<(Vec1Or2<'py>, bool)> {
    let sh_lev = infer_shape_lev(obj, default_cl);
    extract_coord_chunk_matching(obj, name, ncol, sh_lev, expected_layout, primary_name)
}

fn extract_opt_coord_inferred_matching<'py>(
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    ncol: usize,
    default_cl: usize,
    expected_layout: (usize, usize),
    primary_name: &str,
) -> PyResult<Option<(Vec1Or2<'py>, bool)>> {
    let Some(pc) = obj.filter(|x| !x.is_none()) else {
        return Ok(None);
    };
    Ok(Some(extract_coord_inferred_matching(
        pc,
        name,
        ncol,
        default_cl,
        expected_layout,
        primary_name,
    )?))
}

#[inline(never)]
fn extract_1d_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    crate::ffi::reject_bool_like(obj, name)?;
    let ro = obj
        .extract::<PyReadonlyArray1<'_, f64>>()
        .map_err(|_| value_err(format!("{name} must be a 1D float array")))?;
    Ok(copy_1d_c(ro.py(), &ro))
}

#[inline(never)]
fn extract_opt_1d_f64(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<Vec<f64>>> {
    match obj.filter(|v| !v.is_none()) {
        None => Ok(None),
        Some(v) => Ok(Some(extract_1d_f64(v, name)?)),
    }
}

#[inline(never)]
fn extract_flat_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    crate::ffi::reject_bool_like(obj, name)?;
    if let Ok(ro) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(copy_1d_c(ro.py(), &ro));
    }
    if let Ok(ro2) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let sh = ro2.shape();
        return Ok(copy_2d_row_major(&ro2, sh[0], sh[1]));
    }
    Err(value_err(format!("{name} must be a 1D or 2D float array")))
}

#[inline(never)]
fn extract_opt_flat_f64(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<Vec<f64>>> {
    match obj.filter(|v| !v.is_none()) {
        None => Ok(None),
        Some(v) => Ok(Some(extract_flat_f64(v, name)?)),
    }
}

#[inline(never)]
fn extract_target_1d_or_2d(
    obj: &Bound<'_, PyAny>,
    ncol: usize,
    err_msg: &str,
    min_2d_cols: usize,
    subtract_one: bool,
) -> PyResult<(Vec<f64>, bool, usize)> {
    crate::ffi::reject_bool_like(obj, "target")?;
    if let Ok(r1) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let v = copy_1d_c(r1.py(), &r1);
        let n = if subtract_one {
            v.len().saturating_sub(1)
        } else {
            v.len()
        };
        Ok((v, true, n))
    } else {
        let r2 = obj.extract::<PyReadonlyArray2<'_, f64>>()?;
        let sh = r2.shape();
        if sh[0] != ncol || sh[1] < min_2d_cols {
            return Err(value_err(err_msg.to_owned()));
        }
        let n = if subtract_one {
            sh[1].saturating_sub(1)
        } else {
            sh[1]
        };
        Ok((copy_2d_row_major(&r2, sh[0], sh[1]), false, n))
    }
}

enum ParsedBound {
    None,
    Scalar(f64),
    PerCol(Vec<f64>),
}

impl ParsedBound {
    fn as_spec(&self) -> BoundSpec<'_> {
        match self {
            Self::None => BoundSpec::None,
            Self::Scalar(v) => BoundSpec::Scalar(*v),
            Self::PerCol(s) => BoundSpec::PerColumn(s.as_slice()),
        }
    }
}

#[inline(never)]
fn parse_bound(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
    expected_ncol: usize,
) -> PyResult<ParsedBound> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(ParsedBound::None);
    };
    if let Some(s) = crate::ffi::extract_scalar_f64_checked(val, name)? {
        return Ok(ParsedBound::Scalar(s));
    }
    let v = extract_flat_f64(val, name)?;
    if v.len() == 1 {
        return Ok(ParsedBound::Scalar(v[0]));
    }
    if v.len() != expected_ncol {
        return Err(value_err(format!(
            "{name} len {} != expected ncol {expected_ncol}",
            v.len()
        )));
    }
    Ok(ParsedBound::PerCol(v))
}

#[inline(never)]
fn extract_hybrid_meta(
    py: Python<'_>,
    ak: &Bound<'_, PyAny>,
    bk: &Bound<'_, PyAny>,
    ps: &Bound<'_, PyAny>,
    constants: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, RsThermodynamicConstants)> {
    Ok((
        extract_1d_f64(ak, "ak")?,
        extract_1d_f64(bk, "bk")?,
        extract_flat_f64(ps, "ps")?,
        parse_constants(py, constants)?,
    ))
}

#[inline]
fn vec_to_py1d<'py>(py: Python<'py>, v: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    Array1::from_vec(v).into_pyarray(py)
}

#[inline(never)]
fn vec_to_py2d<'py>(
    py: Python<'py>,
    v: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    crate::ffi::check_numpy_shape_bytes::<f64>(&[rows, cols])?;
    numpy::ndarray::Array2::from_shape_vec((rows, cols), v)
        .map(|arr| arr.into_pyarray(py))
        .map_err(|e| value_err(e.to_string()))
}

#[inline(never)]
fn dict_from_f64_vecs<'py>(
    py: Python<'py>,
    items: Vec<(&'static str, Vec<f64>)>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in items {
        d.set_item(k, vec_to_py1d(py, v))?;
    }
    Ok(d)
}

#[inline(never)]
fn dict_set_opt_f64<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    key: &'static str,
    val: Option<Vec<f64>>,
) -> PyResult<()> {
    match val {
        Some(v) => d.set_item(key, vec_to_py1d(py, v)),
        None => d.set_item(key, py.None()),
    }
}

#[inline(never)]
fn validate_k_range(k_start: isize, k_stop: isize, nlev: usize) -> PyResult<(usize, usize)> {
    if k_start < 0 || k_stop <= k_start || (k_stop as usize) > nlev {
        return Err(value_err(format!(
            "invalid chunk range [{k_start}, {k_stop}) for nlev={nlev}"
        )));
    }
    Ok((k_start as usize, k_stop as usize))
}

#[inline(never)]
fn parse_constants(
    py: Python<'_>,
    constants: Option<&Bound<'_, PyAny>>,
) -> PyResult<RsThermodynamicConstants> {
    Ok(extract_constants(py, constants)?.unwrap_or_default())
}

#[inline]
fn estimate_mem<A: StreamingAccumulator>(
    acc: &A,
    chunk_levels: usize,
) -> PyResult<StreamingMemoryEstimate> {
    acc.estimate_memory_bytes(chunk_levels)
        .map(StreamingMemoryEstimate::from_rs)
        .map_err(error_to_py)
}

#[inline]
fn merge_acc<A: MergeableAccumulator>(dst: &mut A, src: &A) -> PyResult<()> {
    dst.merge(src).map_err(error_to_py)
}

// ============================================================================
// Declarative Macros for Chunk Dispatch & Unified #[pymethods] Generation
// ============================================================================

macro_rules! dispatch_strided_chunk_update {
    (
        $py:expr,
        req: [$($req:ident),+ $(,)?],
        opt: [$($opt:ident),* $(,)?],
        |$T:ident, ($($req_arg:ident),+), ($($opt_arg:ident),*)| $body:expr
    ) => {
        detach_scoped($py, || {
            if $($req.is_f32())&&+ $(&& $opt.is_none_or(|x| x.is_f32()))* {
                type $T = f32;
                $(let $req_arg = $req.as_f32()?;)+
                $(let $opt_arg = $opt.map(|x| x.as_f32()).transpose()?;)*
                $body
            } else {
                type $T = f64;
                $(let $req_arg = $req.as_f64_cow();)+
                $(let $opt_arg = $opt.map(|x| x.as_f64_cow());)*
                $(let $req_arg: &[f64] = &$req_arg;)+
                $(let $opt_arg: Option<&[f64]> = $opt_arg.as_deref();)*
                $body
            }
        })
        .map_err(error_to_py)
    };
}

macro_rules! dispatch_opt_coord_arms {
    ($P:ident, $pr:expr, $ps:ident, $p1d:ident, $body:expr) => {
        match $pr {
            None => {
                type $P = f64;
                let $ps: Option<&[f64]> = None;
                let $p1d = false;
                $body
            }
            Some((p_raw, $p1d)) if p_raw.is_f32() => {
                type $P = f32;
                let $ps = Some(p_raw.as_f32()?);
                $body
            }
            Some((p_raw, $p1d)) => {
                type $P = f64;
                let $ps = Some(p_raw.as_f64()?);
                $body
            }
        }
    };
}

macro_rules! dispatch_chunk_opt_coord {
    (
        $py:expr,
        req: [$($req:ident),+ $(,)?],
        coord: $pr:expr,
        |$T:ident, $P:ident, ($($req_arg:ident),+), $ps:ident, $p1d:ident| $body:expr
    ) => {
        detach_scoped($py, || {
            if $($req.is_f32())&&+ {
                type $T = f32;
                $(let $req_arg = $req.as_f32()?;)+
                dispatch_opt_coord_arms!($P, $pr, $ps, $p1d, $body)
            } else {
                type $T = f64;
                $(let $req_arg = $req.as_f64_cow();)+
                $(let $req_arg: &[f64] = &$req_arg;)+
                dispatch_opt_coord_arms!($P, $pr, $ps, $p1d, $body)
            }
        })
        .map_err(error_to_py)
    };
}

macro_rules! dispatch_req_coord_arms {
    ($C:ident, $cr:expr, $cs:ident, $body:expr) => {
        if $cr.is_f32() {
            type $C = f32;
            let $cs = $cr.as_f32()?;
            $body
        } else {
            type $C = f64;
            let $cs = $cr.as_f64()?;
            $body
        }
    };
}

macro_rules! dispatch_chunk_req_coord {
    (
        $py:expr,
        req: [$($req:ident),+ $(,)?],
        opt: [$($opt:ident),* $(,)?],
        coord: $cr:expr,
        |$T:ident, $C:ident, ($($req_arg:ident),+), ($($opt_arg:ident),*), $cs:ident| $body:expr
    ) => {
        detach_scoped($py, || {
            if $($req.is_f32())&&+ $(&& $opt.is_none_or(|x| x.is_f32()))* {
                type $T = f32;
                $(let $req_arg = $req.as_f32()?;)+
                $(let $opt_arg = $opt.map(|x| x.as_f32()).transpose()?;)*
                dispatch_req_coord_arms!($C, $cr, $cs, $body)
            } else {
                type $T = f64;
                $(let $req_arg = $req.as_f64_cow();)+
                $(let $opt_arg = $opt.map(|x| x.as_f64_cow());)*
                $(let $req_arg: &[f64] = &$req_arg;)+
                $(let $opt_arg: Option<&[f64]> = $opt_arg.as_deref();)*
                dispatch_req_coord_arms!($C, $cr, $cs, $body)
            }
        })
        .map_err(error_to_py)
    };
}

macro_rules! impl_memory_estimate_pymethods {
    ($($field:ident : $ty:ty),+ $(,)?) => {
        #[pymethods]
        impl StreamingMemoryEstimate {
            $(
                #[getter]
                fn $field(&self) -> $ty {
                    self.inner.$field
                }
            )+

            fn as_tuple(&self) -> (u64, u64, u64, u64) {
                self.inner.as_tuple()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                $(d.set_item(stringify!($field), self.inner.$field)?;)+
                Ok(d)
            }

            fn __repr__(&self) -> String {
                format!(
                    "StreamingMemoryEstimate(ncol={}, nlev={}, chunk_levels={}, state_bytes={}, per_level_input_bytes={}, per_chunk_input_bytes={}, tile_scratch_bytes={}, peak_bytes={})",
                    self.inner.ncol,
                    self.inner.nlev,
                    self.inner.chunk_levels,
                    self.inner.state_bytes,
                    self.inner.per_level_input_bytes,
                    self.inner.per_chunk_input_bytes,
                    self.inner.tile_scratch_bytes,
                    self.inner.peak_bytes,
                )
            }
        }
    };
}

/// Outer `#[pymethods]` generator for state wrapper classes (`HydrostaticStreamState`, `ChunkSeamState`).
macro_rules! impl_stream_state_pymethods {
    (
        $Struct:ident,
        method_getters: [$($mg:ident : $mty:ty),* $(,)?],
        field_getters: [$($fg:ident => $field:ident : $fty:ty),* $(,)?],
        { $($item:tt)* }
    ) => {
        #[pymethods]
        impl $Struct {
            $($item)*

            $(
                #[getter]
                fn $mg(&self) -> $mty {
                    self.inner.$mg()
                }
            )*

            $(
                #[getter]
                fn $fg(&self) -> $fty {
                    self.inner.$field
                }
            )*

            fn memory_bytes(&self) -> u64 {
                self.inner.memory_bytes()
            }

            fn reset(&mut self) {
                self.inner.reset();
            }

            fn validate_chunk_range(
                &self,
                k_start: crate::ffi::StrictUsize,
                k_stop: crate::ffi::StrictUsize,
            ) -> PyResult<()> {
                let k_start = k_start.0;
                let k_stop = k_stop.0;
                self.inner
                    .validate_chunk_range(k_start, k_stop)
                    .map_err(error_to_py)
            }
        }
    };
}

/// Outer `#[pymethods]` generator for streaming accumulators.
/// Must expand to a single complete `#[pymethods] impl $Struct` block (PyO3 0.30 requirement).
macro_rules! impl_streaming_pymethods {
    (
        $Struct:ident,
        getters: [$($getter:ident : $gty:ty),* $(,)?],
        $(merge: $merge_fn:ident,)?
        $(finalize_2d: $fin2d:ident,)?
        $(finalize_1d: $fin1d:ident,)?
        { $($item:tt)* }
    ) => {
        #[pymethods]
        impl $Struct {
            $($item)*

            $(
                #[getter]
                fn $getter(&self) -> $gty {
                    self.inner.$getter()
                }
            )*

            $(
                #[pyo3(signature = (consume=false))]
                fn $fin2d<'py>(
                    &mut self,
                    py: Python<'py>,
                    consume: bool,
                ) -> PyResult<Bound<'py, PyArray2<f64>>> {
                    let flat = self
                        .inner
                        .finalize_with_consume(consume)
                        .map_err(error_to_py)?;
                    vec_to_py2d(py, flat, self.inner.ncol(), self.inner.nout())
                }
            )?

            $(
                #[pyo3(signature = (consume=false))]
                fn $fin1d<'py>(
                    &mut self,
                    py: Python<'py>,
                    consume: bool,
                ) -> PyResult<Bound<'py, PyArray1<f64>>> {
                    let out = self
                        .inner
                        .finalize_with_consume(consume)
                        .map_err(error_to_py)?;
                    Ok(vec_to_py1d(py, out))
                }
            )?

            fn estimate_memory_bytes(
                &self,
                chunk_levels: crate::ffi::StrictUsize,
            ) -> PyResult<StreamingMemoryEstimate> {
                let chunk_levels = chunk_levels.0;
                estimate_mem(&self.inner, chunk_levels)
            }

            fn reset(&mut self) {
                self.inner.reset();
            }

            $(
                fn $merge_fn(&mut self, other: &Self) -> PyResult<()> {
                    merge_acc(&mut self.inner, &other.inner)
                }
            )?
        }
    };
}

/// Defines a bottom-up accumulator `#[pyclass]` struct (`inner`, `nlev`, `ncol`) and its unified `#[pymethods]` impl.
macro_rules! define_bottom_up_accumulator {
    (
        $Struct:ident,
        $pyname:literal,
        $RsStruct:ident
        $(, finalize_1d: $fin1d:ident)?
        ;
        { $($item:tt)* }
    ) => {
        #[pyclass(name = $pyname)]
        #[derive(Clone)]
        pub struct $Struct {
            inner: $RsStruct,
            nlev: usize,
            ncol: usize,
        }

        impl_streaming_pymethods!(
            $Struct,
            getters: [],
            $(finalize_1d: $fin1d,)?
            { $($item)* }
        );
    };
}

// ============================================================================
// Core State & Memory Estimate Classes
// ============================================================================

#[pyclass(name = "StreamingMemoryEstimate")]
#[derive(Clone)]
pub struct StreamingMemoryEstimate {
    inner: RsStreamingMemoryEstimate,
}

impl StreamingMemoryEstimate {
    fn from_rs(inner: RsStreamingMemoryEstimate) -> Self {
        Self { inner }
    }
}

impl_memory_estimate_pymethods!(
    state_bytes: u64,
    per_level_input_bytes: u64,
    per_chunk_input_bytes: u64,
    tile_scratch_bytes: u64,
    peak_bytes: u64,
    ncol: usize,
    nlev: usize,
    chunk_levels: usize,
);

#[pyclass(name = "HydrostaticStreamState")]
#[derive(Clone)]
pub struct HydrostaticStreamState {
    inner: RsHydrostaticStreamState,
}

impl_stream_state_pymethods!(
    HydrostaticStreamState,
    method_getters: [
        ncol: usize,
        nlev: usize,
        cursor_k: usize,
        is_hybrid: bool,
        is_reversed: bool,
        n_pure_pressure: usize,
    ],
    field_getters: [],
    {
        #[staticmethod]
        #[pyo3(signature = (ak, bk, ps, phis=None, constants=None))]
        fn new_hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            phis: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let phis_v = extract_opt_flat_f64(phis, "phis")?;
            let inner =
                RsHydrostaticStreamState::new_hybrid(&ak_v, &bk_v, &ps_v, phis_v.as_deref(), tc)
                    .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (ncol, nlev, reversed=false, phis=None, constants=None))]
        fn new_pressure(
            py: Python<'_>,
            ncol: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            reversed: bool,
            phis: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let ncol = ncol.0;
            let nlev = nlev.0;
            let phis_v = extract_opt_flat_f64(phis, "phis")?;
            let tc = parse_constants(py, constants)?;
            let inner = RsHydrostaticStreamState::new_pressure(
                ncol,
                nlev,
                reversed,
                phis_v.as_deref(),
                tc,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }
    }
);

#[pyclass(name = "ChunkSeamState")]
#[derive(Clone)]
pub struct ChunkSeamState {
    inner: RsChunkSeamState,
}

#[inline(never)]
fn parse_direction(direction: &str) -> PyResult<StreamDirection> {
    match direction {
        "bottom_up" => Ok(StreamDirection::BottomUp),
        "top_down" => Ok(StreamDirection::TopDown),
        other => Err(value_err(format!(
            "direction must be 'bottom_up' or 'top_down', got {other:?}"
        ))),
    }
}

impl_stream_state_pymethods!(
    ChunkSeamState,
    method_getters: [],
    field_getters: [
        ncol => ncol: usize,
        nlev => nlev: usize,
        overlap_levels => overlap_levels: usize,
        n_fields => n_fields: usize,
        populated_levels => populated_levels: usize,
        cursor_k => next_k: usize,
    ],
    {
        #[new]
        #[pyo3(signature = (ncol, nlev, overlap_levels=1, n_fields=1, direction="bottom_up", track_done=false, half_seam=false))]
        fn new(
            ncol: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] overlap_levels: usize,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] n_fields: usize,
            direction: &str,
            track_done: bool,
            half_seam: bool,
        ) -> PyResult<Self> {
            let ncol = ncol.0;
            let nlev = nlev.0;
            let dir = parse_direction(direction)?;
            let mut inner =
                RsChunkSeamState::new(ncol, nlev, overlap_levels, n_fields, dir, track_done)
                    .map_err(error_to_py)?;
            if half_seam {
                inner = inner.with_half_seam();
            }
            Ok(Self { inner })
        }

        fn is_all_done(&self) -> bool {
            self.inner.is_all_done()
        }
    }
);

// ============================================================================
// StreamingColumnIntegralAccumulator
// ============================================================================

#[inline(never)]
fn parse_col_mode(
    mode: &str,
    divide_by_g: bool,
    skipna: bool,
    has_q: bool,
    has_ke: bool,
) -> PyResult<StreamingColumnIntegralMode> {
    match mode {
        "generic" | "column_integral" => Ok(StreamingColumnIntegralMode::Generic {
            divide_by_g,
            skipna,
        }),
        "tcwv" => Ok(StreamingColumnIntegralMode::Tcwv { skipna }),
        "ivt" => Ok(StreamingColumnIntegralMode::Ivt { skipna }),
        "column_energy" | "energy" => Ok(StreamingColumnIntegralMode::ColumnEnergy {
            has_q,
            has_ke,
            skipna,
        }),
        other => Err(value_err(format!(
            "unknown StreamingColumnIntegralAccumulator mode {other:?}"
        ))),
    }
}

#[inline(never)]
fn extract_col_common_opts(
    ncol: usize,
    phis: Option<&Bound<'_, PyAny>>,
    p_top: Option<&Bound<'_, PyAny>>,
    p_bottom: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<Vec<f64>>, ParsedBound, ParsedBound)> {
    Ok((
        extract_opt_flat_f64(phis, "phis")?,
        parse_bound(p_top, "p_top", ncol)?,
        parse_bound(p_bottom, "p_bottom", ncol)?,
    ))
}

#[pyclass(name = "StreamingColumnIntegralAccumulator")]
#[derive(Clone)]
pub struct StreamingColumnIntegralAccumulator {
    inner: RsStreamingColumnIntegralAccumulator,
}

impl_streaming_pymethods!(
    StreamingColumnIntegralAccumulator,
    getters: [ncol: usize, nlev: usize, levels_accumulated: usize, is_complete: bool],
    merge: merge,
    {
        #[staticmethod]
        #[pyo3(signature = (mode, ak, bk, ps, phis=None, p_top=None, p_bottom=None, constants=None, input_itemsize=8, divide_by_g=true, skipna=false, has_q=true, has_ke=false))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            mode: &str,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            phis: Option<&Bound<'_, PyAny>>,
            p_top: Option<&Bound<'_, PyAny>>,
            p_bottom: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            divide_by_g: bool,
            skipna: bool,
            has_q: bool,
            has_ke: bool,
        ) -> PyResult<Self> {
            let m = parse_col_mode(mode, divide_by_g, skipna, has_q, has_ke)?;
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let (phis_v, pt_b, pb_b) = extract_col_common_opts(ps_v.len(), phis, p_top, p_bottom)?;
            let inner = RsStreamingColumnIntegralAccumulator::new_hybrid(
                m,
                &ak_v,
                &bk_v,
                &ps_v,
                phis_v.as_deref(),
                pt_b.as_spec(),
                pb_b.as_spec(),
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (mode, ncol, p_half_1d, ps=None, phis=None, p_top=None, p_bottom=None, constants=None, input_itemsize=8, divide_by_g=true, skipna=false, has_q=true, has_ke=false))]
        #[allow(clippy::too_many_arguments)]
        fn half_pressure_1d(
            py: Python<'_>,
            mode: &str,
            ncol: crate::ffi::StrictUsize,
            p_half_1d: &Bound<'_, PyAny>,
            ps: Option<&Bound<'_, PyAny>>,
            phis: Option<&Bound<'_, PyAny>>,
            p_top: Option<&Bound<'_, PyAny>>,
            p_bottom: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            divide_by_g: bool,
            skipna: bool,
            has_q: bool,
            has_ke: bool,
        ) -> PyResult<Self> {
            let ncol = ncol.0;
            let m = parse_col_mode(mode, divide_by_g, skipna, has_q, has_ke)?;
            let ph_v = extract_1d_f64(p_half_1d, "p_half_1d")?;
            let ps_v = extract_opt_flat_f64(ps, "ps")?;
            let (phis_v, pt_b, pb_b) = extract_col_common_opts(ncol, phis, p_top, p_bottom)?;
            let tc = parse_constants(py, constants)?;
            let inner = RsStreamingColumnIntegralAccumulator::new_half_pressure_1d(
                m,
                ncol,
                &ph_v,
                ps_v.as_deref(),
                phis_v.as_deref(),
                pt_b.as_spec(),
                pb_b.as_spec(),
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (mode, ncol, nlev, reversed=false, ps=None, phis=None, p_top=None, p_bottom=None, constants=None, input_itemsize=8, divide_by_g=true, skipna=false, has_q=true, has_ke=false))]
        #[allow(clippy::too_many_arguments)]
        fn half_pressure_chunked(
            py: Python<'_>,
            mode: &str,
            ncol: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            reversed: bool,
            ps: Option<&Bound<'_, PyAny>>,
            phis: Option<&Bound<'_, PyAny>>,
            p_top: Option<&Bound<'_, PyAny>>,
            p_bottom: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            divide_by_g: bool,
            skipna: bool,
            has_q: bool,
            has_ke: bool,
        ) -> PyResult<Self> {
            let ncol = ncol.0;
            let nlev = nlev.0;
            let m = parse_col_mode(mode, divide_by_g, skipna, has_q, has_ke)?;
            let ps_v = extract_opt_flat_f64(ps, "ps")?;
            let (phis_v, pt_b, pb_b) = extract_col_common_opts(ncol, phis, p_top, p_bottom)?;
            let tc = parse_constants(py, constants)?;
            let inner = RsStreamingColumnIntegralAccumulator::new_half_pressure_chunked(
                m,
                ncol,
                nlev,
                reversed,
                ps_v.as_deref(),
                phis_v.as_deref(),
                pt_b.as_spec(),
                pb_b.as_spec(),
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (mode, ncol, p_full_1d, ps=None, phis=None, p_top=None, p_bottom=None, constants=None, input_itemsize=8, divide_by_g=true, skipna=false, has_q=true, has_ke=false))]
        #[allow(clippy::too_many_arguments)]
        fn full_pressure_1d(
            py: Python<'_>,
            mode: &str,
            ncol: crate::ffi::StrictUsize,
            p_full_1d: &Bound<'_, PyAny>,
            ps: Option<&Bound<'_, PyAny>>,
            phis: Option<&Bound<'_, PyAny>>,
            p_top: Option<&Bound<'_, PyAny>>,
            p_bottom: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            divide_by_g: bool,
            skipna: bool,
            has_q: bool,
            has_ke: bool,
        ) -> PyResult<Self> {
    let ncol = ncol.0;
            let m = parse_col_mode(mode, divide_by_g, skipna, has_q, has_ke)?;
            let pf_v = extract_1d_f64(p_full_1d, "p_full_1d")?;
            let ps_v = extract_opt_flat_f64(ps, "ps")?;
            let (phis_v, pt_b, pb_b) = extract_col_common_opts(ncol, phis, p_top, p_bottom)?;
            let tc = parse_constants(py, constants)?;
            let inner = RsStreamingColumnIntegralAccumulator::new_full_pressure_1d(
                m,
                ncol,
                &pf_v,
                ps_v.as_deref(),
                phis_v.as_deref(),
                pt_b.as_spec(),
                pb_b.as_spec(),
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (mode, ncol, nlev, direction="bottom_up", ps=None, phis=None, p_top=None, p_bottom=None, constants=None, input_itemsize=8, divide_by_g=true, skipna=false, has_q=true, has_ke=false))]
        #[allow(clippy::too_many_arguments)]
        fn full_pressure_chunked(
            py: Python<'_>,
            mode: &str,
            ncol: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            direction: &str,
            ps: Option<&Bound<'_, PyAny>>,
            phis: Option<&Bound<'_, PyAny>>,
            p_top: Option<&Bound<'_, PyAny>>,
            p_bottom: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            divide_by_g: bool,
            skipna: bool,
            has_q: bool,
            has_ke: bool,
        ) -> PyResult<Self> {
    let ncol = ncol.0;
    let nlev = nlev.0;
            let m = parse_col_mode(mode, divide_by_g, skipna, has_q, has_ke)?;
            let dir = parse_direction(direction)?;
            let ps_v = extract_opt_flat_f64(ps, "ps")?;
            let (phis_v, pt_b, pb_b) = extract_col_common_opts(ncol, phis, p_top, p_bottom)?;
            let tc = parse_constants(py, constants)?;
            let inner = RsStreamingColumnIntegralAccumulator::new_full_pressure_chunked(
                m,
                ncol,
                nlev,
                dir,
                ps_v.as_deref(),
                phis_v.as_deref(),
                pt_b.as_spec(),
                pb_b.as_spec(),
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[pyo3(signature = (k_start, k_stop, values, p_chunk=None))]
        fn update_scalar(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            values: &Bound<'_, PyAny>,
            p_chunk: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<()> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
            let cl = ke - ks;
            let ncol = self.inner.ncol();
            let (vbuf, n_outer, n_inner) = extract_strided_chunk(values, "values", ncol, cl)?;
            let p_parsed = extract_opt_coord_inferred_matching(
                p_chunk,
                "p_chunk",
                ncol,
                cl,
                (n_outer, n_inner),
                "values",
            )?;
            let vr = vbuf.as_slice();
            let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));

            dispatch_chunk_opt_coord!(py, req: [vr], coord: pr, |T, P, (vs), ps, p1d| {
                self.inner
                    .update_scalar_chunk::<T, P>(ks, ke, vs, ps, p1d, n_outer, n_inner)
            })
        }

        #[pyo3(signature = (k_start, k_stop, q, u, v, p_chunk=None))]
        fn update_ivt(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            q: &Bound<'_, PyAny>,
            u: &Bound<'_, PyAny>,
            v: &Bound<'_, PyAny>,
            p_chunk: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<()> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
            let cl = ke - ks;
            let ncol = self.inner.ncol();
            let (qbuf, n_outer, n_inner) = extract_strided_chunk(q, "q", ncol, cl)?;
            let ubuf = extract_strided_chunk_matching(u, "u", ncol, cl, (n_outer, n_inner), "q")?;
            let vbuf = extract_strided_chunk_matching(v, "v", ncol, cl, (n_outer, n_inner), "q")?;
            let p_parsed = extract_opt_coord_inferred_matching(
                p_chunk,
                "p_chunk",
                ncol,
                cl,
                (n_outer, n_inner),
                "q",
            )?;
            let (qr, ur, vr) = (qbuf.as_slice(), ubuf.as_slice(), vbuf.as_slice());
            let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));

            dispatch_chunk_opt_coord!(py, req: [qr, ur, vr], coord: pr, |T, P, (qs, us, vs), ps, p1d| {
                self.inner
                    .update_ivt_chunk::<T, P>(ks, ke, qs, us, vs, ps, p1d, n_outer, n_inner)
            })
        }

        #[pyo3(signature = (k_start, k_stop, t, q=None, phi=None, u=None, v=None, p_chunk=None))]
        #[allow(clippy::too_many_arguments)]
        fn update_energy(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            t: &Bound<'_, PyAny>,
            q: Option<&Bound<'_, PyAny>>,
            phi: Option<&Bound<'_, PyAny>>,
            u: Option<&Bound<'_, PyAny>>,
            v: Option<&Bound<'_, PyAny>>,
            p_chunk: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<()> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
            let cl = ke - ks;
            let ncol = self.inner.ncol();
            let (tbuf, n_outer, n_inner) = extract_strided_chunk(t, "t", ncol, cl)?;
            let qbuf =
                extract_opt_strided_chunk_matching(q, "q", ncol, cl, (n_outer, n_inner), "t")?;
            let phibuf =
                extract_opt_strided_chunk_matching(phi, "phi", ncol, cl, (n_outer, n_inner), "t")?;
            let ubuf =
                extract_opt_strided_chunk_matching(u, "u", ncol, cl, (n_outer, n_inner), "t")?;
            let vbuf =
                extract_opt_strided_chunk_matching(v, "v", ncol, cl, (n_outer, n_inner), "t")?;
            let p_parsed = extract_opt_coord_inferred_matching(
                p_chunk,
                "p_chunk",
                ncol,
                cl,
                (n_outer, n_inner),
                "t",
            )?;

            let tr = tbuf.as_slice();
            let qr = qbuf.as_ref().map(|b| b.as_slice());
            let phir = phibuf.as_ref().map(|b| b.as_slice());
            let ur = ubuf.as_ref().map(|b| b.as_slice());
            let vr = vbuf.as_ref().map(|b| b.as_slice());
            let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));

            let all_t_f32 = tr.is_f32()
                && qr.is_none_or(|r| r.is_f32())
                && ur.is_none_or(|r| r.is_f32())
                && vr.is_none_or(|r| r.is_f32());

            macro_rules! call_energy_coord {
                ($t:ty, $phi:ty, $ts:expr, $qs:expr, $phs:expr, $us:expr, $vs:expr) => {
                    dispatch_opt_coord_arms!(P, pr, ps, p1d, {
                        self.inner.update_energy_chunk::<$t, $phi, P>(
                            ks, ke, $ts, $qs, $phs, $us, $vs, ps, p1d, n_outer, n_inner,
                        )
                    })
                };
            }

            detach_scoped(py, || {
                if all_t_f32 {
                    let ts = tr.as_f32()?;
                    let qs = qr.map(|r| r.as_f32()).transpose()?;
                    let us = ur.map(|r| r.as_f32()).transpose()?;
                    let vs = vr.map(|r| r.as_f32()).transpose()?;
                    match phir {
                        None => call_energy_coord!(f32, f32, ts, qs, None, us, vs),
                        Some(pb) if pb.is_f32() => {
                            call_energy_coord!(f32, f32, ts, qs, Some(pb.as_f32()?), us, vs)
                        }
                        Some(pb) => call_energy_coord!(f32, f64, ts, qs, Some(pb.as_f64()?), us, vs),
                    }
                } else {
                    let t64 = tr.as_f64_cow();
                    let q64 = qr.map(|r| r.as_f64_cow());
                    let u64 = ur.map(|r| r.as_f64_cow());
                    let v64 = vr.map(|r| r.as_f64_cow());
                    let phi64 = phir.map(|b| b.as_f64_cow());
                    call_energy_coord!(
                        f64,
                        f64,
                        &t64,
                        q64.as_deref(),
                        phi64.as_deref(),
                        u64.as_deref(),
                        v64.as_deref()
                    )
                }
            })
            .map_err(error_to_py)
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Py<PyAny>> {
            let out = self
                .inner
                .finalize_with_consume(consume)
                .map_err(error_to_py)?;
            match out {
                StreamingColumnIntegralOutput::Generic(v)
                | StreamingColumnIntegralOutput::Tcwv(v) => {
                    Ok(vec_to_py1d(py, v).into_any().unbind())
                }
                StreamingColumnIntegralOutput::Ivt { u, v, magnitude } => {
                    let tup = (
                        vec_to_py1d(py, u),
                        vec_to_py1d(py, v),
                        vec_to_py1d(py, magnitude),
                    );
                    Ok(tup.into_pyobject(py)?.into_any().unbind())
                }
                StreamingColumnIntegralOutput::ColumnEnergy(ce) => {
                    let d = dict_from_f64_vecs(py, vec![("dse", ce.dse)])?;
                    dict_set_opt_f64(py, &d, "mse", ce.mse)?;
                    dict_set_opt_f64(py, &d, "ke", ce.ke)?;
                    Ok(d.into_any().unbind())
                }
            }
        }
    }
);

// ============================================================================
// StreamingBudgetAccumulator + finalize_budget
// ============================================================================

#[inline(never)]
fn budget_moments_to_py<'py>(
    py: Python<'py>,
    m: BudgetMomentResult,
) -> PyResult<Bound<'py, PyDict>> {
    dict_from_f64_vecs(
        py,
        vec![
            ("m_dry", m.m_dry),
            ("m_q", m.m_q),
            ("m_lq", m.m_lq),
            ("m_h", m.m_h),
            ("m_h_storage", m.m_h_storage),
            ("f_dry_u", m.f_dry_u),
            ("f_dry_v", m.f_dry_v),
            ("f_q_u", m.f_q_u),
            ("f_q_v", m.f_q_v),
            ("f_lq_u", m.f_lq_u),
            ("f_lq_v", m.f_lq_v),
            ("f_h_u", m.f_h_u),
            ("f_h_v", m.f_h_v),
            ("m_uu", m.m_uu),
            ("m_uv", m.m_uv),
            ("m_vv", m.m_vv),
            ("f_ku", m.f_ku),
            ("f_kv", m.f_kv),
        ],
    )
}

#[inline(never)]
fn finalized_budget_to_py<'py>(
    py: Python<'py>,
    f: FinalizedBudgetResult,
    include_total_storage: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut entries = vec![
        ("f_dry_u", f.f_dry_u),
        ("f_dry_v", f.f_dry_v),
        ("f_q_u", f.f_q_u),
        ("f_q_v", f.f_q_v),
        ("f_lq_u", f.f_lq_u),
        ("f_lq_v", f.f_lq_v),
        ("f_h_u", f.f_h_u),
        ("f_h_v", f.f_h_v),
        ("m_k", f.m_k),
        ("f_ku", f.f_ku),
        ("f_kv", f.f_kv),
        ("f_total_u", f.f_total_u),
        ("f_total_v", f.f_total_v),
    ];
    if include_total_storage {
        entries.push(("m_total_storage", f.m_total_storage));
    }
    dict_from_f64_vecs(py, entries)
}

#[inline(never)]
fn parse_budget_config(
    divide_by_g: bool,
    skipna: bool,
    enthalpy_reference_temp: Option<&Bound<'_, PyAny>>,
    input_itemsize: usize,
    formulation: &str,
) -> PyResult<BudgetConfig> {
    let formulation = BudgetFormulation::parse(formulation).map_err(error_to_py)?;
    let t_ref = match enthalpy_reference_temp {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let val = crate::ffi::extract_scalar_f64_checked(obj, "enthalpy_reference_temp")?
                .ok_or_else(|| {
                    crate::type_err(
                        "enthalpy_reference_temp must be a real float or None".to_owned(),
                    )
                })?;
            Some(val)
        }
    };
    Ok(BudgetConfig {
        divide_by_g,
        skipna,
        enthalpy_reference_temp: t_ref,
        input_itemsize: input_itemsize.max(4),
        formulation,
    })
}

#[pyclass(name = "StreamingBudgetAccumulator")]
#[derive(Clone)]
pub struct StreamingBudgetAccumulator {
    inner: RsStreamingBudgetAccumulator,
}

impl_streaming_pymethods!(
    StreamingBudgetAccumulator,
    getters: [ncol: usize, nlev: usize, levels_accumulated: usize, is_complete: bool],
    merge: merge,
    {
        #[staticmethod]
        #[pyo3(signature = (ak, bk, ps, phis=None, constants=None, skipna=false, enthalpy_reference_temp=None, divide_by_g=true, input_itemsize=4, formulation="coupled"))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            phis: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            skipna: bool,
            enthalpy_reference_temp: Option<&Bound<'_, PyAny>>,
            divide_by_g: bool,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            formulation: &str,
        ) -> PyResult<Self> {
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let phis_v = extract_opt_flat_f64(phis, "phis")?;
            let cfg = parse_budget_config(
                divide_by_g,
                skipna,
                enthalpy_reference_temp,
                input_itemsize,
                formulation,
            )?;
            let inner = RsStreamingBudgetAccumulator::new_hybrid(
                &ak_v,
                &bk_v,
                &ps_v,
                phis_v.as_deref(),
                tc,
                cfg,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (ncol, nlev, reversed=false, phis=None, constants=None, skipna=false, enthalpy_reference_temp=None, divide_by_g=true, input_itemsize=4, formulation="coupled"))]
        #[allow(clippy::too_many_arguments)]
        fn pressure(
            py: Python<'_>,
            ncol: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            reversed: bool,
            phis: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            skipna: bool,
            enthalpy_reference_temp: Option<&Bound<'_, PyAny>>,
            divide_by_g: bool,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            formulation: &str,
        ) -> PyResult<Self> {
    let ncol = ncol.0;
    let nlev = nlev.0;
            let phis_v = extract_opt_flat_f64(phis, "phis")?;
            let tc = parse_constants(py, constants)?;
            let cfg = parse_budget_config(
                divide_by_g,
                skipna,
                enthalpy_reference_temp,
                input_itemsize,
                formulation,
            )?;
            let inner = RsStreamingBudgetAccumulator::new_pressure(
                ncol,
                nlev,
                reversed,
                phis_v.as_deref(),
                tc,
                cfg,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[getter]
        fn formulation(&self) -> &'static str {
            self.inner.formulation().as_str()
        }

        #[pyo3(signature = (k_start, k_stop, u, v, q, t, phi=None, p_half=None))]
        #[allow(clippy::too_many_arguments)]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            u: &Bound<'_, PyAny>,
            v: &Bound<'_, PyAny>,
            q: &Bound<'_, PyAny>,
            t: &Bound<'_, PyAny>,
            phi: Option<&Bound<'_, PyAny>>,
            p_half: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<()> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
            let cl = ke - ks;
            let ncol = self.inner.ncol();
            let (ubuf, n_outer, n_inner) = extract_strided_chunk(u, "u", ncol, cl)?;
            let vbuf = extract_strided_chunk_matching(v, "v", ncol, cl, (n_outer, n_inner), "u")?;
            let qbuf = extract_strided_chunk_matching(q, "q", ncol, cl, (n_outer, n_inner), "u")?;
            let tbuf = extract_strided_chunk_matching(t, "t", ncol, cl, (n_outer, n_inner), "u")?;
            let phibuf =
                extract_opt_strided_chunk_matching(phi, "phi", ncol, cl, (n_outer, n_inner), "u")?;
            let p_parsed = p_half
                .filter(|x| !x.is_none())
                .map(|x| {
                    extract_coord_chunk_matching(x, "p_half", ncol, cl + 1, (n_outer, n_inner), "u")
                })
                .transpose()?;

            let is_hyb = self.inner.hydrostatic().is_hybrid();
            if is_hyb && p_parsed.is_some() {
                return Err(error_to_py(FullposError::InvalidArgument(
                    "p_half must be None for hybrid StreamingBudgetAccumulator".to_owned(),
                )));
            }
            if !is_hyb && p_parsed.is_none() {
                return Err(error_to_py(FullposError::InvalidArgument(
                    "p_half is required for pressure-mode StreamingBudgetAccumulator".to_owned(),
                )));
            }

            let (ur, vr, qr, tr) = (
                ubuf.as_slice(),
                vbuf.as_slice(),
                qbuf.as_slice(),
                tbuf.as_slice(),
            );
            let phir = phibuf.as_ref().map(|b| b.as_slice());
            let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));
            let all_f32 = ur.is_f32() && vr.is_f32() && qr.is_f32() && tr.is_f32();

            macro_rules! call_hyb {
                ($phi:ty, $us:expr, $vs:expr, $qs:expr, $ts:expr, $phs:expr) => {
                    self.inner.update_hybrid_chunk::<f32, $phi>(
                        ks, ke, $us, $vs, $qs, $ts, $phs, n_outer, n_inner,
                    )
                };
            }
            macro_rules! call_pres_phi {
                ($p:ty, $us:expr, $vs:expr, $qs:expr, $ts:expr, $ps:expr, $p1d:expr) => {
                    match phir {
                        None => self.inner.update_pressure_chunk::<f32, $p, f64>(
                            ks, ke, $us, $vs, $qs, $ts, $ps, $p1d, None, n_outer, n_inner,
                        ),
                        Some(qb) if qb.is_f32() => {
                            self.inner.update_pressure_chunk::<f32, $p, f32>(
                                ks,
                                ke,
                                $us,
                                $vs,
                                $qs,
                                $ts,
                                $ps,
                                $p1d,
                                Some(qb.as_f32()?),
                                n_outer,
                                n_inner,
                            )
                        }
                        Some(qb) => self.inner.update_pressure_chunk::<f32, $p, f64>(
                            ks,
                            ke,
                            $us,
                            $vs,
                            $qs,
                            $ts,
                            $ps,
                            $p1d,
                            Some(qb.as_f64()?),
                            n_outer,
                            n_inner,
                        ),
                    }
                };
            }

            detach_scoped(py, || {
                if is_hyb {
                    if all_f32 {
                        let (us, vs, qs, ts) =
                            (ur.as_f32()?, vr.as_f32()?, qr.as_f32()?, tr.as_f32()?);
                        match phir {
                            None => call_hyb!(f64, us, vs, qs, ts, None),
                            Some(pb) if pb.is_f32() => {
                                call_hyb!(f32, us, vs, qs, ts, Some(pb.as_f32()?))
                            }
                            Some(pb) => call_hyb!(f64, us, vs, qs, ts, Some(pb.as_f64()?)),
                        }
                    } else {
                        let (u64, v64, q64, t64) = (
                            ur.as_f64_cow(),
                            vr.as_f64_cow(),
                            qr.as_f64_cow(),
                            tr.as_f64_cow(),
                        );
                        let p64 = phir.map(|b| b.as_f64_cow());
                        self.inner.update_hybrid_chunk::<f64, f64>(
                            ks,
                            ke,
                            &u64,
                            &v64,
                            &q64,
                            &t64,
                            p64.as_deref(),
                            n_outer,
                            n_inner,
                        )
                    }
                } else {
                    let Some((pb, p1d)) = pr else {
                        return Err(FullposError::InvalidArgument(
                            "p_half is required for pressure-mode StreamingBudgetAccumulator"
                                .to_owned(),
                        ));
                    };
                    if all_f32 {
                        let (us, vs, qs, ts) =
                            (ur.as_f32()?, vr.as_f32()?, qr.as_f32()?, tr.as_f32()?);
                        if pb.is_f32() {
                            call_pres_phi!(f32, us, vs, qs, ts, pb.as_f32()?, p1d)
                        } else {
                            call_pres_phi!(f64, us, vs, qs, ts, pb.as_f64()?, p1d)
                        }
                    } else {
                        let (u64, v64, q64, t64) = (
                            ur.as_f64_cow(),
                            vr.as_f64_cow(),
                            qr.as_f64_cow(),
                            tr.as_f64_cow(),
                        );
                        let phi64 = phir.map(|b| b.as_f64_cow());
                        dispatch_req_coord_arms!(P, pb, ps, {
                            self.inner.update_pressure_chunk::<f64, P, f64>(
                                ks,
                                ke,
                                &u64,
                                &v64,
                                &q64,
                                &t64,
                                ps,
                                p1d,
                                phi64.as_deref(),
                                n_outer,
                                n_inner,
                            )
                        })
                    }
                }
            })
            .map_err(error_to_py)
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyDict>> {
            let m = self
                .inner
                .finalize_with_consume(consume)
                .map_err(error_to_py)?;
            budget_moments_to_py(py, m)
        }

        #[pyo3(signature = (du, dv, consume=false))]
        fn finalize_budget<'py>(
            &mut self,
            py: Python<'py>,
            du: &Bound<'_, PyAny>,
            dv: &Bound<'_, PyAny>,
            consume: bool,
        ) -> PyResult<Bound<'py, PyDict>> {
            let du_v = extract_flat_f64(du, "du")?;
            let dv_v = extract_flat_f64(dv, "dv")?;
            let f = self
                .inner
                .finalize_budget_with_consume(&du_v, &dv_v, consume)
                .map_err(error_to_py)?;
            finalized_budget_to_py(py, f, true)
        }
    }
);

#[pyfunction]
fn finalize_budget<'py>(
    py: Python<'py>,
    moments: &Bound<'_, PyDict>,
    du: &Bound<'_, PyAny>,
    dv: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let get_v = |key: &str| -> PyResult<Vec<f64>> {
        let item = moments
            .get_item(key)?
            .ok_or_else(|| value_err(format!("moments dict missing key {key:?}")))?;
        extract_flat_f64(&item, key)
    };
    let has_h_storage = moments.contains("m_h_storage")?;
    let m_dry = get_v("m_dry")?;
    let m_h_storage = if has_h_storage {
        get_v("m_h_storage")?
    } else {
        vec![0.0; m_dry.len()]
    };
    let rs_m = BudgetMomentResult {
        m_dry,
        m_q: get_v("m_q")?,
        m_lq: get_v("m_lq")?,
        m_h: get_v("m_h")?,
        m_h_storage,
        f_dry_u: get_v("f_dry_u")?,
        f_dry_v: get_v("f_dry_v")?,
        f_q_u: get_v("f_q_u")?,
        f_q_v: get_v("f_q_v")?,
        f_lq_u: get_v("f_lq_u")?,
        f_lq_v: get_v("f_lq_v")?,
        f_h_u: get_v("f_h_u")?,
        f_h_v: get_v("f_h_v")?,
        m_uu: get_v("m_uu")?,
        m_uv: get_v("m_uv")?,
        m_vv: get_v("m_vv")?,
        f_ku: get_v("f_ku")?,
        f_kv: get_v("f_kv")?,
    };
    let du_v = extract_flat_f64(du, "du")?;
    let dv_v = extract_flat_f64(dv, "dv")?;
    let f = detach_scoped(py, || rs_finalize_budget(&rs_m, &du_v, &dv_v)).map_err(error_to_py)?;
    finalized_budget_to_py(py, f, has_h_storage)
}

// ============================================================================
// Conservative Remapping, Vertical Interpolation, Ocean
// ============================================================================

#[inline(never)]
fn parse_remap_cfg(
    method: &str,
    out_of_bounds: &str,
    positive_definite: bool,
) -> PyResult<ConservativeRemapConfig> {
    let m = match method.to_ascii_lowercase().as_str() {
        "pwc" | "piecewise_constant" | "constant" => ConservativeRemapMethod::PiecewiseConstant,
        "ppm" | "piecewise_parabolic" => ConservativeRemapMethod::Ppm,
        other => {
            return Err(value_err(format!(
                "unknown conservative remap method {other:?}"
            )));
        }
    };
    let oob = match out_of_bounds.to_ascii_lowercase().as_str() {
        "nan" => OutOfBoundsPolicy::Nan,
        "clamp" => OutOfBoundsPolicy::Clamp,
        "renormalize" => OutOfBoundsPolicy::Renormalize,
        other => {
            return Err(value_err(format!("unknown out_of_bounds policy {other:?}")));
        }
    };
    Ok(ConservativeRemapConfig {
        method: m,
        out_of_bounds: oob,
        positive_definite,
    })
}

#[pyclass(name = "StreamingConservativeRemapAccumulator")]
#[derive(Clone)]
pub struct StreamingConservativeRemapAccumulator {
    inner: RsStreamingConservativeRemapAccumulator,
}

impl_streaming_pymethods!(
    StreamingConservativeRemapAccumulator,
    getters: [ncol: usize, nlev: usize, nout: usize],
    finalize_2d: finalize,
    {
        #[staticmethod]
        #[pyo3(signature = (ak, bk, ps, tgt_p_half, method="ppm", out_of_bounds="nan", positive_definite=false, input_itemsize=8))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid_to_pressures(
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            tgt_p_half: &Bound<'_, PyAny>,
            method: &str,
            out_of_bounds: &str,
            positive_definite: bool,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
        ) -> PyResult<Self> {
            let ak_v = extract_1d_f64(ak, "ak")?;
            let bk_v = extract_1d_f64(bk, "bk")?;
            let ps_v = extract_flat_f64(ps, "ps")?;
            let ncol = ps_v.len();
            let (tgt_v, tgt_is_1d, nout) =
                extract_target_1d_or_2d(tgt_p_half, ncol, "invalid tgt_p_half shape", 2, true)?;
            let cfg = parse_remap_cfg(method, out_of_bounds, positive_definite)?;
            let inner = RsStreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
                &ak_v,
                &bk_v,
                &ps_v,
                &tgt_v,
                tgt_is_1d,
                nout,
                cfg,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (ncol, nlev, tgt_p_half, src_p_half_1d=None, method="ppm", out_of_bounds="nan", positive_definite=false, input_itemsize=8))]
        #[allow(clippy::too_many_arguments)]
        fn pressures(
            ncol: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            tgt_p_half: &Bound<'_, PyAny>,
            src_p_half_1d: Option<&Bound<'_, PyAny>>,
            method: &str,
            out_of_bounds: &str,
            positive_definite: bool,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
        ) -> PyResult<Self> {
    let ncol = ncol.0;
    let nlev = nlev.0;
            let src_v = extract_opt_1d_f64(src_p_half_1d, "src_p_half_1d")?;
            let (tgt_v, tgt_is_1d, nout) =
                extract_target_1d_or_2d(tgt_p_half, ncol, "invalid tgt_p_half shape", 2, true)?;
            let cfg = parse_remap_cfg(method, out_of_bounds, positive_definite)?;
            let inner = RsStreamingConservativeRemapAccumulator::new_pressures(
                ncol,
                nlev,
                src_v.as_deref(),
                &tgt_v,
                tgt_is_1d,
                nout,
                cfg,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (ak, bk, ps, tgt_ak, tgt_bk, tgt_ps=None, method="ppm", out_of_bounds="nan", positive_definite=false, input_itemsize=8))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid_to_hybrid(
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            tgt_ak: &Bound<'_, PyAny>,
            tgt_bk: &Bound<'_, PyAny>,
            tgt_ps: Option<&Bound<'_, PyAny>>,
            method: &str,
            out_of_bounds: &str,
            positive_definite: bool,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
        ) -> PyResult<Self> {
            let ak_v = extract_1d_f64(ak, "ak")?;
            let bk_v = extract_1d_f64(bk, "bk")?;
            let ps_v = extract_flat_f64(ps, "ps")?;
            let tgt_ak_v = extract_1d_f64(tgt_ak, "tgt_ak")?;
            let tgt_bk_v = extract_1d_f64(tgt_bk, "tgt_bk")?;
            let tgt_ps_v = tgt_ps
                .filter(|x| !x.is_none())
                .map(|x| extract_flat_f64(x, "tgt_ps"))
                .transpose()?;
            let cfg = parse_remap_cfg(method, out_of_bounds, positive_definite)?;
            let inner = RsStreamingConservativeRemapAccumulator::new_hybrid_to_hybrid(
                &ak_v,
                &bk_v,
                &ps_v,
                &tgt_ak_v,
                &tgt_bk_v,
                tgt_ps_v.as_deref(),
                cfg,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (ncol, nlev, tgt_ak, tgt_bk, tgt_ps, src_p_half_1d=None, method="ppm", out_of_bounds="nan", positive_definite=false, input_itemsize=8))]
        #[allow(clippy::too_many_arguments)]
        fn pressures_to_hybrid(
            ncol: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            tgt_ak: &Bound<'_, PyAny>,
            tgt_bk: &Bound<'_, PyAny>,
            tgt_ps: &Bound<'_, PyAny>,
            src_p_half_1d: Option<&Bound<'_, PyAny>>,
            method: &str,
            out_of_bounds: &str,
            positive_definite: bool,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
        ) -> PyResult<Self> {
    let ncol = ncol.0;
    let nlev = nlev.0;
            let src_v = extract_opt_1d_f64(src_p_half_1d, "src_p_half_1d")?;
            let tgt_ak_v = extract_1d_f64(tgt_ak, "tgt_ak")?;
            let tgt_bk_v = extract_1d_f64(tgt_bk, "tgt_bk")?;
            let tgt_ps_v = extract_flat_f64(tgt_ps, "tgt_ps")?;
            let cfg = parse_remap_cfg(method, out_of_bounds, positive_definite)?;
            let inner = RsStreamingConservativeRemapAccumulator::new_pressures_to_hybrid(
                ncol,
                nlev,
                src_v.as_deref(),
                &tgt_ak_v,
                &tgt_bk_v,
                &tgt_ps_v,
                cfg,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[pyo3(signature = (k_start, k_stop, values, src_p_half=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            values: &Bound<'_, PyAny>,
            src_p_half: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<()> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
            let cl = ke - ks;
            let ncol = self.inner.ncol();
            let (vbuf, n_outer, n_inner) = extract_strided_chunk(values, "values", ncol, cl)?;
            let p_parsed = src_p_half
                .filter(|x| !x.is_none())
                .map(|x| {
                    extract_coord_chunk_matching(
                        x,
                        "src_p_half",
                        ncol,
                        cl + 1,
                        (n_outer, n_inner),
                        "values",
                    )
                })
                .transpose()?;
            let vr = vbuf.as_slice();
            let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));

            dispatch_chunk_opt_coord!(py, req: [vr], coord: pr, |T, P, (vs), ps, p1d| {
                self.inner
                    .update_chunk::<T, P>(ks, ke, vs, ps, p1d, n_outer, n_inner)
            })
        }
    }
);

#[pyclass(name = "StreamingVerticalInterpAccumulator")]
#[derive(Clone)]
pub struct StreamingVerticalInterpAccumulator {
    inner: RsStreamingVerticalInterpAccumulator,
}

#[inline(never)]
fn parse_vertical_interp_mode(mode: &str, extrapolate: bool) -> PyResult<VerticalStreamInterpMode> {
    match mode.to_ascii_lowercase().as_str() {
        "ppq" => Ok(VerticalStreamInterpMode::Ppq),
        "ppt" => Ok(VerticalStreamInterpMode::Ppt { extrapolate }),
        "ppuv" => Ok(VerticalStreamInterpMode::Ppuv),
        "ppgeop" => Ok(VerticalStreamInterpMode::Ppgeop { extrapolate }),
        other => Err(value_err(format!("unknown vertical interp mode {other:?}"))),
    }
}

impl_streaming_pymethods!(
    StreamingVerticalInterpAccumulator,
    getters: [ncol: usize, nlev: usize, nout: usize],
    {
        #[staticmethod]
        #[pyo3(signature = (mode, ak, bk, ps, target_pressures, orog=None, extrapolate=true, constants=None, input_itemsize=8, extrap_config=None))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            mode: &str,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            target_pressures: &Bound<'_, PyAny>,
            orog: Option<&Bound<'_, PyAny>>,
            extrapolate: bool,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            extrap_config: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let vm = parse_vertical_interp_mode(mode, extrapolate)?;
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let extrap = crate::vertical::pp_extrap_config_from_opt(py, extrap_config)?;
            let orog_v = extract_opt_flat_f64(orog, "orog")?;
            let (tgt_v, tgt_1d, nout) = extract_target_1d_or_2d(
                target_pressures,
                ps_v.len(),
                "target_pressures ncol mismatch",
                0,
                false,
            )?;
            let inner = RsStreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
                vm,
                &ak_v,
                &bk_v,
                &ps_v,
                orog_v.as_deref(),
                &tgt_v,
                tgt_1d,
                nout,
                tc,
                extrap,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[pyo3(signature = (k_start, k_stop, f0, f1=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            f0: &Bound<'_, PyAny>,
            f1: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<()> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
            let cl = ke - ks;
            let ncol = self.inner.ncol();
            let (b0, n_outer, n_inner) = extract_strided_chunk(f0, "f0", ncol, cl)?;
            let b1 =
                extract_opt_strided_chunk_matching(f1, "f1", ncol, cl, (n_outer, n_inner), "f0")?;

            let r0 = b0.as_slice();
            let r1 = b1.as_ref().map(|x| x.as_slice());

            dispatch_strided_chunk_update!(py, req: [r0], opt: [r1], |T, (s0), (s1)| {
                self.inner
                    .update_chunk::<T>(ks, ke, s0, s1, n_outer, n_inner)
            })
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Py<PyAny>> {
            let (v0, v1_opt) = self
                .inner
                .finalize_typed_with_consume(consume)
                .map_err(error_to_py)?;
            let ncol = self.inner.ncol();
            let nout = self.inner.nout();
            let buf_to_py = |buf: fullpos_vertical::streaming_remap::InterpOutBuf| match buf {
                fullpos_vertical::streaming_remap::InterpOutBuf::F64(v) => {
                    into_c_pyarray2(py, v, ncol, nout)
                }
                fullpos_vertical::streaming_remap::InterpOutBuf::F32(v) => {
                    into_c_pyarray2(py, v, ncol, nout)
                }
            };
            let a0 = buf_to_py(v0)?;
            match v1_opt {
                None => Ok(a0.unbind()),
                Some(v1) => {
                    let a1 = buf_to_py(v1)?;
                    Ok((a0, a1).into_pyobject(py)?.into_any().unbind())
                }
            }
        }
    }
);

#[pyclass(name = "StreamingOceanVerticalAccumulator")]
#[derive(Clone)]
pub struct StreamingOceanVerticalAccumulator {
    inner: RsStreamingOceanVerticalAccumulator,
}

#[inline(never)]
fn parse_ocean_mode(
    mode: &str,
    method: &str,
    extrapolate: &str,
    eos: &str,
    p_ref: f64,
    inversion_mode: &str,
) -> PyResult<OceanStreamMode> {
    let dm = match method.to_ascii_lowercase().as_str() {
        "linear" => OceanDepthMethod::Linear,
        "pchip" => OceanDepthMethod::Pchip,
        other => return Err(value_err(format!("unknown ocean method {other:?}"))),
    };
    let ex = match extrapolate.to_ascii_lowercase().as_str() {
        "nan" => OceanExtrapolateMode::Nan,
        "clamp" => OceanExtrapolateMode::Clamp,
        other => return Err(value_err(format!("unknown ocean extrapolate {other:?}"))),
    };
    let oe = match eos.to_ascii_lowercase().as_str() {
        "teos10" | "gsw" => OceanEos::Teos10,
        "eos80" | "unesco" => OceanEos::Eos80,
        "jm95" | "jackett_mcdougall95" => OceanEos::JackettMcDougall95,
        other => return Err(value_err(format!("unknown ocean eos {other:?}"))),
    };
    let im = match inversion_mode.to_ascii_lowercase().as_str() {
        "monotone_envelope" | "envelope" => IsopycnalInversionMode::MonotoneEnvelope,
        "deepest" | "deepest_crossing" => IsopycnalInversionMode::DeepestCrossing,
        "first" | "first_crossing" | "shallowest" => IsopycnalInversionMode::FirstCrossing,
        other => return Err(value_err(format!("unknown inversion_mode {other:?}"))),
    };
    match mode.to_ascii_lowercase().as_str() {
        "conservative" | "conservative_depth" => Ok(OceanStreamMode::ConservativeDepth),
        "depth" => Ok(OceanStreamMode::Depth {
            method: dm,
            extrapolate: ex,
        }),
        "isopycnal" => Ok(OceanStreamMode::Isopycnal {
            eos: oe,
            p_ref,
            inversion_mode: im,
            extrapolate: ex,
        }),
        other => Err(value_err(format!("unknown ocean mode {other:?}"))),
    }
}

impl_streaming_pymethods!(
    StreamingOceanVerticalAccumulator,
    getters: [ncol: usize, nlev: usize, nout: usize],
    finalize_2d: finalize,
    {
        #[staticmethod]
        #[pyo3(signature = (mode, ncol, nlev, dst_coords, bottom_depth=None, positive_down=true, method="linear", extrapolate="nan", eos="teos10", p_ref=0.0, inversion_mode="first_crossing", input_itemsize=8))]
        #[allow(clippy::too_many_arguments)]
        fn create(
            mode: &str,
            ncol: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            dst_coords: &Bound<'_, PyAny>,
            bottom_depth: Option<&Bound<'_, PyAny>>,
            positive_down: bool,
            method: &str,
            extrapolate: &str,
            eos: &str,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] p_ref: f64,
            inversion_mode: &str,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
        ) -> PyResult<Self> {
    let ncol = ncol.0;
    let nlev = nlev.0;
            let om = parse_ocean_mode(mode, method, extrapolate, eos, p_ref, inversion_mode)?;
            let subtract_one = matches!(om, OceanStreamMode::ConservativeDepth);
            let (dst_v, dst_1d, nout) = extract_target_1d_or_2d(
                dst_coords,
                ncol,
                "dst_coords ncol mismatch",
                0,
                subtract_one,
            )?;
            let bd_v = extract_opt_flat_f64(bottom_depth, "bottom_depth")?;
            let inner = RsStreamingOceanVerticalAccumulator::new(
                om,
                ncol,
                nlev,
                &dst_v,
                dst_1d,
                nout,
                bd_v.as_deref(),
                positive_down,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner })
        }

        #[pyo3(signature = (k_start, k_stop, values, coord, temp=None, sal=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            values: &Bound<'_, PyAny>,
            coord: &Bound<'_, PyAny>,
            temp: Option<&Bound<'_, PyAny>>,
            sal: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<()> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
            let cl = ke - ks;
            let ncol = self.inner.ncol();
            let (vbuf, n_outer, n_inner) = extract_strided_chunk(values, "values", ncol, cl)?;
            let (cbuf, coord_1d) = extract_coord_inferred_matching(
                coord,
                "coord",
                ncol,
                cl,
                (n_outer, n_inner),
                "values",
            )?;
            let tbuf = extract_opt_strided_chunk_matching(
                temp,
                "temp",
                ncol,
                cl,
                (n_outer, n_inner),
                "values",
            )?;
            let sbuf = extract_opt_strided_chunk_matching(
                sal,
                "sal",
                ncol,
                cl,
                (n_outer, n_inner),
                "values",
            )?;

            let (vr, cr) = (vbuf.as_slice(), cbuf.as_slice());
            let tr = tbuf.as_ref().map(|x| x.as_slice());
            let sr = sbuf.as_ref().map(|x| x.as_slice());

            dispatch_chunk_req_coord!(
                py,
                req: [vr],
                opt: [tr, sr],
                coord: cr,
                |T, C, (vs), (ts, ss), cs| {
                    self.inner
                        .update_chunk::<T, C>(ks, ke, vs, cs, coord_1d, ts, ss, n_outer, n_inner)
                }
            )
        }
    }
);

// ============================================================================
// Early-Exit Bottom-Up Weather & Severe-Weather Accumulators
// ============================================================================

define_bottom_up_accumulator!(
    StreamingFreezingLevelAccumulator,
    "StreamingFreezingLevelAccumulator",
    RsStreamingFreezingLevelAccumulator;
    {
        #[staticmethod]
        #[pyo3(signature = (ak, bk, ps, z_sfc=None, target_temp=273.15, crossing_mode="highest", subfreezing_mode="nan", constants=None, input_itemsize=8))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            z_sfc: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] target_temp: f64,
            crossing_mode: &str,
            subfreezing_mode: &str,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
        ) -> PyResult<Self> {
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let zs_v = extract_opt_flat_f64(z_sfc, "z_sfc")?;
            let cm = match crossing_mode.to_ascii_lowercase().as_str() {
                "highest" => FreezingCrossingMode::Highest,
                "lowest" => FreezingCrossingMode::Lowest,
                "surface_zero" => FreezingCrossingMode::SurfaceZero,
                other => return Err(value_err(format!("unknown crossing_mode {other:?}"))),
            };
            let sm = match subfreezing_mode.to_ascii_lowercase().as_str() {
                "surface" => SubfreezingMode::Surface,
                "nan" => SubfreezingMode::Nan,
                other => return Err(value_err(format!("unknown subfreezing_mode {other:?}"))),
            };
            let nlev = ak_v.len().saturating_sub(1);
            let ncol = ps_v.len();
            let inner = RsStreamingFreezingLevelAccumulator::new_hybrid(
                &ak_v,
                &bk_v,
                &ps_v,
                zs_v.as_deref(),
                target_temp,
                cm,
                sm,
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner, nlev, ncol })
        }

        #[pyo3(signature = (k_start, k_stop, t, q=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            t: &Bound<'_, PyAny>,
            q: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<bool> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
            let cl = ke - ks;
            let (tb, qb, no, ni) = extract_t_and_checked_opt_q(t, q, self.ncol, cl)?;
            let tr = tb.as_slice();
            let qr = qb.as_ref().map(|x| x.as_slice());
            dispatch_strided_chunk_update!(py, req: [tr], opt: [qr], |T, (ts), (qs)| {
                self.inner.update_chunk::<T>(ks, ke, ts, qs, no, ni)
            })
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyDict>> {
            let res = self
                .inner
                .finalize_with_consume(consume)
                .map_err(error_to_py)?;
            dict_from_f64_vecs(
                py,
                vec![
                    ("height", res.height),
                    ("height_above_orography", res.height_above_orography),
                    ("pressure", res.pressure),
                ],
            )
        }
    }
);

define_bottom_up_accumulator!(
    StreamingCloudBaseAccumulator,
    "StreamingCloudBaseAccumulator",
    RsStreamingCloudBaseAccumulator;
    {
        #[staticmethod]
        #[pyo3(signature = (ak, bk, ps, z_sfc=None, base_threshold=0.01, ceiling_threshold=0.5, constants=None, input_itemsize=8))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            z_sfc: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] base_threshold: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] ceiling_threshold: f64,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
        ) -> PyResult<Self> {
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let zs_v = extract_opt_flat_f64(z_sfc, "z_sfc")?;
            let nlev = ak_v.len().saturating_sub(1);
            let ncol = ps_v.len();
            let inner = RsStreamingCloudBaseAccumulator::new_hybrid(
                &ak_v,
                &bk_v,
                &ps_v,
                zs_v.as_deref(),
                base_threshold,
                ceiling_threshold,
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner, nlev, ncol })
        }

        #[pyo3(signature = (k_start, k_stop, cc, t, q=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            cc: &Bound<'_, PyAny>,
            t: &Bound<'_, PyAny>,
            q: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<bool> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
            let cl = ke - ks;
            let (ccb, no, ni) = extract_strided_chunk(cc, "cc", self.ncol, cl)?;
            let tb = extract_strided_chunk_matching(t, "t", self.ncol, cl, (no, ni), "cc")?;
            let qb = extract_opt_strided_chunk_matching(q, "q", self.ncol, cl, (no, ni), "cc")?;
            let (ccr, tr) = (ccb.as_slice(), tb.as_slice());
            let qr = qb.as_ref().map(|x| x.as_slice());
            dispatch_strided_chunk_update!(py, req: [ccr, tr], opt: [qr], |T, (ccs, ts), (qs)| {
                self.inner
                    .update_chunk::<T>(ks, ke, ccs, ts, qs, no, ni)
            })
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyDict>> {
            let res = self
                .inner
                .finalize_with_consume(consume)
                .map_err(error_to_py)?;
            let d = dict_from_f64_vecs(
                py,
                vec![
                    ("cloud_base", res.cloud_base),
                    ("ceiling", res.ceiling),
                    ("cloud_base_above_orography", res.cloud_base_above_orography),
                    ("ceiling_above_orography", res.ceiling_above_orography),
                ],
            )?;
            dict_set_opt_f64(py, &d, "cloud_base_pressure", res.cloud_base_pressure)?;
            dict_set_opt_f64(py, &d, "ceiling_pressure", res.ceiling_pressure)?;
            Ok(d)
        }
    }
);

define_bottom_up_accumulator!(
    StreamingSrhAccumulator,
    "StreamingSrhAccumulator",
    RsStreamingSrhAccumulator;
    {
        #[staticmethod]
        #[pyo3(signature = (ak, bk, ps, storm_u, storm_v, orog=None, top_height_m=3000.0, constants=None, input_itemsize=8))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            storm_u: &Bound<'_, PyAny>,
            storm_v: &Bound<'_, PyAny>,
            orog: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] top_height_m: f64,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
        ) -> PyResult<Self> {
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let su_v = extract_flat_f64(storm_u, "storm_u")?;
            let sv_v = extract_flat_f64(storm_v, "storm_v")?;
            let orog_v = extract_opt_flat_f64(orog, "orog")?;
            let nlev = ak_v.len().saturating_sub(1);
            let ncol = ps_v.len();
            let inner = RsStreamingSrhAccumulator::new_hybrid(
                &ak_v,
                &bk_v,
                &ps_v,
                orog_v.as_deref(),
                top_height_m,
                &su_v,
                &sv_v,
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner, nlev, ncol })
        }

        #[pyo3(signature = (k_start, k_stop, u, v, t, q=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            u: &Bound<'_, PyAny>,
            v: &Bound<'_, PyAny>,
            t: &Bound<'_, PyAny>,
            q: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<bool> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
            let cl = ke - ks;
            let (ub, no, ni) = extract_strided_chunk(u, "u", self.ncol, cl)?;
            let vb = extract_strided_chunk_matching(v, "v", self.ncol, cl, (no, ni), "u")?;
            let tb = extract_strided_chunk_matching(t, "t", self.ncol, cl, (no, ni), "u")?;
            let qb = extract_opt_strided_chunk_matching(q, "q", self.ncol, cl, (no, ni), "u")?;
            let (ur, vr, tr) = (ub.as_slice(), vb.as_slice(), tb.as_slice());
            let qr = qb.as_ref().map(|x| x.as_slice());
            dispatch_strided_chunk_update!(
                py,
                req: [ur, vr, tr],
                opt: [qr],
                |T, (us, vs, ts), (qs)| {
                    self.inner
                        .update_chunk::<T>(ks, ke, us, vs, ts, qs, no, ni)
                }
            )
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyDict>> {
            let res = self
                .inner
                .finalize_with_consume(consume)
                .map_err(error_to_py)?;
            dict_from_f64_vecs(
                py,
                vec![
                    ("srh", res.srh),
                    ("storm_u", res.storm_u),
                    ("storm_v", res.storm_v),
                ],
            )
        }
    }
);

define_bottom_up_accumulator!(
    StreamingWindGustAccumulator,
    "StreamingWindGustAccumulator",
    RsStreamingWindGustAccumulator,
    finalize_1d: finalize;
    {
        #[staticmethod]
        #[pyo3(signature = (
            ak,
            bk,
            ps,
            u10,
            v10,
            c_conv=0.3,
            input_itemsize=8,
            *,
            u_star=None,
            roughness_length=None,
            obukhov_length=None,
            t2m=None,
            t_skin=None,
            convective_precip=None,
            c_ugn=7.71,
            pbl_height=1000.0,
            default_roughness=0.03,
            conv_precip_threshold=0.0,
            conv_precip_scale=0.0,
            constants=None,
            von_karman=0.4,
            config=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            u10: &Bound<'_, PyAny>,
            v10: &Bound<'_, PyAny>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] c_conv: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            u_star: Option<&Bound<'_, PyAny>>,
            roughness_length: Option<&Bound<'_, PyAny>>,
            obukhov_length: Option<&Bound<'_, PyAny>>,
            t2m: Option<&Bound<'_, PyAny>>,
            t_skin: Option<&Bound<'_, PyAny>>,
            convective_precip: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] c_ugn: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pbl_height: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_roughness: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] conv_precip_threshold: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] conv_precip_scale: f64,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] von_karman: f64,
            config: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let ak_v = extract_1d_f64(ak, "ak")?;
            let bk_v = extract_1d_f64(bk, "bk")?;
            let ps_v = extract_flat_f64(ps, "ps")?;
            let u10_v = extract_flat_f64(u10, "u10")?;
            let v10_v = extract_flat_f64(v10, "v10")?;
            let u_star_v = extract_opt_flat_f64(u_star, "u_star")?;
            let roughness_v = extract_opt_flat_f64(roughness_length, "roughness_length")?;
            let obukhov_v = extract_opt_flat_f64(obukhov_length, "obukhov_length")?;
            let t2m_v = extract_opt_flat_f64(t2m, "t2m")?;
            let t_skin_v = extract_opt_flat_f64(t_skin, "t_skin")?;
            let conv_precip_v = extract_opt_flat_f64(convective_precip, "convective_precip")?;
            let tc = extract_constants(py, constants)?;
            let base_cfg = fullpos_vertical::weather::WindGustConfig {
                c_ugn,
                c_conv,
                pbl_height,
                default_roughness,
                conv_precip_threshold,
                conv_precip_scale,
                von_karman,
                ..fullpos_vertical::weather::WindGustConfig::default()
            };
            let gust_cfg = crate::weather::wind_gust_config_from_opt(py, config, base_cfg)?;
            let nlev = ak_v.len().saturating_sub(1);
            let ncol = ps_v.len();
            let inner = RsStreamingWindGustAccumulator::new_hybrid_with_options(
                &ak_v,
                &bk_v,
                &ps_v,
                &u10_v,
                &v10_v,
                RsWindGustOptions {
                    u_star: u_star_v.as_deref(),
                    roughness_length: roughness_v.as_deref(),
                    obukhov_length: obukhov_v.as_deref(),
                    t2m: t2m_v.as_deref(),
                    t_skin: t_skin_v.as_deref(),
                    convective_precip: conv_precip_v.as_deref(),
                    c_ugn: gust_cfg.c_ugn,
                    c_conv: gust_cfg.c_conv,
                    pbl_height: gust_cfg.pbl_height,
                    default_roughness: gust_cfg.default_roughness,
                    conv_precip_threshold: gust_cfg.conv_precip_threshold,
                    conv_precip_scale: gust_cfg.conv_precip_scale,
                    constants: tc.as_ref(),
                    von_karman: gust_cfg.von_karman,
                    config: Some(gust_cfg),
                },
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner, nlev, ncol })
        }

        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            u: &Bound<'_, PyAny>,
            v: &Bound<'_, PyAny>,
        ) -> PyResult<bool> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
            let cl = ke - ks;
            let (ub, no, ni) = extract_strided_chunk(u, "u", self.ncol, cl)?;
            let vb = extract_strided_chunk_matching(v, "v", self.ncol, cl, (no, ni), "u")?;
            let (ur, vr) = (ub.as_slice(), vb.as_slice());
            dispatch_strided_chunk_update!(py, req: [ur, vr], opt: [], |T, (us, vs), ()| {
                self.inner.update_chunk::<T>(ks, ke, us, vs, no, ni)
            })
        }
    }
);

define_bottom_up_accumulator!(
    StreamingPrecipitationTypeAccumulator,
    "StreamingPrecipitationTypeAccumulator",
    RsStreamingPrecipitationTypeAccumulator,
    finalize_1d: finalize;
    {
        #[staticmethod]
        #[pyo3(signature = (
            ak,
            bk,
            ps,
            top_pressure_pa=0.0,
            constants=None,
            input_itemsize=8,
            t_melt=None,
            warm_nose_offset=None,
            t_sfc=None,
            use_wet_bulb=false,
            precip_threshold=0.0,
            thresholds=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] top_pressure_pa: f64,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            t_melt: Option<crate::ffi::StrictF64>,
            warm_nose_offset: Option<crate::ffi::StrictF64>,
            t_sfc: Option<&Bound<'_, PyAny>>,
            use_wet_bulb: bool,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] precip_threshold: f64,
            thresholds: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
    let t_melt = t_melt.map(|v| v.0);
    let warm_nose_offset = warm_nose_offset.map(|v| v.0);
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let nlev = ak_v.len().saturating_sub(1);
            let ncol = ps_v.len();
            let mut pt = crate::weather::ptype_thresholds_from_opt(py, thresholds)?;
            pt.apply_legacy_overrides(t_melt, warm_nose_offset)
                .map_err(error_to_py)?;
            let ts_v = extract_opt_flat_f64(t_sfc, "t_sfc")?;
            let inner = RsStreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
                &ak_v,
                &bk_v,
                &ps_v,
                RsPtypeOptions {
                    top_pressure_pa,
                    constants: Some(&tc),
                    thresholds: Some(pt),
                    t_sfc: ts_v.as_deref(),
                    use_wet_bulb,
                    precip_threshold,
                },
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner, nlev, ncol })
        }

        #[pyo3(signature = (k_start, k_stop, t, precip=None, q=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            t: &Bound<'_, PyAny>,
            precip: Option<&Bound<'_, PyAny>>,
            q: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<bool> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
            let cl = ke - ks;
            let (tb, q_ext, no, ni) = extract_t_and_checked_opt_q(t, q, self.ncol, cl)?;
            let pr_v = extract_opt_flat_f64(precip, "precip")?;
            let tr = tb.as_slice();
            let qr = q_ext.as_ref().map(|qb| qb.as_slice());
            dispatch_strided_chunk_update!(py, req: [tr], opt: [qr], |T, (ts), (qs)| {
                self.inner
                    .update_chunk_with_humidity::<T>(ks, ke, ts, qs, pr_v.as_deref(), no, ni)
            })
        }
    }
);

define_bottom_up_accumulator!(
    StreamingCapeCinAccumulator,
    "StreamingCapeCinAccumulator",
    RsStreamingCapeCinAccumulator;
    {
        #[staticmethod]
        #[pyo3(signature = (ak, bk, ps, orog=None, top_pressure_pa=10000.0, constants=None, input_itemsize=8, ladae_rh_factor=1.3))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            orog: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] top_pressure_pa: f64,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] ladae_rh_factor: f64,
        ) -> PyResult<Self> {
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let orog_v = extract_opt_flat_f64(orog, "orog")?;
            let nlev = ak_v.len().saturating_sub(1);
            let ncol = ps_v.len();
            let inner = RsStreamingCapeCinAccumulator::new_hybrid(
                &ak_v,
                &bk_v,
                &ps_v,
                orog_v.as_deref(),
                CapeConfig {
                    cape_type: 1,
                    ladae_rh_factor,
                    ..CapeConfig::default()
                },
                top_pressure_pa,
                tc,
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner, nlev, ncol })
        }

        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            t: &Bound<'_, PyAny>,
            q: &Bound<'_, PyAny>,
        ) -> PyResult<bool> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
            let cl = ke - ks;
            let (tb, no, ni) = extract_strided_chunk(t, "t", self.ncol, cl)?;
            let qb = extract_strided_chunk_matching(q, "q", self.ncol, cl, (no, ni), "t")?;
            let (tr, qr) = (tb.as_slice(), qb.as_slice());
            dispatch_strided_chunk_update!(py, req: [tr, qr], opt: [], |T, (ts, qs), ()| {
                self.inner.update_chunk::<T>(ks, ke, ts, qs, no, ni)
            })
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyDict>> {
            let res = self
                .inner
                .finalize_with_consume(consume)
                .map_err(error_to_py)?;
            let d = dict_from_f64_vecs(
                py,
                vec![
                    ("cape", res.cape),
                    ("cin", res.cin),
                    ("lcl_pressure", res.lcl_pressure),
                    ("lfc_pressure", res.lfc_pressure),
                    ("el_pressure", res.el_pressure),
                ],
            )?;
            d.set_item("lcl_level", into_pyarray1(py, res.lcl_level))?;
            d.set_item("lfc_level", into_pyarray1(py, res.lfc_level))?;
            d.set_item("el_level", into_pyarray1(py, res.el_level))?;
            Ok(d)
        }
    }
);

define_bottom_up_accumulator!(
    StreamingTropopauseAccumulator,
    "StreamingTropopauseAccumulator",
    RsStreamingTropopauseAccumulator;
    {
        #[staticmethod]
        #[pyo3(signature = (
            ak,
            bk,
            ps,
            p_min_pa=None,
            p_max_pa=None,
            constants=None,
            input_itemsize=8,
            lapse_rate=None,
            mode=2,
            orog=None,
            config=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn hybrid(
            py: Python<'_>,
            ak: &Bound<'_, PyAny>,
            bk: &Bound<'_, PyAny>,
            ps: &Bound<'_, PyAny>,
            p_min_pa: Option<crate::ffi::StrictF64>,
            p_max_pa: Option<crate::ffi::StrictF64>,
            constants: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] input_itemsize: usize,
            lapse_rate: Option<crate::ffi::StrictF64>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_u8)] mode: u8,
            orog: Option<&Bound<'_, PyAny>>,
            config: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
    let p_min_pa = p_min_pa.map(|v| v.0);
    let p_max_pa = p_max_pa.map(|v| v.0);
    let lapse_rate = lapse_rate.map(|v| v.0);
            let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
            let nlev = ak_v.len().saturating_sub(1);
            let ncol = ps_v.len();
            let mut cfg = crate::vertical::tropopause_config_from_opt(py, config)?;
            cfg.apply_legacy_overrides(p_min_pa, p_max_pa, lapse_rate)
                .map_err(error_to_py)?;
            let orog_v = extract_opt_flat_f64(orog, "orog")?;
            let inner = RsStreamingTropopauseAccumulator::new_hybrid_with_options(
                &ak_v,
                &bk_v,
                &ps_v,
                RsTropopauseOptions {
                    mode,
                    config: Some(cfg),
                    orography_geopotential: orog_v.as_deref(),
                    constants: Some(&tc),
                },
                input_itemsize,
            )
            .map_err(error_to_py)?;
            Ok(Self { inner, nlev, ncol })
        }

        #[pyo3(signature = (k_start, k_stop, t, q=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            k_start: crate::ffi::StrictIsize,
            k_stop: crate::ffi::StrictIsize,
            t: &Bound<'_, PyAny>,
            q: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<bool> {
    let k_start = k_start.0;
    let k_stop = k_stop.0;
            let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
            let cl = ke - ks;
            let (tb, q_ext, no, ni) = extract_t_and_checked_opt_q(t, q, self.ncol, cl)?;
            let tr = tb.as_slice();
            let qr = q_ext.as_ref().map(|qb| qb.as_slice());
            dispatch_strided_chunk_update!(py, req: [tr], opt: [qr], |T, (ts), (qs)| {
                self.inner
                    .update_chunk_with_humidity::<T>(ks, ke, ts, qs, no, ni)
            })
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyDict>> {
            let res = self
                .inner
                .finalize_with_consume(consume)
                .map_err(error_to_py)?;
            let mut pairs = vec![("pressure", res.pressure), ("temperature", res.temperature)];
            if let Some(geop) = res.geopotential {
                pairs.push(("geopotential", geop));
            }
            let d = dict_from_f64_vecs(py, pairs)?;
            d.set_item("level_index", into_pyarray1(py, res.level_index))?;
            Ok(d)
        }
    }
);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StreamingMemoryEstimate>()?;
    m.add_class::<HydrostaticStreamState>()?;
    m.add_class::<ChunkSeamState>()?;
    m.add_class::<StreamingColumnIntegralAccumulator>()?;
    m.add_class::<StreamingBudgetAccumulator>()?;
    m.add_class::<StreamingConservativeRemapAccumulator>()?;
    m.add_class::<StreamingVerticalInterpAccumulator>()?;
    m.add_class::<StreamingOceanVerticalAccumulator>()?;
    m.add_class::<StreamingFreezingLevelAccumulator>()?;
    m.add_class::<StreamingCloudBaseAccumulator>()?;
    m.add_class::<StreamingSrhAccumulator>()?;
    m.add_class::<StreamingWindGustAccumulator>()?;
    m.add_class::<StreamingPrecipitationTypeAccumulator>()?;
    m.add_class::<StreamingCapeCinAccumulator>()?;
    m.add_class::<StreamingTropopauseAccumulator>()?;
    m.add_function(wrap_pyfunction!(finalize_budget, m)?)?;
    Ok(())
}
