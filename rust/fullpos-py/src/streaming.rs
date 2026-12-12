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
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{
    copy_2d_row_major, copy_3d_row_major, into_c_pyarray2, value_err, Buf1Or2Or3D, Buf2Or3D,
    FloatSlice,
};
use crate::{detach_scoped, error_to_py};

enum StridedChunk<'py> {
    F32(Buf2Or3D<'py, f32>),
    F64(Buf2Or3D<'py, f64>),
}

impl StridedChunk<'_> {
    #[inline]
    fn as_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::F32(b) => FloatSlice::F32(b.as_slice()),
            Self::F64(b) => FloatSlice::F64(b.as_slice()),
        }
    }
}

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
) -> PyResult<()> {
    if sh[0] * sh[2] != expected_ncol || sh[1] != expected_lev {
        return Err(value_err(format!(
            "{name} 3D shape ({}, {}, {}) != ncol={expected_ncol}, levels={expected_lev}",
            sh[0], sh[1], sh[2]
        )));
    }
    Ok(())
}

fn finish_strided_2d<'py, T: Element + Copy>(
    ro: PyReadonlyArray2<'py, T>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<(Buf2Or3D<'py, T>, usize, usize)> {
    let sh = ro.shape();
    check_strided_2d_shape(sh, name, expected_ncol, expected_cl)?;
    let buf = if ro.is_c_contiguous() && ro.as_slice().is_ok() {
        Buf2Or3D::Borrowed2(ro)
    } else {
        Buf2Or3D::Owned(copy_2d_row_major(&ro, sh[0], sh[1]))
    };
    Ok((buf, expected_ncol, 1))
}

fn finish_strided_3d<'py, T: Element + Copy>(
    ro: PyReadonlyArray3<'py, T>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<(Buf2Or3D<'py, T>, usize, usize)> {
    let sh = ro.shape();
    let (no, ni) = check_strided_3d_shape(sh, name, expected_ncol, expected_cl)?;
    let buf = if ro.is_c_contiguous() && ro.as_slice().is_ok() {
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
) -> PyResult<(StridedChunk<'py>, usize, usize)> {
    if obj.cast::<PyArray2<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray2<'py, f32>>()?;
        let (buf, no, ni) = finish_strided_2d(ro, name, expected_ncol, expected_cl)?;
        return Ok((StridedChunk::F32(buf), no, ni));
    }
    if obj.cast::<PyArray3<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray3<'py, f32>>()?;
        let (buf, no, ni) = finish_strided_3d(ro, name, expected_ncol, expected_cl)?;
        return Ok((StridedChunk::F32(buf), no, ni));
    }
    if obj.cast::<PyArray2<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray2<'py, f64>>()?;
        let (buf, no, ni) = finish_strided_2d(ro, name, expected_ncol, expected_cl)?;
        return Ok((StridedChunk::F64(buf), no, ni));
    }
    if obj.cast::<PyArray3<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray3<'py, f64>>()?;
        let (buf, no, ni) = finish_strided_3d(ro, name, expected_ncol, expected_cl)?;
        return Ok((StridedChunk::F64(buf), no, ni));
    }
    if let Ok(ro) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let (buf, no, ni) = finish_strided_2d(ro, name, expected_ncol, expected_cl)?;
        return Ok((StridedChunk::F64(buf), no, ni));
    }
    let ro3 = obj.extract::<PyReadonlyArray3<'py, f64>>().map_err(|_| {
        value_err(format!(
            "{name} must be a 2D (ncol, chunk_levels) or 3D (n_outer, chunk_levels, n_inner) float32/float64 array"
        ))
    })?;
    let (buf, no, ni) = finish_strided_3d(ro3, name, expected_ncol, expected_cl)?;
    Ok((StridedChunk::F64(buf), no, ni))
}

fn extract_opt_strided_chunk<'py>(
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<Option<(StridedChunk<'py>, usize, usize)>> {
    obj.filter(|x| !x.is_none())
        .map(|x| extract_strided_chunk(x, name, expected_ncol, expected_cl))
        .transpose()
}

fn finish_coord_1d<'py, T: Element + Copy>(
    ro: PyReadonlyArray1<'py, T>,
    name: &str,
    expected_lev: usize,
) -> PyResult<Buf1Or2Or3D<'py, T>> {
    check_coord_1d_len(ro.len(), name, expected_lev)?;
    if ro.is_c_contiguous() && ro.as_slice().is_ok() {
        Ok(Buf1Or2Or3D::Borrowed1(ro))
    } else {
        Ok(Buf1Or2Or3D::Owned(ro.as_array().iter().copied().collect()))
    }
}

fn finish_coord_2d<'py, T: Element + Copy>(
    ro: PyReadonlyArray2<'py, T>,
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<Buf1Or2Or3D<'py, T>> {
    let sh = ro.shape();
    check_coord_2d_shape(sh, name, expected_ncol, expected_lev)?;
    if ro.is_c_contiguous() && ro.as_slice().is_ok() {
        Ok(Buf1Or2Or3D::Borrowed2(ro))
    } else {
        Ok(Buf1Or2Or3D::Owned(copy_2d_row_major(&ro, sh[0], sh[1])))
    }
}

fn finish_coord_3d<'py, T: Element + Copy>(
    ro: PyReadonlyArray3<'py, T>,
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<Buf1Or2Or3D<'py, T>> {
    let sh = ro.shape();
    check_coord_3d_shape(sh, name, expected_ncol, expected_lev)?;
    if ro.is_c_contiguous() && ro.as_slice().is_ok() {
        Ok(Buf1Or2Or3D::Borrowed3(ro))
    } else {
        Ok(Buf1Or2Or3D::Owned(copy_3d_row_major(
            &ro, sh[0], sh[1], sh[2],
        )))
    }
}

fn extract_coord_chunk<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<(Vec1Or2<'py>, bool)> {
    if obj.cast::<PyArray1<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray1<'py, f32>>()?;
        return Ok((Vec1Or2::F32(finish_coord_1d(ro, name, expected_lev)?), true));
    }
    if obj.cast::<PyArray1<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray1<'py, f64>>()?;
        return Ok((Vec1Or2::F64(finish_coord_1d(ro, name, expected_lev)?), true));
    }
    if obj.cast::<PyArray2<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray2<'py, f32>>()?;
        return Ok((
            Vec1Or2::F32(finish_coord_2d(ro, name, expected_ncol, expected_lev)?),
            false,
        ));
    }
    if obj.cast::<PyArray3<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray3<'py, f32>>()?;
        return Ok((
            Vec1Or2::F32(finish_coord_3d(ro, name, expected_ncol, expected_lev)?),
            false,
        ));
    }
    if obj.cast::<PyArray2<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray2<'py, f64>>()?;
        return Ok((
            Vec1Or2::F64(finish_coord_2d(ro, name, expected_ncol, expected_lev)?),
            false,
        ));
    }
    if obj.cast::<PyArray3<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray3<'py, f64>>()?;
        return Ok((
            Vec1Or2::F64(finish_coord_3d(ro, name, expected_ncol, expected_lev)?),
            false,
        ));
    }
    if let Ok(ro1) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        return Ok((
            Vec1Or2::F64(finish_coord_1d(ro1, name, expected_lev)?),
            true,
        ));
    }
    if let Ok(ro2) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        return Ok((
            Vec1Or2::F64(finish_coord_2d(ro2, name, expected_ncol, expected_lev)?),
            false,
        ));
    }
    let ro3 = obj
        .extract::<PyReadonlyArray3<'py, f64>>()
        .map_err(|_| value_err(format!("{name} must be a 1D/2D/3D float32/float64 array")))?;
    Ok((
        Vec1Or2::F64(finish_coord_3d(ro3, name, expected_ncol, expected_lev)?),
        false,
    ))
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

fn extract_opt_coord_inferred<'py>(
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    ncol: usize,
    default_cl: usize,
) -> PyResult<Option<(Vec1Or2<'py>, bool)>> {
    let Some(pc) = obj.filter(|x| !x.is_none()) else {
        return Ok(None);
    };
    let sh_lev = infer_shape_lev(pc, default_cl);
    Ok(Some(extract_coord_chunk(pc, name, ncol, sh_lev)?))
}

#[inline(never)]
fn extract_1d_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let ro = obj
        .extract::<PyReadonlyArray1<'_, f64>>()
        .map_err(|_| value_err(format!("{name} must be a 1D float array")))?;
    Ok(ro.as_array().iter().copied().collect())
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
    if let Ok(ro) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(ro.as_array().iter().copied().collect());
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
    if let Ok(r1) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let v: Vec<f64> = r1.as_array().iter().copied().collect();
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
    if let Ok(s) = val.extract::<f64>() {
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

#[pymethods]
impl StreamingMemoryEstimate {
    #[getter]
    fn state_bytes(&self) -> u64 {
        self.inner.state_bytes
    }

    #[getter]
    fn per_level_input_bytes(&self) -> u64 {
        self.inner.per_level_input_bytes
    }

    #[getter]
    fn per_chunk_input_bytes(&self) -> u64 {
        self.inner.per_chunk_input_bytes
    }

    #[getter]
    fn tile_scratch_bytes(&self) -> u64 {
        self.inner.tile_scratch_bytes
    }

    #[getter]
    fn peak_bytes(&self) -> u64 {
        self.inner.peak_bytes
    }

    #[getter]
    fn ncol(&self) -> usize {
        self.inner.ncol
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev
    }

    #[getter]
    fn chunk_levels(&self) -> usize {
        self.inner.chunk_levels
    }

    fn as_tuple(&self) -> (u64, u64, u64, u64) {
        self.inner.as_tuple()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("state_bytes", self.inner.state_bytes)?;
        d.set_item("per_level_input_bytes", self.inner.per_level_input_bytes)?;
        d.set_item("per_chunk_input_bytes", self.inner.per_chunk_input_bytes)?;
        d.set_item("tile_scratch_bytes", self.inner.tile_scratch_bytes)?;
        d.set_item("peak_bytes", self.inner.peak_bytes)?;
        d.set_item("ncol", self.inner.ncol)?;
        d.set_item("nlev", self.inner.nlev)?;
        d.set_item("chunk_levels", self.inner.chunk_levels)?;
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

#[pyclass(name = "HydrostaticStreamState")]
#[derive(Clone)]
pub struct HydrostaticStreamState {
    inner: RsHydrostaticStreamState,
}

#[pymethods]
impl HydrostaticStreamState {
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
        ncol: usize,
        nlev: usize,
        reversed: bool,
        phis: Option<&Bound<'_, PyAny>>,
        constants: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let tc = parse_constants(py, constants)?;
        let inner =
            RsHydrostaticStreamState::new_pressure(ncol, nlev, reversed, phis_v.as_deref(), tc)
                .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn ncol(&self) -> usize {
        self.inner.ncol()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn cursor_k(&self) -> usize {
        self.inner.cursor_k()
    }

    #[getter]
    fn is_hybrid(&self) -> bool {
        self.inner.is_hybrid()
    }

    #[getter]
    fn is_reversed(&self) -> bool {
        self.inner.is_reversed()
    }

    #[getter]
    fn n_pure_pressure(&self) -> usize {
        self.inner.n_pure_pressure()
    }

    fn memory_bytes(&self) -> u64 {
        self.inner.memory_bytes()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn validate_chunk_range(&self, k_start: usize, k_stop: usize) -> PyResult<()> {
        self.inner
            .validate_chunk_range(k_start, k_stop)
            .map_err(error_to_py)
    }
}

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

#[pymethods]
impl ChunkSeamState {
    #[new]
    #[pyo3(signature = (ncol, nlev, overlap_levels=1, n_fields=1, direction="bottom_up", track_done=false, half_seam=false))]
    fn new(
        ncol: usize,
        nlev: usize,
        overlap_levels: usize,
        n_fields: usize,
        direction: &str,
        track_done: bool,
        half_seam: bool,
    ) -> PyResult<Self> {
        let dir = parse_direction(direction)?;
        let mut inner =
            RsChunkSeamState::new(ncol, nlev, overlap_levels, n_fields, dir, track_done)
                .map_err(error_to_py)?;
        if half_seam {
            inner = inner.with_half_seam();
        }
        Ok(Self { inner })
    }

    #[getter]
    fn ncol(&self) -> usize {
        self.inner.ncol
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev
    }

    #[getter]
    fn overlap_levels(&self) -> usize {
        self.inner.overlap_levels
    }

    #[getter]
    fn n_fields(&self) -> usize {
        self.inner.n_fields
    }

    #[getter]
    fn populated_levels(&self) -> usize {
        self.inner.populated_levels
    }

    #[getter]
    fn cursor_k(&self) -> usize {
        self.inner.next_k
    }

    fn is_all_done(&self) -> bool {
        self.inner.is_all_done()
    }

    fn memory_bytes(&self) -> u64 {
        self.inner.memory_bytes()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn validate_chunk_range(&self, k_start: usize, k_stop: usize) -> PyResult<()> {
        self.inner
            .validate_chunk_range(k_start, k_stop)
            .map_err(error_to_py)
    }
}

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

#[pymethods]
impl StreamingColumnIntegralAccumulator {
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
        input_itemsize: usize,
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
        ncol: usize,
        p_half_1d: &Bound<'_, PyAny>,
        ps: Option<&Bound<'_, PyAny>>,
        phis: Option<&Bound<'_, PyAny>>,
        p_top: Option<&Bound<'_, PyAny>>,
        p_bottom: Option<&Bound<'_, PyAny>>,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
        divide_by_g: bool,
        skipna: bool,
        has_q: bool,
        has_ke: bool,
    ) -> PyResult<Self> {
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
        ncol: usize,
        nlev: usize,
        reversed: bool,
        ps: Option<&Bound<'_, PyAny>>,
        phis: Option<&Bound<'_, PyAny>>,
        p_top: Option<&Bound<'_, PyAny>>,
        p_bottom: Option<&Bound<'_, PyAny>>,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
        divide_by_g: bool,
        skipna: bool,
        has_q: bool,
        has_ke: bool,
    ) -> PyResult<Self> {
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
        ncol: usize,
        p_full_1d: &Bound<'_, PyAny>,
        ps: Option<&Bound<'_, PyAny>>,
        phis: Option<&Bound<'_, PyAny>>,
        p_top: Option<&Bound<'_, PyAny>>,
        p_bottom: Option<&Bound<'_, PyAny>>,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
        divide_by_g: bool,
        skipna: bool,
        has_q: bool,
        has_ke: bool,
    ) -> PyResult<Self> {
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
        ncol: usize,
        nlev: usize,
        direction: &str,
        ps: Option<&Bound<'_, PyAny>>,
        phis: Option<&Bound<'_, PyAny>>,
        p_top: Option<&Bound<'_, PyAny>>,
        p_bottom: Option<&Bound<'_, PyAny>>,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
        divide_by_g: bool,
        skipna: bool,
        has_q: bool,
        has_ke: bool,
    ) -> PyResult<Self> {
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

    #[getter]
    fn ncol(&self) -> usize {
        self.inner.ncol()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn levels_accumulated(&self) -> usize {
        self.inner.levels_accumulated()
    }

    #[getter]
    fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    #[pyo3(signature = (k_start, k_stop, values, p_chunk=None))]
    fn update_scalar(
        &mut self,
        py: Python<'_>,
        k_start: isize,
        k_stop: isize,
        values: &Bound<'_, PyAny>,
        p_chunk: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
        let cl = ke - ks;
        let ncol = self.inner.ncol();
        let (vbuf, n_outer, n_inner) = extract_strided_chunk(values, "values", ncol, cl)?;
        let p_parsed = extract_opt_coord_inferred(p_chunk, "p_chunk", ncol, cl)?;

        let vr = vbuf.as_slice();
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));

        macro_rules! call_scalar {
            ($t:ty, $p:ty, $v:expr, $ps:expr, $p1d:expr) => {
                self.inner
                    .update_scalar_chunk::<$t, $p>(ks, ke, $v, $ps, $p1d, n_outer, n_inner)
            };
        }

        detach_scoped(py, || match (vr.is_f32(), pr) {
            (true, None) => call_scalar!(f32, f64, vr.as_f32(), None, false),
            (false, None) => call_scalar!(f64, f64, vr.as_f64(), None, false),
            (true, Some((p_raw, p1d))) if p_raw.is_f32() => {
                call_scalar!(f32, f32, vr.as_f32(), Some(p_raw.as_f32()), p1d)
            }
            (true, Some((p_raw, p1d))) => {
                call_scalar!(f32, f64, vr.as_f32(), Some(p_raw.as_f64()), p1d)
            }
            (false, Some((p_raw, p1d))) if p_raw.is_f32() => {
                call_scalar!(f64, f32, vr.as_f64(), Some(p_raw.as_f32()), p1d)
            }
            (false, Some((p_raw, p1d))) => {
                call_scalar!(f64, f64, vr.as_f64(), Some(p_raw.as_f64()), p1d)
            }
        })
        .map_err(error_to_py)
    }

    #[pyo3(signature = (k_start, k_stop, q, u, v, p_chunk=None))]
    fn update_ivt(
        &mut self,
        py: Python<'_>,
        k_start: isize,
        k_stop: isize,
        q: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        p_chunk: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
        let cl = ke - ks;
        let ncol = self.inner.ncol();
        let (qbuf, n_outer, n_inner) = extract_strided_chunk(q, "q", ncol, cl)?;
        let (ubuf, uo, ui) = extract_strided_chunk(u, "u", ncol, cl)?;
        let (vbuf, vo, vi) = extract_strided_chunk(v, "v", ncol, cl)?;
        if (uo, ui) != (n_outer, n_inner) || (vo, vi) != (n_outer, n_inner) {
            return Err(value_err("q, u, v layouts must match".to_owned()));
        }
        let p_parsed = extract_opt_coord_inferred(p_chunk, "p_chunk", ncol, cl)?;
        let (qr, ur, vr) = (qbuf.as_slice(), ubuf.as_slice(), vbuf.as_slice());
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));
        let all_f32 = qr.is_f32() && ur.is_f32() && vr.is_f32();

        macro_rules! call_ivt {
            ($t:ty, $p:ty, $q:expr, $u:expr, $v:expr, $ps:expr, $p1d:expr) => {
                self.inner
                    .update_ivt_chunk::<$t, $p>(ks, ke, $q, $u, $v, $ps, $p1d, n_outer, n_inner)
            };
        }

        detach_scoped(py, || {
            if all_f32 {
                match pr {
                    None => call_ivt!(f32, f64, qr.as_f32(), ur.as_f32(), vr.as_f32(), None, false),
                    Some((p_raw, p1d)) if p_raw.is_f32() => call_ivt!(
                        f32,
                        f32,
                        qr.as_f32(),
                        ur.as_f32(),
                        vr.as_f32(),
                        Some(p_raw.as_f32()),
                        p1d
                    ),
                    Some((p_raw, p1d)) => call_ivt!(
                        f32,
                        f64,
                        qr.as_f32(),
                        ur.as_f32(),
                        vr.as_f32(),
                        Some(p_raw.as_f64()),
                        p1d
                    ),
                }
            } else {
                let (q64, u64, v64) = (qr.as_f64_cow(), ur.as_f64_cow(), vr.as_f64_cow());
                match pr {
                    None => call_ivt!(f64, f64, &q64, &u64, &v64, None, false),
                    Some((p_raw, p1d)) if p_raw.is_f32() => {
                        call_ivt!(f64, f32, &q64, &u64, &v64, Some(p_raw.as_f32()), p1d)
                    }
                    Some((p_raw, p1d)) => {
                        call_ivt!(f64, f64, &q64, &u64, &v64, Some(p_raw.as_f64()), p1d)
                    }
                }
            }
        })
        .map_err(error_to_py)
    }

    #[pyo3(signature = (k_start, k_stop, t, q=None, phi=None, u=None, v=None, p_chunk=None))]
    #[allow(clippy::too_many_arguments)]
    fn update_energy(
        &mut self,
        py: Python<'_>,
        k_start: isize,
        k_stop: isize,
        t: &Bound<'_, PyAny>,
        q: Option<&Bound<'_, PyAny>>,
        phi: Option<&Bound<'_, PyAny>>,
        u: Option<&Bound<'_, PyAny>>,
        v: Option<&Bound<'_, PyAny>>,
        p_chunk: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
        let cl = ke - ks;
        let ncol = self.inner.ncol();
        let (tbuf, n_outer, n_inner) = extract_strided_chunk(t, "t", ncol, cl)?;
        let qbuf = extract_opt_strided_chunk(q, "q", ncol, cl)?;
        let phibuf = extract_opt_strided_chunk(phi, "phi", ncol, cl)?;
        let ubuf = extract_opt_strided_chunk(u, "u", ncol, cl)?;
        let vbuf = extract_opt_strided_chunk(v, "v", ncol, cl)?;
        let p_parsed = extract_opt_coord_inferred(p_chunk, "p_chunk", ncol, cl)?;

        let tr = tbuf.as_slice();
        let qr = qbuf.as_ref().map(|b| b.0.as_slice());
        let phir = phibuf.as_ref().map(|b| b.0.as_slice());
        let ur = ubuf.as_ref().map(|b| b.0.as_slice());
        let vr = vbuf.as_ref().map(|b| b.0.as_slice());
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));

        let all_t_f32 = tr.is_f32()
            && qr.is_none_or(|r| r.is_f32())
            && ur.is_none_or(|r| r.is_f32())
            && vr.is_none_or(|r| r.is_f32());

        macro_rules! call_energy {
            ($t:ty, $phi:ty, $p:ty, $ts:expr, $qs:expr, $phs:expr, $us:expr, $vs:expr, $ps:expr, $p1d:expr) => {
                self.inner.update_energy_chunk::<$t, $phi, $p>(
                    ks, ke, $ts, $qs, $phs, $us, $vs, $ps, $p1d, n_outer, n_inner,
                )
            };
        }

        detach_scoped(py, || {
            if all_t_f32 {
                let ts = tr.as_f32();
                let qs = qr.map(|r| r.as_f32());
                let us = ur.map(|r| r.as_f32());
                let vs = vr.map(|r| r.as_f32());
                match (phir, pr) {
                    (None, None) => call_energy!(f32, f32, f64, ts, qs, None, us, vs, None, false),
                    (Some(pb), None) if pb.is_f32() => {
                        call_energy!(
                            f32,
                            f32,
                            f64,
                            ts,
                            qs,
                            Some(pb.as_f32()),
                            us,
                            vs,
                            None,
                            false
                        )
                    }
                    (Some(pb), None) => {
                        call_energy!(
                            f32,
                            f64,
                            f64,
                            ts,
                            qs,
                            Some(pb.as_f64()),
                            us,
                            vs,
                            None,
                            false
                        )
                    }
                    (None, Some((pc, p1d))) if pc.is_f32() => {
                        call_energy!(f32, f32, f32, ts, qs, None, us, vs, Some(pc.as_f32()), p1d)
                    }
                    (None, Some((pc, p1d))) => {
                        call_energy!(f32, f32, f64, ts, qs, None, us, vs, Some(pc.as_f64()), p1d)
                    }
                    (Some(pb), Some((pc, p1d))) if pb.is_f32() && pc.is_f32() => call_energy!(
                        f32,
                        f32,
                        f32,
                        ts,
                        qs,
                        Some(pb.as_f32()),
                        us,
                        vs,
                        Some(pc.as_f32()),
                        p1d
                    ),
                    (Some(pb), Some((pc, p1d))) if pb.is_f32() => call_energy!(
                        f32,
                        f32,
                        f64,
                        ts,
                        qs,
                        Some(pb.as_f32()),
                        us,
                        vs,
                        Some(pc.as_f64()),
                        p1d
                    ),
                    (Some(pb), Some((pc, p1d))) if pc.is_f32() => call_energy!(
                        f32,
                        f64,
                        f32,
                        ts,
                        qs,
                        Some(pb.as_f64()),
                        us,
                        vs,
                        Some(pc.as_f32()),
                        p1d
                    ),
                    (Some(pb), Some((pc, p1d))) => call_energy!(
                        f32,
                        f64,
                        f64,
                        ts,
                        qs,
                        Some(pb.as_f64()),
                        us,
                        vs,
                        Some(pc.as_f64()),
                        p1d
                    ),
                }
            } else {
                let t64 = tr.as_f64_cow();
                let q64 = qr.map(|r| r.as_f64_cow());
                let u64 = ur.map(|r| r.as_f64_cow());
                let v64 = vr.map(|r| r.as_f64_cow());
                let phi64 = phir.map(|b| b.as_f64_cow());
                match pr {
                    None => call_energy!(
                        f64,
                        f64,
                        f64,
                        &t64,
                        q64.as_deref(),
                        phi64.as_deref(),
                        u64.as_deref(),
                        v64.as_deref(),
                        None,
                        false
                    ),
                    Some((pc, p1d)) if pc.is_f32() => call_energy!(
                        f64,
                        f64,
                        f32,
                        &t64,
                        q64.as_deref(),
                        phi64.as_deref(),
                        u64.as_deref(),
                        v64.as_deref(),
                        Some(pc.as_f32()),
                        p1d
                    ),
                    Some((pc, p1d)) => call_energy!(
                        f64,
                        f64,
                        f64,
                        &t64,
                        q64.as_deref(),
                        phi64.as_deref(),
                        u64.as_deref(),
                        v64.as_deref(),
                        Some(pc.as_f64()),
                        p1d
                    ),
                }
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
            StreamingColumnIntegralOutput::Generic(v) | StreamingColumnIntegralOutput::Tcwv(v) => {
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        merge_acc(&mut self.inner, &other.inner)
    }
}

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
) -> PyResult<Bound<'py, PyDict>> {
    dict_from_f64_vecs(
        py,
        vec![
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
        ],
    )
}

#[inline(never)]
fn parse_budget_config(
    divide_by_g: bool,
    skipna: bool,
    enthalpy_reference_temp: f64,
    input_itemsize: usize,
    formulation: &str,
) -> PyResult<BudgetConfig> {
    let formulation = BudgetFormulation::parse(formulation).map_err(error_to_py)?;
    Ok(BudgetConfig {
        divide_by_g,
        skipna,
        enthalpy_reference_temp: Some(enthalpy_reference_temp),
        input_itemsize: input_itemsize.max(4),
        formulation,
    })
}

#[pyclass(name = "StreamingBudgetAccumulator")]
#[derive(Clone)]
pub struct StreamingBudgetAccumulator {
    inner: RsStreamingBudgetAccumulator,
}

#[pymethods]
impl StreamingBudgetAccumulator {
    #[staticmethod]
    #[pyo3(signature = (ak, bk, ps, phis=None, constants=None, skipna=false, enthalpy_reference_temp=0.0, divide_by_g=true, input_itemsize=4, formulation="coupled"))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid(
        py: Python<'_>,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        phis: Option<&Bound<'_, PyAny>>,
        constants: Option<&Bound<'_, PyAny>>,
        skipna: bool,
        enthalpy_reference_temp: f64,
        divide_by_g: bool,
        input_itemsize: usize,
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
    #[pyo3(signature = (ncol, nlev, reversed=false, phis=None, constants=None, skipna=false, enthalpy_reference_temp=0.0, divide_by_g=true, input_itemsize=4, formulation="coupled"))]
    #[allow(clippy::too_many_arguments)]
    fn pressure(
        py: Python<'_>,
        ncol: usize,
        nlev: usize,
        reversed: bool,
        phis: Option<&Bound<'_, PyAny>>,
        constants: Option<&Bound<'_, PyAny>>,
        skipna: bool,
        enthalpy_reference_temp: f64,
        divide_by_g: bool,
        input_itemsize: usize,
        formulation: &str,
    ) -> PyResult<Self> {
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
    fn ncol(&self) -> usize {
        self.inner.ncol()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn levels_accumulated(&self) -> usize {
        self.inner.levels_accumulated()
    }

    #[getter]
    fn is_complete(&self) -> bool {
        self.inner.is_complete()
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
        k_start: isize,
        k_stop: isize,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
        t: &Bound<'_, PyAny>,
        phi: Option<&Bound<'_, PyAny>>,
        p_half: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
        let cl = ke - ks;
        let ncol = self.inner.ncol();
        let (ubuf, n_outer, n_inner) = extract_strided_chunk(u, "u", ncol, cl)?;
        let (vbuf, vo, vi) = extract_strided_chunk(v, "v", ncol, cl)?;
        let (qbuf, qo, qi) = extract_strided_chunk(q, "q", ncol, cl)?;
        let (tbuf, to, ti) = extract_strided_chunk(t, "t", ncol, cl)?;
        if (vo, vi) != (n_outer, n_inner)
            || (qo, qi) != (n_outer, n_inner)
            || (to, ti) != (n_outer, n_inner)
        {
            return Err(value_err(
                "u, v, q, t must share identical chunk shapes".to_owned(),
            ));
        }
        let phibuf = extract_opt_strided_chunk(phi, "phi", ncol, cl)?;
        let p_parsed = p_half
            .filter(|x| !x.is_none())
            .map(|x| extract_coord_chunk(x, "p_half", ncol, cl + 1))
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
        let phir = phibuf.as_ref().map(|b| b.0.as_slice());
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));
        let all_f32 = ur.is_f32() && vr.is_f32() && qr.is_f32() && tr.is_f32();

        macro_rules! call_hyb {
            ($t:ty, $phi:ty, $u:expr, $v:expr, $q:expr, $ts:expr, $phs:expr) => {
                self.inner.update_hybrid_chunk::<$t, $phi>(
                    ks, ke, $u, $v, $q, $ts, $phs, n_outer, n_inner,
                )
            };
        }
        macro_rules! call_pres {
            ($t:ty, $p:ty, $phi:ty, $u:expr, $v:expr, $q:expr, $ts:expr, $ps:expr, $p1d:expr, $phs:expr) => {
                self.inner.update_pressure_chunk::<$t, $p, $phi>(
                    ks, ke, $u, $v, $q, $ts, $ps, $p1d, $phs, n_outer, n_inner,
                )
            };
        }

        detach_scoped(py, || {
            if is_hyb {
                if all_f32 {
                    let (us, vs, qs, ts) = (ur.as_f32(), vr.as_f32(), qr.as_f32(), tr.as_f32());
                    match phir {
                        None => call_hyb!(f32, f64, us, vs, qs, ts, None),
                        Some(pb) if pb.is_f32() => {
                            call_hyb!(f32, f32, us, vs, qs, ts, Some(pb.as_f32()))
                        }
                        Some(pb) => call_hyb!(f32, f64, us, vs, qs, ts, Some(pb.as_f64())),
                    }
                } else {
                    let (u64, v64, q64, t64) = (
                        ur.as_f64_cow(),
                        vr.as_f64_cow(),
                        qr.as_f64_cow(),
                        tr.as_f64_cow(),
                    );
                    let p64 = phir.map(|b| b.as_f64_cow());
                    call_hyb!(f64, f64, &u64, &v64, &q64, &t64, p64.as_deref())
                }
            } else {
                let (pb, p1d) = pr.expect("checked non-None above");
                if all_f32 {
                    let (us, vs, qs, ts) = (ur.as_f32(), vr.as_f32(), qr.as_f32(), tr.as_f32());
                    match (pb.is_f32(), phir) {
                        (true, None) => {
                            call_pres!(f32, f32, f64, us, vs, qs, ts, pb.as_f32(), p1d, None)
                        }
                        (false, None) => {
                            call_pres!(f32, f64, f64, us, vs, qs, ts, pb.as_f64(), p1d, None)
                        }
                        (true, Some(qb)) if qb.is_f32() => call_pres!(
                            f32,
                            f32,
                            f32,
                            us,
                            vs,
                            qs,
                            ts,
                            pb.as_f32(),
                            p1d,
                            Some(qb.as_f32())
                        ),
                        (false, Some(qb)) if qb.is_f32() => call_pres!(
                            f32,
                            f64,
                            f32,
                            us,
                            vs,
                            qs,
                            ts,
                            pb.as_f64(),
                            p1d,
                            Some(qb.as_f32())
                        ),
                        (true, Some(qb)) => call_pres!(
                            f32,
                            f32,
                            f64,
                            us,
                            vs,
                            qs,
                            ts,
                            pb.as_f32(),
                            p1d,
                            Some(qb.as_f64())
                        ),
                        (false, Some(qb)) => call_pres!(
                            f32,
                            f64,
                            f64,
                            us,
                            vs,
                            qs,
                            ts,
                            pb.as_f64(),
                            p1d,
                            Some(qb.as_f64())
                        ),
                    }
                } else {
                    let (u64, v64, q64, t64) = (
                        ur.as_f64_cow(),
                        vr.as_f64_cow(),
                        qr.as_f64_cow(),
                        tr.as_f64_cow(),
                    );
                    let phi64 = phir.map(|b| b.as_f64_cow());
                    if pb.is_f32() {
                        call_pres!(
                            f64,
                            f32,
                            f64,
                            &u64,
                            &v64,
                            &q64,
                            &t64,
                            pb.as_f32(),
                            p1d,
                            phi64.as_deref()
                        )
                    } else {
                        call_pres!(
                            f64,
                            f64,
                            f64,
                            &u64,
                            &v64,
                            &q64,
                            &t64,
                            pb.as_f64(),
                            p1d,
                            phi64.as_deref()
                        )
                    }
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
        finalized_budget_to_py(py, f)
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        merge_acc(&mut self.inner, &other.inner)
    }
}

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
    let rs_m = BudgetMomentResult {
        m_dry: get_v("m_dry")?,
        m_q: get_v("m_q")?,
        m_lq: get_v("m_lq")?,
        m_h: get_v("m_h")?,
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
    finalized_budget_to_py(py, f)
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

#[pymethods]
impl StreamingConservativeRemapAccumulator {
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
        input_itemsize: usize,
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
        ncol: usize,
        nlev: usize,
        tgt_p_half: &Bound<'_, PyAny>,
        src_p_half_1d: Option<&Bound<'_, PyAny>>,
        method: &str,
        out_of_bounds: &str,
        positive_definite: bool,
        input_itemsize: usize,
    ) -> PyResult<Self> {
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

    #[getter]
    fn ncol(&self) -> usize {
        self.inner.ncol()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn nout(&self) -> usize {
        self.inner.nout()
    }

    #[pyo3(signature = (k_start, k_stop, values, src_p_half=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        k_start: isize,
        k_stop: isize,
        values: &Bound<'_, PyAny>,
        src_p_half: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
        let cl = ke - ks;
        let ncol = self.inner.ncol();
        let (vbuf, n_outer, n_inner) = extract_strided_chunk(values, "values", ncol, cl)?;
        let p_parsed = src_p_half
            .filter(|x| !x.is_none())
            .map(|x| extract_coord_chunk(x, "src_p_half", ncol, cl + 1))
            .transpose()?;

        let vr = vbuf.as_slice();
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_slice(), *p1d));

        macro_rules! call_remap {
            ($t:ty, $p:ty, $v:expr, $ps:expr, $p1d:expr) => {
                self.inner
                    .update_chunk::<$t, $p>(ks, ke, $v, $ps, $p1d, n_outer, n_inner)
            };
        }

        detach_scoped(py, || match (vr.is_f32(), pr) {
            (true, None) => call_remap!(f32, f64, vr.as_f32(), None, false),
            (false, None) => call_remap!(f64, f64, vr.as_f64(), None, false),
            (true, Some((pb, p1d))) if pb.is_f32() => {
                call_remap!(f32, f32, vr.as_f32(), Some(pb.as_f32()), p1d)
            }
            (true, Some((pb, p1d))) => call_remap!(f32, f64, vr.as_f32(), Some(pb.as_f64()), p1d),
            (false, Some((pb, p1d))) if pb.is_f32() => {
                call_remap!(f64, f32, vr.as_f64(), Some(pb.as_f32()), p1d)
            }
            (false, Some((pb, p1d))) => call_remap!(f64, f64, vr.as_f64(), Some(pb.as_f64()), p1d),
        })
        .map_err(error_to_py)
    }

    #[pyo3(signature = (consume=false))]
    fn finalize<'py>(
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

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

#[pymethods]
impl StreamingVerticalInterpAccumulator {
    #[staticmethod]
    #[pyo3(signature = (mode, ak, bk, ps, target_pressures, orog=None, extrapolate=true, constants=None, input_itemsize=8))]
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
        input_itemsize: usize,
    ) -> PyResult<Self> {
        let vm = parse_vertical_interp_mode(mode, extrapolate)?;
        let (ak_v, bk_v, ps_v, tc) = extract_hybrid_meta(py, ak, bk, ps, constants)?;
        let orog_v = extract_opt_flat_f64(orog, "orog")?;
        let (tgt_v, tgt_1d, nout) = extract_target_1d_or_2d(
            target_pressures,
            ps_v.len(),
            "target_pressures ncol mismatch",
            0,
            false,
        )?;
        let inner = RsStreamingVerticalInterpAccumulator::new_hybrid(
            vm,
            &ak_v,
            &bk_v,
            &ps_v,
            orog_v.as_deref(),
            &tgt_v,
            tgt_1d,
            nout,
            tc,
            input_itemsize,
        )
        .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn ncol(&self) -> usize {
        self.inner.ncol()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn nout(&self) -> usize {
        self.inner.nout()
    }

    #[pyo3(signature = (k_start, k_stop, f0, f1=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        k_start: isize,
        k_stop: isize,
        f0: &Bound<'_, PyAny>,
        f1: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
        let cl = ke - ks;
        let ncol = self.inner.ncol();
        let (b0, n_outer, n_inner) = extract_strided_chunk(f0, "f0", ncol, cl)?;
        let b1 = extract_opt_strided_chunk(f1, "f1", ncol, cl)?;

        let r0 = b0.as_slice();
        let r1 = b1.as_ref().map(|x| x.0.as_slice());

        detach_scoped(py, || {
            if r0.is_f32() && r1.is_none_or(|x| x.is_f32()) {
                self.inner.update_chunk::<f32>(
                    ks,
                    ke,
                    r0.as_f32(),
                    r1.map(|x| x.as_f32()),
                    n_outer,
                    n_inner,
                )
            } else {
                let c0 = r0.as_f64_cow();
                let c1 = r1.map(|x| x.as_f64_cow());
                self.inner
                    .update_chunk::<f64>(ks, ke, &c0, c1.as_deref(), n_outer, n_inner)
            }
        })
        .map_err(error_to_py)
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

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

#[pymethods]
impl StreamingOceanVerticalAccumulator {
    #[staticmethod]
    #[pyo3(signature = (mode, ncol, nlev, dst_coords, bottom_depth=None, positive_down=true, method="linear", extrapolate="nan", eos="teos10", p_ref=0.0, inversion_mode="monotone_envelope", input_itemsize=8))]
    #[allow(clippy::too_many_arguments)]
    fn create(
        mode: &str,
        ncol: usize,
        nlev: usize,
        dst_coords: &Bound<'_, PyAny>,
        bottom_depth: Option<&Bound<'_, PyAny>>,
        positive_down: bool,
        method: &str,
        extrapolate: &str,
        eos: &str,
        p_ref: f64,
        inversion_mode: &str,
        input_itemsize: usize,
    ) -> PyResult<Self> {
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

    #[getter]
    fn ncol(&self) -> usize {
        self.inner.ncol()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn nout(&self) -> usize {
        self.inner.nout()
    }

    #[pyo3(signature = (k_start, k_stop, values, coord, temp=None, sal=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        k_start: isize,
        k_stop: isize,
        values: &Bound<'_, PyAny>,
        coord: &Bound<'_, PyAny>,
        temp: Option<&Bound<'_, PyAny>>,
        sal: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.inner.nlev())?;
        let cl = ke - ks;
        let ncol = self.inner.ncol();
        let (vbuf, n_outer, n_inner) = extract_strided_chunk(values, "values", ncol, cl)?;
        let (cbuf, coord_1d) =
            extract_opt_coord_inferred(Some(coord), "coord", ncol, cl)?.expect("coord is non-None");
        let tbuf = extract_opt_strided_chunk(temp, "temp", ncol, cl)?;
        let sbuf = extract_opt_strided_chunk(sal, "sal", ncol, cl)?;

        let (vr, cr) = (vbuf.as_slice(), cbuf.as_slice());
        let tr = tbuf.as_ref().map(|x| x.0.as_slice());
        let sr = sbuf.as_ref().map(|x| x.0.as_slice());
        let all_f32 = vr.is_f32() && tr.is_none_or(|x| x.is_f32()) && sr.is_none_or(|x| x.is_f32());

        macro_rules! call_ocean {
            ($t:ty, $c:ty, $vs:expr, $cs:expr, $ts:expr, $ss:expr) => {
                self.inner
                    .update_chunk::<$t, $c>(ks, ke, $vs, $cs, coord_1d, $ts, $ss, n_outer, n_inner)
            };
        }

        detach_scoped(py, || {
            if all_f32 {
                let (vs, ts, ss) = (vr.as_f32(), tr.map(|x| x.as_f32()), sr.map(|x| x.as_f32()));
                if cr.is_f32() {
                    call_ocean!(f32, f32, vs, cr.as_f32(), ts, ss)
                } else {
                    call_ocean!(f32, f64, vs, cr.as_f64(), ts, ss)
                }
            } else {
                let v64 = vr.as_f64_cow();
                let t64 = tr.map(|x| x.as_f64_cow());
                let s64 = sr.map(|x| x.as_f64_cow());
                if cr.is_f32() {
                    call_ocean!(f64, f32, &v64, cr.as_f32(), t64.as_deref(), s64.as_deref())
                } else {
                    call_ocean!(f64, f64, &v64, cr.as_f64(), t64.as_deref(), s64.as_deref())
                }
            }
        })
        .map_err(error_to_py)
    }

    #[pyo3(signature = (consume=false))]
    fn finalize<'py>(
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

// ============================================================================
// Early-Exit Bottom-Up Weather & Severe-Weather Accumulators
// ============================================================================

#[pyclass(name = "StreamingFreezingLevelAccumulator")]
#[derive(Clone)]
pub struct StreamingFreezingLevelAccumulator {
    inner: RsStreamingFreezingLevelAccumulator,
    nlev: usize,
    ncol: usize,
}

#[pymethods]
impl StreamingFreezingLevelAccumulator {
    #[staticmethod]
    #[pyo3(signature = (ak, bk, ps, z_sfc=None, target_temp=273.15, crossing_mode="highest", subfreezing_mode="nan", constants=None, input_itemsize=8))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid(
        py: Python<'_>,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        z_sfc: Option<&Bound<'_, PyAny>>,
        target_temp: f64,
        crossing_mode: &str,
        subfreezing_mode: &str,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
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
        k_start: isize,
        k_stop: isize,
        t: &Bound<'_, PyAny>,
        q: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (tb, no, ni) = extract_strided_chunk(t, "t", self.ncol, cl)?;
        let qb = extract_opt_strided_chunk(q, "q", self.ncol, cl)?;
        let tr = tb.as_slice();
        let qr = qb.as_ref().map(|x| x.0.as_slice());
        detach_scoped(py, || {
            if tr.is_f32() && qr.is_none_or(|x| x.is_f32()) {
                self.inner
                    .update_chunk::<f32>(ks, ke, tr.as_f32(), qr.map(|x| x.as_f32()), no, ni)
            } else {
                let t64 = tr.as_f64_cow();
                let q64 = qr.map(|x| x.as_f64_cow());
                self.inner
                    .update_chunk::<f64>(ks, ke, &t64, q64.as_deref(), no, ni)
            }
        })
        .map_err(error_to_py)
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pyclass(name = "StreamingCloudBaseAccumulator")]
#[derive(Clone)]
pub struct StreamingCloudBaseAccumulator {
    inner: RsStreamingCloudBaseAccumulator,
    nlev: usize,
    ncol: usize,
}

#[pymethods]
impl StreamingCloudBaseAccumulator {
    #[staticmethod]
    #[pyo3(signature = (ak, bk, ps, z_sfc=None, base_threshold=0.01, ceiling_threshold=0.5, constants=None, input_itemsize=8))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid(
        py: Python<'_>,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        z_sfc: Option<&Bound<'_, PyAny>>,
        base_threshold: f64,
        ceiling_threshold: f64,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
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
        k_start: isize,
        k_stop: isize,
        cc: &Bound<'_, PyAny>,
        t: &Bound<'_, PyAny>,
        q: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (ccb, no, ni) = extract_strided_chunk(cc, "cc", self.ncol, cl)?;
        let (tb, _, _) = extract_strided_chunk(t, "t", self.ncol, cl)?;
        let qb = extract_opt_strided_chunk(q, "q", self.ncol, cl)?;
        let (ccr, tr) = (ccb.as_slice(), tb.as_slice());
        let qr = qb.as_ref().map(|x| x.0.as_slice());
        detach_scoped(py, || {
            if ccr.is_f32() && tr.is_f32() && qr.is_none_or(|x| x.is_f32()) {
                self.inner.update_chunk::<f32>(
                    ks,
                    ke,
                    ccr.as_f32(),
                    tr.as_f32(),
                    qr.map(|x| x.as_f32()),
                    no,
                    ni,
                )
            } else {
                let cc64 = ccr.as_f64_cow();
                let t64 = tr.as_f64_cow();
                let q64 = qr.map(|x| x.as_f64_cow());
                self.inner
                    .update_chunk::<f64>(ks, ke, &cc64, &t64, q64.as_deref(), no, ni)
            }
        })
        .map_err(error_to_py)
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pyclass(name = "StreamingSrhAccumulator")]
#[derive(Clone)]
pub struct StreamingSrhAccumulator {
    inner: RsStreamingSrhAccumulator,
    nlev: usize,
    ncol: usize,
}

#[pymethods]
impl StreamingSrhAccumulator {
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
        top_height_m: f64,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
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
        k_start: isize,
        k_stop: isize,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        t: &Bound<'_, PyAny>,
        q: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (ub, no, ni) = extract_strided_chunk(u, "u", self.ncol, cl)?;
        let (vb, _, _) = extract_strided_chunk(v, "v", self.ncol, cl)?;
        let (tb, _, _) = extract_strided_chunk(t, "t", self.ncol, cl)?;
        let qb = extract_opt_strided_chunk(q, "q", self.ncol, cl)?;
        let (ur, vr, tr) = (ub.as_slice(), vb.as_slice(), tb.as_slice());
        let qr = qb.as_ref().map(|x| x.0.as_slice());
        detach_scoped(py, || {
            if ur.is_f32() && vr.is_f32() && tr.is_f32() && qr.is_none_or(|x| x.is_f32()) {
                self.inner.update_chunk::<f32>(
                    ks,
                    ke,
                    ur.as_f32(),
                    vr.as_f32(),
                    tr.as_f32(),
                    qr.map(|x| x.as_f32()),
                    no,
                    ni,
                )
            } else {
                let u64 = ur.as_f64_cow();
                let v64 = vr.as_f64_cow();
                let t64 = tr.as_f64_cow();
                let q64 = qr.map(|x| x.as_f64_cow());
                self.inner
                    .update_chunk::<f64>(ks, ke, &u64, &v64, &t64, q64.as_deref(), no, ni)
            }
        })
        .map_err(error_to_py)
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pyclass(name = "StreamingWindGustAccumulator")]
#[derive(Clone)]
pub struct StreamingWindGustAccumulator {
    inner: RsStreamingWindGustAccumulator,
    nlev: usize,
    ncol: usize,
}

#[pymethods]
impl StreamingWindGustAccumulator {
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
        von_karman=0.4
    ))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid(
        py: Python<'_>,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        u10: &Bound<'_, PyAny>,
        v10: &Bound<'_, PyAny>,
        c_conv: f64,
        input_itemsize: usize,
        u_star: Option<&Bound<'_, PyAny>>,
        roughness_length: Option<&Bound<'_, PyAny>>,
        obukhov_length: Option<&Bound<'_, PyAny>>,
        t2m: Option<&Bound<'_, PyAny>>,
        t_skin: Option<&Bound<'_, PyAny>>,
        convective_precip: Option<&Bound<'_, PyAny>>,
        c_ugn: f64,
        pbl_height: f64,
        default_roughness: f64,
        conv_precip_threshold: f64,
        conv_precip_scale: f64,
        constants: Option<&Bound<'_, PyAny>>,
        von_karman: f64,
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
                c_ugn,
                c_conv,
                pbl_height,
                default_roughness,
                conv_precip_threshold,
                conv_precip_scale,
                constants: tc.as_ref(),
                von_karman,
            },
            input_itemsize,
        )
        .map_err(error_to_py)?;
        Ok(Self { inner, nlev, ncol })
    }

    fn update(
        &mut self,
        py: Python<'_>,
        k_start: isize,
        k_stop: isize,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (ub, no, ni) = extract_strided_chunk(u, "u", self.ncol, cl)?;
        let (vb, _, _) = extract_strided_chunk(v, "v", self.ncol, cl)?;
        let (ur, vr) = (ub.as_slice(), vb.as_slice());
        detach_scoped(py, || {
            if ur.is_f32() && vr.is_f32() {
                self.inner
                    .update_chunk::<f32>(ks, ke, ur.as_f32(), vr.as_f32(), no, ni)
            } else {
                let u64 = ur.as_f64_cow();
                let v64 = vr.as_f64_cow();
                self.inner.update_chunk::<f64>(ks, ke, &u64, &v64, no, ni)
            }
        })
        .map_err(error_to_py)
    }

    #[pyo3(signature = (consume=false))]
    fn finalize<'py>(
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pyclass(name = "StreamingPrecipitationTypeAccumulator")]
#[derive(Clone)]
pub struct StreamingPrecipitationTypeAccumulator {
    inner: RsStreamingPrecipitationTypeAccumulator,
    nlev: usize,
    ncol: usize,
}

#[pymethods]
impl StreamingPrecipitationTypeAccumulator {
    #[staticmethod]
    #[pyo3(signature = (
        ak,
        bk,
        ps,
        top_pressure_pa=30000.0,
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
        top_pressure_pa: f64,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
        t_melt: Option<f64>,
        warm_nose_offset: Option<f64>,
        t_sfc: Option<&Bound<'_, PyAny>>,
        use_wet_bulb: bool,
        precip_threshold: f64,
        thresholds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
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
        k_start: isize,
        k_stop: isize,
        t: &Bound<'_, PyAny>,
        precip: Option<&Bound<'_, PyAny>>,
        q: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (tb, no, ni) = extract_strided_chunk(t, "t", self.ncol, cl)?;
        let q_ext = extract_opt_strided_chunk(q, "q", self.ncol, cl)?;
        if let Some((_, q_no, q_ni)) = &q_ext {
            if *q_no != no || *q_ni != ni {
                return Err(value_err(
                    "q chunk layout must match t chunk layout".to_string(),
                ));
            }
        }
        let pr_v = extract_opt_flat_f64(precip, "precip")?;
        let tr = tb.as_slice();
        let qr = q_ext.as_ref().map(|(qb, _, _)| qb.as_slice());
        detach_scoped(py, || {
            if tr.is_f32() && qr.is_none_or(|x| x.is_f32()) {
                self.inner.update_chunk_with_humidity::<f32>(
                    ks,
                    ke,
                    tr.as_f32(),
                    qr.map(|qs| qs.as_f32()),
                    pr_v.as_deref(),
                    no,
                    ni,
                )
            } else {
                let t64 = tr.as_f64_cow();
                let q64 = qr.map(|qs| qs.as_f64_cow());
                self.inner.update_chunk_with_humidity::<f64>(
                    ks,
                    ke,
                    &t64,
                    q64.as_deref(),
                    pr_v.as_deref(),
                    no,
                    ni,
                )
            }
        })
        .map_err(error_to_py)
    }

    #[pyo3(signature = (consume=false))]
    fn finalize<'py>(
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

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pyclass(name = "StreamingCapeCinAccumulator")]
#[derive(Clone)]
pub struct StreamingCapeCinAccumulator {
    inner: RsStreamingCapeCinAccumulator,
    nlev: usize,
    ncol: usize,
}

#[pymethods]
impl StreamingCapeCinAccumulator {
    #[staticmethod]
    #[pyo3(signature = (ak, bk, ps, orog=None, top_pressure_pa=10000.0, constants=None, input_itemsize=8))]
    fn hybrid(
        py: Python<'_>,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        orog: Option<&Bound<'_, PyAny>>,
        top_pressure_pa: f64,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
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
            CapeConfig::default(),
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
        k_start: isize,
        k_stop: isize,
        t: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (tb, no, ni) = extract_strided_chunk(t, "t", self.ncol, cl)?;
        let (qb, _, _) = extract_strided_chunk(q, "q", self.ncol, cl)?;
        let (tr, qr) = (tb.as_slice(), qb.as_slice());
        detach_scoped(py, || {
            if tr.is_f32() && qr.is_f32() {
                self.inner
                    .update_chunk::<f32>(ks, ke, tr.as_f32(), qr.as_f32(), no, ni)
            } else {
                let t64 = tr.as_f64_cow();
                let q64 = qr.as_f64_cow();
                self.inner.update_chunk::<f64>(ks, ke, &t64, &q64, no, ni)
            }
        })
        .map_err(error_to_py)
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
        d.set_item(
            "lcl_level",
            Array1::from_vec(res.lcl_level).into_pyarray(py),
        )?;
        d.set_item(
            "lfc_level",
            Array1::from_vec(res.lfc_level).into_pyarray(py),
        )?;
        d.set_item("el_level", Array1::from_vec(res.el_level).into_pyarray(py))?;
        Ok(d)
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pyclass(name = "StreamingTropopauseAccumulator")]
#[derive(Clone)]
pub struct StreamingTropopauseAccumulator {
    inner: RsStreamingTropopauseAccumulator,
    nlev: usize,
    ncol: usize,
}

#[pymethods]
impl StreamingTropopauseAccumulator {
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
        p_min_pa: Option<f64>,
        p_max_pa: Option<f64>,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
        lapse_rate: Option<f64>,
        mode: u8,
        orog: Option<&Bound<'_, PyAny>>,
        config: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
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
        k_start: isize,
        k_stop: isize,
        t: &Bound<'_, PyAny>,
        q: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (tb, no, ni) = extract_strided_chunk(t, "t", self.ncol, cl)?;
        let q_ext = extract_opt_strided_chunk(q, "q", self.ncol, cl)?;
        if let Some((_, q_no, q_ni)) = &q_ext {
            if *q_no != no || *q_ni != ni {
                return Err(value_err(
                    "q chunk layout must match t chunk layout".to_string(),
                ));
            }
        }
        let tr = tb.as_slice();
        let qr = q_ext.as_ref().map(|(qb, _, _)| qb.as_slice());
        detach_scoped(py, || {
            if tr.is_f32() && qr.is_none_or(|x| x.is_f32()) {
                self.inner.update_chunk_with_humidity::<f32>(
                    ks,
                    ke,
                    tr.as_f32(),
                    qr.map(|qs| qs.as_f32()),
                    no,
                    ni,
                )
            } else {
                let t64 = tr.as_f64_cow();
                let q64 = qr.map(|qs| qs.as_f64_cow());
                self.inner
                    .update_chunk_with_humidity::<f64>(ks, ke, &t64, q64.as_deref(), no, ni)
            }
        })
        .map_err(error_to_py)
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
        d.set_item(
            "level_index",
            Array1::from_vec(res.level_index).into_pyarray(py),
        )?;
        Ok(d)
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        estimate_mem(&self.inner, chunk_levels)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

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
