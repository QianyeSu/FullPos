//! PyO3 bindings for vertical chunk-streaming accumulators and memory-budget estimation
//! (`fullpos-vertical` Phase 1, Phase 2, Phase 3).

use fullpos_core::FullposError;
use fullpos_vertical::{
    finalize_budget as rs_finalize_budget, BoundSpec, BudgetConfig, BudgetMomentResult, CapeConfig,
    ChunkSeamState as RsChunkSeamState, ConservativeRemapConfig, ConservativeRemapMethod,
    FinalizedBudgetResult, FreezingCrossingMode,
    HydrostaticStreamState as RsHydrostaticStreamState, IsopycnalInversionMode,
    MergeableAccumulator, OceanDepthMethod, OceanEos, OceanExtrapolateMode, OceanStreamMode,
    OutOfBoundsPolicy, StreamDirection, StreamingAccumulator,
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
    ThermodynamicConstants as RsThermodynamicConstants, VerticalStreamInterpMode,
};
use numpy::ndarray::Array1;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::borrow::Cow;

use crate::constants::extract_constants;
use crate::{detach_scoped, error_to_py};

/// Send/Sync slice borrow extracted before `py.detach(...)` (zero-copy native `f32`/`f64`).
#[derive(Copy, Clone)]
enum RawSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> RawSlice<'a> {
    #[inline]
    fn is_f32(self) -> bool {
        matches!(self, Self::F32(_))
    }

    #[inline]
    fn as_f32(self) -> &'a [f32] {
        match self {
            Self::F32(s) => s,
            Self::F64(_) => panic!("expected f32 slice"),
        }
    }

    #[inline]
    fn as_f64(self) -> &'a [f64] {
        match self {
            Self::F64(s) => s,
            Self::F32(_) => panic!("expected f64 slice"),
        }
    }

    #[inline]
    fn as_f64_cow(self) -> Cow<'a, [f64]> {
        match self {
            Self::F64(s) => Cow::Borrowed(s),
            Self::F32(s) => Cow::Owned(s.iter().map(|&x| x as f64).collect()),
        }
    }
}

enum StridedChunk<'py> {
    F32B2(PyReadonlyArray2<'py, f32>),
    F32B3(PyReadonlyArray3<'py, f32>),
    F32Owned(Vec<f32>),
    F64B2(PyReadonlyArray2<'py, f64>),
    F64B3(PyReadonlyArray3<'py, f64>),
    F64Owned(Vec<f64>),
}

impl StridedChunk<'_> {
    #[inline]
    fn as_raw(&self) -> RawSlice<'_> {
        match self {
            Self::F32B2(ro) => RawSlice::F32(ro.as_slice().unwrap()),
            Self::F32B3(ro) => RawSlice::F32(ro.as_slice().unwrap()),
            Self::F32Owned(v) => RawSlice::F32(v.as_slice()),
            Self::F64B2(ro) => RawSlice::F64(ro.as_slice().unwrap()),
            Self::F64B3(ro) => RawSlice::F64(ro.as_slice().unwrap()),
            Self::F64Owned(v) => RawSlice::F64(v.as_slice()),
        }
    }
}

enum Vec1Or2<'py> {
    F32B1(PyReadonlyArray1<'py, f32>),
    F32B2(PyReadonlyArray2<'py, f32>),
    F32B3(PyReadonlyArray3<'py, f32>),
    F32Owned(Vec<f32>),
    F64B1(PyReadonlyArray1<'py, f64>),
    F64B2(PyReadonlyArray2<'py, f64>),
    F64B3(PyReadonlyArray3<'py, f64>),
    F64Owned(Vec<f64>),
}

impl Vec1Or2<'_> {
    #[inline]
    fn as_raw(&self) -> RawSlice<'_> {
        match self {
            Self::F32B1(ro) => RawSlice::F32(ro.as_slice().unwrap()),
            Self::F32B2(ro) => RawSlice::F32(ro.as_slice().unwrap()),
            Self::F32B3(ro) => RawSlice::F32(ro.as_slice().unwrap()),
            Self::F32Owned(v) => RawSlice::F32(v.as_slice()),
            Self::F64B1(ro) => RawSlice::F64(ro.as_slice().unwrap()),
            Self::F64B2(ro) => RawSlice::F64(ro.as_slice().unwrap()),
            Self::F64B3(ro) => RawSlice::F64(ro.as_slice().unwrap()),
            Self::F64Owned(v) => RawSlice::F64(v.as_slice()),
        }
    }
}

fn copy_1d<T: Element + Copy>(ro: &PyReadonlyArray1<'_, T>) -> Vec<T> {
    ro.as_array().iter().copied().collect()
}

fn copy_2d<T: Element + Copy>(ro: &PyReadonlyArray2<'_, T>) -> Vec<T> {
    let v = ro.as_array();
    let (r, c) = v.dim();
    let mut out = Vec::with_capacity(r * c);
    for i in 0..r {
        for j in 0..c {
            out.push(v[[i, j]]);
        }
    }
    out
}

fn copy_3d<T: Element + Copy>(ro: &PyReadonlyArray3<'_, T>) -> Vec<T> {
    let v = ro.as_array();
    let (a, b, c) = v.dim();
    let mut out = Vec::with_capacity(a * b * c);
    for i in 0..a {
        for j in 0..b {
            for k in 0..c {
                out.push(v[[i, j, k]]);
            }
        }
    }
    out
}

fn extract_strided_chunk<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ncol: usize,
    expected_cl: usize,
) -> PyResult<(StridedChunk<'py>, usize, usize)> {
    if obj.cast::<PyArray2<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray2<'py, f32>>()?;
        let sh = ro.shape();
        if sh[0] != expected_ncol || sh[1] != expected_cl {
            return Err(PyValueError::new_err(format!(
                "{name} shape ({}, {}) does not match expected ({expected_ncol}, {expected_cl})",
                sh[0], sh[1]
            )));
        }
        let buf = if ro.is_c_contiguous() {
            StridedChunk::F32B2(ro)
        } else {
            StridedChunk::F32Owned(copy_2d(&ro))
        };
        return Ok((buf, expected_ncol, 1));
    }
    if obj.cast::<PyArray3<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray3<'py, f32>>()?;
        let sh = ro.shape();
        if sh[0] * sh[2] != expected_ncol || sh[1] != expected_cl {
            return Err(PyValueError::new_err(format!(
                "{name} shape ({}, {}, {}) does not match ncol={expected_ncol}, chunk_levels={expected_cl}",
                sh[0], sh[1], sh[2]
            )));
        }
        let (no, ni) = (sh[0], sh[2]);
        let buf = if ro.is_c_contiguous() {
            StridedChunk::F32B3(ro)
        } else {
            StridedChunk::F32Owned(copy_3d(&ro))
        };
        return Ok((buf, no, ni));
    }
    if obj.cast::<PyArray2<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray2<'py, f64>>()?;
        let sh = ro.shape();
        if sh[0] != expected_ncol || sh[1] != expected_cl {
            return Err(PyValueError::new_err(format!(
                "{name} shape ({}, {}) does not match expected ({expected_ncol}, {expected_cl})",
                sh[0], sh[1]
            )));
        }
        let buf = if ro.is_c_contiguous() {
            StridedChunk::F64B2(ro)
        } else {
            StridedChunk::F64Owned(copy_2d(&ro))
        };
        return Ok((buf, expected_ncol, 1));
    }
    if obj.cast::<PyArray3<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray3<'py, f64>>()?;
        let sh = ro.shape();
        if sh[0] * sh[2] != expected_ncol || sh[1] != expected_cl {
            return Err(PyValueError::new_err(format!(
                "{name} shape ({}, {}, {}) does not match ncol={expected_ncol}, chunk_levels={expected_cl}",
                sh[0], sh[1], sh[2]
            )));
        }
        let (no, ni) = (sh[0], sh[2]);
        let buf = if ro.is_c_contiguous() {
            StridedChunk::F64B3(ro)
        } else {
            StridedChunk::F64Owned(copy_3d(&ro))
        };
        return Ok((buf, no, ni));
    }
    if let Ok(ro) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let sh = ro.shape();
        if sh[0] != expected_ncol || sh[1] != expected_cl {
            return Err(PyValueError::new_err(format!(
                "{name} shape ({}, {}) does not match expected ({expected_ncol}, {expected_cl})",
                sh[0], sh[1]
            )));
        }
        let buf = if ro.is_c_contiguous() {
            StridedChunk::F64B2(ro)
        } else {
            StridedChunk::F64Owned(copy_2d(&ro))
        };
        return Ok((buf, expected_ncol, 1));
    }
    let ro3 = obj.extract::<PyReadonlyArray3<'py, f64>>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a 2D (ncol, chunk_levels) or 3D (n_outer, chunk_levels, n_inner) float32/float64 array"
        ))
    })?;
    let sh = ro3.shape();
    if sh[0] * sh[2] != expected_ncol || sh[1] != expected_cl {
        return Err(PyValueError::new_err(format!(
            "{name} shape ({}, {}, {}) does not match ncol={expected_ncol}, chunk_levels={expected_cl}",
            sh[0], sh[1], sh[2]
        )));
    }
    let (no, ni) = (sh[0], sh[2]);
    let buf = if ro3.is_c_contiguous() {
        StridedChunk::F64B3(ro3)
    } else {
        StridedChunk::F64Owned(copy_3d(&ro3))
    };
    Ok((buf, no, ni))
}

fn extract_coord_chunk<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ncol: usize,
    expected_lev: usize,
) -> PyResult<(Vec1Or2<'py>, bool)> {
    if obj.cast::<PyArray1<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray1<'py, f32>>()?;
        if ro.len() != expected_lev {
            return Err(PyValueError::new_err(format!(
                "{name} 1D len {} != expected {expected_lev}",
                ro.len()
            )));
        }
        let buf = if ro.is_c_contiguous() {
            Vec1Or2::F32B1(ro)
        } else {
            Vec1Or2::F32Owned(copy_1d(&ro))
        };
        return Ok((buf, true));
    }
    if obj.cast::<PyArray1<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray1<'py, f64>>()?;
        if ro.len() != expected_lev {
            return Err(PyValueError::new_err(format!(
                "{name} 1D len {} != expected {expected_lev}",
                ro.len()
            )));
        }
        let buf = if ro.is_c_contiguous() {
            Vec1Or2::F64B1(ro)
        } else {
            Vec1Or2::F64Owned(copy_1d(&ro))
        };
        return Ok((buf, true));
    }
    if obj.cast::<PyArray2<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray2<'py, f32>>()?;
        let sh = ro.shape();
        if sh[0] != expected_ncol || sh[1] != expected_lev {
            return Err(PyValueError::new_err(format!(
                "{name} 2D shape ({}, {}) != ({expected_ncol}, {expected_lev})",
                sh[0], sh[1]
            )));
        }
        let buf = if ro.is_c_contiguous() {
            Vec1Or2::F32B2(ro)
        } else {
            Vec1Or2::F32Owned(copy_2d(&ro))
        };
        return Ok((buf, false));
    }
    if obj.cast::<PyArray3<f32>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray3<'py, f32>>()?;
        let sh = ro.shape();
        if sh[0] * sh[2] != expected_ncol || sh[1] != expected_lev {
            return Err(PyValueError::new_err(format!(
                "{name} 3D shape ({}, {}, {}) != ncol={expected_ncol}, levels={expected_lev}",
                sh[0], sh[1], sh[2]
            )));
        }
        let buf = if ro.is_c_contiguous() {
            Vec1Or2::F32B3(ro)
        } else {
            Vec1Or2::F32Owned(copy_3d(&ro))
        };
        return Ok((buf, false));
    }
    if obj.cast::<PyArray2<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray2<'py, f64>>()?;
        let sh = ro.shape();
        if sh[0] != expected_ncol || sh[1] != expected_lev {
            return Err(PyValueError::new_err(format!(
                "{name} 2D shape ({}, {}) != ({expected_ncol}, {expected_lev})",
                sh[0], sh[1]
            )));
        }
        let buf = if ro.is_c_contiguous() {
            Vec1Or2::F64B2(ro)
        } else {
            Vec1Or2::F64Owned(copy_2d(&ro))
        };
        return Ok((buf, false));
    }
    if obj.cast::<PyArray3<f64>>().is_ok() {
        let ro = obj.extract::<PyReadonlyArray3<'py, f64>>()?;
        let sh = ro.shape();
        if sh[0] * sh[2] != expected_ncol || sh[1] != expected_lev {
            return Err(PyValueError::new_err(format!(
                "{name} 3D shape ({}, {}, {}) != ncol={expected_ncol}, levels={expected_lev}",
                sh[0], sh[1], sh[2]
            )));
        }
        let buf = if ro.is_c_contiguous() {
            Vec1Or2::F64B3(ro)
        } else {
            Vec1Or2::F64Owned(copy_3d(&ro))
        };
        return Ok((buf, false));
    }
    if let Ok(ro1) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if ro1.len() != expected_lev {
            return Err(PyValueError::new_err(format!(
                "{name} 1D len {} != expected {expected_lev}",
                ro1.len()
            )));
        }
        let buf = if ro1.is_c_contiguous() {
            Vec1Or2::F64B1(ro1)
        } else {
            Vec1Or2::F64Owned(copy_1d(&ro1))
        };
        return Ok((buf, true));
    }
    if let Ok(ro2) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        let sh = ro2.shape();
        if sh[0] != expected_ncol || sh[1] != expected_lev {
            return Err(PyValueError::new_err(format!(
                "{name} 2D shape ({}, {}) != ({expected_ncol}, {expected_lev})",
                sh[0], sh[1]
            )));
        }
        let buf = if ro2.is_c_contiguous() {
            Vec1Or2::F64B2(ro2)
        } else {
            Vec1Or2::F64Owned(copy_2d(&ro2))
        };
        return Ok((buf, false));
    }
    let ro3 = obj.extract::<PyReadonlyArray3<'py, f64>>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a 1D/2D/3D float32/float64 array"))
    })?;
    let sh = ro3.shape();
    if sh[0] * sh[2] != expected_ncol || sh[1] != expected_lev {
        return Err(PyValueError::new_err(format!(
            "{name} 3D shape ({}, {}, {}) != ncol={expected_ncol}, levels={expected_lev}",
            sh[0], sh[1], sh[2]
        )));
    }
    let buf = if ro3.is_c_contiguous() {
        Vec1Or2::F64B3(ro3)
    } else {
        Vec1Or2::F64Owned(copy_3d(&ro3))
    };
    Ok((buf, false))
}

fn extract_1d_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let ro = obj
        .extract::<PyReadonlyArray1<'_, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D float array")))?;
    Ok(ro.as_array().iter().copied().collect())
}

fn extract_opt_1d_f64(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<Vec<f64>>> {
    match obj {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => Ok(Some(extract_1d_f64(v, name)?)),
    }
}

fn extract_flat_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Ok(ro) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(ro.as_array().iter().copied().collect());
    }
    if let Ok(ro2) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        return Ok(copy_2d(&ro2));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 1D or 2D float array"
    )))
}

fn extract_opt_flat_f64(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<Vec<f64>>> {
    match obj {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => Ok(Some(extract_flat_f64(v, name)?)),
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

fn parse_bound(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
    expected_ncol: usize,
) -> PyResult<ParsedBound> {
    let Some(val) = obj else {
        return Ok(ParsedBound::None);
    };
    if val.is_none() {
        return Ok(ParsedBound::None);
    }
    if let Ok(s) = val.extract::<f64>() {
        return Ok(ParsedBound::Scalar(s));
    }
    let v = extract_flat_f64(val, name)?;
    if v.len() == 1 {
        return Ok(ParsedBound::Scalar(v[0]));
    }
    if v.len() != expected_ncol {
        return Err(PyValueError::new_err(format!(
            "{name} len {} != expected ncol {expected_ncol}",
            v.len()
        )));
    }
    Ok(ParsedBound::PerCol(v))
}

fn vec_to_py1d<'py>(py: Python<'py>, v: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    Array1::from_vec(v).into_pyarray(py)
}

fn vec_to_py2d<'py>(
    py: Python<'py>,
    v: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    numpy::ndarray::Array2::from_shape_vec((rows, cols), v)
        .map(|arr| arr.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn validate_k_range(k_start: isize, k_stop: isize, nlev: usize) -> PyResult<(usize, usize)> {
    if k_start < 0 || k_stop <= k_start || (k_stop as usize) > nlev {
        return Err(PyValueError::new_err(format!(
            "invalid chunk range [{k_start}, {k_stop}) for nlev={nlev}"
        )));
    }
    Ok((k_start as usize, k_stop as usize))
}

fn parse_constants(
    py: Python<'_>,
    constants: Option<&Bound<'_, PyAny>>,
) -> PyResult<RsThermodynamicConstants> {
    Ok(extract_constants(py, constants)?.unwrap_or_default())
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
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let tc = parse_constants(py, constants)?;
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

fn parse_direction(direction: &str) -> PyResult<StreamDirection> {
    match direction {
        "bottom_up" => Ok(StreamDirection::BottomUp),
        "top_down" => Ok(StreamDirection::TopDown),
        other => Err(PyValueError::new_err(format!(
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
// Phase 1: StreamingColumnIntegralAccumulator
// ============================================================================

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
        other => Err(PyValueError::new_err(format!(
            "unknown StreamingColumnIntegralAccumulator mode {other:?}"
        ))),
    }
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
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let ncol = ps_v.len();
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let pt_b = parse_bound(p_top, "p_top", ncol)?;
        let pb_b = parse_bound(p_bottom, "p_bottom", ncol)?;
        let tc = parse_constants(py, constants)?;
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
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let pt_b = parse_bound(p_top, "p_top", ncol)?;
        let pb_b = parse_bound(p_bottom, "p_bottom", ncol)?;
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
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let pt_b = parse_bound(p_top, "p_top", ncol)?;
        let pb_b = parse_bound(p_bottom, "p_bottom", ncol)?;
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
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let pt_b = parse_bound(p_top, "p_top", ncol)?;
        let pb_b = parse_bound(p_bottom, "p_bottom", ncol)?;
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
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let pt_b = parse_bound(p_top, "p_top", ncol)?;
        let pb_b = parse_bound(p_bottom, "p_bottom", ncol)?;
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
        let p_parsed = if let Some(pc) = p_chunk.filter(|x| !x.is_none()) {
            let sh_lev = pc
                .getattr("shape")
                .and_then(|s| {
                    let dims: Vec<usize> = s.extract()?;
                    Ok(*dims.get(1).or(dims.first()).unwrap_or(&cl))
                })
                .unwrap_or(cl);
            Some(extract_coord_chunk(pc, "p_chunk", ncol, sh_lev)?)
        } else {
            None
        };

        let vr = vbuf.as_raw();
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_raw(), *p1d));

        detach_scoped(py, || match (vr.is_f32(), pr) {
            (true, None) => self.inner.update_scalar_chunk::<f32, f64>(
                ks,
                ke,
                vr.as_f32(),
                None,
                false,
                n_outer,
                n_inner,
            ),
            (false, None) => self.inner.update_scalar_chunk::<f64, f64>(
                ks,
                ke,
                vr.as_f64(),
                None,
                false,
                n_outer,
                n_inner,
            ),
            (true, Some((p_raw, p1d))) if p_raw.is_f32() => {
                self.inner.update_scalar_chunk::<f32, f32>(
                    ks,
                    ke,
                    vr.as_f32(),
                    Some(p_raw.as_f32()),
                    p1d,
                    n_outer,
                    n_inner,
                )
            }
            (true, Some((p_raw, p1d))) => self.inner.update_scalar_chunk::<f32, f64>(
                ks,
                ke,
                vr.as_f32(),
                Some(p_raw.as_f64()),
                p1d,
                n_outer,
                n_inner,
            ),
            (false, Some((p_raw, p1d))) if p_raw.is_f32() => {
                self.inner.update_scalar_chunk::<f64, f32>(
                    ks,
                    ke,
                    vr.as_f64(),
                    Some(p_raw.as_f32()),
                    p1d,
                    n_outer,
                    n_inner,
                )
            }
            (false, Some((p_raw, p1d))) => self.inner.update_scalar_chunk::<f64, f64>(
                ks,
                ke,
                vr.as_f64(),
                Some(p_raw.as_f64()),
                p1d,
                n_outer,
                n_inner,
            ),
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
            return Err(PyValueError::new_err("q, u, v layouts must match"));
        }
        let p_parsed = if let Some(pc) = p_chunk.filter(|x| !x.is_none()) {
            let sh_lev = pc
                .getattr("shape")
                .and_then(|s| {
                    let dims: Vec<usize> = s.extract()?;
                    Ok(*dims.get(1).or(dims.first()).unwrap_or(&cl))
                })
                .unwrap_or(cl);
            Some(extract_coord_chunk(pc, "p_chunk", ncol, sh_lev)?)
        } else {
            None
        };
        let (qr, ur, vr) = (qbuf.as_raw(), ubuf.as_raw(), vbuf.as_raw());
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_raw(), *p1d));
        let all_f32 = qr.is_f32() && ur.is_f32() && vr.is_f32();
        detach_scoped(py, || {
            if all_f32 {
                match pr {
                    None => self.inner.update_ivt_chunk::<f32, f64>(
                        ks,
                        ke,
                        qr.as_f32(),
                        ur.as_f32(),
                        vr.as_f32(),
                        None,
                        false,
                        n_outer,
                        n_inner,
                    ),
                    Some((p_raw, p1d)) if p_raw.is_f32() => {
                        self.inner.update_ivt_chunk::<f32, f32>(
                            ks,
                            ke,
                            qr.as_f32(),
                            ur.as_f32(),
                            vr.as_f32(),
                            Some(p_raw.as_f32()),
                            p1d,
                            n_outer,
                            n_inner,
                        )
                    }
                    Some((p_raw, p1d)) => self.inner.update_ivt_chunk::<f32, f64>(
                        ks,
                        ke,
                        qr.as_f32(),
                        ur.as_f32(),
                        vr.as_f32(),
                        Some(p_raw.as_f64()),
                        p1d,
                        n_outer,
                        n_inner,
                    ),
                }
            } else {
                let q64 = qr.as_f64_cow();
                let u64 = ur.as_f64_cow();
                let v64 = vr.as_f64_cow();
                match pr {
                    None => self.inner.update_ivt_chunk::<f64, f64>(
                        ks, ke, &q64, &u64, &v64, None, false, n_outer, n_inner,
                    ),
                    Some((p_raw, p1d)) if p_raw.is_f32() => {
                        self.inner.update_ivt_chunk::<f64, f32>(
                            ks,
                            ke,
                            &q64,
                            &u64,
                            &v64,
                            Some(p_raw.as_f32()),
                            p1d,
                            n_outer,
                            n_inner,
                        )
                    }
                    Some((p_raw, p1d)) => self.inner.update_ivt_chunk::<f64, f64>(
                        ks,
                        ke,
                        &q64,
                        &u64,
                        &v64,
                        Some(p_raw.as_f64()),
                        p1d,
                        n_outer,
                        n_inner,
                    ),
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
        let qbuf = q
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "q", ncol, cl))
            .transpose()?;
        let phibuf = phi
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "phi", ncol, cl))
            .transpose()?;
        let ubuf = u
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "u", ncol, cl))
            .transpose()?;
        let vbuf = v
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "v", ncol, cl))
            .transpose()?;
        let p_parsed = if let Some(pc) = p_chunk.filter(|x| !x.is_none()) {
            let sh_lev = pc
                .getattr("shape")
                .and_then(|s| {
                    let dims: Vec<usize> = s.extract()?;
                    Ok(*dims.get(1).or(dims.first()).unwrap_or(&cl))
                })
                .unwrap_or(cl);
            Some(extract_coord_chunk(pc, "p_chunk", ncol, sh_lev)?)
        } else {
            None
        };

        let tr = tbuf.as_raw();
        let qr = qbuf.as_ref().map(|b| b.0.as_raw());
        let phir = phibuf.as_ref().map(|b| b.0.as_raw());
        let ur = ubuf.as_ref().map(|b| b.0.as_raw());
        let vr = vbuf.as_ref().map(|b| b.0.as_raw());
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_raw(), *p1d));

        let all_t_f32 = tr.is_f32()
            && qr.is_none_or(|r| r.is_f32())
            && ur.is_none_or(|r| r.is_f32())
            && vr.is_none_or(|r| r.is_f32());

        detach_scoped(py, || {
            if all_t_f32 {
                let ts = tr.as_f32();
                let qs = qr.map(|r| r.as_f32());
                let us = ur.map(|r| r.as_f32());
                let vs = vr.map(|r| r.as_f32());
                match (phir, pr) {
                    (None, None) => self.inner.update_energy_chunk::<f32, f32, f64>(
                        ks, ke, ts, qs, None, us, vs, None, false, n_outer, n_inner,
                    ),
                    (Some(pb), None) if pb.is_f32() => {
                        self.inner.update_energy_chunk::<f32, f32, f64>(
                            ks,
                            ke,
                            ts,
                            qs,
                            Some(pb.as_f32()),
                            us,
                            vs,
                            None,
                            false,
                            n_outer,
                            n_inner,
                        )
                    }
                    (Some(pb), None) => self.inner.update_energy_chunk::<f32, f64, f64>(
                        ks,
                        ke,
                        ts,
                        qs,
                        Some(pb.as_f64()),
                        us,
                        vs,
                        None,
                        false,
                        n_outer,
                        n_inner,
                    ),
                    (None, Some((pc, p1d))) if pc.is_f32() => {
                        self.inner.update_energy_chunk::<f32, f32, f32>(
                            ks,
                            ke,
                            ts,
                            qs,
                            None,
                            us,
                            vs,
                            Some(pc.as_f32()),
                            p1d,
                            n_outer,
                            n_inner,
                        )
                    }
                    (None, Some((pc, p1d))) => self.inner.update_energy_chunk::<f32, f32, f64>(
                        ks,
                        ke,
                        ts,
                        qs,
                        None,
                        us,
                        vs,
                        Some(pc.as_f64()),
                        p1d,
                        n_outer,
                        n_inner,
                    ),
                    (Some(pb), Some((pc, p1d))) if pb.is_f32() && pc.is_f32() => {
                        self.inner.update_energy_chunk::<f32, f32, f32>(
                            ks,
                            ke,
                            ts,
                            qs,
                            Some(pb.as_f32()),
                            us,
                            vs,
                            Some(pc.as_f32()),
                            p1d,
                            n_outer,
                            n_inner,
                        )
                    }
                    (Some(pb), Some((pc, p1d))) if pb.is_f32() => {
                        self.inner.update_energy_chunk::<f32, f32, f64>(
                            ks,
                            ke,
                            ts,
                            qs,
                            Some(pb.as_f32()),
                            us,
                            vs,
                            Some(pc.as_f64()),
                            p1d,
                            n_outer,
                            n_inner,
                        )
                    }
                    (Some(pb), Some((pc, p1d))) if pc.is_f32() => {
                        self.inner.update_energy_chunk::<f32, f64, f32>(
                            ks,
                            ke,
                            ts,
                            qs,
                            Some(pb.as_f64()),
                            us,
                            vs,
                            Some(pc.as_f32()),
                            p1d,
                            n_outer,
                            n_inner,
                        )
                    }
                    (Some(pb), Some((pc, p1d))) => self.inner.update_energy_chunk::<f32, f64, f64>(
                        ks,
                        ke,
                        ts,
                        qs,
                        Some(pb.as_f64()),
                        us,
                        vs,
                        Some(pc.as_f64()),
                        p1d,
                        n_outer,
                        n_inner,
                    ),
                }
            } else {
                let t64 = tr.as_f64_cow();
                let q64 = qr.map(|r| r.as_f64_cow());
                let u64 = ur.map(|r| r.as_f64_cow());
                let v64 = vr.map(|r| r.as_f64_cow());
                let phi64 = phir.map(|r| r.as_f64_cow());
                match pr {
                    None => self.inner.update_energy_chunk::<f64, f64, f64>(
                        ks,
                        ke,
                        &t64,
                        q64.as_deref(),
                        phi64.as_deref(),
                        u64.as_deref(),
                        v64.as_deref(),
                        None,
                        false,
                        n_outer,
                        n_inner,
                    ),
                    Some((pc, p1d)) if pc.is_f32() => {
                        self.inner.update_energy_chunk::<f64, f64, f32>(
                            ks,
                            ke,
                            &t64,
                            q64.as_deref(),
                            phi64.as_deref(),
                            u64.as_deref(),
                            v64.as_deref(),
                            Some(pc.as_f32()),
                            p1d,
                            n_outer,
                            n_inner,
                        )
                    }
                    Some((pc, p1d)) => self.inner.update_energy_chunk::<f64, f64, f64>(
                        ks,
                        ke,
                        &t64,
                        q64.as_deref(),
                        phi64.as_deref(),
                        u64.as_deref(),
                        v64.as_deref(),
                        Some(pc.as_f64()),
                        p1d,
                        n_outer,
                        n_inner,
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
                let d = PyDict::new(py);
                d.set_item("dse", vec_to_py1d(py, ce.dse))?;
                match ce.mse {
                    Some(m) => d.set_item("mse", vec_to_py1d(py, m))?,
                    None => d.set_item("mse", py.None())?,
                }
                match ce.ke {
                    Some(k) => d.set_item("ke", vec_to_py1d(py, k))?,
                    None => d.set_item("ke", py.None())?,
                }
                Ok(d.into_any().unbind())
            }
        }
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        self.inner.merge(&other.inner).map_err(error_to_py)
    }
}

// ============================================================================
// Phase 1: StreamingBudgetAccumulator + finalize_budget
// ============================================================================

fn budget_moments_to_py<'py>(
    py: Python<'py>,
    m: BudgetMomentResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("m_dry", vec_to_py1d(py, m.m_dry))?;
    d.set_item("m_q", vec_to_py1d(py, m.m_q))?;
    d.set_item("m_lq", vec_to_py1d(py, m.m_lq))?;
    d.set_item("m_h", vec_to_py1d(py, m.m_h))?;
    d.set_item("f_dry_u", vec_to_py1d(py, m.f_dry_u))?;
    d.set_item("f_dry_v", vec_to_py1d(py, m.f_dry_v))?;
    d.set_item("f_q_u", vec_to_py1d(py, m.f_q_u))?;
    d.set_item("f_q_v", vec_to_py1d(py, m.f_q_v))?;
    d.set_item("f_lq_u", vec_to_py1d(py, m.f_lq_u))?;
    d.set_item("f_lq_v", vec_to_py1d(py, m.f_lq_v))?;
    d.set_item("f_h_u", vec_to_py1d(py, m.f_h_u))?;
    d.set_item("f_h_v", vec_to_py1d(py, m.f_h_v))?;
    d.set_item("m_uu", vec_to_py1d(py, m.m_uu))?;
    d.set_item("m_uv", vec_to_py1d(py, m.m_uv))?;
    d.set_item("m_vv", vec_to_py1d(py, m.m_vv))?;
    d.set_item("f_ku", vec_to_py1d(py, m.f_ku))?;
    d.set_item("f_kv", vec_to_py1d(py, m.f_kv))?;
    Ok(d)
}

fn finalized_budget_to_py<'py>(
    py: Python<'py>,
    f: FinalizedBudgetResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("f_dry_u", vec_to_py1d(py, f.f_dry_u))?;
    d.set_item("f_dry_v", vec_to_py1d(py, f.f_dry_v))?;
    d.set_item("f_q_u", vec_to_py1d(py, f.f_q_u))?;
    d.set_item("f_q_v", vec_to_py1d(py, f.f_q_v))?;
    d.set_item("f_lq_u", vec_to_py1d(py, f.f_lq_u))?;
    d.set_item("f_lq_v", vec_to_py1d(py, f.f_lq_v))?;
    d.set_item("f_h_u", vec_to_py1d(py, f.f_h_u))?;
    d.set_item("f_h_v", vec_to_py1d(py, f.f_h_v))?;
    d.set_item("m_k", vec_to_py1d(py, f.m_k))?;
    d.set_item("f_ku", vec_to_py1d(py, f.f_ku))?;
    d.set_item("f_kv", vec_to_py1d(py, f.f_kv))?;
    d.set_item("f_total_u", vec_to_py1d(py, f.f_total_u))?;
    d.set_item("f_total_v", vec_to_py1d(py, f.f_total_v))?;
    Ok(d)
}

#[pyclass(name = "StreamingBudgetAccumulator")]
#[derive(Clone)]
pub struct StreamingBudgetAccumulator {
    inner: RsStreamingBudgetAccumulator,
}

#[pymethods]
impl StreamingBudgetAccumulator {
    #[staticmethod]
    #[pyo3(signature = (ak, bk, ps, phis=None, constants=None, skipna=false, enthalpy_reference_temp=0.0, divide_by_g=true, input_itemsize=4))]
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
    ) -> PyResult<Self> {
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let tc = parse_constants(py, constants)?;
        let cfg = BudgetConfig {
            divide_by_g,
            skipna,
            enthalpy_reference_temp: Some(enthalpy_reference_temp),
            input_itemsize: input_itemsize.max(4),
        };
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
    #[pyo3(signature = (ncol, nlev, reversed=false, phis=None, constants=None, skipna=false, enthalpy_reference_temp=0.0, divide_by_g=true, input_itemsize=4))]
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
    ) -> PyResult<Self> {
        let phis_v = extract_opt_flat_f64(phis, "phis")?;
        let tc = parse_constants(py, constants)?;
        let cfg = BudgetConfig {
            divide_by_g,
            skipna,
            enthalpy_reference_temp: Some(enthalpy_reference_temp),
            input_itemsize: input_itemsize.max(4),
        };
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
            return Err(PyValueError::new_err(
                "u, v, q, t must share identical chunk shapes",
            ));
        }
        let phibuf = phi
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "phi", ncol, cl))
            .transpose()?;
        let p_parsed = p_half
            .filter(|x| !x.is_none())
            .map(|x| extract_coord_chunk(x, "p_half", ncol, cl + 1))
            .transpose()?;

        let (ur, vr, qr, tr) = (ubuf.as_raw(), vbuf.as_raw(), qbuf.as_raw(), tbuf.as_raw());
        let phir = phibuf.as_ref().map(|b| b.0.as_raw());
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_raw(), *p1d));
        let all_f32 = ur.is_f32() && vr.is_f32() && qr.is_f32() && tr.is_f32();
        let is_hyb = self.inner.hydrostatic().is_hybrid();

        detach_scoped(py, || {
            if is_hyb {
                if pr.is_some() {
                    return Err(FullposError::InvalidArgument(
                        "p_half must be None for hybrid StreamingBudgetAccumulator".to_string(),
                    ));
                }
                if all_f32 {
                    match phir {
                        None => self.inner.update_hybrid_chunk::<f32, f64>(
                            ks,
                            ke,
                            ur.as_f32(),
                            vr.as_f32(),
                            qr.as_f32(),
                            tr.as_f32(),
                            None,
                            n_outer,
                            n_inner,
                        ),
                        Some(pb) if pb.is_f32() => self.inner.update_hybrid_chunk::<f32, f32>(
                            ks,
                            ke,
                            ur.as_f32(),
                            vr.as_f32(),
                            qr.as_f32(),
                            tr.as_f32(),
                            Some(pb.as_f32()),
                            n_outer,
                            n_inner,
                        ),
                        Some(pb) => self.inner.update_hybrid_chunk::<f32, f64>(
                            ks,
                            ke,
                            ur.as_f32(),
                            vr.as_f32(),
                            qr.as_f32(),
                            tr.as_f32(),
                            Some(pb.as_f64()),
                            n_outer,
                            n_inner,
                        ),
                    }
                } else {
                    let u64 = ur.as_f64_cow();
                    let v64 = vr.as_f64_cow();
                    let q64 = qr.as_f64_cow();
                    let t64 = tr.as_f64_cow();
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
                            .to_string(),
                    ));
                };
                if all_f32 {
                    match (pb.is_f32(), phir) {
                        (true, None) => self.inner.update_pressure_chunk::<f32, f32, f64>(
                            ks,
                            ke,
                            ur.as_f32(),
                            vr.as_f32(),
                            qr.as_f32(),
                            tr.as_f32(),
                            pb.as_f32(),
                            p1d,
                            None,
                            n_outer,
                            n_inner,
                        ),
                        (false, None) => self.inner.update_pressure_chunk::<f32, f64, f64>(
                            ks,
                            ke,
                            ur.as_f32(),
                            vr.as_f32(),
                            qr.as_f32(),
                            tr.as_f32(),
                            pb.as_f64(),
                            p1d,
                            None,
                            n_outer,
                            n_inner,
                        ),
                        (true, Some(qb)) if qb.is_f32() => {
                            self.inner.update_pressure_chunk::<f32, f32, f32>(
                                ks,
                                ke,
                                ur.as_f32(),
                                vr.as_f32(),
                                qr.as_f32(),
                                tr.as_f32(),
                                pb.as_f32(),
                                p1d,
                                Some(qb.as_f32()),
                                n_outer,
                                n_inner,
                            )
                        }
                        (false, Some(qb)) if qb.is_f32() => {
                            self.inner.update_pressure_chunk::<f32, f64, f32>(
                                ks,
                                ke,
                                ur.as_f32(),
                                vr.as_f32(),
                                qr.as_f32(),
                                tr.as_f32(),
                                pb.as_f64(),
                                p1d,
                                Some(qb.as_f32()),
                                n_outer,
                                n_inner,
                            )
                        }
                        (true, Some(qb)) => self.inner.update_pressure_chunk::<f32, f32, f64>(
                            ks,
                            ke,
                            ur.as_f32(),
                            vr.as_f32(),
                            qr.as_f32(),
                            tr.as_f32(),
                            pb.as_f32(),
                            p1d,
                            Some(qb.as_f64()),
                            n_outer,
                            n_inner,
                        ),
                        (false, Some(qb)) => self.inner.update_pressure_chunk::<f32, f64, f64>(
                            ks,
                            ke,
                            ur.as_f32(),
                            vr.as_f32(),
                            qr.as_f32(),
                            tr.as_f32(),
                            pb.as_f64(),
                            p1d,
                            Some(qb.as_f64()),
                            n_outer,
                            n_inner,
                        ),
                    }
                } else {
                    let u64 = ur.as_f64_cow();
                    let v64 = vr.as_f64_cow();
                    let q64 = qr.as_f64_cow();
                    let t64 = tr.as_f64_cow();
                    let phi64 = phir.map(|b| b.as_f64_cow());
                    if pb.is_f32() {
                        self.inner.update_pressure_chunk::<f64, f32, f64>(
                            ks,
                            ke,
                            &u64,
                            &v64,
                            &q64,
                            &t64,
                            pb.as_f32(),
                            p1d,
                            phi64.as_deref(),
                            n_outer,
                            n_inner,
                        )
                    } else {
                        self.inner.update_pressure_chunk::<f64, f64, f64>(
                            ks,
                            ke,
                            &u64,
                            &v64,
                            &q64,
                            &t64,
                            pb.as_f64(),
                            p1d,
                            phi64.as_deref(),
                            n_outer,
                            n_inner,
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
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        self.inner.merge(&other.inner).map_err(error_to_py)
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
            .ok_or_else(|| PyValueError::new_err(format!("moments dict missing key {key:?}")))?;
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
// Phase 2: Conservative Remapping, Vertical Interpolation, Ocean
// ============================================================================

fn parse_remap_cfg(
    method: &str,
    out_of_bounds: &str,
    positive_definite: bool,
) -> PyResult<ConservativeRemapConfig> {
    let m = match method.to_ascii_lowercase().as_str() {
        "pwc" | "piecewise_constant" | "constant" => ConservativeRemapMethod::PiecewiseConstant,
        "ppm" | "piecewise_parabolic" => ConservativeRemapMethod::Ppm,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown conservative remap method {other:?}"
            )))
        }
    };
    let oob = match out_of_bounds.to_ascii_lowercase().as_str() {
        "nan" => OutOfBoundsPolicy::Nan,
        "clamp" => OutOfBoundsPolicy::Clamp,
        "renormalize" => OutOfBoundsPolicy::Renormalize,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown out_of_bounds policy {other:?}"
            )))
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
            if let Ok(r1) = tgt_p_half.extract::<PyReadonlyArray1<'_, f64>>() {
                let v: Vec<f64> = r1.as_array().iter().copied().collect();
                let n = v.len().saturating_sub(1);
                (v, true, n)
            } else {
                let r2 = tgt_p_half.extract::<PyReadonlyArray2<'_, f64>>()?;
                let sh = r2.shape();
                if sh[0] != ncol || sh[1] < 2 {
                    return Err(PyValueError::new_err("invalid tgt_p_half shape"));
                }
                (copy_2d(&r2), false, sh[1] - 1)
            };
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
            if let Ok(r1) = tgt_p_half.extract::<PyReadonlyArray1<'_, f64>>() {
                let v: Vec<f64> = r1.as_array().iter().copied().collect();
                let n = v.len().saturating_sub(1);
                (v, true, n)
            } else {
                let r2 = tgt_p_half.extract::<PyReadonlyArray2<'_, f64>>()?;
                let sh = r2.shape();
                if sh[0] != ncol || sh[1] < 2 {
                    return Err(PyValueError::new_err("invalid tgt_p_half shape"));
                }
                (copy_2d(&r2), false, sh[1] - 1)
            };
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

        let vr = vbuf.as_raw();
        let pr = p_parsed.as_ref().map(|(pb, p1d)| (pb.as_raw(), *p1d));

        detach_scoped(py, || match (vr.is_f32(), pr) {
            (true, None) => self.inner.update_chunk::<f32, f64>(
                ks,
                ke,
                vr.as_f32(),
                None,
                false,
                n_outer,
                n_inner,
            ),
            (false, None) => self.inner.update_chunk::<f64, f64>(
                ks,
                ke,
                vr.as_f64(),
                None,
                false,
                n_outer,
                n_inner,
            ),
            (true, Some((pb, p1d))) if pb.is_f32() => self.inner.update_chunk::<f32, f32>(
                ks,
                ke,
                vr.as_f32(),
                Some(pb.as_f32()),
                p1d,
                n_outer,
                n_inner,
            ),
            (true, Some((pb, p1d))) => self.inner.update_chunk::<f32, f64>(
                ks,
                ke,
                vr.as_f32(),
                Some(pb.as_f64()),
                p1d,
                n_outer,
                n_inner,
            ),
            (false, Some((pb, p1d))) if pb.is_f32() => self.inner.update_chunk::<f64, f32>(
                ks,
                ke,
                vr.as_f64(),
                Some(pb.as_f32()),
                p1d,
                n_outer,
                n_inner,
            ),
            (false, Some((pb, p1d))) => self.inner.update_chunk::<f64, f64>(
                ks,
                ke,
                vr.as_f64(),
                Some(pb.as_f64()),
                p1d,
                n_outer,
                n_inner,
            ),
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
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
        let vm = match mode.to_ascii_lowercase().as_str() {
            "ppq" => VerticalStreamInterpMode::Ppq,
            "ppt" => VerticalStreamInterpMode::Ppt { extrapolate },
            "ppuv" => VerticalStreamInterpMode::Ppuv,
            "ppgeop" => VerticalStreamInterpMode::Ppgeop { extrapolate },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown vertical interp mode {other:?}"
                )))
            }
        };
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let ncol = ps_v.len();
        let orog_v = extract_opt_flat_f64(orog, "orog")?;
        let (tgt_v, tgt_1d, nout) =
            if let Ok(r1) = target_pressures.extract::<PyReadonlyArray1<'_, f64>>() {
                let v: Vec<f64> = r1.as_array().iter().copied().collect();
                let n = v.len();
                (v, true, n)
            } else {
                let r2 = target_pressures.extract::<PyReadonlyArray2<'_, f64>>()?;
                let sh = r2.shape();
                if sh[0] != ncol {
                    return Err(PyValueError::new_err("target_pressures ncol mismatch"));
                }
                (copy_2d(&r2), false, sh[1])
            };
        let tc = parse_constants(py, constants)?;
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
        let b1 = f1
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "f1", ncol, cl))
            .transpose()?;

        let r0 = b0.as_raw();
        let r1 = b1.as_ref().map(|x| x.0.as_raw());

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
            .finalize_with_consume(consume)
            .map_err(error_to_py)?;
        let ncol = self.inner.ncol();
        let nout = self.inner.nout();
        let a0 = vec_to_py2d(py, v0, ncol, nout)?;
        match v1_opt {
            None => Ok(a0.into_any().unbind()),
            Some(v1) => {
                let a1 = vec_to_py2d(py, v1, ncol, nout)?;
                Ok((a0, a1).into_pyobject(py)?.into_any().unbind())
            }
        }
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
        let dm = match method.to_ascii_lowercase().as_str() {
            "linear" => OceanDepthMethod::Linear,
            "pchip" => OceanDepthMethod::Pchip,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ocean method {other:?}"
                )))
            }
        };
        let ex = match extrapolate.to_ascii_lowercase().as_str() {
            "nan" => OceanExtrapolateMode::Nan,
            "clamp" => OceanExtrapolateMode::Clamp,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ocean extrapolate {other:?}"
                )))
            }
        };
        let oe = match eos.to_ascii_lowercase().as_str() {
            "teos10" | "gsw" => OceanEos::Teos10,
            "eos80" | "unesco" => OceanEos::Eos80,
            "jm95" | "jackett_mcdougall95" => OceanEos::JackettMcDougall95,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ocean eos {other:?}"
                )))
            }
        };
        let im = match inversion_mode.to_ascii_lowercase().as_str() {
            "monotone_envelope" | "envelope" => IsopycnalInversionMode::MonotoneEnvelope,
            "deepest" | "deepest_crossing" => IsopycnalInversionMode::DeepestCrossing,
            "first" | "first_crossing" | "shallowest" => IsopycnalInversionMode::FirstCrossing,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown inversion_mode {other:?}"
                )))
            }
        };
        let om = match mode.to_ascii_lowercase().as_str() {
            "conservative" | "conservative_depth" => OceanStreamMode::ConservativeDepth,
            "depth" => OceanStreamMode::Depth {
                method: dm,
                extrapolate: ex,
            },
            "isopycnal" => OceanStreamMode::Isopycnal {
                eos: oe,
                p_ref,
                inversion_mode: im,
                extrapolate: ex,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ocean mode {other:?}"
                )))
            }
        };
        let (dst_v, dst_1d, nout) =
            if let Ok(r1) = dst_coords.extract::<PyReadonlyArray1<'_, f64>>() {
                let v: Vec<f64> = r1.as_array().iter().copied().collect();
                let n = if matches!(om, OceanStreamMode::ConservativeDepth) {
                    v.len().saturating_sub(1)
                } else {
                    v.len()
                };
                (v, true, n)
            } else {
                let r2 = dst_coords.extract::<PyReadonlyArray2<'_, f64>>()?;
                let sh = r2.shape();
                if sh[0] != ncol {
                    return Err(PyValueError::new_err("dst_coords ncol mismatch"));
                }
                let n = if matches!(om, OceanStreamMode::ConservativeDepth) {
                    sh[1].saturating_sub(1)
                } else {
                    sh[1]
                };
                (copy_2d(&r2), false, n)
            };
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
        let c_lev = coord
            .getattr("shape")
            .and_then(|s| {
                let dims: Vec<usize> = s.extract()?;
                Ok(*dims.get(1).or(dims.first()).unwrap_or(&cl))
            })
            .unwrap_or(cl);
        let (cbuf, coord_1d) = extract_coord_chunk(coord, "coord", ncol, c_lev)?;
        let tbuf = temp
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "temp", ncol, cl))
            .transpose()?;
        let sbuf = sal
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "sal", ncol, cl))
            .transpose()?;

        let (vr, cr) = (vbuf.as_raw(), cbuf.as_raw());
        let tr = tbuf.as_ref().map(|x| x.0.as_raw());
        let sr = sbuf.as_ref().map(|x| x.0.as_raw());
        let all_f32 = vr.is_f32() && tr.is_none_or(|x| x.is_f32()) && sr.is_none_or(|x| x.is_f32());

        detach_scoped(py, || {
            if all_f32 {
                let vs = vr.as_f32();
                let ts = tr.map(|x| x.as_f32());
                let ss = sr.map(|x| x.as_f32());
                if cr.is_f32() {
                    self.inner.update_chunk::<f32, f32>(
                        ks,
                        ke,
                        vs,
                        cr.as_f32(),
                        coord_1d,
                        ts,
                        ss,
                        n_outer,
                        n_inner,
                    )
                } else {
                    self.inner.update_chunk::<f32, f64>(
                        ks,
                        ke,
                        vs,
                        cr.as_f64(),
                        coord_1d,
                        ts,
                        ss,
                        n_outer,
                        n_inner,
                    )
                }
            } else {
                let v64 = vr.as_f64_cow();
                let t64 = tr.map(|x| x.as_f64_cow());
                let s64 = sr.map(|x| x.as_f64_cow());
                if cr.is_f32() {
                    self.inner.update_chunk::<f64, f32>(
                        ks,
                        ke,
                        &v64,
                        cr.as_f32(),
                        coord_1d,
                        t64.as_deref(),
                        s64.as_deref(),
                        n_outer,
                        n_inner,
                    )
                } else {
                    self.inner.update_chunk::<f64, f64>(
                        ks,
                        ke,
                        &v64,
                        cr.as_f64(),
                        coord_1d,
                        t64.as_deref(),
                        s64.as_deref(),
                        n_outer,
                        n_inner,
                    )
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
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

// ============================================================================
// Phase 3: Early-Exit Bottom-Up Weather & Severe-Weather Accumulators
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
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let zs_v = extract_opt_flat_f64(z_sfc, "z_sfc")?;
        let cm = match crossing_mode.to_ascii_lowercase().as_str() {
            "highest" => FreezingCrossingMode::Highest,
            "lowest" => FreezingCrossingMode::Lowest,
            "surface_zero" => FreezingCrossingMode::SurfaceZero,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown crossing_mode {other:?}"
                )))
            }
        };
        let sm = match subfreezing_mode.to_ascii_lowercase().as_str() {
            "surface" => SubfreezingMode::Surface,
            "nan" => SubfreezingMode::Nan,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown subfreezing_mode {other:?}"
                )))
            }
        };
        let tc = parse_constants(py, constants)?;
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
        let qb = q
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "q", self.ncol, cl))
            .transpose()?;
        let tr = tb.as_raw();
        let qr = qb.as_ref().map(|x| x.0.as_raw());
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
        let d = PyDict::new(py);
        d.set_item("height", vec_to_py1d(py, res.height))?;
        d.set_item(
            "height_above_orography",
            vec_to_py1d(py, res.height_above_orography),
        )?;
        d.set_item("pressure", vec_to_py1d(py, res.pressure))?;
        Ok(d)
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let zs_v = extract_opt_flat_f64(z_sfc, "z_sfc")?;
        let tc = parse_constants(py, constants)?;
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
        let qb = q
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "q", self.ncol, cl))
            .transpose()?;
        let (ccr, tr) = (ccb.as_raw(), tb.as_raw());
        let qr = qb.as_ref().map(|x| x.0.as_raw());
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
        let d = PyDict::new(py);
        d.set_item("cloud_base", vec_to_py1d(py, res.cloud_base))?;
        d.set_item("ceiling", vec_to_py1d(py, res.ceiling))?;
        d.set_item(
            "cloud_base_above_orography",
            vec_to_py1d(py, res.cloud_base_above_orography),
        )?;
        d.set_item(
            "ceiling_above_orography",
            vec_to_py1d(py, res.ceiling_above_orography),
        )?;
        match res.cloud_base_pressure {
            Some(v) => d.set_item("cloud_base_pressure", vec_to_py1d(py, v))?,
            None => d.set_item("cloud_base_pressure", py.None())?,
        }
        match res.ceiling_pressure {
            Some(v) => d.set_item("ceiling_pressure", vec_to_py1d(py, v))?,
            None => d.set_item("ceiling_pressure", py.None())?,
        }
        Ok(d)
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let su_v = extract_flat_f64(storm_u, "storm_u")?;
        let sv_v = extract_flat_f64(storm_v, "storm_v")?;
        let orog_v = extract_opt_flat_f64(orog, "orog")?;
        let tc = parse_constants(py, constants)?;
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
        let qb = q
            .filter(|x| !x.is_none())
            .map(|x| extract_strided_chunk(x, "q", self.ncol, cl))
            .transpose()?;
        let (ur, vr, tr) = (ub.as_raw(), vb.as_raw(), tb.as_raw());
        let qr = qb.as_ref().map(|x| x.0.as_raw());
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
        let d = PyDict::new(py);
        d.set_item("srh", vec_to_py1d(py, res.srh))?;
        d.set_item("storm_u", vec_to_py1d(py, res.storm_u))?;
        d.set_item("storm_v", vec_to_py1d(py, res.storm_v))?;
        Ok(d)
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
    #[pyo3(signature = (ak, bk, ps, u10, v10, c_conv=0.6, input_itemsize=8))]
    fn hybrid(
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        u10: &Bound<'_, PyAny>,
        v10: &Bound<'_, PyAny>,
        c_conv: f64,
        input_itemsize: usize,
    ) -> PyResult<Self> {
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let u10_v = extract_flat_f64(u10, "u10")?;
        let v10_v = extract_flat_f64(v10, "v10")?;
        let nlev = ak_v.len().saturating_sub(1);
        let ncol = ps_v.len();
        let inner = RsStreamingWindGustAccumulator::new_hybrid(
            &ak_v,
            &bk_v,
            &ps_v,
            &u10_v,
            &v10_v,
            c_conv,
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
        let (ur, vr) = (ub.as_raw(), vb.as_raw());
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
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
    #[pyo3(signature = (ak, bk, ps, top_pressure_pa=30000.0, constants=None, input_itemsize=8))]
    fn hybrid(
        py: Python<'_>,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        top_pressure_pa: f64,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
    ) -> PyResult<Self> {
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let tc = parse_constants(py, constants)?;
        let nlev = ak_v.len().saturating_sub(1);
        let ncol = ps_v.len();
        let inner = RsStreamingPrecipitationTypeAccumulator::new_hybrid(
            &ak_v,
            &bk_v,
            &ps_v,
            top_pressure_pa,
            tc,
            input_itemsize,
        )
        .map_err(error_to_py)?;
        Ok(Self { inner, nlev, ncol })
    }

    #[pyo3(signature = (k_start, k_stop, t, precip=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        k_start: isize,
        k_stop: isize,
        t: &Bound<'_, PyAny>,
        precip: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (tb, no, ni) = extract_strided_chunk(t, "t", self.ncol, cl)?;
        let pr_v = extract_opt_flat_f64(precip, "precip")?;
        let tr = tb.as_raw();
        detach_scoped(py, || {
            if tr.is_f32() {
                self.inner
                    .update_chunk::<f32>(ks, ke, tr.as_f32(), pr_v.as_deref(), no, ni)
            } else {
                let t64 = tr.as_f64_cow();
                self.inner
                    .update_chunk::<f64>(ks, ke, &t64, pr_v.as_deref(), no, ni)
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
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let orog_v = extract_opt_flat_f64(orog, "orog")?;
        let tc = parse_constants(py, constants)?;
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
        let (tr, qr) = (tb.as_raw(), qb.as_raw());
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
        let d = PyDict::new(py);
        d.set_item("cape", vec_to_py1d(py, res.cape))?;
        d.set_item("cin", vec_to_py1d(py, res.cin))?;
        d.set_item("lcl_pressure", vec_to_py1d(py, res.lcl_pressure))?;
        d.set_item("lfc_pressure", vec_to_py1d(py, res.lfc_pressure))?;
        d.set_item("el_pressure", vec_to_py1d(py, res.el_pressure))?;
        Ok(d)
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
    #[pyo3(signature = (ak, bk, ps, p_min_pa=5000.0, p_max_pa=50000.0, constants=None, input_itemsize=8))]
    fn hybrid(
        py: Python<'_>,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        p_min_pa: f64,
        p_max_pa: f64,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
    ) -> PyResult<Self> {
        let ak_v = extract_1d_f64(ak, "ak")?;
        let bk_v = extract_1d_f64(bk, "bk")?;
        let ps_v = extract_flat_f64(ps, "ps")?;
        let tc = parse_constants(py, constants)?;
        let nlev = ak_v.len().saturating_sub(1);
        let ncol = ps_v.len();
        let inner = RsStreamingTropopauseAccumulator::new_hybrid(
            &ak_v,
            &bk_v,
            &ps_v,
            p_min_pa,
            p_max_pa,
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
    ) -> PyResult<bool> {
        let (ks, ke) = validate_k_range(k_start, k_stop, self.nlev)?;
        let cl = ke - ks;
        let (tb, no, ni) = extract_strided_chunk(t, "t", self.ncol, cl)?;
        let tr = tb.as_raw();
        detach_scoped(py, || {
            if tr.is_f32() {
                self.inner.update_chunk::<f32>(ks, ke, tr.as_f32(), no, ni)
            } else {
                let t64 = tr.as_f64_cow();
                self.inner.update_chunk::<f64>(ks, ke, &t64, no, ni)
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
        let d = PyDict::new(py);
        d.set_item(
            "level_index",
            Array1::from_vec(res.level_index).into_pyarray(py),
        )?;
        d.set_item("pressure", vec_to_py1d(py, res.pressure))?;
        d.set_item("temperature", vec_to_py1d(py, res.temperature))?;
        Ok(d)
    }

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> PyResult<StreamingMemoryEstimate> {
        self.inner
            .estimate_memory_bytes(chunk_levels)
            .map(StreamingMemoryEstimate::from_rs)
            .map_err(error_to_py)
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
