//! Thin PyO3 wrapper for Rayon-parallel vertical layout pack/unpack and slab stitching.

use std::mem::{align_of, ManuallyDrop};

use fullpos_core::{
    pack_c_contiguous_f32_to_f64, pack_c_contiguous_f64_to_f32, pack_c_contiguous_u32,
    pack_c_contiguous_u64, pack_c_contiguous_u8, pack_strided_f32_to_f64, pack_strided_f64_to_f32,
    pack_strided_u32, pack_strided_u64, pack_strided_u8, stitch_bytes_into,
    unpack_c_contiguous_u32, unpack_c_contiguous_u64, unpack_c_contiguous_u8,
    unpack_strided_2d_u32, unpack_strided_2d_u64, unpack_strided_2d_u8, ColumnLayout,
    SyncConstBytePtr, SyncMutBytePtr, PAR_WORK_THRESHOLD,
};
use numpy::npyffi::NPY_ARRAY_WRITEABLE;
use numpy::{dtype, PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::detach_scoped;
use crate::ffi::{
    all_bool_bytes_canonical, check_numpy_shape_bytes, into_c_pyarray2, into_pyarray_dyn,
    normalize_axis,
};

const STITCH_PAR_BYTES: usize = 262_144;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DTypeKind {
    F32,
    F64,
    I32,
    Bool,
    U8,
    U32,
}

impl DTypeKind {
    fn from_descr(py: Python<'_>, dt: &Bound<'_, PyArrayDescr>, ctx: &str) -> PyResult<Self> {
        if dt.is_equiv_to(&dtype::<f32>(py)) {
            Ok(Self::F32)
        } else if dt.is_equiv_to(&dtype::<f64>(py)) {
            Ok(Self::F64)
        } else if dt.is_equiv_to(&dtype::<i32>(py)) {
            Ok(Self::I32)
        } else if dt.is_equiv_to(&dtype::<bool>(py)) {
            Ok(Self::Bool)
        } else if dt.is_equiv_to(&dtype::<u8>(py)) {
            Ok(Self::U8)
        } else if dt.is_equiv_to(&dtype::<u32>(py)) {
            Ok(Self::U32)
        } else {
            Err(PyValueError::new_err(format!(
                "unsupported dtype {dt:?} for {ctx}"
            )))
        }
    }

    fn check_numpy_shape_bytes(self, shape: &[usize]) -> PyResult<()> {
        match self {
            Self::F32 => check_numpy_shape_bytes::<f32>(shape),
            Self::F64 => check_numpy_shape_bytes::<f64>(shape),
            Self::I32 => check_numpy_shape_bytes::<i32>(shape),
            Self::Bool => check_numpy_shape_bytes::<bool>(shape),
            Self::U8 => check_numpy_shape_bytes::<u8>(shape),
            Self::U32 => check_numpy_shape_bytes::<u32>(shape),
        }
    }
}

#[inline]
fn checked_dim_product(dims: &[usize], label: &str) -> PyResult<usize> {
    dims.iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| PyValueError::new_err(format!("{label} product overflows usize")))
}

fn parse_layout(s: &str) -> PyResult<ColumnLayout> {
    match s {
        "lev_col" => Ok(ColumnLayout::LevCol),
        "col_lev" => Ok(ColumnLayout::ColLev),
        _ => Err(PyValueError::new_err(format!(
            "unsupported column layout {s:?}; expected 'lev_col' or 'col_lev'"
        ))),
    }
}

#[inline]
fn untyped_data_ptr(arr: &Bound<'_, PyUntypedArray>) -> PyResult<*const u8> {
    if arr.shape().contains(&0) {
        return Ok(std::ptr::null());
    }
    // SAFETY: `arr` is a valid non-empty `PyUntypedArray` bound to `py`; reading `fields.data` is valid.
    let p = unsafe { (*arr.as_array_ptr()).fields.data.cast::<u8>() };
    if p.is_null() {
        return Err(PyValueError::new_err("array data buffer pointer is null"));
    }
    Ok(p)
}

#[inline]
fn run_maybe_detached<R: Send>(
    py: Python<'_>,
    work_items: usize,
    threshold: usize,
    f: impl FnOnce() -> R + Send,
) -> R {
    if work_items >= threshold {
        detach_scoped(py, f)
    } else {
        f()
    }
}

/// # Safety
/// `S` and `D` must have identical size and alignment, and `v` must contain valid `D` bit patterns.
#[inline]
unsafe fn recast_vec<S, D>(v: Vec<S>) -> Vec<D> {
    let mut md = ManuallyDrop::new(v);
    // SAFETY: Caller guarantees `S` and `D` have identical size/alignment and valid bit patterns.
    unsafe { Vec::from_raw_parts(md.as_mut_ptr().cast::<D>(), md.len(), md.capacity()) }
}

fn vec_u32_to_py2<'py>(
    py: Python<'py>,
    v: Vec<u32>,
    kind: DTypeKind,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    match kind {
        DTypeKind::F32 => {
            // SAFETY: `u32` and `f32` are both 4-byte, 4-byte-aligned types and `v` holds `f32` bits.
            let casted = unsafe { recast_vec::<u32, f32>(v) };
            into_c_pyarray2(py, casted, rows, cols)
        }
        DTypeKind::I32 => {
            // SAFETY: `u32` and `i32` are both 4-byte, 4-byte-aligned types and `v` holds `i32` bits.
            let casted = unsafe { recast_vec::<u32, i32>(v) };
            into_c_pyarray2(py, casted, rows, cols)
        }
        DTypeKind::U32 => into_c_pyarray2(py, v, rows, cols),
        _ => unreachable!(),
    }
}

#[inline]
fn sanitize_bool_vec(mut v: Vec<u8>) -> Vec<bool> {
    for b in &mut v {
        *b = u8::from(*b != 0);
    }
    // SAFETY: `u8` and `bool` have size/align 1 and every byte was normalized to `0` or `1`.
    unsafe { recast_vec::<u8, bool>(v) }
}

fn vec_u8_to_py2<'py>(
    py: Python<'py>,
    v: Vec<u8>,
    kind: DTypeKind,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    match kind {
        DTypeKind::Bool => into_c_pyarray2(py, sanitize_bool_vec(v), rows, cols),
        DTypeKind::U8 => into_c_pyarray2(py, v, rows, cols),
        _ => unreachable!(),
    }
}

fn vec_u32_to_pydyn<'py>(
    py: Python<'py>,
    v: Vec<u32>,
    kind: DTypeKind,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    match kind {
        DTypeKind::F32 => {
            // SAFETY: `u32` and `f32` are both 4-byte, 4-byte-aligned types and `v` holds `f32` bits.
            let casted = unsafe { recast_vec::<u32, f32>(v) };
            into_pyarray_dyn(py, casted, shape)
        }
        DTypeKind::I32 => {
            // SAFETY: `u32` and `i32` are both 4-byte, 4-byte-aligned types and `v` holds `i32` bits.
            let casted = unsafe { recast_vec::<u32, i32>(v) };
            into_pyarray_dyn(py, casted, shape)
        }
        DTypeKind::U32 => into_pyarray_dyn(py, v, shape),
        _ => unreachable!(),
    }
}

fn vec_u8_to_pydyn<'py>(
    py: Python<'py>,
    v: Vec<u8>,
    kind: DTypeKind,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    match kind {
        DTypeKind::Bool => into_pyarray_dyn(py, sanitize_bool_vec(v), shape),
        DTypeKind::U8 => into_pyarray_dyn(py, v, shape),
        _ => unreachable!(),
    }
}

type PackContigFn<S, D> = fn(&[S], usize, usize, usize, ColumnLayout) -> Vec<D>;
type PackStridedFn<D> =
    unsafe fn(SyncConstBytePtr, &[usize], &[isize], usize, ColumnLayout) -> Vec<D>;
type UnpackContigFn<T> = fn(&[T], usize, usize, usize, ColumnLayout) -> Vec<T>;
type UnpackStridedFn<T> = unsafe fn(
    SyncConstBytePtr,
    usize,
    usize,
    isize,
    isize,
    usize,
    usize,
    usize,
    ColumnLayout,
) -> Vec<T>;

#[allow(clippy::too_many_arguments)]
fn pack_with_kernels<'py, S: Copy + Sync, D: Copy + Send>(
    py: Python<'py>,
    arr: &Bound<'py, PyUntypedArray>,
    v_axis: usize,
    nlev: usize,
    n_outer: usize,
    n_inner: usize,
    layout: ColumnLayout,
    pack_contig: PackContigFn<S, D>,
    pack_strided_fn: PackStridedFn<D>,
) -> PyResult<Vec<D>> {
    let nelem = arr.len();
    let data_ptr = untyped_data_ptr(arr)?;
    let is_c_aligned = arr.is_c_contiguous() && (data_ptr as usize) % align_of::<S>() == 0;
    if is_c_aligned {
        let src_slice: &[S] = if nelem == 0 {
            &[]
        } else {
            // SAFETY: `arr` is non-empty, C-contiguous, aligned for `S`, and pinned for `py`.
            unsafe { std::slice::from_raw_parts(data_ptr.cast::<S>(), nelem) }
        };
        Ok(run_maybe_detached(py, nelem, PAR_WORK_THRESHOLD, || {
            pack_contig(src_slice, n_outer, nlev, n_inner, layout)
        }))
    } else {
        let shape = arr.shape().to_vec();
        let strides = arr.strides().to_vec();
        let src_p = SyncConstBytePtr(data_ptr);
        Ok(run_maybe_detached(py, nelem, PAR_WORK_THRESHOLD, || {
            // SAFETY: `src_p` points into the pinned NumPy array described by `shape` and `strides`.
            unsafe { pack_strided_fn(src_p, &shape, &strides, v_axis, layout) }
        }))
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_with_kernels<'py, T: Copy + Send + Sync>(
    py: Python<'py>,
    arr_2d: &Bound<'py, PyUntypedArray>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    layout: ColumnLayout,
    unpack_contig: UnpackContigFn<T>,
    unpack_strided_fn: UnpackStridedFn<T>,
) -> PyResult<Vec<T>> {
    let nelem = arr_2d.len();
    let data_ptr = untyped_data_ptr(arr_2d)?;
    let is_c_aligned = arr_2d.is_c_contiguous() && (data_ptr as usize) % align_of::<T>() == 0;
    if is_c_aligned {
        let src_slice: &[T] = if nelem == 0 {
            &[]
        } else {
            // SAFETY: `arr_2d` is non-empty, C-contiguous, aligned for `T`, and pinned for `py`.
            unsafe { std::slice::from_raw_parts(data_ptr.cast::<T>(), nelem) }
        };
        Ok(run_maybe_detached(py, nelem, PAR_WORK_THRESHOLD, || {
            unpack_contig(src_slice, n_outer, nlev, n_inner, layout)
        }))
    } else {
        let shape_2d = arr_2d.shape();
        let strides = arr_2d.strides();
        let (rows, cols, s0, s1) = (shape_2d[0], shape_2d[1], strides[0], strides[1]);
        let src_p = SyncConstBytePtr(data_ptr);
        Ok(run_maybe_detached(py, nelem, PAR_WORK_THRESHOLD, || {
            // SAFETY: `src_p` points into the pinned 2D NumPy array with strides `(s0, s1)`.
            unsafe { unpack_strided_fn(src_p, rows, cols, s0, s1, n_outer, nlev, n_inner, layout) }
        }))
    }
}

/// Pack an N-D NumPy array along `v_axis` into C-contiguous 2D `(nlev, ncol)` (`"lev_col"`)
/// or `(ncol, nlev)` (`"col_lev"`), returning a read-only zero-copy view when already aligned.
#[pyfunction]
#[pyo3(signature = (arr, v_axis, target_dtype=None, layout="lev_col"))]
fn pack_vertical_to_2d<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyUntypedArray>,
    v_axis: isize,
    target_dtype: Option<&Bound<'py, PyAny>>,
    layout: &str,
) -> PyResult<Py<PyAny>> {
    let ndim = arr.ndim();
    let ax = normalize_axis(v_axis, ndim, "pack_vertical_to_2d")?;
    let col_layout = parse_layout(layout)?;

    let src_dt = arr.dtype();
    let dst_dt: Bound<'py, PyArrayDescr> = match target_dtype {
        None => src_dt.clone(),
        Some(obj) => {
            if let Ok(dt) = obj.cast::<PyArrayDescr>() {
                dt.clone()
            } else {
                let np = py.import("numpy")?;
                np.call_method1("dtype", (obj,))?
                    .cast_into::<PyArrayDescr>()?
            }
        }
    };

    let src_kind = DTypeKind::from_descr(py, &src_dt, "pack_vertical_to_2d")?;
    let dst_kind = DTypeKind::from_descr(py, &dst_dt, "pack_vertical_to_2d")?;
    let same_kind = src_kind == dst_kind;
    if !same_kind
        && !matches!(
            (src_kind, dst_kind),
            (DTypeKind::F64, DTypeKind::F32) | (DTypeKind::F32, DTypeKind::F64)
        )
    {
        return Err(PyValueError::new_err(format!(
            "unsupported dtype conversion {src_dt:?} -> {dst_dt:?} for pack_vertical_to_2d"
        )));
    }

    let shape = arr.shape();
    let nlev = shape[ax];
    let n_outer = checked_dim_product(&shape[..ax], "n_outer")?;
    let n_inner = checked_dim_product(&shape[ax + 1..], "n_inner")?;
    let ncol = n_outer
        .checked_mul(n_inner)
        .ok_or_else(|| PyValueError::new_err("ncol overflows usize"))?;
    let (rows, cols) = match col_layout {
        ColumnLayout::LevCol => (nlev, ncol),
        ColumnLayout::ColLev => (ncol, nlev),
    };
    dst_kind.check_numpy_shape_bytes(&[rows, cols])?;

    if same_kind && arr.is_c_contiguous() {
        let is_zero_copy = match col_layout {
            ColumnLayout::LevCol => ax == 0,
            ColumnLayout::ColLev => ax == ndim - 1,
        };
        if is_zero_copy && (src_kind != DTypeKind::Bool || all_bool_bytes_canonical(arr)) {
            let view = arr.call_method1("reshape", ((rows, cols),))?;
            view.call_method1("setflags", (false,))?;
            return Ok(view.unbind());
        }
    }

    if nlev == 0 || ncol == 0 {
        let empty = match dst_kind {
            DTypeKind::F32 => into_c_pyarray2(py, Vec::<f32>::new(), rows, cols)?,
            DTypeKind::F64 => into_c_pyarray2(py, Vec::<f64>::new(), rows, cols)?,
            DTypeKind::I32 => into_c_pyarray2(py, Vec::<i32>::new(), rows, cols)?,
            DTypeKind::Bool => into_c_pyarray2(py, Vec::<bool>::new(), rows, cols)?,
            DTypeKind::U8 => into_c_pyarray2(py, Vec::<u8>::new(), rows, cols)?,
            DTypeKind::U32 => into_c_pyarray2(py, Vec::<u32>::new(), rows, cols)?,
        };
        return Ok(empty.unbind());
    }

    let res = match (src_kind, dst_kind) {
        (DTypeKind::F32 | DTypeKind::I32 | DTypeKind::U32, k) if same_kind => {
            let v = pack_with_kernels::<u32, u32>(
                py,
                arr,
                ax,
                nlev,
                n_outer,
                n_inner,
                col_layout,
                pack_c_contiguous_u32,
                pack_strided_u32,
            )?;
            vec_u32_to_py2(py, v, k, rows, cols)?
        }
        (DTypeKind::Bool | DTypeKind::U8, k) if same_kind => {
            let v = pack_with_kernels::<u8, u8>(
                py,
                arr,
                ax,
                nlev,
                n_outer,
                n_inner,
                col_layout,
                pack_c_contiguous_u8,
                pack_strided_u8,
            )?;
            vec_u8_to_py2(py, v, k, rows, cols)?
        }
        (DTypeKind::F64, DTypeKind::F64) => {
            let v = pack_with_kernels::<u64, u64>(
                py,
                arr,
                ax,
                nlev,
                n_outer,
                n_inner,
                col_layout,
                pack_c_contiguous_u64,
                pack_strided_u64,
            )?;
            // SAFETY: `u64` and `f64` are both 8-byte, 8-byte-aligned types and `v` holds `f64` bits.
            let casted = unsafe { recast_vec::<u64, f64>(v) };
            into_c_pyarray2(py, casted, rows, cols)?
        }
        (DTypeKind::F64, DTypeKind::F32) => {
            let v = pack_with_kernels::<f64, f32>(
                py,
                arr,
                ax,
                nlev,
                n_outer,
                n_inner,
                col_layout,
                pack_c_contiguous_f64_to_f32,
                pack_strided_f64_to_f32,
            )?;
            into_c_pyarray2(py, v, rows, cols)?
        }
        (DTypeKind::F32, DTypeKind::F64) => {
            let v = pack_with_kernels::<f32, f64>(
                py,
                arr,
                ax,
                nlev,
                n_outer,
                n_inner,
                col_layout,
                pack_c_contiguous_f32_to_f64,
                pack_strided_f32_to_f64,
            )?;
            into_c_pyarray2(py, v, rows, cols)?
        }
        _ => unreachable!(),
    };
    Ok(res.unbind())
}

/// Unpack a 2D `(nlev, ncol)` (`"lev_col"`) or `(ncol, nlev)` (`"col_lev"`) NumPy array
/// into C-contiguous `(*spatial_before, nlev, *spatial_after)`, returning a zero-copy view
/// when already aligned.
#[pyfunction]
#[pyo3(signature = (arr_2d, spatial_shape, v_axis, layout="lev_col"))]
fn unpack_2d_to_vertical<'py>(
    py: Python<'py>,
    arr_2d: &Bound<'py, PyUntypedArray>,
    spatial_shape: Vec<usize>,
    v_axis: isize,
    layout: &str,
) -> PyResult<Py<PyAny>> {
    if arr_2d.ndim() != 2 {
        return Err(PyValueError::new_err(format!(
            "unpack_2d_to_vertical expects a 2D array, got {}D",
            arr_2d.ndim()
        )));
    }
    let col_layout = parse_layout(layout)?;
    let out_ndim = spatial_shape.len() + 1;
    let ax = normalize_axis(v_axis, out_ndim, "unpack_2d_to_vertical")?;
    let kind = DTypeKind::from_descr(py, &arr_2d.dtype(), "unpack_2d_to_vertical")?;

    let shape_2d = arr_2d.shape();
    let (nlev, ncol) = match col_layout {
        ColumnLayout::LevCol => (shape_2d[0], shape_2d[1]),
        ColumnLayout::ColLev => (shape_2d[1], shape_2d[0]),
    };
    let expected_ncol = checked_dim_product(&spatial_shape, "spatial_shape")?;
    if ncol != expected_ncol {
        return Err(PyValueError::new_err(format!(
            "ncol mismatch: 2D array has {ncol} columns, spatial_shape {spatial_shape:?} has {expected_ncol}"
        )));
    }

    let mut out_shape = Vec::with_capacity(out_ndim);
    out_shape.extend_from_slice(&spatial_shape[..ax]);
    out_shape.push(nlev);
    out_shape.extend_from_slice(&spatial_shape[ax..]);
    kind.check_numpy_shape_bytes(&out_shape)?;

    if arr_2d.is_c_contiguous() {
        let is_zero_copy = match col_layout {
            ColumnLayout::LevCol => ax == 0,
            ColumnLayout::ColLev => ax == spatial_shape.len(),
        };
        if is_zero_copy && (kind != DTypeKind::Bool || all_bool_bytes_canonical(arr_2d)) {
            let shape_tup = PyTuple::new(py, &out_shape)?;
            return Ok(arr_2d.call_method1("reshape", (shape_tup,))?.unbind());
        }
    }

    let n_outer = checked_dim_product(&spatial_shape[..ax], "n_outer")?;
    let n_inner = checked_dim_product(&spatial_shape[ax..], "n_inner")?;

    let res = match kind {
        DTypeKind::F32 | DTypeKind::I32 | DTypeKind::U32 => {
            let v = unpack_with_kernels::<u32>(
                py,
                arr_2d,
                n_outer,
                nlev,
                n_inner,
                col_layout,
                unpack_c_contiguous_u32,
                unpack_strided_2d_u32,
            )?;
            vec_u32_to_pydyn(py, v, kind, &out_shape)?
        }
        DTypeKind::Bool | DTypeKind::U8 => {
            let v = unpack_with_kernels::<u8>(
                py,
                arr_2d,
                n_outer,
                nlev,
                n_inner,
                col_layout,
                unpack_c_contiguous_u8,
                unpack_strided_2d_u8,
            )?;
            vec_u8_to_pydyn(py, v, kind, &out_shape)?
        }
        DTypeKind::F64 => {
            let v = unpack_with_kernels::<u64>(
                py,
                arr_2d,
                n_outer,
                nlev,
                n_inner,
                col_layout,
                unpack_c_contiguous_u64,
                unpack_strided_2d_u64,
            )?;
            // SAFETY: `u64` and `f64` are both 8-byte, 8-byte-aligned types and `v` holds `f64` bits.
            let casted = unsafe { recast_vec::<u64, f64>(v) };
            into_pyarray_dyn(py, casted, &out_shape)?
        }
    };
    Ok(res.unbind())
}

/// Copy a C-contiguous `src` slab into `dst` at `starts` using Rayon parallel byte chunks.
#[pyfunction]
fn stitch_slab_into<'py>(
    py: Python<'py>,
    dst: &Bound<'py, PyUntypedArray>,
    src: &Bound<'py, PyUntypedArray>,
    starts: Vec<usize>,
) -> PyResult<()> {
    if dst.dtype().has_object() || src.dtype().has_object() {
        return Err(PyValueError::new_err(
            "stitch_slab_into does not support object dtypes",
        ));
    }
    if !dst.is_c_contiguous() || !src.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "stitch_slab_into requires C-contiguous dst and src arrays",
        ));
    }
    // SAFETY: `dst` is a valid `PyUntypedArray` bound to `py`; reading `fields.flags` is valid.
    let writeable = unsafe { ((*dst.as_array_ptr()).fields.flags & NPY_ARRAY_WRITEABLE) != 0 };
    if !writeable {
        return Err(PyValueError::new_err("dst array is not writeable"));
    }
    if !dst.dtype().is_equiv_to(&src.dtype()) {
        return Err(PyValueError::new_err("dst and src dtypes must match"));
    }
    let dst_shape = dst.shape().to_vec();
    let src_shape = src.shape().to_vec();
    let ndim = dst_shape.len();
    if src_shape.len() != ndim || starts.len() != ndim {
        return Err(PyValueError::new_err(
            "dst, src, and starts must have matching ndim",
        ));
    }
    for d in 0..ndim {
        let end = starts[d]
            .checked_add(src_shape[d])
            .ok_or_else(|| PyValueError::new_err("slab bounds overflow usize"))?;
        if end > dst_shape[d] {
            return Err(PyValueError::new_err(format!(
                "slab bounds out of range along axis {d}: start {} + len {} > {}",
                starts[d], src_shape[d], dst_shape[d]
            )));
        }
    }
    let src_nelem = src.len();
    if src_nelem == 0 {
        return Ok(());
    }
    let itemsize = dst.dtype().itemsize();
    let total_bytes = src_nelem
        .checked_mul(itemsize)
        .ok_or_else(|| PyValueError::new_err("slab byte length overflow"))?;

    // SAFETY: `dst` is a valid non-empty `PyUntypedArray` bound to `py`; reading `fields.data` is valid.
    let dst_ptr = unsafe { (*dst.as_array_ptr()).fields.data.cast::<u8>() };
    // SAFETY: `src` is a valid non-empty `PyUntypedArray` bound to `py`; reading `fields.data` is valid.
    let src_ptr = unsafe { (*src.as_array_ptr()).fields.data.cast::<u8>() };
    if dst_ptr.is_null() || src_ptr.is_null() {
        return Err(PyValueError::new_err("array data buffer pointer is null"));
    }

    // Reject overlapping buffers between dst target bounding span and src.
    let dst_addr = dst_ptr as usize;
    let src_addr = src_ptr as usize;
    let src_end = src_addr.saturating_add(total_bytes);
    let (dst_span_start, dst_span_end) = if ndim == 0 {
        (dst_addr, dst_addr.saturating_add(itemsize))
    } else {
        let mut stride = itemsize;
        let mut min_off = 0usize;
        let mut max_off = 0usize;
        for d in (0..ndim).rev() {
            min_off += starts[d] * stride;
            max_off += (starts[d] + src_shape[d] - 1) * stride;
            stride *= dst_shape[d];
        }
        (
            dst_addr.saturating_add(min_off),
            dst_addr.saturating_add(max_off).saturating_add(itemsize),
        )
    };
    if src_addr < dst_span_end && dst_span_start < src_end {
        return Err(PyValueError::new_err(
            "stitch_slab_into does not support overlapping dst and src buffers",
        ));
    }

    let d_p = SyncMutBytePtr(dst_ptr);
    let s_p = SyncConstBytePtr(src_ptr);
    run_maybe_detached(py, total_bytes, STITCH_PAR_BYTES, || {
        // SAFETY: Both `dst` and `src` are C-contiguous, non-overlapping, bounds-checked, and `dst` is writeable.
        unsafe {
            stitch_bytes_into(d_p, s_p, &dst_shape, &src_shape, &starts, itemsize);
        }
    });
    Ok(())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pack_vertical_to_2d, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_2d_to_vertical, m)?)?;
    m.add_function(wrap_pyfunction!(stitch_slab_into, m)?)?;
    Ok(())
}
