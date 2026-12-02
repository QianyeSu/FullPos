//! PyO3 bindings for the 5 spectral `_ectrans` functions plus `gaussian_latitudes_ecmwf`.
//!
//! Owned by the Phase 2 `spectral` worker. Signatures, shapes, validation, and semantics
//! match `legacy/src/_ectrans.c` and `src/fullpos/spectral.py` 1:1 while supporting both
//! `float32` and `float64` zero-copy input borrowing, direct output streaming, and GIL
//! release via `py.detach(...)`.

use fullpos_core::{nspec2_for_truncation, FullposError, FullposFloat, GaussianGridSpec};
use fullpos_spectral::{
    global_spectral_cache, global_stretched_filter_cache, FilterKind, StretchedFilterMatrix,
};
use numpy::{
    dtype, Element, IntoPyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayDyn,
    PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error_to_py;

/// Validate and convert a signed Python truncation argument to `usize`.
fn parse_trunc(trunc: i64) -> PyResult<usize> {
    if trunc < 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "trunc must be non-negative".to_string(),
        )));
    }
    usize::try_from(trunc).map_err(|_| {
        error_to_py(FullposError::InvalidArgument(format!(
            "trunc {trunc} overflows usize"
        )))
    })
}

/// Return `true` when `obj` is a NumPy array whose element dtype is `float32`.
fn is_f32_ndarray<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> bool {
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        return arr.dtype().is_equiv_to(&dtype::<f32>(py));
    }
    false
}

/// Borrow a C-contiguous slice from a `PyArrayDyn<T>`.
///
/// Explicitly checks `arr.is_c_contiguous()` because `rust-numpy`'s `as_slice()`
/// succeeds for Fortran-contiguous 2D arrays as well, which would otherwise silently
/// read a transposed memory layout.
fn borrow_c_slice<'a, T: Element>(
    arr: &Bound<'_, PyArrayDyn<T>>,
    ro: &'a PyReadonlyArrayDyn<'_, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    ro.as_slice()
        .map_err(|e| PyValueError::new_err(format!("{name} must be C-contiguous: {e}")))
}

/// Extract a 1D positive integer `pl` / `nloen` array as a validated [`GaussianGridSpec`].
fn extract_grid_spec<'py>(
    py: Python<'py>,
    pl_obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<GaussianGridSpec> {
    // Fast zero-copy paths for contiguous 1D int32 / int64 NumPy arrays.
    if let Ok(arr32) = pl_obj.cast::<PyArray1<i32>>() {
        if arr32.is_c_contiguous() {
            let ro = arr32.readonly();
            let slice = ro
                .as_slice()
                .map_err(|e| PyValueError::new_err(format!("{name} must be contiguous: {e}")))?;
            return GaussianGridSpec::from_nloen_i32(slice).map_err(error_to_py);
        }
    }
    if let Ok(arr64) = pl_obj.cast::<PyArray1<i64>>() {
        if arr64.is_c_contiguous() {
            let ro = arr64.readonly();
            let slice = ro
                .as_slice()
                .map_err(|e| PyValueError::new_err(format!("{name} must be contiguous: {e}")))?;
            let mut nloen = Vec::with_capacity(slice.len());
            for (j, &v) in slice.iter().enumerate() {
                if v <= 0 {
                    return Err(error_to_py(FullposError::InvalidGrid(format!(
                        "{name}[{j}] must be positive, got {v}"
                    ))));
                }
                nloen.push(v as usize);
            }
            return GaussianGridSpec::from_nloen(nloen).map_err(error_to_py);
        }
    }

    // Fallback via numpy.ascontiguousarray(pl_obj, dtype=np.int64) matching PyArray_FROM_OTF.
    let np = py.import("numpy")?;
    let int64_dtype = np.getattr("int64")?;
    let coerced = np.call_method1("ascontiguousarray", (pl_obj, int64_dtype))?;
    let arr = coerced.cast::<PyArrayDyn<i64>>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be convertible to a 1D integer array"))
    })?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(format!("{name} must be a 1D array")));
    }
    let ro = arr.readonly();
    let slice = borrow_c_slice(arr, &ro, name)?;
    let mut nloen = Vec::with_capacity(slice.len());
    for (j, &v) in slice.iter().enumerate() {
        if v <= 0 {
            return Err(error_to_py(FullposError::InvalidGrid(format!(
                "{name}[{j}] must be positive, got {v}"
            ))));
        }
        nloen.push(v as usize);
    }
    GaussianGridSpec::from_nloen(nloen).map_err(error_to_py)
}

/// Borrow (zero-copy when already C-contiguous with matching dtype) or coerce a 1D/2D array of `T`.
///
/// Returns `(contiguous_array, ndim, nfld, row_len)`.
fn extract_1d_or_2d<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    err_msg: &str,
) -> PyResult<(Bound<'py, PyArrayDyn<T>>, usize, usize, usize)> {
    // Reject invalid-rank NumPy arrays early before allocating a contiguous copy.
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        let ndim = untyped.ndim();
        if ndim != 1 && ndim != 2 {
            return Err(PyValueError::new_err(err_msg.to_string()));
        }
    }

    let arr: Bound<'py, PyArrayDyn<T>> = if let Ok(existing) = obj.cast::<PyArrayDyn<T>>() {
        if existing.is_c_contiguous() {
            existing.clone()
        } else {
            let np = py.import("numpy")?;
            let dt = np.getattr(dtype_name)?;
            let coerced = np.call_method1("ascontiguousarray", (obj, dt))?;
            coerced
                .cast::<PyArrayDyn<T>>()
                .map_err(|_| PyValueError::new_err(err_msg.to_string()))?
                .clone()
        }
    } else {
        let np = py.import("numpy")?;
        let dt = np.getattr(dtype_name)?;
        let coerced = np.call_method1("ascontiguousarray", (obj, dt))?;
        coerced
            .cast::<PyArrayDyn<T>>()
            .map_err(|_| PyValueError::new_err(err_msg.to_string()))?
            .clone()
    };

    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{err_msg} (array must be C-contiguous)")));
    }

    let (ndim, nfld, cols) = {
        let shape = arr.shape();
        match shape.len() {
            1 => (1, 1, shape[0]),
            2 => (2, shape[0], shape[1]),
            _ => return Err(PyValueError::new_err(err_msg.to_string())),
        }
    };
    Ok((arr, ndim, nfld, cols))
}

/// Allocate a 1D or 2D C-contiguous output NumPy array and run `f(&mut [T])` with the GIL released.
fn run_into_1d_or_2d<'py, T, F>(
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
    if ndim == 1 {
        let out = PyArray1::<T>::zeros(py, [out_cols], false);
        if !out.is_c_contiguous() {
            return Err(PyValueError::new_err("output buffer must be C-contiguous"));
        }
        {
            let mut rw = out.readwrite();
            let slice = rw
                .as_slice_mut()
                .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
            py.detach(|| op(slice)).map_err(error_to_py)?;
        }
        Ok(out.into_any())
    } else {
        let out = PyArray2::<T>::zeros(py, [nfld, out_cols], false);
        if !out.is_c_contiguous() {
            return Err(PyValueError::new_err("output buffer must be C-contiguous"));
        }
        {
            let mut rw = out.readwrite();
            let slice = rw
                .as_slice_mut()
                .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
            py.detach(|| op(slice)).map_err(error_to_py)?;
        }
        Ok(out.into_any())
    }
}

fn fit_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) = extract_1d_or_2d::<T>(
        py,
        values,
        dtype_name,
        "values must be 1D or 2D; pl must be a 1D array",
    )?;
    if input_points != grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {input_points} points per field, grid expects {}",
            grid.npoints
        )));
    }
    let plan = py
        .detach(|| global_spectral_cache().get_or_build(grid, trunc))
        .map_err(error_to_py)?;
    let nspec2 = plan.geometry.nspec2;
    let ro = arr.readonly();
    let in_slice = borrow_c_slice(&arr, &ro, "values")?;

    run_into_1d_or_2d::<T, _>(py, ndim, nfld, nspec2, |out_slice| {
        plan.fit_into(in_slice, nfld, out_slice)
    })
}

/// Transform global Gaussian scalar field(s) to ECMWF `ecTrans` spectral coefficients.
#[pyfunction]
#[pyo3(signature = (values, pl, trunc))]
fn fit<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    if is_f32_ndarray(py, values) {
        fit_typed::<f32>(py, values, grid, trunc, "float32")
    } else {
        fit_typed::<f64>(py, values, grid, trunc, "float64")
    }
}

fn synthesis_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_coeffs) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        dtype_name,
        "coefficients must be 1D or 2D with shape (nfield, nspec2); pl must be a 1D array",
    )?;
    let plan = py
        .detach(|| global_spectral_cache().get_or_build(grid, trunc))
        .map_err(error_to_py)?;
    let nspec2 = plan.geometry.nspec2;
    if input_coeffs != nspec2 {
        return Err(PyValueError::new_err(format!(
            "coefficients has {input_coeffs} values per field, truncation T{trunc} expects {nspec2}"
        )));
    }
    let npoints = plan.geometry.grid.npoints;
    let ro = arr.readonly();
    let in_slice = borrow_c_slice(&arr, &ro, "coefficients")?;

    run_into_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
        plan.synthesis_into(in_slice, nfld, out_slice)
    })
}

/// Transform ECMWF `ecTrans` spectral coefficients to global Gaussian scalar field(s).
#[pyfunction]
#[pyo3(signature = (coefficients, pl, trunc))]
fn synthesis<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    if is_f32_ndarray(py, coefficients) {
        synthesis_typed::<f32>(py, coefficients, grid, trunc, "float32")
    } else {
        synthesis_typed::<f64>(py, coefficients, grid, trunc, "float64")
    }
}

fn regrid_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_grid: GaussianGridSpec,
    dst_grid: GaussianGridSpec,
    trunc: usize,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) = extract_1d_or_2d::<T>(
        py,
        values,
        dtype_name,
        "values must be 1D or 2D; source_pl and target_pl must be 1D arrays",
    )?;
    if input_points != src_grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {input_points} points per field, source grid expects {}",
            src_grid.npoints
        )));
    }
    let (src_plan, dst_plan) = py
        .detach(|| {
            let cache = global_spectral_cache();
            let s = cache.get_or_build(src_grid, trunc)?;
            let d = cache.get_or_build(dst_grid, trunc)?;
            Ok((s, d))
        })
        .map_err(error_to_py)?;
    let dst_npoints = dst_plan.geometry.grid.npoints;
    let ro = arr.readonly();
    let in_slice = borrow_c_slice(&arr, &ro, "values")?;

    run_into_1d_or_2d::<T, _>(py, ndim, nfld, dst_npoints, |out_slice| {
        src_plan.regrid_into(&dst_plan, in_slice, nfld, out_slice)
    })
}

/// Regrid global Gaussian scalar field(s) between Gaussian grids via spectral coefficients.
#[pyfunction]
#[pyo3(signature = (values, source_pl, target_pl, trunc))]
fn regrid<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_pl: &Bound<'py, PyAny>,
    target_pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = parse_trunc(trunc)?;
    let src_grid = extract_grid_spec(py, source_pl, "source_pl")?;
    let dst_grid = extract_grid_spec(py, target_pl, "target_pl")?;
    if is_f32_ndarray(py, values) {
        regrid_typed::<f32>(py, values, src_grid, dst_grid, trunc, "float32")
    } else {
        regrid_typed::<f64>(py, values, src_grid, dst_grid, trunc, "float64")
    }
}

fn vordiv_synthesis_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (vor_arr, vor_ndim, nvordiv, vor_coeffs) = extract_1d_or_2d::<T>(
        py,
        vorticity,
        dtype_name,
        "vorticity/divergence must be 1D or 2D arrays; pl must be a 1D array",
    )?;
    let (div_arr, div_ndim, div_nfld, div_coeffs) = extract_1d_or_2d::<T>(
        py,
        divergence,
        dtype_name,
        "vorticity/divergence must be 1D or 2D arrays; pl must be a 1D array",
    )?;
    if vor_ndim != div_ndim || nvordiv != div_nfld || vor_coeffs != div_coeffs {
        return Err(PyValueError::new_err(
            "divergence must have the same shape as vorticity",
        ));
    }
    if nvordiv == 0 {
        return Err(PyValueError::new_err(
            "at least one vorticity/divergence field is required",
        ));
    }

    let plan = py
        .detach(|| global_spectral_cache().get_or_build(grid, trunc))
        .map_err(error_to_py)?;
    let nspec2 = plan.geometry.nspec2;
    if vor_coeffs != nspec2 {
        return Err(PyValueError::new_err(format!(
            "vorticity/divergence have {vor_coeffs} values per field, truncation T{trunc} expects {nspec2}"
        )));
    }
    let npoints = plan.geometry.grid.npoints;

    let vor_ro = vor_arr.readonly();
    let div_ro = div_arr.readonly();
    let vor_slice = borrow_c_slice(&vor_arr, &vor_ro, "vorticity")?;
    let div_slice = borrow_c_slice(&div_arr, &div_ro, "divergence")?;

    // Matches legacy _ectrans.c: ALWAYS returns 2D array of shape (2 * nvordiv, npoints).
    let out = PyArray2::<T>::zeros(py, [2 * nvordiv, npoints], false);
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err("output buffer must be C-contiguous"));
    }
    {
        let mut out_rw = out.readwrite();
        let out_slice = out_rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("output buffer error: {e}")))?;
        py.detach(|| plan.vordiv_synthesis_into(vor_slice, div_slice, nvordiv, out_slice))
            .map_err(error_to_py)?;
    }
    Ok(out.into_any())
}

/// Transform spectral `(vorticity, divergence)` coefficients to `(u, v)` grid-point wind,
/// stacked with shape `(2 * nvordiv, npoints)`.
#[pyfunction]
#[pyo3(signature = (vorticity, divergence, pl, trunc))]
fn vordiv_synthesis<'py>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    if is_f32_ndarray(py, vorticity) && is_f32_ndarray(py, divergence) {
        vordiv_synthesis_typed::<f32>(py, vorticity, divergence, grid, trunc, "float32")
    } else {
        vordiv_synthesis_typed::<f64>(py, vorticity, divergence, grid, trunc, "float64")
    }
}

fn vector_scalar_diagnostics_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    scalars: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    dtype_name: &str,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)> {
    let (u_arr, u_ndim, nvordiv, input_points) = extract_1d_or_2d::<T>(
        py,
        u,
        dtype_name,
        "u/v/scalars must be 1D or 2D arrays; pl must be a 1D array",
    )?;
    let (v_arr, v_ndim, v_nfld, v_points) = extract_1d_or_2d::<T>(
        py,
        v,
        dtype_name,
        "u/v/scalars must be 1D or 2D arrays; pl must be a 1D array",
    )?;
    if u_ndim != v_ndim || nvordiv != v_nfld || input_points != v_points {
        return Err(PyValueError::new_err("v must have the same shape as u"));
    }
    let (sc_arr, _sc_ndim, nscalar, scalar_points) = extract_1d_or_2d::<T>(
        py,
        scalars,
        dtype_name,
        "u/v/scalars must be 1D or 2D arrays; pl must be a 1D array",
    )?;
    if nvordiv == 0 || nscalar == 0 {
        return Err(PyValueError::new_err(
            "at least one vector and one scalar field are required",
        ));
    }
    if scalar_points != input_points {
        return Err(PyValueError::new_err(
            "scalars must have the same point count as u/v",
        ));
    }
    if input_points != grid.npoints {
        return Err(PyValueError::new_err(format!(
            "u/v/scalars have {input_points} points per field, grid expects {}",
            grid.npoints
        )));
    }

    let plan = py
        .detach(|| global_spectral_cache().get_or_build(grid, trunc))
        .map_err(error_to_py)?;
    let npoints = plan.geometry.grid.npoints;

    let u_ro = u_arr.readonly();
    let v_ro = v_arr.readonly();
    let sc_ro = sc_arr.readonly();
    let u_slice = borrow_c_slice(&u_arr, &u_ro, "u")?;
    let v_slice = borrow_c_slice(&v_arr, &v_ro, "v")?;
    let sc_slice = borrow_c_slice(&sc_arr, &sc_ro, "scalars")?;

    // Matches legacy _ectrans.c: ALWAYS returns 4-tuple of 2D arrays.
    let vort_out = PyArray2::<T>::zeros(py, [nvordiv, npoints], false);
    let div_out = PyArray2::<T>::zeros(py, [nvordiv, npoints], false);
    let ns_out = PyArray2::<T>::zeros(py, [nscalar, npoints], false);
    let ew_out = PyArray2::<T>::zeros(py, [nscalar, npoints], false);
    if !vort_out.is_c_contiguous()
        || !div_out.is_c_contiguous()
        || !ns_out.is_c_contiguous()
        || !ew_out.is_c_contiguous()
    {
        return Err(PyValueError::new_err("output buffers must be C-contiguous"));
    }

    {
        let mut vort_rw = vort_out.readwrite();
        let mut div_rw = div_out.readwrite();
        let mut ns_rw = ns_out.readwrite();
        let mut ew_rw = ew_out.readwrite();
        let vort_s = vort_rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("vort output error: {e}")))?;
        let div_s = div_rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("div output error: {e}")))?;
        let ns_s = ns_rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("scalar_ns output error: {e}")))?;
        let ew_s = ew_rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("scalar_ew output error: {e}")))?;

        py.detach(|| {
            plan.vector_scalar_diagnostics_into(
                u_slice, v_slice, sc_slice, nvordiv, nscalar, vort_s, div_s, ns_s, ew_s,
            )
        })
        .map_err(error_to_py)?;
    }

    Ok((
        vort_out.into_any(),
        div_out.into_any(),
        ns_out.into_any(),
        ew_out.into_any(),
    ))
}

/// Diagnose grid-point `(vorticity, divergence, scalar_ns, scalar_ew)` from `(u, v, scalars)`.
#[pyfunction]
#[pyo3(signature = (u, v, scalars, pl, trunc))]
fn vector_scalar_diagnostics<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    scalars: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)> {
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    if is_f32_ndarray(py, u) && is_f32_ndarray(py, v) && is_f32_ndarray(py, scalars) {
        vector_scalar_diagnostics_typed::<f32>(py, u, v, scalars, grid, trunc, "float32")
    } else {
        vector_scalar_diagnostics_typed::<f64>(py, u, v, scalars, grid, trunc, "float64")
    }
}

/// Return ECMWF `SUGAW` Gaussian latitudes in degrees (north-to-south) for `nlat` rings.
#[pyfunction]
#[pyo3(signature = (nlat))]
fn gaussian_latitudes_ecmwf<'py>(
    py: Python<'py>,
    nlat: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let lats = py
        .detach(|| fullpos_spectral::gaussian_latitudes_ecmwf(nlat))
        .map_err(error_to_py)?;
    Ok(lats.into_pyarray(py))
}

/// Validate an optional signed integer cutoff/truncation argument into `Option<usize>`.
fn parse_opt_nonneg(val: Option<i64>, name: &str) -> PyResult<Option<usize>> {
    match val {
        None => Ok(None),
        Some(v) if v < 0 => Err(PyValueError::new_err(format!("{name} must be non-negative"))),
        Some(v) => usize::try_from(v)
            .map(Some)
            .map_err(|_| PyValueError::new_err(format!("{name} {v} overflows usize"))),
    }
}

/// Extract a 1D C-contiguous `f64` array for `profile` or `packed_matrix`.
fn extract_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (arr, ndim, _nfld, _cols) = extract_1d_or_2d::<f64>(
        py,
        obj,
        "float64",
        &format!("{name} must be a 1D float64 array"),
    )?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!("{name} must be a 1D array")));
    }
    Ok(arr)
}

/// Parse Python filter-specification arguments into a validated [`FilterKind`].
#[allow(clippy::too_many_arguments)]
fn parse_filter_kind<'py>(
    py: Python<'py>,
    nsmax: usize,
    profile: Option<&Bound<'py, PyAny>>,
    filter_kind: &str,
    cutoff: Option<i64>,
    selectivity: f64,
    low_pass_exponent: f64,
    gaussian_exponent: f64,
) -> PyResult<FilterKind> {
    if let Some(p_obj) = profile {
        let p_arr = extract_1d_f64(py, p_obj, "profile")?;
        let p_ro = p_arr.readonly();
        let p_slice = borrow_c_slice(&p_arr, &p_ro, "profile")?;
        return Ok(FilterKind::Custom(p_slice.to_vec()));
    }
    let norm = filter_kind.trim().to_ascii_lowercase().replace('-', "_");
    let cutoff_u = parse_opt_nonneg(cutoff, "cutoff")?;
    match norm.as_str() {
        "gaussian" | "gauss" | "classic" => Ok(FilterKind::Gaussian {
            cutoff: cutoff_u,
            exponent: gaussian_exponent,
        }),
        "low_pass" | "lowpass" | "thx" => {
            let c = cutoff_u.ok_or_else(|| {
                PyValueError::new_err("cutoff is required for low_pass spectral filters")
            })?;
            Ok(FilterKind::LowPass {
                cutoff: c,
                selectivity,
                exponent: low_pass_exponent,
            })
        }
        "truncation" | "trunc" | "cutoff" => Ok(FilterKind::Truncation {
            cutoff: cutoff_u.unwrap_or(nsmax),
        }),
        _ => Err(PyValueError::new_err(format!(
            "filter_kind must be 'gaussian', 'low_pass', or 'truncation', got {filter_kind:?}"
        ))),
    }
}

fn spectral_filter_fused_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    weights: Option<&Bound<'py, PyAny>>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) = extract_1d_or_2d::<T>(
        py,
        values,
        dtype_name,
        "values must be 1D or 2D; pl must be a 1D array",
    )?;
    if input_points != grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {input_points} points per field, grid expects {}",
            grid.npoints
        )));
    }

    let weights_opt = match weights {
        None => None,
        Some(w_obj) => {
            let (w_arr, w_ndim, w_rows, w_cols) = extract_1d_or_2d::<f64>(
                py,
                w_obj,
                "float64",
                "weights must be a 1D (trunc + 1,) or 2D (nfield, trunc + 1) array",
            )?;
            if w_cols != trunc + 1 {
                return Err(PyValueError::new_err(format!(
                    "weights has {w_cols} entries per profile, truncation T{trunc} expects {}",
                    trunc + 1
                )));
            }
            let n_profiles = if w_ndim == 1 { 1 } else { w_rows };
            if n_profiles != 1 && n_profiles != nfld {
                return Err(PyValueError::new_err(format!(
                    "weights has {n_profiles} profiles, expected 1 or nfield ({nfld})"
                )));
            }
            Some((w_arr, n_profiles))
        }
    };

    let plan = py
        .detach(|| global_spectral_cache().get_or_build(grid, trunc))
        .map_err(error_to_py)?;
    let npoints = plan.geometry.grid.npoints;
    let ro = arr.readonly();
    let in_slice = borrow_c_slice(&arr, &ro, "values")?;

    match weights_opt {
        None => run_into_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
            plan.filter_diagonal_into(in_slice, nfld, None, out_slice)
        }),
        Some((w_arr, n_profiles)) => {
            let w_ro = w_arr.readonly();
            let w_slice = borrow_c_slice(&w_arr, &w_ro, "weights")?;
            run_into_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
                plan.filter_diagonal_into(in_slice, nfld, Some((w_slice, n_profiles)), out_slice)
            })
        }
    }
}

/// Fused zero-copy single-pass diagonal spectral filter (`grid -> spectral weights -> grid`)
/// supporting pure truncation (`weights=None`), a shared 1D profile `(trunc + 1,)`, or
/// level-specific 2D profiles `(nfield, trunc + 1)` with bounded Fourier scratch.
#[pyfunction]
#[pyo3(signature = (values, pl, trunc, weights=None))]
fn spectral_filter_fused<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: i64,
    weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    if is_f32_ndarray(py, values) {
        spectral_filter_fused_typed::<f32>(py, values, grid, trunc, weights, "float32")
    } else {
        spectral_filter_fused_typed::<f64>(py, values, grid, trunc, weights, "float64")
    }
}

/// Build (or retrieve from the bounded LRU cache) an OpenIFS `CPFPFILTER` Schmidt-stretched
/// spectral filter matrix (`RSTRET >= 1.0`), returning metadata, `profile`, row-major
/// `packed_matrix`, and `block_offsets`.
#[pyfunction]
#[pyo3(signature = (
    nsmax,
    rstret,
    profile=None,
    *,
    filter_kind="gaussian",
    cutoff=None,
    selectivity=1.0,
    low_pass_exponent=1.0,
    gaussian_exponent=1.0,
    kfpcmax=None,
    max_deviation=None
))]
#[allow(clippy::too_many_arguments)]
fn build_stretched_filter_matrix<'py>(
    py: Python<'py>,
    nsmax: i64,
    rstret: f64,
    profile: Option<&Bound<'py, PyAny>>,
    filter_kind: &str,
    cutoff: Option<i64>,
    selectivity: f64,
    low_pass_exponent: f64,
    gaussian_exponent: f64,
    kfpcmax: Option<i64>,
    max_deviation: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let nsmax = parse_trunc(nsmax)?;
    let kfpcmax_u = parse_opt_nonneg(kfpcmax, "kfpcmax")?;
    let kind = parse_filter_kind(
        py,
        nsmax,
        profile,
        filter_kind,
        cutoff,
        selectivity,
        low_pass_exponent,
        gaussian_exponent,
    )?;

    let (mat, packed, offsets) = py
        .detach(|| {
            let m = global_stretched_filter_cache().get_or_build(
                nsmax,
                rstret,
                &kind,
                kfpcmax_u,
                max_deviation,
            )?;
            let (p, o) = m.packed_blocks();
            Ok((m, p, o))
        })
        .map_err(error_to_py)?;

    let offsets_i64: Vec<i64> = offsets.into_iter().map(|v| v as i64).collect();
    let dict = PyDict::new(py);
    dict.set_item("nsmax", mat.nsmax)?;
    dict.set_item("icmax", mat.icmax)?;
    dict.set_item("ndgl", mat.ndgl)?;
    dict.set_item("rstret", mat.rstret)?;
    dict.set_item("max_deviation", mat.max_deviation)?;
    dict.set_item("profile", mat.profile.clone().into_pyarray(py))?;
    dict.set_item("packed_matrix", packed.into_pyarray(py))?;
    dict.set_item("block_offsets", offsets_i64.into_pyarray(py))?;
    Ok(dict)
}

fn apply_stretched_filter_spectral_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nsmax: usize,
    packed_matrix: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_coeffs) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        dtype_name,
        "coefficients must be 1D or 2D with shape (nfield, nspec2)",
    )?;
    let nspec2 = nspec2_for_truncation(nsmax).map_err(error_to_py)?;
    if input_coeffs != nspec2 {
        return Err(PyValueError::new_err(format!(
            "coefficients has {input_coeffs} values per field, truncation T{nsmax} expects {nspec2}"
        )));
    }
    let packed_arr = extract_1d_f64(py, packed_matrix, "packed_matrix")?;
    let packed_ro = packed_arr.readonly();
    let packed_slice = borrow_c_slice(&packed_arr, &packed_ro, "packed_matrix")?;

    let ro = arr.readonly();
    let in_slice = borrow_c_slice(&arr, &ro, "coefficients")?;

    run_into_1d_or_2d::<T, _>(py, ndim, nfld, nspec2, |out_slice| {
        let mat = StretchedFilterMatrix::from_packed_blocks(nsmax, packed_slice)?;
        mat.apply_spectral_into(in_slice, nfld, out_slice)
    })
}

/// Apply a prebuilt packed stretched filter matrix directly to spectral coefficients (`SPOS`).
#[pyfunction]
#[pyo3(signature = (coefficients, nsmax, packed_matrix))]
fn apply_stretched_filter_spectral<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nsmax: i64,
    packed_matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let nsmax = parse_trunc(nsmax)?;
    if is_f32_ndarray(py, coefficients) {
        apply_stretched_filter_spectral_typed::<f32>(
            py,
            coefficients,
            nsmax,
            packed_matrix,
            "float32",
        )
    } else {
        apply_stretched_filter_spectral_typed::<f64>(
            py,
            coefficients,
            nsmax,
            packed_matrix,
            "float64",
        )
    }
}

fn apply_stretched_filter_grid_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    nsmax: usize,
    packed_matrix: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) = extract_1d_or_2d::<T>(
        py,
        values,
        dtype_name,
        "values must be 1D or 2D; pl must be a 1D array",
    )?;
    if input_points != grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {input_points} points per field, grid expects {}",
            grid.npoints
        )));
    }
    let packed_arr = extract_1d_f64(py, packed_matrix, "packed_matrix")?;
    let packed_ro = packed_arr.readonly();
    let packed_slice = borrow_c_slice(&packed_arr, &packed_ro, "packed_matrix")?;

    let plan = py
        .detach(|| global_spectral_cache().get_or_build(grid, nsmax))
        .map_err(error_to_py)?;
    let npoints = plan.geometry.grid.npoints;
    let ro = arr.readonly();
    let in_slice = borrow_c_slice(&arr, &ro, "values")?;

    run_into_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
        let mat = StretchedFilterMatrix::from_packed_blocks(nsmax, packed_slice)?;
        plan.filter_stretched_into(in_slice, nfld, &mat, out_slice)
    })
}

/// Apply a prebuilt packed stretched filter matrix in a fused single-pass `grid -> F^(m) -> grid`.
#[pyfunction]
#[pyo3(signature = (values, pl, nsmax, packed_matrix))]
fn apply_stretched_filter_grid<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    nsmax: i64,
    packed_matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let nsmax = parse_trunc(nsmax)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    if is_f32_ndarray(py, values) {
        apply_stretched_filter_grid_typed::<f32>(py, values, grid, nsmax, packed_matrix, "float32")
    } else {
        apply_stretched_filter_grid_typed::<f64>(py, values, grid, nsmax, packed_matrix, "float64")
    }
}

#[allow(clippy::too_many_arguments)]
fn stretched_filter_fused_typed<'py, T: Element + FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    nsmax: usize,
    rstret: f64,
    kind: &FilterKind,
    kfpcmax: Option<usize>,
    max_deviation: Option<f64>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) = extract_1d_or_2d::<T>(
        py,
        values,
        dtype_name,
        "values must be 1D or 2D; pl must be a 1D array",
    )?;
    if input_points != grid.npoints {
        return Err(PyValueError::new_err(format!(
            "values has {input_points} points per field, grid expects {}",
            grid.npoints
        )));
    }
    let (plan, mat) = py
        .detach(|| {
            let p = global_spectral_cache().get_or_build(grid, nsmax)?;
            let m = global_stretched_filter_cache().get_or_build(
                nsmax,
                rstret,
                kind,
                kfpcmax,
                max_deviation,
            )?;
            Ok((p, m))
        })
        .map_err(error_to_py)?;
    let npoints = plan.geometry.grid.npoints;
    let ro = arr.readonly();
    let in_slice = borrow_c_slice(&arr, &ro, "values")?;

    run_into_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
        plan.filter_stretched_into(in_slice, nfld, &mat, out_slice)
    })
}

/// Fused single-pass `grid -> Schmidt stretched filter -> grid` using both Rust LRU caches
/// without marshaling `packed_matrix` across Python.
#[pyfunction]
#[pyo3(signature = (
    values,
    pl,
    nsmax,
    rstret,
    profile=None,
    *,
    filter_kind="gaussian",
    cutoff=None,
    selectivity=1.0,
    low_pass_exponent=1.0,
    gaussian_exponent=1.0,
    kfpcmax=None,
    max_deviation=None
))]
#[allow(clippy::too_many_arguments)]
fn stretched_filter_fused<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    nsmax: i64,
    rstret: f64,
    profile: Option<&Bound<'py, PyAny>>,
    filter_kind: &str,
    cutoff: Option<i64>,
    selectivity: f64,
    low_pass_exponent: f64,
    gaussian_exponent: f64,
    kfpcmax: Option<i64>,
    max_deviation: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let nsmax = parse_trunc(nsmax)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    let kfpcmax_u = parse_opt_nonneg(kfpcmax, "kfpcmax")?;
    let kind = parse_filter_kind(
        py,
        nsmax,
        profile,
        filter_kind,
        cutoff,
        selectivity,
        low_pass_exponent,
        gaussian_exponent,
    )?;
    if is_f32_ndarray(py, values) {
        stretched_filter_fused_typed::<f32>(
            py,
            values,
            grid,
            nsmax,
            rstret,
            &kind,
            kfpcmax_u,
            max_deviation,
            "float32",
        )
    } else {
        stretched_filter_fused_typed::<f64>(
            py,
            values,
            grid,
            nsmax,
            rstret,
            &kind,
            kfpcmax_u,
            max_deviation,
            "float64",
        )
    }
}

/// Register all spectral `_ectrans` & `FPFILTER` functions onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(regrid, m)?)?;
    m.add_function(wrap_pyfunction!(vordiv_synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(vector_scalar_diagnostics, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_latitudes_ecmwf, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_filter_fused, m)?)?;
    m.add_function(wrap_pyfunction!(build_stretched_filter_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(apply_stretched_filter_spectral, m)?)?;
    m.add_function(wrap_pyfunction!(apply_stretched_filter_grid, m)?)?;
    m.add_function(wrap_pyfunction!(stretched_filter_fused, m)?)?;
    Ok(())
}
