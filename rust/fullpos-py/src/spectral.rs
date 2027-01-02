//! PyO3 bindings for the 5 spectral `_ectrans` functions plus `gaussian_latitudes_ecmwf`.
//!
//! Signatures, shapes, validation, and semantics match the legacy C extension
//! and `src/fullpos/spectral.py` 1:1 while supporting both `float32` and `float64`
//! zero-copy input borrowing, direct output streaming, and GIL release via `crate::detach_scoped(...)`.

use std::sync::Arc;

use fullpos_core::{
    nspec2_for_truncation, FullposError, GaussianGridSpec, HealpixGridSpec, HealpixOrder,
};
use fullpos_spectral::{
    apply_bandpass_spectral as rs_apply_bandpass_spectral,
    apply_cesaro_spectral as rs_apply_cesaro_spectral,
    cesaro_filter_profile as rs_cesaro_filter_profile, fpuv2kp_spectral as rs_fpuv2kp_spectral,
    global_healpix_spectral_cache, global_lam_spectral_cache, global_spectral_cache,
    global_stretched_filter_cache, is_unit_stretch,
    kinetic_energy_spectrum_spectral as rs_kinetic_energy_spectrum_spectral,
    lam_spectral_norms as rs_lam_spectral_norms, spectral_norms as rs_spectral_norms,
    stretched_map_factor_grid, stretched_map_factor_per_lat, sugaw, FilterKind,
    HealpixSpectralPlan, HelmholtzOutputs, LamFilterKind, LamSpectralGeometry, LamSpectralPlan,
    MapFactor, SpectralPlan, SpectralWorkspace, StretchedFilterMatrix,
    DEFAULT_HEALPIX_FIT_ITERATIONS,
};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};

use crate::ffi::{
    borrow_1d, borrow_1d_or_2d, borrow_2d_or_3d, borrow_mut_c_array, check_disjoint_ranges,
    check_out_shape_1d_or_2d, dispatch_f32_f64, extract_grid_spec, into_pyarray_1d_or_2d,
    is_f32_ndarray, ndarray_is_f32_strict, parse_nonneg_usize as parse_nonneg,
    parse_opt_nonneg_usize as parse_opt_nonneg, resolve_pair_f32_strict, run_into_c_1d_or_2d,
    run_into_c_pair_1d_or_2d, untyped_array_data_ptr, value_err, Buf1D, Buf1Or2D, Buf2Or3D,
    FfiFloat,
};
use crate::{detach_scoped, error_to_py};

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

#[inline(never)]
fn check_grid_points(
    actual: usize,
    expected: usize,
    subject: &str,
    grid_desc: &str,
) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "{subject} has {actual} points per field, {grid_desc} expects {expected}"
        )));
    }
    Ok(())
}

#[inline(never)]
fn check_trunc_nspec2(actual: usize, trunc: usize, subject: &str) -> PyResult<usize> {
    let nspec2 = nspec2_for_truncation(trunc).map_err(error_to_py)?;
    if actual != nspec2 {
        return Err(PyValueError::new_err(format!(
            "{subject} has {actual} values per field, truncation T{trunc} expects {nspec2}"
        )));
    }
    Ok(nspec2)
}

#[inline(never)]
fn check_lam_nspec2(actual: usize, nspec2: usize, subject: &str) -> PyResult<()> {
    if actual != nspec2 {
        return Err(PyValueError::new_err(format!(
            "{subject} length ({actual}) does not match LAM nspec2 ({nspec2})"
        )));
    }
    Ok(())
}

#[inline(never)]
fn checked_out_len(nfld: usize, npoints: usize) -> PyResult<usize> {
    nfld.checked_mul(npoints)
        .ok_or_else(|| PyValueError::new_err("output buffer length overflows usize"))
}

#[inline(never)]
fn get_spectral_plan(
    py: Python<'_>,
    grid: GaussianGridSpec,
    trunc: usize,
) -> PyResult<Arc<SpectralPlan>> {
    detach_scoped(py, || global_spectral_cache().get_or_build(grid, trunc)).map_err(error_to_py)
}

#[inline(never)]
fn get_lam_plan(
    py: Python<'_>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> PyResult<Arc<LamSpectralPlan>> {
    detach_scoped(py, || {
        global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)
    })
    .map_err(error_to_py)
}

#[inline(never)]
fn get_healpix_plan(
    py: Python<'_>,
    spec: HealpixGridSpec,
    trunc: usize,
) -> PyResult<Arc<HealpixSpectralPlan>> {
    detach_scoped(py, || {
        global_healpix_spectral_cache().get_or_build(spec, trunc)
    })
    .map_err(error_to_py)
}

#[inline(never)]
fn parse_healpix_args(nside: usize, trunc: i64, order: &str) -> PyResult<(HealpixGridSpec, usize)> {
    let trunc = parse_trunc(trunc)?;
    let hp_order = HealpixOrder::parse(order).map_err(error_to_py)?;
    let spec = HealpixGridSpec::new(nside, hp_order).map_err(error_to_py)?;
    Ok((spec, trunc))
}

/// Borrow (zero-copy when already C-contiguous with matching dtype) or coerce a 1D/2D array of `T`.
///
/// Returns `(buffer, ndim, nfld, row_len)`.
fn extract_1d_or_2d<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    err_msg: &str,
) -> PyResult<(Buf1Or2D<'py, T>, usize, usize, usize)> {
    let (is_2d, d0, d1, buf) = borrow_1d_or_2d::<T>(py, obj, "array", T::DTYPE_NAME)
        .map_err(|_| value_err(err_msg.to_string()))?;
    let (ndim, nfld, cols) = if is_2d { (2, d0, d1) } else { (1, 1, d0) };
    Ok((buf, ndim, nfld, cols))
}

type Pair1Or2D<'py, T> = (Buf1Or2D<'py, T>, Buf1Or2D<'py, T>, usize, usize, usize);

/// Borrow (zero-copy when already C-contiguous) or coerce a pair of 1D/2D arrays with matching shape.
fn extract_pair_1d_or_2d<'py, T: FfiFloat>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    err_a: &str,
    err_b: &str,
    mismatch_msg: &str,
) -> PyResult<Pair1Or2D<'py, T>> {
    let (a_arr, a_ndim, nfld, a_cols) = extract_1d_or_2d::<T>(py, a, err_a)?;
    let (b_arr, b_ndim, b_nfld, b_cols) = extract_1d_or_2d::<T>(py, b, err_b)?;
    if a_ndim != b_ndim || nfld != b_nfld || a_cols != b_cols {
        return Err(value_err(mismatch_msg.to_string()));
    }
    Ok((a_arr, b_arr, a_ndim, nfld, a_cols))
}

fn fit_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) =
        extract_1d_or_2d::<T>(py, values, "values must be 1D or 2D; pl must be a 1D array")?;
    check_grid_points(input_points, grid.npoints, "values", "grid")?;
    let plan = get_spectral_plan(py, grid, trunc)?;
    let nspec2 = plan.geometry.nspec2;
    let in_slice = arr.as_slice();

    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, nspec2, |out_slice| {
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
    trunc: crate::ffi::StrictI64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        fit_typed,
        (py, values, grid, trunc)
    )
}

fn synthesis_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_coeffs) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "coefficients must be 1D or 2D with shape (nfield, nspec2); pl must be a 1D array",
    )?;
    check_trunc_nspec2(input_coeffs, trunc, "coefficients")?;
    let plan = get_spectral_plan(py, grid, trunc)?;
    let npoints = plan.geometry.grid.npoints;
    let in_slice = arr.as_slice();

    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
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
    trunc: crate::ffi::StrictI64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        synthesis_typed,
        (py, coefficients, grid, trunc)
    )
}

fn synthesis_into_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    out: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_coeffs) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "coefficients must be 1D or 2D with shape (nfield, nspec2); pl must be a 1D array",
    )?;
    check_trunc_nspec2(input_coeffs, trunc, "coefficients")?;
    let expected_out_len = checked_out_len(nfld, grid.npoints)?;
    let out_arr = out.cast::<PyArrayDyn<T>>().map_err(|_| {
        crate::argument_err(format!("out must be a {} NumPy ndarray", T::DTYPE_NAME))
    })?;
    check_out_shape_1d_or_2d(out_arr.shape(), ndim, nfld, grid.npoints, "out")?;
    if !out_arr.is_c_contiguous() {
        return Err(crate::argument_err(
            "out buffer must be C-contiguous".to_string(),
        ));
    }
    let in_slice = arr.as_slice();
    let out_ptr = untyped_array_data_ptr(out_arr.as_untyped())?;
    check_disjoint_ranges(
        in_slice.as_ptr().cast::<u8>(),
        in_slice.len(),
        out_ptr,
        expected_out_len,
        std::mem::size_of::<T>(),
        "out buffer must not overlap coefficients",
    )?;
    let mut out_rw = borrow_mut_c_array::<T>(out, T::DTYPE_NAME, "out", expected_out_len)?;
    let out_slice = out_rw
        .as_slice_mut()
        .map_err(|e| value_err(format!("out buffer error: {e}")))?;
    let plan = get_spectral_plan(py, grid, trunc)?;
    detach_scoped(py, || plan.synthesis_into(in_slice, nfld, out_slice)).map_err(error_to_py)?;
    Ok(out.clone())
}

/// Zero-allocation scalar spectral synthesis directly into a caller-provided C-contiguous `out` buffer.
#[pyfunction]
#[pyo3(signature = (coefficients, pl, trunc, out))]
fn synthesis_into<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    out: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        synthesis_into_typed,
        (py, coefficients, grid, trunc, out)
    )
}

fn regrid_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_grid: GaussianGridSpec,
    dst_grid: GaussianGridSpec,
    trunc: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) = extract_1d_or_2d::<T>(
        py,
        values,
        "values must be 1D or 2D; source_pl and target_pl must be 1D arrays",
    )?;
    check_grid_points(input_points, src_grid.npoints, "values", "source grid")?;
    let (src_plan, dst_plan) = detach_scoped(py, || {
        let cache = global_spectral_cache();
        let s = cache.get_or_build(src_grid, trunc)?;
        let d = cache.get_or_build(dst_grid, trunc)?;
        Ok((s, d))
    })
    .map_err(error_to_py)?;
    let dst_npoints = dst_plan.geometry.grid.npoints;
    let in_slice = arr.as_slice();

    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, dst_npoints, |out_slice| {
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
    trunc: crate::ffi::StrictI64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let src_grid = extract_grid_spec(py, source_pl, "source_pl")?;
    let dst_grid = extract_grid_spec(py, target_pl, "target_pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        regrid_typed,
        (py, values, src_grid, dst_grid, trunc)
    )
}

fn vordiv_synthesis_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let err_msg = "vorticity/divergence must be 1D or 2D arrays; pl must be a 1D array";
    let (vor_arr, div_arr, _vor_ndim, nvordiv, vor_coeffs) = extract_pair_1d_or_2d::<T>(
        py,
        vorticity,
        divergence,
        err_msg,
        err_msg,
        "divergence must have the same shape as vorticity",
    )?;
    if nvordiv == 0 {
        return Err(value_err(
            "at least one vorticity/divergence field is required".to_string(),
        ));
    }
    check_trunc_nspec2(vor_coeffs, trunc, "vorticity/divergence")?;
    let plan = get_spectral_plan(py, grid, trunc)?;
    let npoints = plan.geometry.grid.npoints;
    let vor_slice = vor_arr.as_slice();
    let div_slice = div_arr.as_slice();

    // Matches legacy _ectrans.c: ALWAYS returns 2D array of shape (2 * nvordiv, npoints).
    run_into_c_1d_or_2d::<T, _>(py, 2, 2 * nvordiv, npoints, |out_slice| {
        plan.vordiv_synthesis_into(vor_slice, div_slice, nvordiv, out_slice)
    })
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
    trunc: crate::ffi::StrictI64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    let use_f32 = resolve_pair_f32_strict(py, vorticity, divergence, "vorticity", "divergence")?;
    dispatch_f32_f64!(
        use_f32,
        vordiv_synthesis_typed,
        (py, vorticity, divergence, grid, trunc)
    )
}

fn vordiv_synthesis_into_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    u_out: &Bound<'py, PyAny>,
    v_out: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let err_msg = "vorticity/divergence must be 1D or 2D arrays; pl must be a 1D array";
    let (vor_arr, div_arr, vor_ndim, nvordiv, vor_coeffs) = extract_pair_1d_or_2d::<T>(
        py,
        vorticity,
        divergence,
        err_msg,
        err_msg,
        "divergence must have the same shape as vorticity",
    )?;
    if nvordiv == 0 {
        return Err(value_err(
            "at least one vorticity/divergence field is required".to_string(),
        ));
    }
    check_trunc_nspec2(vor_coeffs, trunc, "vorticity/divergence")?;
    let npoints = grid.npoints;
    let expected_out_len = checked_out_len(nvordiv, npoints)?;
    let elem_bytes = std::mem::size_of::<T>();

    let u_arr = u_out.cast::<PyArrayDyn<T>>().map_err(|_| {
        crate::argument_err(format!("u_out must be a {} NumPy ndarray", T::DTYPE_NAME))
    })?;
    let v_arr = v_out.cast::<PyArrayDyn<T>>().map_err(|_| {
        crate::argument_err(format!("v_out must be a {} NumPy ndarray", T::DTYPE_NAME))
    })?;
    check_out_shape_1d_or_2d(u_arr.shape(), vor_ndim, nvordiv, npoints, "u_out")?;
    check_out_shape_1d_or_2d(v_arr.shape(), vor_ndim, nvordiv, npoints, "v_out")?;
    if !u_arr.is_c_contiguous() {
        return Err(crate::argument_err(
            "u_out buffer must be C-contiguous".to_string(),
        ));
    }
    if !v_arr.is_c_contiguous() {
        return Err(crate::argument_err(
            "v_out buffer must be C-contiguous".to_string(),
        ));
    }

    let vor_slice = vor_arr.as_slice();
    let div_slice = div_arr.as_slice();
    let u_ptr = untyped_array_data_ptr(u_arr.as_untyped())?;
    let v_ptr = untyped_array_data_ptr(v_arr.as_untyped())?;
    for (in_ptr, in_len, out_ptr, msg) in [
        (
            vor_slice.as_ptr().cast::<u8>(),
            vor_slice.len(),
            u_ptr,
            "u_out buffer must not overlap vorticity",
        ),
        (
            vor_slice.as_ptr().cast::<u8>(),
            vor_slice.len(),
            v_ptr,
            "v_out buffer must not overlap vorticity",
        ),
        (
            div_slice.as_ptr().cast::<u8>(),
            div_slice.len(),
            u_ptr,
            "u_out buffer must not overlap divergence",
        ),
        (
            div_slice.as_ptr().cast::<u8>(),
            div_slice.len(),
            v_ptr,
            "v_out buffer must not overlap divergence",
        ),
        (
            u_ptr,
            expected_out_len,
            v_ptr,
            "u_out and v_out buffers must not overlap",
        ),
    ] {
        check_disjoint_ranges(in_ptr, in_len, out_ptr, expected_out_len, elem_bytes, msg)?;
    }

    let mut u_rw = borrow_mut_c_array::<T>(u_out, T::DTYPE_NAME, "u_out", expected_out_len)?;
    let mut v_rw = borrow_mut_c_array::<T>(v_out, T::DTYPE_NAME, "v_out", expected_out_len)?;
    let u_slice = u_rw
        .as_slice_mut()
        .map_err(|e| value_err(format!("u_out buffer error: {e}")))?;
    let v_slice = v_rw
        .as_slice_mut()
        .map_err(|e| value_err(format!("v_out buffer error: {e}")))?;

    let plan = get_spectral_plan(py, grid, trunc)?;

    detach_scoped(py, || {
        let mut ws = SpectralWorkspace::new();
        plan.vordiv_synthesis_into_with_workspace(
            T::as_float_slice(vor_slice),
            T::as_float_slice(div_slice),
            nvordiv,
            T::as_float_slice_mut(u_slice),
            T::as_float_slice_mut(v_slice),
            &mut ws,
        )
    })
    .map_err(error_to_py)?;

    Ok((u_out.clone(), v_out.clone()))
}

fn inv_trans_scalar_wind_into_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    scalars: &Bound<'py, PyAny>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    scalars_out: &Bound<'py, PyAny>,
    u_out: &Bound<'py, PyAny>,
    v_out: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (s_arr, s_ndim, n_scalars, s_coeffs) = extract_1d_or_2d::<T>(
        py,
        scalars,
        "scalars must be 1D or 2D with shape (n_scalars, nspec2)",
    )?;
    check_trunc_nspec2(s_coeffs, trunc, "scalars")?;

    let err_msg = "vorticity/divergence must be 1D or 2D arrays; pl must be a 1D array";
    let (vor_arr, div_arr, w_ndim, n_winds, w_coeffs) = extract_pair_1d_or_2d::<T>(
        py,
        vorticity,
        divergence,
        err_msg,
        err_msg,
        "divergence must have the same shape as vorticity",
    )?;
    check_trunc_nspec2(w_coeffs, trunc, "vorticity/divergence")?;

    let npoints = grid.npoints;
    let s_out_len = checked_out_len(n_scalars, npoints)?;
    let w_out_len = checked_out_len(n_winds, npoints)?;
    let elem_bytes = std::mem::size_of::<T>();

    let s_out_arr = scalars_out.cast::<PyArrayDyn<T>>().map_err(|_| {
        crate::argument_err(format!(
            "scalars_out must be a {} NumPy ndarray",
            T::DTYPE_NAME
        ))
    })?;
    let u_out_arr = u_out.cast::<PyArrayDyn<T>>().map_err(|_| {
        crate::argument_err(format!("u_out must be a {} NumPy ndarray", T::DTYPE_NAME))
    })?;
    let v_out_arr = v_out.cast::<PyArrayDyn<T>>().map_err(|_| {
        crate::argument_err(format!("v_out must be a {} NumPy ndarray", T::DTYPE_NAME))
    })?;
    check_out_shape_1d_or_2d(s_out_arr.shape(), s_ndim, n_scalars, npoints, "scalars_out")?;
    check_out_shape_1d_or_2d(u_out_arr.shape(), w_ndim, n_winds, npoints, "u_out")?;
    check_out_shape_1d_or_2d(v_out_arr.shape(), w_ndim, n_winds, npoints, "v_out")?;
    for (arr, name) in [
        (s_out_arr, "scalars_out"),
        (u_out_arr, "u_out"),
        (v_out_arr, "v_out"),
    ] {
        if !arr.is_c_contiguous() {
            return Err(crate::argument_err(format!(
                "{name} buffer must be C-contiguous"
            )));
        }
    }

    // Verify all output-vs-output and output-vs-input ranges are disjoint BEFORE
    // creating any `&mut` borrow or slice reference.
    let s_in = s_arr.as_slice();
    let vor_in = vor_arr.as_slice();
    let div_in = div_arr.as_slice();
    let s_out_ptr = untyped_array_data_ptr(s_out_arr.as_untyped())?;
    let u_out_ptr = untyped_array_data_ptr(u_out_arr.as_untyped())?;
    let v_out_ptr = untyped_array_data_ptr(v_out_arr.as_untyped())?;
    let outs = [
        ("scalars_out", s_out_ptr, s_out_len),
        ("u_out", u_out_ptr, w_out_len),
        ("v_out", v_out_ptr, w_out_len),
    ];
    let ins = [
        ("scalars", s_in.as_ptr().cast::<u8>(), s_in.len()),
        ("vorticity", vor_in.as_ptr().cast::<u8>(), vor_in.len()),
        ("divergence", div_in.as_ptr().cast::<u8>(), div_in.len()),
    ];
    check_disjoint_ranges(
        outs[0].1,
        outs[0].2,
        outs[1].1,
        outs[1].2,
        elem_bytes,
        "scalars_out and u_out buffers must not overlap",
    )?;
    check_disjoint_ranges(
        outs[0].1,
        outs[0].2,
        outs[2].1,
        outs[2].2,
        elem_bytes,
        "scalars_out and v_out buffers must not overlap",
    )?;
    check_disjoint_ranges(
        outs[1].1,
        outs[1].2,
        outs[2].1,
        outs[2].2,
        elem_bytes,
        "u_out and v_out buffers must not overlap",
    )?;
    for &(o_name, o_ptr, o_len) in &outs {
        for &(i_name, i_ptr, i_len) in &ins {
            check_disjoint_ranges(
                o_ptr,
                o_len,
                i_ptr,
                i_len,
                elem_bytes,
                &format!("{o_name} buffer must not overlap {i_name}"),
            )?;
        }
    }

    let mut s_rw = borrow_mut_c_array::<T>(scalars_out, T::DTYPE_NAME, "scalars_out", s_out_len)?;
    let mut u_rw = borrow_mut_c_array::<T>(u_out, T::DTYPE_NAME, "u_out", w_out_len)?;
    let mut v_rw = borrow_mut_c_array::<T>(v_out, T::DTYPE_NAME, "v_out", w_out_len)?;
    let s_slice = s_rw
        .as_slice_mut()
        .map_err(|e| value_err(format!("scalars_out buffer error: {e}")))?;
    let u_slice = u_rw
        .as_slice_mut()
        .map_err(|e| value_err(format!("u_out buffer error: {e}")))?;
    let v_slice = v_rw
        .as_slice_mut()
        .map_err(|e| value_err(format!("v_out buffer error: {e}")))?;

    let plan = get_spectral_plan(py, grid, trunc)?;
    detach_scoped(py, || {
        plan.inv_trans_scalar_wind_into(
            T::as_float_slice(s_in),
            n_scalars,
            T::as_float_slice(vor_in),
            T::as_float_slice(div_in),
            n_winds,
            T::as_float_slice_mut(s_slice),
            T::as_float_slice_mut(u_slice),
            T::as_float_slice_mut(v_slice),
        )
    })
    .map_err(error_to_py)?;

    Ok((scalars_out.clone(), u_out.clone(), v_out.clone()))
}

/// Fused zero-allocation spectral scalar + `(vorticity, divergence)` -> `(scalars_out, u_out, v_out)`
/// inverse transform writing directly into caller-provided disjoint C-contiguous buffers.
#[pyfunction]
#[pyo3(signature = (scalars, vorticity, divergence, pl, trunc, scalars_out, u_out, v_out))]
#[allow(clippy::too_many_arguments)]
fn inv_trans_scalar_wind_into<'py>(
    py: Python<'py>,
    scalars: &Bound<'py, PyAny>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    scalars_out: &Bound<'py, PyAny>,
    u_out: &Bound<'py, PyAny>,
    v_out: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let trunc = parse_trunc(trunc.0)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    let Some(use_f32) = ndarray_is_f32_strict(py, scalars) else {
        return Err(crate::argument_err(
            "scalars must be a float32 or float64 NumPy ndarray".to_string(),
        ));
    };
    for (arr, name) in [
        (vorticity, "vorticity"),
        (divergence, "divergence"),
        (scalars_out, "scalars_out"),
        (u_out, "u_out"),
        (v_out, "v_out"),
    ] {
        match ndarray_is_f32_strict(py, arr) {
            Some(dt) if dt == use_f32 => {}
            _ => {
                return Err(crate::argument_err(format!(
                    "{name} must share matching dtype with scalars (all float32 or all float64)"
                )));
            }
        }
    }
    dispatch_f32_f64!(
        use_f32,
        inv_trans_scalar_wind_into_typed,
        (
            py,
            scalars,
            vorticity,
            divergence,
            grid,
            trunc,
            scalars_out,
            u_out,
            v_out
        )
    )
}

/// Zero-allocation spectral `(vorticity, divergence)` -> `(u_out, v_out)` wind synthesis
/// writing directly into caller-provided C-contiguous buffers.
#[pyfunction]
#[pyo3(signature = (vorticity, divergence, pl, trunc, u_out, v_out))]
fn vordiv_synthesis_into<'py>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    u_out: &Bound<'py, PyAny>,
    v_out: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    let use_f32 = resolve_pair_f32_strict(py, vorticity, divergence, "vorticity", "divergence")?;
    dispatch_f32_f64!(
        use_f32,
        vordiv_synthesis_into_typed,
        (py, vorticity, divergence, grid, trunc, u_out, v_out)
    )
}

/// Analytically estimate the heap byte footprint of a [`SpectralPlan`] for `(pl, trunc)`
/// (Legendre `sym_blocks`/`asym_blocks` + geometry + quadrature + FFT tables) without
/// building or caching the plan.
#[pyfunction]
#[pyo3(signature = (pl, trunc))]
fn spectral_plan_footprint_bytes(
    py: Python<'_>,
    pl: &Bound<'_, PyAny>,
    trunc: crate::ffi::StrictI64,
) -> PyResult<usize> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    grid.validate_spectral_truncation(trunc)
        .map_err(error_to_py)?;

    let ndgl = grid.nlat;
    let ndgnh = ndgl / 2;
    let nsmax = trunc;
    let nsmaxlin = ndgl.saturating_sub(1);

    let mut nmen_nh = vec![0_usize; ndgnh];
    if nsmax >= nsmaxlin || !grid.is_reduced {
        for (jgl, slot) in nmen_nh.iter_mut().enumerate() {
            *slot = nsmax.min(grid.nloen[jgl].saturating_sub(1) / 2);
        }
    } else if ndgnh > 0 {
        let is_quadratic = nsmax >= (ndgl * 2) / 3 - 1;
        let q_factor = if is_quadratic {
            ((3 * (nsmaxlin - nsmax)) / ndgl) as f64
        } else {
            1.0_f64
        };
        let denom_z = (4 * ndgl + 2) as f64;
        let denom_corr = 8.0_f64 * (ndgl as f64) * (ndgl as f64);
        let eval_row = |jgl: usize| -> usize {
            let z = ((4 * (jgl + 1) - 1) as f64) * core::f64::consts::PI / denom_z;
            let colat = z + 1.0_f64 / (z.tan() * denom_corr);
            let sin_c = colat.sin();
            let r1mu2 = sin_c * sin_c;
            if is_quadratic {
                (((grid.nloen[jgl] - 1) as f64) / (2.0_f64 + q_factor * r1mu2)) as usize
            } else {
                let raw = (((grid.nloen[jgl] - 1) as f64) / (2.0_f64 + r1mu2)) as isize - 1;
                raw.max(0) as usize
            }
        };
        nmen_nh[0] = nsmax.min(eval_row(0));
        for jgl in 1..ndgnh {
            nmen_nh[jgl] = nsmax.min(nmen_nh[jgl - 1].max(eval_row(jgl)));
        }
    }

    let mut freq = vec![0_usize; nsmax + 1];
    for &n in &nmen_nh {
        freq[n.min(nsmax)] += 1;
    }
    let mut active = 0_usize;
    let mut legendre_elems = 0_usize;
    for m in (0..=nsmax).rev() {
        active += freq[m];
        let cols_ext = nsmax - m + 2;
        legendre_elems = legendre_elems.saturating_add(active.saturating_mul(cols_ext));
    }

    let usize_bytes = std::mem::size_of::<usize>();
    let f64_bytes = std::mem::size_of::<f64>();

    let legendre_bytes = legendre_elems
        .saturating_mul(f64_bytes)
        .saturating_add(ndgnh.saturating_mul(f64_bytes))
        .saturating_add((nsmax + 1).saturating_mul(usize_bytes));

    let repsnm_len = (nsmax + 1).saturating_mul(nsmax + 6) / 2;
    let geometry_bytes = (ndgl.saturating_mul(3) + ndgnh + (nsmax + 1).saturating_mul(5))
        .saturating_mul(usize_bytes)
        .saturating_add((ndgl + 2 * (nsmax + 3) + repsnm_len).saturating_mul(f64_bytes));

    let quadrature_bytes = 8_usize.saturating_mul(ndgl).saturating_mul(f64_bytes);

    let mut unique_lengths = grid.nloen;
    unique_lengths.sort_unstable();
    unique_lengths.dedup();
    let unique_sum: usize = unique_lengths.iter().copied().sum();
    let fft_bytes = unique_lengths
        .len()
        .saturating_mul(usize_bytes)
        .saturating_add(ndgl.saturating_mul(32))
        .saturating_add(unique_sum.saturating_mul(32));

    Ok(legendre_bytes
        .saturating_add(geometry_bytes)
        .saturating_add(quadrature_bytes)
        .saturating_add(fft_bytes))
}

fn vector_scalar_diagnostics_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    scalars: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
) -> PyResult<PyQuad<'py>> {
    let err_msg = "u/v/scalars must be 1D or 2D arrays; pl must be a 1D array";
    let (u_arr, v_arr, _u_ndim, nvordiv, input_points) = extract_pair_1d_or_2d::<T>(
        py,
        u,
        v,
        err_msg,
        err_msg,
        "v must have the same shape as u",
    )?;
    let (sc_arr, _sc_ndim, nscalar, scalar_points) = extract_1d_or_2d::<T>(py, scalars, err_msg)?;
    if nvordiv == 0 || nscalar == 0 {
        return Err(value_err(
            "at least one vector and one scalar field are required".to_string(),
        ));
    }
    if scalar_points != input_points {
        return Err(value_err(
            "scalars must have the same point count as u/v".to_string(),
        ));
    }
    check_grid_points(input_points, grid.npoints, "u/v/scalars", "grid")?;

    let plan = get_spectral_plan(py, grid, trunc)?;
    let npoints = plan.geometry.grid.npoints;

    let u_slice = u_arr.as_slice();
    let v_slice = v_arr.as_slice();
    let sc_slice = sc_arr.as_slice();

    // Matches legacy _ectrans.c: ALWAYS returns 4-tuple of 2D arrays.
    let vort_out = alloc_c_dyn_zeros::<T>(py, &[nvordiv, npoints])?;
    let div_out = alloc_c_dyn_zeros::<T>(py, &[nvordiv, npoints])?;
    let ns_out = alloc_c_dyn_zeros::<T>(py, &[nscalar, npoints])?;
    let ew_out = alloc_c_dyn_zeros::<T>(py, &[nscalar, npoints])?;

    {
        let mut vort_rw = vort_out.readwrite();
        let mut div_rw = div_out.readwrite();
        let mut ns_rw = ns_out.readwrite();
        let mut ew_rw = ew_out.readwrite();
        let vort_s = vort_rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("vort output error: {e}")))?;
        let div_s = div_rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("div output error: {e}")))?;
        let ns_s = ns_rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("scalar_ns output error: {e}")))?;
        let ew_s = ew_rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("scalar_ew output error: {e}")))?;

        detach_scoped(py, || {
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
    trunc: crate::ffi::StrictI64,
) -> PyResult<PyQuad<'py>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v) && is_f32_ndarray(py, scalars),
        vector_scalar_diagnostics_typed,
        (py, u, v, scalars, grid, trunc)
    )
}

/// Return ECMWF `SUGAW` Gaussian latitudes in degrees (north-to-south) for `nlat` rings.
#[pyfunction]
#[pyo3(signature = (nlat))]
fn gaussian_latitudes_ecmwf<'py>(
    py: Python<'py>,
    nlat: crate::ffi::StrictUsize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nlat = nlat.0;
    let lats = detach_scoped(py, || fullpos_spectral::gaussian_latitudes_ecmwf(nlat))
        .map_err(error_to_py)?;
    Ok(lats.into_pyarray(py))
}

/// Extract a 1D C-contiguous `f64` array for `profile` or `packed_matrix`.
fn extract_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Buf1D<'py, f64>> {
    borrow_1d::<f64>(py, obj, name, "float64")
}

/// Parse Python filter-specification arguments into a validated [`FilterKind`].
#[allow(clippy::too_many_arguments)]
fn parse_filter_kind<'py>(
    py: Python<'py>,
    nsmax: usize,
    profile: Option<&Bound<'py, PyAny>>,
    filter_kind: &str,
    cutoff: Option<crate::ffi::StrictI64>,
    selectivity: f64,
    low_pass_exponent: f64,
    gaussian_exponent: f64,
) -> PyResult<FilterKind> {
    if let Some(p_obj) = profile {
        let p_arr = extract_1d_f64(py, p_obj, "profile")?;
        let p_slice = p_arr.as_slice();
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

fn spectral_filter_fused_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) =
        extract_1d_or_2d::<T>(py, values, "values must be 1D or 2D; pl must be a 1D array")?;
    check_grid_points(input_points, grid.npoints, "values", "grid")?;

    let weights_opt = match weights {
        None => None,
        Some(w_obj) => {
            let (w_arr, w_ndim, w_rows, w_cols) = extract_1d_or_2d::<f64>(
                py,
                w_obj,
                "weights must be a 1D (trunc + 1,) or 2D (nfield, trunc + 1) array",
            )?;
            if w_cols != trunc + 1 {
                return Err(value_err(format!(
                    "weights has {w_cols} entries per profile, truncation T{trunc} expects {}",
                    trunc + 1
                )));
            }
            let n_profiles = if w_ndim == 1 { 1 } else { w_rows };
            if n_profiles != 1 && n_profiles != nfld {
                return Err(value_err(format!(
                    "weights has {n_profiles} profiles, expected 1 or nfield ({nfld})"
                )));
            }
            Some((w_arr, n_profiles))
        }
    };

    let plan = get_spectral_plan(py, grid, trunc)?;
    let npoints = plan.geometry.grid.npoints;
    let in_slice = arr.as_slice();
    let w_slice = weights_opt
        .as_ref()
        .map(|(w_arr, n_profiles)| (w_arr.as_slice(), *n_profiles));

    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
        plan.filter_diagonal_into(in_slice, nfld, w_slice, out_slice)
    })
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
    trunc: crate::ffi::StrictI64,
    weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        spectral_filter_fused_typed,
        (py, values, grid, trunc, weights)
    )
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
    nsmax: crate::ffi::StrictI64,
    rstret: crate::ffi::StrictF64,
    profile: Option<&Bound<'py, PyAny>>,
    filter_kind: &str,
    cutoff: Option<crate::ffi::StrictI64>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] selectivity: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] low_pass_exponent: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] gaussian_exponent: f64,
    kfpcmax: Option<crate::ffi::StrictI64>,
    max_deviation: Option<crate::ffi::StrictF64>,
) -> PyResult<Bound<'py, PyDict>> {
    let nsmax = nsmax.0;
    let rstret = rstret.0;
    let max_deviation = max_deviation.map(|v| v.0);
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

    let (mat, packed, offsets) = detach_scoped(py, || {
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

fn apply_stretched_filter_spectral_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nsmax: usize,
    packed_matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_coeffs) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "coefficients must be 1D or 2D with shape (nfield, nspec2)",
    )?;
    let nspec2 = check_trunc_nspec2(input_coeffs, nsmax, "coefficients")?;
    let packed_arr = extract_1d_f64(py, packed_matrix, "packed_matrix")?;
    let packed_slice = packed_arr.as_slice();
    let in_slice = arr.as_slice();

    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, nspec2, |out_slice| {
        StretchedFilterMatrix::apply_spectral_packed_into(
            nsmax,
            packed_slice,
            in_slice,
            nfld,
            out_slice,
        )
    })
}

/// Apply a prebuilt packed stretched filter matrix directly to spectral coefficients (`SPOS`).
#[pyfunction]
#[pyo3(signature = (coefficients, nsmax, packed_matrix))]
fn apply_stretched_filter_spectral<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nsmax: crate::ffi::StrictI64,
    packed_matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let nsmax = nsmax.0;
    let nsmax = parse_trunc(nsmax)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        apply_stretched_filter_spectral_typed,
        (py, coefficients, nsmax, packed_matrix)
    )
}

fn apply_stretched_filter_grid_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    nsmax: usize,
    packed_matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) =
        extract_1d_or_2d::<T>(py, values, "values must be 1D or 2D; pl must be a 1D array")?;
    check_grid_points(input_points, grid.npoints, "values", "grid")?;
    let packed_arr = extract_1d_f64(py, packed_matrix, "packed_matrix")?;
    let packed_slice = packed_arr.as_slice();
    let plan = get_spectral_plan(py, grid, nsmax)?;
    let npoints = plan.geometry.grid.npoints;
    let in_slice = arr.as_slice();

    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
        plan.filter_stretched_packed_into(in_slice, nfld, nsmax, packed_slice, out_slice)
    })
}

/// Apply a prebuilt packed stretched filter matrix in a fused single-pass `grid -> F^(m) -> grid`.
#[pyfunction]
#[pyo3(signature = (values, pl, nsmax, packed_matrix))]
fn apply_stretched_filter_grid<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    nsmax: crate::ffi::StrictI64,
    packed_matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let nsmax = nsmax.0;
    let nsmax = parse_trunc(nsmax)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        apply_stretched_filter_grid_typed,
        (py, values, grid, nsmax, packed_matrix)
    )
}

#[allow(clippy::too_many_arguments)]
fn stretched_filter_fused_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    nsmax: usize,
    rstret: f64,
    kind: &FilterKind,
    kfpcmax: Option<usize>,
    max_deviation: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) =
        extract_1d_or_2d::<T>(py, values, "values must be 1D or 2D; pl must be a 1D array")?;
    check_grid_points(input_points, grid.npoints, "values", "grid")?;
    let (plan, mat) = detach_scoped(py, || {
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
    let in_slice = arr.as_slice();

    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, npoints, |out_slice| {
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
    nsmax: crate::ffi::StrictI64,
    rstret: crate::ffi::StrictF64,
    profile: Option<&Bound<'py, PyAny>>,
    filter_kind: &str,
    cutoff: Option<crate::ffi::StrictI64>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] selectivity: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] low_pass_exponent: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] gaussian_exponent: f64,
    kfpcmax: Option<crate::ffi::StrictI64>,
    max_deviation: Option<crate::ffi::StrictF64>,
) -> PyResult<Bound<'py, PyAny>> {
    let nsmax = nsmax.0;
    let rstret = rstret.0;
    let max_deviation = max_deviation.map(|v| v.0);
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
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        stretched_filter_fused_typed,
        (
            py,
            values,
            grid,
            nsmax,
            rstret,
            &kind,
            kfpcmax_u,
            max_deviation
        )
    )
}

/// Owned validated conformal map-factor buffer safe to send across `py.detach`.
enum OwnedMapFactor {
    Uniform,
    PerLat(Vec<f64>),
    PerPoint(Vec<f64>),
}

impl OwnedMapFactor {
    fn as_map_factor(&self) -> MapFactor<'_> {
        match self {
            Self::Uniform => MapFactor::Uniform,
            Self::PerLat(v) => MapFactor::PerLat(v),
            Self::PerPoint(v) => MapFactor::PerPoint(v),
        }
    }
}

/// Resolve optional `gm` (1D/2D map factor array) or `rstret` (`>= 1.0`) into an [`OwnedMapFactor`].
fn resolve_map_factor<'py>(
    py: Python<'py>,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<f64>,
    plan: &SpectralPlan,
) -> PyResult<OwnedMapFactor> {
    if gm.is_some() && rstret.is_some() {
        return Err(value_err(
            "pass at most one of gm or rstret, not both".to_string(),
        ));
    }
    if let Some(gm_obj) = gm {
        let (gm_arr, ndim, rows, cols) = extract_1d_or_2d::<f64>(
            py,
            gm_obj,
            "gm must be a 1D (nlat or npoints) or 2D (nlat, nlon) float64 array",
        )?;
        let grid = &plan.geometry.grid;
        let nlat = grid.nlat;
        let npoints = grid.npoints;
        if ndim == 2 {
            if !grid.is_regular {
                return Err(value_err(format!(
                    "2D gm with shape ({rows}, {cols}) is not valid for a reduced Gaussian grid; expected 1D ({nlat},) or ({npoints},)"
                )));
            }
            let nlon = grid.nloen.first().copied().unwrap_or(0);
            if rows != nlat || cols != nlon {
                return Err(value_err(format!(
                    "2D gm shape ({rows}, {cols}) does not match regular grid shape ({nlat}, {nlon})"
                )));
            }
        }
        let slice = gm_arr.as_slice();
        return match MapFactor::from_slice(slice, nlat, npoints).map_err(error_to_py)? {
            MapFactor::Uniform => Ok(OwnedMapFactor::Uniform),
            MapFactor::PerLat(s) => Ok(OwnedMapFactor::PerLat(s.to_vec())),
            MapFactor::PerPoint(s) => Ok(OwnedMapFactor::PerPoint(s.to_vec())),
        };
    }
    if let Some(c) = rstret {
        let per_lat = stretched_map_factor_per_lat(&plan.quadrature, c).map_err(error_to_py)?;
        if is_unit_stretch(c) {
            return Ok(OwnedMapFactor::Uniform);
        }
        return Ok(OwnedMapFactor::PerLat(per_lat));
    }
    Ok(OwnedMapFactor::Uniform)
}

/// Allocate a C-contiguous `PyArrayDyn<T>` output buffer with the given shape.
fn alloc_c_dyn_zeros<'py, T: Element>(
    py: Python<'py>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    crate::ffi::check_numpy_shape_bytes::<T>(shape)?;
    let arr = PyArrayDyn::<T>::zeros(py, shape, false);
    if !arr.is_c_contiguous() {
        return Err(value_err("output buffer must be C-contiguous".to_string()));
    }
    Ok(arr)
}

/// Allocate a C-contiguous 1D `(cols,)` or 2D `(nfld, cols)` `PyArrayDyn<T>` output buffer.
fn alloc_c_output_dyn<'py, T: Element>(
    py: Python<'py>,
    ndim: usize,
    nfld: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    if ndim == 1 {
        alloc_c_dyn_zeros::<T>(py, &[cols])
    } else {
        alloc_c_dyn_zeros::<T>(py, &[nfld, cols])
    }
}

fn alloc_opt_c_output<'py, T: Element>(
    py: Python<'py>,
    enabled: bool,
    ndim: usize,
    nfld: usize,
    cols: usize,
) -> PyResult<Option<Bound<'py, PyArrayDyn<T>>>> {
    if enabled {
        Ok(Some(alloc_c_output_dyn::<T>(py, ndim, nfld, cols)?))
    } else {
        Ok(None)
    }
}

fn uv_to_vordiv_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<f64>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let err_msg = "u/v must be 1D or 2D arrays; pl must be a 1D array";
    let (u_arr, v_arr, u_ndim, nfld, input_points) = extract_pair_1d_or_2d::<T>(
        py,
        u,
        v,
        err_msg,
        err_msg,
        "v must have the same shape as u",
    )?;
    check_grid_points(input_points, grid.npoints, "u/v", "grid")?;
    let plan = get_spectral_plan(py, grid, trunc)?;
    let map_factor = resolve_map_factor(py, gm, rstret, &plan)?;
    let nspec2 = plan.geometry.nspec2;
    let u_slice = u_arr.as_slice();
    let v_slice = v_arr.as_slice();

    run_into_c_pair_1d_or_2d::<T, _>(py, u_ndim, nfld, nspec2, |vor_s, div_s| {
        plan.uv_to_vordiv_spectral_into(
            u_slice,
            v_slice,
            nfld,
            map_factor.as_map_factor(),
            vor_s,
            div_s,
        )
    })
}

/// Transform grid-point horizontal wind `(u, v)` to spectral `(vorticity, divergence)` via `UVTVD`.
#[pyfunction]
#[pyo3(signature = (u, v, pl, trunc, *, gm=None, rstret=None))]
fn uv_to_vordiv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<crate::ffi::StrictF64>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let trunc = trunc.0;
    let rstret = rstret.map(|v| v.0);
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        uv_to_vordiv_typed,
        (py, u, v, grid, trunc, gm, rstret)
    )
}

fn fpuv2kp_spectral_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    trunc: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let err_msg = "vorticity/divergence must be 1D or 2D spectral arrays";
    let (vor_arr, div_arr, vor_ndim, nfld, vor_cols) = extract_pair_1d_or_2d::<T>(
        py,
        vorticity,
        divergence,
        err_msg,
        err_msg,
        "divergence must have the same shape as vorticity",
    )?;
    let nspec2 = check_trunc_nspec2(vor_cols, trunc, "vorticity/divergence")?;
    let vor_s = vor_arr.as_slice();
    let div_s = div_arr.as_slice();

    let (psi_vec, chi_vec) = detach_scoped(py, || rs_fpuv2kp_spectral(vor_s, div_s, nfld, trunc))
        .map_err(error_to_py)?;
    let psi_out = into_pyarray_1d_or_2d(py, psi_vec, vor_ndim, nfld, nspec2)?;
    let chi_out = into_pyarray_1d_or_2d(py, chi_vec, vor_ndim, nfld, nspec2)?;
    Ok((psi_out, chi_out))
}

/// Convert spectral `(vorticity, divergence)` to spectral `(psi, chi)` via `FPUV2KP` (`* RLAPIN`).
#[pyfunction]
#[pyo3(signature = (vorticity, divergence, trunc))]
fn fpuv2kp_spectral<'py>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, vorticity) && is_f32_ndarray(py, divergence),
        fpuv2kp_spectral_typed,
        (py, vorticity, divergence, trunc)
    )
}

#[allow(clippy::too_many_arguments)]
fn helmholtz_dict_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    want_psi_chi: bool,
    want_winds: bool,
    want_vordiv: bool,
    want_ke: bool,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let err_msg = "u/v must be 1D or 2D arrays; pl must be a 1D array";
    let (u_arr, v_arr, u_ndim, nfld, input_points) = extract_pair_1d_or_2d::<T>(
        py,
        u,
        v,
        err_msg,
        err_msg,
        "v must have the same shape as u",
    )?;
    check_grid_points(input_points, grid.npoints, "u/v", "grid")?;
    let plan = get_spectral_plan(py, grid, trunc)?;
    let map_factor = resolve_map_factor(py, gm, rstret, &plan)?;
    let npoints = plan.geometry.grid.npoints;

    let u_slice = u_arr.as_slice();
    let v_slice = v_arr.as_slice();

    let psi_arr = alloc_opt_c_output::<T>(py, want_psi_chi, u_ndim, nfld, npoints)?;
    let chi_arr = alloc_opt_c_output::<T>(py, want_psi_chi, u_ndim, nfld, npoints)?;
    let u_rot_arr = alloc_opt_c_output::<T>(py, want_winds, u_ndim, nfld, npoints)?;
    let v_rot_arr = alloc_opt_c_output::<T>(py, want_winds, u_ndim, nfld, npoints)?;
    let u_div_arr = alloc_opt_c_output::<T>(py, want_winds, u_ndim, nfld, npoints)?;
    let v_div_arr = alloc_opt_c_output::<T>(py, want_winds, u_ndim, nfld, npoints)?;
    let vo_arr = alloc_opt_c_output::<T>(py, want_vordiv, u_ndim, nfld, npoints)?;
    let div_arr = alloc_opt_c_output::<T>(py, want_vordiv, u_ndim, nfld, npoints)?;
    let ke_arr = alloc_opt_c_output::<T>(py, want_ke, u_ndim, nfld, npoints)?;

    macro_rules! opt_slice {
        ($rw:expr, $name:literal) => {
            $rw.as_mut()
                .map(|rw| rw.as_slice_mut())
                .transpose()
                .map_err(|e| value_err(format!(concat!($name, " output error: {}"), e)))?
        };
    }

    {
        let mut psi_rw = psi_arr.as_ref().map(|a| a.readwrite());
        let mut chi_rw = chi_arr.as_ref().map(|a| a.readwrite());
        let mut u_rot_rw = u_rot_arr.as_ref().map(|a| a.readwrite());
        let mut v_rot_rw = v_rot_arr.as_ref().map(|a| a.readwrite());
        let mut u_div_rw = u_div_arr.as_ref().map(|a| a.readwrite());
        let mut v_div_rw = v_div_arr.as_ref().map(|a| a.readwrite());
        let mut vo_rw = vo_arr.as_ref().map(|a| a.readwrite());
        let mut div_rw = div_arr.as_ref().map(|a| a.readwrite());
        let mut ke_rw = ke_arr.as_ref().map(|a| a.readwrite());

        let outputs = HelmholtzOutputs {
            psi: opt_slice!(psi_rw, "psi"),
            chi: opt_slice!(chi_rw, "chi"),
            u_rot: opt_slice!(u_rot_rw, "u_rot"),
            v_rot: opt_slice!(v_rot_rw, "v_rot"),
            u_div: opt_slice!(u_div_rw, "u_div"),
            v_div: opt_slice!(v_div_rw, "v_div"),
            vo: opt_slice!(vo_rw, "vo"),
            div: opt_slice!(div_rw, "div"),
            ke: opt_slice!(ke_rw, "ke"),
        };

        detach_scoped(py, || {
            plan.helmholtz_decompose_into(
                u_slice,
                v_slice,
                nfld,
                map_factor.as_map_factor(),
                outputs,
            )
        })
        .map_err(error_to_py)?;
    }

    let dict = PyDict::new(py);
    for (name, arr) in [
        ("u_rot", u_rot_arr),
        ("v_rot", v_rot_arr),
        ("u_div", u_div_arr),
        ("v_div", v_div_arr),
        ("psi", psi_arr),
        ("chi", chi_arr),
        ("vo", vo_arr),
        ("div", div_arr),
        ("ke", ke_arr),
    ] {
        if let Some(a) = arr {
            dict.set_item(name, a)?;
        }
    }
    Ok(dict)
}

/// Compute grid-point streamfunction and velocity potential `(psi, chi)` from `(u, v)` in one pass.
#[pyfunction]
#[pyo3(signature = (u, v, pl, trunc, *, gm=None, rstret=None))]
fn streamfunction_velocity_potential<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<crate::ffi::StrictF64>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let trunc = trunc.0;
    let rstret = rstret.map(|v| v.0);
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    let dict = dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        helmholtz_dict_typed,
        (py, u, v, grid, trunc, true, false, false, false, gm, rstret)
    )?;
    let psi = dict
        .get_item("psi")?
        .ok_or_else(|| value_err("missing psi output".to_string()))?;
    let chi = dict
        .get_item("chi")?
        .ok_or_else(|| value_err("missing chi output".to_string()))?;
    Ok((psi, chi))
}

/// Single-pass spectral Helmholtz decomposition returning `u_rot`, `v_rot`, `u_div`, `v_div`,
/// and optionally `psi`, `chi`, `vo`, `div`, `ke`.
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    pl,
    trunc,
    *,
    include_potentials=true,
    include_vordiv=false,
    include_ke=false,
    gm=None,
    rstret=None
))]
#[allow(clippy::too_many_arguments)]
fn helmholtz_decomposition<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    include_potentials: bool,
    include_vordiv: bool,
    include_ke: bool,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<crate::ffi::StrictF64>,
) -> PyResult<Bound<'py, PyDict>> {
    let trunc = trunc.0;
    let rstret = rstret.map(|v| v.0);
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        helmholtz_dict_typed,
        (
            py,
            u,
            v,
            grid,
            trunc,
            include_potentials,
            true,
            include_vordiv,
            include_ke,
            gm,
            rstret
        )
    )
}

/// Grid-point `FPUV2KP` diagnostic bundle converting `(u, v)` to `psi`, `chi`, and optionally
/// `vo`, `div`, `ke` in a single bounded-chunk pass.
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    pl,
    trunc,
    *,
    include_vordiv=true,
    include_ke=true,
    gm=None,
    rstret=None
))]
#[allow(clippy::too_many_arguments)]
fn fpuv2kp_grid<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    include_vordiv: bool,
    include_ke: bool,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<crate::ffi::StrictF64>,
) -> PyResult<Bound<'py, PyDict>> {
    let trunc = trunc.0;
    let rstret = rstret.map(|v| v.0);
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        helmholtz_dict_typed,
        (
            py,
            u,
            v,
            grid,
            trunc,
            true,
            false,
            include_vordiv,
            include_ke,
            gm,
            rstret
        )
    )
}

fn spectral_norms_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    trunc: usize,
    metric: Option<&Bound<'py, PyAny>>,
    zero_below_eps: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "coefficients must be 1D or 2D with shape (nfield, nspec2)",
    )?;
    check_trunc_nspec2(cols, trunc, "coefficients")?;
    let metric_vec = match metric {
        None => None,
        Some(m_obj) => {
            let m_arr = extract_1d_f64(py, m_obj, "metric")?;
            let m_s = m_arr.as_slice();
            Some(m_s.to_vec())
        }
    };

    let slice = arr.as_slice();
    let res = detach_scoped(py, || {
        rs_spectral_norms(slice, nfld, trunc, metric_vec.as_deref(), zero_below_eps)
    })
    .map_err(error_to_py)?;

    let stride = trunc + 1;
    let dict = PyDict::new(py);
    if ndim == 1 {
        dict.set_item("rms", res.rms[0])?;
        dict.set_item("total_energy", res.total_energy[0])?;
        dict.set_item("energy_by_n", res.energy_by_n.into_pyarray(py))?;
        dict.set_item("rms_by_n", res.rms_by_n.into_pyarray(py))?;
        dict.set_item("energy_by_m", res.energy_by_m.into_pyarray(py))?;
    } else {
        let e_n = into_pyarray_1d_or_2d(py, res.energy_by_n, 2, nfld, stride)?;
        let r_n = into_pyarray_1d_or_2d(py, res.rms_by_n, 2, nfld, stride)?;
        let e_m = into_pyarray_1d_or_2d(py, res.energy_by_m, 2, nfld, stride)?;
        dict.set_item("rms", res.rms.into_pyarray(py))?;
        dict.set_item("total_energy", res.total_energy.into_pyarray(py))?;
        dict.set_item("energy_by_n", e_n)?;
        dict.set_item("rms_by_n", r_n)?;
        dict.set_item("energy_by_m", e_m)?;
    }
    Ok(dict)
}

/// Compute exact OpenIFS `SPECNORM` / `FPSPNORMS` total & per-wavenumber spectral norms.
#[pyfunction]
#[pyo3(signature = (coefficients, trunc, *, metric=None, zero_below_eps=false))]
fn spectral_norms<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    metric: Option<&Bound<'py, PyAny>>,
    zero_below_eps: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        spectral_norms_typed,
        (py, coefficients, trunc, metric, zero_below_eps)
    )
}

/// Return computational-sphere Schmidt conformal map factor `M(mu')` expanded across all grid points.
#[pyfunction]
#[pyo3(signature = (pl, rstret))]
fn stretched_map_factor<'py>(
    py: Python<'py>,
    pl: &Bound<'py, PyAny>,
    rstret: crate::ffi::StrictF64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rstret = rstret.0;
    let grid = extract_grid_spec(py, pl, "pl")?;
    let gm = detach_scoped(py, || {
        let quad = sugaw(grid.nlat)?;
        stretched_map_factor_grid(&quad, &grid, rstret)
    })
    .map_err(error_to_py)?;
    Ok(gm.into_pyarray(py))
}

// ---------------------------------------------------------------------------
// ECMWF MIR CesaroSummationFilter, Bandpass & Kinetic Energy Spectrum Bindings
// ---------------------------------------------------------------------------

/// Build an ECMWF MIR `CesaroSummationFilter` 1D profile `(trunc + 1,)` in `float64`.
#[pyfunction]
#[pyo3(signature = (trunc, k=2.0, tmin=1))]
fn cesaro_filter_profile<'py>(
    py: Python<'py>,
    trunc: crate::ffi::StrictI64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] k: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] tmin: i64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let tmin = parse_nonneg(crate::ffi::StrictI64(tmin), "tmin")?;
    let profile =
        detach_scoped(py, || rs_cesaro_filter_profile(trunc, k, tmin)).map_err(error_to_py)?;
    Ok(profile.into_pyarray(py))
}

fn apply_cesaro_spectral_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    trunc: usize,
    k: f64,
    tmin: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "coefficients must be 1D or 2D with shape (nfield, nspec2)",
    )?;
    let nspec2 = check_trunc_nspec2(cols, trunc, "coefficients")?;
    let in_slice = arr.as_slice();
    let out_vec = detach_scoped(py, || {
        rs_apply_cesaro_spectral(in_slice, nfld, trunc, k, tmin)
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(py, out_vec, ndim, nfld, nspec2)
}

/// Apply ECMWF MIR `CesaroSummationFilter` directly to spectral coefficients `(nfld, nspec2)`.
#[pyfunction]
#[pyo3(signature = (coefficients, trunc, k=2.0, tmin=1))]
fn apply_cesaro_spectral<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] k: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] tmin: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let tmin = parse_nonneg(crate::ffi::StrictI64(tmin), "tmin")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        apply_cesaro_spectral_typed,
        (py, coefficients, trunc, k, tmin)
    )
}

fn apply_bandpass_spectral_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    trunc: usize,
    min_m: usize,
    max_m: usize,
    min_n: usize,
    max_n: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "coefficients must be 1D or 2D with shape (nfield, nspec2)",
    )?;
    let nspec2 = check_trunc_nspec2(cols, trunc, "coefficients")?;
    let in_slice = arr.as_slice();
    let out_vec = detach_scoped(py, || {
        rs_apply_bandpass_spectral(in_slice, nfld, trunc, min_m, max_m, min_n, max_n)
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(py, out_vec, ndim, nfld, nspec2)
}

/// Apply ECMWF MIR `Bandpass` (`min_m <= m <= max_m && min_n <= n <= max_n`) directly to
/// spectral coefficients `(nfld, nspec2)`.
#[pyfunction]
#[pyo3(signature = (coefficients, trunc, min_m=0, max_m=None, min_n=0, max_n=None))]
fn apply_bandpass_spectral<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] min_m: i64,
    max_m: Option<crate::ffi::StrictI64>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] min_n: i64,
    max_n: Option<crate::ffi::StrictI64>,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let min_m = parse_nonneg(crate::ffi::StrictI64(min_m), "min_m")?;
    let max_m = parse_opt_nonneg(max_m, "max_m")?.unwrap_or(trunc);
    let min_n = parse_nonneg(crate::ffi::StrictI64(min_n), "min_n")?;
    let max_n = parse_opt_nonneg(max_n, "max_n")?.unwrap_or(trunc);
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        apply_bandpass_spectral_typed,
        (py, coefficients, trunc, min_m, max_m, min_n, max_n)
    )
}

#[allow(clippy::too_many_arguments)]
fn bandpass_filter_fused_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    min_m: usize,
    max_m: usize,
    min_n: usize,
    max_n: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, input_points) =
        extract_1d_or_2d::<T>(py, values, "values must be 1D or 2D; pl must be a 1D array")?;
    check_grid_points(input_points, grid.npoints, "values", "grid")?;
    let plan = get_spectral_plan(py, grid, trunc)?;
    let npoints = plan.geometry.grid.npoints;
    let in_slice = arr.as_slice();
    let out_vec = detach_scoped(py, || {
        plan.filter_bandpass(in_slice, nfld, min_m, max_m, min_n, max_n)
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(py, out_vec, ndim, nfld, npoints)
}

/// Fused single-pass grid-point ECMWF MIR `Bandpass` spectral filter (`grid -> bandpass -> grid`)
/// reusing the cached `SpectralPlan` in one GIL-released Rust pass.
#[pyfunction]
#[pyo3(signature = (values, pl, trunc, min_m=0, max_m=None, min_n=0, max_n=None))]
#[allow(clippy::too_many_arguments)]
fn bandpass_filter_fused<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] min_m: i64,
    max_m: Option<crate::ffi::StrictI64>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i64)] min_n: i64,
    max_n: Option<crate::ffi::StrictI64>,
) -> PyResult<Bound<'py, PyAny>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    let min_m = parse_nonneg(crate::ffi::StrictI64(min_m), "min_m")?;
    let max_m = parse_opt_nonneg(max_m, "max_m")?.unwrap_or(trunc);
    let min_n = parse_nonneg(crate::ffi::StrictI64(min_n), "min_n")?;
    let max_n = parse_opt_nonneg(max_n, "max_n")?.unwrap_or(trunc);
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        bandpass_filter_fused_typed,
        (py, values, grid, trunc, min_m, max_m, min_n, max_n)
    )
}

fn kinetic_energy_spectrum_dict<'py>(
    py: Python<'py>,
    total: Vec<f64>,
    rotational: Vec<f64>,
    divergent: Vec<f64>,
    ndim: usize,
    nfld: usize,
    trunc: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let stride = trunc + 1;
    let wavenumbers: Vec<i64> = (0..=trunc as i64).collect();
    let dict = PyDict::new(py);
    dict.set_item("wavenumber", wavenumbers.into_pyarray(py))?;
    dict.set_item(
        "total",
        into_pyarray_1d_or_2d(py, total, ndim, nfld, stride)?,
    )?;
    dict.set_item(
        "rotational",
        into_pyarray_1d_or_2d(py, rotational, ndim, nfld, stride)?,
    )?;
    dict.set_item(
        "divergent",
        into_pyarray_1d_or_2d(py, divergent, ndim, nfld, stride)?,
    )?;
    Ok(dict)
}

fn kinetic_energy_spectrum_spectral_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    trunc: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let err_msg = "vorticity/divergence must be 1D or 2D spectral arrays";
    let (vor_arr, div_arr, vor_ndim, nfld, vor_cols) = extract_pair_1d_or_2d::<T>(
        py,
        vorticity,
        divergence,
        err_msg,
        err_msg,
        "divergence must have the same shape as vorticity",
    )?;
    check_trunc_nspec2(vor_cols, trunc, "vorticity/divergence")?;
    let vor_s = vor_arr.as_slice();
    let div_s = div_arr.as_slice();
    let (total, rotational, divergent) = detach_scoped(py, || {
        rs_kinetic_energy_spectrum_spectral(vor_s, div_s, nfld, trunc)
    })
    .map_err(error_to_py)?;
    kinetic_energy_spectrum_dict(py, total, rotational, divergent, vor_ndim, nfld, trunc)
}

/// Compute total, rotational, and divergent 2D wavenumber kinetic energy spectra in `float64`
/// from spectral `(vorticity, divergence)`.
#[pyfunction]
#[pyo3(signature = (vorticity, divergence, trunc))]
fn kinetic_energy_spectrum_spectral<'py>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
) -> PyResult<Bound<'py, PyDict>> {
    let trunc = trunc.0;
    let trunc = parse_trunc(trunc)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, vorticity) && is_f32_ndarray(py, divergence),
        kinetic_energy_spectrum_spectral_typed,
        (py, vorticity, divergence, trunc)
    )
}

fn kinetic_energy_spectrum_grid_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    grid: GaussianGridSpec,
    trunc: usize,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let err_msg = "u/v must be 1D or 2D arrays; pl must be a 1D array";
    let (u_arr, v_arr, u_ndim, nfld, input_points) = extract_pair_1d_or_2d::<T>(
        py,
        u,
        v,
        err_msg,
        err_msg,
        "v must have the same shape as u",
    )?;
    check_grid_points(input_points, grid.npoints, "u/v", "grid")?;
    let plan = get_spectral_plan(py, grid, trunc)?;
    let map_factor = resolve_map_factor(py, gm, rstret, &plan)?;
    let u_slice = u_arr.as_slice();
    let v_slice = v_arr.as_slice();
    let (total, rotational, divergent) = detach_scoped(py, || {
        plan.kinetic_energy_spectrum_grid(u_slice, v_slice, nfld, map_factor.as_map_factor())
    })
    .map_err(error_to_py)?;
    kinetic_energy_spectrum_dict(py, total, rotational, divergent, u_ndim, nfld, trunc)
}

/// Fused single-pass grid-point `(u, v) -> kinetic energy spectrum` (`total`, `rotational`,
/// `divergent`, `wavenumber`) without allocating intermediate full-3D spectral arrays.
#[pyfunction]
#[pyo3(signature = (u, v, pl, trunc, *, gm=None, rstret=None))]
fn kinetic_energy_spectrum_grid<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    trunc: crate::ffi::StrictI64,
    gm: Option<&Bound<'py, PyAny>>,
    rstret: Option<crate::ffi::StrictF64>,
) -> PyResult<Bound<'py, PyDict>> {
    let trunc = trunc.0;
    let rstret = rstret.map(|v| v.0);
    let trunc = parse_trunc(trunc)?;
    let grid = extract_grid_spec(py, pl, "pl")?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, u) && is_f32_ndarray(py, v),
        kinetic_energy_spectrum_grid_typed,
        (py, u, v, grid, trunc, gm, rstret)
    )
}

// ---------------------------------------------------------------------------
// Phase 6: Biperiodic 2D LAM (etrans) & HEALPix Spherical Harmonic Bindings
// ---------------------------------------------------------------------------

type LamGridExtract<'py, T> = (Buf2Or3D<'py, T>, usize, usize, usize, usize);
type PyQuad<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

/// Borrow (zero-copy when already C-contiguous with matching dtype) or coerce a 2D/3D
/// grid array `(ny, nx)` or `(nfields, ny, nx)` of `T`.
fn extract_2d_or_3d_lam<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    err_msg: &str,
) -> PyResult<LamGridExtract<'py, T>> {
    let (is_3d, d0, d1, d2, buf) = borrow_2d_or_3d::<T>(py, obj, "array", T::DTYPE_NAME)
        .map_err(|_| value_err(err_msg.to_string()))?;
    let (ndim, nfld, ny, nx) = if is_3d {
        (3, d0, d1, d2)
    } else {
        (2, 1, d0, d1)
    };
    Ok((buf, ndim, nfld, ny, nx))
}

fn alloc_c_2d_or_3d_lam<'py, T: Element>(
    py: Python<'py>,
    ndim: usize,
    nfld: usize,
    ny: usize,
    nx: usize,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    if ndim == 2 {
        alloc_c_dyn_zeros::<T>(py, &[ny, nx])
    } else {
        alloc_c_dyn_zeros::<T>(py, &[nfld, ny, nx])
    }
}

fn run_into_2d_or_3d_lam<'py, T, F>(
    py: Python<'py>,
    ndim: usize,
    nfld: usize,
    ny: usize,
    nx: usize,
    op: F,
) -> PyResult<Bound<'py, PyAny>>
where
    T: FfiFloat,
    F: FnOnce(&mut [T]) -> fullpos_core::Result<()> + Send,
{
    let out = alloc_c_2d_or_3d_lam::<T>(py, ndim, nfld, ny, nx)?;
    {
        let mut rw = out.readwrite();
        let slice = rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("output buffer error: {e}")))?;
        detach_scoped(py, || op(slice)).map_err(error_to_py)?;
    }
    Ok(out.into_any())
}

fn run_into_pair_2d_or_3d_lam<'py, T, F>(
    py: Python<'py>,
    ndim: usize,
    nfld: usize,
    ny: usize,
    nx: usize,
    op: F,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>
where
    T: FfiFloat,
    F: FnOnce(&mut [T], &mut [T]) -> fullpos_core::Result<()> + Send,
{
    let out_a = alloc_c_2d_or_3d_lam::<T>(py, ndim, nfld, ny, nx)?;
    let out_b = alloc_c_2d_or_3d_lam::<T>(py, ndim, nfld, ny, nx)?;
    {
        let mut rw_a = out_a.readwrite();
        let mut rw_b = out_b.readwrite();
        let slice_a = rw_a
            .as_slice_mut()
            .map_err(|e| value_err(format!("output buffer error: {e}")))?;
        let slice_b = rw_b
            .as_slice_mut()
            .map_err(|e| value_err(format!("output buffer error: {e}")))?;
        detach_scoped(py, || op(slice_a, slice_b)).map_err(error_to_py)?;
    }
    Ok((out_a.into_any(), out_b.into_any()))
}

fn parse_lam_filter_kind(
    py: Python<'_>,
    kind: &str,
    cutoff: f64,
    exponent: f64,
    order: f64,
    strength: f64,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<LamFilterKind> {
    if let Some(w_obj) = weights.filter(|o| !o.is_none()) {
        let buf = borrow_1d::<f64>(py, w_obj, "weights", "float64")?;
        return Ok(LamFilterKind::Custom(buf.as_slice().to_vec()));
    }
    match kind.trim().to_ascii_lowercase().as_str() {
        "elliptic" | "truncation" | "elliptic_truncation" => Ok(LamFilterKind::EllipticTruncation),
        "gaussian" | "gauss" => Ok(LamFilterKind::Gaussian { cutoff, exponent }),
        "exponential" | "exp" => Ok(LamFilterKind::Exponential {
            cutoff,
            order,
            strength,
        }),
        other => Err(PyValueError::new_err(format!(
            "unsupported LAM filter kind {other:?}; expected 'elliptic', 'gaussian', 'exponential', or custom weights"
        ))),
    }
}

fn extract_optional_mean_vec(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
    nfields: usize,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    if val.is_instance_of::<PyBool>() {
        return Err(value_err(format!(
            "{name} must be a numeric scalar or 1D float64 array, got bool"
        )));
    }
    if let Ok(arr) = val.cast::<PyUntypedArray>() {
        let kind: String = arr.dtype().getattr("kind")?.extract()?;
        if kind == "b" {
            return Err(value_err(format!(
                "{name} must be a numeric scalar or 1D float64 array, got bool"
            )));
        }
    } else if let Ok(dt) = val.getattr("dtype") {
        if let Ok(kind) = dt.getattr("kind").and_then(|k| k.extract::<String>()) {
            if kind == "b" {
                return Err(value_err(format!(
                    "{name} must be a numeric scalar or 1D float64 array, got bool"
                )));
            }
        }
    } else if val.cast::<PyList>().is_ok() || val.cast::<PyTuple>().is_ok() {
        for item in val.try_iter()? {
            if item?.is_instance_of::<PyBool>() {
                return Err(value_err(format!(
                    "{name} must be a numeric scalar or 1D float64 array, got bool"
                )));
            }
        }
    }
    if let Some(scalar) = crate::ffi::try_extract_scalar_f64(val) {
        return Ok(Some(vec![scalar; nfields]));
    }
    let buf = borrow_1d::<f64>(py, val, name, "float64")?;
    let slice = buf.as_slice();
    if slice.len() != nfields {
        return Err(value_err(format!(
            "{name} length ({}) must match nfields ({nfields})",
            slice.len()
        )));
    }
    Ok(Some(slice.to_vec()))
}

/// Return LAM elliptic spectral geometry metadata (`nspec2`, `n_modes`, `exwn`, `eywn`, wavenumbers).
#[pyfunction]
#[pyo3(signature = (nx, ny, dx, dy, nmsmax, nsmax))]
fn lam_geometry_info<'py>(
    py: Python<'py>,
    nx: crate::ffi::StrictUsize,
    ny: crate::ffi::StrictUsize,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
) -> PyResult<Bound<'py, PyDict>> {
    let nx = nx.0;
    let ny = ny.0;
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    let geom = LamSpectralGeometry::new(nx, ny, dx, dy, nmsmax, nsmax).map_err(error_to_py)?;
    let dict = PyDict::new(py);
    dict.set_item("nx", geom.nx)?;
    dict.set_item("ny", geom.ny)?;
    dict.set_item("dx", geom.dx)?;
    dict.set_item("dy", geom.dy)?;
    dict.set_item("nmsmax", geom.nmsmax)?;
    dict.set_item("nsmax", geom.nsmax)?;
    dict.set_item("exwn", geom.exwn)?;
    dict.set_item("eywn", geom.eywn)?;
    dict.set_item("n_modes", geom.n_modes)?;
    dict.set_item("nspec2", geom.nspec2)?;
    let mode_m: Vec<i64> = geom.mode_m.iter().map(|&v| v as i64).collect();
    let mode_n: Vec<i64> = geom.mode_n.iter().map(|&v| v as i64).collect();
    dict.set_item("mode_m", PyArray1::from_vec(py, mode_m))?;
    dict.set_item("mode_n", PyArray1::from_vec(py, mode_n))?;
    dict.set_item("mode_kx", PyArray1::from_vec(py, geom.mode_kx))?;
    dict.set_item("mode_ky", PyArray1::from_vec(py, geom.mode_ky))?;
    dict.set_item("mode_weight", PyArray1::from_vec(py, geom.mode_weight))?;
    Ok(dict)
}

fn lam_fit_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, ny, nx) = extract_2d_or_3d_lam::<T>(
        py,
        values,
        "lam_fit values must be 2D (ny, nx) or 3D (nfields, ny, nx)",
    )?;
    let plan = get_lam_plan(py, nx, ny, dx, dy, nmsmax, nsmax)?;
    let nspec2 = plan.geometry.nspec2;
    let in_slice = arr.as_slice();
    let out_ndim = if ndim == 2 { 1 } else { 2 };
    run_into_c_1d_or_2d::<T, _>(py, out_ndim, nfld, nspec2, |out_slice| {
        plan.fit_into(in_slice, nfld, out_slice)
    })
}

/// Direct 2D biperiodic LAM spectral transform (`EDIR_TRANS`): `(ny, nx)` or `(nfields, ny, nx)` -> elliptic spectrum.
#[pyfunction]
#[pyo3(signature = (values, dx, dy, nmsmax, nsmax))]
fn lam_fit<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
) -> PyResult<Bound<'py, PyAny>> {
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        lam_fit_typed,
        (py, values, dx, dy, nmsmax, nsmax)
    )
}

#[allow(clippy::too_many_arguments)]
fn lam_synthesis_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "lam_synthesis coefficients must be 1D (nspec2,) or 2D (nfields, nspec2)",
    )?;
    let plan = get_lam_plan(py, nx, ny, dx, dy, nmsmax, nsmax)?;
    check_lam_nspec2(cols, plan.geometry.nspec2, "coefficients")?;
    let in_slice = arr.as_slice();
    let out_ndim = if ndim == 1 { 2 } else { 3 };
    run_into_2d_or_3d_lam::<T, _>(py, out_ndim, nfld, ny, nx, |out_slice| {
        plan.synthesis_into(in_slice, nfld, out_slice)
    })
}

/// Inverse 2D biperiodic LAM spectral transform (`EINV_TRANS`): elliptic spectrum -> `(ny, nx)` or `(nfields, ny, nx)`.
#[pyfunction]
#[pyo3(signature = (coefficients, nx, ny, dx, dy, nmsmax, nsmax))]
#[allow(clippy::too_many_arguments)]
fn lam_synthesis<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nx: crate::ffi::StrictUsize,
    ny: crate::ffi::StrictUsize,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
) -> PyResult<Bound<'py, PyAny>> {
    let nx = nx.0;
    let ny = ny.0;
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        lam_synthesis_typed,
        (py, coefficients, nx, ny, dx, dy, nmsmax, nsmax)
    )
}

fn lam_derivatives_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (arr, ndim, nfld, ny, nx) = extract_2d_or_3d_lam::<T>(
        py,
        values,
        "lam_derivatives values must be 2D (ny, nx) or 3D (nfields, ny, nx)",
    )?;
    let plan = get_lam_plan(py, nx, ny, dx, dy, nmsmax, nsmax)?;
    let in_slice = arr.as_slice();
    run_into_pair_2d_or_3d_lam::<T, _>(py, ndim, nfld, ny, nx, |dx_s, dy_s| {
        plan.derivatives_grid_into(in_slice, nfld, dx_s, dy_s)
    })
}

/// Fused grid-space 2D LAM derivatives `(df/dx, df/dy)` (`ESPNSDE` + E-W).
#[pyfunction]
#[pyo3(signature = (values, dx, dy, nmsmax, nsmax))]
fn lam_derivatives<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        lam_derivatives_typed,
        (py, values, dx, dy, nmsmax, nsmax)
    )
}

#[allow(clippy::too_many_arguments)]
fn lam_derivatives_spectral_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "lam_derivatives_spectral coefficients must be 1D (nspec2,) or 2D (nfields, nspec2)",
    )?;
    let plan = get_lam_plan(py, nx, ny, dx, dy, nmsmax, nsmax)?;
    let nspec2 = plan.geometry.nspec2;
    check_lam_nspec2(cols, nspec2, "coefficients")?;
    let in_slice = arr.as_slice();
    run_into_c_pair_1d_or_2d::<T, _>(py, ndim, nfld, nspec2, |dx_s, dy_s| {
        plan.derivatives_spectral_into(in_slice, nfld, dx_s, dy_s)
    })
}

/// Spectral-space 2D LAM derivatives `(d/dx, d/dy)` via `i k_x`, `i k_y`.
#[pyfunction]
#[pyo3(signature = (coefficients, nx, ny, dx, dy, nmsmax, nsmax))]
#[allow(clippy::too_many_arguments)]
fn lam_derivatives_spectral<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nx: crate::ffi::StrictUsize,
    ny: crate::ffi::StrictUsize,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let nx = nx.0;
    let ny = ny.0;
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        lam_derivatives_spectral_typed,
        (py, coefficients, nx, ny, dx, dy, nmsmax, nsmax)
    )
}

#[allow(clippy::too_many_arguments)]
fn lam_uv_to_vordiv_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u_spec: &Bound<'py, PyAny>,
    v_spec: &Bound<'py, PyAny>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> PyResult<PyQuad<'py>> {
    let (u_arr, v_arr, u_ndim, nfld, u_cols) = extract_pair_1d_or_2d::<T>(
        py,
        u_spec,
        v_spec,
        "lam_uv_to_vordiv u_spec must be 1D (nspec2,) or 2D (nfields, nspec2)",
        "lam_uv_to_vordiv v_spec must be 1D (nspec2,) or 2D (nfields, nspec2)",
        "v_spec must have the same shape as u_spec",
    )?;
    let plan = get_lam_plan(py, nx, ny, dx, dy, nmsmax, nsmax)?;
    let nspec2 = plan.geometry.nspec2;
    check_lam_nspec2(u_cols, nspec2, "u_spec/v_spec")?;
    let u_s = u_arr.as_slice();
    let v_s = v_arr.as_slice();
    let mut mean_u = vec![0.0_f64; nfld];
    let mut mean_v = vec![0.0_f64; nfld];

    let (vor, div) = run_into_c_pair_1d_or_2d::<T, _>(py, u_ndim, nfld, nspec2, |vor_s, div_s| {
        plan.uv_to_vordiv_spectral_into(u_s, v_s, nfld, vor_s, div_s, &mut mean_u, &mut mean_v)
    })?;
    if u_ndim == 1 {
        Ok((
            vor,
            div,
            mean_u[0].into_pyobject(py)?.into_any(),
            mean_v[0].into_pyobject(py)?.into_any(),
        ))
    } else {
        Ok((
            vor,
            div,
            PyArray1::from_vec(py, mean_u).into_any(),
            PyArray1::from_vec(py, mean_v).into_any(),
        ))
    }
}

/// Convert spectral LAM `(u, v)` to `(vorticity, divergence, mean_u, mean_v)` (`EUVTVD`).
#[pyfunction]
#[pyo3(signature = (u_spec, v_spec, nx, ny, dx, dy, nmsmax, nsmax))]
#[allow(clippy::too_many_arguments)]
fn lam_uv_to_vordiv<'py>(
    py: Python<'py>,
    u_spec: &Bound<'py, PyAny>,
    v_spec: &Bound<'py, PyAny>,
    nx: crate::ffi::StrictUsize,
    ny: crate::ffi::StrictUsize,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
) -> PyResult<PyQuad<'py>> {
    let nx = nx.0;
    let ny = ny.0;
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    dispatch_f32_f64!(
        is_f32_ndarray(py, u_spec) && is_f32_ndarray(py, v_spec),
        lam_uv_to_vordiv_typed,
        (py, u_spec, v_spec, nx, ny, dx, dy, nmsmax, nsmax)
    )
}

#[allow(clippy::too_many_arguments)]
fn lam_vordiv_to_uv_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    vor_spec: &Bound<'py, PyAny>,
    div_spec: &Bound<'py, PyAny>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
    mean_u: Option<&Bound<'py, PyAny>>,
    mean_v: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (vor_arr, div_arr, vor_ndim, nfld, vor_cols) = extract_pair_1d_or_2d::<T>(
        py,
        vor_spec,
        div_spec,
        "lam_vordiv_to_uv vor_spec must be 1D (nspec2,) or 2D (nfields, nspec2)",
        "lam_vordiv_to_uv div_spec must be 1D (nspec2,) or 2D (nfields, nspec2)",
        "div_spec must have the same shape as vor_spec",
    )?;
    let mu_vec = extract_optional_mean_vec(py, mean_u, nfld, "mean_u")?;
    let mv_vec = extract_optional_mean_vec(py, mean_v, nfld, "mean_v")?;
    let plan = get_lam_plan(py, nx, ny, dx, dy, nmsmax, nsmax)?;
    let nspec2 = plan.geometry.nspec2;
    check_lam_nspec2(vor_cols, nspec2, "vor_spec/div_spec")?;
    let vor_s = vor_arr.as_slice();
    let div_s = div_arr.as_slice();
    let mu_s = mu_vec.as_deref();
    let mv_s = mv_vec.as_deref();

    run_into_c_pair_1d_or_2d::<T, _>(py, vor_ndim, nfld, nspec2, |u_s, v_s| {
        plan.vordiv_to_uv_spectral_into(vor_s, div_s, nfld, mu_s, mv_s, u_s, v_s)
    })
}

/// Convert spectral LAM `(vorticity, divergence)` + optional `(mean_u, mean_v)` to spectral `(u, v)` (`EVDTUV`).
#[pyfunction]
#[pyo3(signature = (vor_spec, div_spec, nx, ny, dx, dy, nmsmax, nsmax, *, mean_u=None, mean_v=None))]
#[allow(clippy::too_many_arguments)]
fn lam_vordiv_to_uv<'py>(
    py: Python<'py>,
    vor_spec: &Bound<'py, PyAny>,
    div_spec: &Bound<'py, PyAny>,
    nx: crate::ffi::StrictUsize,
    ny: crate::ffi::StrictUsize,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
    mean_u: Option<&Bound<'py, PyAny>>,
    mean_v: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let nx = nx.0;
    let ny = ny.0;
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    dispatch_f32_f64!(
        is_f32_ndarray(py, vor_spec) && is_f32_ndarray(py, div_spec),
        lam_vordiv_to_uv_typed,
        (py, vor_spec, div_spec, nx, ny, dx, dy, nmsmax, nsmax, mean_u, mean_v)
    )
}

fn lam_spectral_filter_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
    filter_kind: &LamFilterKind,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, ny, nx) = extract_2d_or_3d_lam::<T>(
        py,
        values,
        "lam_spectral_filter values must be 2D (ny, nx) or 3D (nfields, ny, nx)",
    )?;
    let plan = get_lam_plan(py, nx, ny, dx, dy, nmsmax, nsmax)?;
    let in_slice = arr.as_slice();
    run_into_2d_or_3d_lam::<T, _>(py, ndim, nfld, ny, nx, |out_slice| {
        plan.filter_grid_into(in_slice, nfld, filter_kind, out_slice)
    })
}

/// Fused grid-space 2D LAM elliptic/Gaussian/exponential/custom spectral filter.
#[pyfunction]
#[pyo3(signature = (values, dx, dy, nmsmax, nsmax, *, kind="elliptic", cutoff=0.7, exponent=1.0, order=4.0, strength=36.0, weights=None))]
#[allow(clippy::too_many_arguments)]
fn lam_spectral_filter<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
    kind: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] cutoff: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] exponent: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] order: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] strength: f64,
    weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    let filter_kind = parse_lam_filter_kind(py, kind, cutoff, exponent, order, strength, weights)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        lam_spectral_filter_typed,
        (py, values, dx, dy, nmsmax, nsmax, &filter_kind)
    )
}

#[allow(clippy::too_many_arguments)]
fn lam_spectral_filter_coeffs_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
    filter_kind: &LamFilterKind,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "lam_spectral_filter_coeffs coefficients must be 1D (nspec2,) or 2D (nfields, nspec2)",
    )?;
    let plan = get_lam_plan(py, nx, ny, dx, dy, nmsmax, nsmax)?;
    let nspec2 = plan.geometry.nspec2;
    check_lam_nspec2(cols, nspec2, "coefficients")?;
    let in_slice = arr.as_slice();
    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, nspec2, |out_slice| {
        plan.filter_spectral_into(in_slice, nfld, filter_kind, out_slice)
    })
}

/// Spectral-space 2D LAM elliptic/Gaussian/exponential/custom filter.
#[pyfunction]
#[pyo3(signature = (coefficients, nx, ny, dx, dy, nmsmax, nsmax, *, kind="elliptic", cutoff=0.7, exponent=1.0, order=4.0, strength=36.0, weights=None))]
#[allow(clippy::too_many_arguments)]
fn lam_spectral_filter_coeffs<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nx: crate::ffi::StrictUsize,
    ny: crate::ffi::StrictUsize,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
    kind: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] cutoff: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] exponent: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] order: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] strength: f64,
    weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let nx = nx.0;
    let ny = ny.0;
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    let filter_kind = parse_lam_filter_kind(py, kind, cutoff, exponent, order, strength, weights)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        lam_spectral_filter_coeffs_typed,
        (
            py,
            coefficients,
            nx,
            ny,
            dx,
            dy,
            nmsmax,
            nsmax,
            &filter_kind
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn lam_spectral_norms_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "lam_spectral_norms coefficients must be 1D (nspec2,) or 2D (nfields, nspec2)",
    )?;
    let geom = LamSpectralGeometry::new(nx, ny, dx, dy, nmsmax, nsmax).map_err(error_to_py)?;
    check_lam_nspec2(cols, geom.nspec2, "coefficients")?;
    let in_slice = arr.as_slice();
    let res =
        detach_scoped(py, || rs_lam_spectral_norms(in_slice, nfld, &geom)).map_err(error_to_py)?;
    let dict = PyDict::new(py);
    if ndim == 1 {
        dict.set_item("rms", res.rms[0])?;
        dict.set_item("total_energy", res.total_energy[0])?;
        dict.set_item("mean", res.mean[0])?;
        dict.set_item("max_amp", res.max_amp[0])?;
    } else {
        dict.set_item("rms", res.rms.into_pyarray(py))?;
        dict.set_item("total_energy", res.total_energy.into_pyarray(py))?;
        dict.set_item("mean", res.mean.into_pyarray(py))?;
        dict.set_item("max_amp", res.max_amp.into_pyarray(py))?;
    }
    Ok(dict)
}

/// Compute exact Parseval L2 RMS, total energy, domain mean, and max mode amplitude for LAM spectra.
#[pyfunction]
#[pyo3(signature = (coefficients, nx, ny, dx, dy, nmsmax, nsmax))]
#[allow(clippy::too_many_arguments)]
fn lam_spectral_norms<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nx: crate::ffi::StrictUsize,
    ny: crate::ffi::StrictUsize,
    dx: crate::ffi::StrictF64,
    dy: crate::ffi::StrictF64,
    nmsmax: crate::ffi::StrictUsize,
    nsmax: crate::ffi::StrictUsize,
) -> PyResult<Bound<'py, PyDict>> {
    let nx = nx.0;
    let ny = ny.0;
    let dx = dx.0;
    let dy = dy.0;
    let nmsmax = nmsmax.0;
    let nsmax = nsmax.0;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        lam_spectral_norms_typed,
        (py, coefficients, nx, ny, dx, dy, nmsmax, nsmax)
    )
}

fn healpix_synthesis_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    spec: HealpixGridSpec,
    trunc: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        coefficients,
        "healpix_synthesis coefficients must be 1D (nspec2,) or 2D (nfields, nspec2)",
    )?;
    check_trunc_nspec2(cols, trunc, "coefficients")?;
    let plan = get_healpix_plan(py, spec, trunc)?;
    let in_slice = arr.as_slice();
    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, spec.npoints, |out_slice| {
        plan.synthesis_into(in_slice, nfld, out_slice)
    })
}

/// Synthesize scalar spherical harmonic coefficients `(nfld, nspec2)` onto a HEALPix grid (`H<N>` / `HN<N>`).
#[pyfunction]
#[pyo3(signature = (coefficients, nside, trunc, *, order="ring"))]
fn healpix_synthesis<'py>(
    py: Python<'py>,
    coefficients: &Bound<'py, PyAny>,
    nside: crate::ffi::StrictUsize,
    trunc: crate::ffi::StrictI64,
    order: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let nside = nside.0;
    let trunc = trunc.0;
    let (spec, trunc) = parse_healpix_args(nside, trunc, order)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, coefficients),
        healpix_synthesis_typed,
        (py, coefficients, spec, trunc)
    )
}

fn healpix_vordiv_synthesis_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    spec: HealpixGridSpec,
    trunc: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (vor_arr, div_arr, _vor_ndim, nvordiv, vor_cols) = extract_pair_1d_or_2d::<T>(
        py,
        vorticity,
        divergence,
        "healpix_vordiv_synthesis vorticity must be 1D (nspec2,) or 2D (nvordiv, nspec2)",
        "healpix_vordiv_synthesis divergence must be 1D (nspec2,) or 2D (nvordiv, nspec2)",
        "divergence must have the same shape as vorticity",
    )?;
    if nvordiv == 0 {
        return Err(value_err(
            "at least one vorticity/divergence field is required".to_string(),
        ));
    }
    check_trunc_nspec2(vor_cols, trunc, "vorticity/divergence")?;
    let plan = get_healpix_plan(py, spec, trunc)?;
    let vor_s = vor_arr.as_slice();
    let div_s = div_arr.as_slice();

    run_into_c_1d_or_2d::<T, _>(py, 2, 2 * nvordiv, spec.npoints, |out_s| {
        plan.vordiv_synthesis_into(vor_s, div_s, nvordiv, out_s)
    })
}

/// Synthesize horizontal wind `(u, v)` stacked `(2 * nvordiv, npix)` on a HEALPix grid
/// from spectral `(vorticity, divergence)` (`VDTUV`).
#[pyfunction]
#[pyo3(signature = (vorticity, divergence, nside, trunc, *, order="ring"))]
fn healpix_vordiv_synthesis<'py>(
    py: Python<'py>,
    vorticity: &Bound<'py, PyAny>,
    divergence: &Bound<'py, PyAny>,
    nside: crate::ffi::StrictUsize,
    trunc: crate::ffi::StrictI64,
    order: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let nside = nside.0;
    let trunc = trunc.0;
    let (spec, trunc) = parse_healpix_args(nside, trunc, order)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, vorticity) && is_f32_ndarray(py, divergence),
        healpix_vordiv_synthesis_typed,
        (py, vorticity, divergence, spec, trunc)
    )
}

fn healpix_fit_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    spec: HealpixGridSpec,
    trunc: usize,
    niter: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (arr, ndim, nfld, cols) = extract_1d_or_2d::<T>(
        py,
        values,
        "healpix_fit values must be 1D (npix,) or 2D (nfields, npix)",
    )?;
    check_grid_points(cols, spec.npoints, "values", "HEALPix grid")?;
    let plan = get_healpix_plan(py, spec, trunc)?;
    let nspec2 = plan.nspec2;
    let in_slice = arr.as_slice();
    run_into_c_1d_or_2d::<T, _>(py, ndim, nfld, nspec2, |out_slice| {
        plan.fit_into(in_slice, nfld, niter, out_slice)
    })
}

/// Direct spherical harmonic analysis (`H<N>` / `HN<N>` -> `SH(T_max)`) with Fourier-space Richardson refinement.
#[pyfunction]
#[pyo3(signature = (values, nside, trunc, *, order="ring", niter=None))]
fn healpix_fit<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nside: crate::ffi::StrictUsize,
    trunc: crate::ffi::StrictI64,
    order: &str,
    niter: Option<crate::ffi::StrictUsize>,
) -> PyResult<Bound<'py, PyAny>> {
    let nside = nside.0;
    let trunc = trunc.0;
    let niter = niter.map(|v| v.0);
    let (spec, trunc) = parse_healpix_args(nside, trunc, order)?;
    let nit = niter.unwrap_or(DEFAULT_HEALPIX_FIT_ITERATIONS);
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        healpix_fit_typed,
        (py, values, spec, trunc, nit)
    )
}

/// Register all 31 spectral `_ectrans`, `FPFILTER`, Phase 4B Helmholtz/`FPUV2KP`/`SPECNORM`,
/// and Phase 6 LAM `etrans` & HEALPix spherical harmonic functions onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(synthesis_into, m)?)?;
    m.add_function(wrap_pyfunction!(regrid, m)?)?;
    m.add_function(wrap_pyfunction!(vordiv_synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(vordiv_synthesis_into, m)?)?;
    m.add_function(wrap_pyfunction!(inv_trans_scalar_wind_into, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_plan_footprint_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(vector_scalar_diagnostics, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_latitudes_ecmwf, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_filter_fused, m)?)?;
    m.add_function(wrap_pyfunction!(build_stretched_filter_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(apply_stretched_filter_spectral, m)?)?;
    m.add_function(wrap_pyfunction!(apply_stretched_filter_grid, m)?)?;
    m.add_function(wrap_pyfunction!(stretched_filter_fused, m)?)?;
    m.add_function(wrap_pyfunction!(uv_to_vordiv, m)?)?;
    m.add_function(wrap_pyfunction!(fpuv2kp_spectral, m)?)?;
    m.add_function(wrap_pyfunction!(streamfunction_velocity_potential, m)?)?;
    m.add_function(wrap_pyfunction!(helmholtz_decomposition, m)?)?;
    m.add_function(wrap_pyfunction!(fpuv2kp_grid, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_norms, m)?)?;
    m.add_function(wrap_pyfunction!(stretched_map_factor, m)?)?;
    m.add_function(wrap_pyfunction!(cesaro_filter_profile, m)?)?;
    m.add_function(wrap_pyfunction!(apply_cesaro_spectral, m)?)?;
    m.add_function(wrap_pyfunction!(apply_bandpass_spectral, m)?)?;
    m.add_function(wrap_pyfunction!(bandpass_filter_fused, m)?)?;
    m.add_function(wrap_pyfunction!(kinetic_energy_spectrum_spectral, m)?)?;
    m.add_function(wrap_pyfunction!(kinetic_energy_spectrum_grid, m)?)?;
    m.add_function(wrap_pyfunction!(lam_geometry_info, m)?)?;
    m.add_function(wrap_pyfunction!(lam_fit, m)?)?;
    m.add_function(wrap_pyfunction!(lam_synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(lam_derivatives, m)?)?;
    m.add_function(wrap_pyfunction!(lam_derivatives_spectral, m)?)?;
    m.add_function(wrap_pyfunction!(lam_uv_to_vordiv, m)?)?;
    m.add_function(wrap_pyfunction!(lam_vordiv_to_uv, m)?)?;
    m.add_function(wrap_pyfunction!(lam_spectral_filter, m)?)?;
    m.add_function(wrap_pyfunction!(lam_spectral_filter_coeffs, m)?)?;
    m.add_function(wrap_pyfunction!(lam_spectral_norms, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_vordiv_synthesis, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_fit, m)?)?;
    Ok(())
}
