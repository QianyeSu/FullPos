//! PyO3 bindings for the 9 horizontal interpolation `_ectrans` functions.
//!
//! Owned by the Phase 2 `horizontal` worker. Signatures, defaults, dtypes, shapes,
//! and error semantics match `legacy/src/_ectrans.c` and `src/fullpos/interpolation/kernels.py`
//! 1:1 while adding:
//! - Zero-copy input borrows (`PyReadonlyArray`) for both `f32` and `f64` arrays.
//! - Native `f32` fast paths (never upcasting 137-level `f32` stacks to `f64`).
//! - GIL release (`py.detach`) + Rayon parallelism + compact cached plans.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use fullpos_core::constants::{RA, RDTDZ1};
use fullpos_core::{
    apply_optional_mask_to_nan, healpix_reorder_batch as rs_healpix_reorder_batch, FullposError,
    HealpixGridSpec, HealpixOrder, ThermodynamicConstants,
};
use fullpos_horizontal::{
    apply_conservative_2nd_batch_with_mode as rs_apply_conservative_2nd_batch_with_mode,
    apply_conservative_2nd_single_with_mode as rs_apply_conservative_2nd_single_with_mode,
    apply_csr_batch as rs_apply_csr_batch, apply_csr_into_slice as rs_apply_csr_into_slice,
    apply_knn_batch_with_options as rs_apply_knn_batch_with_options,
    apply_knn_single_with_options as rs_apply_knn_single_with_options,
    apply_mass_weighted_conservative_batch as rs_apply_mass_weighted_conservative_batch,
    apply_quadratic12_monotonic_stencil_batch as rs_apply_quadratic12_monotonic_stencil_batch,
    apply_restructure_batch_with_radius as rs_apply_restructure_batch_with_radius,
    apply_restructure_single_with_radius as rs_apply_restructure_single_with_radius,
    apply_voronoi_batch_with_mode as rs_apply_voronoi_batch_with_mode,
    apply_voronoi_single_with_mode as rs_apply_voronoi_single_with_mode,
    apply_voronoi_stats_batch_with_mode as rs_apply_voronoi_stats_batch_with_mode,
    apply_voronoi_stats_single_with_mode as rs_apply_voronoi_stats_single_with_mode,
    calculate_cell_longest_diagonal_with_figure as rs_calculate_cell_longest_diagonal_with_figure,
    clip_physical_field as rs_clip_physical_field,
    correct_surface_orography_with_constants as rs_correct_surface_orography_with_constants,
    diagnose_sim_ref_max as rs_diagnose_sim_ref_max,
    diagnose_simulated_reflectivity as rs_diagnose_simulated_reflectivity,
    diagnose_surface_achmt_with_constants as rs_diagnose_surface_achmt_with_constants,
    extract_healpix_same_nside_csr as rs_extract_healpix_same_nside_csr,
    fpavg_kernel as rs_fpavg_kernel, fphor12_clip as rs_fphor12_clip,
    fpint12_kernel as rs_fpint12_kernel, fpint4_kernel as rs_fpint4_kernel,
    fpint4x_kernel as rs_fpint4x_kernel, fpnear_kernel as rs_fpnear_kernel,
    global_conservative_cache, global_healpix_cache, global_horizontal_cache, global_knn_cache,
    global_restructure_cache, global_voronoi_cache, grid_cell_areas as rs_grid_cell_areas,
    grid_to_healpix_batch as rs_grid_to_healpix_batch,
    healpix_interpolate_batch as rs_healpix_interpolate_batch,
    healpix_interpolate_single as rs_healpix_interpolate_single,
    healpix_pixel_latlon_rad as rs_healpix_pixel_latlon_rad,
    healpix_to_healpix_batch as rs_healpix_to_healpix_batch, horizontal_halo_kernel_batch_for_grid,
    horizontal_halo_kernel_for_grid,
    horizontal_masked_kernel_batch_field_major_for_grid_with_polar_mode,
    horizontal_masked_kernel_for_grid_with_polar_mode,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode,
    horizontal_regular_kernel_for_grid_with_polar_mode,
    modify_precipitation_field as rs_modify_precipitation_field,
    modify_precipitation_field_batch as rs_modify_precipitation_field_batch,
    rotate_tensor_field as rs_rotate_tensor_field, rotate_vector_field as rs_rotate_vector_field,
    validate_unrotated_lambert_south_pole, AchmtOptions, ClipFieldOptions, ConservativeGrid,
    ConservativePlan, CsrWeights, DistanceWeighting, FeMesh, FeOptions, FePlan, FeProjectionFail,
    FeQuadMode, Fphor12Mode, Fpint12Inputs, Fpint4Inputs, Fpint4xInputs, HaloKernelInputs,
    HealpixInterpMethod, HorizontalSurfaceConstants as RustHorizontalSurfaceConstants,
    InterpolationMethod, KnnOptions, KnnPick, LsmWeightConfig, MaskedApplyOptions,
    MassWeightDpInput, MissingValueMode, MonotonicMode, OrographyCorrectionOptions,
    PhysicalFieldKind, PolarMode, ProjectionSpec, SimRefMaxOptions, SimReflectivityConfig,
    SlopeLimiter, SourceRowGrid, SpaceViewSweep, VoronoiConfig, VoronoiStat, ZeroAllocFloat,
    DEFAULT_CLIMATE_FILTER_DELTA_M, DEFAULT_LSM_WEIGHT_ADJUSTMENT, EARTH_RADIUS_M,
};
use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::ffi::{
    borrow_1d, borrow_2d_c, borrow_2d_fortran, borrow_3d_fortran, borrow_mut_c_array_disjoint,
    borrow_nd_c, borrow_opt_nd_c, borrow_optional_bool_mask_1d, borrow_optional_bool_mask_batch,
    can_borrow_contiguous, coerce_contiguous_ndim, copy_1d_c, copy_2d_row_major, copy_nd_c,
    dispatch_f32_f64, extract_dict_opt_bool, extract_mapping_items, extract_opt_1d_f64,
    extract_opt_f64, extract_opt_usize, extract_req_nonneg_usize, into_c_pyarray2,
    into_fortran_pyarray2, into_pyarray1, into_pyarray_1d_or_2d,
    into_pyarray_dyn as into_c_pyarray_nd, is_f32_ndarray, is_f32_ndim, normalize_axis,
    reject_bool_like, unknown_key_err, value_err, Buf1D, Buf2D, BufBoolMask, ByteSpan, FfiFloat,
};
use crate::{detach_scoped, error_to_py, extract_truthy};

#[inline(never)]
fn extract_opt_f64_allow_nonfinite(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<f64>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    reject_bool_like(val, field)?;
    val.extract::<f64>()
        .map(Some)
        .map_err(|_| pyo3::exceptions::PyTypeError::new_err(format!("{field} must be a float")))
}

#[inline(never)]
fn validate_batch_fields(grid: &SourceRowGrid, nfields: usize, nsrc: usize) -> PyResult<()> {
    if nfields == 0 {
        return Err(PyValueError::new_err(
            "values must contain at least one field",
        ));
    }
    grid.validate_field_len(nsrc).map_err(error_to_py)
}

#[inline(never)]
fn validate_1d_or_2d_src_shape(
    shape: &[usize],
    n_src: usize,
    src_label: &str,
    shape_err_prefix: &str,
) -> PyResult<Option<usize>> {
    match *shape {
        [np] => {
            if np != n_src {
                return Err(PyValueError::new_err(format!(
                    "values length {np} does not match {src_label} {n_src}"
                )));
            }
            Ok(None)
        }
        [nf, np] => {
            if np != n_src {
                return Err(PyValueError::new_err(format!(
                    "values shape ({nf}, {np}) does not match {src_label} {n_src}"
                )));
            }
            Ok(Some(nf))
        }
        _ => Err(PyValueError::new_err(format!(
            "{shape_err_prefix}, got shape {shape:?}"
        ))),
    }
}

#[inline(never)]
fn borrow_src_mask_for_shape<'py>(
    py: Python<'py>,
    src_mask: Option<&Bound<'py, PyAny>>,
    nfields_opt: Option<usize>,
    n_src: usize,
) -> PyResult<Option<BufBoolMask<'py>>> {
    match nfields_opt {
        None => borrow_optional_bool_mask_1d(py, src_mask, n_src, "src_mask"),
        Some(nf) => borrow_optional_bool_mask_batch(py, src_mask, nf, n_src, "source_mask"),
    }
}

/// Parse `(nloen, source_lats, target_lats, target_lons)` and validate matching shapes.
fn parse_grid_and_coords<'py>(
    py: Python<'py>,
    nloen_obj: &Bound<'py, PyAny>,
    source_lats_obj: &Bound<'py, PyAny>,
    target_lats_obj: &Bound<'py, PyAny>,
    target_lons_obj: &Bound<'py, PyAny>,
) -> PyResult<(
    SourceRowGrid,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
)> {
    let nloen = borrow_1d::<i32>(py, nloen_obj, "array", "int32")?;
    let source_lats = borrow_1d::<f64>(py, source_lats_obj, "array", "float64")?;
    let target_lats = borrow_1d::<f64>(py, target_lats_obj, "array", "float64")?;
    let target_lons = borrow_1d::<f64>(py, target_lons_obj, "array", "float64")?;

    let nlat = nloen.as_slice().len();
    let ntarget = target_lats.as_slice().len();
    if source_lats.as_slice().len() != nlat || target_lons.as_slice().len() != ntarget {
        return Err(PyValueError::new_err(
            "source_lats/nloen or target_lats/target_lons dimensions are inconsistent",
        ));
    }
    let grid = SourceRowGrid::from_nloen_i32(nloen.as_slice()).map_err(error_to_py)?;
    Ok((grid, source_lats, target_lats, target_lons))
}

/// Helper to read `pbuf`, `pwxx`, `pwxy` in `T` (`f32` or `f64`) and dispatch `FPINT4`.
#[allow(clippy::too_many_arguments)]
fn run_fpint4_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pbuf_obj: &Bound<'py, PyAny>,
    kl0: &Buf2D<'py, i32>,
    pwxx_obj: &Bound<'py, PyAny>,
    pwxy_obj: &Bound<'py, PyAny>,
    kbox: &[i32],
    kder: &[i32],
    kdmp: &[i32],
    ldnrst: &[i32],
    ldmask: &[i32],
    ldml: bool,
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let pbuf = borrow_1d::<T>(py, pbuf_obj, "array", T::DTYPE_NAME)?;
    let pwxx = borrow_2d_fortran::<T>(py, pwxx_obj, "array", T::DTYPE_NAME)?;
    let pwxy = borrow_2d_fortran::<T>(py, pwxy_obj, "array", T::DTYPE_NAME)?;

    let (kfproma, kfprow) = kl0.shape();
    let kfields = kder.len();
    let kfldbuf = kdmp.len();

    if kfprow < 4 {
        return Err(PyValueError::new_err(
            "kl0 must have at least 4 raw addresses for FPINT4",
        ));
    }
    if pwxx.shape() != (kfproma, 4) {
        return Err(PyValueError::new_err("pwxx must have shape (kfproma, 4)"));
    }
    if pwxy.shape() != (kfproma, 12) {
        return Err(PyValueError::new_err("pwxy must have shape (kfproma, 12)"));
    }
    if kbox.len() != kfproma || ldnrst.len() != kfields || ldmask.len() != kfields {
        return Err(PyValueError::new_err(
            "kbox, ldnrst, and ldmask dimensions are inconsistent",
        ));
    }
    if kfldbuf == 0 || pbuf.as_slice().len() % kfldbuf != 0 {
        return Err(PyValueError::new_err(
            "pbuf size must be divisible by kdmp size",
        ));
    }

    let pbuf_s = pbuf.as_slice();
    let kl0_s = kl0.as_slice();
    let pwxx_s = pwxx.as_slice();
    let pwxy_s = pwxy.as_slice();
    let pundef_t = T::from_f64(pundef);

    let out = detach_scoped(py, move || {
        let inputs = Fpint4Inputs {
            pbuf: pbuf_s,
            kl0: kl0_s,
            kfproma,
            kfprow,
            pwxx: pwxx_s,
            pwxy: pwxy_s,
            kbox,
            kder,
            kdmp,
            ldnrst,
            ldmask,
            ldml,
            pundef: pundef_t,
        };
        rs_fpint4_kernel(&inputs)
    })
    .map_err(error_to_py)?;

    into_fortran_pyarray2(py, out, kfproma, kfields)
}

/// Call the OpenIFS/FULLPOS `FPINT4` 4-point bilinear interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, kl0, pwxx, pwxy, kbox, kder, kdmp, ldnrst, ldmask, ldml=None, pundef=1.0e20))]
#[allow(clippy::too_many_arguments)]
fn fpint4_kernel<'py>(
    py: Python<'py>,
    pbuf: &Bound<'py, PyAny>,
    kl0: &Bound<'py, PyAny>,
    pwxx: &Bound<'py, PyAny>,
    pwxy: &Bound<'py, PyAny>,
    kbox: &Bound<'py, PyAny>,
    kder: &Bound<'py, PyAny>,
    kdmp: &Bound<'py, PyAny>,
    ldnrst: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    ldml: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let ldml_b = extract_truthy(ldml, false)?;
    let kl0_b = borrow_2d_fortran::<i32>(py, kl0, "array", "int32")?;
    let kbox_b = borrow_1d::<i32>(py, kbox, "array", "int32")?;
    let kder_b = borrow_1d::<i32>(py, kder, "array", "int32")?;
    let kdmp_b = borrow_1d::<i32>(py, kdmp, "array", "int32")?;
    let ldnrst_b = borrow_1d::<i32>(py, ldnrst, "array", "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "array", "int32")?;

    dispatch_f32_f64!(
        is_f32_ndim(py, pbuf, 1),
        run_fpint4_typed,
        (
            py,
            pbuf,
            &kl0_b,
            pwxx,
            pwxy,
            kbox_b.as_slice(),
            kder_b.as_slice(),
            kdmp_b.as_slice(),
            ldnrst_b.as_slice(),
            ldmask_b.as_slice(),
            ldml_b,
            pundef,
        )
    )
}

/// Helper to dispatch `FPINT12` for `f32` or `f64`.
#[allow(clippy::too_many_arguments)]
fn run_fpint12_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pbuf_obj: &Bound<'py, PyAny>,
    kl0: &Buf2D<'py, i32>,
    pwxx_obj: &Bound<'py, PyAny>,
    pwxy_obj: &Bound<'py, PyAny>,
    kbox: &[i32],
    kder: &[i32],
    kdmp: &[i32],
    ldnrst: &[i32],
    ldmono: &[i32],
    ldmask: &[i32],
    ldml: bool,
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let pbuf = borrow_1d::<T>(py, pbuf_obj, "array", T::DTYPE_NAME)?;
    let pwxx = borrow_2d_fortran::<T>(py, pwxx_obj, "array", T::DTYPE_NAME)?;
    let pwxy = borrow_2d_fortran::<T>(py, pwxy_obj, "array", T::DTYPE_NAME)?;

    let (kfproma, kfprow) = kl0.shape();
    let kfields = kder.len();
    let kfldbuf = kdmp.len();

    if kfprow < 4
        || pwxx.shape() != (kfproma, 12)
        || pwxy.shape() != (kfproma, 12)
        || kbox.len() != kfproma
        || ldnrst.len() != kfields
        || ldmono.len() != kfields
        || ldmask.len() != kfields
        || kfldbuf == 0
        || pbuf.as_slice().len() % kfldbuf != 0
    {
        return Err(PyValueError::new_err(
            "inconsistent FPINT12 kernel array dimensions",
        ));
    }

    let pbuf_s = pbuf.as_slice();
    let kl0_s = kl0.as_slice();
    let pwxx_s = pwxx.as_slice();
    let pwxy_s = pwxy.as_slice();
    let pundef_t = T::from_f64(pundef);

    let out = detach_scoped(py, move || {
        let inputs = Fpint12Inputs {
            pbuf: pbuf_s,
            kl0: kl0_s,
            kfproma,
            kfprow,
            pwxx: pwxx_s,
            pwxy: pwxy_s,
            kbox,
            kder,
            kdmp,
            ldnrst,
            ldmono,
            ldmask,
            ldml,
            pundef: pundef_t,
        };
        rs_fpint12_kernel(&inputs)
    })
    .map_err(error_to_py)?;

    into_fortran_pyarray2(py, out, kfproma, kfields)
}

/// Call the OpenIFS/FULLPOS `FPINT12` 12-point bi-quadratic interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, kl0, pwxx, pwxy, kbox, kder, kdmp, ldnrst, ldmono, ldmask, ldml=None, pundef=1.0e20))]
#[allow(clippy::too_many_arguments)]
fn fpint12_kernel<'py>(
    py: Python<'py>,
    pbuf: &Bound<'py, PyAny>,
    kl0: &Bound<'py, PyAny>,
    pwxx: &Bound<'py, PyAny>,
    pwxy: &Bound<'py, PyAny>,
    kbox: &Bound<'py, PyAny>,
    kder: &Bound<'py, PyAny>,
    kdmp: &Bound<'py, PyAny>,
    ldnrst: &Bound<'py, PyAny>,
    ldmono: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    ldml: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let ldml_b = extract_truthy(ldml, false)?;
    let kl0_b = borrow_2d_fortran::<i32>(py, kl0, "array", "int32")?;
    let kbox_b = borrow_1d::<i32>(py, kbox, "array", "int32")?;
    let kder_b = borrow_1d::<i32>(py, kder, "array", "int32")?;
    let kdmp_b = borrow_1d::<i32>(py, kdmp, "array", "int32")?;
    let ldnrst_b = borrow_1d::<i32>(py, ldnrst, "array", "int32")?;
    let ldmono_b = borrow_1d::<i32>(py, ldmono, "array", "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "array", "int32")?;

    dispatch_f32_f64!(
        is_f32_ndim(py, pbuf, 1),
        run_fpint12_typed,
        (
            py,
            pbuf,
            &kl0_b,
            pwxx,
            pwxy,
            kbox_b.as_slice(),
            kder_b.as_slice(),
            kdmp_b.as_slice(),
            ldnrst_b.as_slice(),
            ldmono_b.as_slice(),
            ldmask_b.as_slice(),
            ldml_b,
            pundef,
        )
    )
}

/// Shared typed dispatcher for low-level `FPAVG` and `FPNEAR`.
#[allow(clippy::too_many_arguments)]
fn run_fpavg_or_near_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pbuf_obj: &Bound<'py, PyAny>,
    ks0: &Buf2D<'py, i32>,
    pmask_obj: &Bound<'py, PyAny>,
    kmask: &[i32],
    ldmask: &[i32],
    pundef: f64,
    use_near: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let pbuf = borrow_1d::<T>(py, pbuf_obj, "array", T::DTYPE_NAME)?;
    let pmask = borrow_2d_fortran::<T>(py, pmask_obj, "array", T::DTYPE_NAME)?;

    let (kfproma, kslwide2) = ks0.shape();
    let kslwide = kslwide2 / 2;
    let (pmask_rows, kmasks) = pmask.shape();
    let kfields = kmask.len();

    if kslwide == 0
        || kslwide2 != 2 * kslwide
        || pmask_rows != kfproma
        || ldmask.len() != kfields
        || kfields == 0
        || pbuf.as_slice().len() % kfields != 0
    {
        return Err(PyValueError::new_err(
            "inconsistent FPAVG/FPNEAR kernel array dimensions",
        ));
    }

    let pbuf_s = pbuf.as_slice();
    let ks0_s = ks0.as_slice();
    let pmask_s = pmask.as_slice();
    let pundef_t = T::from_f64(pundef);

    let out = detach_scoped(py, move || {
        let inputs = HaloKernelInputs {
            pbuf: pbuf_s,
            ks0: ks0_s,
            kfproma,
            kslwide,
            pmask: pmask_s,
            kmasks,
            kmask,
            ldmask,
            pundef: pundef_t,
        };
        if use_near {
            rs_fpnear_kernel(&inputs)
        } else {
            rs_fpavg_kernel(&inputs)
        }
    })
    .map_err(error_to_py)?;

    into_fortran_pyarray2(py, out, kfproma, kfields)
}

#[allow(clippy::too_many_arguments)]
fn run_fpavg_or_near_kernel<'py>(
    py: Python<'py>,
    pbuf: &Bound<'py, PyAny>,
    ks0: &Bound<'py, PyAny>,
    pmask: &Bound<'py, PyAny>,
    kmask: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    pundef: f64,
    use_near: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ks0_b = borrow_2d_fortran::<i32>(py, ks0, "array", "int32")?;
    let kmask_b = borrow_1d::<i32>(py, kmask, "array", "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "array", "int32")?;
    dispatch_f32_f64!(
        is_f32_ndim(py, pbuf, 1),
        run_fpavg_or_near_typed,
        (
            py,
            pbuf,
            &ks0_b,
            pmask,
            kmask_b.as_slice(),
            ldmask_b.as_slice(),
            pundef,
            use_near,
        )
    )
}

/// Call the OpenIFS/FULLPOS `FPAVG` halo average interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, ks0, pmask, kmask, ldmask, pundef=1.0e20))]
fn fpavg_kernel<'py>(
    py: Python<'py>,
    pbuf: &Bound<'py, PyAny>,
    ks0: &Bound<'py, PyAny>,
    pmask: &Bound<'py, PyAny>,
    kmask: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    run_fpavg_or_near_kernel(py, pbuf, ks0, pmask, kmask, ldmask, pundef, false)
}

/// Call the OpenIFS/FULLPOS `FPNEAR` halo nearest-neighbour interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, ks0, pmask, kmask, ldmask, pundef=1.0e20))]
fn fpnear_kernel<'py>(
    py: Python<'py>,
    pbuf: &Bound<'py, PyAny>,
    ks0: &Bound<'py, PyAny>,
    pmask: &Bound<'py, PyAny>,
    kmask: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    run_fpavg_or_near_kernel(py, pbuf, ks0, pmask, kmask, ldmask, pundef, true)
}

/// Validate `method` and `monotonic` for regular horizontal kernels.
fn parse_regular_options(
    method: &str,
    monotonic: Option<&Bound<'_, PyAny>>,
    polar_mode: &str,
) -> PyResult<(InterpolationMethod, MonotonicMode, PolarMode)> {
    let parsed_method = InterpolationMethod::parse_regular(method).map_err(error_to_py)?;
    let mono = MonotonicMode::from(extract_truthy(monotonic, false)?);
    if mono == MonotonicMode::Clamp4Point && parsed_method == InterpolationMethod::Bilinear {
        return Err(error_to_py(FullposError::InvalidArgument(
            "monotonic=True is only supported with method='quadratic12', 'cubic_qm', or 'weno'"
                .to_string(),
        )));
    }
    let parsed_polar = PolarMode::parse(polar_mode).map_err(error_to_py)?;
    Ok((parsed_method, mono, parsed_polar))
}

#[allow(clippy::too_many_arguments)]
fn run_horizontal_regular_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: SourceRowGrid,
    src_lats: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    parsed_method: InterpolationMethod,
    mono: MonotonicMode,
    parsed_polar: PolarMode,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_1d::<T>(py, values, "array", T::DTYPE_NAME)?;
    let vals = vals_b.as_slice();
    let out = detach_scoped(py, move || {
        horizontal_regular_kernel_for_grid_with_polar_mode(
            vals,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            parsed_polar,
        )
    })
    .map_err(error_to_py)?;
    Ok(into_pyarray1(py, out))
}

/// Call OpenIFS/FULLPOS `SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12`/`LAQMLIMITER`/`LAITRI_WENO` for a single global field.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None, polar_mode="legacy"))]
#[allow(clippy::too_many_arguments)]
fn horizontal_regular_kernel<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, mono, parsed_polar) = parse_regular_options(method, monotonic, polar_mode)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    dispatch_f32_f64!(
        is_f32_ndim(py, values, 1),
        run_horizontal_regular_typed,
        (
            py,
            values,
            grid,
            src_lats_b.as_slice(),
            tgt_lats_b.as_slice(),
            tgt_lons_b.as_slice(),
            parsed_method,
            mono,
            parsed_polar,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_horizontal_regular_batch_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: SourceRowGrid,
    src_lats: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    parsed_method: InterpolationMethod,
    mono: MonotonicMode,
    parsed_polar: PolarMode,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_2d_fortran::<T>(py, values, "array", T::DTYPE_NAME)?;
    let (nsrc, nfields) = vals_b.shape();
    validate_batch_fields(&grid, nfields, nsrc)?;
    let vals = vals_b.as_slice();
    let out = detach_scoped(py, move || {
        horizontal_regular_kernel_batch_for_grid_with_polar_mode(
            vals,
            nfields,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            parsed_polar,
        )
    })
    .map_err(error_to_py)?;
    into_fortran_pyarray2(py, out, tgt_lats.len(), nfields)
}

/// Call OpenIFS/FULLPOS regular/high-order kernel for a point-major batch `(nsrc, nfields)`.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None, polar_mode="legacy"))]
#[allow(clippy::too_many_arguments)]
fn horizontal_regular_kernel_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, mono, parsed_polar) = parse_regular_options(method, monotonic, polar_mode)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    dispatch_f32_f64!(
        is_f32_ndim(py, values, 2),
        run_horizontal_regular_batch_typed,
        (
            py,
            values,
            grid,
            src_lats_b.as_slice(),
            tgt_lats_b.as_slice(),
            tgt_lons_b.as_slice(),
            parsed_method,
            mono,
            parsed_polar,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_horizontal_regular_batch_field_major_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: SourceRowGrid,
    src_lats: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    parsed_method: InterpolationMethod,
    mono: MonotonicMode,
    parsed_polar: PolarMode,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_2d_c::<T>(py, values, "array", T::DTYPE_NAME)?;
    let (nfields, nsrc) = vals_b.shape();
    validate_batch_fields(&grid, nfields, nsrc)?;
    let vals = vals_b.as_slice();
    let out = detach_scoped(py, move || {
        horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode(
            vals,
            nfields,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            parsed_polar,
        )
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, nfields, tgt_lats.len())
}

/// Call OpenIFS/FULLPOS regular/high-order kernel for a C-contiguous field-major batch `(nfields, nsrc)`.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None, polar_mode="legacy"))]
#[allow(clippy::too_many_arguments)]
fn horizontal_regular_kernel_batch_field_major<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, mono, parsed_polar) = parse_regular_options(method, monotonic, polar_mode)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    dispatch_f32_f64!(
        is_f32_ndim(py, values, 2),
        run_horizontal_regular_batch_field_major_typed,
        (
            py,
            values,
            grid,
            src_lats_b.as_slice(),
            tgt_lats_b.as_slice(),
            tgt_lons_b.as_slice(),
            parsed_method,
            mono,
            parsed_polar,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_regular_batch_field_major_into_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: SourceRowGrid,
    src_lats: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    out: &Bound<'py, PyAny>,
    parsed_method: InterpolationMethod,
    mono: MonotonicMode,
    parsed_polar: PolarMode,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_2d_c::<T>(py, values, "array", T::DTYPE_NAME)?;
    let (nfields, nsrc) = vals_b.shape();
    validate_batch_fields(&grid, nfields, nsrc)?;
    let ntarget = tgt_lats.len();
    let expected_out_len = nfields
        .checked_mul(ntarget)
        .ok_or_else(|| PyValueError::new_err("output buffer length overflows usize"))?;
    let vals = vals_b.as_slice();
    let mut out_rw = borrow_mut_c_array_disjoint::<T>(
        out,
        T::DTYPE_NAME,
        "out",
        expected_out_len,
        &[
            ByteSpan::from_slice("values", vals),
            ByteSpan::from_slice("source_lats", src_lats),
            ByteSpan::from_slice("target_lats", tgt_lats),
            ByteSpan::from_slice("target_lons", tgt_lons),
        ],
    )?;
    let out_slice = out_rw
        .as_slice_mut()
        .map_err(|e| PyValueError::new_err(format!("out buffer error: {e}")))?;

    detach_scoped(py, move || {
        let plan = global_horizontal_cache().get_or_build_regular_for_grid_with_polar_mode(
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            parsed_polar,
        )?;
        plan.apply_batch_field_major_into(vals, nfields, out_slice)
    })
    .map_err(error_to_py)?;

    Ok(out.clone())
}

/// Zero-allocation field-major batch regular/high-order horizontal interpolation writing directly
/// into caller-provided C-contiguous `out` buffer (`(nfields, ntarget)` or `(nfields, nlat, nlon)`).
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, out, method="bilinear", monotonic=None, polar_mode="legacy"))]
#[allow(clippy::too_many_arguments)]
fn horizontal_regular_kernel_batch_field_major_into<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, mono, parsed_polar) = parse_regular_options(method, monotonic, polar_mode)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    dispatch_f32_f64!(
        is_f32_ndim(py, values, 2),
        run_regular_batch_field_major_into_typed,
        (
            py,
            values,
            grid,
            src_lats_b.as_slice(),
            tgt_lats_b.as_slice(),
            tgt_lons_b.as_slice(),
            out,
            parsed_method,
            mono,
            parsed_polar,
        )
    )
}

/// Validate `method` and `kslwide` for halo horizontal kernels.
fn parse_halo_options(method: &str, kslwide: i32) -> PyResult<(InterpolationMethod, usize)> {
    let parsed_method = InterpolationMethod::parse_halo(method).map_err(error_to_py)?;
    if kslwide <= 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "kslwide must be positive".to_string(),
        )));
    }
    Ok((parsed_method, kslwide as usize))
}

fn run_horizontal_halo_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: SourceRowGrid,
    src_lats: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    parsed_method: InterpolationMethod,
    kslw: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_1d::<T>(py, values, "array", T::DTYPE_NAME)?;
    let vals = vals_b.as_slice();
    let out = detach_scoped(py, move || {
        horizontal_halo_kernel_for_grid(
            vals,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            kslw,
        )
    })
    .map_err(error_to_py)?;
    Ok(into_pyarray1(py, out))
}

/// Call OpenIFS/FULLPOS `SUHOX1` + `FPNEAR`/`FPAVG` for a single global field.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="nearest", kslwide=1))]
#[allow(clippy::too_many_arguments)]
fn horizontal_halo_kernel<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i32)] kslwide: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, kslw) = parse_halo_options(method, kslwide)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    dispatch_f32_f64!(
        is_f32_ndim(py, values, 1),
        run_horizontal_halo_typed,
        (
            py,
            values,
            grid,
            src_lats_b.as_slice(),
            tgt_lats_b.as_slice(),
            tgt_lons_b.as_slice(),
            parsed_method,
            kslw,
        )
    )
}

fn run_horizontal_halo_batch_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: SourceRowGrid,
    src_lats: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    parsed_method: InterpolationMethod,
    kslw: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_2d_fortran::<T>(py, values, "array", T::DTYPE_NAME)?;
    let (nsrc, nfields) = vals_b.shape();
    validate_batch_fields(&grid, nfields, nsrc)?;
    let vals = vals_b.as_slice();
    let out = detach_scoped(py, move || {
        horizontal_halo_kernel_batch_for_grid(
            vals,
            nfields,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            kslw,
        )
    })
    .map_err(error_to_py)?;
    into_fortran_pyarray2(py, out, tgt_lats.len(), nfields)
}

/// Call OpenIFS/FULLPOS `SUHOX1` + `FPNEAR`/`FPAVG` for a point-major batch `(nsrc, nfields)`.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="nearest", kslwide=1))]
#[allow(clippy::too_many_arguments)]
fn horizontal_halo_kernel_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i32)] kslwide: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, kslw) = parse_halo_options(method, kslwide)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    dispatch_f32_f64!(
        is_f32_ndim(py, values, 2),
        run_horizontal_halo_batch_typed,
        (
            py,
            values,
            grid,
            src_lats_b.as_slice(),
            tgt_lats_b.as_slice(),
            tgt_lons_b.as_slice(),
            parsed_method,
            kslw,
        )
    )
}

/// Dispatch low-level OpenIFS `FPINT4X` for `f32` or `f64`.
fn run_fpint4x_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pbuf_obj: &Bound<'py, PyAny>,
    kl0: &Buf2D<'py, i32>,
    pwxx_obj: &Bound<'py, PyAny>,
    kpsl: &[i32; 16],
    ldmask: &[i32],
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let pbuf = borrow_1d::<T>(py, pbuf_obj, "array", T::DTYPE_NAME)?;
    let pwxx = borrow_3d_fortran::<T>(py, pwxx_obj, "array", T::DTYPE_NAME)?;

    let (kfproma, kfprow) = kl0.shape();
    let kfields = ldmask.len();
    if kfprow < 3 || pwxx.shape() != (kfproma, 4, 16) || kfields == 0 {
        return Err(PyValueError::new_err(
            "inconsistent FPINT4X kernel array dimensions",
        ));
    }
    if pbuf.as_slice().len() % kfields != 0 {
        return Err(PyValueError::new_err(
            "pbuf size must be divisible by ldmask size for FPINT4X",
        ));
    }

    let pbuf_s = pbuf.as_slice();
    let kl0_s = kl0.as_slice();
    let pwxx_s = pwxx.as_slice();
    let pundef_t = T::from_f64(pundef);

    let out = detach_scoped(py, move || {
        let inputs = Fpint4xInputs {
            pbuf: pbuf_s,
            kl0: kl0_s,
            kfproma,
            kfprow,
            kfldbuf: kfields,
            pwxx: pwxx_s,
            kpsl,
            ldmask,
            pundef: pundef_t,
        };
        rs_fpint4x_kernel(&inputs)
    })
    .map_err(error_to_py)?;

    into_fortran_pyarray2(py, out, kfproma, kfields)
}

/// Call the OpenIFS/FULLPOS `FPINT4X` missing-value-aware 4-point interpolation kernel.
#[pyfunction]
#[pyo3(signature = (pbuf, kl0, pwxx, kpsl, ldmask, pundef=1.0e20))]
fn fpint4x_kernel<'py>(
    py: Python<'py>,
    pbuf: &Bound<'py, PyAny>,
    kl0: &Bound<'py, PyAny>,
    pwxx: &Bound<'py, PyAny>,
    kpsl: &Bound<'py, PyAny>,
    ldmask: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let kl0_b = borrow_2d_fortran::<i32>(py, kl0, "array", "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "array", "int32")?;

    let kpsl_f = crate::ffi::coerce_contiguous_labeled(py, kpsl, "int32", true, Some("kpsl"))?;
    let kpsl_flat = kpsl_f.call_method1("ravel", ("F",))?;
    let kpsl_b = borrow_1d::<i32>(py, &kpsl_flat, "kpsl", "int32")?;
    let kpsl_slice = kpsl_b.as_slice();
    if kpsl_slice.len() != 16 {
        return Err(error_to_py(FullposError::DimensionMismatch {
            expected: "kpsl length 16".to_string(),
            actual: kpsl_slice.len().to_string(),
        }));
    }
    let mut kpsl_arr = [0_i32; 16];
    kpsl_arr.copy_from_slice(kpsl_slice);

    dispatch_f32_f64!(
        is_f32_ndim(py, pbuf, 1),
        run_fpint4x_typed,
        (
            py,
            pbuf,
            &kl0_b,
            pwxx,
            &kpsl_arr,
            ldmask_b.as_slice(),
            pundef,
        )
    )
}

fn parse_masked_options(
    method: &str,
    monotonic: Option<&Bound<'_, PyAny>>,
    kslwide: i32,
    fallback_radius: i32,
) -> PyResult<(InterpolationMethod, MonotonicMode, usize, usize)> {
    let parsed_method = InterpolationMethod::parse_any(method).map_err(error_to_py)?;
    let mono = MonotonicMode::from(extract_truthy(monotonic, false)?);
    if mono == MonotonicMode::Clamp4Point && parsed_method != InterpolationMethod::Quadratic12 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "monotonic=True is only supported with method='quadratic12'".to_string(),
        )));
    }
    if matches!(
        parsed_method,
        InterpolationMethod::Nearest | InterpolationMethod::Average
    ) && kslwide <= 0
    {
        return Err(error_to_py(FullposError::InvalidArgument(
            "kslwide must be positive".to_string(),
        )));
    }
    if fallback_radius < 0 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "fallback_radius must be non-negative".to_string(),
        )));
    }
    let eff_kslw = if kslwide > 0 { kslwide as usize } else { 1 };
    Ok((parsed_method, mono, eff_kslw, fallback_radius as usize))
}

#[allow(clippy::too_many_arguments)]
fn run_horizontal_masked_regular_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: SourceRowGrid,
    src_lats: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    parsed_method: InterpolationMethod,
    mono: MonotonicMode,
    kslw: usize,
    parsed_polar: PolarMode,
    opts: MaskedApplyOptions<'_>,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_1d::<T>(py, values, "array", T::DTYPE_NAME)?;
    let vals = vals_b.as_slice();
    let out = detach_scoped(py, move || {
        horizontal_masked_kernel_for_grid_with_polar_mode(
            vals,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            kslw,
            parsed_polar,
            opts,
        )
    })
    .map_err(error_to_py)?;
    Ok(into_pyarray1(py, out))
}

/// Call authentic OpenIFS CY49R1 mask-aware horizontal interpolation (`SUHOWLSM` / `FPINT4X` /
/// `FPAVG` / `FPNEAR` with `PolarMode::Legacy` polar guard or `SLEXTPOL` across-pole rows and
/// optional nearest-valid fallback) for a single field.
#[pyfunction]
#[pyo3(signature = (
    values,
    nloen,
    source_lats,
    target_lats,
    target_lons,
    method="bilinear",
    monotonic=None,
    kslwide=1,
    source_mask=None,
    target_mask=None,
    missing_value=None,
    fallback_radius=0,
    fill_value=f64::NAN,
    missing_mode="renormalize",
    polar_mode="slextpol"
))]
#[allow(clippy::too_many_arguments)]
fn horizontal_masked_regular_kernel<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i32)] kslwide: i32,
    source_mask: Option<&Bound<'py, PyAny>>,
    target_mask: Option<&Bound<'py, PyAny>>,
    missing_value: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i32)] fallback_radius: i32,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] fill_value: f64,
    missing_mode: &str,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let missing_value = extract_opt_f64_allow_nonfinite(missing_value, "missing_value")?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    let parsed_polar = PolarMode::parse(polar_mode).map_err(error_to_py)?;
    let (parsed_method, mono, kslw, fb_rad) =
        parse_masked_options(method, monotonic, kslwide, fallback_radius)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();

    let src_mask_b = borrow_optional_bool_mask_1d(py, source_mask, grid.npoints, "source_mask")?;
    let tgt_mask_b = borrow_optional_bool_mask_1d(py, target_mask, tgt_lats.len(), "target_mask")?;
    let opts = MaskedApplyOptions {
        source_mask: src_mask_b.as_ref().map(|m| m.as_slice()),
        target_mask: tgt_mask_b.as_ref().map(|m| m.as_slice()),
        missing_value,
        fallback_radius: fb_rad,
        fill_value,
        missing_mode: miss_enum,
    };

    dispatch_f32_f64!(
        is_f32_ndim(py, values, 1),
        run_horizontal_masked_regular_typed,
        (
            py,
            values,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            kslw,
            parsed_polar,
            opts,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_horizontal_masked_regular_batch_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    grid: SourceRowGrid,
    src_lats: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    parsed_method: InterpolationMethod,
    mono: MonotonicMode,
    kslw: usize,
    parsed_polar: PolarMode,
    source_mask: Option<&Bound<'py, PyAny>>,
    tgt_mask_slice: Option<&[bool]>,
    missing_value: Option<f64>,
    fb_rad: usize,
    fill_value: f64,
    miss_enum: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_2d_c::<T>(py, values, "array", T::DTYPE_NAME)?;
    let (nfields, nsrc) = vals_b.shape();
    validate_batch_fields(&grid, nfields, nsrc)?;
    let src_mask_b =
        borrow_optional_bool_mask_batch(py, source_mask, nfields, nsrc, "source_mask")?;
    let opts = MaskedApplyOptions {
        source_mask: src_mask_b.as_ref().map(|m| m.as_slice()),
        target_mask: tgt_mask_slice,
        missing_value,
        fallback_radius: fb_rad,
        fill_value,
        missing_mode: miss_enum,
    };
    let vals = vals_b.as_slice();
    let out = detach_scoped(py, move || {
        horizontal_masked_kernel_batch_field_major_for_grid_with_polar_mode(
            vals,
            nfields,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            kslw,
            parsed_polar,
            opts,
        )
    })
    .map_err(error_to_py)?;
    into_c_pyarray2(py, out, nfields, tgt_lats.len())
}

/// Call authentic OpenIFS CY49R1 mask-aware horizontal interpolation for a C-contiguous
/// field-major batch `(nfields, nsrc) -> (nfields, ntarget)`.
#[pyfunction]
#[pyo3(signature = (
    values,
    nloen,
    source_lats,
    target_lats,
    target_lons,
    method="bilinear",
    monotonic=None,
    kslwide=1,
    source_mask=None,
    target_mask=None,
    missing_value=None,
    fallback_radius=0,
    fill_value=f64::NAN,
    missing_mode="renormalize",
    polar_mode="slextpol"
))]
#[allow(clippy::too_many_arguments)]
fn horizontal_masked_regular_kernel_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i32)] kslwide: i32,
    source_mask: Option<&Bound<'py, PyAny>>,
    target_mask: Option<&Bound<'py, PyAny>>,
    missing_value: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i32)] fallback_radius: i32,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] fill_value: f64,
    missing_mode: &str,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let missing_value = extract_opt_f64_allow_nonfinite(missing_value, "missing_value")?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    let parsed_polar = PolarMode::parse(polar_mode).map_err(error_to_py)?;
    let (parsed_method, mono, kslw, fb_rad) =
        parse_masked_options(method, monotonic, kslwide, fallback_radius)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();
    let tgt_mask_b = borrow_optional_bool_mask_1d(py, target_mask, tgt_lats.len(), "target_mask")?;

    dispatch_f32_f64!(
        is_f32_ndim(py, values, 2),
        run_horizontal_masked_regular_batch_typed,
        (
            py,
            values,
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            kslw,
            parsed_polar,
            source_mask,
            tgt_mask_b.as_ref().map(|m| m.as_slice()),
            missing_value,
            fb_rad,
            fill_value,
            miss_enum,
        )
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn build_projection_spec(
    projection: &str,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    x0: f64,
    y0: f64,
    lat1: Option<&Bound<'_, PyAny>>,
    lat2: Option<&Bound<'_, PyAny>>,
    lat0: f64,
    lon0: f64,
    lat_ts: f64,
    north_pole: bool,
    south_pole_lat: f64,
    south_pole_lon: f64,
    angle_of_rotation: f64,
    rlat_start: f64,
    rlon_start: f64,
    dlat: f64,
    dlon: f64,
    earth_radius: f64,
    altitude: f64,
    sweep_axis: &str,
    semi_major_axis: Option<&Bound<'_, PyAny>>,
    semi_minor_axis: Option<&Bound<'_, PyAny>>,
    k0: f64,
) -> PyResult<ProjectionSpec> {
    let lat1 = extract_opt_f64(lat1, "lat1")?;
    let lat2 = extract_opt_f64(lat2, "lat2")?;
    let semi_major_axis = extract_opt_f64(semi_major_axis, "semi_major_axis")?;
    let semi_minor_axis = extract_opt_f64(semi_minor_axis, "semi_minor_axis")?;
    let lower = projection.trim().to_ascii_lowercase().replace('-', "_");
    let eff_a = semi_major_axis.unwrap_or(earth_radius);
    let eff_b = semi_minor_axis.unwrap_or(eff_a);
    match lower.as_str() {
        "lambert" | "lambert_conformal" | "lcc" | "lambert_lam" => {
            validate_unrotated_lambert_south_pole(south_pole_lat, south_pole_lon)
                .map_err(error_to_py)?;
            let l1 = lat1.unwrap_or(lat0);
            let l2 = lat2.unwrap_or(l1);
            Ok(ProjectionSpec::LambertConformal {
                lat1_deg: l1,
                lat2_deg: l2,
                lat0_deg: lat0,
                lon0_deg: lon0,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                semi_major_axis: eff_a,
                semi_minor_axis: eff_b,
            })
        }
        "mercator" | "merc" => Ok(ProjectionSpec::Mercator {
            lat_ts_deg: lat_ts,
            lat0_deg: lat0,
            lon0_deg: lon0,
            nx,
            ny,
            dx,
            dy,
            x0,
            y0,
            semi_major_axis: eff_a,
            semi_minor_axis: eff_b,
        }),
        "polar_stereographic" | "polar" | "stereographic" | "ps" => {
            Ok(ProjectionSpec::PolarStereographic {
                north_pole,
                lat_ts_deg: lat_ts,
                lon0_deg: lon0,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                semi_major_axis: eff_a,
                semi_minor_axis: eff_b,
            })
        }
        "rotated_latlon" | "rotated_ll" | "rotated" => Ok(ProjectionSpec::RotatedLatLon {
            south_pole_lat_deg: south_pole_lat,
            south_pole_lon_deg: south_pole_lon,
            angle_of_rotation_deg: angle_of_rotation,
            rlat_start_deg: rlat_start,
            rlon_start_deg: rlon_start,
            dlat_deg: dlat,
            dlon_deg: dlon,
            nx,
            ny,
        }),
        "laea" | "lambert_azimuthal_equal_area" => Ok(ProjectionSpec::Laea {
            lat0_deg: lat0,
            lon0_deg: lon0,
            nx,
            ny,
            dx,
            dy,
            x0,
            y0,
            semi_major_axis: eff_a,
            semi_minor_axis: eff_b,
        }),
        "space_view" | "geostationary" | "geos" => {
            let sweep = match sweep_axis.trim().to_ascii_lowercase().as_str() {
                "x" => SpaceViewSweep::X,
                "y" => SpaceViewSweep::Y,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported sweep_axis '{sweep_axis}' (expected 'x' or 'y')"
                    )));
                }
            };
            Ok(ProjectionSpec::SpaceView {
                sat_lon_deg: lon0,
                sat_lat_deg: lat0,
                altitude,
                sweep_axis: sweep,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                semi_major_axis: eff_a,
                semi_minor_axis: eff_b,
            })
        }
        "transverse_mercator" | "tmerc" => Ok(ProjectionSpec::TransverseMercator {
            lat0_deg: lat0,
            lon0_deg: lon0,
            k0,
            nx,
            ny,
            dx,
            dy,
            x0,
            y0,
            semi_major_axis: eff_a,
            semi_minor_axis: eff_b,
        }),
        "albers" | "aea" | "albers_equal_area" => {
            let l1 = lat1.unwrap_or(lat0);
            let l2 = lat2.unwrap_or(l1);
            Ok(ProjectionSpec::Albers {
                lat1_deg: l1,
                lat2_deg: l2,
                lat0_deg: lat0,
                lon0_deg: lon0,
                nx,
                ny,
                dx,
                dy,
                x0,
                y0,
                semi_major_axis: eff_a,
                semi_minor_axis: eff_b,
            })
        }
        _ => Err(PyValueError::new_err(format!(
            "unsupported projection '{projection}' (expected 'lambert_conformal', 'lambert_lam', 'mercator', 'polar_stereographic', 'rotated_latlon', 'laea', 'space_view', 'transverse_mercator', or 'albers')"
        ))),
    }
}

fn extract_horizontal_surface_bundle(
    py: Python<'_>,
    constants: Option<&Bound<'_, PyAny>>,
    surface_constants: Option<&Bound<'_, PyAny>>,
    moist_constants: Option<&Bound<'_, PyAny>>,
) -> PyResult<(
    Option<ThermodynamicConstants>,
    Option<RustHorizontalSurfaceConstants>,
)> {
    let tc = crate::constants::extract_constants(py, constants)?;
    #[cfg(feature = "physics")]
    let hsc = {
        let sc = crate::physics::extract_surface_constants(py, surface_constants)?;
        let mc = crate::physics::extract_moist_constants(py, moist_constants)?;
        if sc.is_some() || mc.is_some() {
            let s = sc.unwrap_or_default();
            let m = mc.unwrap_or_default();
            let h = RustHorizontalSurfaceConstants {
                von_karman: s.kappa,
                louis_b: s.louis_b,
                louis_c: s.louis_c,
                louis_d: s.louis_d,
                es_triple_point: m.es_triple_point,
                r3les: m.r3les,
                r4les: m.r4les,
                r3ies: m.r3ies,
                r4ies: m.r4ies,
                rtice_offset: m.rtice_offset,
            };
            h.validate().map_err(error_to_py)?;
            (!h.is_default()).then_some(h)
        } else {
            None
        }
    };
    #[cfg(not(feature = "physics"))]
    let hsc = {
        let has_sc = surface_constants.is_some_and(|obj| !obj.is_none());
        let has_mc = moist_constants.is_some_and(|obj| !obj.is_none());
        if has_sc || has_mc {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "surface_constants and moist_constants require the 'physics' feature",
            ));
        }
        None
    };
    Ok((tc, hsc))
}

#[allow(clippy::too_many_arguments)]
fn run_correct_surface_orography_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    source_orography: &Bound<'py, PyAny>,
    target_orography: &Bound<'py, PyAny>,
    sp: Option<&Bound<'py, PyAny>>,
    t2m: Option<&Bound<'py, PyAny>>,
    ts: Option<&Bound<'py, PyAny>>,
    q2m: Option<&Bound<'py, PyAny>>,
    rh2m: Option<&Bound<'py, PyAny>>,
    opts: OrographyCorrectionOptions,
    tc: Option<ThermodynamicConstants>,
    hsc: Option<RustHorizontalSurfaceConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let src_b = borrow_nd_c::<T>(py, source_orography, "values", T::DTYPE_NAME)?;
    let tgt_b = borrow_nd_c::<T>(py, target_orography, "values", T::DTYPE_NAME)?;
    let shape = src_b.shape();
    let sp_b = borrow_opt_nd_c::<T>(py, sp, "values", T::DTYPE_NAME)?;
    let t2m_b = borrow_opt_nd_c::<T>(py, t2m, "values", T::DTYPE_NAME)?;
    let ts_b = borrow_opt_nd_c::<T>(py, ts, "values", T::DTYPE_NAME)?;
    let q2m_b = borrow_opt_nd_c::<T>(py, q2m, "values", T::DTYPE_NAME)?;
    let rh2m_b = borrow_opt_nd_c::<T>(py, rh2m, "values", T::DTYPE_NAME)?;

    let src_s = src_b.as_slice();
    let tgt_s = tgt_b.as_slice();
    let sp_s = sp_b.as_ref().map(|b| b.as_slice());
    let t2m_s = t2m_b.as_ref().map(|b| b.as_slice());
    let ts_s = ts_b.as_ref().map(|b| b.as_slice());
    let q2m_s = q2m_b.as_ref().map(|b| b.as_slice());
    let rh2m_s = rh2m_b.as_ref().map(|b| b.as_slice());

    let out = detach_scoped(py, move || {
        rs_correct_surface_orography_with_constants(
            src_s,
            tgt_s,
            sp_s,
            t2m_s,
            ts_s,
            q2m_s,
            rh2m_s,
            opts,
            tc.as_ref(),
            hsc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let dict = PyDict::new(py);
    if let Some(v) = out.sp {
        dict.set_item("sp", into_c_pyarray_nd(py, v, shape)?)?;
    }
    if let Some(v) = out.t2m {
        dict.set_item("t2m", into_c_pyarray_nd(py, v, shape)?)?;
    }
    if let Some(v) = out.ts {
        dict.set_item("ts", into_c_pyarray_nd(py, v, shape)?)?;
    }
    if let Some(v) = out.q2m {
        dict.set_item("q2m", into_c_pyarray_nd(py, v, shape)?)?;
    }
    if let Some(v) = out.rh2m {
        dict.set_item("rh2m", into_c_pyarray_nd(py, v, shape)?)?;
    }
    Ok(dict)
}

/// Apply OpenIFS CY49R1 surface/screen-level orography-difference corrections (`fpcorphy`/`fpps`/`fpsaturcap`).
#[pyfunction]
#[pyo3(signature = (
    source_orography,
    target_orography,
    sp=None,
    t2m=None,
    ts=None,
    q2m=None,
    rh2m=None,
    lapse_rate=RDTDZ1,
    orography_is_geopotential=true,
    water_only=false,
    clip_humidity=true,
    rh_percent=false,
    constants=None,
    surface_constants=None,
    moist_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn correct_surface_orography<'py>(
    py: Python<'py>,
    source_orography: &Bound<'py, PyAny>,
    target_orography: &Bound<'py, PyAny>,
    sp: Option<&Bound<'py, PyAny>>,
    t2m: Option<&Bound<'py, PyAny>>,
    ts: Option<&Bound<'py, PyAny>>,
    q2m: Option<&Bound<'py, PyAny>>,
    rh2m: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lapse_rate: f64,
    orography_is_geopotential: bool,
    water_only: bool,
    clip_humidity: bool,
    rh_percent: bool,
    constants: Option<&Bound<'py, PyAny>>,
    surface_constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (tc, hsc) =
        extract_horizontal_surface_bundle(py, constants, surface_constants, moist_constants)?;
    let opts = OrographyCorrectionOptions {
        lapse_rate,
        orography_is_geopotential,
        water_only,
        clip_humidity,
        rh_percent,
    };

    let use_f32 = sp
        .filter(|v| !v.is_none())
        .or_else(|| t2m.filter(|v| !v.is_none()))
        .or_else(|| ts.filter(|v| !v.is_none()))
        .or_else(|| q2m.filter(|v| !v.is_none()))
        .or_else(|| rh2m.filter(|v| !v.is_none()))
        .map(|o| is_f32_ndarray(py, o))
        .unwrap_or_else(|| is_f32_ndarray(py, source_orography));

    dispatch_f32_f64!(
        use_f32,
        run_correct_surface_orography_typed,
        (
            py,
            source_orography,
            target_orography,
            sp,
            t2m,
            ts,
            q2m,
            rh2m,
            opts,
            tc,
            hsc,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_clip_physical_field_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    kind: PhysicalFieldKind,
    lsm: Option<&Bound<'py, PyAny>>,
    surface_temperature: Option<&Bound<'py, PyAny>>,
    min_val: Option<f64>,
    max_val: Option<f64>,
    sea_val: Option<f64>,
    threshold: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let lsm_b = borrow_opt_nd_c::<T>(py, lsm, "values", T::DTYPE_NAME)?;
    let ts_b = borrow_opt_nd_c::<T>(py, surface_temperature, "values", T::DTYPE_NAME)?;
    let vals_s = vals_b.as_slice();
    let opts = ClipFieldOptions {
        lsm: lsm_b.as_ref().map(|b| b.as_slice()),
        surface_temperature: ts_b.as_ref().map(|b| b.as_slice()),
        min_val,
        max_val,
        sea_val,
        threshold,
    };
    let out = detach_scoped(py, move || rs_clip_physical_field(vals_s, kind, opts))
        .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, vals_b.shape())
}

/// Apply authentic OpenIFS CY49R1 physical bounds & land/sea consistency clipping (`fpcordyn`/`fpcorphy`/`fphor12`).
#[pyfunction]
#[pyo3(signature = (
    values,
    field_kind,
    lsm=None,
    surface_temperature=None,
    min_val=None,
    max_val=None,
    sea_val=None,
    threshold=None
))]
#[allow(clippy::too_many_arguments)]
fn clip_physical_field<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    field_kind: &str,
    lsm: Option<&Bound<'py, PyAny>>,
    surface_temperature: Option<&Bound<'py, PyAny>>,
    min_val: Option<&Bound<'py, PyAny>>,
    max_val: Option<&Bound<'py, PyAny>>,
    sea_val: Option<&Bound<'py, PyAny>>,
    threshold: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let min_val = extract_opt_f64_allow_nonfinite(min_val, "min_val")?;
    let max_val = extract_opt_f64_allow_nonfinite(max_val, "max_val")?;
    let sea_val = extract_opt_f64_allow_nonfinite(sea_val, "sea_val")?;
    let threshold = extract_opt_f64_allow_nonfinite(threshold, "threshold")?;
    let kind = PhysicalFieldKind::parse(field_kind).map_err(error_to_py)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        run_clip_physical_field_typed,
        (
            py,
            values,
            kind,
            lsm,
            surface_temperature,
            min_val,
            max_val,
            sea_val,
            threshold,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_fphor12_clip_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    mode: Fphor12Mode,
    lsm: Option<&Bound<'py, PyAny>>,
    psea: Option<&Bound<'py, PyAny>>,
    pmin: Option<&Bound<'py, PyAny>>,
    pmax: Option<&Bound<'py, PyAny>>,
    pscal: Option<&Bound<'py, PyAny>>,
    ptt: Option<&Bound<'py, PyAny>>,
    default_lsm: f64,
    default_sea: f64,
    default_min: f64,
    default_max: f64,
    default_scale: f64,
    default_threshold: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let vals_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let lsm_b = borrow_opt_nd_c::<T>(py, lsm, "values", T::DTYPE_NAME)?;
    let sea_b = borrow_opt_nd_c::<T>(py, psea, "values", T::DTYPE_NAME)?;
    let min_b = borrow_opt_nd_c::<T>(py, pmin, "values", T::DTYPE_NAME)?;
    let max_b = borrow_opt_nd_c::<T>(py, pmax, "values", T::DTYPE_NAME)?;
    let sc_b = borrow_opt_nd_c::<T>(py, pscal, "values", T::DTYPE_NAME)?;
    let tt_b = borrow_opt_nd_c::<T>(py, ptt, "values", T::DTYPE_NAME)?;
    let vals_s = vals_b.as_slice();
    let lsm_s = lsm_b.as_ref().map(|b| b.as_slice());
    let sea_s = sea_b.as_ref().map(|b| b.as_slice());
    let min_s = min_b.as_ref().map(|b| b.as_slice());
    let max_s = max_b.as_ref().map(|b| b.as_slice());
    let sc_s = sc_b.as_ref().map(|b| b.as_slice());
    let tt_s = tt_b.as_ref().map(|b| b.as_slice());
    let out = detach_scoped(py, move || {
        rs_fphor12_clip(
            vals_s,
            mode,
            lsm_s,
            sea_s,
            min_s,
            max_s,
            sc_s,
            tt_s,
            default_lsm,
            default_sea,
            default_min,
            default_max,
            default_scale,
            default_threshold,
        )
    })
    .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, vals_b.shape())
}

/// Direct OpenIFS CY49R1 `FPHOR12` corrector (`KORR = 1..7`, `fphor12.F90`).
#[pyfunction]
#[pyo3(signature = (
    values,
    korr,
    lsm=None,
    psea=None,
    pmin=None,
    pmax=None,
    pscal=None,
    ptt=None,
    default_lsm=1.0,
    default_sea=0.0,
    default_min=0.0,
    default_max=f64::INFINITY,
    default_scale=1.0,
    default_threshold=0.0
))]
#[allow(clippy::too_many_arguments)]
fn fphor12_clip<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    korr: crate::ffi::StrictI32,
    lsm: Option<&Bound<'py, PyAny>>,
    psea: Option<&Bound<'py, PyAny>>,
    pmin: Option<&Bound<'py, PyAny>>,
    pmax: Option<&Bound<'py, PyAny>>,
    pscal: Option<&Bound<'py, PyAny>>,
    ptt: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_lsm: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_sea: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_min: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_max: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_scale: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_threshold: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let korr = korr.0;
    let mode = Fphor12Mode::from_korr(korr).map_err(error_to_py)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        run_fphor12_clip_typed,
        (
            py,
            values,
            mode,
            lsm,
            psea,
            pmin,
            pmax,
            pscal,
            ptt,
            default_lsm,
            default_sea,
            default_min,
            default_max,
            default_scale,
            default_threshold,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn run_diagnose_surface_achmt_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t_low: &Bound<'py, PyAny>,
    q_low: &Bound<'py, PyAny>,
    u_low: &Bound<'py, PyAny>,
    v_low: &Bound<'py, PyAny>,
    ts: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    z0h: &Bound<'py, PyAny>,
    z_low: Option<&Bound<'py, PyAny>>,
    p_surf: Option<&Bound<'py, PyAny>>,
    opts: AchmtOptions,
    tc: Option<ThermodynamicConstants>,
    hsc: Option<RustHorizontalSurfaceConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let tl_b = borrow_nd_c::<T>(py, t_low, "values", T::DTYPE_NAME)?;
    let shape = tl_b.shape();
    let ql_b = borrow_nd_c::<T>(py, q_low, "values", T::DTYPE_NAME)?;
    let ul_b = borrow_nd_c::<T>(py, u_low, "values", T::DTYPE_NAME)?;
    let vl_b = borrow_nd_c::<T>(py, v_low, "values", T::DTYPE_NAME)?;
    let ts_b = borrow_nd_c::<T>(py, ts, "values", T::DTYPE_NAME)?;
    let qs_b = borrow_nd_c::<T>(py, qs, "values", T::DTYPE_NAME)?;
    let zm_b = borrow_nd_c::<T>(py, z0m, "values", T::DTYPE_NAME)?;
    let zh_b = borrow_nd_c::<T>(py, z0h, "values", T::DTYPE_NAME)?;
    let zl_b = borrow_opt_nd_c::<T>(py, z_low, "values", T::DTYPE_NAME)?;
    let ps_b = borrow_opt_nd_c::<T>(py, p_surf, "values", T::DTYPE_NAME)?;

    let (tl_s, ql_s, ul_s, vl_s) = (
        tl_b.as_slice(),
        ql_b.as_slice(),
        ul_b.as_slice(),
        vl_b.as_slice(),
    );
    let (ts_s, qs_s, zm_s, zh_s) = (
        ts_b.as_slice(),
        qs_b.as_slice(),
        zm_b.as_slice(),
        zh_b.as_slice(),
    );
    let zl_s = zl_b.as_ref().map(|b| b.as_slice());
    let ps_s = ps_b.as_ref().map(|b| b.as_slice());

    let out = detach_scoped(py, move || {
        rs_diagnose_surface_achmt_with_constants(
            tl_s,
            ql_s,
            ul_s,
            vl_s,
            ts_s,
            qs_s,
            zm_s,
            zh_s,
            zl_s,
            ps_s,
            opts,
            tc.as_ref(),
            hsc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let dict = PyDict::new(py);
    dict.set_item("t2m", into_c_pyarray_nd(py, out.t2m, shape)?)?;
    dict.set_item("q2m", into_c_pyarray_nd(py, out.q2m, shape)?)?;
    dict.set_item("rh2m", into_c_pyarray_nd(py, out.rh2m, shape)?)?;
    dict.set_item("u10m", into_c_pyarray_nd(py, out.u10m, shape)?)?;
    dict.set_item("v10m", into_c_pyarray_nd(py, out.v10m, shape)?)?;
    dict.set_item(
        "wind_speed_10m",
        into_c_pyarray_nd(py, out.wind_speed_10m, shape)?,
    )?;
    Ok(dict)
}

/// Diagnose screen-level 2 m (`t2m`, `q2m`, `rh2m`) and 10 m (`u10m`, `v10m`, `wind_speed_10m`)
/// via OpenIFS/ARPEGE `FPACHMT` Louis–Geleyn–Monin–Obukhov surface-layer similarity.
#[pyfunction]
#[pyo3(signature = (
    t_low,
    q_low,
    u_low,
    v_low,
    ts,
    qs,
    z0m,
    z0h,
    z_low=None,
    p_surf=None,
    screen_height_t=2.0,
    screen_height_u=10.0,
    default_z_low=10.0,
    default_p_surf=101325.0,
    water_only=false,
    constants=None,
    surface_constants=None,
    moist_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_surface_achmt<'py>(
    py: Python<'py>,
    t_low: &Bound<'py, PyAny>,
    q_low: &Bound<'py, PyAny>,
    u_low: &Bound<'py, PyAny>,
    v_low: &Bound<'py, PyAny>,
    ts: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    z0h: &Bound<'py, PyAny>,
    z_low: Option<&Bound<'py, PyAny>>,
    p_surf: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] screen_height_t: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] screen_height_u: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_z_low: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_p_surf: f64,
    water_only: bool,
    constants: Option<&Bound<'py, PyAny>>,
    surface_constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (tc, hsc) =
        extract_horizontal_surface_bundle(py, constants, surface_constants, moist_constants)?;
    let opts = AchmtOptions {
        screen_height_t,
        screen_height_u,
        default_z_low,
        default_p_surf,
        water_only,
    };
    dispatch_f32_f64!(
        is_f32_ndarray(py, t_low),
        run_diagnose_surface_achmt_typed,
        (py, t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf, opts, tc, hsc)
    )
}

#[inline(never)]
fn sim_ref_max_output_shape(
    shape: &[usize],
    axis: isize,
) -> PyResult<(usize, usize, usize, Vec<usize>)> {
    if shape.is_empty() {
        return Err(PyValueError::new_err(
            "diagnose_sim_ref_max expects at least a 1D reflectivity array",
        ));
    }
    let ax = normalize_axis(axis, shape.len(), "diagnose_sim_ref_max")?;
    let n_outer: usize = shape[..ax].iter().copied().product();
    let nlev = shape[ax];
    let n_inner: usize = shape[ax + 1..].iter().copied().product();
    let mut out_shape = Vec::with_capacity(shape.len() - 1);
    out_shape.extend_from_slice(&shape[..ax]);
    out_shape.extend_from_slice(&shape[ax + 1..]);
    Ok((n_outer, nlev, n_inner, out_shape))
}

#[inline(never)]
fn run_diagnose_sim_ref_max_typed<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    reflectivity: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    orography: Option<&Bound<'py, PyAny>>,
    axis: isize,
    opts: SimRefMaxOptions,
) -> PyResult<Bound<'py, PyAny>> {
    let refl_b = borrow_nd_c::<T>(py, reflectivity, "reflectivity", T::DTYPE_NAME)?;
    let geo_b = borrow_nd_c::<T>(py, geopotential, "geopotential", T::DTYPE_NAME)?;
    if geo_b.shape() != refl_b.shape() {
        return Err(PyValueError::new_err(format!(
            "geopotential shape {:?} must match reflectivity shape {:?}",
            geo_b.shape(),
            refl_b.shape()
        )));
    }
    let orog_b = borrow_opt_nd_c::<T>(py, orography, "orography", T::DTYPE_NAME)?;
    let (n_outer, nlev, n_inner, out_shape) = sim_ref_max_output_shape(refl_b.shape(), axis)?;
    if let Some(ref b) = orog_b {
        let o_shape = b.shape();
        let ok = b.as_slice().len() == 1
            || o_shape == out_shape.as_slice()
            || (o_shape.len() <= out_shape.len() && out_shape.ends_with(o_shape));
        if !ok {
            return Err(PyValueError::new_err(format!(
                "orography shape {:?} must match or be a trailing suffix of output shape {:?}",
                o_shape, out_shape
            )));
        }
    }
    let refl_s = refl_b.as_slice();
    let geo_s = geo_b.as_slice();
    let orog_s = orog_b.as_ref().map(|b| b.as_slice());

    let out = detach_scoped(py, move || {
        rs_diagnose_sim_ref_max(refl_s, geo_s, orog_s, n_outer, nlev, n_inner, opts)
    })
    .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, &out_shape)
}

/// Diagnose column-wise simulated maximum radar reflectivity (`GPPSIMRX` + `FPCORDYN` `SREX` clamping).
#[pyfunction]
#[pyo3(signature = (
    reflectivity,
    geopotential,
    orography=None,
    max_height_m=3000.0,
    gravity=9.80665,
    geopotential_is_geopotential=true,
    orography_is_geopotential=true,
    clip_non_negative=true,
    min_val=0.0,
    axis=-1
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_sim_ref_max<'py>(
    py: Python<'py>,
    reflectivity: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    orography: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] max_height_m: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] gravity: f64,
    geopotential_is_geopotential: bool,
    orography_is_geopotential: bool,
    clip_non_negative: bool,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] min_val: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = SimRefMaxOptions {
        max_height_m,
        gravity,
        geopotential_is_geopotential,
        orography_is_geopotential,
        clip_non_negative,
        min_val,
    };
    dispatch_f32_f64!(
        is_f32_ndarray(py, reflectivity),
        run_diagnose_sim_ref_max_typed,
        (py, reflectivity, geopotential, orography, axis, opts)
    )
}

const SIM_REFL_FIELDS: &[&str] = &[
    "rd",
    "rv",
    "rtt",
    "rho_liq",
    "eq_ice",
    "graupel_water_frac",
    "ice_conc_fixed",
    "rain_c0",
    "rain_exp_x",
    "rain_b",
    "rain_alpha",
    "rain_nu",
    "ice_a",
    "ice_b",
    "ice_alpha",
    "ice_nu",
    "snow_a",
    "snow_b",
    "snow_c0",
    "snow_cx",
    "snow_alpha",
    "snow_nu",
    "graupel_a",
    "graupel_b",
    "graupel_c0",
    "graupel_cx",
    "graupel_alpha",
    "graupel_nu",
    "q_min_rain",
    "q_min_ice",
    "q_min_snow",
    "q_min_graupel",
    "lambda_thresh",
    "mmh_scale",
    "mmh_exp",
    "dbz_floor_refl",
    "ze_scale_mm6",
];

#[inline(never)]
fn parse_sim_reflectivity_config(
    py: Python<'_>,
    config: Option<&Bound<'_, PyAny>>,
) -> PyResult<SimReflectivityConfig> {
    let mut cfg = SimReflectivityConfig::default();
    let Some(obj) = config.filter(|v| !v.is_none()) else {
        return Ok(cfg);
    };
    let items = extract_mapping_items(py, obj, "SimReflectivityConfig")?;
    for (k, v) in items {
        let val = extract_opt_f64(Some(&v), &k)?.ok_or_else(|| {
            PyValueError::new_err(format!("SimReflectivityConfig.{k} must not be None"))
        })?;
        match k.as_str() {
            "rd" => cfg.rd = val,
            "rv" => cfg.rv = val,
            "rtt" => cfg.rtt = val,
            "rho_liq" => cfg.rho_liq = val,
            "eq_ice" => cfg.eq_ice = val,
            "graupel_water_frac" => cfg.graupel_water_frac = val,
            "ice_conc_fixed" => cfg.ice_conc_fixed = val,
            "rain_c0" => cfg.rain_c0 = val,
            "rain_exp_x" => cfg.rain_exp_x = val,
            "rain_b" => cfg.rain_b = val,
            "rain_alpha" => cfg.rain_alpha = val,
            "rain_nu" => cfg.rain_nu = val,
            "ice_a" => cfg.ice_a = val,
            "ice_b" => cfg.ice_b = val,
            "ice_alpha" => cfg.ice_alpha = val,
            "ice_nu" => cfg.ice_nu = val,
            "snow_a" => cfg.snow_a = val,
            "snow_b" => cfg.snow_b = val,
            "snow_c0" => cfg.snow_c0 = val,
            "snow_cx" => cfg.snow_cx = val,
            "snow_alpha" => cfg.snow_alpha = val,
            "snow_nu" => cfg.snow_nu = val,
            "graupel_a" => cfg.graupel_a = val,
            "graupel_b" => cfg.graupel_b = val,
            "graupel_c0" => cfg.graupel_c0 = val,
            "graupel_cx" => cfg.graupel_cx = val,
            "graupel_alpha" => cfg.graupel_alpha = val,
            "graupel_nu" => cfg.graupel_nu = val,
            "q_min_rain" => cfg.q_min_rain = val,
            "q_min_ice" => cfg.q_min_ice = val,
            "q_min_snow" => cfg.q_min_snow = val,
            "q_min_graupel" => cfg.q_min_graupel = val,
            "lambda_thresh" => cfg.lambda_thresh = val,
            "mmh_scale" => cfg.mmh_scale = val,
            "mmh_exp" => cfg.mmh_exp = val,
            "dbz_floor_refl" => cfg.dbz_floor_refl = val,
            "ze_scale_mm6" => cfg.ze_scale_mm6 = val,
            _ => {
                return Err(unknown_key_err(
                    "SimReflectivityConfig",
                    &k,
                    SIM_REFL_FIELDS,
                ))
            }
        }
    }
    cfg.validate().map_err(error_to_py)?;
    Ok(cfg)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_diagnose_simulated_reflectivity_typed<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    cloud_liquid: Option<&Bound<'py, PyAny>>,
    rain: Option<&Bound<'py, PyAny>>,
    cloud_ice: Option<&Bound<'py, PyAny>>,
    snow: Option<&Bound<'py, PyAny>>,
    graupel: Option<&Bound<'py, PyAny>>,
    r_moist: Option<&Bound<'py, PyAny>>,
    compute_mmh: bool,
    compute_dbz: bool,
    config: SimReflectivityConfig,
) -> PyResult<Bound<'py, PyDict>> {
    let t_b = borrow_nd_c::<T>(py, temperature, "temperature", T::DTYPE_NAME)?;
    let shape = t_b.shape();
    let p_b = borrow_nd_c::<T>(py, pressure, "pressure", T::DTYPE_NAME)?;
    let q_b = borrow_opt_nd_c::<T>(py, specific_humidity, "specific_humidity", T::DTYPE_NAME)?;
    let ql_b = borrow_opt_nd_c::<T>(py, cloud_liquid, "cloud_liquid", T::DTYPE_NAME)?;
    let qr_b = borrow_opt_nd_c::<T>(py, rain, "rain", T::DTYPE_NAME)?;
    let qi_b = borrow_opt_nd_c::<T>(py, cloud_ice, "cloud_ice", T::DTYPE_NAME)?;
    let qs_b = borrow_opt_nd_c::<T>(py, snow, "snow", T::DTYPE_NAME)?;
    let qg_b = borrow_opt_nd_c::<T>(py, graupel, "graupel", T::DTYPE_NAME)?;
    let rm_b = borrow_opt_nd_c::<T>(py, r_moist, "r_moist", T::DTYPE_NAME)?;

    if p_b.shape() != shape {
        return Err(PyValueError::new_err(format!(
            "pressure shape {:?} must match temperature shape {shape:?}",
            p_b.shape()
        )));
    }
    for (name, opt) in [
        ("specific_humidity", &q_b),
        ("cloud_liquid", &ql_b),
        ("rain", &qr_b),
        ("cloud_ice", &qi_b),
        ("snow", &qs_b),
        ("graupel", &qg_b),
        ("r_moist", &rm_b),
    ] {
        if let Some(b) = opt {
            if b.shape() != shape {
                return Err(PyValueError::new_err(format!(
                    "{name} shape {:?} must match temperature shape {shape:?}",
                    b.shape()
                )));
            }
        }
    }

    let t_s = t_b.as_slice();
    let p_s = p_b.as_slice();
    let q_s = q_b.as_ref().map(|b| b.as_slice());
    let ql_s = ql_b.as_ref().map(|b| b.as_slice());
    let qr_s = qr_b.as_ref().map(|b| b.as_slice());
    let qi_s = qi_b.as_ref().map(|b| b.as_slice());
    let qs_s = qs_b.as_ref().map(|b| b.as_slice());
    let qg_s = qg_b.as_ref().map(|b| b.as_slice());
    let rm_s = rm_b.as_ref().map(|b| b.as_slice());

    let (mmh_out, dbz_out) = detach_scoped(py, move || {
        rs_diagnose_simulated_reflectivity(
            t_s,
            p_s,
            q_s,
            ql_s,
            qr_s,
            qi_s,
            qs_s,
            qg_s,
            rm_s,
            compute_mmh,
            compute_dbz,
            config,
        )
    })
    .map_err(error_to_py)?;

    let dict = PyDict::new(py);
    if let Some(v) = mmh_out {
        dict.set_item("simr", into_c_pyarray_nd(py, v, shape)?)?;
    }
    if let Some(v) = dbz_out {
        dict.set_item("sredb", into_c_pyarray_nd(py, v, shape)?)?;
    }
    Ok(dict)
}

/// Diagnose 3D OpenIFS CY50R1 `GPPRS0D` density-corrected simulated radar reflectivities (`mm/h` and `dBZ`).
#[pyfunction]
#[pyo3(signature = (
    temperature,
    pressure,
    specific_humidity=None,
    cloud_liquid=None,
    rain=None,
    cloud_ice=None,
    snow=None,
    graupel=None,
    r_moist=None,
    compute_mmh=true,
    compute_dbz=true,
    config=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_simulated_reflectivity<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    cloud_liquid: Option<&Bound<'py, PyAny>>,
    rain: Option<&Bound<'py, PyAny>>,
    cloud_ice: Option<&Bound<'py, PyAny>>,
    snow: Option<&Bound<'py, PyAny>>,
    graupel: Option<&Bound<'py, PyAny>>,
    r_moist: Option<&Bound<'py, PyAny>>,
    compute_mmh: bool,
    compute_dbz: bool,
    config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let cfg = parse_sim_reflectivity_config(py, config)?;
    let dict = dispatch_f32_f64!(
        is_f32_ndarray(py, temperature),
        run_diagnose_simulated_reflectivity_typed,
        (
            py,
            temperature,
            pressure,
            specific_humidity,
            cloud_liquid,
            rain,
            cloud_ice,
            snow,
            graupel,
            r_moist,
            compute_mmh,
            compute_dbz,
            cfg,
        )
    )?;
    Ok(dict.into_any())
}

fn run_rotate_vector_field_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    cos_alpha: &Bound<'py, PyAny>,
    sin_alpha: &Bound<'py, PyAny>,
    inverse: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let u_b = borrow_nd_c::<T>(py, u, "values", T::DTYPE_NAME)?;
    let v_b = borrow_nd_c::<T>(py, v, "values", T::DTYPE_NAME)?;
    let c_b = borrow_nd_c::<T>(py, cos_alpha, "values", T::DTYPE_NAME)?;
    let s_b = borrow_nd_c::<T>(py, sin_alpha, "values", T::DTYPE_NAME)?;
    let shape = u_b.shape();
    let (us, vs, cs, ss) = (
        u_b.as_slice(),
        v_b.as_slice(),
        c_b.as_slice(),
        s_b.as_slice(),
    );
    let (uo, vo) = detach_scoped(py, move || rs_rotate_vector_field(us, vs, cs, ss, inverse))
        .map_err(error_to_py)?;
    Ok((
        into_c_pyarray_nd(py, uo, shape)?,
        into_c_pyarray_nd(py, vo, shape)?,
    ))
}

/// Rotate horizontal vector components `(u, v)` using OpenIFS `FPGEO`/`FPTENSOR` rotation cosines.
#[pyfunction]
#[pyo3(signature = (u, v, cos_alpha, sin_alpha, inverse=false))]
fn rotate_vector_field<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    cos_alpha: &Bound<'py, PyAny>,
    sin_alpha: &Bound<'py, PyAny>,
    inverse: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    dispatch_f32_f64!(
        is_f32_ndarray(py, u),
        run_rotate_vector_field_typed,
        (py, u, v, cos_alpha, sin_alpha, inverse)
    )
}

fn run_rotate_tensor_field_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t11: &Bound<'py, PyAny>,
    t12: &Bound<'py, PyAny>,
    t22: &Bound<'py, PyAny>,
    cos_alpha: &Bound<'py, PyAny>,
    sin_alpha: &Bound<'py, PyAny>,
    inverse: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let a_b = borrow_nd_c::<T>(py, t11, "values", T::DTYPE_NAME)?;
    let b_b = borrow_nd_c::<T>(py, t12, "values", T::DTYPE_NAME)?;
    let d_b = borrow_nd_c::<T>(py, t22, "values", T::DTYPE_NAME)?;
    let c_b = borrow_nd_c::<T>(py, cos_alpha, "values", T::DTYPE_NAME)?;
    let s_b = borrow_nd_c::<T>(py, sin_alpha, "values", T::DTYPE_NAME)?;
    let shape = a_b.shape();
    let (as_, bs_, ds_, cs, ss) = (
        a_b.as_slice(),
        b_b.as_slice(),
        d_b.as_slice(),
        c_b.as_slice(),
        s_b.as_slice(),
    );
    let (o11, o12, o22) = detach_scoped(py, move || {
        rs_rotate_tensor_field(as_, bs_, ds_, cs, ss, inverse)
    })
    .map_err(error_to_py)?;
    Ok((
        into_c_pyarray_nd(py, o11, shape)?,
        into_c_pyarray_nd(py, o12, shape)?,
        into_c_pyarray_nd(py, o22, shape)?,
    ))
}

/// Rotate symmetric 2nd-order horizontal tensor `(t11, t12, t22)` via `T' = R T R^T` (`FPTENSOR`).
#[pyfunction]
#[pyo3(signature = (t11, t12, t22, cos_alpha, sin_alpha, inverse=false))]
fn rotate_tensor_field<'py>(
    py: Python<'py>,
    t11: &Bound<'py, PyAny>,
    t12: &Bound<'py, PyAny>,
    t22: &Bound<'py, PyAny>,
    cos_alpha: &Bound<'py, PyAny>,
    sin_alpha: &Bound<'py, PyAny>,
    inverse: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    dispatch_f32_f64!(
        is_f32_ndarray(py, t11),
        run_rotate_tensor_field_typed,
        (py, t11, t12, t22, cos_alpha, sin_alpha, inverse)
    )
}

/// Borrow two contiguous `float64` ND arrays, run a scoped projection transform, and wrap the pair.
fn run_projection_nd_pair<'py>(
    py: Python<'py>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    op: impl FnOnce(&[f64], &[f64]) -> fullpos_core::Result<(Vec<f64>, Vec<f64>)> + Send,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let first_b = borrow_nd_c::<f64>(py, first, "values", "float64")?;
    let second_b = borrow_nd_c::<f64>(py, second, "values", "float64")?;
    let shape = first_b.shape();
    let first_s = first_b.as_slice();
    let second_s = second_b.as_slice();
    let (out_a, out_b) = detach_scoped(py, move || op(first_s, second_s)).map_err(error_to_py)?;
    Ok((
        into_c_pyarray_nd(py, out_a, shape)?,
        into_c_pyarray_nd(py, out_b, shape)?,
    ))
}

/// Generate regional projection `#[pyfunction]` wrappers sharing `build_projection_spec` parameters.
macro_rules! define_projected_grid_pyfn {
    (
        $(#[$meta:meta])*
        $fn_name:ident <$lt:lifetime> ($arg1:ident, $arg2:ident) -> $ret:ty
        |$py:ident, $spec:ident, $a:ident, $b:ident| $body:block
    ) => {
        define_projected_grid_pyfn!(
            @emit
            $(#[$meta])*
            fn_name: $fn_name,
            lt: $lt,
            ret: $ret,
            sig_mid: ($arg1, $arg2, nx=1, ny=1,),
            fn_mid: (
                $arg1: &Bound<$lt, PyAny>,
                $arg2: &Bound<$lt, PyAny>,
                #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] nx: usize,
                #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] ny: usize,
            ),
            nx_ident: nx,
            ny_ident: ny,
            py: $py,
            spec: $spec,
            body: {
                let ($a, $b) = ($arg1, $arg2);
                $body
            }
        );
    };
    (
        $(#[$meta:meta])*
        $fn_name:ident <$lt:lifetime> () -> $ret:ty
        |$py:ident, $spec:ident, $nx:ident, $ny:ident| $body:block
    ) => {
        define_projected_grid_pyfn!(
            @emit
            $(#[$meta])*
            fn_name: $fn_name,
            lt: $lt,
            ret: $ret,
            sig_mid: (nx, ny,),
            fn_mid: (
                #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] nx: usize,
                #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] ny: usize,
            ),
            nx_ident: nx,
            ny_ident: ny,
            py: $py,
            spec: $spec,
            body: {
                let ($nx, $ny) = (nx, ny);
                $body
            }
        );
    };
    (
        @emit
        $(#[$meta:meta])*
        fn_name: $fn_name:ident,
        lt: $lt:lifetime,
        ret: $ret:ty,
        sig_mid: ($($sig_mid:tt)*),
        fn_mid: ($($fn_mid:tt)*),
        nx_ident: $nx_id:ident,
        ny_ident: $ny_id:ident,
        py: $py:ident,
        spec: $spec:ident,
        body: $body:block
    ) => {
        $(#[$meta])*
        #[pyfunction]
        #[pyo3(signature = (
            projection,
            $($sig_mid)*
            dx=0.0,
            dy=0.0,
            x0=0.0,
            y0=0.0,
            lat1=None,
            lat2=None,
            lat0=0.0,
            lon0=0.0,
            lat_ts=0.0,
            north_pole=true,
            south_pole_lat=-90.0,
            south_pole_lon=0.0,
            angle_of_rotation=0.0,
            rlat_start=0.0,
            rlon_start=0.0,
            dlat=0.0,
            dlon=0.0,
            earth_radius=RA,
            altitude=35_785_831.0,
            sweep_axis="y",
            semi_major_axis=None,
            semi_minor_axis=None,
            k0=1.0
        ))]
        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        fn $fn_name<$lt>(
            $py: Python<$lt>,
            projection: &str,
            $($fn_mid)*
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] dx: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] dy: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] x0: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] y0: f64,
            lat1: Option<&Bound<$lt, PyAny>>,
            lat2: Option<&Bound<$lt, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lat0: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lon0: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lat_ts: f64,
            north_pole: bool,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] south_pole_lat: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] south_pole_lon: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] angle_of_rotation: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] rlat_start: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] rlon_start: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] dlat: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] dlon: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] earth_radius: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] altitude: f64,
            sweep_axis: &str,
            semi_major_axis: Option<&Bound<$lt, PyAny>>,
            semi_minor_axis: Option<&Bound<$lt, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] k0: f64,
        ) -> PyResult<$ret> {
            let $spec = build_projection_spec(
                projection,
                $nx_id,
                $ny_id,
                dx,
                dy,
                x0,
                y0,
                lat1,
                lat2,
                lat0,
                lon0,
                lat_ts,
                north_pole,
                south_pole_lat,
                south_pole_lon,
                angle_of_rotation,
                rlat_start,
                rlon_start,
                dlat,
                dlon,
                earth_radius,
                altitude,
                sweep_axis,
                semi_major_axis,
                semi_minor_axis,
                k0,
            )?;
            $body
        }
    };
}

define_projected_grid_pyfn!(
    /// Evaluate 2D `(ny, nx)` geographic coordinates `(lats_deg, lons_deg)`, local rotation cosines
    /// `(cos_alpha, sin_alpha)`, and conformal `map_factor` for a regional projection grid.
    projected_grid_latlon_and_rotation<'py>() -> (
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
    )
    |py, spec, _nx, _ny| {
        let geom = detach_scoped(py, move || spec.grid_latlon_and_rotation()).map_err(error_to_py)?;
        Ok((
            into_c_pyarray2(py, geom.lats_deg, geom.ny, geom.nx)?,
            into_c_pyarray2(py, geom.lons_deg, geom.ny, geom.nx)?,
            into_c_pyarray2(py, geom.cos_alpha, geom.ny, geom.nx)?,
            into_c_pyarray2(py, geom.sin_alpha, geom.ny, geom.nx)?,
            into_c_pyarray2(py, geom.map_factor, geom.ny, geom.nx)?,
        ))
    }
);

define_projected_grid_pyfn!(
    /// Forward map geographic `(lats_deg, lons_deg)` to regional projection coordinates `(x, y)`.
    projected_grid_forward<'py>(lats_deg, lons_deg) -> (Bound<'py, PyAny>, Bound<'py, PyAny>)
    |py, spec, lat_obj, lon_obj| {
        run_projection_nd_pair(py, lat_obj, lon_obj, move |lats, lons| {
            spec.forward(lats, lons)
        })
    }
);

define_projected_grid_pyfn!(
    /// Inverse map regional projection coordinates `(x, y)` to geographic `(lats_deg, lons_deg)`.
    projected_grid_inverse<'py>(xs, ys) -> (Bound<'py, PyAny>, Bound<'py, PyAny>)
    |py, spec, x_obj, y_obj| {
        run_projection_nd_pair(py, x_obj, y_obj, move |xs_s, ys_s| {
            spec.inverse(xs_s, ys_s)
        })
    }
);

define_projected_grid_pyfn!(
    /// Evaluate 2D `(ny, nx)` principal map scale factors `(h, k)` for a regional projection grid.
    projected_grid_scale_factors<'py>() -> (Bound<'py, PyAny>, Bound<'py, PyAny>)
    |py, spec, nx, ny| {
        let (h, k) = detach_scoped(py, move || spec.grid_scale_factors()).map_err(error_to_py)?;
        Ok((
            into_c_pyarray2(py, h, ny, nx)?,
            into_c_pyarray2(py, k, ny, nx)?,
        ))
    }
);

// ---------------------------------------------------------------------------
// Phase 6: FPMODPREC, MIR Conservative Gridbox & HEALPix Horizontal Bindings
// ---------------------------------------------------------------------------

fn parse_healpix_spec(nside: usize, order: &str) -> PyResult<HealpixGridSpec> {
    let hp_order = HealpixOrder::parse(order).map_err(error_to_py)?;
    HealpixGridSpec::new(nside, hp_order).map_err(error_to_py)
}

const MAX_GAUSS_QUAD_CACHE_ENTRIES: usize = 32;

/// Cached ECMWF `SUGAW` Gaussian latitude centers (rad, north-to-south) and quadrature weights.
struct GaussQuadEntry {
    lats_rad: Vec<f64>,
    weights: Vec<f64>,
}

fn gauss_quad_cache() -> &'static Mutex<HashMap<usize, Arc<GaussQuadEntry>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<GaussQuadEntry>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn clear_local_caches() {
    if let Ok(mut guard) = gauss_quad_cache().lock() {
        guard.clear();
    }
    if let Some(cache) = PY_FE_PLAN_CACHE.get() {
        if let Ok(mut guard) = cache.lock() {
            guard.clear();
        }
    }
}

pub(crate) fn sync_py_fe_cache_limit() {
    let limit = fullpos_core::runtime_config::fe_plan_cache_size().max(1);
    if let Some(cache) = PY_FE_PLAN_CACHE.get() {
        let mut guard = cache.lock().unwrap_or_else(|poison| poison.into_inner());
        if guard.len() > limit {
            let excess = guard.len() - limit;
            guard.drain(0..excess);
        }
    }
}

fn cached_gauss_quad(py: Python<'_>, nlat: usize) -> PyResult<Arc<GaussQuadEntry>> {
    {
        let guard = gauss_quad_cache()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(entry) = guard.get(&nlat) {
            return Ok(Arc::clone(entry));
        }
    }
    let quad = detach_scoped(py, || fullpos_spectral::sugaw(nlat)).map_err(error_to_py)?;
    let lats_rad: Vec<f64> = quad.mu.iter().map(|&m| m.asin()).collect();
    let entry = Arc::new(GaussQuadEntry {
        lats_rad,
        weights: quad.weights,
    });
    let mut guard = gauss_quad_cache()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if guard.len() >= MAX_GAUSS_QUAD_CACHE_ENTRIES {
        guard.clear();
    }
    guard.insert(nlat, Arc::clone(&entry));
    Ok(entry)
}

fn lats_match_gaussian(lats: &[f64], gauss_desc: &[f64]) -> bool {
    let n = lats.len();
    if n < 2 || n != gauss_desc.len() {
        return false;
    }
    const TOL: f64 = 1.0e-4;
    let ascending = lats[1] > lats[0];
    if ascending {
        lats.iter()
            .zip(gauss_desc.iter().rev())
            .all(|(&a, &b)| (a - b).abs() <= TOL)
    } else {
        lats.iter()
            .zip(gauss_desc.iter())
            .all(|(&a, &b)| (a - b).abs() <= TOL)
    }
}

pub(crate) fn parse_conservative_grid<'py>(
    py: Python<'py>,
    grid_obj: &Bound<'py, PyAny>,
) -> PyResult<ConservativeGrid> {
    let dict = grid_obj.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err("grid_spec must be a dict describing a ConservativeGrid")
    })?;
    let kind_obj = dict
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("grid_spec dict must contain 'kind'"))?;
    let kind: String = kind_obj.extract()?;
    match kind.trim().to_ascii_lowercase().as_str() {
        "healpix" => {
            let nside_obj = dict
                .get_item("nside")?
                .ok_or_else(|| PyValueError::new_err("healpix grid_spec requires 'nside'"))?;
            let nside = extract_req_nonneg_usize(&nside_obj, "nside")?;
            let order: String = match dict.get_item("order")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => "ring".to_string(),
            };
            Ok(ConservativeGrid::Healpix(parse_healpix_spec(
                nside, &order,
            )?))
        }
        "gaussian" | "gaussian_rings" => {
            let lats_obj = dict
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("gaussian grid_spec requires 'lats_rad'"))?;
            let nloen_obj = dict
                .get_item("nloen")?
                .ok_or_else(|| PyValueError::new_err("gaussian grid_spec requires 'nloen'"))?;
            let lats_b = borrow_1d::<f64>(py, &lats_obj, "array", "float64")?;
            let nloen_b = borrow_1d::<i64>(py, &nloen_obj, "array", "int64")?;
            let mut nloen = Vec::with_capacity(nloen_b.as_slice().len());
            for (j, &v) in nloen_b.as_slice().iter().enumerate() {
                if v <= 0 {
                    return Err(PyValueError::new_err(format!(
                        "nloen[{j}] must be positive, got {v}"
                    )));
                }
                nloen.push(v as usize);
            }
            let lon0_rad =
                extract_opt_f64(dict.get_item("lon0_rad")?.as_ref(), "lon0_rad")?.unwrap_or(0.0);
            if let Some(w_b) =
                extract_opt_1d_f64(py, dict.get_item("quad_weights")?.as_ref(), "array")?
            {
                return ConservativeGrid::from_gaussian_with_weights(
                    lats_b.as_slice().to_vec(),
                    nloen,
                    w_b.as_slice(),
                    lon0_rad,
                )
                .map_err(error_to_py);
            }
            let lat_bounds_rad =
                extract_opt_1d_f64(py, dict.get_item("lat_bounds_rad")?.as_ref(), "array")?
                    .map(|b| b.as_slice().to_vec());
            if lat_bounds_rad.is_none() {
                let use_weights = extract_dict_opt_bool(dict, "use_gaussian_weights")?;
                let lats_s = lats_b.as_slice();
                if use_weights != Some(false) && lats_s.len() >= 2 && lats_s.len() == nloen.len() {
                    let symmetric_global =
                        (lats_s[0] + lats_s[lats_s.len() - 1]).abs() < 1.0e-3
                            && lats_s[0].abs() > 0.5;
                    if use_weights == Some(true) || symmetric_global {
                        let entry = cached_gauss_quad(py, lats_s.len())?;
                        if use_weights == Some(true)
                            || lats_match_gaussian(lats_s, &entry.lats_rad)
                        {
                            return ConservativeGrid::from_gaussian_with_weights(
                                lats_s.to_vec(),
                                nloen,
                                &entry.weights,
                                lon0_rad,
                            )
                            .map_err(error_to_py);
                        }
                    }
                }
            }
            Ok(ConservativeGrid::GaussianRings {
                lats_rad: lats_b.as_slice().to_vec(),
                nloen,
                lon0_rad,
                lat_bounds_rad,
            })
        }
        "regular_ll" | "ll" | "regular_latlon" => {
            let lats_obj = dict
                .get_item("lats_rad")?
                .ok_or_else(|| PyValueError::new_err("regular_ll grid_spec requires 'lats_rad'"))?;
            let lons_obj = dict
                .get_item("lons_rad")?
                .ok_or_else(|| PyValueError::new_err("regular_ll grid_spec requires 'lons_rad'"))?;
            let lats_b = borrow_1d::<f64>(py, &lats_obj, "array", "float64")?;
            let lons_b = borrow_1d::<f64>(py, &lons_obj, "array", "float64")?;
            let lat_bounds_rad =
                extract_opt_1d_f64(py, dict.get_item("lat_bounds_rad")?.as_ref(), "array")?
                    .map(|b| b.as_slice().to_vec());
            let lon_bounds_rad =
                extract_opt_1d_f64(py, dict.get_item("lon_bounds_rad")?.as_ref(), "array")?
                    .map(|b| b.as_slice().to_vec());
            Ok(ConservativeGrid::RegularLatLon {
                lats_rad: lats_b.as_slice().to_vec(),
                lons_rad: lons_b.as_slice().to_vec(),
                lat_bounds_rad,
                lon_bounds_rad,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported ConservativeGrid kind {other:?}; expected 'gaussian', 'regular_ll', or 'healpix'"
        ))),
    }
}

#[inline(never)]
fn parse_source_row_grid_and_nfields(
    py: Python<'_>,
    shape: &[usize],
    source_pl: Option<&Bound<'_, PyAny>>,
    fn_name: &str,
) -> PyResult<(SourceRowGrid, usize, bool)> {
    if let Some(pl_obj) = source_pl.filter(|o| !o.is_none()) {
        let pl_b = borrow_1d::<i32>(py, pl_obj, "array", "int32")?;
        let grid = SourceRowGrid::from_nloen_i32(pl_b.as_slice()).map_err(error_to_py)?;
        let (nf, is_single) = match *shape {
            [np] => {
                grid.validate_field_len(np).map_err(error_to_py)?;
                (1usize, true)
            }
            [nf, np] => {
                grid.validate_field_len(np).map_err(error_to_py)?;
                (nf, false)
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "reduced {fn_name} expects 1D (npoints,) or 2D (nfields, npoints), got shape {shape:?}"
                )));
            }
        };
        Ok((grid, nf, is_single))
    } else {
        match *shape {
            [nlat, nlon] => Ok((
                SourceRowGrid::from_nloen(vec![nlon; nlat]).map_err(error_to_py)?,
                1usize,
                true,
            )),
            [nf, nlat, nlon] => Ok((
                SourceRowGrid::from_nloen(vec![nlon; nlat]).map_err(error_to_py)?,
                nf,
                false,
            )),
            _ => Err(PyValueError::new_err(format!(
                "regular {fn_name} expects 2D (nlat, nlon) or 3D (nfields, nlat, nlon), got shape {shape:?}"
            ))),
        }
    }
}

fn modify_precipitation_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_pl: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let shape = val_b.shape();
    let val_s = val_b.as_slice();
    let (grid, nfields, is_single) =
        parse_source_row_grid_and_nfields(py, shape, source_pl, "modify_precipitation_field")?;
    let out = detach_scoped(py, || {
        if is_single {
            rs_modify_precipitation_field(val_s, &grid)
        } else {
            rs_modify_precipitation_field_batch(val_s, &grid, nfields)
        }
    })
    .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, shape)
}

/// Apply OpenIFS CY49R1 `FPMODPREC` precipitation pre-modification prior to horizontal interpolation.
#[pyfunction]
#[pyo3(signature = (values, *, source_pl=None))]
fn modify_precipitation_field<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_pl: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        modify_precipitation_typed,
        (py, values, source_pl)
    )
}

/// Return exact spherical cell solid angles [steradians] for a `ConservativeGrid` specification.
#[pyfunction]
#[pyo3(signature = (grid_spec))]
fn grid_cell_areas<'py>(
    py: Python<'py>,
    grid_spec: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let grid = parse_conservative_grid(py, grid_spec)?;
    let areas = detach_scoped(py, || rs_grid_cell_areas(&grid)).map_err(error_to_py)?;
    Ok(into_pyarray1(py, areas))
}

trait ConservativePlanFloat: FfiFloat {
    fn apply_plan_single(
        plan: &ConservativePlan,
        values: &[Self],
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> fullpos_core::Result<Vec<Self>>;

    fn apply_plan_batch(
        plan: &ConservativePlan,
        values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> fullpos_core::Result<Vec<Self>>;
}

impl ConservativePlanFloat for f32 {
    #[inline]
    fn apply_plan_single(
        plan: &ConservativePlan,
        values: &[Self],
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> fullpos_core::Result<Vec<Self>> {
        plan.apply_single_with_mode_f32(values, src_mask, missing_mode)
    }

    #[inline]
    fn apply_plan_batch(
        plan: &ConservativePlan,
        values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> fullpos_core::Result<Vec<Self>> {
        plan.apply_batch_with_mode_f32(values, nfields, src_mask, missing_mode)
    }
}

impl ConservativePlanFloat for f64 {
    #[inline]
    fn apply_plan_single(
        plan: &ConservativePlan,
        values: &[Self],
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> fullpos_core::Result<Vec<Self>> {
        plan.apply_single_with_mode_f64(values, src_mask, missing_mode)
    }

    #[inline]
    fn apply_plan_batch(
        plan: &ConservativePlan,
        values: &[Self],
        nfields: usize,
        src_mask: Option<&[bool]>,
        missing_mode: MissingValueMode,
    ) -> fullpos_core::Result<Vec<Self>> {
        plan.apply_batch_with_mode_f64(values, nfields, src_mask, missing_mode)
    }
}

fn apply_conservative_typed<'py, T: ConservativePlanFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    let nfields_opt = validate_1d_or_2d_src_shape(
        val_b.shape(),
        n_src,
        "source grid npoints",
        "apply_conservative_batch expects 1D (n_src,) or 2D (nfields, n_src)",
    )?;
    let mask_b = borrow_src_mask_for_shape(py, src_mask, nfields_opt, n_src)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let out = detach_scoped(py, || {
        let plan = global_conservative_cache().get_or_build(src, tgt)?;
        match nfields_opt {
            None => T::apply_plan_single(&plan, val_s, mask_s, missing_mode),
            Some(nf) => T::apply_plan_batch(&plan, val_s, nf, mask_s, missing_mode),
        }
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(
        py,
        out,
        if nfields_opt.is_none() { 1 } else { 2 },
        nfields_opt.unwrap_or(1),
        n_tgt,
    )
}

/// First-order area-weighted conservative regridding (`MIR gridbox` + `HEALPixMethod` quadtree).
#[pyfunction]
#[pyo3(signature = (values, source_grid, target_grid, *, src_mask=None, missing_mode="renormalize"))]
fn apply_conservative_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_grid: &Bound<'py, PyAny>,
    target_grid: &Bound<'py, PyAny>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    let src = parse_conservative_grid(py, source_grid)?;
    let tgt = parse_conservative_grid(py, target_grid)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        apply_conservative_typed,
        (py, values, &src, &tgt, src_mask, miss_enum)
    )
}

fn apply_conservative_2nd_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    limiter: SlopeLimiter,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    let nfields_opt = validate_1d_or_2d_src_shape(
        val_b.shape(),
        n_src,
        "source grid npoints",
        "apply_conservative_2nd_batch expects 1D (n_src,) or 2D (nfields, n_src)",
    )?;
    let mask_b = borrow_src_mask_for_shape(py, src_mask, nfields_opt, n_src)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let out = detach_scoped(py, || match nfields_opt {
        None => rs_apply_conservative_2nd_single_with_mode(
            val_s,
            src,
            tgt,
            mask_s,
            limiter,
            missing_mode,
        ),
        Some(nf) => rs_apply_conservative_2nd_batch_with_mode(
            val_s,
            nf,
            src,
            tgt,
            mask_s,
            limiter,
            missing_mode,
        ),
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(
        py,
        out,
        if nfields_opt.is_none() { 1 } else { 2 },
        nfields_opt.unwrap_or(1),
        n_tgt,
    )
}

/// Second-order monotone area-weighted conservative regridding with optional slope limiter.
#[pyfunction]
#[pyo3(signature = (values, source_grid, target_grid, *, limiter="barth_jespersen", src_mask=None, missing_mode="renormalize"))]
fn apply_conservative_2nd_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_grid: &Bound<'py, PyAny>,
    target_grid: &Bound<'py, PyAny>,
    limiter: &str,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let lim_enum = SlopeLimiter::parse(limiter).map_err(error_to_py)?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    let src = parse_conservative_grid(py, source_grid)?;
    let tgt = parse_conservative_grid(py, target_grid)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        apply_conservative_2nd_typed,
        (py, values, &src, &tgt, src_mask, lim_enum, miss_enum)
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_mass_weighted_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    dp: Option<&Bound<'py, PyAny>>,
    sp: Option<&Bound<'py, PyAny>>,
    da: Option<&Bound<'py, PyAny>>,
    db: Option<&Bound<'py, PyAny>>,
    nlev: usize,
    inner_stride: usize,
    order: u8,
    limiter: SlopeLimiter,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
    empty_error: bool,
    empty_fill: f64,
    return_dp: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let shape = val_b.shape();
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();
    let nfields_opt = validate_1d_or_2d_src_shape(
        shape,
        n_src,
        "source grid npoints",
        "conservative_mass_weighted_batch expects 1D (n_src,) or 2D (nfields, n_src)",
    )?;
    let is_1d = nfields_opt.is_none();
    let nfields = nfields_opt.unwrap_or(1);
    let mask_b = borrow_src_mask_for_shape(py, src_mask, nfields_opt, n_src)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let val_s = val_b.as_slice();

    let (q_out, dp_out) = if let Some(dp_obj) = dp {
        let dp_b = borrow_nd_c::<T>(py, dp_obj, "values", T::DTYPE_NAME)?;
        let dp_shape = dp_b.shape();
        let shared = match *dp_shape {
            [np] if np == n_src => true,
            [nf, np] if !is_1d && nf == nfields && np == n_src => false,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "dp shape {dp_shape:?} does not match values shape {shape:?}"
                )));
            }
        };
        let dp_in = MassWeightDpInput::Explicit {
            dp: dp_b.as_slice(),
            shared,
        };
        detach_scoped(py, || {
            rs_apply_mass_weighted_conservative_batch(
                val_s,
                dp_in,
                nfields,
                src,
                tgt,
                order,
                limiter,
                mask_s,
                missing_mode,
                empty_error,
                empty_fill,
                return_dp,
            )
        })
        .map_err(error_to_py)?
    } else if let (Some(sp_obj), Some(da_obj), Some(db_obj)) = (sp, da, db) {
        let sp_b = borrow_nd_c::<T>(py, sp_obj, "values", T::DTYPE_NAME)?;
        let sp_shape = sp_b.shape();
        let n_sp_fields = match *sp_shape {
            [np] if np == n_src => 1_usize,
            [ns, np] if np == n_src && ns > 0 => ns,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "sp shape {sp_shape:?} is incompatible with source npoints {n_src}"
                )));
            }
        };
        let da_b = borrow_1d::<f64>(py, da_obj, "array", "float64")?;
        let db_b = borrow_1d::<f64>(py, db_obj, "array", "float64")?;
        let dp_in = MassWeightDpInput::HybridSp {
            sp: sp_b.as_slice(),
            n_sp_fields,
            da: da_b.as_slice(),
            db: db_b.as_slice(),
            nlev,
            inner_stride,
        };
        detach_scoped(py, || {
            rs_apply_mass_weighted_conservative_batch(
                val_s,
                dp_in,
                nfields,
                src,
                tgt,
                order,
                limiter,
                mask_s,
                missing_mode,
                empty_error,
                empty_fill,
                return_dp,
            )
        })
        .map_err(error_to_py)?
    } else {
        return Err(PyValueError::new_err(
            "conservative_mass_weighted_batch requires either dp or (sp, da, db)",
        ));
    };

    let out_ndim = if is_1d { 1 } else { 2 };
    let q_py = into_pyarray_1d_or_2d(py, q_out, out_ndim, nfields, n_tgt)?;
    if let Some(dp_vec) = dp_out {
        let dp_py = into_pyarray_1d_or_2d(py, dp_vec, out_ndim, nfields, n_tgt)?;
        Ok(PyTuple::new(py, [q_py, dp_py])?.into_any())
    } else {
        Ok(q_py)
    }
}

/// Fused mass-weighted conservative remapping of `values` over layer thickness `dp`.
#[pyfunction]
#[pyo3(signature = (
    values,
    source_grid,
    target_grid,
    *,
    dp=None,
    sp=None,
    da=None,
    db=None,
    nlev=1,
    inner_stride=1,
    order=1,
    limiter="barth_jespersen",
    src_mask=None,
    missing_mode="renormalize",
    empty_error=false,
    empty_fill=f64::NAN,
    return_dp=false,
))]
#[allow(clippy::too_many_arguments)]
fn conservative_mass_weighted_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_grid: &Bound<'py, PyAny>,
    target_grid: &Bound<'py, PyAny>,
    dp: Option<&Bound<'py, PyAny>>,
    sp: Option<&Bound<'py, PyAny>>,
    da: Option<&Bound<'py, PyAny>>,
    db: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] nlev: usize,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] inner_stride: usize,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u8)] order: u8,
    limiter: &str,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
    empty_error: bool,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] empty_fill: f64,
    return_dp: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let lim_enum = SlopeLimiter::parse(limiter).map_err(error_to_py)?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    let src = parse_conservative_grid(py, source_grid)?;
    let tgt = parse_conservative_grid(py, target_grid)?;

    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        apply_mass_weighted_typed,
        (
            py,
            values,
            &src,
            &tgt,
            dp,
            sp,
            da,
            db,
            nlev,
            inner_stride,
            order,
            lim_enum,
            src_mask,
            miss_enum,
            empty_error,
            empty_fill,
            return_dp,
        )
    )
}

/// Return validated HEALPix grid metadata (`nside`, `order`, `nrings`, `npoints`, `pixel_area_sr`,
/// `ring_nlons`, `ring_latitudes_deg`, `canonical_name`).
#[pyfunction]
#[pyo3(signature = (nside=None, order="ring", *, name=None))]
fn healpix_grid_info<'py>(
    py: Python<'py>,
    nside: Option<crate::ffi::StrictUsize>,
    order: &str,
    name: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let nside = nside.map(|v| v.0);
    let spec = if let Some(grid_name) = name {
        HealpixGridSpec::parse(grid_name).map_err(error_to_py)?
    } else if let Some(ns) = nside {
        parse_healpix_spec(ns, order)?
    } else {
        return Err(PyValueError::new_err(
            "healpix_grid_info requires either `nside` or `name`",
        ));
    };
    let ring_nlons: Vec<i64> = spec.ring_nlons().into_iter().map(|v| v as i64).collect();
    let ring_lats_deg = spec.ring_latitudes_deg();
    let dict = PyDict::new(py);
    dict.set_item("nside", spec.nside)?;
    dict.set_item("order", spec.order.as_str())?;
    dict.set_item("canonical_name", spec.canonical_name())?;
    dict.set_item("nrings", spec.nrings)?;
    dict.set_item("npoints", spec.npoints)?;
    dict.set_item("pixel_area_sr", spec.pixel_area_sr())?;
    dict.set_item("ring_nlons", PyArray1::from_vec(py, ring_nlons))?;
    dict.set_item("ring_latitudes_deg", PyArray1::from_vec(py, ring_lats_deg))?;
    Ok(dict)
}

/// Compute `(lats_rad, lons_rad)` for all pixels of a HEALPix grid in `ring` or `nested` order.
#[pyfunction]
#[pyo3(signature = (nside, *, order="ring"))]
fn healpix_pixel_latlon_rad<'py>(
    py: Python<'py>,
    nside: crate::ffi::StrictUsize,
    order: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let nside = nside.0;
    let spec = parse_healpix_spec(nside, order)?;
    let (lats, lons) = detach_scoped(py, || rs_healpix_pixel_latlon_rad(spec));
    Ok((into_pyarray1(py, lats), into_pyarray1(py, lons)))
}

fn healpix_reorder_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    spec: HealpixGridSpec,
    to_order: HealpixOrder,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let shape = val_b.shape();
    let val_s = val_b.as_slice();
    let nfields_opt = validate_1d_or_2d_src_shape(
        shape,
        spec.npoints,
        "HEALPix npix",
        "healpix_reorder_batch expects 1D (npix,) or 2D (nfields, npix)",
    )?;
    let nfields = nfields_opt.unwrap_or(1);
    let out = detach_scoped(py, || {
        rs_healpix_reorder_batch(val_s, nfields, spec, to_order)
    })
    .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, shape)
}

/// Reorder 1D `(npix,)` or 2D `(nfields, npix)` HEALPix fields between `ring` and `nested`.
#[pyfunction]
#[pyo3(signature = (values, nside, from_order, to_order))]
fn healpix_reorder_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nside: crate::ffi::StrictUsize,
    from_order: &str,
    to_order: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let nside = nside.0;
    let spec = parse_healpix_spec(nside, from_order)?;
    let dst_order = HealpixOrder::parse(to_order).map_err(error_to_py)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        healpix_reorder_typed,
        (py, values, spec, dst_order)
    )
}

fn healpix_interpolate_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source: HealpixGridSpec,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_shape: &[usize],
    method: HealpixInterpMethod,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let nfields_opt = validate_1d_or_2d_src_shape(
        val_b.shape(),
        source.npoints,
        "HEALPix npix",
        "healpix_interpolate_batch expects 1D (npix,) or 2D (nfields, npix)",
    )?;
    match nfields_opt {
        None => {
            let out = detach_scoped(py, || {
                rs_healpix_interpolate_single(
                    val_s,
                    source,
                    target_lats_rad,
                    target_lons_rad,
                    method,
                )
            })
            .map_err(error_to_py)?;
            into_c_pyarray_nd(py, out, target_shape)
        }
        Some(nf) => {
            let out = detach_scoped(py, || {
                rs_healpix_interpolate_batch(
                    val_s,
                    nf,
                    source,
                    target_lats_rad,
                    target_lons_rad,
                    method,
                )
            })
            .map_err(error_to_py)?;
            let mut out_shape = Vec::with_capacity(1 + target_shape.len());
            out_shape.push(nf);
            out_shape.extend_from_slice(target_shape);
            into_c_pyarray_nd(py, out, &out_shape)
        }
    }
}

/// Interpolate HEALPix fields (`H<N>` / `HN<N>`) onto arbitrary `(target_lats_rad, target_lons_rad)`.
#[pyfunction]
#[pyo3(signature = (values, nside, target_lats_rad, target_lons_rad, *, order="ring", method="bilinear"))]
fn healpix_interpolate_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nside: crate::ffi::StrictUsize,
    target_lats_rad: &Bound<'py, PyAny>,
    target_lons_rad: &Bound<'py, PyAny>,
    order: &str,
    method: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let nside = nside.0;
    let source = parse_healpix_spec(nside, order)?;
    let interp_method = HealpixInterpMethod::parse(method).map_err(error_to_py)?;
    let lat_b = borrow_nd_c::<f64>(py, target_lats_rad, "values", "float64")?;
    let lon_b = borrow_nd_c::<f64>(py, target_lons_rad, "values", "float64")?;
    if lat_b.shape() != lon_b.shape() {
        return Err(PyValueError::new_err(format!(
            "target_lats_rad shape {:?} must match target_lons_rad shape {:?}",
            lat_b.shape(),
            lon_b.shape()
        )));
    }
    let target_shape = lat_b.shape();
    let (lat_s, lon_s) = (lat_b.as_slice(), lon_b.as_slice());

    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        healpix_interpolate_typed,
        (
            py,
            values,
            source,
            lat_s,
            lon_s,
            target_shape,
            interp_method
        )
    )
}

fn healpix_to_healpix_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source: HealpixGridSpec,
    target: HealpixGridSpec,
    method: HealpixInterpMethod,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let nfields_opt = validate_1d_or_2d_src_shape(
        val_b.shape(),
        source.npoints,
        "source HEALPix npix",
        "healpix_to_healpix_batch expects 1D (npix,) or 2D (nfields, npix)",
    )?;
    let nfields = nfields_opt.unwrap_or(1);
    let out = detach_scoped(py, || {
        rs_healpix_to_healpix_batch(val_s, nfields, source, target, method)
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(
        py,
        out,
        if nfields_opt.is_none() { 1 } else { 2 },
        nfields,
        target.npoints,
    )
}

/// Interpolate HEALPix fields directly onto another HEALPix grid (`H<N1>` -> `H<N2>`).
#[pyfunction]
#[pyo3(signature = (values, source_nside, target_nside, *, source_order="ring", target_order="ring", method="bilinear"))]
fn healpix_to_healpix_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_nside: crate::ffi::StrictUsize,
    target_nside: crate::ffi::StrictUsize,
    source_order: &str,
    target_order: &str,
    method: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let source_nside = source_nside.0;
    let target_nside = target_nside.0;
    let source = parse_healpix_spec(source_nside, source_order)?;
    let target = parse_healpix_spec(target_nside, target_order)?;
    let interp_method = HealpixInterpMethod::parse(method).map_err(error_to_py)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        healpix_to_healpix_typed,
        (py, values, source, target, interp_method)
    )
}

#[allow(clippy::too_many_arguments)]
fn grid_to_healpix_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_lats_rad: &[f64],
    source_pl: Option<&Bound<'py, PyAny>>,
    target_hp: HealpixGridSpec,
    method: HealpixInterpMethod,
    polar_mode: PolarMode,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let (source_grid, nfields, is_single) =
        parse_source_row_grid_and_nfields(py, val_b.shape(), source_pl, "grid_to_healpix_batch")?;

    if source_lats_rad.len() != source_grid.nlat {
        return Err(PyValueError::new_err(format!(
            "source_lats_rad length ({}) must match source grid nlat ({})",
            source_lats_rad.len(),
            source_grid.nlat
        )));
    }

    let out = detach_scoped(py, || {
        rs_grid_to_healpix_batch(
            val_s,
            nfields,
            source_grid,
            source_lats_rad,
            target_hp,
            method,
            polar_mode,
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(
        py,
        out,
        if is_single { 1 } else { 2 },
        nfields,
        target_hp.npoints,
    )
}

/// Interpolate fields from a regular/reduced Gaussian or lat-lon grid onto a HEALPix grid.
#[pyfunction]
#[pyo3(signature = (values, source_lats_rad, target_nside, *, source_pl=None, target_order="ring", method="bilinear", polar_mode="legacy"))]
#[allow(clippy::too_many_arguments)]
fn grid_to_healpix_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_lats_rad: &Bound<'py, PyAny>,
    target_nside: crate::ffi::StrictUsize,
    source_pl: Option<&Bound<'py, PyAny>>,
    target_order: &str,
    method: &str,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let target_nside = target_nside.0;
    let lats_b = borrow_1d::<f64>(py, source_lats_rad, "array", "float64")?;
    let target_hp = parse_healpix_spec(target_nside, target_order)?;
    let interp_method = HealpixInterpMethod::parse(method).map_err(error_to_py)?;
    let pmode = PolarMode::parse(polar_mode).map_err(error_to_py)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        grid_to_healpix_typed,
        (
            py,
            values,
            lats_b.as_slice(),
            source_pl,
            target_hp,
            interp_method,
            pmode,
        )
    )
}

// ---------------------------------------------------------------------------
// Phase 7: MIR 1.30.2 KNN, Restructure, Voronoi & FiniteElement Bindings
// ---------------------------------------------------------------------------

fn parse_knn_pick(pick: &str, k: usize, radius_m: Option<f64>) -> PyResult<KnnPick> {
    let key = pick.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "n_closest" | "nclosest" | "k_nearest" | "knn" => Ok(KnnPick::NClosest(k)),
        "distance" | "radius" => {
            let r = radius_m.ok_or_else(|| {
                PyValueError::new_err("pick='distance' requires `radius_m` (meters)")
            })?;
            Ok(KnnPick::Distance { radius_m: r })
        }
        "distance_and_n_closest" | "distance_and_k" => {
            let r = radius_m.ok_or_else(|| {
                PyValueError::new_err("pick='distance_and_n_closest' requires `radius_m` (meters)")
            })?;
            Ok(KnnPick::DistanceAndNClosest { radius_m: r, k })
        }
        "distance_or_n_closest" | "distance_or_k" => {
            let r = radius_m.ok_or_else(|| {
                PyValueError::new_err("pick='distance_or_n_closest' requires `radius_m` (meters)")
            })?;
            Ok(KnnPick::DistanceOrNClosest { radius_m: r, k })
        }
        "n_closest_or_nearest" | "nclosest_or_nearest" => Ok(KnnPick::NClosestOrNearest(k)),
        "nearest_lowest_index" | "nearest_neighbour_with_lowest_index" | "nearest" => {
            Ok(KnnPick::NearestLowestIndex)
        }
        "sample" => {
            let r = radius_m.ok_or_else(|| {
                PyValueError::new_err("pick='sample' requires `radius_m` (meters)")
            })?;
            Ok(KnnPick::Sample { radius_m: r, k })
        }
        "sorted_sample" => {
            let r = radius_m.ok_or_else(|| {
                PyValueError::new_err("pick='sorted_sample' requires `radius_m` (meters)")
            })?;
            Ok(KnnPick::SortedSample { radius_m: r, k })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown KNN pick mode {other:?}; expected 'n_closest', 'distance', 'distance_and_n_closest', 'distance_or_n_closest', 'n_closest_or_nearest', 'nearest_lowest_index', 'sample', or 'sorted_sample'"
        ))),
    }
}

fn parse_distance_weighting(
    weighting: &str,
    power: Option<f64>,
    sigma_m: Option<f64>,
    radius_m: Option<f64>,
    delta_m: Option<f64>,
    cressman_fallback_nearest: bool,
) -> PyResult<DistanceWeighting> {
    let key = weighting.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "nearest_neighbour" | "nearest_neighbor" | "nearest" => {
            Ok(DistanceWeighting::NearestNeighbour)
        }
        "inverse_distance" | "inverse_distance_weighting" | "idw" => {
            Ok(DistanceWeighting::InverseDistance)
        }
        "inverse_distance_squared" | "inverse_distance_weighting_squared" => {
            Ok(DistanceWeighting::InverseDistanceSquared)
        }
        "shepard" | "reciprocal" => Ok(DistanceWeighting::Shepard {
            power: power.unwrap_or(2.0),
        }),
        "gaussian" => {
            let s = sigma_m.ok_or_else(|| {
                PyValueError::new_err("weighting='gaussian' requires `sigma_m` (meters)")
            })?;
            Ok(DistanceWeighting::Gaussian { sigma_m: s })
        }
        "cressman" => {
            let r = radius_m.ok_or_else(|| {
                PyValueError::new_err("weighting='cressman' requires `radius_m` (meters)")
            })?;
            Ok(DistanceWeighting::Cressman {
                radius_m: r,
                power: power.unwrap_or(1.0),
                fallback_nearest: cressman_fallback_nearest,
            })
        }
        "climate_filter" => {
            let r = radius_m.ok_or_else(|| {
                PyValueError::new_err("weighting='climate_filter' requires `radius_m` (meters)")
            })?;
            Ok(DistanceWeighting::ClimateFilter {
                radius_m: r,
                delta_m: delta_m.unwrap_or(DEFAULT_CLIMATE_FILTER_DELTA_M),
            })
        }
        "no_weighting" | "no_distance_weighting" | "no" | "uniform" | "average" => {
            Ok(DistanceWeighting::NoWeighting)
        }
        "pseudo_laplace" => Ok(DistanceWeighting::PseudoLaplace),
        "nearest_lsm" => Ok(DistanceWeighting::NearestLsm),
        "nearest_lsm_lowest_index" | "nearest_lsm_with_lowest_index" => {
            Ok(DistanceWeighting::NearestLsmLowestIndex)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown KNN distance weighting {other:?}; expected one of 'nearest_neighbour', 'inverse_distance', 'inverse_distance_squared', 'shepard', 'reciprocal', 'gaussian', 'cressman', 'climate_filter', 'no_weighting', 'pseudo_laplace', 'nearest_lsm', 'nearest_lsm_lowest_index'"
        ))),
    }
}

pub(crate) fn parse_missing_value_mode(mode: &str) -> PyResult<MissingValueMode> {
    let key = mode.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "renormalize" => Ok(MissingValueMode::Renormalize),
        "missing_if_any" | "missing_if_any_missing" => Ok(MissingValueMode::MissingIfAny),
        "missing_if_heaviest" | "missing_if_heaviest_missing" => {
            Ok(MissingValueMode::MissingIfHeaviest)
        }
        "missing_if_all" | "missing_if_all_missing" => Ok(MissingValueMode::MissingIfAll),
        "heaviest" => Ok(MissingValueMode::Heaviest),
        other => Err(PyValueError::new_err(format!(
            "unknown missing_mode {other:?}; expected 'renormalize', 'missing_if_all_missing', 'missing_if_any_missing', 'missing_if_heaviest_missing', or 'heaviest'"
        ))),
    }
}

fn parse_fe_quad_mode(mode: &str) -> PyResult<FeQuadMode> {
    let key = mode.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "isoparametric" | "newton" | "bilinear" => Ok(FeQuadMode::Isoparametric),
        "atlas_subtriangles" | "atlas_sub_triangles" | "subtriangles" | "mir" => {
            Ok(FeQuadMode::AtlasSubTriangles)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown quad_mode {other:?}; expected 'isoparametric' or 'atlas_subtriangles'"
        ))),
    }
}

fn parse_fe_projection_fail(mode: &str) -> PyResult<FeProjectionFail> {
    let key = mode.trim().to_ascii_lowercase().replace('-', "_");
    match key.as_str() {
        "missing_value" | "missing" | "nan" => Ok(FeProjectionFail::MissingValue),
        "increase_epsilon" | "epsilon" => Ok(FeProjectionFail::IncreaseEpsilon),
        "nearest_valid" | "nearest" => Ok(FeProjectionFail::NearestValid),
        "error" | "raise" => Ok(FeProjectionFail::Error),
        other => Err(PyValueError::new_err(format!(
            "unknown projection_fail {other:?}; expected 'missing_value', 'increase_epsilon', 'nearest_valid', or 'error'"
        ))),
    }
}

#[allow(clippy::type_complexity)]
fn borrow_src_tgt_coords<'py>(
    py: Python<'py>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    separate_pair_errs: bool,
) -> PyResult<(
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
)> {
    let s_lats = borrow_1d::<f64>(py, src_lats_rad, "array", "float64")?;
    let s_lons = borrow_1d::<f64>(py, src_lons_rad, "array", "float64")?;
    let t_lats = borrow_1d::<f64>(py, tgt_lats_rad, "array", "float64")?;
    let t_lons = borrow_1d::<f64>(py, tgt_lons_rad, "array", "float64")?;
    let n_src = s_lats.len();
    let n_tgt = t_lats.len();
    if separate_pair_errs {
        if s_lons.len() != n_src {
            return Err(PyValueError::new_err(
                "src_lats_rad and src_lons_rad must have equal length",
            ));
        }
        if t_lons.len() != n_tgt {
            return Err(PyValueError::new_err(
                "tgt_lats_rad and tgt_lons_rad must have equal length",
            ));
        }
    } else if s_lons.len() != n_src || t_lons.len() != n_tgt {
        return Err(PyValueError::new_err(
            "source/target lat and lon arrays must have matching lengths",
        ));
    }
    Ok((s_lats, s_lons, t_lats, t_lons))
}

fn borrow_optional_lsm_pair<'py>(
    py: Python<'py>,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    n_src: usize,
    n_tgt: usize,
) -> PyResult<(Option<BufBoolMask<'py>>, Option<BufBoolMask<'py>>)> {
    let s = borrow_optional_bool_mask_1d(py, src_lsm, n_src, "src_lsm")?;
    let t = borrow_optional_bool_mask_1d(py, tgt_lsm, n_tgt, "tgt_lsm")?;
    if s.is_some() != t.is_some() {
        return Err(PyValueError::new_err(
            "src_lsm and tgt_lsm must either both be provided or both be None",
        ));
    }
    Ok((s, t))
}

#[allow(clippy::too_many_arguments)]
fn knn_interpolate_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    pick: KnnPick,
    weighting: DistanceWeighting,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    lsm_adjustment: f64,
    options: KnnOptions,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let n_src = src_lats.len();
    let n_tgt = tgt_lats.len();
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let nfields_opt = validate_1d_or_2d_src_shape(
        val_b.shape(),
        n_src,
        "src_lats_rad length",
        "knn_interpolate_batch expects 1D (n_src,) or 2D (nfields, n_src)",
    )?;
    let mask_b = borrow_src_mask_for_shape(py, src_mask, nfields_opt, n_src)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let out = detach_scoped(py, || {
        let lsm_cfg = match (src_lsm, tgt_lsm) {
            (Some(s), Some(t)) => Some(LsmWeightConfig {
                src_lsm: s.to_vec(),
                tgt_lsm: t.to_vec(),
                adjustment: lsm_adjustment,
            }),
            _ => None,
        };
        match nfields_opt {
            None => rs_apply_knn_single_with_options(
                val_s,
                src_lats,
                src_lons,
                tgt_lats,
                tgt_lons,
                pick,
                weighting,
                lsm_cfg.as_ref(),
                mask_s,
                missing_mode,
                options,
            ),
            Some(nf) => rs_apply_knn_batch_with_options(
                val_s,
                nf,
                src_lats,
                src_lons,
                tgt_lats,
                tgt_lons,
                pick,
                weighting,
                lsm_cfg.as_ref(),
                mask_s,
                missing_mode,
                options,
            ),
        }
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(
        py,
        out,
        if nfields_opt.is_none() { 1 } else { 2 },
        nfields_opt.unwrap_or(1),
        n_tgt,
    )
}

/// ECMWF `MIR 1.30.2` K-Nearest Neighbors interpolation with 6 pickers, 11 distance weightings,
/// coastal Land-Sea Mask weighting, and 4 missing-value policies.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn parse_knn_args(
    pick: &str,
    k: usize,
    radius_m: Option<&Bound<'_, PyAny>>,
    weighting: &str,
    weight_radius_m: Option<&Bound<'_, PyAny>>,
    power: Option<&Bound<'_, PyAny>>,
    sigma_m: Option<&Bound<'_, PyAny>>,
    delta_m: Option<&Bound<'_, PyAny>>,
    cressman_fallback_nearest: bool,
    stable_ties: bool,
    distance_tolerance_m: Option<&Bound<'_, PyAny>>,
    weight_prune_epsilon: Option<&Bound<'_, PyAny>>,
    planet_radius_m: Option<&Bound<'_, PyAny>>,
) -> PyResult<(KnnPick, DistanceWeighting, KnnOptions)> {
    let radius_m = extract_opt_f64(radius_m, "radius_m")?;
    let weight_radius_m = extract_opt_f64(weight_radius_m, "weight_radius_m")?;
    let power = extract_opt_f64(power, "power")?;
    let sigma_m = extract_opt_f64(sigma_m, "sigma_m")?;
    let delta_m = extract_opt_f64(delta_m, "delta_m")?;
    let distance_tolerance_m = extract_opt_f64(distance_tolerance_m, "distance_tolerance_m")?;
    let weight_prune_epsilon = extract_opt_f64(weight_prune_epsilon, "weight_prune_epsilon")?;
    let planet_radius_m = extract_opt_f64(planet_radius_m, "planet_radius_m")?;
    let pick_enum = parse_knn_pick(pick, k, radius_m)?;
    let weight_enum = parse_distance_weighting(
        weighting,
        power,
        sigma_m,
        weight_radius_m.or(radius_m),
        delta_m,
        cressman_fallback_nearest,
    )?;
    let options = KnnOptions {
        distance_tolerance_m,
        stable_ties,
        weight_prune_epsilon,
        radius_m: planet_radius_m.unwrap_or(EARTH_RADIUS_M),
    };
    Ok((pick_enum, weight_enum, options))
}

#[pyfunction]
#[pyo3(signature = (
    values,
    src_lats_rad,
    src_lons_rad,
    tgt_lats_rad,
    tgt_lons_rad,
    *,
    pick="n_closest",
    k=4,
    radius_m=None,
    weighting="inverse_distance",
    weight_radius_m=None,
    power=None,
    sigma_m=None,
    delta_m=None,
    src_lsm=None,
    tgt_lsm=None,
    lsm_adjustment=DEFAULT_LSM_WEIGHT_ADJUSTMENT,
    src_mask=None,
    missing_mode="missing_if_heaviest",
    cressman_fallback_nearest=true,
    stable_ties=true,
    distance_tolerance_m=None,
    weight_prune_epsilon=None,
    planet_radius_m=None
))]
#[allow(clippy::too_many_arguments)]
fn knn_interpolate_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    pick: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] k: usize,
    radius_m: Option<&Bound<'py, PyAny>>,
    weighting: &str,
    weight_radius_m: Option<&Bound<'py, PyAny>>,
    power: Option<&Bound<'py, PyAny>>,
    sigma_m: Option<&Bound<'py, PyAny>>,
    delta_m: Option<&Bound<'py, PyAny>>,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lsm_adjustment: f64,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
    cressman_fallback_nearest: bool,
    stable_ties: bool,
    distance_tolerance_m: Option<&Bound<'py, PyAny>>,
    weight_prune_epsilon: Option<&Bound<'py, PyAny>>,
    planet_radius_m: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (pick_enum, weight_enum, options) = parse_knn_args(
        pick,
        k,
        radius_m,
        weighting,
        weight_radius_m,
        power,
        sigma_m,
        delta_m,
        cressman_fallback_nearest,
        stable_ties,
        distance_tolerance_m,
        weight_prune_epsilon,
        planet_radius_m,
    )?;
    let (s_lats_b, s_lons_b, t_lats_b, t_lons_b) = borrow_src_tgt_coords(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        true,
    )?;
    let n_src = s_lats_b.len();
    let n_tgt = t_lats_b.len();

    let miss_enum = parse_missing_value_mode(missing_mode)?;
    let (s_lsm_b, t_lsm_b) = borrow_optional_lsm_pair(py, src_lsm, tgt_lsm, n_src, n_tgt)?;

    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        knn_interpolate_typed,
        (
            py,
            values,
            s_lats_b.as_slice(),
            s_lons_b.as_slice(),
            t_lats_b.as_slice(),
            t_lons_b.as_slice(),
            pick_enum,
            weight_enum,
            s_lsm_b.as_ref().map(BufBoolMask::as_slice),
            t_lsm_b.as_ref().map(BufBoolMask::as_slice),
            lsm_adjustment,
            options,
            src_mask,
            miss_enum,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn restructure_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    max_distance_m: Option<f64>,
    src_mask: Option<&Bound<'py, PyAny>>,
    fill_value: f64,
    planet_radius_m: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let n_src = src_lats.len();
    let n_tgt = tgt_lats.len();
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let nfields_opt = validate_1d_or_2d_src_shape(
        val_b.shape(),
        n_src,
        "src_lats_rad length",
        "restructure_batch expects 1D (n_src,) or 2D (nfields, n_src)",
    )?;
    let mask_b = borrow_src_mask_for_shape(py, src_mask, nfields_opt, n_src)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let out = detach_scoped(py, || match nfields_opt {
        None => rs_apply_restructure_single_with_radius(
            val_s,
            src_lats,
            src_lons,
            tgt_lats,
            tgt_lons,
            max_distance_m,
            mask_s,
            fill_value,
            planet_radius_m,
        ),
        Some(nf) => rs_apply_restructure_batch_with_radius(
            val_s,
            nf,
            src_lats,
            src_lons,
            tgt_lats,
            tgt_lons,
            max_distance_m,
            mask_s,
            fill_value,
            planet_radius_m,
        ),
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(
        py,
        out,
        if nfields_opt.is_none() { 1 } else { 2 },
        nfields_opt.unwrap_or(1),
        n_tgt,
    )
}

/// ECMWF `MIR#102` `Restructure`: inverse nearest-target placement for sparse observations / swaths.
#[pyfunction]
#[pyo3(signature = (
    values,
    src_lats_rad,
    src_lons_rad,
    tgt_lats_rad,
    tgt_lons_rad,
    *,
    max_distance_m=None,
    src_mask=None,
    fill_value=f64::NAN,
    planet_radius_m=None
))]
#[allow(clippy::too_many_arguments)]
fn restructure_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    max_distance_m: Option<&Bound<'py, PyAny>>,
    src_mask: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] fill_value: f64,
    planet_radius_m: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let max_distance_m = extract_opt_f64(max_distance_m, "max_distance_m")?;
    let planet_radius_m =
        extract_opt_f64(planet_radius_m, "planet_radius_m")?.unwrap_or(EARTH_RADIUS_M);
    let (s_lats_b, s_lons_b, t_lats_b, t_lons_b) = borrow_src_tgt_coords(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        true,
    )?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        restructure_typed,
        (
            py,
            values,
            s_lats_b.as_slice(),
            s_lons_b.as_slice(),
            t_lats_b.as_slice(),
            t_lons_b.as_slice(),
            max_distance_m,
            src_mask,
            fill_value,
            planet_radius_m,
        )
    )
}

fn build_voronoi_config(
    max_distance_m: Option<f64>,
    fill_unassigned_nearest: Option<bool>,
    mir_tie_tolerance_m: Option<f64>,
    lsm_weight_adjustment: Option<f64>,
    disambiguate_max: Option<bool>,
    mir_default: bool,
    planet_radius_m: Option<f64>,
) -> VoronoiConfig {
    let mut cfg = if mir_default {
        VoronoiConfig::mir_default()
    } else {
        VoronoiConfig::default()
    };
    if let Some(d) = max_distance_m {
        cfg.max_distance_m = Some(d);
    }
    if let Some(f) = fill_unassigned_nearest {
        cfg.fill_unassigned_nearest = f;
    }
    if let Some(t) = mir_tie_tolerance_m {
        cfg.mir_tie_tolerance_m = Some(t);
    }
    if let Some(a) = lsm_weight_adjustment {
        cfg.lsm_weight_adjustment = Some(a);
    }
    if let Some(dm) = disambiguate_max {
        cfg.disambiguate_max = dm;
    }
    if let Some(r) = planet_radius_m {
        cfg.radius_m = r;
    }
    cfg
}

struct VoronoiPrepared<'py> {
    s_lats: Buf1D<'py, f64>,
    s_lons: Buf1D<'py, f64>,
    t_lats: Buf1D<'py, f64>,
    t_lons: Buf1D<'py, f64>,
    weights: Option<Buf1D<'py, f64>>,
    s_lsm: Option<BufBoolMask<'py>>,
    t_lsm: Option<BufBoolMask<'py>>,
    cfg: VoronoiConfig,
}

#[allow(clippy::too_many_arguments)]
fn prepare_voronoi_inputs<'py>(
    py: Python<'py>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    src_areas: Option<&Bound<'py, PyAny>>,
    src_weights: Option<&Bound<'py, PyAny>>,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    max_distance_m: Option<&Bound<'py, PyAny>>,
    fill_unassigned_nearest: Option<bool>,
    mir_tie_tolerance_m: Option<&Bound<'py, PyAny>>,
    lsm_weight_adjustment: Option<&Bound<'py, PyAny>>,
    disambiguate_max: Option<bool>,
    mir_default: bool,
    planet_radius_m: Option<&Bound<'py, PyAny>>,
) -> PyResult<VoronoiPrepared<'py>> {
    let max_distance_m = extract_opt_f64(max_distance_m, "max_distance_m")?;
    let mir_tie_tolerance_m = extract_opt_f64(mir_tie_tolerance_m, "mir_tie_tolerance_m")?;
    let lsm_weight_adjustment = extract_opt_f64(lsm_weight_adjustment, "lsm_weight_adjustment")?;
    let planet_radius_m = extract_opt_f64(planet_radius_m, "planet_radius_m")?;
    let (s_lats, s_lons, t_lats, t_lons) = borrow_src_tgt_coords(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        false,
    )?;
    let n_src = s_lats.len();
    let n_tgt = t_lats.len();
    let weights_obj = src_weights
        .filter(|o| !o.is_none())
        .or_else(|| src_areas.filter(|o| !o.is_none()));
    let weights = extract_opt_1d_f64(py, weights_obj, "array")?;
    let (s_lsm, t_lsm) = borrow_optional_lsm_pair(py, src_lsm, tgt_lsm, n_src, n_tgt)?;
    let cfg = build_voronoi_config(
        max_distance_m,
        fill_unassigned_nearest,
        mir_tie_tolerance_m,
        lsm_weight_adjustment,
        disambiguate_max,
        mir_default,
        planet_radius_m,
    );
    Ok(VoronoiPrepared {
        s_lats,
        s_lons,
        t_lats,
        t_lons,
        weights,
        s_lsm,
        t_lsm,
        cfg,
    })
}

#[allow(clippy::too_many_arguments)]
fn voronoi_dispatch_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    src_weights: Option<&[f64]>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    src_mask: Option<&Bound<'py, PyAny>>,
    config: &VoronoiConfig,
    stat: Option<VoronoiStat>,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let n_src = src_lats.len();
    let n_tgt = tgt_lats.len();
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let nfields_opt = validate_1d_or_2d_src_shape(
        val_b.shape(),
        n_src,
        "src_lats_rad length",
        "voronoi expects 1D (n_src,) or 2D (nfields, n_src)",
    )?;
    let mask_b = borrow_src_mask_for_shape(py, src_mask, nfields_opt, n_src)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let nf = nfields_opt.unwrap_or(1);
    let out = detach_scoped(py, || {
        let masked = apply_optional_mask_to_nan(val_s, nf, n_src, mask_s);
        let input = masked.as_deref().unwrap_or(val_s);
        match (nfields_opt, stat) {
            (None, Some(st)) => rs_apply_voronoi_stats_single_with_mode(
                input,
                src_lats,
                src_lons,
                tgt_lats,
                tgt_lons,
                src_weights,
                src_lsm,
                tgt_lsm,
                config,
                st,
                missing_mode,
            ),
            (None, None) => rs_apply_voronoi_single_with_mode(
                input,
                src_lats,
                src_lons,
                tgt_lats,
                tgt_lons,
                src_weights,
                src_lsm,
                tgt_lsm,
                config,
                missing_mode,
            ),
            (Some(nf), Some(st)) => rs_apply_voronoi_stats_batch_with_mode(
                input,
                nf,
                src_lats,
                src_lons,
                tgt_lats,
                tgt_lons,
                src_weights,
                src_lsm,
                tgt_lsm,
                config,
                st,
                missing_mode,
            ),
            (Some(nf), None) => rs_apply_voronoi_batch_with_mode(
                input,
                nf,
                src_lats,
                src_lons,
                tgt_lats,
                tgt_lons,
                src_weights,
                src_lsm,
                tgt_lsm,
                config,
                missing_mode,
            ),
        }
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(
        py,
        out,
        if nfields_opt.is_none() { 1 } else { 2 },
        nf,
        n_tgt,
    )
}

/// Shared execution path for `voronoi_interpolate_batch` and `voronoi_stats_batch`.
#[allow(clippy::too_many_arguments)]
fn execute_voronoi_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    stat: Option<&str>,
    src_areas: Option<&Bound<'py, PyAny>>,
    src_weights: Option<&Bound<'py, PyAny>>,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
    max_distance_m: Option<&Bound<'py, PyAny>>,
    fill_unassigned_nearest: Option<bool>,
    mir_tie_tolerance_m: Option<&Bound<'py, PyAny>>,
    lsm_weight_adjustment: Option<&Bound<'py, PyAny>>,
    disambiguate_max: Option<bool>,
    mir_default: bool,
    planet_radius_m: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    let parsed_stat = stat
        .map(|s| VoronoiStat::parse(s).map_err(error_to_py))
        .transpose()?;
    let prep = prepare_voronoi_inputs(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_areas,
        src_weights,
        src_lsm,
        tgt_lsm,
        max_distance_m,
        fill_unassigned_nearest,
        mir_tie_tolerance_m,
        lsm_weight_adjustment,
        disambiguate_max,
        mir_default,
        planet_radius_m,
    )?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        voronoi_dispatch_typed,
        (
            py,
            values,
            prep.s_lats.as_slice(),
            prep.s_lons.as_slice(),
            prep.t_lats.as_slice(),
            prep.t_lons.as_slice(),
            prep.weights.as_ref().map(Buf1D::as_slice),
            prep.s_lsm.as_ref().map(BufBoolMask::as_slice),
            prep.t_lsm.as_ref().map(BufBoolMask::as_slice),
            src_mask,
            &prep.cfg,
            parsed_stat,
            miss_enum,
        )
    )
}

/// Generate Voronoi batch `#[pyfunction]` wrappers sharing `execute_voronoi_batch`.
macro_rules! define_voronoi_batch_pyfn {
    (
        $(#[$meta:meta])*
        $fn_name:ident <$lt:lifetime>
    ) => {
        define_voronoi_batch_pyfn!(
            @emit
            $(#[$meta])*
            fn_name: $fn_name,
            lt: $lt,
            sig_stat: (),
            param_stat: (),
            stat_expr: None
        );
    };
    (
        $(#[$meta:meta])*
        $fn_name:ident <$lt:lifetime>,
        stat = $stat_default:literal
    ) => {
        define_voronoi_batch_pyfn!(
            @emit
            $(#[$meta])*
            fn_name: $fn_name,
            lt: $lt,
            sig_stat: (stat = $stat_default,),
            param_stat: (stat: &str,),
            stat_expr: Some(stat)
        );
    };
    (
        @emit
        $(#[$meta:meta])*
        fn_name: $fn_name:ident,
        lt: $lt:lifetime,
        sig_stat: ($($sig_stat:tt)*),
        param_stat: ($($param_stat:tt)*),
        stat_expr: $stat_expr:expr
    ) => {
        $(#[$meta])*
        #[pyfunction]
        #[pyo3(signature = (
            values,
            src_lats_rad,
            src_lons_rad,
            tgt_lats_rad,
            tgt_lons_rad,
            *,
            $($sig_stat)*
            src_areas=None,
            src_weights=None,
            src_lsm=None,
            tgt_lsm=None,
            src_mask=None,
            missing_mode="renormalize",
            max_distance_m=None,
            fill_unassigned_nearest=None,
            mir_tie_tolerance_m=None,
            lsm_weight_adjustment=None,
            disambiguate_max=None,
            mir_default=false,
            planet_radius_m=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn $fn_name<$lt>(
            py: Python<$lt>,
            values: &Bound<$lt, PyAny>,
            src_lats_rad: &Bound<$lt, PyAny>,
            src_lons_rad: &Bound<$lt, PyAny>,
            tgt_lats_rad: &Bound<$lt, PyAny>,
            tgt_lons_rad: &Bound<$lt, PyAny>,
            $($param_stat)*
            src_areas: Option<&Bound<$lt, PyAny>>,
            src_weights: Option<&Bound<$lt, PyAny>>,
            src_lsm: Option<&Bound<$lt, PyAny>>,
            tgt_lsm: Option<&Bound<$lt, PyAny>>,
            src_mask: Option<&Bound<$lt, PyAny>>,
            missing_mode: &str,
            max_distance_m: Option<&Bound<$lt, PyAny>>,
            fill_unassigned_nearest: Option<bool>,
            mir_tie_tolerance_m: Option<&Bound<$lt, PyAny>>,
            lsm_weight_adjustment: Option<&Bound<$lt, PyAny>>,
            disambiguate_max: Option<bool>,
            mir_default: bool,
            planet_radius_m: Option<&Bound<$lt, PyAny>>,
        ) -> PyResult<Bound<$lt, PyAny>> {
            execute_voronoi_batch(
                py,
                values,
                src_lats_rad,
                src_lons_rad,
                tgt_lats_rad,
                tgt_lons_rad,
                $stat_expr,
                src_areas,
                src_weights,
                src_lsm,
                tgt_lsm,
                src_mask,
                missing_mode,
                max_distance_m,
                fill_unassigned_nearest,
                mir_tie_tolerance_m,
                lsm_weight_adjustment,
                disambiguate_max,
                mir_default,
                planet_radius_m,
            )
        }
    };
}

define_voronoi_batch_pyfn!(
    /// ECMWF `MIR 1.30.2` `VoronoiMethod` source-to-target cell aggregation (`WeightedMean` / `Mean`).
    voronoi_interpolate_batch<'py>
);

define_voronoi_batch_pyfn!(
    /// ECMWF `MIR 1.30.2` `VoronoiStatistics`: all 13 cell-level statistical reductions.
    voronoi_stats_batch<'py>,
    stat = "mean"
);

#[inline]
fn fe_mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast 4-lane ILP 256-bit streaming digest for zero-copy `FePlan` cache lookup in `fullpos-py`.
#[derive(Debug, Clone, Copy)]
struct PyFeDigest256 {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

impl PyFeDigest256 {
    #[inline]
    const fn new() -> Self {
        Self {
            s0: 0x243f_6a88_85a3_08d3,
            s1: 0x1319_8a2e_0370_7344,
            s2: 0xa409_3822_299f_31d0,
            s3: 0x082e_fa98_ec4e_6c89,
        }
    }

    #[inline]
    fn mix_u64(&mut self, v: u64) {
        self.s0 = fe_mix64(self.s0 ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        self.s1 = self.s1.rotate_left(13).wrapping_add(self.s0);
    }

    #[inline]
    fn mix_4(&mut self, a: u64, b: u64, c: u64, d: u64) {
        self.s0 = self
            .s0
            .wrapping_add(a.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .rotate_left(27)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        self.s1 = self
            .s1
            .wrapping_add(b.wrapping_mul(0x94d0_49bb_1331_11eb))
            .rotate_left(31)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.s2 = self
            .s2
            .wrapping_add(c.wrapping_mul(0xd6e8_feb8_6659_fd93))
            .rotate_left(23)
            .wrapping_mul(0x94d0_49bb_1331_11eb);
        self.s3 = self
            .s3
            .wrapping_add(d.wrapping_mul(0xa076_1d64_78bd_642f))
            .rotate_left(29)
            .wrapping_mul(0xd6e8_feb8_6659_fd93);
    }

    fn mix_f64_slice(&mut self, data: &[f64]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(4);
        for ch in &mut chunks {
            self.mix_4(
                ch[0].to_bits(),
                ch[1].to_bits(),
                ch[2].to_bits(),
                ch[3].to_bits(),
            );
        }
        for &v in chunks.remainder() {
            self.mix_u64(v.to_bits());
        }
    }

    fn mix_bool_slice(&mut self, data: &[bool]) {
        self.mix_u64(data.len() as u64);
        let mut chunks = data.chunks_exact(32);
        for ch in &mut chunks {
            let mut w = [0_u64; 4];
            for (lane, grp) in w.iter_mut().zip(ch.chunks_exact(8)) {
                let mut b = 0_u64;
                for (i, &flag) in grp.iter().enumerate() {
                    if flag {
                        b |= 1_u64 << i;
                    }
                }
                *lane = b;
            }
            self.mix_4(w[0], w[1], w[2], w[3]);
        }
        let mut rem = 0_u64;
        for (i, &flag) in chunks.remainder().iter().enumerate() {
            if flag {
                rem |= 1_u64 << i;
            }
        }
        if !chunks.remainder().is_empty() {
            self.mix_u64(rem);
        }
    }

    #[inline]
    fn finish(self) -> [u64; 4] {
        let a = fe_mix64(self.s0 ^ self.s2.rotate_left(17));
        let b = fe_mix64(self.s1 ^ self.s3.rotate_left(29));
        let c = fe_mix64(self.s2 ^ a.rotate_left(41));
        let d = fe_mix64(self.s3 ^ b.rotate_left(11));
        [a, b, c, d]
    }
}

/// Zero-copy borrowed connectivity slice supporting C-contiguous `u32`, `i32`, and `i64`
/// arrays directly under Python's buffer protocol, with an owned fallback for non-contiguous
/// or exotic integer inputs.
enum BorrowedIndexSlice<'py> {
    ZeroCopyU32(PyReadonlyArrayDyn<'py, u32>),
    ZeroCopyI32(PyReadonlyArrayDyn<'py, i32>),
    ZeroCopyI64(PyReadonlyArrayDyn<'py, i64>),
    OwnedU32(Vec<u32>),
}

/// Lifetime-borrowed `Copy + Send + Sync` slice view passed across `py.detach`.
#[derive(Clone, Copy)]
enum IndexSliceRef<'a> {
    U32(&'a [u32]),
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl<'py> BorrowedIndexSlice<'py> {
    #[expect(
        clippy::expect_used,
        reason = "ZeroCopy variants are only constructed after verifying C-contiguity and arr.as_slice().is_ok()"
    )]
    fn as_ref(&self) -> IndexSliceRef<'_> {
        match self {
            Self::ZeroCopyU32(arr) => IndexSliceRef::U32(
                arr.as_slice()
                    .expect("ZeroCopyU32 variant verified C-contiguous"),
            ),
            Self::ZeroCopyI32(arr) => IndexSliceRef::I32(
                arr.as_slice()
                    .expect("ZeroCopyI32 variant verified C-contiguous"),
            ),
            Self::ZeroCopyI64(arr) => IndexSliceRef::I64(
                arr.as_slice()
                    .expect("ZeroCopyI64 variant verified C-contiguous"),
            ),
            Self::OwnedU32(vec) => IndexSliceRef::U32(vec.as_slice()),
        }
    }
}

impl IndexSliceRef<'_> {
    fn mix_digest(self, h: &mut PyFeDigest256) {
        match self {
            Self::U32(s) => {
                h.mix_u64(s.len() as u64);
                let mut chunks = s.chunks_exact(4);
                for ch in &mut chunks {
                    h.mix_4(ch[0] as u64, ch[1] as u64, ch[2] as u64, ch[3] as u64);
                }
                for &v in chunks.remainder() {
                    h.mix_u64(v as u64);
                }
            }
            Self::I32(s) => {
                h.mix_u64(s.len() as u64);
                let mut chunks = s.chunks_exact(4);
                for ch in &mut chunks {
                    // Non-negative `i32` widens identically to `u32 as u64`; negative values
                    // sign-extend with bit 63 set so they can never collide with valid `u32` keys.
                    h.mix_4(
                        (ch[0] as i64) as u64,
                        (ch[1] as i64) as u64,
                        (ch[2] as i64) as u64,
                        (ch[3] as i64) as u64,
                    );
                }
                for &v in chunks.remainder() {
                    h.mix_u64((v as i64) as u64);
                }
            }
            Self::I64(s) => {
                h.mix_u64(s.len() as u64);
                let mut chunks = s.chunks_exact(4);
                for ch in &mut chunks {
                    h.mix_4(ch[0] as u64, ch[1] as u64, ch[2] as u64, ch[3] as u64);
                }
                for &v in chunks.remainder() {
                    h.mix_u64(v as u64);
                }
            }
        }
    }

    fn to_u32_vec(self, name: &str) -> fullpos_core::Result<Vec<u32>> {
        match self {
            Self::U32(s) => Ok(s.to_vec()),
            Self::I32(s) => {
                let mut out = Vec::with_capacity(s.len());
                for &v in s {
                    if v < 0 {
                        return Err(FullposError::InvalidArgument(format!(
                            "{name} contains negative index {v}"
                        )));
                    }
                    out.push(v as u32);
                }
                Ok(out)
            }
            Self::I64(s) => {
                let mut out = Vec::with_capacity(s.len());
                for &v in s {
                    let idx = u32::try_from(v).map_err(|_| {
                        FullposError::InvalidArgument(format!("{name} index {v} out of u32 range"))
                    })?;
                    out.push(idx);
                }
                Ok(out)
            }
        }
    }

    fn to_u32_cells<const K: usize>(
        self,
        n_cells: usize,
        name: &str,
    ) -> fullpos_core::Result<Vec<[u32; K]>> {
        let mut out = Vec::with_capacity(n_cells);
        match self {
            Self::U32(s) => {
                for chunk in s.chunks_exact(K) {
                    let mut cell = [0_u32; K];
                    cell.copy_from_slice(chunk);
                    out.push(cell);
                }
            }
            Self::I32(s) => {
                for chunk in s.chunks_exact(K) {
                    let mut cell = [0_u32; K];
                    for c in 0..K {
                        if chunk[c] < 0 {
                            return Err(FullposError::InvalidArgument(format!(
                                "{name} contains negative index {}",
                                chunk[c]
                            )));
                        }
                        cell[c] = chunk[c] as u32;
                    }
                    out.push(cell);
                }
            }
            Self::I64(s) => {
                for chunk in s.chunks_exact(K) {
                    let mut cell = [0_u32; K];
                    for c in 0..K {
                        cell[c] = u32::try_from(chunk[c]).map_err(|_| {
                            FullposError::InvalidArgument(format!(
                                "{name} index {} out of u32 range",
                                chunk[c]
                            ))
                        })?;
                    }
                    out.push(cell);
                }
            }
        }
        Ok(out)
    }
}

fn borrow_index_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<BorrowedIndexSlice<'py>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, u32>>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{name} must be 1D, got {}D",
                arr.ndim()
            )));
        }
        if can_borrow_contiguous::<u32>(arr.as_untyped(), arr.is_c_contiguous())
            && arr.as_slice().is_ok()
        {
            return Ok(BorrowedIndexSlice::ZeroCopyU32(arr));
        }
        return Ok(BorrowedIndexSlice::OwnedU32(copy_nd_c(py, &arr)));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, i32>>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{name} must be 1D, got {}D",
                arr.ndim()
            )));
        }
        if can_borrow_contiguous::<i32>(arr.as_untyped(), arr.is_c_contiguous())
            && arr.as_slice().is_ok()
        {
            return Ok(BorrowedIndexSlice::ZeroCopyI32(arr));
        }
        let vals = copy_nd_c(py, &arr);
        let out = IndexSliceRef::I32(&vals)
            .to_u32_vec(name)
            .map_err(error_to_py)?;
        return Ok(BorrowedIndexSlice::OwnedU32(out));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, i64>>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{name} must be 1D, got {}D",
                arr.ndim()
            )));
        }
        if can_borrow_contiguous::<i64>(arr.as_untyped(), arr.is_c_contiguous())
            && arr.as_slice().is_ok()
        {
            return Ok(BorrowedIndexSlice::ZeroCopyI64(arr));
        }
        let vals = copy_nd_c(py, &arr);
        let out = IndexSliceRef::I64(&vals)
            .to_u32_vec(name)
            .map_err(error_to_py)?;
        return Ok(BorrowedIndexSlice::OwnedU32(out));
    }
    let coerced = coerce_contiguous_ndim(py, obj, "int64", 1, name, false)?;
    let arr = coerced.extract::<PyReadonlyArray1<'_, i64>>()?;
    let vals = if can_borrow_contiguous::<i64>(arr.as_untyped(), arr.is_c_contiguous()) {
        if let Ok(sl) = arr.as_slice() {
            return Ok(BorrowedIndexSlice::OwnedU32(
                IndexSliceRef::I64(sl)
                    .to_u32_vec(name)
                    .map_err(error_to_py)?,
            ));
        }
        copy_1d_c(py, &arr)
    } else {
        copy_1d_c(py, &arr)
    };
    let out = IndexSliceRef::I64(&vals)
        .to_u32_vec(name)
        .map_err(error_to_py)?;
    Ok(BorrowedIndexSlice::OwnedU32(out))
}

fn borrow_index_2d_cols<'py, const K: usize>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<(BorrowedIndexSlice<'py>, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, u32>>() {
        if arr.ndim() != 2 {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (n_cells, {K}), got {}D",
                arr.ndim()
            )));
        }
        let sh = arr.shape();
        if sh[1] != K {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (n_cells, {K}), got ({}, {})",
                sh[0], sh[1]
            )));
        }
        let n_cells = sh[0];
        if can_borrow_contiguous::<u32>(arr.as_untyped(), arr.is_c_contiguous())
            && arr.as_slice().is_ok()
        {
            return Ok((BorrowedIndexSlice::ZeroCopyU32(arr), n_cells));
        }
        return Ok((BorrowedIndexSlice::OwnedU32(copy_nd_c(py, &arr)), n_cells));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, i32>>() {
        if arr.ndim() != 2 {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (n_cells, {K}), got {}D",
                arr.ndim()
            )));
        }
        let sh = arr.shape();
        if sh[1] != K {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (n_cells, {K}), got ({}, {})",
                sh[0], sh[1]
            )));
        }
        let n_cells = sh[0];
        if can_borrow_contiguous::<i32>(arr.as_untyped(), arr.is_c_contiguous())
            && arr.as_slice().is_ok()
        {
            return Ok((BorrowedIndexSlice::ZeroCopyI32(arr), n_cells));
        }
        let vals = copy_nd_c(py, &arr);
        let out = IndexSliceRef::I32(&vals)
            .to_u32_vec(name)
            .map_err(error_to_py)?;
        return Ok((BorrowedIndexSlice::OwnedU32(out), n_cells));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, i64>>() {
        if arr.ndim() != 2 {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (n_cells, {K}), got {}D",
                arr.ndim()
            )));
        }
        let sh = arr.shape();
        if sh[1] != K {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (n_cells, {K}), got ({}, {})",
                sh[0], sh[1]
            )));
        }
        let n_cells = sh[0];
        if can_borrow_contiguous::<i64>(arr.as_untyped(), arr.is_c_contiguous())
            && arr.as_slice().is_ok()
        {
            return Ok((BorrowedIndexSlice::ZeroCopyI64(arr), n_cells));
        }
        let vals = copy_nd_c(py, &arr);
        let out = IndexSliceRef::I64(&vals)
            .to_u32_vec(name)
            .map_err(error_to_py)?;
        return Ok((BorrowedIndexSlice::OwnedU32(out), n_cells));
    }
    let coerced = coerce_contiguous_ndim(py, obj, "int64", 2, name, false)?;
    let arr = coerced.extract::<PyReadonlyArray2<'_, i64>>()?;
    let sh = arr.shape();
    if sh[1] != K {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n_cells, {K}), got ({}, {})",
            sh[0], sh[1]
        )));
    }
    let n_cells = sh[0];
    let vals = if can_borrow_contiguous::<i64>(arr.as_untyped(), arr.is_c_contiguous()) {
        if let Ok(sl) = arr.as_slice() {
            return Ok((
                BorrowedIndexSlice::OwnedU32(
                    IndexSliceRef::I64(sl)
                        .to_u32_vec(name)
                        .map_err(error_to_py)?,
                ),
                n_cells,
            ));
        }
        copy_2d_row_major(&arr, sh[0], sh[1])
    } else {
        copy_2d_row_major(&arr, sh[0], sh[1])
    };
    let out = IndexSliceRef::I64(&vals)
        .to_u32_vec(name)
        .map_err(error_to_py)?;
    Ok((BorrowedIndexSlice::OwnedU32(out), n_cells))
}

enum BorrowedFeMeshSpec<'py> {
    Curvilinear {
        ny: usize,
        nx: usize,
        periodic_x: bool,
        tripolar_north: bool,
    },
    Triangles {
        data: BorrowedIndexSlice<'py>,
        n_cells: usize,
    },
    Quads {
        data: BorrowedIndexSlice<'py>,
        n_cells: usize,
    },
    TrianglesAndQuads {
        tris: BorrowedIndexSlice<'py>,
        n_tris: usize,
        quads: BorrowedIndexSlice<'py>,
        n_quads: usize,
    },
    Mixed {
        offsets: BorrowedIndexSlice<'py>,
        vertices: BorrowedIndexSlice<'py>,
    },
}

#[derive(Clone, Copy)]
enum FeMeshSpecRef<'a> {
    Curvilinear {
        ny: usize,
        nx: usize,
        periodic_x: bool,
        tripolar_north: bool,
    },
    Triangles {
        data: IndexSliceRef<'a>,
        n_cells: usize,
    },
    Quads {
        data: IndexSliceRef<'a>,
        n_cells: usize,
    },
    TrianglesAndQuads {
        tris: IndexSliceRef<'a>,
        n_tris: usize,
        quads: IndexSliceRef<'a>,
        n_quads: usize,
    },
    Mixed {
        offsets: IndexSliceRef<'a>,
        vertices: IndexSliceRef<'a>,
    },
}

impl<'py> BorrowedFeMeshSpec<'py> {
    fn as_ref(&self) -> FeMeshSpecRef<'_> {
        match self {
            Self::Curvilinear {
                ny,
                nx,
                periodic_x,
                tripolar_north,
            } => FeMeshSpecRef::Curvilinear {
                ny: *ny,
                nx: *nx,
                periodic_x: *periodic_x,
                tripolar_north: *tripolar_north,
            },
            Self::Triangles { data, n_cells } => FeMeshSpecRef::Triangles {
                data: data.as_ref(),
                n_cells: *n_cells,
            },
            Self::Quads { data, n_cells } => FeMeshSpecRef::Quads {
                data: data.as_ref(),
                n_cells: *n_cells,
            },
            Self::TrianglesAndQuads {
                tris,
                n_tris,
                quads,
                n_quads,
            } => FeMeshSpecRef::TrianglesAndQuads {
                tris: tris.as_ref(),
                n_tris: *n_tris,
                quads: quads.as_ref(),
                n_quads: *n_quads,
            },
            Self::Mixed { offsets, vertices } => FeMeshSpecRef::Mixed {
                offsets: offsets.as_ref(),
                vertices: vertices.as_ref(),
            },
        }
    }
}

impl FeMeshSpecRef<'_> {
    #[inline]
    fn tag(self) -> u8 {
        match self {
            Self::Curvilinear { .. } => 1,
            Self::Triangles { .. } => 2,
            Self::Quads { .. } => 3,
            Self::TrianglesAndQuads { .. } => 4,
            Self::Mixed { .. } => 5,
        }
    }

    fn mix_digest(self, h: &mut PyFeDigest256) {
        h.mix_u64(self.tag() as u64);
        match self {
            Self::Curvilinear {
                ny,
                nx,
                periodic_x,
                tripolar_north,
            } => {
                h.mix_4(
                    ny as u64,
                    nx as u64,
                    u64::from(periodic_x),
                    u64::from(tripolar_north),
                );
            }
            Self::Triangles { data, n_cells } => {
                h.mix_u64(n_cells as u64);
                data.mix_digest(h);
            }
            Self::Quads { data, n_cells } => {
                h.mix_u64(n_cells as u64);
                data.mix_digest(h);
            }
            Self::TrianglesAndQuads {
                tris,
                n_tris,
                quads,
                n_quads,
            } => {
                h.mix_u64(n_tris as u64);
                tris.mix_digest(h);
                h.mix_u64(n_quads as u64);
                quads.mix_digest(h);
            }
            Self::Mixed { offsets, vertices } => {
                offsets.mix_digest(h);
                vertices.mix_digest(h);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn borrow_fe_mesh_spec<'py>(
    py: Python<'py>,
    triangles: Option<&Bound<'py, PyAny>>,
    quads: Option<&Bound<'py, PyAny>>,
    cell_offsets: Option<&Bound<'py, PyAny>>,
    cell_vertices: Option<&Bound<'py, PyAny>>,
    ny: Option<usize>,
    nx: Option<usize>,
    periodic_x: bool,
    tripolar_north: bool,
) -> PyResult<BorrowedFeMeshSpec<'py>> {
    let tris_opt = triangles.filter(|o| !o.is_none());
    let quads_opt = quads.filter(|o| !o.is_none());
    let off_opt = cell_offsets.filter(|o| !o.is_none());
    let vert_opt = cell_vertices.filter(|o| !o.is_none());

    if ny.is_some() || nx.is_some() {
        let (Some(ny_v), Some(nx_v)) = (ny, nx) else {
            return Err(PyValueError::new_err(
                "curvilinear FE mesh requires both `ny` and `nx`",
            ));
        };
        if tris_opt.is_some() || quads_opt.is_some() || off_opt.is_some() || vert_opt.is_some() {
            return Err(PyValueError::new_err(
                "pass either curvilinear (ny, nx) OR explicit connectivity (triangles/quads/cell_offsets), not both",
            ));
        }
        return Ok(BorrowedFeMeshSpec::Curvilinear {
            ny: ny_v,
            nx: nx_v,
            periodic_x,
            tripolar_north,
        });
    }

    if off_opt.is_some() || vert_opt.is_some() {
        let (Some(o_obj), Some(v_obj)) = (off_opt, vert_opt) else {
            return Err(PyValueError::new_err(
                "mixed CSR FE mesh requires both `cell_offsets` and `cell_vertices`",
            ));
        };
        if tris_opt.is_some() || quads_opt.is_some() {
            return Err(PyValueError::new_err(
                "pass either mixed CSR (cell_offsets, cell_vertices) OR triangles/quads, not both",
            ));
        }
        let offsets = borrow_index_1d(py, o_obj, "cell_offsets")?;
        let vertices = borrow_index_1d(py, v_obj, "cell_vertices")?;
        return Ok(BorrowedFeMeshSpec::Mixed { offsets, vertices });
    }

    match (tris_opt, quads_opt) {
        (Some(t_obj), Some(q_obj)) => {
            let (tris, n_tris) = borrow_index_2d_cols::<3>(py, t_obj, "triangles")?;
            let (quads, n_quads) = borrow_index_2d_cols::<4>(py, q_obj, "quads")?;
            Ok(BorrowedFeMeshSpec::TrianglesAndQuads {
                tris,
                n_tris,
                quads,
                n_quads,
            })
        }
        (Some(t_obj), None) => {
            let (data, n_cells) = borrow_index_2d_cols::<3>(py, t_obj, "triangles")?;
            Ok(BorrowedFeMeshSpec::Triangles { data, n_cells })
        }
        (None, Some(q_obj)) => {
            let (data, n_cells) = borrow_index_2d_cols::<4>(py, q_obj, "quads")?;
            Ok(BorrowedFeMeshSpec::Quads { data, n_cells })
        }
        (None, None) => Err(PyValueError::new_err(
            "fe_interpolate_batch requires one of `triangles`, `quads`, `(cell_offsets, cell_vertices)`, or curvilinear `(ny, nx)`",
        )),
    }
}

fn build_fe_mesh_from_ref(
    src_lats: &[f64],
    src_lons: &[f64],
    spec: FeMeshSpecRef<'_>,
) -> fullpos_core::Result<FeMesh> {
    match spec {
        FeMeshSpecRef::Curvilinear {
            ny,
            nx,
            periodic_x,
            tripolar_north,
        } => FeMesh::from_curvilinear_2d(src_lats, src_lons, ny, nx, periodic_x, tripolar_north),
        FeMeshSpecRef::Triangles { data, n_cells } => {
            let tris = data.to_u32_cells::<3>(n_cells, "triangles")?;
            FeMesh::from_triangles(src_lats.to_vec(), src_lons.to_vec(), tris)
        }
        FeMeshSpecRef::Quads { data, n_cells } => {
            let qds = data.to_u32_cells::<4>(n_cells, "quads")?;
            FeMesh::from_quads(src_lats.to_vec(), src_lons.to_vec(), qds)
        }
        FeMeshSpecRef::TrianglesAndQuads {
            tris,
            n_tris,
            quads,
            n_quads,
        } => {
            let tris_v = tris.to_u32_cells::<3>(n_tris, "triangles")?;
            let qds_v = quads.to_u32_cells::<4>(n_quads, "quads")?;
            let n_cells = tris_v.len() + qds_v.len();
            let mut offsets = Vec::with_capacity(n_cells + 1);
            let mut vertices = Vec::with_capacity(tris_v.len() * 3 + qds_v.len() * 4);
            offsets.push(0);
            for tri in tris_v {
                vertices.extend_from_slice(&tri);
                let off = u32::try_from(vertices.len()).map_err(|_| {
                    FullposError::InvalidArgument(
                        "combined triangles + quads vertex list exceeds u32::MAX".to_string(),
                    )
                })?;
                offsets.push(off);
            }
            for quad in qds_v {
                vertices.extend_from_slice(&quad);
                let off = u32::try_from(vertices.len()).map_err(|_| {
                    FullposError::InvalidArgument(
                        "combined triangles + quads vertex list exceeds u32::MAX".to_string(),
                    )
                })?;
                offsets.push(off);
            }
            FeMesh::from_mixed(src_lats.to_vec(), src_lons.to_vec(), offsets, vertices)
        }
        FeMeshSpecRef::Mixed { offsets, vertices } => {
            let off_v = offsets.to_u32_vec("cell_offsets")?;
            let vert_v = vertices.to_u32_vec("cell_vertices")?;
            FeMesh::from_mixed(src_lats.to_vec(), src_lons.to_vec(), off_v, vert_v)
        }
    }
}

#[inline]
fn opt_f64_bits(v: Option<f64>) -> Option<u64> {
    v.map(|x| {
        if x == 0.0 {
            0.0_f64.to_bits()
        } else {
            x.to_bits()
        }
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PyFeKey {
    digest: [u64; 4],
    n_src: usize,
    n_tgt: usize,
    mesh_tag: u8,
    has_lsm: bool,
    quad_mode: FeQuadMode,
    projection_fail: FeProjectionFail,
    lsm_weight_adjustment_bits: u64,
    validate_mesh: bool,
    semi_major_axis_bits: Option<u64>,
    semi_minor_axis_bits: Option<u64>,
    weight_prune_epsilon_bits: u64,
    epsilon_bits: u64,
    max_epsilon_attempts: usize,
    quad_newton_max_iters: usize,
}

static PY_FE_PLAN_CACHE: OnceLock<Mutex<Vec<(PyFeKey, Arc<FePlan>)>>> = OnceLock::new();

fn py_fe_plan_cache() -> &'static Mutex<Vec<(PyFeKey, Arc<FePlan>)>> {
    PY_FE_PLAN_CACHE.get_or_init(|| {
        Mutex::new(Vec::with_capacity(
            fullpos_core::runtime_config::fe_plan_cache_size().max(1),
        ))
    })
}

#[inline(never)]
fn resolve_fe_tolerances(
    epsilon: Option<&Bound<'_, PyAny>>,
    max_epsilon_attempts: Option<&Bound<'_, PyAny>>,
    quad_newton_max_iters: Option<&Bound<'_, PyAny>>,
) -> PyResult<(f64, usize, usize)> {
    let eps = extract_opt_f64(epsilon, "epsilon")?
        .unwrap_or_else(fullpos_core::runtime_config::fe_epsilon);
    if !eps.is_finite() || eps <= 0.0 {
        return Err(value_err(format!(
            "epsilon must be finite and > 0.0, got {eps}"
        )));
    }
    let max_attempts = extract_opt_usize(max_epsilon_attempts, "max_epsilon_attempts")?
        .unwrap_or_else(fullpos_core::runtime_config::fe_max_epsilon_attempts);
    let quad_iters = extract_opt_usize(quad_newton_max_iters, "quad_newton_max_iters")?
        .unwrap_or_else(fullpos_core::runtime_config::fe_quad_newton_max_iters);
    Ok((eps, max_attempts, quad_iters))
}

#[allow(clippy::too_many_arguments)]
fn compute_py_fe_key(
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    mesh_spec: FeMeshSpecRef<'_>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    options: FeOptions,
    epsilon: f64,
    max_epsilon_attempts: usize,
    quad_newton_max_iters: usize,
) -> PyFeKey {
    let mut h = PyFeDigest256::new();
    h.mix_f64_slice(src_lats);
    h.mix_f64_slice(src_lons);
    h.mix_f64_slice(tgt_lats);
    h.mix_f64_slice(tgt_lons);
    mesh_spec.mix_digest(&mut h);
    if let (Some(s), Some(t)) = (src_lsm, tgt_lsm) {
        h.mix_bool_slice(s);
        h.mix_bool_slice(t);
    }
    let lsm_adj_bits = if options.lsm_weight_adjustment == 0.0 {
        0.0_f64.to_bits()
    } else {
        options.lsm_weight_adjustment.to_bits()
    };
    let resolved_prune = options
        .weight_prune_epsilon
        .unwrap_or_else(fullpos_core::runtime_config::weight_prune_epsilon);
    let weight_prune_epsilon_bits = if resolved_prune == 0.0 {
        0.0_f64.to_bits()
    } else {
        resolved_prune.to_bits()
    };
    PyFeKey {
        digest: h.finish(),
        n_src: src_lats.len(),
        n_tgt: tgt_lats.len(),
        mesh_tag: mesh_spec.tag(),
        has_lsm: src_lsm.is_some() && tgt_lsm.is_some(),
        quad_mode: options.quad_mode,
        projection_fail: options.projection_fail,
        lsm_weight_adjustment_bits: lsm_adj_bits,
        validate_mesh: options.validate_mesh,
        semi_major_axis_bits: opt_f64_bits(options.semi_major_axis),
        semi_minor_axis_bits: opt_f64_bits(options.semi_minor_axis),
        weight_prune_epsilon_bits,
        epsilon_bits: epsilon.to_bits(),
        max_epsilon_attempts,
        quad_newton_max_iters,
    }
}

/// Zero-copy-keyed LRU `FePlan` lookup (avoids per-call `FeMesh` cloning and quad
/// regeneration on repeated `fe_interpolate_batch` calls, including `missing_mode` switches).
#[allow(clippy::too_many_arguments)]
fn get_or_build_py_fe_plan(
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    mesh_spec: FeMeshSpecRef<'_>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    options: FeOptions,
    epsilon: f64,
    max_epsilon_attempts: usize,
    quad_newton_max_iters: usize,
) -> fullpos_core::Result<Arc<FePlan>> {
    let key = compute_py_fe_key(
        src_lats,
        src_lons,
        tgt_lats,
        tgt_lons,
        mesh_spec,
        src_lsm,
        tgt_lsm,
        options,
        epsilon,
        max_epsilon_attempts,
        quad_newton_max_iters,
    );
    {
        let mut guard = py_fe_plan_cache()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let entry = guard.remove(pos);
            let plan = Arc::clone(&entry.1);
            guard.push(entry);
            return Ok(plan);
        }
    }
    let mesh = build_fe_mesh_from_ref(src_lats, src_lons, mesh_spec)?;
    let plan = Arc::new(FePlan::build_with_tolerances(
        &mesh,
        tgt_lats,
        tgt_lons,
        src_lsm,
        tgt_lsm,
        options,
        epsilon,
        max_epsilon_attempts,
        quad_newton_max_iters,
    )?);
    drop(mesh);
    {
        let mut guard = py_fe_plan_cache()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let entry = guard.remove(pos);
            let existing = Arc::clone(&entry.1);
            guard.push(entry);
            return Ok(existing);
        }
        let limit = fullpos_core::runtime_config::fe_plan_cache_size().max(1);
        while guard.len() >= limit {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&plan)));
    }
    Ok(plan)
}

struct FePrepared<'py> {
    s_lats: Buf1D<'py, f64>,
    s_lons: Buf1D<'py, f64>,
    t_lats: Buf1D<'py, f64>,
    t_lons: Buf1D<'py, f64>,
    mesh_spec: BorrowedFeMeshSpec<'py>,
    s_lsm: Option<BufBoolMask<'py>>,
    t_lsm: Option<BufBoolMask<'py>>,
    options: FeOptions,
    eps: f64,
    max_attempts: usize,
    quad_iters: usize,
}

#[allow(clippy::too_many_arguments)]
fn prepare_fe_inputs<'py>(
    py: Python<'py>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    triangles: Option<&Bound<'py, PyAny>>,
    quads: Option<&Bound<'py, PyAny>>,
    cell_offsets: Option<&Bound<'py, PyAny>>,
    cell_vertices: Option<&Bound<'py, PyAny>>,
    ny: Option<usize>,
    nx: Option<usize>,
    periodic_x: bool,
    tripolar_north: bool,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    quad_mode: &str,
    projection_fail: &str,
    missing_mode: &str,
    lsm_weight_adjustment: f64,
    validate_mesh: bool,
    epsilon: Option<&Bound<'py, PyAny>>,
    max_epsilon_attempts: Option<&Bound<'py, PyAny>>,
    quad_newton_max_iters: Option<&Bound<'py, PyAny>>,
    semi_major_axis: Option<&Bound<'py, PyAny>>,
    semi_minor_axis: Option<&Bound<'py, PyAny>>,
    weight_prune_epsilon: Option<&Bound<'py, PyAny>>,
) -> PyResult<FePrepared<'py>> {
    let (eps, max_attempts, quad_iters) =
        resolve_fe_tolerances(epsilon, max_epsilon_attempts, quad_newton_max_iters)?;
    let semi_major_axis = extract_opt_f64(semi_major_axis, "semi_major_axis")?;
    let semi_minor_axis = extract_opt_f64(semi_minor_axis, "semi_minor_axis")?;
    let weight_prune_epsilon = extract_opt_f64(weight_prune_epsilon, "weight_prune_epsilon")?;
    let (s_lats, s_lons, t_lats, t_lons) = borrow_src_tgt_coords(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        false,
    )?;
    let n_src = s_lats.len();
    let n_tgt = t_lats.len();
    let mesh_spec = borrow_fe_mesh_spec(
        py,
        triangles,
        quads,
        cell_offsets,
        cell_vertices,
        ny,
        nx,
        periodic_x,
        tripolar_north,
    )?;
    let (s_lsm, t_lsm) = borrow_optional_lsm_pair(py, src_lsm, tgt_lsm, n_src, n_tgt)?;
    let options = FeOptions {
        quad_mode: parse_fe_quad_mode(quad_mode)?,
        projection_fail: parse_fe_projection_fail(projection_fail)?,
        missing_mode: parse_missing_value_mode(missing_mode)?,
        lsm_weight_adjustment,
        validate_mesh,
        semi_major_axis,
        semi_minor_axis,
        weight_prune_epsilon,
    };
    Ok(FePrepared {
        s_lats,
        s_lons,
        t_lats,
        t_lons,
        mesh_spec,
        s_lsm,
        t_lsm,
        options,
        eps,
        max_attempts,
        quad_iters,
    })
}

#[allow(clippy::too_many_arguments)]
fn fe_interpolate_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_lats: &[f64],
    src_lons: &[f64],
    tgt_lats: &[f64],
    tgt_lons: &[f64],
    mesh_spec: FeMeshSpecRef<'_>,
    src_lsm: Option<&[bool]>,
    tgt_lsm: Option<&[bool]>,
    src_mask: Option<&Bound<'py, PyAny>>,
    options: FeOptions,
    epsilon: f64,
    max_epsilon_attempts: usize,
    quad_newton_max_iters: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let n_src = src_lats.len();
    let n_tgt = tgt_lats.len();
    let val_b = borrow_nd_c::<T>(py, values, "values", T::DTYPE_NAME)?;
    let val_s = val_b.as_slice();
    let nfields_opt = validate_1d_or_2d_src_shape(
        val_b.shape(),
        n_src,
        "src_lats_rad length",
        "fe_interpolate_batch expects 1D (n_src,) or 2D (nfields, n_src)",
    )?;
    let mask_b = borrow_src_mask_for_shape(py, src_mask, nfields_opt, n_src)?;
    let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
    let nf = nfields_opt.unwrap_or(1);
    let out = detach_scoped(py, || {
        let plan = get_or_build_py_fe_plan(
            src_lats,
            src_lons,
            tgt_lats,
            tgt_lons,
            mesh_spec,
            src_lsm,
            tgt_lsm,
            options,
            epsilon,
            max_epsilon_attempts,
            quad_newton_max_iters,
        )?;
        let masked = apply_optional_mask_to_nan(val_s, nf, n_src, mask_s);
        let input = masked.as_deref().unwrap_or(val_s);
        match nfields_opt {
            None => {
                let mut out = vec![T::ZERO; plan.n_tgt()];
                plan.apply_single_into_with_mode(input, &mut out, options.missing_mode)?;
                Ok::<Vec<T>, FullposError>(out)
            }
            Some(nf) => {
                let total = nf.checked_mul(plan.n_tgt()).ok_or_else(|| {
                    FullposError::InvalidArgument("FE output batch size overflow".into())
                })?;
                let mut out = vec![T::ZERO; total];
                plan.apply_batch_into_with_mode(input, nf, &mut out, options.missing_mode)?;
                Ok::<Vec<T>, FullposError>(out)
            }
        }
    })
    .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(
        py,
        out,
        if nfields_opt.is_none() { 1 } else { 2 },
        nf,
        n_tgt,
    )
}

/// ECMWF `MIR 1.30.2` `FiniteElement` interpolation for unstructured triangle/quad meshes and
/// curvilinear 2D ocean (`ORCA` / NEMO) grids.
#[pyfunction]
#[pyo3(signature = (
    values,
    src_lats_rad,
    src_lons_rad,
    tgt_lats_rad,
    tgt_lons_rad,
    *,
    triangles=None,
    quads=None,
    cell_offsets=None,
    cell_vertices=None,
    ny=None,
    nx=None,
    periodic_x=false,
    tripolar_north=false,
    src_lsm=None,
    tgt_lsm=None,
    src_mask=None,
    quad_mode="isoparametric",
    projection_fail="missing_value",
    missing_mode="missing_if_heaviest",
    lsm_weight_adjustment=0.0,
    validate_mesh=false,
    epsilon=None,
    max_epsilon_attempts=None,
    quad_newton_max_iters=None,
    semi_major_axis=None,
    semi_minor_axis=None,
    weight_prune_epsilon=None
))]
#[allow(clippy::too_many_arguments)]
fn fe_interpolate_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    triangles: Option<&Bound<'py, PyAny>>,
    quads: Option<&Bound<'py, PyAny>>,
    cell_offsets: Option<&Bound<'py, PyAny>>,
    cell_vertices: Option<&Bound<'py, PyAny>>,
    ny: Option<crate::ffi::StrictUsize>,
    nx: Option<crate::ffi::StrictUsize>,
    periodic_x: bool,
    tripolar_north: bool,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    src_mask: Option<&Bound<'py, PyAny>>,
    quad_mode: &str,
    projection_fail: &str,
    missing_mode: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lsm_weight_adjustment: f64,
    validate_mesh: bool,
    epsilon: Option<&Bound<'py, PyAny>>,
    max_epsilon_attempts: Option<&Bound<'py, PyAny>>,
    quad_newton_max_iters: Option<&Bound<'py, PyAny>>,
    semi_major_axis: Option<&Bound<'py, PyAny>>,
    semi_minor_axis: Option<&Bound<'py, PyAny>>,
    weight_prune_epsilon: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let ny = ny.map(|v| v.0);
    let nx = nx.map(|v| v.0);
    let prep = prepare_fe_inputs(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        triangles,
        quads,
        cell_offsets,
        cell_vertices,
        ny,
        nx,
        periodic_x,
        tripolar_north,
        src_lsm,
        tgt_lsm,
        quad_mode,
        projection_fail,
        missing_mode,
        lsm_weight_adjustment,
        validate_mesh,
        epsilon,
        max_epsilon_attempts,
        quad_newton_max_iters,
        semi_major_axis,
        semi_minor_axis,
        weight_prune_epsilon,
    )?;

    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        fe_interpolate_typed,
        (
            py,
            values,
            prep.s_lats.as_slice(),
            prep.s_lons.as_slice(),
            prep.t_lats.as_slice(),
            prep.t_lons.as_slice(),
            prep.mesh_spec.as_ref(),
            prep.s_lsm.as_ref().map(BufBoolMask::as_slice),
            prep.t_lsm.as_ref().map(BufBoolMask::as_slice),
            src_mask,
            prep.options,
            prep.eps,
            prep.max_attempts,
            prep.quad_iters,
        )
    )
}

/// Compute `MIR 1.30.2` `CalculateCellLongestDiagonal` [meters] on a triangle/quad/curvilinear mesh.
#[pyfunction]
#[pyo3(signature = (
    src_lats_rad,
    src_lons_rad,
    *,
    triangles=None,
    quads=None,
    cell_offsets=None,
    cell_vertices=None,
    ny=None,
    nx=None,
    periodic_x=false,
    tripolar_north=false,
    semi_major_axis=None,
    semi_minor_axis=None
))]
#[allow(clippy::too_many_arguments)]
fn fe_longest_diagonal<'py>(
    py: Python<'py>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    triangles: Option<&Bound<'py, PyAny>>,
    quads: Option<&Bound<'py, PyAny>>,
    cell_offsets: Option<&Bound<'py, PyAny>>,
    cell_vertices: Option<&Bound<'py, PyAny>>,
    ny: Option<crate::ffi::StrictUsize>,
    nx: Option<crate::ffi::StrictUsize>,
    periodic_x: bool,
    tripolar_north: bool,
    semi_major_axis: Option<&Bound<'py, PyAny>>,
    semi_minor_axis: Option<&Bound<'py, PyAny>>,
) -> PyResult<f64> {
    let ny = ny.map(|v| v.0);
    let nx = nx.map(|v| v.0);
    let semi_major_axis = extract_opt_f64(semi_major_axis, "semi_major_axis")?;
    let semi_minor_axis = extract_opt_f64(semi_minor_axis, "semi_minor_axis")?;
    let s_lats_b = borrow_1d::<f64>(py, src_lats_rad, "array", "float64")?;
    let s_lons_b = borrow_1d::<f64>(py, src_lons_rad, "array", "float64")?;
    if s_lats_b.as_slice().len() != s_lons_b.as_slice().len() {
        return Err(PyValueError::new_err(
            "src_lats_rad and src_lons_rad must have equal length",
        ));
    }
    let mesh_spec_b = borrow_fe_mesh_spec(
        py,
        triangles,
        quads,
        cell_offsets,
        cell_vertices,
        ny,
        nx,
        periodic_x,
        tripolar_north,
    )?;
    let mesh_spec = mesh_spec_b.as_ref();
    let s_lats = s_lats_b.as_slice();
    let s_lons = s_lons_b.as_slice();
    detach_scoped(py, || {
        let mesh = build_fe_mesh_from_ref(s_lats, s_lons, mesh_spec)?;
        rs_calculate_cell_longest_diagonal_with_figure(&mesh, semi_major_axis, semi_minor_axis)
    })
    .map_err(error_to_py)
}

fn csr_to_py_tuple<'py>(py: Python<'py>, csr: CsrWeights) -> PyResult<Bound<'py, PyTuple>> {
    let row_ptr = PyArray1::from_vec(py, csr.row_ptr);
    let col_idx = PyArray1::from_vec(py, csr.col_idx);
    let weights = PyArray1::from_vec(py, csr.weights);
    PyTuple::new(
        py,
        [
            row_ptr.into_any(),
            col_idx.into_any(),
            weights.into_any(),
            PyTuple::new(py, [csr.n_tgt, csr.n_src])?.into_any(),
        ],
    )
}

fn csr_apply_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let ndim: usize = values.getattr("ndim")?.extract()?;
    let n_tgt = row_ptr.len().saturating_sub(1);
    if ndim == 1 {
        let vals_b = borrow_1d::<T>(py, values, "array", T::DTYPE_NAME)?;
        let vals = vals_b.as_slice();
        let mask_b = borrow_optional_bool_mask_1d(py, src_mask, n_src, "src_mask")?;
        let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
        let out = detach_scoped(py, || {
            rs_apply_csr_batch(
                row_ptr,
                col_idx,
                weights,
                n_src,
                vals,
                1,
                mask_s,
                missing_mode,
            )
        })
        .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    } else if ndim == 2 {
        let vals_b = borrow_2d_c::<T>(py, values, "array", T::DTYPE_NAME)?;
        let (nfields, cols) = vals_b.shape();
        if cols != n_src {
            return Err(PyValueError::new_err(format!(
                "expected trailing source dimension {n_src}, got {cols}"
            )));
        }
        let mask_b = borrow_optional_bool_mask_batch(py, src_mask, nfields, n_src, "source_mask")?;
        let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
        let vals = vals_b.as_slice();
        let out = detach_scoped(py, || {
            rs_apply_csr_batch(
                row_ptr,
                col_idx,
                weights,
                n_src,
                vals,
                nfields,
                mask_s,
                missing_mode,
            )
        })
        .map_err(error_to_py)?;
        into_c_pyarray2(py, out, nfields, n_tgt)
    } else {
        Err(PyValueError::new_err(format!(
            "csr_apply_batch expects 1D or 2D array, got {ndim}D"
        )))
    }
}

/// Execute a precomputed CSR weight matrix `(row_ptr, col_idx, weights)` (including zero-copy
/// read-only `mmap` views) against a 1D `(n_src,)` or 2D `(nfields, n_src)` `f32`/`f64` array.
#[pyfunction]
#[pyo3(signature = (values, row_ptr, col_idx, weights, n_src, src_mask=None, missing_mode="missing_if_heaviest"))]
#[allow(clippy::too_many_arguments)]
fn csr_apply_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    row_ptr: &Bound<'py, PyAny>,
    col_idx: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    n_src: crate::ffi::StrictUsize,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let n_src = n_src.0;
    let rp_b = borrow_1d::<u64>(py, row_ptr, "array", "uint64")?;
    let ci_b = borrow_1d::<u32>(py, col_idx, "array", "uint32")?;
    let w_b = borrow_1d::<f64>(py, weights, "array", "float64")?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        csr_apply_typed,
        (
            py,
            values,
            rp_b.as_slice(),
            ci_b.as_slice(),
            w_b.as_slice(),
            n_src,
            src_mask,
            miss_enum,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn csr_apply_into_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    row_ptr: &[u64],
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    out: &Bound<'py, PyAny>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let ndim: usize = values.getattr("ndim")?.extract()?;
    let n_tgt = row_ptr.len().saturating_sub(1);
    if ndim == 1 {
        let vals_b = borrow_1d::<T>(py, values, "array", T::DTYPE_NAME)?;
        let vals = vals_b.as_slice();
        if vals.len() != n_src {
            return Err(PyValueError::new_err(format!(
                "expected {n_src} elements, got {}",
                vals.len()
            )));
        }
        let mask_b = borrow_optional_bool_mask_1d(py, src_mask, n_src, "src_mask")?;
        let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
        let mut out_rw = borrow_mut_c_array_disjoint::<T>(
            out,
            T::DTYPE_NAME,
            "out",
            n_tgt,
            &[
                ByteSpan::from_slice("values", vals),
                ByteSpan::from_slice("row_ptr", row_ptr),
                ByteSpan::from_slice("col_idx", col_idx),
                ByteSpan::from_slice("weights", weights),
                ByteSpan::from_slice("src_mask", mask_s.unwrap_or(&[])),
            ],
        )?;
        let out_slice = out_rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("out buffer error: {e}")))?;
        detach_scoped(py, || {
            rs_apply_csr_into_slice(
                row_ptr,
                col_idx,
                weights,
                n_src,
                vals,
                1,
                mask_s,
                missing_mode,
                out_slice,
            )
        })
        .map_err(error_to_py)?;
        Ok(out.clone())
    } else if ndim == 2 {
        let vals_b = borrow_2d_c::<T>(py, values, "array", T::DTYPE_NAME)?;
        let (nfields, cols) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        if cols != n_src {
            return Err(PyValueError::new_err(format!(
                "expected trailing source dimension {n_src}, got {cols}"
            )));
        }
        let mask_b = borrow_optional_bool_mask_batch(py, src_mask, nfields, n_src, "source_mask")?;
        let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
        let vals = vals_b.as_slice();
        let expected_out = nfields
            .checked_mul(n_tgt)
            .ok_or_else(|| PyValueError::new_err("output buffer length overflows usize"))?;
        let mut out_rw = borrow_mut_c_array_disjoint::<T>(
            out,
            T::DTYPE_NAME,
            "out",
            expected_out,
            &[
                ByteSpan::from_slice("values", vals),
                ByteSpan::from_slice("row_ptr", row_ptr),
                ByteSpan::from_slice("col_idx", col_idx),
                ByteSpan::from_slice("weights", weights),
                ByteSpan::from_slice("src_mask", mask_s.unwrap_or(&[])),
            ],
        )?;
        let out_slice = out_rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("out buffer error: {e}")))?;
        detach_scoped(py, || {
            rs_apply_csr_into_slice(
                row_ptr,
                col_idx,
                weights,
                n_src,
                vals,
                nfields,
                mask_s,
                missing_mode,
                out_slice,
            )
        })
        .map_err(error_to_py)?;
        Ok(out.clone())
    } else {
        Err(PyValueError::new_err(format!(
            "csr_apply_batch_into expects 1D or 2D array, got {ndim}D"
        )))
    }
}

/// Zero-allocation CSR weight matrix application directly into a caller-provided C-contiguous
/// writable `out` buffer (`(n_tgt,)` or `(nfields, n_tgt)` / `(nfields, nlat, nlon)`).
#[pyfunction]
#[pyo3(signature = (values, row_ptr, col_idx, weights, n_src, out, src_mask=None, missing_mode="missing_if_heaviest"))]
#[allow(clippy::too_many_arguments)]
fn csr_apply_batch_into<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    row_ptr: &Bound<'py, PyAny>,
    col_idx: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    n_src: crate::ffi::StrictUsize,
    out: &Bound<'py, PyAny>,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let n_src = n_src.0;
    let rp_b = borrow_1d::<u64>(py, row_ptr, "array", "uint64")?;
    let ci_b = borrow_1d::<u32>(py, col_idx, "array", "uint32")?;
    let w_b = borrow_1d::<f64>(py, weights, "array", "float64")?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        csr_apply_into_typed,
        (
            py,
            values,
            rp_b.as_slice(),
            ci_b.as_slice(),
            w_b.as_slice(),
            n_src,
            out,
            src_mask,
            miss_enum,
        )
    )
}

/// Analytically estimate the heap byte footprint of a horizontal interpolation plan
/// without building or caching the plan.
#[pyfunction]
#[pyo3(signature = (n_src, n_tgt, method="bilinear", *, n_slat=None, n_unique_rings=None, n_tlat=None, n_tlon=None))]
#[allow(clippy::too_many_arguments)]
fn horizontal_plan_footprint_bytes(
    n_src: crate::ffi::StrictUsize,
    n_tgt: crate::ffi::StrictUsize,
    method: &str,
    n_slat: Option<crate::ffi::StrictUsize>,
    n_unique_rings: Option<crate::ffi::StrictUsize>,
    n_tlat: Option<crate::ffi::StrictUsize>,
    n_tlon: Option<crate::ffi::StrictUsize>,
) -> PyResult<usize> {
    let n_src = n_src.0;
    let n_tgt = n_tgt.0;
    let n_slat = n_slat.map(|v| v.0);
    let n_unique_rings = n_unique_rings.map(|v| v.0);
    let n_tlat = n_tlat.map(|v| v.0);
    let n_tlon = n_tlon.map(|v| v.0);
    let norm = method.trim().to_ascii_lowercase().replace('-', "_");
    let canonical = match norm.as_str() {
        "4" | "fpint4" | "fpint4x" | "bilinear" => "bilinear",
        "12"
        | "fpint12"
        | "fpint12_monotonic"
        | "quadratic12"
        | "quadratic12_monotonic"
        | "monotonic"
        | "monotonic12"
        | "quadratic" => "quadratic12",
        "cubic_qm" | "bicubic_qm" | "laqmlimiter" | "cubic" | "bicubic" => "cubic_qm",
        "weno" | "laitri_weno" | "cubic_weno" => "weno",
        "nearest" | "nearest_neighbour" | "nearest_neighbor" | "fpnear" | "nn" => "nearest",
        "average" | "avg" | "fpavg" | "masked_average" => "average",
        "masked" => "masked",
        "conservative" | "gridbox" | "area_weighted" | "gridbox_statistics" | "gridbox_stats" => {
            "conservative"
        }
        "conservative_2nd" | "conservative2" | "conservative2nd" | "gridbox_2nd"
        | "area_weighted_2nd" => "conservative_2nd",
        "knn" | "nearest_lsm" | "nearest_lsm_lowest_index" => "knn",
        "voronoi" => "voronoi",
        "fe" | "finite_element" => "fe",
        "restructure" => "restructure",
        "healpix" => "healpix",
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported horizontal method {other:?}"
            )));
        }
    };

    let separable_dims = match (n_tlat, n_tlon) {
        (Some(ny), Some(nx)) if ny >= 2 && nx >= 2 && ny.saturating_mul(nx) == n_tgt => {
            Some((ny, nx))
        }
        _ => None,
    };

    let plan_bytes = match canonical {
        "bilinear" | "quadratic12" | "cubic_qm" | "weno" => {
            if let Some((ny, nx)) = separable_dims {
                let rings = n_unique_rings.unwrap_or_else(|| n_slat.unwrap_or(1).min(ny));
                let ring_bytes = rings.saturating_mul(nx).saturating_mul(12);
                let row_stride = if canonical == "weno" { 176 } else { 112 };
                let row_bytes = ny.saturating_mul(row_stride);
                let polar_bytes = 2_usize.saturating_mul(nx).saturating_mul(4);
                ring_bytes
                    .saturating_add(row_bytes)
                    .saturating_add(polar_bytes)
            } else {
                let per_tgt = match canonical {
                    "bilinear" => 48,
                    "quadratic12" => 144,
                    "cubic_qm" => 192,
                    _ => 208,
                };
                n_tgt.saturating_mul(per_tgt)
            }
        }
        "nearest" => n_tgt.saturating_mul(8),
        "average" => n_tgt.saturating_mul(48),
        "masked" => n_tgt.saturating_mul(48).saturating_add(n_src),
        "conservative" => {
            let nnz_est = n_tgt.saturating_mul(4).max(n_src);
            n_tgt
                .saturating_mul(8)
                .saturating_add(nnz_est.saturating_mul(12))
        }
        "conservative_2nd" => {
            let nnz_est = n_tgt.saturating_mul(4).max(n_src);
            n_tgt
                .saturating_mul(8)
                .saturating_add(nnz_est.saturating_mul(12))
                .saturating_add(n_src.saturating_mul(64))
        }
        "knn" | "fe" | "healpix" => n_tgt
            .saturating_mul(48)
            .saturating_add(if canonical == "fe" {
                n_src.saturating_mul(32)
            } else {
                0
            }),
        "voronoi" => n_tgt
            .saturating_mul(8)
            .saturating_add(n_tgt.saturating_mul(72)),
        "restructure" => n_tgt.saturating_mul(12),
        _ => unreachable!(),
    };

    let grid_bytes = n_slat
        .unwrap_or(0)
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<usize>());
    Ok(plan_bytes.saturating_add(grid_bytes))
}

#[pyfunction]
#[pyo3(signature = (nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None, polar_mode="legacy"))]
#[allow(clippy::too_many_arguments)]
fn csr_extract_regular<'py>(
    py: Python<'py>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    monotonic: Option<&Bound<'py, PyAny>>,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let (parsed_method, mono, parsed_polar) = parse_regular_options(method, monotonic, polar_mode)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();
    let csr = detach_scoped(py, || {
        let plan = global_horizontal_cache().get_or_build_regular_for_grid_with_polar_mode(
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            parsed_polar,
        )?;
        plan.to_csr()
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
#[pyo3(signature = (nloen, source_lats, target_lats, target_lons, method="nearest", kslwide=1))]
fn csr_extract_halo<'py>(
    py: Python<'py>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    method: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_i32)] kslwide: i32,
) -> PyResult<Bound<'py, PyTuple>> {
    let (parsed_method, kslw) = parse_halo_options(method, kslwide)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();
    let csr = detach_scoped(py, || {
        let plan = global_horizontal_cache().get_or_build_halo_for_grid(
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            kslw,
        )?;
        plan.to_csr()
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
fn csr_extract_conservative<'py>(
    py: Python<'py>,
    source_grid: &Bound<'py, PyAny>,
    target_grid: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let src_grid = parse_conservative_grid(py, source_grid)?;
    let tgt_grid = parse_conservative_grid(py, target_grid)?;
    let csr = detach_scoped(py, || {
        let plan = global_conservative_cache().get_or_build(&src_grid, &tgt_grid)?;
        plan.to_csr()
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
#[pyo3(signature = (nside, target_lats_rad, target_lons_rad, order="ring", method="bilinear"))]
fn csr_extract_healpix<'py>(
    py: Python<'py>,
    nside: crate::ffi::StrictUsize,
    target_lats_rad: &Bound<'py, PyAny>,
    target_lons_rad: &Bound<'py, PyAny>,
    order: &str,
    method: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let nside = nside.0;
    let spec = parse_healpix_spec(nside, order)?;
    let meth = HealpixInterpMethod::parse(method).map_err(error_to_py)?;
    let t_lats_b = borrow_1d::<f64>(py, target_lats_rad, "array", "float64")?;
    let t_lons_b = borrow_1d::<f64>(py, target_lons_rad, "array", "float64")?;
    let t_lats = t_lats_b.as_slice();
    let t_lons = t_lons_b.as_slice();
    let csr = detach_scoped(py, || {
        let plan = global_healpix_cache().get_or_build(spec, t_lats, t_lons, meth)?;
        plan.to_csr()
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
#[pyo3(signature = (source_nside, target_nside, source_order="ring", target_order="ring", method="bilinear"))]
fn csr_extract_healpix_to_healpix<'py>(
    py: Python<'py>,
    source_nside: crate::ffi::StrictUsize,
    target_nside: crate::ffi::StrictUsize,
    source_order: &str,
    target_order: &str,
    method: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let source_nside = source_nside.0;
    let target_nside = target_nside.0;
    let src_spec = parse_healpix_spec(source_nside, source_order)?;
    let tgt_spec = parse_healpix_spec(target_nside, target_order)?;
    let meth = HealpixInterpMethod::parse(method).map_err(error_to_py)?;
    let csr = detach_scoped(py, || {
        if src_spec.nside == tgt_spec.nside {
            rs_extract_healpix_same_nside_csr(src_spec, tgt_spec)
        } else {
            let (t_lats, t_lons) = rs_healpix_pixel_latlon_rad(tgt_spec);
            let plan = global_healpix_cache().get_or_build(src_spec, &t_lats, &t_lons, meth)?;
            plan.to_csr()
        }
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
#[pyo3(signature = (
    src_lats_rad,
    src_lons_rad,
    tgt_lats_rad,
    tgt_lons_rad,
    pick="n_closest",
    k=4,
    radius_m=None,
    weighting="inverse_distance",
    weight_radius_m=None,
    power=None,
    sigma_m=None,
    delta_m=None,
    src_lsm=None,
    tgt_lsm=None,
    lsm_adjustment=DEFAULT_LSM_WEIGHT_ADJUSTMENT,
    cressman_fallback_nearest=true,
    stable_ties=true,
    distance_tolerance_m=None,
    weight_prune_epsilon=None,
    planet_radius_m=None
))]
#[allow(clippy::too_many_arguments)]
fn csr_extract_knn<'py>(
    py: Python<'py>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    pick: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] k: usize,
    radius_m: Option<&Bound<'py, PyAny>>,
    weighting: &str,
    weight_radius_m: Option<&Bound<'py, PyAny>>,
    power: Option<&Bound<'py, PyAny>>,
    sigma_m: Option<&Bound<'py, PyAny>>,
    delta_m: Option<&Bound<'py, PyAny>>,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lsm_adjustment: f64,
    cressman_fallback_nearest: bool,
    stable_ties: bool,
    distance_tolerance_m: Option<&Bound<'py, PyAny>>,
    weight_prune_epsilon: Option<&Bound<'py, PyAny>>,
    planet_radius_m: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let (pick_enum, weight_enum, options) = parse_knn_args(
        pick,
        k,
        radius_m,
        weighting,
        weight_radius_m,
        power,
        sigma_m,
        delta_m,
        cressman_fallback_nearest,
        stable_ties,
        distance_tolerance_m,
        weight_prune_epsilon,
        planet_radius_m,
    )?;
    let (s_lats_b, s_lons_b, t_lats_b, t_lons_b) = borrow_src_tgt_coords(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        false,
    )?;
    let n_src = s_lats_b.len();
    let n_tgt = t_lats_b.len();
    let (s_lsm_b, t_lsm_b) = borrow_optional_lsm_pair(py, src_lsm, tgt_lsm, n_src, n_tgt)?;
    let lsm_cfg = match (s_lsm_b.as_ref(), t_lsm_b.as_ref()) {
        (Some(sl), Some(tl)) => Some(LsmWeightConfig {
            src_lsm: sl.as_slice().to_vec(),
            tgt_lsm: tl.as_slice().to_vec(),
            adjustment: lsm_adjustment,
        }),
        _ => None,
    };
    let s_lats = s_lats_b.as_slice();
    let s_lons = s_lons_b.as_slice();
    let t_lats = t_lats_b.as_slice();
    let t_lons = t_lons_b.as_slice();
    let csr = detach_scoped(py, || {
        let plan = global_knn_cache().get_or_build_with_options(
            s_lats,
            s_lons,
            t_lats,
            t_lons,
            pick_enum,
            weight_enum,
            lsm_cfg.as_ref(),
            options,
        )?;
        plan.to_csr()
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
#[pyo3(signature = (src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad, max_distance_m=None, planet_radius_m=None))]
fn csr_extract_restructure<'py>(
    py: Python<'py>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    max_distance_m: Option<&Bound<'py, PyAny>>,
    planet_radius_m: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let max_distance_m = extract_opt_f64(max_distance_m, "max_distance_m")?;
    let planet_radius_m =
        extract_opt_f64(planet_radius_m, "planet_radius_m")?.unwrap_or(EARTH_RADIUS_M);
    let s_lats_b = borrow_1d::<f64>(py, src_lats_rad, "array", "float64")?;
    let s_lons_b = borrow_1d::<f64>(py, src_lons_rad, "array", "float64")?;
    let t_lats_b = borrow_1d::<f64>(py, tgt_lats_rad, "array", "float64")?;
    let t_lons_b = borrow_1d::<f64>(py, tgt_lons_rad, "array", "float64")?;
    let s_lats = s_lats_b.as_slice();
    let s_lons = s_lons_b.as_slice();
    let t_lats = t_lats_b.as_slice();
    let t_lons = t_lons_b.as_slice();
    let csr = detach_scoped(py, || {
        let plan = global_restructure_cache().get_or_build_with_radius(
            s_lats,
            s_lons,
            t_lats,
            t_lons,
            max_distance_m,
            planet_radius_m,
        )?;
        plan.to_csr()
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
#[pyo3(signature = (
    src_lats_rad,
    src_lons_rad,
    tgt_lats_rad,
    tgt_lons_rad,
    src_areas=None,
    src_weights=None,
    src_lsm=None,
    tgt_lsm=None,
    max_distance_m=None,
    fill_unassigned_nearest=None,
    mir_tie_tolerance_m=None,
    lsm_weight_adjustment=None,
    disambiguate_max=None,
    mir_default=false,
    planet_radius_m=None
))]
#[allow(clippy::too_many_arguments)]
fn csr_extract_voronoi<'py>(
    py: Python<'py>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    src_areas: Option<&Bound<'py, PyAny>>,
    src_weights: Option<&Bound<'py, PyAny>>,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    max_distance_m: Option<&Bound<'py, PyAny>>,
    fill_unassigned_nearest: Option<bool>,
    mir_tie_tolerance_m: Option<&Bound<'py, PyAny>>,
    lsm_weight_adjustment: Option<&Bound<'py, PyAny>>,
    disambiguate_max: Option<bool>,
    mir_default: bool,
    planet_radius_m: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let prep = prepare_voronoi_inputs(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        src_areas,
        src_weights,
        src_lsm,
        tgt_lsm,
        max_distance_m,
        fill_unassigned_nearest,
        mir_tie_tolerance_m,
        lsm_weight_adjustment,
        disambiguate_max,
        mir_default,
        planet_radius_m,
    )?;
    let s_lats = prep.s_lats.as_slice();
    let s_lons = prep.s_lons.as_slice();
    let t_lats = prep.t_lats.as_slice();
    let t_lons = prep.t_lons.as_slice();
    let w_slice = prep.weights.as_ref().map(Buf1D::as_slice);
    let sl_slice = prep.s_lsm.as_ref().map(BufBoolMask::as_slice);
    let tl_slice = prep.t_lsm.as_ref().map(BufBoolMask::as_slice);
    let cfg = &prep.cfg;
    let csr = detach_scoped(py, || {
        let plan = global_voronoi_cache().get_or_build(
            s_lats, s_lons, t_lats, t_lons, w_slice, sl_slice, tl_slice, cfg,
        )?;
        plan.to_csr()
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
#[pyo3(signature = (
    src_lats_rad,
    src_lons_rad,
    tgt_lats_rad,
    tgt_lons_rad,
    triangles=None,
    quads=None,
    cell_offsets=None,
    cell_vertices=None,
    ny=None,
    nx=None,
    periodic_x=false,
    tripolar_north=false,
    src_lsm=None,
    tgt_lsm=None,
    quad_mode="isoparametric",
    projection_fail="missing_value",
    missing_mode="missing_if_heaviest",
    lsm_weight_adjustment=0.0,
    validate_mesh=false,
    epsilon=None,
    max_epsilon_attempts=None,
    quad_newton_max_iters=None,
    semi_major_axis=None,
    semi_minor_axis=None,
    weight_prune_epsilon=None
))]
#[allow(clippy::too_many_arguments)]
fn csr_extract_fe<'py>(
    py: Python<'py>,
    src_lats_rad: &Bound<'py, PyAny>,
    src_lons_rad: &Bound<'py, PyAny>,
    tgt_lats_rad: &Bound<'py, PyAny>,
    tgt_lons_rad: &Bound<'py, PyAny>,
    triangles: Option<&Bound<'py, PyAny>>,
    quads: Option<&Bound<'py, PyAny>>,
    cell_offsets: Option<&Bound<'py, PyAny>>,
    cell_vertices: Option<&Bound<'py, PyAny>>,
    ny: Option<crate::ffi::StrictUsize>,
    nx: Option<crate::ffi::StrictUsize>,
    periodic_x: bool,
    tripolar_north: bool,
    src_lsm: Option<&Bound<'py, PyAny>>,
    tgt_lsm: Option<&Bound<'py, PyAny>>,
    quad_mode: &str,
    projection_fail: &str,
    missing_mode: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lsm_weight_adjustment: f64,
    validate_mesh: bool,
    epsilon: Option<&Bound<'py, PyAny>>,
    max_epsilon_attempts: Option<&Bound<'py, PyAny>>,
    quad_newton_max_iters: Option<&Bound<'py, PyAny>>,
    semi_major_axis: Option<&Bound<'py, PyAny>>,
    semi_minor_axis: Option<&Bound<'py, PyAny>>,
    weight_prune_epsilon: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let ny = ny.map(|v| v.0);
    let nx = nx.map(|v| v.0);
    let prep = prepare_fe_inputs(
        py,
        src_lats_rad,
        src_lons_rad,
        tgt_lats_rad,
        tgt_lons_rad,
        triangles,
        quads,
        cell_offsets,
        cell_vertices,
        ny,
        nx,
        periodic_x,
        tripolar_north,
        src_lsm,
        tgt_lsm,
        quad_mode,
        projection_fail,
        missing_mode,
        lsm_weight_adjustment,
        validate_mesh,
        epsilon,
        max_epsilon_attempts,
        quad_newton_max_iters,
        semi_major_axis,
        semi_minor_axis,
        weight_prune_epsilon,
    )?;
    let s_lats = prep.s_lats.as_slice();
    let s_lons = prep.s_lons.as_slice();
    let t_lats = prep.t_lats.as_slice();
    let t_lons = prep.t_lons.as_slice();
    let mesh_spec = prep.mesh_spec.as_ref();
    let sl_slice = prep.s_lsm.as_ref().map(BufBoolMask::as_slice);
    let tl_slice = prep.t_lsm.as_ref().map(BufBoolMask::as_slice);
    let csr = detach_scoped(py, || {
        let plan = get_or_build_py_fe_plan(
            s_lats,
            s_lons,
            t_lats,
            t_lons,
            mesh_spec,
            sl_slice,
            tl_slice,
            prep.options,
            prep.eps,
            prep.max_attempts,
            prep.quad_iters,
        )?;
        plan.to_csr()
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[allow(clippy::too_many_arguments)]
fn stencil_apply_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    col_idx: &[u32],
    weights: &[f64],
    n_src: usize,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: MissingValueMode,
) -> PyResult<Bound<'py, PyAny>> {
    let ndim: usize = values.getattr("ndim")?.extract()?;
    if !col_idx.len().is_multiple_of(12) {
        return Err(PyValueError::new_err(
            "stencil col_idx length must be divisible by 12",
        ));
    }
    let n_tgt = col_idx.len() / 12;
    if ndim == 1 {
        let vals_b = borrow_1d::<T>(py, values, "array", T::DTYPE_NAME)?;
        let vals = vals_b.as_slice();
        let mask_b = borrow_optional_bool_mask_1d(py, src_mask, n_src, "src_mask")?;
        let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
        let out = detach_scoped(py, || {
            rs_apply_quadratic12_monotonic_stencil_batch(
                col_idx,
                weights,
                n_src,
                vals,
                1,
                mask_s,
                missing_mode,
            )
        })
        .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    } else if ndim == 2 {
        let vals_b = borrow_2d_c::<T>(py, values, "array", T::DTYPE_NAME)?;
        let (nfields, cols) = vals_b.shape();
        if cols != n_src {
            return Err(PyValueError::new_err(format!(
                "expected trailing source dimension {n_src}, got {cols}"
            )));
        }
        let mask_b = borrow_optional_bool_mask_batch(py, src_mask, nfields, n_src, "source_mask")?;
        let mask_s = mask_b.as_ref().map(BufBoolMask::as_slice);
        let vals = vals_b.as_slice();
        let out = detach_scoped(py, || {
            rs_apply_quadratic12_monotonic_stencil_batch(
                col_idx,
                weights,
                n_src,
                vals,
                nfields,
                mask_s,
                missing_mode,
            )
        })
        .map_err(error_to_py)?;
        into_c_pyarray2(py, out, nfields, n_tgt)
    } else {
        Err(PyValueError::new_err(format!(
            "stencil_apply_quadratic12_monotonic_batch expects 1D or 2D array, got {ndim}D"
        )))
    }
}

#[pyfunction]
#[pyo3(signature = (nloen, source_lats, target_lats, target_lons, monotonic=None, polar_mode="legacy"))]
fn stencil_extract_quadratic12_monotonic<'py>(
    py: Python<'py>,
    nloen: &Bound<'py, PyAny>,
    source_lats: &Bound<'py, PyAny>,
    target_lats: &Bound<'py, PyAny>,
    target_lons: &Bound<'py, PyAny>,
    monotonic: Option<&Bound<'py, PyAny>>,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let (parsed_method, mono, parsed_polar) =
        parse_regular_options("quadratic12", monotonic, polar_mode)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();
    let csr = detach_scoped(py, || {
        let plan = global_horizontal_cache().get_or_build_regular_for_grid_with_polar_mode(
            grid,
            src_lats,
            tgt_lats,
            tgt_lons,
            parsed_method,
            mono,
            parsed_polar,
        )?;
        let (n_tgt, n_src, col_idx, weights) = plan.extract_quadratic12_stencil()?;
        let row_ptr: Vec<u64> = (0..=n_tgt).map(|i| (i * 12) as u64).collect();
        Ok::<_, FullposError>(CsrWeights {
            n_tgt,
            n_src,
            row_ptr,
            col_idx,
            weights,
        })
    })
    .map_err(error_to_py)?;
    csr_to_py_tuple(py, csr)
}

#[pyfunction]
#[pyo3(signature = (values, col_idx, weights, n_src, src_mask=None, missing_mode="missing_if_heaviest"))]
#[allow(clippy::too_many_arguments)]
fn stencil_apply_quadratic12_monotonic_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    col_idx: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    n_src: crate::ffi::StrictUsize,
    src_mask: Option<&Bound<'py, PyAny>>,
    missing_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let n_src = n_src.0;
    let ci_b = borrow_1d::<u32>(py, col_idx, "array", "uint32")?;
    let w_b = borrow_1d::<f64>(py, weights, "array", "float64")?;
    let miss_enum = parse_missing_value_mode(missing_mode)?;
    dispatch_f32_f64!(
        is_f32_ndarray(py, values),
        stencil_apply_typed,
        (
            py,
            values,
            ci_b.as_slice(),
            w_b.as_slice(),
            n_src,
            src_mask,
            miss_enum,
        )
    )
}

/// Register all horizontal interpolation, physical-correction, projection, conservative,
/// HEALPix, and Phase 7 MIR unstructured (`knn`, `restructure`, `voronoi`, `fe`) functions
/// onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fpint4_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpint12_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpint4x_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpavg_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpnear_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_regular_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_regular_kernel_batch, m)?)?;
    m.add_function(wrap_pyfunction!(
        horizontal_regular_kernel_batch_field_major,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        horizontal_regular_kernel_batch_field_major_into,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(horizontal_plan_footprint_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_halo_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_halo_kernel_batch, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_masked_regular_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_masked_regular_kernel_batch, m)?)?;
    m.add_function(wrap_pyfunction!(correct_surface_orography, m)?)?;
    m.add_function(wrap_pyfunction!(clip_physical_field, m)?)?;
    m.add_function(wrap_pyfunction!(fphor12_clip, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_sim_ref_max, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_simulated_reflectivity, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_surface_achmt, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_vector_field, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_tensor_field, m)?)?;
    m.add_function(wrap_pyfunction!(projected_grid_latlon_and_rotation, m)?)?;
    m.add_function(wrap_pyfunction!(projected_grid_forward, m)?)?;
    m.add_function(wrap_pyfunction!(projected_grid_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(projected_grid_scale_factors, m)?)?;
    m.add_function(wrap_pyfunction!(modify_precipitation_field, m)?)?;
    m.add_function(wrap_pyfunction!(grid_cell_areas, m)?)?;
    m.add_function(wrap_pyfunction!(apply_conservative_batch, m)?)?;
    m.add_function(wrap_pyfunction!(apply_conservative_2nd_batch, m)?)?;
    m.add_function(wrap_pyfunction!(conservative_mass_weighted_batch, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_grid_info, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_pixel_latlon_rad, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_reorder_batch, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_interpolate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_to_healpix_batch, m)?)?;
    m.add_function(wrap_pyfunction!(grid_to_healpix_batch, m)?)?;
    m.add_function(wrap_pyfunction!(knn_interpolate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(restructure_batch, m)?)?;
    m.add_function(wrap_pyfunction!(voronoi_interpolate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(voronoi_stats_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fe_interpolate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fe_longest_diagonal, m)?)?;
    m.add_function(wrap_pyfunction!(csr_apply_batch, m)?)?;
    m.add_function(wrap_pyfunction!(csr_apply_batch_into, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_regular, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_halo, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_conservative, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_healpix, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_healpix_to_healpix, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_knn, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_restructure, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_voronoi, m)?)?;
    m.add_function(wrap_pyfunction!(csr_extract_fe, m)?)?;
    m.add_function(wrap_pyfunction!(stencil_extract_quadratic12_monotonic, m)?)?;
    m.add_function(wrap_pyfunction!(
        stencil_apply_quadratic12_monotonic_batch,
        m
    )?)?;
    Ok(())
}
