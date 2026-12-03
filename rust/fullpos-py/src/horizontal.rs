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
    healpix_reorder_batch as rs_healpix_reorder_batch, FullposError, HealpixGridSpec, HealpixOrder,
};
use fullpos_horizontal::{
    apply_conservative_batch as rs_apply_conservative_batch,
    apply_conservative_single as rs_apply_conservative_single,
    clip_physical_field as rs_clip_physical_field,
    correct_surface_orography as rs_correct_surface_orography,
    diagnose_surface_achmt as rs_diagnose_surface_achmt, fpavg_kernel as rs_fpavg_kernel,
    fphor12_clip as rs_fphor12_clip, fpint12_kernel as rs_fpint12_kernel,
    fpint4_kernel as rs_fpint4_kernel, fpint4x_kernel as rs_fpint4x_kernel,
    fpnear_kernel as rs_fpnear_kernel, grid_cell_areas as rs_grid_cell_areas,
    grid_to_healpix_batch as rs_grid_to_healpix_batch,
    healpix_interpolate_batch as rs_healpix_interpolate_batch,
    healpix_interpolate_single as rs_healpix_interpolate_single,
    healpix_pixel_latlon_rad as rs_healpix_pixel_latlon_rad,
    healpix_to_healpix_batch as rs_healpix_to_healpix_batch, horizontal_halo_kernel_batch_for_grid,
    horizontal_halo_kernel_for_grid, horizontal_masked_kernel_batch_field_major_for_grid,
    horizontal_masked_kernel_for_grid,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode,
    horizontal_regular_kernel_for_grid_with_polar_mode,
    modify_precipitation_field as rs_modify_precipitation_field,
    modify_precipitation_field_batch as rs_modify_precipitation_field_batch,
    rotate_tensor_field as rs_rotate_tensor_field, rotate_vector_field as rs_rotate_vector_field,
    AchmtOptions, ClipFieldOptions, ConservativeGrid, Fphor12Mode, Fpint12Inputs, Fpint4Inputs,
    Fpint4xInputs, HaloKernelInputs, HealpixInterpMethod, InterpolationMethod, MaskedApplyOptions,
    MonotonicMode, OrographyCorrectionOptions, PhysicalFieldKind, PolarMode, ProjectionSpec,
    SourceRowGrid,
};
use numpy::ndarray::{Array2, ArrayD, IxDyn, ShapeBuilder};
use numpy::{
    Element, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{error_to_py, extract_truthy};

/// Borrow a 1D NumPy array of exact element type `T` with zero copy when contiguous,
/// otherwise coerce via `numpy.ascontiguousarray(obj, dtype=dtype_name)` matching
/// `PyArray_FROM_OTF(..., NPY_ARRAY_C_CONTIGUOUS)`.
enum Borrowed1D<'py, T: Element> {
    ZeroCopy(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<'py, T: Element + Copy> Borrowed1D<'py, T> {
    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy(arr) => arr
                .as_slice()
                .expect("ZeroCopy variant verified contiguous"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

fn borrow_1d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<Borrowed1D<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, T>>() {
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed1D::ZeroCopy(arr));
        }
        return Ok(Borrowed1D::Owned(arr.as_array().iter().copied().collect()));
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "expected array with 1..1 dimensions, got {ndim}"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray1<'py, T>>()?;
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(Borrowed1D::ZeroCopy(arr))
    } else {
        Ok(Borrowed1D::Owned(arr.as_array().iter().copied().collect()))
    }
}

/// Borrow a 2D NumPy array in Fortran column-major flat layout (`[col * nrows + row]`)
/// with zero copy when already Fortran-contiguous.
enum Borrowed2DFortran<'py, T: Element> {
    ZeroCopy {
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

impl<'py, T: Element + Copy> Borrowed2DFortran<'py, T> {
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::ZeroCopy { nrows, ncols, .. } | Self::Owned { nrows, ncols, .. } => {
                (*nrows, *ncols)
            }
        }
    }

    fn as_col_major_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr
                .as_slice()
                .expect("ZeroCopy Fortran variant verified F-contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

fn borrow_2d_fortran<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<Borrowed2DFortran<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, T>>() {
        let shape = arr.shape();
        let (nrows, ncols) = (shape[0], shape[1]);
        if arr.is_fortran_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed2DFortran::ZeroCopy { arr, nrows, ncols });
        }
        let view = arr.as_array();
        let mut data = Vec::with_capacity(nrows * ncols);
        for c in 0..ncols {
            for r in 0..nrows {
                data.push(view[(r, c)]);
            }
        }
        return Ok(Borrowed2DFortran::Owned { data, nrows, ncols });
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("asfortranarray", (obj, dtype_name))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "expected array with 2..2 dimensions, got {ndim}"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray2<'py, T>>()?;
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    if arr.is_fortran_contiguous() && arr.as_slice().is_ok() {
        Ok(Borrowed2DFortran::ZeroCopy { arr, nrows, ncols })
    } else {
        let view = arr.as_array();
        let mut data = Vec::with_capacity(nrows * ncols);
        for c in 0..ncols {
            for r in 0..nrows {
                data.push(view[(r, c)]);
            }
        }
        Ok(Borrowed2DFortran::Owned { data, nrows, ncols })
    }
}

/// Borrow a 2D NumPy array in C row-major flat layout (`[row * ncols + col]`)
/// with zero copy when already C-contiguous.
enum Borrowed2DC<'py, T: Element> {
    ZeroCopy {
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

impl<'py, T: Element + Copy> Borrowed2DC<'py, T> {
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::ZeroCopy { nrows, ncols, .. } | Self::Owned { nrows, ncols, .. } => {
                (*nrows, *ncols)
            }
        }
    }

    fn as_row_major_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr
                .as_slice()
                .expect("ZeroCopy C variant verified C-contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

fn borrow_2d_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<Borrowed2DC<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, T>>() {
        let shape = arr.shape();
        let (nrows, ncols) = (shape[0], shape[1]);
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed2DC::ZeroCopy { arr, nrows, ncols });
        }
        let view = arr.as_array();
        let mut data = Vec::with_capacity(nrows * ncols);
        for r in 0..nrows {
            for c in 0..ncols {
                data.push(view[(r, c)]);
            }
        }
        return Ok(Borrowed2DC::Owned { data, nrows, ncols });
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "expected array with 2..2 dimensions, got {ndim}"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray2<'py, T>>()?;
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(Borrowed2DC::ZeroCopy { arr, nrows, ncols })
    } else {
        let view = arr.as_array();
        let mut data = Vec::with_capacity(nrows * ncols);
        for r in 0..nrows {
            for c in 0..ncols {
                data.push(view[(r, c)]);
            }
        }
        Ok(Borrowed2DC::Owned { data, nrows, ncols })
    }
}

/// Return `true` if `obj` is already a NumPy `float32` array of dimension `expected_ndim`.
fn is_f32_array(obj: &Bound<'_, PyAny>, expected_ndim: usize) -> bool {
    match expected_ndim {
        1 => obj.extract::<PyReadonlyArray1<'_, f32>>().is_ok(),
        2 => obj.extract::<PyReadonlyArray2<'_, f32>>().is_ok(),
        _ => false,
    }
}

/// Wrap a Fortran column-major flat `Vec<T>` as a 2D Fortran-contiguous NumPy array `(nrows, ncols)`.
fn into_fortran_pyarray2<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array2::from_shape_vec((nrows, ncols).f(), data)
        .map_err(|e| PyValueError::new_err(format!("failed to construct output array: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

/// Wrap a C row-major flat `Vec<T>` as a 2D C-contiguous NumPy array `(nrows, ncols)`.
fn into_c_pyarray2<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = Array2::from_shape_vec((nrows, ncols), data)
        .map_err(|e| PyValueError::new_err(format!("failed to construct output array: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

/// Wrap a 1D `Vec<T>` as a 1D NumPy array.
fn into_pyarray1<'py, T: Element>(py: Python<'py>, data: Vec<T>) -> Bound<'py, PyAny> {
    PyArray1::from_vec(py, data).into_any()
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
    Borrowed1D<'py, f64>,
    Borrowed1D<'py, f64>,
    Borrowed1D<'py, f64>,
)> {
    let nloen = borrow_1d::<i32>(py, nloen_obj, "int32")?;
    let source_lats = borrow_1d::<f64>(py, source_lats_obj, "float64")?;
    let target_lats = borrow_1d::<f64>(py, target_lats_obj, "float64")?;
    let target_lons = borrow_1d::<f64>(py, target_lons_obj, "float64")?;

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
fn run_fpint4_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    dtype_name: &str,
    pbuf_obj: &Bound<'py, PyAny>,
    kl0: &Borrowed2DFortran<'py, i32>,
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
    let pbuf = borrow_1d::<T>(py, pbuf_obj, dtype_name)?;
    let pwxx = borrow_2d_fortran::<T>(py, pwxx_obj, dtype_name)?;
    let pwxy = borrow_2d_fortran::<T>(py, pwxy_obj, dtype_name)?;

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
    let kl0_s = kl0.as_col_major_slice();
    let pwxx_s = pwxx.as_col_major_slice();
    let pwxy_s = pwxy.as_col_major_slice();
    let pundef_t = T::from_f64(pundef);

    let out = py
        .detach(move || {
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
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let ldml_b = extract_truthy(ldml, false)?;
    let kl0_b = borrow_2d_fortran::<i32>(py, kl0, "int32")?;
    let kbox_b = borrow_1d::<i32>(py, kbox, "int32")?;
    let kder_b = borrow_1d::<i32>(py, kder, "int32")?;
    let kdmp_b = borrow_1d::<i32>(py, kdmp, "int32")?;
    let ldnrst_b = borrow_1d::<i32>(py, ldnrst, "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "int32")?;

    if is_f32_array(pbuf, 1) {
        run_fpint4_typed::<f32>(
            py,
            "float32",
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
    } else {
        run_fpint4_typed::<f64>(
            py,
            "float64",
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
    }
}

/// Helper to dispatch `FPINT12` for `f32` or `f64`.
#[allow(clippy::too_many_arguments)]
fn run_fpint12_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    dtype_name: &str,
    pbuf_obj: &Bound<'py, PyAny>,
    kl0: &Borrowed2DFortran<'py, i32>,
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
    let pbuf = borrow_1d::<T>(py, pbuf_obj, dtype_name)?;
    let pwxx = borrow_2d_fortran::<T>(py, pwxx_obj, dtype_name)?;
    let pwxy = borrow_2d_fortran::<T>(py, pwxy_obj, dtype_name)?;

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
    let kl0_s = kl0.as_col_major_slice();
    let pwxx_s = pwxx.as_col_major_slice();
    let pwxy_s = pwxy.as_col_major_slice();
    let pundef_t = T::from_f64(pundef);

    let out = py
        .detach(move || {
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
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let ldml_b = extract_truthy(ldml, false)?;
    let kl0_b = borrow_2d_fortran::<i32>(py, kl0, "int32")?;
    let kbox_b = borrow_1d::<i32>(py, kbox, "int32")?;
    let kder_b = borrow_1d::<i32>(py, kder, "int32")?;
    let kdmp_b = borrow_1d::<i32>(py, kdmp, "int32")?;
    let ldnrst_b = borrow_1d::<i32>(py, ldnrst, "int32")?;
    let ldmono_b = borrow_1d::<i32>(py, ldmono, "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "int32")?;

    if is_f32_array(pbuf, 1) {
        run_fpint12_typed::<f32>(
            py,
            "float32",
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
    } else {
        run_fpint12_typed::<f64>(
            py,
            "float64",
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
    }
}

/// Shared typed dispatcher for low-level `FPAVG` and `FPNEAR`.
#[allow(clippy::too_many_arguments)]
fn run_fpavg_or_near_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    dtype_name: &str,
    pbuf_obj: &Bound<'py, PyAny>,
    ks0: &Borrowed2DFortran<'py, i32>,
    pmask_obj: &Bound<'py, PyAny>,
    kmask: &[i32],
    ldmask: &[i32],
    pundef: f64,
    use_near: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let pbuf = borrow_1d::<T>(py, pbuf_obj, dtype_name)?;
    let pmask = borrow_2d_fortran::<T>(py, pmask_obj, dtype_name)?;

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
    let ks0_s = ks0.as_col_major_slice();
    let pmask_s = pmask.as_col_major_slice();
    let pundef_t = T::from_f64(pundef);

    let out = py
        .detach(move || {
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
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let ks0_b = borrow_2d_fortran::<i32>(py, ks0, "int32")?;
    let kmask_b = borrow_1d::<i32>(py, kmask, "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "int32")?;

    if is_f32_array(pbuf, 1) {
        run_fpavg_or_near_typed::<f32>(
            py,
            "float32",
            pbuf,
            &ks0_b,
            pmask,
            kmask_b.as_slice(),
            ldmask_b.as_slice(),
            pundef,
            false,
        )
    } else {
        run_fpavg_or_near_typed::<f64>(
            py,
            "float64",
            pbuf,
            &ks0_b,
            pmask,
            kmask_b.as_slice(),
            ldmask_b.as_slice(),
            pundef,
            false,
        )
    }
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
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let ks0_b = borrow_2d_fortran::<i32>(py, ks0, "int32")?;
    let kmask_b = borrow_1d::<i32>(py, kmask, "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "int32")?;

    if is_f32_array(pbuf, 1) {
        run_fpavg_or_near_typed::<f32>(
            py,
            "float32",
            pbuf,
            &ks0_b,
            pmask,
            kmask_b.as_slice(),
            ldmask_b.as_slice(),
            pundef,
            true,
        )
    } else {
        run_fpavg_or_near_typed::<f64>(
            py,
            "float64",
            pbuf,
            &ks0_b,
            pmask,
            kmask_b.as_slice(),
            ldmask_b.as_slice(),
            pundef,
            true,
        )
    }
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
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();

    if is_f32_array(values, 1) {
        let vals_b = borrow_1d::<f32>(py, values, "float32")?;
        let vals = vals_b.as_slice();
        let out = py
            .detach(move || {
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
    } else {
        let vals_b = borrow_1d::<f64>(py, values, "float64")?;
        let vals = vals_b.as_slice();
        let out = py
            .detach(move || {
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
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();
    let ntarget = tgt_lats.len();

    if is_f32_array(values, 2) {
        let vals_b = borrow_2d_fortran::<f32>(py, values, "float32")?;
        let (nsrc, nfields) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        grid.validate_field_len(nsrc).map_err(error_to_py)?;
        let vals = vals_b.as_col_major_slice();
        let out = py
            .detach(move || {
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
        into_fortran_pyarray2(py, out, ntarget, nfields)
    } else {
        let vals_b = borrow_2d_fortran::<f64>(py, values, "float64")?;
        let (nsrc, nfields) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        grid.validate_field_len(nsrc).map_err(error_to_py)?;
        let vals = vals_b.as_col_major_slice();
        let out = py
            .detach(move || {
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
        into_fortran_pyarray2(py, out, ntarget, nfields)
    }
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
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();
    let ntarget = tgt_lats.len();

    if is_f32_array(values, 2) {
        let vals_b = borrow_2d_c::<f32>(py, values, "float32")?;
        let (nfields, nsrc) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        grid.validate_field_len(nsrc).map_err(error_to_py)?;
        let vals = vals_b.as_row_major_slice();
        let out = py
            .detach(move || {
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
        into_c_pyarray2(py, out, nfields, ntarget)
    } else {
        let vals_b = borrow_2d_c::<f64>(py, values, "float64")?;
        let (nfields, nsrc) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        grid.validate_field_len(nsrc).map_err(error_to_py)?;
        let vals = vals_b.as_row_major_slice();
        let out = py
            .detach(move || {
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
        into_c_pyarray2(py, out, nfields, ntarget)
    }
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
    kslwide: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, kslw) = parse_halo_options(method, kslwide)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();

    if is_f32_array(values, 1) {
        let vals_b = borrow_1d::<f32>(py, values, "float32")?;
        let vals = vals_b.as_slice();
        let out = py
            .detach(move || {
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
    } else {
        let vals_b = borrow_1d::<f64>(py, values, "float64")?;
        let vals = vals_b.as_slice();
        let out = py
            .detach(move || {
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
    kslwide: i32,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, kslw) = parse_halo_options(method, kslwide)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();
    let ntarget = tgt_lats.len();

    if is_f32_array(values, 2) {
        let vals_b = borrow_2d_fortran::<f32>(py, values, "float32")?;
        let (nsrc, nfields) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        grid.validate_field_len(nsrc).map_err(error_to_py)?;
        let vals = vals_b.as_col_major_slice();
        let out = py
            .detach(move || {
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
        into_fortran_pyarray2(py, out, ntarget, nfields)
    } else {
        let vals_b = borrow_2d_fortran::<f64>(py, values, "float64")?;
        let (nsrc, nfields) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        grid.validate_field_len(nsrc).map_err(error_to_py)?;
        let vals = vals_b.as_col_major_slice();
        let out = py
            .detach(move || {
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
        into_fortran_pyarray2(py, out, ntarget, nfields)
    }
}

/// Borrow a 3D NumPy array in Fortran column-major flat layout (`[k * d0 * d1 + j * d0 + i]`)
/// with zero copy when already Fortran-contiguous.
enum Borrowed3DFortran<'py, T: Element> {
    ZeroCopy {
        arr: PyReadonlyArray3<'py, T>,
        shape: (usize, usize, usize),
    },
    Owned {
        data: Vec<T>,
        shape: (usize, usize, usize),
    },
}

impl<'py, T: Element + Copy> Borrowed3DFortran<'py, T> {
    fn shape(&self) -> (usize, usize, usize) {
        match self {
            Self::ZeroCopy { shape, .. } | Self::Owned { shape, .. } => *shape,
        }
    }

    fn as_col_major_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr
                .as_slice()
                .expect("ZeroCopy 3D Fortran variant verified F-contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

fn borrow_3d_fortran<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<Borrowed3DFortran<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'py, T>>() {
        let s = arr.shape();
        let shape = (s[0], s[1], s[2]);
        if arr.is_fortran_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed3DFortran::ZeroCopy { arr, shape });
        }
        let view = arr.as_array();
        let mut data = Vec::with_capacity(shape.0 * shape.1 * shape.2);
        for k in 0..shape.2 {
            for j in 0..shape.1 {
                for i in 0..shape.0 {
                    data.push(view[(i, j, k)]);
                }
            }
        }
        return Ok(Borrowed3DFortran::Owned { data, shape });
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("asfortranarray", (obj, dtype_name))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 3 {
        return Err(PyValueError::new_err(format!(
            "expected array with 3..3 dimensions, got {ndim}"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray3<'py, T>>()?;
    let s = arr.shape();
    let shape = (s[0], s[1], s[2]);
    if arr.is_fortran_contiguous() && arr.as_slice().is_ok() {
        Ok(Borrowed3DFortran::ZeroCopy { arr, shape })
    } else {
        let view = arr.as_array();
        let mut data = Vec::with_capacity(shape.0 * shape.1 * shape.2);
        for k in 0..shape.2 {
            for j in 0..shape.1 {
                for i in 0..shape.0 {
                    data.push(view[(i, j, k)]);
                }
            }
        }
        Ok(Borrowed3DFortran::Owned { data, shape })
    }
}

/// Borrow an optional 1D or 2D C-contiguous boolean mask with zero copy when already `bool`.
enum BorrowedBoolMask<'py> {
    ZeroCopy1D(PyReadonlyArray1<'py, bool>),
    ZeroCopy2D(PyReadonlyArray2<'py, bool>),
    Owned(Vec<bool>),
}

impl<'py> BorrowedBoolMask<'py> {
    fn as_slice(&self) -> &[bool] {
        match self {
            Self::ZeroCopy1D(arr) => arr
                .as_slice()
                .expect("ZeroCopy1D bool mask verified C-contiguous"),
            Self::ZeroCopy2D(arr) => arr
                .as_slice()
                .expect("ZeroCopy2D bool mask verified C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn borrow_optional_bool_mask_1d<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    expected_len: usize,
    name: &str,
) -> PyResult<Option<BorrowedBoolMask<'py>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if let Ok(arr) = val.extract::<PyReadonlyArray1<'py, bool>>() {
        if arr.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "{name} must have length {expected_len}, got {}",
                arr.len()
            )));
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Some(BorrowedBoolMask::ZeroCopy1D(arr)));
        }
        return Ok(Some(BorrowedBoolMask::Owned(
            arr.as_array().iter().copied().collect(),
        )));
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (val, "bool"))?;
    let flat = coerced.call_method1("reshape", (-1_i32,))?;
    let arr = flat.extract::<PyReadonlyArray1<'py, bool>>()?;
    if arr.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{name} must have length {expected_len}, got {}",
            arr.len()
        )));
    }
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(Some(BorrowedBoolMask::ZeroCopy1D(arr)))
    } else {
        Ok(Some(BorrowedBoolMask::Owned(
            arr.as_array().iter().copied().collect(),
        )))
    }
}

fn borrow_optional_bool_mask_batch<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    nfields: usize,
    nsrc: usize,
) -> PyResult<Option<BorrowedBoolMask<'py>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    // 1D shared mask across all fields
    if let Ok(arr) = val.extract::<PyReadonlyArray1<'py, bool>>() {
        if arr.len() != nsrc {
            return Err(PyValueError::new_err(format!(
                "1D source_mask must have length {nsrc}, got {}",
                arr.len()
            )));
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Some(BorrowedBoolMask::ZeroCopy1D(arr)));
        }
        return Ok(Some(BorrowedBoolMask::Owned(
            arr.as_array().iter().copied().collect(),
        )));
    }
    // 2D per-field C-contiguous mask (nfields, nsrc)
    if let Ok(arr) = val.extract::<PyReadonlyArray2<'py, bool>>() {
        let s = arr.shape();
        if s[0] != nfields || s[1] != nsrc {
            return Err(PyValueError::new_err(format!(
                "2D source_mask must have shape ({nfields}, {nsrc}), got ({}, {})",
                s[0], s[1]
            )));
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Some(BorrowedBoolMask::ZeroCopy2D(arr)));
        }
        let view = arr.as_array();
        let mut data = Vec::with_capacity(nfields * nsrc);
        for r in 0..nfields {
            for c in 0..nsrc {
                data.push(view[(r, c)]);
            }
        }
        return Ok(Some(BorrowedBoolMask::Owned(data)));
    }
    // Coerce arbitrary truthy array/list via NumPy
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (val, "bool"))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim == 1 {
        let arr = coerced.extract::<PyReadonlyArray1<'py, bool>>()?;
        if arr.len() != nsrc {
            return Err(PyValueError::new_err(format!(
                "1D source_mask must have length {nsrc}, got {}",
                arr.len()
            )));
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            Ok(Some(BorrowedBoolMask::ZeroCopy1D(arr)))
        } else {
            Ok(Some(BorrowedBoolMask::Owned(
                arr.as_array().iter().copied().collect(),
            )))
        }
    } else if ndim == 2 {
        let arr = coerced.extract::<PyReadonlyArray2<'py, bool>>()?;
        let s = arr.shape();
        if s[0] != nfields || s[1] != nsrc {
            return Err(PyValueError::new_err(format!(
                "2D source_mask must have shape ({nfields}, {nsrc}), got ({}, {})",
                s[0], s[1]
            )));
        }
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            Ok(Some(BorrowedBoolMask::ZeroCopy2D(arr)))
        } else {
            let view = arr.as_array();
            let mut data = Vec::with_capacity(nfields * nsrc);
            for r in 0..nfields {
                for c in 0..nsrc {
                    data.push(view[(r, c)]);
                }
            }
            Ok(Some(BorrowedBoolMask::Owned(data)))
        }
    } else {
        Err(PyValueError::new_err(format!(
            "source_mask must be 1D ({nsrc},) or 2D ({nfields}, {nsrc}), got {ndim}D"
        )))
    }
}

/// Dispatch low-level OpenIFS `FPINT4X` for `f32` or `f64`.
fn run_fpint4x_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    dtype_name: &str,
    pbuf_obj: &Bound<'py, PyAny>,
    kl0: &Borrowed2DFortran<'py, i32>,
    pwxx_obj: &Bound<'py, PyAny>,
    kpsl: &[i32; 16],
    ldmask: &[i32],
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let pbuf = borrow_1d::<T>(py, pbuf_obj, dtype_name)?;
    let pwxx = borrow_3d_fortran::<T>(py, pwxx_obj, dtype_name)?;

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
    let kl0_s = kl0.as_col_major_slice();
    let pwxx_s = pwxx.as_col_major_slice();
    let pundef_t = T::from_f64(pundef);

    let out = py
        .detach(move || {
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
    pundef: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let kl0_b = borrow_2d_fortran::<i32>(py, kl0, "int32")?;
    let ldmask_b = borrow_1d::<i32>(py, ldmask, "int32")?;

    let np = py.import("numpy")?;
    let kpsl_f = np.call_method1("asfortranarray", (kpsl, "int32"))?;
    let kpsl_flat = kpsl_f.call_method1("ravel", ("F",))?;
    let kpsl_b = borrow_1d::<i32>(py, &kpsl_flat, "int32")?;
    let kpsl_slice = kpsl_b.as_slice();
    if kpsl_slice.len() != 16 {
        return Err(PyValueError::new_err(format!(
            "kpsl must contain exactly 16 entries, got {}",
            kpsl_slice.len()
        )));
    }
    let mut kpsl_arr = [0_i32; 16];
    kpsl_arr.copy_from_slice(kpsl_slice);

    if is_f32_array(pbuf, 1) {
        run_fpint4x_typed::<f32>(
            py,
            "float32",
            pbuf,
            &kl0_b,
            pwxx,
            &kpsl_arr,
            ldmask_b.as_slice(),
            pundef,
        )
    } else {
        run_fpint4x_typed::<f64>(
            py,
            "float64",
            pbuf,
            &kl0_b,
            pwxx,
            &kpsl_arr,
            ldmask_b.as_slice(),
            pundef,
        )
    }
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

/// Call authentic OpenIFS CY49R1 mask-aware horizontal interpolation (`SUHOWLSM` / `FPINT4X` /
/// `FPAVG` / `FPNEAR` with `SLEXTPOL` poles and optional nearest-valid fallback) for a single field.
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
    fill_value=f64::NAN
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
    kslwide: i32,
    source_mask: Option<&Bound<'py, PyAny>>,
    target_mask: Option<&Bound<'py, PyAny>>,
    missing_value: Option<f64>,
    fallback_radius: i32,
    fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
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
    };

    if is_f32_array(values, 1) {
        let vals_b = borrow_1d::<f32>(py, values, "float32")?;
        let vals = vals_b.as_slice();
        let out = py
            .detach(move || {
                horizontal_masked_kernel_for_grid(
                    vals,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
                    kslw,
                    opts,
                )
            })
            .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    } else {
        let vals_b = borrow_1d::<f64>(py, values, "float64")?;
        let vals = vals_b.as_slice();
        let out = py
            .detach(move || {
                horizontal_masked_kernel_for_grid(
                    vals,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
                    kslw,
                    opts,
                )
            })
            .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    }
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
    fill_value=f64::NAN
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
    kslwide: i32,
    source_mask: Option<&Bound<'py, PyAny>>,
    target_mask: Option<&Bound<'py, PyAny>>,
    missing_value: Option<f64>,
    fallback_radius: i32,
    fill_value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, mono, kslw, fb_rad) =
        parse_masked_options(method, monotonic, kslwide, fallback_radius)?;
    let (grid, src_lats_b, tgt_lats_b, tgt_lons_b) =
        parse_grid_and_coords(py, nloen, source_lats, target_lats, target_lons)?;
    let src_lats = src_lats_b.as_slice();
    let tgt_lats = tgt_lats_b.as_slice();
    let tgt_lons = tgt_lons_b.as_slice();
    let ntarget = tgt_lats.len();
    let tgt_mask_b = borrow_optional_bool_mask_1d(py, target_mask, ntarget, "target_mask")?;

    if is_f32_array(values, 2) {
        let vals_b = borrow_2d_c::<f32>(py, values, "float32")?;
        let (nfields, nsrc) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        grid.validate_field_len(nsrc).map_err(error_to_py)?;
        let src_mask_b = borrow_optional_bool_mask_batch(py, source_mask, nfields, nsrc)?;
        let opts = MaskedApplyOptions {
            source_mask: src_mask_b.as_ref().map(|m| m.as_slice()),
            target_mask: tgt_mask_b.as_ref().map(|m| m.as_slice()),
            missing_value,
            fallback_radius: fb_rad,
            fill_value,
        };
        let vals = vals_b.as_row_major_slice();
        let out = py
            .detach(move || {
                horizontal_masked_kernel_batch_field_major_for_grid(
                    vals,
                    nfields,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
                    kslw,
                    opts,
                )
            })
            .map_err(error_to_py)?;
        into_c_pyarray2(py, out, nfields, ntarget)
    } else {
        let vals_b = borrow_2d_c::<f64>(py, values, "float64")?;
        let (nfields, nsrc) = vals_b.shape();
        if nfields == 0 {
            return Err(PyValueError::new_err(
                "values must contain at least one field",
            ));
        }
        grid.validate_field_len(nsrc).map_err(error_to_py)?;
        let src_mask_b = borrow_optional_bool_mask_batch(py, source_mask, nfields, nsrc)?;
        let opts = MaskedApplyOptions {
            source_mask: src_mask_b.as_ref().map(|m| m.as_slice()),
            target_mask: tgt_mask_b.as_ref().map(|m| m.as_slice()),
            missing_value,
            fallback_radius: fb_rad,
            fill_value,
        };
        let vals = vals_b.as_row_major_slice();
        let out = py
            .detach(move || {
                horizontal_masked_kernel_batch_field_major_for_grid(
                    vals,
                    nfields,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
                    kslw,
                    opts,
                )
            })
            .map_err(error_to_py)?;
        into_c_pyarray2(py, out, nfields, ntarget)
    }
}

/// Borrow an arbitrary-dimension NumPy array in C-contiguous flat order with zero copy
/// when already C-contiguous of exact element type `T`.
enum BorrowedNdC<'py, T: Element> {
    ZeroCopy {
        arr: PyReadonlyArrayDyn<'py, T>,
        shape: Vec<usize>,
    },
    Owned {
        data: Vec<T>,
        shape: Vec<usize>,
    },
}

impl<'py, T: Element + Copy> BorrowedNdC<'py, T> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::ZeroCopy { shape, .. } | Self::Owned { shape, .. } => shape.as_slice(),
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr
                .as_slice()
                .expect("ZeroCopy NdC variant verified C-contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

fn borrow_nd_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<BorrowedNdC<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, T>>() {
        let shape = arr.shape().to_vec();
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(BorrowedNdC::ZeroCopy { arr, shape });
        }
        let data: Vec<T> = arr.as_array().iter().copied().collect();
        return Ok(BorrowedNdC::Owned { data, shape });
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let arr = coerced.extract::<PyReadonlyArrayDyn<'py, T>>()?;
    let shape = arr.shape().to_vec();
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(BorrowedNdC::ZeroCopy { arr, shape })
    } else {
        let data = arr.as_array().iter().copied().collect();
        Ok(BorrowedNdC::Owned { data, shape })
    }
}

fn borrow_opt_nd_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    dtype_name: &str,
) -> PyResult<Option<BorrowedNdC<'py, T>>> {
    match obj {
        Some(v) if !v.is_none() => Ok(Some(borrow_nd_c::<T>(py, v, dtype_name)?)),
        _ => Ok(None),
    }
}

fn is_f32_nd(obj: &Bound<'_, PyAny>) -> bool {
    obj.extract::<PyReadonlyArrayDyn<'_, f32>>().is_ok()
}

fn into_c_pyarray_nd<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| PyValueError::new_err(format!("failed to reshape output array: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

#[allow(clippy::too_many_arguments)]
fn build_projection_spec(
    projection: &str,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    x0: f64,
    y0: f64,
    lat1: Option<f64>,
    lat2: Option<f64>,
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
) -> PyResult<ProjectionSpec> {
    let lower = projection.trim().to_ascii_lowercase().replace('-', "_");
    match lower.as_str() {
        "lambert" | "lambert_conformal" | "lcc" => {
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
                earth_radius,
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
            earth_radius,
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
                earth_radius,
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
        _ => Err(PyValueError::new_err(format!(
            "unsupported projection '{projection}' (expected 'lambert_conformal', 'mercator', 'polar_stereographic', or 'rotated_latlon')"
        ))),
    }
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
    rh_percent=false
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
    lapse_rate: f64,
    orography_is_geopotential: bool,
    water_only: bool,
    clip_humidity: bool,
    rh_percent: bool,
) -> PyResult<Bound<'py, PyDict>> {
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
        .map(is_f32_nd)
        .unwrap_or_else(|| is_f32_nd(source_orography));

    let dict = PyDict::new(py);
    if use_f32 {
        let src_b = borrow_nd_c::<f32>(py, source_orography, "float32")?;
        let tgt_b = borrow_nd_c::<f32>(py, target_orography, "float32")?;
        let shape = src_b.shape().to_vec();
        let sp_b = borrow_opt_nd_c::<f32>(py, sp, "float32")?;
        let t2m_b = borrow_opt_nd_c::<f32>(py, t2m, "float32")?;
        let ts_b = borrow_opt_nd_c::<f32>(py, ts, "float32")?;
        let q2m_b = borrow_opt_nd_c::<f32>(py, q2m, "float32")?;
        let rh2m_b = borrow_opt_nd_c::<f32>(py, rh2m, "float32")?;

        let src_s = src_b.as_slice();
        let tgt_s = tgt_b.as_slice();
        let sp_s = sp_b.as_ref().map(|b| b.as_slice());
        let t2m_s = t2m_b.as_ref().map(|b| b.as_slice());
        let ts_s = ts_b.as_ref().map(|b| b.as_slice());
        let q2m_s = q2m_b.as_ref().map(|b| b.as_slice());
        let rh2m_s = rh2m_b.as_ref().map(|b| b.as_slice());

        let out = py
            .detach(move || {
                rs_correct_surface_orography(src_s, tgt_s, sp_s, t2m_s, ts_s, q2m_s, rh2m_s, opts)
            })
            .map_err(error_to_py)?;

        if let Some(v) = out.sp {
            dict.set_item("sp", into_c_pyarray_nd(py, v, &shape)?)?;
        }
        if let Some(v) = out.t2m {
            dict.set_item("t2m", into_c_pyarray_nd(py, v, &shape)?)?;
        }
        if let Some(v) = out.ts {
            dict.set_item("ts", into_c_pyarray_nd(py, v, &shape)?)?;
        }
        if let Some(v) = out.q2m {
            dict.set_item("q2m", into_c_pyarray_nd(py, v, &shape)?)?;
        }
        if let Some(v) = out.rh2m {
            dict.set_item("rh2m", into_c_pyarray_nd(py, v, &shape)?)?;
        }
    } else {
        let src_b = borrow_nd_c::<f64>(py, source_orography, "float64")?;
        let tgt_b = borrow_nd_c::<f64>(py, target_orography, "float64")?;
        let shape = src_b.shape().to_vec();
        let sp_b = borrow_opt_nd_c::<f64>(py, sp, "float64")?;
        let t2m_b = borrow_opt_nd_c::<f64>(py, t2m, "float64")?;
        let ts_b = borrow_opt_nd_c::<f64>(py, ts, "float64")?;
        let q2m_b = borrow_opt_nd_c::<f64>(py, q2m, "float64")?;
        let rh2m_b = borrow_opt_nd_c::<f64>(py, rh2m, "float64")?;

        let src_s = src_b.as_slice();
        let tgt_s = tgt_b.as_slice();
        let sp_s = sp_b.as_ref().map(|b| b.as_slice());
        let t2m_s = t2m_b.as_ref().map(|b| b.as_slice());
        let ts_s = ts_b.as_ref().map(|b| b.as_slice());
        let q2m_s = q2m_b.as_ref().map(|b| b.as_slice());
        let rh2m_s = rh2m_b.as_ref().map(|b| b.as_slice());

        let out = py
            .detach(move || {
                rs_correct_surface_orography(src_s, tgt_s, sp_s, t2m_s, ts_s, q2m_s, rh2m_s, opts)
            })
            .map_err(error_to_py)?;

        if let Some(v) = out.sp {
            dict.set_item("sp", into_c_pyarray_nd(py, v, &shape)?)?;
        }
        if let Some(v) = out.t2m {
            dict.set_item("t2m", into_c_pyarray_nd(py, v, &shape)?)?;
        }
        if let Some(v) = out.ts {
            dict.set_item("ts", into_c_pyarray_nd(py, v, &shape)?)?;
        }
        if let Some(v) = out.q2m {
            dict.set_item("q2m", into_c_pyarray_nd(py, v, &shape)?)?;
        }
        if let Some(v) = out.rh2m {
            dict.set_item("rh2m", into_c_pyarray_nd(py, v, &shape)?)?;
        }
    }
    Ok(dict)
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
    min_val: Option<f64>,
    max_val: Option<f64>,
    sea_val: Option<f64>,
    threshold: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = PhysicalFieldKind::parse(field_kind).map_err(error_to_py)?;
    if is_f32_nd(values) {
        let vals_b = borrow_nd_c::<f32>(py, values, "float32")?;
        let shape = vals_b.shape().to_vec();
        let lsm_b = borrow_opt_nd_c::<f32>(py, lsm, "float32")?;
        let ts_b = borrow_opt_nd_c::<f32>(py, surface_temperature, "float32")?;
        let vals_s = vals_b.as_slice();
        let opts = ClipFieldOptions {
            lsm: lsm_b.as_ref().map(|b| b.as_slice()),
            surface_temperature: ts_b.as_ref().map(|b| b.as_slice()),
            min_val,
            max_val,
            sea_val,
            threshold,
        };
        let out = py
            .detach(move || rs_clip_physical_field(vals_s, kind, opts))
            .map_err(error_to_py)?;
        into_c_pyarray_nd(py, out, &shape)
    } else {
        let vals_b = borrow_nd_c::<f64>(py, values, "float64")?;
        let shape = vals_b.shape().to_vec();
        let lsm_b = borrow_opt_nd_c::<f64>(py, lsm, "float64")?;
        let ts_b = borrow_opt_nd_c::<f64>(py, surface_temperature, "float64")?;
        let vals_s = vals_b.as_slice();
        let opts = ClipFieldOptions {
            lsm: lsm_b.as_ref().map(|b| b.as_slice()),
            surface_temperature: ts_b.as_ref().map(|b| b.as_slice()),
            min_val,
            max_val,
            sea_val,
            threshold,
        };
        let out = py
            .detach(move || rs_clip_physical_field(vals_s, kind, opts))
            .map_err(error_to_py)?;
        into_c_pyarray_nd(py, out, &shape)
    }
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
    korr: i32,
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
    let mode = Fphor12Mode::from_korr(korr).map_err(error_to_py)?;
    if is_f32_nd(values) {
        let vals_b = borrow_nd_c::<f32>(py, values, "float32")?;
        let shape = vals_b.shape().to_vec();
        let lsm_b = borrow_opt_nd_c::<f32>(py, lsm, "float32")?;
        let sea_b = borrow_opt_nd_c::<f32>(py, psea, "float32")?;
        let min_b = borrow_opt_nd_c::<f32>(py, pmin, "float32")?;
        let max_b = borrow_opt_nd_c::<f32>(py, pmax, "float32")?;
        let sc_b = borrow_opt_nd_c::<f32>(py, pscal, "float32")?;
        let tt_b = borrow_opt_nd_c::<f32>(py, ptt, "float32")?;
        let vals_s = vals_b.as_slice();
        let lsm_s = lsm_b.as_ref().map(|b| b.as_slice());
        let sea_s = sea_b.as_ref().map(|b| b.as_slice());
        let min_s = min_b.as_ref().map(|b| b.as_slice());
        let max_s = max_b.as_ref().map(|b| b.as_slice());
        let sc_s = sc_b.as_ref().map(|b| b.as_slice());
        let tt_s = tt_b.as_ref().map(|b| b.as_slice());
        let out = py
            .detach(move || {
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
        into_c_pyarray_nd(py, out, &shape)
    } else {
        let vals_b = borrow_nd_c::<f64>(py, values, "float64")?;
        let shape = vals_b.shape().to_vec();
        let lsm_b = borrow_opt_nd_c::<f64>(py, lsm, "float64")?;
        let sea_b = borrow_opt_nd_c::<f64>(py, psea, "float64")?;
        let min_b = borrow_opt_nd_c::<f64>(py, pmin, "float64")?;
        let max_b = borrow_opt_nd_c::<f64>(py, pmax, "float64")?;
        let sc_b = borrow_opt_nd_c::<f64>(py, pscal, "float64")?;
        let tt_b = borrow_opt_nd_c::<f64>(py, ptt, "float64")?;
        let vals_s = vals_b.as_slice();
        let lsm_s = lsm_b.as_ref().map(|b| b.as_slice());
        let sea_s = sea_b.as_ref().map(|b| b.as_slice());
        let min_s = min_b.as_ref().map(|b| b.as_slice());
        let max_s = max_b.as_ref().map(|b| b.as_slice());
        let sc_s = sc_b.as_ref().map(|b| b.as_slice());
        let tt_s = tt_b.as_ref().map(|b| b.as_slice());
        let out = py
            .detach(move || {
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
        into_c_pyarray_nd(py, out, &shape)
    }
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
    water_only=false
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
    screen_height_t: f64,
    screen_height_u: f64,
    default_z_low: f64,
    default_p_surf: f64,
    water_only: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = AchmtOptions {
        screen_height_t,
        screen_height_u,
        default_z_low,
        default_p_surf,
        water_only,
    };
    let dict = PyDict::new(py);
    if is_f32_nd(t_low) {
        let tl_b = borrow_nd_c::<f32>(py, t_low, "float32")?;
        let shape = tl_b.shape().to_vec();
        let ql_b = borrow_nd_c::<f32>(py, q_low, "float32")?;
        let ul_b = borrow_nd_c::<f32>(py, u_low, "float32")?;
        let vl_b = borrow_nd_c::<f32>(py, v_low, "float32")?;
        let ts_b = borrow_nd_c::<f32>(py, ts, "float32")?;
        let qs_b = borrow_nd_c::<f32>(py, qs, "float32")?;
        let zm_b = borrow_nd_c::<f32>(py, z0m, "float32")?;
        let zh_b = borrow_nd_c::<f32>(py, z0h, "float32")?;
        let zl_b = borrow_opt_nd_c::<f32>(py, z_low, "float32")?;
        let ps_b = borrow_opt_nd_c::<f32>(py, p_surf, "float32")?;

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

        let out = py
            .detach(move || {
                rs_diagnose_surface_achmt(
                    tl_s, ql_s, ul_s, vl_s, ts_s, qs_s, zm_s, zh_s, zl_s, ps_s, opts,
                )
            })
            .map_err(error_to_py)?;

        dict.set_item("t2m", into_c_pyarray_nd(py, out.t2m, &shape)?)?;
        dict.set_item("q2m", into_c_pyarray_nd(py, out.q2m, &shape)?)?;
        dict.set_item("rh2m", into_c_pyarray_nd(py, out.rh2m, &shape)?)?;
        dict.set_item("u10m", into_c_pyarray_nd(py, out.u10m, &shape)?)?;
        dict.set_item("v10m", into_c_pyarray_nd(py, out.v10m, &shape)?)?;
        dict.set_item(
            "wind_speed_10m",
            into_c_pyarray_nd(py, out.wind_speed_10m, &shape)?,
        )?;
    } else {
        let tl_b = borrow_nd_c::<f64>(py, t_low, "float64")?;
        let shape = tl_b.shape().to_vec();
        let ql_b = borrow_nd_c::<f64>(py, q_low, "float64")?;
        let ul_b = borrow_nd_c::<f64>(py, u_low, "float64")?;
        let vl_b = borrow_nd_c::<f64>(py, v_low, "float64")?;
        let ts_b = borrow_nd_c::<f64>(py, ts, "float64")?;
        let qs_b = borrow_nd_c::<f64>(py, qs, "float64")?;
        let zm_b = borrow_nd_c::<f64>(py, z0m, "float64")?;
        let zh_b = borrow_nd_c::<f64>(py, z0h, "float64")?;
        let zl_b = borrow_opt_nd_c::<f64>(py, z_low, "float64")?;
        let ps_b = borrow_opt_nd_c::<f64>(py, p_surf, "float64")?;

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

        let out = py
            .detach(move || {
                rs_diagnose_surface_achmt(
                    tl_s, ql_s, ul_s, vl_s, ts_s, qs_s, zm_s, zh_s, zl_s, ps_s, opts,
                )
            })
            .map_err(error_to_py)?;

        dict.set_item("t2m", into_c_pyarray_nd(py, out.t2m, &shape)?)?;
        dict.set_item("q2m", into_c_pyarray_nd(py, out.q2m, &shape)?)?;
        dict.set_item("rh2m", into_c_pyarray_nd(py, out.rh2m, &shape)?)?;
        dict.set_item("u10m", into_c_pyarray_nd(py, out.u10m, &shape)?)?;
        dict.set_item("v10m", into_c_pyarray_nd(py, out.v10m, &shape)?)?;
        dict.set_item(
            "wind_speed_10m",
            into_c_pyarray_nd(py, out.wind_speed_10m, &shape)?,
        )?;
    }
    Ok(dict)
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
    if is_f32_nd(u) {
        let u_b = borrow_nd_c::<f32>(py, u, "float32")?;
        let v_b = borrow_nd_c::<f32>(py, v, "float32")?;
        let c_b = borrow_nd_c::<f32>(py, cos_alpha, "float32")?;
        let s_b = borrow_nd_c::<f32>(py, sin_alpha, "float32")?;
        let shape = u_b.shape().to_vec();
        let (us, vs, cs, ss) = (
            u_b.as_slice(),
            v_b.as_slice(),
            c_b.as_slice(),
            s_b.as_slice(),
        );
        let (uo, vo) = py
            .detach(move || rs_rotate_vector_field(us, vs, cs, ss, inverse))
            .map_err(error_to_py)?;
        Ok((
            into_c_pyarray_nd(py, uo, &shape)?,
            into_c_pyarray_nd(py, vo, &shape)?,
        ))
    } else {
        let u_b = borrow_nd_c::<f64>(py, u, "float64")?;
        let v_b = borrow_nd_c::<f64>(py, v, "float64")?;
        let c_b = borrow_nd_c::<f64>(py, cos_alpha, "float64")?;
        let s_b = borrow_nd_c::<f64>(py, sin_alpha, "float64")?;
        let shape = u_b.shape().to_vec();
        let (us, vs, cs, ss) = (
            u_b.as_slice(),
            v_b.as_slice(),
            c_b.as_slice(),
            s_b.as_slice(),
        );
        let (uo, vo) = py
            .detach(move || rs_rotate_vector_field(us, vs, cs, ss, inverse))
            .map_err(error_to_py)?;
        Ok((
            into_c_pyarray_nd(py, uo, &shape)?,
            into_c_pyarray_nd(py, vo, &shape)?,
        ))
    }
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
    if is_f32_nd(t11) {
        let a_b = borrow_nd_c::<f32>(py, t11, "float32")?;
        let b_b = borrow_nd_c::<f32>(py, t12, "float32")?;
        let d_b = borrow_nd_c::<f32>(py, t22, "float32")?;
        let c_b = borrow_nd_c::<f32>(py, cos_alpha, "float32")?;
        let s_b = borrow_nd_c::<f32>(py, sin_alpha, "float32")?;
        let shape = a_b.shape().to_vec();
        let (as_, bs_, ds_, cs, ss) = (
            a_b.as_slice(),
            b_b.as_slice(),
            d_b.as_slice(),
            c_b.as_slice(),
            s_b.as_slice(),
        );
        let (o11, o12, o22) = py
            .detach(move || rs_rotate_tensor_field(as_, bs_, ds_, cs, ss, inverse))
            .map_err(error_to_py)?;
        Ok((
            into_c_pyarray_nd(py, o11, &shape)?,
            into_c_pyarray_nd(py, o12, &shape)?,
            into_c_pyarray_nd(py, o22, &shape)?,
        ))
    } else {
        let a_b = borrow_nd_c::<f64>(py, t11, "float64")?;
        let b_b = borrow_nd_c::<f64>(py, t12, "float64")?;
        let d_b = borrow_nd_c::<f64>(py, t22, "float64")?;
        let c_b = borrow_nd_c::<f64>(py, cos_alpha, "float64")?;
        let s_b = borrow_nd_c::<f64>(py, sin_alpha, "float64")?;
        let shape = a_b.shape().to_vec();
        let (as_, bs_, ds_, cs, ss) = (
            a_b.as_slice(),
            b_b.as_slice(),
            d_b.as_slice(),
            c_b.as_slice(),
            s_b.as_slice(),
        );
        let (o11, o12, o22) = py
            .detach(move || rs_rotate_tensor_field(as_, bs_, ds_, cs, ss, inverse))
            .map_err(error_to_py)?;
        Ok((
            into_c_pyarray_nd(py, o11, &shape)?,
            into_c_pyarray_nd(py, o12, &shape)?,
            into_c_pyarray_nd(py, o22, &shape)?,
        ))
    }
}

/// Evaluate 2D `(ny, nx)` geographic coordinates `(lats_deg, lons_deg)`, local rotation cosines
/// `(cos_alpha, sin_alpha)`, and conformal `map_factor` for a regional projection grid.
#[pyfunction]
#[pyo3(signature = (
    projection,
    nx,
    ny,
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
    earth_radius=RA
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn projected_grid_latlon_and_rotation<'py>(
    py: Python<'py>,
    projection: &str,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    x0: f64,
    y0: f64,
    lat1: Option<f64>,
    lat2: Option<f64>,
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
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)> {
    let spec = build_projection_spec(
        projection,
        nx,
        ny,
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
    )?;
    let geom = py
        .detach(move || spec.grid_latlon_and_rotation())
        .map_err(error_to_py)?;
    Ok((
        into_c_pyarray2(py, geom.lats_deg, geom.ny, geom.nx)?,
        into_c_pyarray2(py, geom.lons_deg, geom.ny, geom.nx)?,
        into_c_pyarray2(py, geom.cos_alpha, geom.ny, geom.nx)?,
        into_c_pyarray2(py, geom.sin_alpha, geom.ny, geom.nx)?,
        into_c_pyarray2(py, geom.map_factor, geom.ny, geom.nx)?,
    ))
}

/// Forward map geographic `(lats_deg, lons_deg)` to regional projection coordinates `(x, y)`.
#[pyfunction]
#[pyo3(signature = (
    projection,
    lats_deg,
    lons_deg,
    nx=1,
    ny=1,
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
    earth_radius=RA
))]
#[allow(clippy::too_many_arguments)]
fn projected_grid_forward<'py>(
    py: Python<'py>,
    projection: &str,
    lats_deg: &Bound<'py, PyAny>,
    lons_deg: &Bound<'py, PyAny>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    x0: f64,
    y0: f64,
    lat1: Option<f64>,
    lat2: Option<f64>,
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
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let spec = build_projection_spec(
        projection,
        nx,
        ny,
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
    )?;
    let lat_b = borrow_nd_c::<f64>(py, lats_deg, "float64")?;
    let lon_b = borrow_nd_c::<f64>(py, lons_deg, "float64")?;
    let shape = lat_b.shape().to_vec();
    let lat_s = lat_b.as_slice();
    let lon_s = lon_b.as_slice();
    let (xs, ys) = py
        .detach(move || spec.forward(lat_s, lon_s))
        .map_err(error_to_py)?;
    Ok((
        into_c_pyarray_nd(py, xs, &shape)?,
        into_c_pyarray_nd(py, ys, &shape)?,
    ))
}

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
    let quad = py
        .detach(|| fullpos_spectral::sugaw(nlat))
        .map_err(error_to_py)?;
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

fn parse_conservative_grid<'py>(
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
            let nside: usize = dict
                .get_item("nside")?
                .ok_or_else(|| PyValueError::new_err("healpix grid_spec requires 'nside'"))?
                .extract()?;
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
            let lats_b = borrow_1d::<f64>(py, &lats_obj, "float64")?;
            let nloen_b = borrow_1d::<i64>(py, &nloen_obj, "int64")?;
            let mut nloen = Vec::with_capacity(nloen_b.as_slice().len());
            for (j, &v) in nloen_b.as_slice().iter().enumerate() {
                if v <= 0 {
                    return Err(PyValueError::new_err(format!(
                        "nloen[{j}] must be positive, got {v}"
                    )));
                }
                nloen.push(v as usize);
            }
            let lon0_rad: f64 = match dict.get_item("lon0_rad")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            };
            if let Some(w_obj) = dict.get_item("quad_weights")?.filter(|v| !v.is_none()) {
                let w_b = borrow_1d::<f64>(py, &w_obj, "float64")?;
                return ConservativeGrid::from_gaussian_with_weights(
                    lats_b.as_slice().to_vec(),
                    nloen,
                    w_b.as_slice(),
                    lon0_rad,
                )
                .map_err(error_to_py);
            }
            let lat_bounds_rad = match dict.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b_obj) => Some(borrow_1d::<f64>(py, &b_obj, "float64")?.as_slice().to_vec()),
                None => None,
            };
            if lat_bounds_rad.is_none() {
                let use_weights: Option<bool> = match dict
                    .get_item("use_gaussian_weights")?
                    .filter(|v| !v.is_none())
                {
                    Some(v) => Some(v.is_truthy()?),
                    None => None,
                };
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
            let lats_b = borrow_1d::<f64>(py, &lats_obj, "float64")?;
            let lons_b = borrow_1d::<f64>(py, &lons_obj, "float64")?;
            let lat_bounds_rad = match dict.get_item("lat_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b_obj) => Some(borrow_1d::<f64>(py, &b_obj, "float64")?.as_slice().to_vec()),
                None => None,
            };
            let lon_bounds_rad = match dict.get_item("lon_bounds_rad")?.filter(|v| !v.is_none()) {
                Some(b_obj) => Some(borrow_1d::<f64>(py, &b_obj, "float64")?.as_slice().to_vec()),
                None => None,
            };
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

fn modify_precipitation_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_pl: Option<&Bound<'py, PyAny>>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let shape = val_b.shape().to_vec();
    let val_s = val_b.as_slice();

    let (grid, nfields) = if let Some(pl_obj) = source_pl.filter(|o| !o.is_none()) {
        let pl_b = borrow_1d::<i32>(py, pl_obj, "int32")?;
        let grid = SourceRowGrid::from_nloen_i32(pl_b.as_slice()).map_err(error_to_py)?;
        let nf = match *shape.as_slice() {
            [np] => {
                grid.validate_field_len(np).map_err(error_to_py)?;
                1usize
            }
            [nf, np] => {
                grid.validate_field_len(np).map_err(error_to_py)?;
                nf
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "reduced modify_precipitation_field expects 1D (npoints,) or 2D (nfields, npoints), got shape {shape:?}"
                )));
            }
        };
        (grid, nf)
    } else {
        match *shape.as_slice() {
            [nlat, nlon] => (
                SourceRowGrid::from_nloen(vec![nlon; nlat]).map_err(error_to_py)?,
                1usize,
            ),
            [nf, nlat, nlon] => (
                SourceRowGrid::from_nloen(vec![nlon; nlat]).map_err(error_to_py)?,
                nf,
            ),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "regular modify_precipitation_field expects 2D (nlat, nlon) or 3D (nfields, nlat, nlon), got shape {shape:?}"
                )));
            }
        }
    };

    let is_single = nfields == 1 && (shape.len() == 1 || (source_pl.is_none() && shape.len() == 2));
    let out = py
        .detach(|| {
            if is_single {
                rs_modify_precipitation_field(val_s, &grid)
            } else {
                rs_modify_precipitation_field_batch(val_s, &grid, nfields)
            }
        })
        .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, &shape)
}

/// Apply OpenIFS CY49R1 `FPMODPREC` precipitation pre-modification prior to horizontal interpolation.
#[pyfunction]
#[pyo3(signature = (values, *, source_pl=None))]
fn modify_precipitation_field<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_pl: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if is_f32_nd(values) {
        modify_precipitation_typed::<f32>(py, values, source_pl, "float32")
    } else {
        modify_precipitation_typed::<f64>(py, values, source_pl, "float64")
    }
}

/// Return exact spherical cell solid angles [steradians] for a `ConservativeGrid` specification.
#[pyfunction]
#[pyo3(signature = (grid_spec))]
fn grid_cell_areas<'py>(
    py: Python<'py>,
    grid_spec: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let grid = parse_conservative_grid(py, grid_spec)?;
    let areas = py
        .detach(|| rs_grid_cell_areas(&grid))
        .map_err(error_to_py)?;
    Ok(into_pyarray1(py, areas))
}

fn apply_conservative_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src: &ConservativeGrid,
    tgt: &ConservativeGrid,
    src_mask: Option<&Bound<'py, PyAny>>,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let shape = val_b.shape().to_vec();
    let val_s = val_b.as_slice();
    let n_src = src.npoints();
    let n_tgt = tgt.npoints();

    match *shape.as_slice() {
        [np] => {
            if np != n_src {
                return Err(PyValueError::new_err(format!(
                    "values length {np} does not match source grid npoints {n_src}"
                )));
            }
            let mask_b = borrow_optional_bool_mask_1d(py, src_mask, n_src, "src_mask")?;
            let mask_s = mask_b.as_ref().map(BorrowedBoolMask::as_slice);
            let out = py
                .detach(|| rs_apply_conservative_single(val_s, src, tgt, mask_s))
                .map_err(error_to_py)?;
            Ok(into_pyarray1(py, out))
        }
        [nf, np] => {
            if np != n_src {
                return Err(PyValueError::new_err(format!(
                    "values shape ({nf}, {np}) does not match source grid npoints {n_src}"
                )));
            }
            let mask_b = borrow_optional_bool_mask_batch(py, src_mask, nf, n_src)?;
            let mask_s = mask_b.as_ref().map(BorrowedBoolMask::as_slice);
            let out = py
                .detach(|| rs_apply_conservative_batch(val_s, nf, src, tgt, mask_s))
                .map_err(error_to_py)?;
            into_c_pyarray2(py, out, nf, n_tgt)
        }
        _ => Err(PyValueError::new_err(format!(
            "apply_conservative_batch expects 1D (n_src,) or 2D (nfields, n_src), got shape {shape:?}"
        ))),
    }
}

/// First-order area-weighted conservative regridding (`MIR gridbox` + `HEALPixMethod` quadtree).
#[pyfunction]
#[pyo3(signature = (values, source_grid, target_grid, *, src_mask=None))]
fn apply_conservative_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_grid: &Bound<'py, PyAny>,
    target_grid: &Bound<'py, PyAny>,
    src_mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let src = parse_conservative_grid(py, source_grid)?;
    let tgt = parse_conservative_grid(py, target_grid)?;

    if is_f32_nd(values) {
        apply_conservative_typed::<f32>(py, values, &src, &tgt, src_mask, "float32")
    } else {
        apply_conservative_typed::<f64>(py, values, &src, &tgt, src_mask, "float64")
    }
}

/// Return validated HEALPix grid metadata (`nside`, `order`, `nrings`, `npoints`, `pixel_area_sr`,
/// `ring_nlons`, `ring_latitudes_deg`, `canonical_name`).
#[pyfunction]
#[pyo3(signature = (nside=None, order="ring", *, name=None))]
fn healpix_grid_info<'py>(
    py: Python<'py>,
    nside: Option<usize>,
    order: &str,
    name: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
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
    nside: usize,
    order: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let spec = parse_healpix_spec(nside, order)?;
    let (lats, lons) = py.detach(|| rs_healpix_pixel_latlon_rad(spec));
    Ok((into_pyarray1(py, lats), into_pyarray1(py, lons)))
}

fn healpix_reorder_typed<'py, T: Element + Copy + Send + Sync>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    spec: HealpixGridSpec,
    to_order: HealpixOrder,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let shape = val_b.shape().to_vec();
    let val_s = val_b.as_slice();
    let nfields = match *shape.as_slice() {
        [np] => {
            if np != spec.npoints {
                return Err(PyValueError::new_err(format!(
                    "values length {np} does not match HEALPix npix {}",
                    spec.npoints
                )));
            }
            1usize
        }
        [nf, np] => {
            if np != spec.npoints {
                return Err(PyValueError::new_err(format!(
                    "values shape ({nf}, {np}) does not match HEALPix npix {}",
                    spec.npoints
                )));
            }
            nf
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "healpix_reorder_batch expects 1D (npix,) or 2D (nfields, npix), got shape {shape:?}"
            )));
        }
    };
    let out = py
        .detach(|| rs_healpix_reorder_batch(val_s, nfields, spec, to_order))
        .map_err(error_to_py)?;
    into_c_pyarray_nd(py, out, &shape)
}

/// Reorder 1D `(npix,)` or 2D `(nfields, npix)` HEALPix fields between `ring` and `nested`.
#[pyfunction]
#[pyo3(signature = (values, nside, from_order, to_order))]
fn healpix_reorder_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nside: usize,
    from_order: &str,
    to_order: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let spec = parse_healpix_spec(nside, from_order)?;
    let dst_order = HealpixOrder::parse(to_order).map_err(error_to_py)?;
    if is_f32_nd(values) {
        healpix_reorder_typed::<f32>(py, values, spec, dst_order, "float32")
    } else {
        healpix_reorder_typed::<f64>(py, values, spec, dst_order, "float64")
    }
}

fn healpix_interpolate_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source: HealpixGridSpec,
    target_lats_rad: &[f64],
    target_lons_rad: &[f64],
    target_shape: &[usize],
    method: HealpixInterpMethod,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let shape = val_b.shape().to_vec();
    let val_s = val_b.as_slice();
    match *shape.as_slice() {
        [np] => {
            if np != source.npoints {
                return Err(PyValueError::new_err(format!(
                    "values length {np} does not match HEALPix npix {}",
                    source.npoints
                )));
            }
            let out = py
                .detach(|| {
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
        [nf, np] => {
            if np != source.npoints {
                return Err(PyValueError::new_err(format!(
                    "values shape ({nf}, {np}) does not match HEALPix npix {}",
                    source.npoints
                )));
            }
            let out = py
                .detach(|| {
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
        _ => Err(PyValueError::new_err(format!(
            "healpix_interpolate_batch expects 1D (npix,) or 2D (nfields, npix), got shape {shape:?}"
        ))),
    }
}

/// Interpolate HEALPix fields (`H<N>` / `HN<N>`) onto arbitrary `(target_lats_rad, target_lons_rad)`.
#[pyfunction]
#[pyo3(signature = (values, nside, target_lats_rad, target_lons_rad, *, order="ring", method="bilinear"))]
fn healpix_interpolate_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nside: usize,
    target_lats_rad: &Bound<'py, PyAny>,
    target_lons_rad: &Bound<'py, PyAny>,
    order: &str,
    method: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let source = parse_healpix_spec(nside, order)?;
    let interp_method = HealpixInterpMethod::parse(method).map_err(error_to_py)?;
    let lat_b = borrow_nd_c::<f64>(py, target_lats_rad, "float64")?;
    let lon_b = borrow_nd_c::<f64>(py, target_lons_rad, "float64")?;
    if lat_b.shape() != lon_b.shape() {
        return Err(PyValueError::new_err(format!(
            "target_lats_rad shape {:?} must match target_lons_rad shape {:?}",
            lat_b.shape(),
            lon_b.shape()
        )));
    }
    let target_shape = lat_b.shape().to_vec();
    let (lat_s, lon_s) = (lat_b.as_slice(), lon_b.as_slice());

    if is_f32_nd(values) {
        healpix_interpolate_typed::<f32>(
            py,
            values,
            source,
            lat_s,
            lon_s,
            &target_shape,
            interp_method,
            "float32",
        )
    } else {
        healpix_interpolate_typed::<f64>(
            py,
            values,
            source,
            lat_s,
            lon_s,
            &target_shape,
            interp_method,
            "float64",
        )
    }
}

fn healpix_to_healpix_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source: HealpixGridSpec,
    target: HealpixGridSpec,
    method: HealpixInterpMethod,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let shape = val_b.shape().to_vec();
    let val_s = val_b.as_slice();
    match *shape.as_slice() {
        [np] => {
            if np != source.npoints {
                return Err(PyValueError::new_err(format!(
                    "values length {np} does not match source HEALPix npix {}",
                    source.npoints
                )));
            }
            let out = py
                .detach(|| rs_healpix_to_healpix_batch(val_s, 1, source, target, method))
                .map_err(error_to_py)?;
            Ok(into_pyarray1(py, out))
        }
        [nf, np] => {
            if np != source.npoints {
                return Err(PyValueError::new_err(format!(
                    "values shape ({nf}, {np}) does not match source HEALPix npix {}",
                    source.npoints
                )));
            }
            let out = py
                .detach(|| rs_healpix_to_healpix_batch(val_s, nf, source, target, method))
                .map_err(error_to_py)?;
            into_c_pyarray2(py, out, nf, target.npoints)
        }
        _ => Err(PyValueError::new_err(format!(
            "healpix_to_healpix_batch expects 1D (npix,) or 2D (nfields, npix), got shape {shape:?}"
        ))),
    }
}

/// Interpolate HEALPix fields directly onto another HEALPix grid (`H<N1>` -> `H<N2>`).
#[pyfunction]
#[pyo3(signature = (values, source_nside, target_nside, *, source_order="ring", target_order="ring", method="bilinear"))]
fn healpix_to_healpix_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_nside: usize,
    target_nside: usize,
    source_order: &str,
    target_order: &str,
    method: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let source = parse_healpix_spec(source_nside, source_order)?;
    let target = parse_healpix_spec(target_nside, target_order)?;
    let interp_method = HealpixInterpMethod::parse(method).map_err(error_to_py)?;
    if is_f32_nd(values) {
        healpix_to_healpix_typed::<f32>(py, values, source, target, interp_method, "float32")
    } else {
        healpix_to_healpix_typed::<f64>(py, values, source, target, interp_method, "float64")
    }
}

#[allow(clippy::too_many_arguments)]
fn grid_to_healpix_typed<'py, T: Element + fullpos_core::FullposFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_lats_rad: &[f64],
    source_pl: Option<&Bound<'py, PyAny>>,
    target_hp: HealpixGridSpec,
    method: HealpixInterpMethod,
    polar_mode: PolarMode,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let val_b = borrow_nd_c::<T>(py, values, dtype_name)?;
    let shape = val_b.shape().to_vec();
    let val_s = val_b.as_slice();

    let (source_grid, nfields, is_single) = if let Some(pl_obj) = source_pl.filter(|o| !o.is_none())
    {
        let pl_b = borrow_1d::<i32>(py, pl_obj, "int32")?;
        let grid = SourceRowGrid::from_nloen_i32(pl_b.as_slice()).map_err(error_to_py)?;
        match *shape.as_slice() {
            [np] => {
                grid.validate_field_len(np).map_err(error_to_py)?;
                (grid, 1usize, true)
            }
            [nf, np] => {
                grid.validate_field_len(np).map_err(error_to_py)?;
                (grid, nf, false)
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "reduced grid_to_healpix_batch expects 1D (npoints,) or 2D (nfields, npoints), got shape {shape:?}"
                )));
            }
        }
    } else {
        match *shape.as_slice() {
            [nlat, nlon] => (
                SourceRowGrid::from_nloen(vec![nlon; nlat]).map_err(error_to_py)?,
                1usize,
                true,
            ),
            [nf, nlat, nlon] => (
                SourceRowGrid::from_nloen(vec![nlon; nlat]).map_err(error_to_py)?,
                nf,
                false,
            ),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "regular grid_to_healpix_batch expects 2D (nlat, nlon) or 3D (nfields, nlat, nlon), got shape {shape:?}"
                )));
            }
        }
    };

    if source_lats_rad.len() != source_grid.nlat {
        return Err(PyValueError::new_err(format!(
            "source_lats_rad length ({}) must match source grid nlat ({})",
            source_lats_rad.len(),
            source_grid.nlat
        )));
    }

    let out = py
        .detach(|| {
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
    if is_single {
        Ok(into_pyarray1(py, out))
    } else {
        into_c_pyarray2(py, out, nfields, target_hp.npoints)
    }
}

/// Interpolate fields from a regular/reduced Gaussian or lat-lon grid onto a HEALPix grid.
#[pyfunction]
#[pyo3(signature = (values, source_lats_rad, target_nside, *, source_pl=None, target_order="ring", method="bilinear", polar_mode="legacy"))]
#[allow(clippy::too_many_arguments)]
fn grid_to_healpix_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    source_lats_rad: &Bound<'py, PyAny>,
    target_nside: usize,
    source_pl: Option<&Bound<'py, PyAny>>,
    target_order: &str,
    method: &str,
    polar_mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let lats_b = borrow_1d::<f64>(py, source_lats_rad, "float64")?;
    let target_hp = parse_healpix_spec(target_nside, target_order)?;
    let interp_method = HealpixInterpMethod::parse(method).map_err(error_to_py)?;
    let pmode = PolarMode::parse(polar_mode).map_err(error_to_py)?;
    if is_f32_nd(values) {
        grid_to_healpix_typed::<f32>(
            py,
            values,
            lats_b.as_slice(),
            source_pl,
            target_hp,
            interp_method,
            pmode,
            "float32",
        )
    } else {
        grid_to_healpix_typed::<f64>(
            py,
            values,
            lats_b.as_slice(),
            source_pl,
            target_hp,
            interp_method,
            pmode,
            "float64",
        )
    }
}

/// Register all 29 horizontal interpolation, physical-correction, projection, conservative,
/// and HEALPix functions onto `fullpos._fullpos_rs`.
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
    m.add_function(wrap_pyfunction!(horizontal_halo_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_halo_kernel_batch, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_masked_regular_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_masked_regular_kernel_batch, m)?)?;
    m.add_function(wrap_pyfunction!(correct_surface_orography, m)?)?;
    m.add_function(wrap_pyfunction!(clip_physical_field, m)?)?;
    m.add_function(wrap_pyfunction!(fphor12_clip, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_surface_achmt, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_vector_field, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_tensor_field, m)?)?;
    m.add_function(wrap_pyfunction!(projected_grid_latlon_and_rotation, m)?)?;
    m.add_function(wrap_pyfunction!(projected_grid_forward, m)?)?;
    m.add_function(wrap_pyfunction!(modify_precipitation_field, m)?)?;
    m.add_function(wrap_pyfunction!(grid_cell_areas, m)?)?;
    m.add_function(wrap_pyfunction!(apply_conservative_batch, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_grid_info, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_pixel_latlon_rad, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_reorder_batch, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_interpolate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_to_healpix_batch, m)?)?;
    m.add_function(wrap_pyfunction!(grid_to_healpix_batch, m)?)?;
    Ok(())
}
