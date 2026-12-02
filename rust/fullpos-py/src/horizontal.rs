//! PyO3 bindings for the 9 horizontal interpolation `_ectrans` functions.
//!
//! Owned by the Phase 2 `horizontal` worker. Signatures, defaults, dtypes, shapes,
//! and error semantics match `legacy/src/_ectrans.c` and `src/fullpos/interpolation/kernels.py`
//! 1:1 while adding:
//! - Zero-copy input borrows (`PyReadonlyArray`) for both `f32` and `f64` arrays.
//! - Native `f32` fast paths (never upcasting 137-level `f32` stacks to `f64`).
//! - GIL release (`py.detach`) + Rayon parallelism + compact cached plans.

use fullpos_core::FullposError;
use fullpos_horizontal::{
    fpavg_kernel as rs_fpavg_kernel, fpint12_kernel as rs_fpint12_kernel,
    fpint4_kernel as rs_fpint4_kernel, fpint4x_kernel as rs_fpint4x_kernel,
    fpnear_kernel as rs_fpnear_kernel, horizontal_halo_kernel_batch_for_grid,
    horizontal_halo_kernel_for_grid, horizontal_masked_kernel_batch_field_major_for_grid,
    horizontal_masked_kernel_for_grid, horizontal_regular_kernel_batch_field_major_for_grid,
    horizontal_regular_kernel_batch_for_grid, horizontal_regular_kernel_for_grid, Fpint12Inputs,
    Fpint4Inputs, Fpint4xInputs, HaloKernelInputs, InterpolationMethod, MaskedApplyOptions,
    MonotonicMode, SourceRowGrid,
};
use numpy::ndarray::{Array2, ShapeBuilder};
use numpy::{
    Element, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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
        return Err(PyValueError::new_err(
            "pwxx must have shape (kfproma, 4)",
        ));
    }
    if pwxy.shape() != (kfproma, 12) {
        return Err(PyValueError::new_err(
            "pwxy must have shape (kfproma, 12)",
        ));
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
) -> PyResult<(InterpolationMethod, MonotonicMode)> {
    let parsed_method = InterpolationMethod::parse_regular(method).map_err(error_to_py)?;
    let mono = MonotonicMode::from(extract_truthy(monotonic, false)?);
    if mono == MonotonicMode::Clamp4Point && parsed_method != InterpolationMethod::Quadratic12 {
        return Err(error_to_py(FullposError::InvalidArgument(
            "monotonic=True is only supported with method='quadratic12'".to_string(),
        )));
    }
    Ok((parsed_method, mono))
}

/// Call OpenIFS/FULLPOS `SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12` for a single global field.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None))]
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
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, mono) = parse_regular_options(method, monotonic)?;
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
                horizontal_regular_kernel_for_grid(
                    vals,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
                )
            })
            .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    } else {
        let vals_b = borrow_1d::<f64>(py, values, "float64")?;
        let vals = vals_b.as_slice();
        let out = py
            .detach(move || {
                horizontal_regular_kernel_for_grid(
                    vals,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
                )
            })
            .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    }
}

/// Call OpenIFS/FULLPOS `SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12` for a point-major batch `(nsrc, nfields)`.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None))]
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
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, mono) = parse_regular_options(method, monotonic)?;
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
                horizontal_regular_kernel_batch_for_grid(
                    vals,
                    nfields,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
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
                horizontal_regular_kernel_batch_for_grid(
                    vals,
                    nfields,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
                )
            })
            .map_err(error_to_py)?;
        into_fortran_pyarray2(py, out, ntarget, nfields)
    }
}

/// Call OpenIFS/FULLPOS `SUHOW1`/`SUHOW2` + `FPINT4`/`FPINT12` for a C-contiguous field-major batch `(nfields, nsrc)`.
#[pyfunction]
#[pyo3(signature = (values, nloen, source_lats, target_lats, target_lons, method="bilinear", monotonic=None))]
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
) -> PyResult<Bound<'py, PyAny>> {
    let (parsed_method, mono) = parse_regular_options(method, monotonic)?;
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
                horizontal_regular_kernel_batch_field_major_for_grid(
                    vals,
                    nfields,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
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
                horizontal_regular_kernel_batch_field_major_for_grid(
                    vals,
                    nfields,
                    grid,
                    src_lats,
                    tgt_lats,
                    tgt_lons,
                    parsed_method,
                    mono,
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
    let tgt_mask_b =
        borrow_optional_bool_mask_1d(py, target_mask, tgt_lats.len(), "target_mask")?;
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

/// Register all 12 horizontal interpolation functions onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fpint4_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpint12_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpint4x_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpavg_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(fpnear_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_regular_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_regular_kernel_batch, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_regular_kernel_batch_field_major, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_halo_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_halo_kernel_batch, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_masked_regular_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(horizontal_masked_regular_kernel_batch, m)?)?;
    Ok(())
}
