//! Single PyO3 extension module `fullpos._fullpos_rs`.
//!
//! Domain bindings are cleanly split into separate modules so Phase 2 workers
//! (`horizontal`, `spectral`, `vertical`) can implement their bindings in parallel
//! without file collisions:
//! - [`horizontal`]: 35 OpenIFS & MIR horizontal interpolation/projection/conservative/HEALPix/unstructured entry points (`_ectrans` shim).
//! - [`spectral`]: 5 `ecTrans` spectral entry points + `gaussian_latitudes_ecmwf` (`_ectrans` shim).
//! - [`vertical`]: 18 OpenIFS vertical interpolation & diagnostic entry points (`_vertical_native` shim).

mod area;
mod circulation;
mod column_integral;
mod conservative_fct;
mod const_desc;
mod constants;
mod cubed_sphere;
mod ffi;
mod frame;
mod gridbox_stats;
mod horizontal;
mod hybrid_dynamics;
mod lam_ezone;
mod layout_transpose;
mod mass_correction;
mod nabla;
mod ocean;
mod ocean_cgrid;
#[cfg(feature = "physics")]
mod physics;
mod planner;
mod remap_927;
mod runtime_config;
mod schmidt;
mod sl3d;
mod spectral;
mod streaming;
mod vector;
mod vertical;
mod vertical_io;
mod vertical_remap;
mod vfe;
mod weather;
mod weights_interop;

use std::mem::{ManuallyDrop, MaybeUninit};

use fullpos_core::FullposError;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyInt, PyType};

#[inline(never)]
#[allow(clippy::disallowed_methods)]
fn detach_dyn(py: Python<'_>, f: &mut (dyn FnMut() + Send), apply_scope: bool) {
    if apply_scope {
        let scoped = fullpos_core::current_scoped_threads();
        py.detach(|| fullpos_core::run_with_resolved_dyn(scoped, f));
    } else {
        py.detach(f);
    }
}

#[inline]
fn detach_with_scope<R: Send>(
    py: Python<'_>,
    f: impl FnOnce() -> R + Send,
    apply_scope: bool,
) -> R {
    let mut func = ManuallyDrop::new(f);
    let mut out = MaybeUninit::<R>::uninit();
    let mut thunk = || {
        // SAFETY: `thunk` is invoked once by `detach_dyn`.
        let cb = unsafe { ManuallyDrop::take(&mut func) };
        out.write(cb());
    };
    detach_dyn(py, &mut thunk, apply_scope);
    // SAFETY: `thunk` always initializes `out` before returning normally.
    unsafe { out.assume_init() }
}

/// Release the Python GIL and execute `f` inside any active scoped Rayon thread pool.
#[inline]
pub(crate) fn detach_scoped<R: Send>(py: Python<'_>, f: impl FnOnce() -> R + Send) -> R {
    detach_with_scope(py, f, true)
}

/// Release the Python GIL for genuinely serial (non-Rayon) Rust work.
#[inline]
pub(crate) fn detach_serial<R: Send>(py: Python<'_>, f: impl FnOnce() -> R + Send) -> R {
    detach_with_scope(py, f, false)
}

static FULLPOS_ARGUMENT_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static FULLPOS_DIMENSION_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static FULLPOS_GRID_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static FULLPOS_TYPE_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static FULLPOS_NUMERICAL_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static FULLPOS_NOT_IMPLEMENTED_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();

#[inline(never)]
fn make_domain_err(
    slot: &'static PyOnceLock<Py<PyType>>,
    attr_name: &str,
    msg: String,
    fallback: fn(String) -> PyErr,
) -> PyErr {
    Python::attach(|py| {
        if let Ok(ty) = slot.get_or_try_init(py, || -> PyResult<Py<PyType>> {
            let mod_errors = py.import("fullpos.errors")?;
            let cls = mod_errors.getattr(attr_name)?;
            let ty = cls.cast_into::<PyType>()?;
            Ok(ty.unbind())
        }) {
            PyErr::from_type(ty.bind(py).clone(), (msg,))
        } else {
            fallback(msg)
        }
    })
}

/// Construct a `FullposArgumentError` (falling back to built-in `ValueError`).
#[inline(never)]
pub(crate) fn argument_err(msg: String) -> PyErr {
    make_domain_err(
        &FULLPOS_ARGUMENT_ERROR,
        "FullposArgumentError",
        msg,
        PyValueError::new_err,
    )
}

/// Construct a `FullposDimensionError` (falling back to built-in `ValueError`).
#[inline(never)]
pub(crate) fn dimension_err(msg: String) -> PyErr {
    make_domain_err(
        &FULLPOS_DIMENSION_ERROR,
        "FullposDimensionError",
        msg,
        PyValueError::new_err,
    )
}

/// Construct a `FullposGridError` (falling back to built-in `ValueError`).
#[inline(never)]
pub(crate) fn grid_err(msg: String) -> PyErr {
    make_domain_err(
        &FULLPOS_GRID_ERROR,
        "FullposGridError",
        msg,
        PyValueError::new_err,
    )
}

/// Construct a `FullposTypeError` (falling back to built-in `TypeError`).
#[inline(never)]
pub(crate) fn type_err(msg: String) -> PyErr {
    make_domain_err(
        &FULLPOS_TYPE_ERROR,
        "FullposTypeError",
        msg,
        PyTypeError::new_err,
    )
}

/// Construct a `FullposNumericalError` (falling back to built-in `RuntimeError`).
#[inline(never)]
pub(crate) fn numerical_err(msg: String) -> PyErr {
    make_domain_err(
        &FULLPOS_NUMERICAL_ERROR,
        "FullposNumericalError",
        msg,
        PyRuntimeError::new_err,
    )
}

/// Construct a `FullposNotImplementedError` (falling back to built-in `NotImplementedError`).
#[inline(never)]
pub(crate) fn not_implemented_err(msg: String) -> PyErr {
    make_domain_err(
        &FULLPOS_NOT_IMPLEMENTED_ERROR,
        "FullposNotImplementedError",
        msg,
        PyNotImplementedError::new_err,
    )
}

/// Convert a [`FullposError`] into the appropriate Python exception type.
pub(crate) fn error_to_py(err: FullposError) -> PyErr {
    match err {
        FullposError::InvalidArgument(msg) => argument_err(msg),
        FullposError::InvalidGrid(msg) => grid_err(msg),
        FullposError::DimensionMismatch { expected, actual } => dimension_err(format!(
            "dimension mismatch: expected {expected}, got {actual}"
        )),
        FullposError::NumericalError(msg) => numerical_err(msg),
        FullposError::NotImplemented { component, detail } => {
            not_implemented_err(format!("{component} is not yet implemented ({detail})"))
        }
    }
}

/// Extract a strict boolean flag accepting `None` (returning `default`), Python `bool`,
/// 0-D NumPy boolean scalars, or exact binary (`0`/`1`) integers.
///
/// Rejects non-binary integers (such as `2` or `-1`) with `FullposArgumentError`
/// (`ValueError`) and non-boolean / non-integer types (such as strings, floats,
/// containers, or `ndim > 0` arrays) with `FullposTypeError` (`TypeError`).
pub(crate) fn extract_truthy(obj: Option<&Bound<'_, PyAny>>, default: bool) -> PyResult<bool> {
    let Some(value) = obj else {
        return Ok(default);
    };
    if value.is_none() {
        return Ok(default);
    }
    if value.is_instance_of::<PyBool>() {
        return value.extract::<bool>();
    }
    if value.is_instance_of::<PyInt>() {
        return match value.extract::<i128>() {
            Ok(0) => Ok(false),
            Ok(1) => Ok(true),
            Ok(v) => Err(argument_err(format!(
                "expected a boolean or binary (0/1) integer flag, got integer {v}"
            ))),
            Err(_) => Err(argument_err(format!(
                "expected a boolean or binary (0/1) integer flag, got integer {value}"
            ))),
        };
    }
    if let (Some(dt), Some(ndim_obj)) = (value.getattr_opt("dtype")?, value.getattr_opt("ndim")?) {
        let ndim = ndim_obj.extract::<usize>().ok();
        let kind = dt
            .getattr_opt("kind")?
            .and_then(|k| k.extract::<String>().ok());
        if ndim == Some(0) {
            match kind.as_deref() {
                Some("b") => {
                    return value.call_method0("item")?.extract::<bool>();
                }
                Some("i") | Some("u") => {
                    let item = value.call_method0("item")?;
                    return match item.extract::<i128>() {
                        Ok(0) => Ok(false),
                        Ok(1) => Ok(true),
                        Ok(v) => Err(argument_err(format!(
                            "expected a boolean or binary (0/1) integer flag, got integer {v}"
                        ))),
                        Err(_) => Err(argument_err(format!(
                            "expected a boolean or binary (0/1) integer flag, got integer {item}"
                        ))),
                    };
                }
                _ => {}
            }
        }
    }
    let type_name = value
        .get_type()
        .name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "unknown".to_owned());
    Err(type_err(format!(
        "expected a boolean or binary (0/1) integer flag, got {type_name}"
    )))
}

/// Return runtime diagnostics for the standalone Pure-Rust OpenIFS CY49R1 backend.
#[pyfunction]
fn backend_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("backend", "rust")?;
    dict.set_item("extension", "fullpos._fullpos_rs")?;
    dict.set_item("version", env!("CARGO_PKG_VERSION"))?;
    dict.set_item("openifs_cycle", "CY49R1")?;
    dict.set_item("standalone", true)?;
    dict.set_item("physics", cfg!(feature = "physics"))?;
    dict.set_item("precisions", vec!["float32", "float64"])?;
    dict.set_item("phase", "pure-rust-cy49r1")?;
    Ok(dict)
}

#[inline(never)]
pub(crate) fn clear_caches_internal(include_thread_pools: bool) {
    fullpos_horizontal::clear_caches();
    fullpos_spectral::clear_caches();
    fullpos_core::clear_healpix_lut_cache();
    horizontal::clear_local_caches();
    if include_thread_pools {
        fullpos_core::clear_pool_cache();
    }
}

/// Clear all internal horizontal and spectral plan caches (and optionally thread-pool caches).
#[pyfunction]
#[pyo3(signature = (include_thread_pools=false))]
fn clear_caches(include_thread_pools: bool) {
    clear_caches_internal(include_thread_pools);
}

/// Return estimated cached memory footprints (in bytes) across spectral and horizontal plan caches.
#[pyfunction]
fn cached_memory_bytes(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let spectral_bytes = fullpos_spectral::cached_bytes();
    let horizontal_bytes =
        fullpos_horizontal::cached_bytes().saturating_add(fullpos_core::cached_healpix_lut_bytes());
    let total_bytes = spectral_bytes.saturating_add(horizontal_bytes);
    let dict = PyDict::new(py);
    dict.set_item("spectral_bytes", spectral_bytes)?;
    dict.set_item("horizontal_bytes", horizontal_bytes)?;
    dict.set_item("total_bytes", total_bytes)?;
    Ok(dict)
}

/// Set or clear the calling thread's scoped Rayon thread count override.
#[pyfunction]
#[pyo3(signature = (n=None))]
fn set_scoped_threads(n: Option<&Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    let target = match n {
        None => None,
        Some(obj) => {
            if obj.is_none() {
                None
            } else if obj.is_instance_of::<PyBool>() {
                return Err(argument_err(
                    "num_threads must be a positive integer or None".to_string(),
                ));
            } else {
                let v: isize = obj.extract()?;
                if v < 1 {
                    return Err(argument_err(format!(
                        "num_threads must be >= 1 or None, got {v}"
                    )));
                }
                Some(v as usize)
            }
        }
    };
    Ok(fullpos_core::set_scoped_threads(target))
}

/// Return the effective Rayon thread count on the calling thread.
#[pyfunction]
fn active_rayon_threads() -> usize {
    fullpos_core::active_rayon_threads()
}

/// Python extension entrypoint for `fullpos._fullpos_rs`.
#[pymodule]
fn _fullpos_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(active_rayon_threads, m)?)?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(cached_memory_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(clear_caches, m)?)?;
    m.add_function(wrap_pyfunction!(set_scoped_threads, m)?)?;
    area::register(m)?;
    circulation::register(m)?;
    conservative_fct::register(m)?;
    cubed_sphere::register(m)?;
    frame::register(m)?;
    gridbox_stats::register(m)?;
    horizontal::register(m)?;
    hybrid_dynamics::register(m)?;
    column_integral::register(m)?;
    constants::register(m)?;
    lam_ezone::register(m)?;
    layout_transpose::register(m)?;
    mass_correction::register(m)?;
    nabla::register(m)?;
    ocean::register(m)?;
    ocean_cgrid::register(m)?;
    #[cfg(feature = "physics")]
    physics::register(m)?;
    planner::register(m)?;
    remap_927::register(m)?;
    runtime_config::register(m)?;
    schmidt::register(m)?;
    sl3d::register(m)?;
    spectral::register(m)?;
    streaming::register(m)?;
    vector::register(m)?;
    vertical::register(m)?;
    vertical_remap::register(m)?;
    vfe::register(m)?;
    weather::register(m)?;
    weights_interop::register(m)?;
    Ok(())
}
