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
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyType};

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

struct ErrorClasses {
    value: Py<PyType>,
    grid: Py<PyType>,
    dimension: Py<PyType>,
    numerical: Py<PyType>,
    not_implemented: Py<PyType>,
}

static ERROR_CLASSES: PyOnceLock<ErrorClasses> = PyOnceLock::new();

fn load_error_classes(py: Python<'_>) -> PyResult<ErrorClasses> {
    let errors_mod = py.import("fullpos.errors")?;
    let get_type = |name: &str| -> PyResult<Py<PyType>> {
        let obj = errors_mod.getattr(name)?;
        Ok(obj.cast_into::<PyType>()?.unbind())
    };
    Ok(ErrorClasses {
        value: get_type("FullposValueError")?,
        grid: get_type("FullposGridError")?,
        dimension: get_type("FullposDimensionError")?,
        numerical: get_type("FullposNumericalError")?,
        not_implemented: get_type("FullposNotImplementedError")?,
    })
}

/// Convert a [`FullposError`] into the appropriate Python exception type.
pub(crate) fn error_to_py(err: FullposError) -> PyErr {
    Python::attach(|py| {
        if let Ok(classes) = ERROR_CLASSES.get_or_try_init(py, || load_error_classes(py)) {
            return match err {
                FullposError::InvalidArgument(msg) => {
                    PyErr::from_type(classes.value.bind(py).clone(), (msg,))
                }
                FullposError::InvalidGrid(msg) => {
                    PyErr::from_type(classes.grid.bind(py).clone(), (msg,))
                }
                FullposError::DimensionMismatch { expected, actual } => PyErr::from_type(
                    classes.dimension.bind(py).clone(),
                    (format!(
                        "dimension mismatch: expected {expected}, got {actual}"
                    ),),
                ),
                FullposError::NumericalError(msg) => {
                    PyErr::from_type(classes.numerical.bind(py).clone(), (msg,))
                }
                FullposError::NotImplemented { component, detail } => PyErr::from_type(
                    classes.not_implemented.bind(py).clone(),
                    (format!("{component} is not yet implemented ({detail})"),),
                ),
            };
        }
        match err {
            FullposError::InvalidArgument(msg) | FullposError::InvalidGrid(msg) => {
                PyValueError::new_err(msg)
            }
            FullposError::DimensionMismatch { expected, actual } => PyValueError::new_err(format!(
                "dimension mismatch: expected {expected}, got {actual}"
            )),
            FullposError::NumericalError(msg) => PyRuntimeError::new_err(msg),
            FullposError::NotImplemented { component, detail } => PyNotImplementedError::new_err(
                format!("{component} is not yet implemented ({detail})"),
            ),
        }
    })
}

/// Extract Python truthiness (matching CPython's `PyArg_ParseTuple` `"p"` format,
/// accepting both `bool` and `int` values such as `0`/`1`).
pub(crate) fn extract_truthy(obj: Option<&Bound<'_, PyAny>>, default: bool) -> PyResult<bool> {
    match obj {
        Some(value) => value.is_truthy(),
        None => Ok(default),
    }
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
    let horizontal_bytes = fullpos_horizontal::cached_bytes();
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
                return Err(PyValueError::new_err(
                    "num_threads must be a positive integer or None",
                ));
            } else {
                let v: isize = obj.extract()?;
                if v < 1 {
                    return Err(PyValueError::new_err(format!(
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
