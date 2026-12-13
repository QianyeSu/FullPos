//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY49R1 atmospheric physics (`fullpos-physics`).

use fullpos_physics::execution::capabilities;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Return capability metadata for the `fullpos-physics` Rust backend.
#[pyfunction]
fn physics_capabilities(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let caps = capabilities();
    let dict = PyDict::new(py);
    dict.set_item("crate", caps.crate_name)?;
    dict.set_item("openifs_cycle", caps.openifs_cycle)?;
    dict.set_item("enabled", caps.enabled)?;
    dict.set_item("precisions", caps.precisions.to_vec())?;
    dict.set_item("modules", caps.modules.to_vec())?;
    Ok(dict)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(physics_capabilities, m)?)?;
    Ok(())
}
