//! PyO3 bindings for all 18 vertical `_vertical_native` functions.
//!
//! Owned by the Phase 2 `vertical` worker. Signatures match `legacy/src/_vertical_native.c`
//! and `src/fullpos/_vertical/*.py` 1:1.

use pyo3::prelude::*;
use pyo3::types::PyBool;

use crate::{error_to_py, extract_truthy};

/// Interpolate scalar fields `(ncol, nlev)` to constant pressure levels with OpenIFS `PPQ`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, levels))]
fn pressure_ppq<'py>(
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, ak, bk, ps, levels);
    let _ = fullpos_vertical::pressure_ppq::<f64>(&[], 0, 0, &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate temperature `(ncol, nlev)` to constant pressure levels with OpenIFS `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, levels))]
fn pressure_ppt<'py>(
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, ak, bk, ps, levels);
    let _ = fullpos_vertical::pressure_ppt::<f64>(&[], 0, 0, &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to constant pressure levels with OpenIFS `PPUV`.
#[pyfunction]
#[pyo3(signature = (u, v, ak, bk, ps, levels))]
fn pressure_ppuv<'py>(
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let _ = (u, v, ak, bk, ps, levels);
    let _ = fullpos_vertical::pressure_ppuv::<f64>(&[], &[], 0, 0, &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate `(T, U, V, Q)` to per-column target pressures with OpenIFS CY49R1 `APACHE`.
///
/// Mirrors `legacy/src/_vertical_native.c`: the 9th positional argument may be either
/// `target_ps` (1D array or `None`) or a `bool` shortcut for `enable_lescale`.
#[pyfunction]
#[pyo3(signature = (t, u, v, q, ak, bk, ps, targets, target_ps=None, enable_lescale=None))]
#[allow(clippy::too_many_arguments)]
fn apache_column_pressure_tuvq<'py>(
    t: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
    target_ps: Option<&Bound<'py, PyAny>>,
    enable_lescale: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
)> {
    let _ = (t, u, v, q, ak, bk, ps, targets);
    let (_effective_target_ps, effective_lescale) = match target_ps {
        Some(obj) if obj.is_instance_of::<PyBool>() && enable_lescale.is_none() => {
            (None, obj.is_truthy()?)
        }
        other => (other, extract_truthy(enable_lescale, false)?),
    };
    let _ = fullpos_vertical::apache_column_pressure_tuvq::<f64>(
        0,
        0,
        0,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        None,
        effective_lescale,
    )
    .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate scalar fields `(ncol, nlev)` to per-column target pressures with OpenIFS `PPQ`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, targets))]
fn column_pressure_ppq<'py>(
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, ak, bk, ps, targets);
    let _ = fullpos_vertical::column_pressure_ppq::<f64>(&[], 0, 0, 0, &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate temperature `(ncol, nlev)` to per-column target pressures with OpenIFS `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, targets))]
fn column_pressure_ppt<'py>(
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, ak, bk, ps, targets);
    let _ = fullpos_vertical::column_pressure_ppt::<f64>(&[], 0, 0, 0, &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to per-column target pressures with OpenIFS `PPUV`.
#[pyfunction]
#[pyo3(signature = (u, v, ak, bk, ps, targets))]
fn column_pressure_ppuv<'py>(
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let _ = (u, v, ak, bk, ps, targets);
    let _ = fullpos_vertical::column_pressure_ppuv::<f64>(&[], &[], 0, 0, 0, &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate scalar fields `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` with `PPQ`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, target_ak, target_bk))]
fn hybrid_pressure_ppq<'py>(
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    target_ak: &Bound<'py, PyAny>,
    target_bk: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, ak, bk, ps, target_ak, target_bk);
    let _ = fullpos_vertical::hybrid_pressure_ppq::<f64>(&[], 0, 0, &[], &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate temperature `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` with `PPT`.
#[pyfunction]
#[pyo3(signature = (values, ak, bk, ps, target_ak, target_bk))]
fn hybrid_pressure_ppt<'py>(
    values: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    target_ak: &Bound<'py, PyAny>,
    target_bk: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (values, ak, bk, ps, target_ak, target_bk);
    let _ = fullpos_vertical::hybrid_pressure_ppt::<f64>(&[], 0, 0, &[], &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Interpolate `(u, v)` winds `(ncol, nlev)` to target hybrid levels `(target_ak, target_bk)` with `PPUV`.
#[pyfunction]
#[pyo3(signature = (u, v, ak, bk, ps, target_ak, target_bk))]
fn hybrid_pressure_ppuv<'py>(
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    target_ak: &Bound<'py, PyAny>,
    target_bk: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let _ = (u, v, ak, bk, ps, target_ak, target_bk);
    let _ = fullpos_vertical::hybrid_pressure_ppuv::<f64>(&[], &[], 0, 0, &[], &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Compute eta / fractional model-level target pressures with OpenIFS `PPLETA`/`GPHPRE`.
#[pyfunction]
#[pyo3(signature = (ak, bk, ps, levels))]
fn eta_pressures<'py>(
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (ak, bk, ps, levels);
    let _ = fullpos_vertical::eta_pressures(&[], &[], &[], &[]).map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Compute potential-temperature target pressures with OpenIFS `GPTET`/`PPLTETA`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, levels))]
fn theta_pressures<'py>(
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (temperature, ak, bk, ps, levels);
    let _ = fullpos_vertical::theta_pressures(&[], 0, 0, &[], &[], &[], &[]).map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Compute isothermal target pressures with OpenIFS CY49R1 `PPLTW`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, ak, bk, ps, levels))]
fn temperature_pressures<'py>(
    temperature: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (temperature, ak, bk, ps, levels);
    let _ = fullpos_vertical::temperature_pressures(&[], 0, 0, &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Compute height-above-orography target pressures with OpenIFS `GPHPRE`/`GPGEO`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, orography_geopotential, levels))]
fn height_above_orography_pressures<'py>(
    temperature: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (
        temperature,
        specific_humidity,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
    );
    let _ = fullpos_vertical::height_above_orography_pressures(
        &[],
        None,
        0,
        0,
        &[],
        &[],
        &[],
        &[],
        &[],
    )
    .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Compute height-above-mean-sea-level target pressures with OpenIFS `GPHPRE`/`GPGEO`/`FPPS`.
#[pyfunction]
#[pyo3(signature = (temperature, specific_humidity, ak, bk, ps, orography_geopotential, levels))]
fn height_above_sea_pressures<'py>(
    temperature: &Bound<'py, PyAny>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    orography_geopotential: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (
        temperature,
        specific_humidity,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
    );
    let _ = fullpos_vertical::height_above_sea_pressures(
        &[],
        None,
        0,
        0,
        &[],
        &[],
        &[],
        &[],
        &[],
    )
    .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Compute potential-vorticity target pressures with OpenIFS `PPLTP`.
#[pyfunction]
#[pyo3(signature = (pv, ak, bk, ps, coriolis, levels))]
fn potential_vorticity_pressures<'py>(
    pv: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    coriolis: &Bound<'py, PyAny>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let _ = (pv, ak, bk, ps, coriolis, levels);
    let _ = fullpos_vertical::potential_vorticity_pressures(&[], 0, 0, &[], &[], &[], &[], &[])
        .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Compute moist-air `kappa = R / Cp` from specific humidity with OpenIFS CY49R1 `GPRCP`.
#[pyfunction]
#[pyo3(signature = (q))]
fn gprcp_kappa<'py>(q: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let _ = q;
    let _ = fullpos_vertical::gprcp_kappa::<f64>(&[], 0, 0).map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Diagnose model-level Ertel potential vorticity and potential temperature with OpenIFS CY49R1 `GPPVO`.
#[pyfunction]
#[pyo3(signature = (u, v, temperature, vort, tm, tl, spm, spl, kappa, ak, bk, ps, coriolis))]
#[allow(clippy::too_many_arguments)]
fn diagnose_potential_vorticity<'py>(
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    vort: &Bound<'py, PyAny>,
    tm: &Bound<'py, PyAny>,
    tl: &Bound<'py, PyAny>,
    spm: &Bound<'py, PyAny>,
    spl: &Bound<'py, PyAny>,
    kappa: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    coriolis: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let _ = (
        u,
        v,
        temperature,
        vort,
        tm,
        tl,
        spm,
        spl,
        kappa,
        ak,
        bk,
        ps,
        coriolis,
    );
    let _ = fullpos_vertical::diagnose_potential_vorticity::<f64>(
        0,
        0,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
    )
    .map_err(error_to_py)?;
    unreachable!("Phase 1 stub always returns NotImplemented")
}

/// Register all 18 vertical `_vertical_native` functions onto `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pressure_ppq, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_ppt, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_ppuv, m)?)?;
    m.add_function(wrap_pyfunction!(apache_column_pressure_tuvq, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppq, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppt, m)?)?;
    m.add_function(wrap_pyfunction!(column_pressure_ppuv, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_pressure_ppq, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_pressure_ppt, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_pressure_ppuv, m)?)?;
    m.add_function(wrap_pyfunction!(eta_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(theta_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(temperature_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(height_above_orography_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(height_above_sea_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(potential_vorticity_pressures, m)?)?;
    m.add_function(wrap_pyfunction!(gprcp_kappa, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_potential_vorticity, m)?)?;
    Ok(())
}
