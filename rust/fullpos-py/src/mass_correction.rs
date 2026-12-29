//! PyO3 bindings for global spherical Poisson inversion, horizontal spectral flux divergence,
//! and OpenIFS CY49R1 `GPMASSCOR` surface-pressure mass conservation.

use std::collections::HashSet;

use fullpos_core::{FullposError, GaussianGridSpec};
use fullpos_spectral::{
    gpmasscor_surface_pressure_f32, gpmasscor_surface_pressure_f64, solve_spherical_poisson_f32,
    solve_spherical_poisson_f64, spectral_flux_divergence_f32, spectral_flux_divergence_f64,
    GpmasscorMode, GpmasscorResult, MassCorrectionConstants as RustMassCorrectionConstants,
    SphericalPoissonResult,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

use crate::ffi::{
    borrow_1d, borrow_1d_or_2d, dispatch_f32_f64, extract_grid_spec, extract_mapping_items,
    extract_opt_f64, into_pyarray1, into_pyarray_1d_or_2d, is_f32_ndarray, parse_nonneg_usize,
    type_name_str, unknown_key_err, value_err, Buf1Or2D, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

const MC_FIELDS: [&str; 5] = ["earth_radius_m", "g", "r_dry", "rcmslp0", "rtsur_k"];

fn mc_pairs(c: &RustMassCorrectionConstants) -> [(&'static str, f64); 5] {
    [
        ("earth_radius_m", c.earth_radius_m),
        ("g", c.g),
        ("r_dry", c.r_dry),
        ("rcmslp0", c.rcmslp0),
        ("rtsur_k", c.rtsur_k),
    ]
}

fn parse_mc_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustMassCorrectionConstants> {
    let items = extract_mapping_items(py, mapping, "MassCorrectionConstants")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(5);
    let mut out = RustMassCorrectionConstants::default();
    for (k, v) in items {
        let slot: (&'static str, &mut f64) = match k.as_str() {
            "earth_radius_m" => ("earth_radius_m", &mut out.earth_radius_m),
            "g" => ("g", &mut out.g),
            "r_dry" => ("r_dry", &mut out.r_dry),
            "rcmslp0" => ("rcmslp0", &mut out.rcmslp0),
            "rtsur_k" => ("rtsur_k", &mut out.rtsur_k),
            _ => return Err(unknown_key_err("MassCorrectionConstants", &k, &MC_FIELDS)),
        };
        if !seen.insert(slot.0) {
            return Err(PyValueError::new_err(format!(
                "duplicate MassCorrectionConstants field {k:?}"
            )));
        }
        if let Some(val) = extract_opt_f64(Some(&v), slot.0)? {
            *slot.1 = val;
        }
    }
    out.validate().map_err(error_to_py)?;
    Ok(out)
}

pub(crate) fn extract_mc_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<RustMassCorrectionConstants> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(RustMassCorrectionConstants::default());
    };
    if let Ok(mc) = val.extract::<PyRef<'_, MassCorrectionConstants>>() {
        return Ok(mc.inner);
    }
    parse_mc_mapping(py, val)
}

fn parse_gpmasscor_mode(obj: &Bound<'_, PyAny>) -> PyResult<GpmasscorMode> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "mode must be 'proportional'/'weighted' or 0/1, got bool",
        ));
    }
    if let Ok(code) = obj.extract::<isize>() {
        return match code {
            0 => Ok(GpmasscorMode::Proportional),
            1 => Ok(GpmasscorMode::Weighted),
            _ => Err(PyValueError::new_err(format!(
                "unknown gpmasscor mode code {code}; expected 0 or 1"
            ))),
        };
    }
    if let Ok(s) = obj.extract::<&str>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "proportional" | "0" | "kgpmascor0" => Ok(GpmasscorMode::Proportional),
            "weighted" | "1" | "kgpmascor1" => Ok(GpmasscorMode::Weighted),
            other => Err(PyValueError::new_err(format!(
                "unknown gpmasscor mode {other:?}; expected 'proportional' or 'weighted'"
            ))),
        };
    }
    Err(PyTypeError::new_err(format!(
        "mode must be str or int, got {}",
        type_name_str(obj)
    )))
}

fn extract_targets_f64(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Some(v) = crate::ffi::extract_scalar_f64_checked(obj, name)? {
        return Ok(vec![v]);
    }
    let buf = borrow_1d::<f64>(py, obj, name, "float64")?;
    Ok(buf.as_slice().to_vec())
}

fn extract_1d_or_2d_checked<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_ndim: usize,
    expected_nfld: usize,
    expected_npoints: usize,
) -> PyResult<Buf1Or2D<'py, T>> {
    let (is_2d, d0, d1, buf) = borrow_1d_or_2d::<T>(py, obj, name, T::DTYPE_NAME)?;
    let (ndim, nfld, cols) = if is_2d { (2, d0, d1) } else { (1, 1, d0) };
    if ndim != expected_ndim || nfld != expected_nfld || cols != expected_npoints {
        return Err(value_err(format!(
            "{name} shape ({}, {}) does not match expected ({expected_nfld}, {expected_npoints})",
            if is_2d { d0 } else { 1 },
            cols
        )));
    }
    Ok(buf)
}

fn resolve_grid_and_trunc(
    py: Python<'_>,
    pl: &Bound<'_, PyAny>,
    ntrunc: i64,
) -> PyResult<(GaussianGridSpec, usize)> {
    let spec = extract_grid_spec(py, pl, "pl")?;
    let trunc = parse_nonneg_usize(ntrunc, "ntrunc")?;
    Ok((spec, trunc))
}

/// Immutable, validated physical constants for spherical Poisson, flux divergence, and `GPMASSCOR`.
#[pyclass(
    name = "MassCorrectionConstants",
    frozen,
    module = "fullpos._fullpos_rs"
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MassCorrectionConstants {
    pub(crate) inner: RustMassCorrectionConstants,
}

#[pymethods]
impl MassCorrectionConstants {
    #[new]
    #[pyo3(signature = (*, earth_radius_m=None, g=None, r_dry=None, rcmslp0=None, rtsur_k=None))]
    fn new(
        earth_radius_m: Option<&Bound<'_, PyAny>>,
        g: Option<&Bound<'_, PyAny>>,
        r_dry: Option<&Bound<'_, PyAny>>,
        rcmslp0: Option<&Bound<'_, PyAny>>,
        rtsur_k: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = RustMassCorrectionConstants::default();
        if let Some(v) = extract_opt_f64(earth_radius_m, "earth_radius_m")? {
            inner.earth_radius_m = v;
        }
        if let Some(v) = extract_opt_f64(g, "g")? {
            inner.g = v;
        }
        if let Some(v) = extract_opt_f64(r_dry, "r_dry")? {
            inner.r_dry = v;
        }
        if let Some(v) = extract_opt_f64(rcmslp0, "rcmslp0")? {
            inner.rcmslp0 = v;
        }
        if let Some(v) = extract_opt_f64(rtsur_k, "rtsur_k")? {
            inner.rtsur_k = v;
        }
        inner.validate().map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let inner = parse_mc_mapping(cls.py(), mapping)?;
        Ok(Self { inner })
    }

    #[getter]
    fn earth_radius_m(&self) -> f64 {
        self.inner.earth_radius_m
    }

    #[getter]
    fn g(&self) -> f64 {
        self.inner.g
    }

    #[getter]
    fn r_dry(&self) -> f64 {
        self.inner.r_dry
    }

    #[getter]
    fn rcmslp0(&self) -> f64 {
        self.inner.rcmslp0
    }

    #[getter]
    fn rtsur_k(&self) -> f64 {
        self.inner.rtsur_k
    }

    #[getter]
    fn is_default(&self) -> bool {
        self.inner == RustMassCorrectionConstants::default()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, val) in mc_pairs(&self.inner) {
            d.set_item(name, val)?;
        }
        Ok(d)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustMassCorrectionConstants::default();
        let d = PyDict::new(py);
        for ((name, val), (_, def_val)) in mc_pairs(&self.inner).into_iter().zip(mc_pairs(&def)) {
            if val != def_val {
                d.set_item(name, val)?;
            }
        }
        Ok(d)
    }

    #[pyo3(signature = (*, earth_radius_m=None, g=None, r_dry=None, rcmslp0=None, rtsur_k=None))]
    fn replace(
        &self,
        earth_radius_m: Option<&Bound<'_, PyAny>>,
        g: Option<&Bound<'_, PyAny>>,
        r_dry: Option<&Bound<'_, PyAny>>,
        rcmslp0: Option<&Bound<'_, PyAny>>,
        rtsur_k: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = self.inner;
        if let Some(v) = extract_opt_f64(earth_radius_m, "earth_radius_m")? {
            inner.earth_radius_m = v;
        }
        if let Some(v) = extract_opt_f64(g, "g")? {
            inner.g = v;
        }
        if let Some(v) = extract_opt_f64(r_dry, "r_dry")? {
            inner.r_dry = v;
        }
        if let Some(v) = extract_opt_f64(rcmslp0, "rcmslp0")? {
            inner.rcmslp0 = v;
        }
        if let Some(v) = extract_opt_f64(rtsur_k, "rtsur_k")? {
            inner.rtsur_k = v;
        }
        inner.validate().map_err(error_to_py)?;
        Ok(Self { inner })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, Self>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        if self.is_default() {
            return "MassCorrectionConstants()".to_string();
        }
        let def = RustMassCorrectionConstants::default();
        let parts: Vec<String> = mc_pairs(&self.inner)
            .into_iter()
            .zip(mc_pairs(&def))
            .filter_map(|((n, v), (_, dv))| (v != dv).then(|| format!("{n}={v:?}")))
            .collect();
        format!("MassCorrectionConstants({})", parts.join(", "))
    }
}

trait MassCorrectionDispatch: FfiFloat {
    fn solve_poisson(
        rhs: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        include_chi: bool,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<SphericalPoissonResult<Self>>;

    fn flux_div(
        flux_u: &[Self],
        flux_v: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<Vec<Self>>;

    #[allow(clippy::too_many_arguments)]
    fn gpmasscor(
        lnsp: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        orog: Option<&[Self]>,
        mass_target: &[f64],
        mass_current: Option<&[f64]>,
        mode: GpmasscorMode,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<GpmasscorResult<Self>>;
}

impl MassCorrectionDispatch for f32 {
    fn solve_poisson(
        rhs: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        include_chi: bool,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<SphericalPoissonResult<Self>> {
        solve_spherical_poisson_f32(rhs, nfld, spec, trunc, include_chi, mc)
    }

    fn flux_div(
        flux_u: &[Self],
        flux_v: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<Vec<Self>> {
        spectral_flux_divergence_f32(flux_u, flux_v, nfld, spec, trunc, mc)
    }

    fn gpmasscor(
        lnsp: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        orog: Option<&[Self]>,
        mass_target: &[f64],
        mass_current: Option<&[f64]>,
        mode: GpmasscorMode,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<GpmasscorResult<Self>> {
        gpmasscor_surface_pressure_f32(
            lnsp,
            nfld,
            spec,
            trunc,
            orog,
            mass_target,
            mass_current,
            mode,
            mc,
        )
    }
}

impl MassCorrectionDispatch for f64 {
    fn solve_poisson(
        rhs: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        include_chi: bool,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<SphericalPoissonResult<Self>> {
        solve_spherical_poisson_f64(rhs, nfld, spec, trunc, include_chi, mc)
    }

    fn flux_div(
        flux_u: &[Self],
        flux_v: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<Vec<Self>> {
        spectral_flux_divergence_f64(flux_u, flux_v, nfld, spec, trunc, mc)
    }

    fn gpmasscor(
        lnsp: &[Self],
        nfld: usize,
        spec: GaussianGridSpec,
        trunc: usize,
        orog: Option<&[Self]>,
        mass_target: &[f64],
        mass_current: Option<&[f64]>,
        mode: GpmasscorMode,
        mc: &RustMassCorrectionConstants,
    ) -> fullpos_core::Result<GpmasscorResult<Self>> {
        gpmasscor_surface_pressure_f64(
            lnsp,
            nfld,
            spec,
            trunc,
            orog,
            mass_target,
            mass_current,
            mode,
            mc,
        )
    }
}

fn run_poisson_typed<'py, T: MassCorrectionDispatch>(
    py: Python<'py>,
    rhs: &Bound<'py, PyAny>,
    spec: GaussianGridSpec,
    trunc: usize,
    include_chi: bool,
    mc: &RustMassCorrectionConstants,
) -> PyResult<Bound<'py, PyDict>> {
    let (is_2d, d0, d1, rhs_b) = borrow_1d_or_2d::<T>(py, rhs, "rhs", T::DTYPE_NAME)?;
    let (ndim, nfld, cols) = if is_2d { (2, d0, d1) } else { (1, 1, d0) };
    if cols != spec.npoints {
        return Err(error_to_py(FullposError::dim_mismatch(
            format!("{} rhs points", spec.npoints),
            format!("{cols} rhs points"),
        )));
    }
    let rhs_s = rhs_b.as_slice();
    let res = detach_scoped(py, || {
        T::solve_poisson(rhs_s, nfld, spec, trunc, include_chi, mc)
    })
    .map_err(error_to_py)?;
    let dict = PyDict::new(py);
    dict.set_item(
        "grad_chi_u",
        into_pyarray_1d_or_2d(py, res.grad_chi_u, ndim, nfld, res.npoints)?,
    )?;
    dict.set_item(
        "grad_chi_v",
        into_pyarray_1d_or_2d(py, res.grad_chi_v, ndim, nfld, res.npoints)?,
    )?;
    if let Some(chi) = res.chi {
        dict.set_item(
            "chi",
            into_pyarray_1d_or_2d(py, chi, ndim, nfld, res.npoints)?,
        )?;
    }
    dict.set_item("global_mean_rhs", into_pyarray1(py, res.global_mean_rhs))?;
    Ok(dict)
}

/// Solve global spherical Poisson equation `\nabla^2 \chi = rhs'` on a Gaussian grid.
#[pyfunction]
#[pyo3(signature = (rhs, pl, ntrunc, *, include_chi=true, constants=None))]
fn solve_spherical_poisson<'py>(
    py: Python<'py>,
    rhs: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    ntrunc: i64,
    include_chi: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (spec, trunc) = resolve_grid_and_trunc(py, pl, ntrunc)?;
    let mc = extract_mc_constants(py, constants)?;
    let use_f32 = is_f32_ndarray(py, rhs);
    dispatch_f32_f64!(
        use_f32,
        run_poisson_typed,
        (py, rhs, spec, trunc, include_chi, &mc)
    )
}

fn run_flux_div_typed<'py, T: MassCorrectionDispatch>(
    py: Python<'py>,
    flux_u: &Bound<'py, PyAny>,
    flux_v: &Bound<'py, PyAny>,
    spec: GaussianGridSpec,
    trunc: usize,
    mc: &RustMassCorrectionConstants,
) -> PyResult<Bound<'py, PyAny>> {
    let (is_2d, d0, d1, fu_b) = borrow_1d_or_2d::<T>(py, flux_u, "flux_u", T::DTYPE_NAME)?;
    let (ndim, nfld, cols) = if is_2d { (2, d0, d1) } else { (1, 1, d0) };
    if cols != spec.npoints {
        return Err(error_to_py(FullposError::dim_mismatch(
            format!("{} flux_u points", spec.npoints),
            format!("{cols} flux_u points"),
        )));
    }
    let fv_b = extract_1d_or_2d_checked::<T>(py, flux_v, "flux_v", ndim, nfld, cols)?;
    let (fu_s, fv_s) = (fu_b.as_slice(), fv_b.as_slice());
    let div = detach_scoped(py, || T::flux_div(fu_s, fv_s, nfld, spec, trunc, mc))
        .map_err(error_to_py)?;
    into_pyarray_1d_or_2d(py, div, ndim, nfld, cols)
}

/// Compute horizontal spherical flux divergence `\nabla \cdot (flux_u, flux_v)` on a Gaussian grid.
#[pyfunction]
#[pyo3(signature = (flux_u, flux_v, pl, ntrunc, *, constants=None))]
fn spectral_flux_divergence<'py>(
    py: Python<'py>,
    flux_u: &Bound<'py, PyAny>,
    flux_v: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    ntrunc: i64,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (spec, trunc) = resolve_grid_and_trunc(py, pl, ntrunc)?;
    let mc = extract_mc_constants(py, constants)?;
    let use_f32 = is_f32_ndarray(py, flux_u) && is_f32_ndarray(py, flux_v);
    dispatch_f32_f64!(
        use_f32,
        run_flux_div_typed,
        (py, flux_u, flux_v, spec, trunc, &mc)
    )
}

#[allow(clippy::too_many_arguments)]
fn run_gpmasscor_typed<'py, T: MassCorrectionDispatch>(
    py: Python<'py>,
    lnsp: &Bound<'py, PyAny>,
    spec: GaussianGridSpec,
    trunc: usize,
    orog: Option<&Bound<'py, PyAny>>,
    mass_target: &[f64],
    mass_current: Option<&[f64]>,
    mode: GpmasscorMode,
    mc: &RustMassCorrectionConstants,
) -> PyResult<Bound<'py, PyDict>> {
    let (is_2d, d0, d1, lnsp_b) = borrow_1d_or_2d::<T>(py, lnsp, "lnsp", T::DTYPE_NAME)?;
    let (ndim, nfld, cols) = if is_2d { (2, d0, d1) } else { (1, 1, d0) };
    if cols != spec.npoints {
        return Err(error_to_py(FullposError::dim_mismatch(
            format!("{} lnsp points", spec.npoints),
            format!("{cols} lnsp points"),
        )));
    }
    let orog_b = match orog.filter(|v| !v.is_none()) {
        Some(o) => {
            let (o_is_2d, od0, od1, buf) = borrow_1d_or_2d::<T>(py, o, "orog", T::DTYPE_NAME)?;
            let valid = if !o_is_2d {
                od0 == cols
            } else {
                od0 == nfld && od1 == cols
            };
            if !valid {
                return Err(value_err(format!(
                    "orog shape ({}, {}) does not match ({nfld}, {cols}) or ({cols},)",
                    if o_is_2d { od0 } else { 1 },
                    if o_is_2d { od1 } else { od0 }
                )));
            }
            Some(buf)
        }
        None => None,
    };

    let lnsp_s = lnsp_b.as_slice();
    let orog_s = orog_b.as_ref().map(|b| b.as_slice());
    let res = detach_scoped(py, || {
        T::gpmasscor(
            lnsp_s,
            nfld,
            spec,
            trunc,
            orog_s,
            mass_target,
            mass_current,
            mode,
            mc,
        )
    })
    .map_err(error_to_py)?;

    let dict = PyDict::new(py);
    for (name, vec) in [
        ("lnsp_corrected", res.lnsp_corrected),
        ("ps_corrected", res.ps_corrected),
        ("delta_ps", res.delta_ps),
    ] {
        dict.set_item(name, into_pyarray_1d_or_2d(py, vec, ndim, nfld, cols)?)?;
    }
    if let Some(w) = res.weights {
        dict.set_item("weights", into_pyarray_1d_or_2d(py, w, ndim, nfld, cols)?)?;
    }
    for (name, vec) in [
        ("mass_current", res.mass_current),
        ("mass_target", res.mass_target),
        ("dm", res.dm),
        ("dm_ratio_pct", res.dm_ratio_pct),
        ("max_diff_pct", res.max_diff_pct),
        ("rms_diff_pct", res.rms_diff_pct),
    ] {
        dict.set_item(name, into_pyarray1(py, vec))?;
    }
    Ok(dict)
}

/// Apply CY49R1 `GPMASSCOR` global surface-pressure mass conservation on a Gaussian grid.
#[pyfunction]
#[pyo3(signature = (lnsp, pl, ntrunc, mass_target, *, orog=None, mass_current=None, mode=None, constants=None))]
#[allow(clippy::too_many_arguments)]
fn gpmasscor_surface_pressure<'py>(
    py: Python<'py>,
    lnsp: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    ntrunc: i64,
    mass_target: &Bound<'py, PyAny>,
    orog: Option<&Bound<'py, PyAny>>,
    mass_current: Option<&Bound<'py, PyAny>>,
    mode: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (spec, trunc) = resolve_grid_and_trunc(py, pl, ntrunc)?;
    let mc = extract_mc_constants(py, constants)?;
    let mode_parsed = match mode.filter(|v| !v.is_none()) {
        Some(m) => parse_gpmasscor_mode(m)?,
        None => GpmasscorMode::Weighted,
    };
    let target_vec = extract_targets_f64(py, mass_target, "mass_target")?;
    let current_vec = match mass_current.filter(|v| !v.is_none()) {
        Some(mc) => Some(extract_targets_f64(py, mc, "mass_current")?),
        None => None,
    };
    let use_f32 = is_f32_ndarray(py, lnsp)
        && orog
            .filter(|v| !v.is_none())
            .is_none_or(|v| is_f32_ndarray(py, v));
    dispatch_f32_f64!(
        use_f32,
        run_gpmasscor_typed,
        (
            py,
            lnsp,
            spec,
            trunc,
            orog,
            &target_vec,
            current_vec.as_deref(),
            mode_parsed,
            &mc
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MassCorrectionConstants>()?;
    m.add_function(wrap_pyfunction!(solve_spherical_poisson, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_flux_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(gpmasscor_surface_pressure, m)?)?;
    Ok(())
}
