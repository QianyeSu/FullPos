//! PyO3 bindings for OpenIFS CY49R1 hybrid-level column dynamics (`GPHPRE`,
//! `GPGRXYB`, `GPGRGEO`, `GPGRP`, `GPCTY`, `GPPWC`, `GPTCO3`) and bounded-memory
//! `StreamingColumnTracerAccumulator`.

use std::collections::HashSet;

use fullpos_core::streaming::StreamingAccumulator;
use fullpos_core::ThermodynamicConstants;
use fullpos_vertical::{
    diagnose_geopotential_gradient_batch, diagnose_pressure_gradient_force_batch,
    gpcty_batch_with_constants, gpgrgeo_batch_with_constants, gpgrp_batch_with_constants,
    gpgrxyb_batch_with_constants, gphpre_extended_with_constants,
    gppwc_hybrid_batch_with_constants, gppwc_presh_batch_with_constants,
    gptco3_delp_batch_with_constants, gptco3_hybrid_batch_with_constants,
    HybridDynamicsConstants as RustHybridDynamicsConstants,
    StreamingColumnTracerAccumulator as RsStreamingColumnTracerAccumulator,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d, borrow_float_2d_c, borrow_float_2d_c_checked, borrow_opt_float_2d_c_checked,
    dispatch_f32_f64, extract_mapping_items, extract_opt_f64, into_c_pyarray2, into_pyarray1,
    into_pyarray_float_1d, into_pyarray_float_2d, is_f32_ndarray, mem_est_to_pydict, type_name_str,
    unknown_key_err, value_err, Buf1D, FfiFloat, FloatBuf1D, FloatSlice, OwnedFloatVec,
};
use crate::{detach_scoped, error_to_py};

const HD_FIELDS: [&str; 2] = ["top_pressure_pa", "ndlnpr"];

fn extract_ndlnpr(obj: &Bound<'_, PyAny>) -> PyResult<u8> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "ndlnpr must be an integer (0, 1, or 2), got bool",
        ));
    }
    let v: i64 = obj.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "ndlnpr must be an integer (0, 1, or 2), got {}",
            type_name_str(obj)
        ))
    })?;
    u8::try_from(v)
        .map_err(|_| PyValueError::new_err(format!("ndlnpr must be 0, 1, or 2, got {v}")))
}

fn parse_hd_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustHybridDynamicsConstants> {
    let items = extract_mapping_items(py, mapping, "HybridDynamicsConstants")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(2);
    let mut out = RustHybridDynamicsConstants::default();
    for (k, v) in items {
        match k.as_str() {
            "top_pressure_pa" => {
                if !seen.insert("top_pressure_pa") {
                    return Err(PyValueError::new_err(format!(
                        "duplicate HybridDynamicsConstants field {k:?}"
                    )));
                }
                out.top_pressure_pa = extract_opt_f64(Some(&v), "top_pressure_pa")?;
            }
            "ndlnpr" => {
                if !seen.insert("ndlnpr") {
                    return Err(PyValueError::new_err(format!(
                        "duplicate HybridDynamicsConstants field {k:?}"
                    )));
                }
                out.ndlnpr = if v.is_none() { 0 } else { extract_ndlnpr(&v)? };
            }
            _ => return Err(unknown_key_err("HybridDynamicsConstants", &k, &HD_FIELDS)),
        }
    }
    out.validate().map_err(error_to_py)?;
    Ok(out)
}

pub(crate) fn extract_hd_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<RustHybridDynamicsConstants> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(RustHybridDynamicsConstants::default());
    };
    if let Ok(hd) = val.extract::<PyRef<'_, HybridDynamicsConstants>>() {
        return Ok(hd.inner);
    }
    parse_hd_mapping(py, val)
}

fn resolve_thermo(
    py: Python<'_>,
    constants: Option<&Bound<'_, PyAny>>,
) -> PyResult<ThermodynamicConstants> {
    Ok(extract_constants(py, constants)?.unwrap_or_default())
}

#[inline]
fn all_inputs_f32(
    py: Python<'_>,
    req: &[&Bound<'_, PyAny>],
    opt: &[Option<&Bound<'_, PyAny>>],
) -> bool {
    req.iter().all(|o| is_f32_ndarray(py, o))
        && opt.iter().all(|o| o.is_none_or(|v| is_f32_ndarray(py, v)))
}

#[inline]
fn borrow_col_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    ncol: usize,
    use_f32: bool,
) -> PyResult<FloatBuf1D<'py>> {
    let b = crate::ffi::borrow_float_1d(py, obj, name, use_f32)?;
    let actual_len = match b.as_slice() {
        FloatSlice::F32(s) => s.len(),
        FloatSlice::F64(s) => s.len(),
    };
    if actual_len != ncol {
        return Err(value_err(format!(
            "{name} length {actual_len} does not match ncol={ncol}"
        )));
    }
    Ok(b)
}

#[inline]
fn borrow_opt_col_1d<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    ncol: usize,
    use_f32: bool,
) -> PyResult<Option<FloatBuf1D<'py>>> {
    match obj.filter(|v| !v.is_none()) {
        Some(v) => Ok(Some(borrow_col_1d(py, v, name, ncol, use_f32)?)),
        None => Ok(None),
    }
}

#[inline]
fn extract_hybrid_coords<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
) -> PyResult<(
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    Buf1D<'py, f64>,
    usize,
    usize,
)> {
    let ak_b = borrow_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = borrow_1d::<f64>(py, bk, "bk", "float64")?;
    let ps_b = borrow_1d::<f64>(py, ps, "ps", "float64")?;
    let nlev_h = ak_b.len();
    if nlev_h < 2 || bk_b.len() != nlev_h {
        return Err(value_err(format!(
            "ak (len={}) and bk (len={}) must share length nlev + 1 >= 2",
            ak_b.len(),
            bk_b.len()
        )));
    }
    let ncol = ps_b.len();
    if ncol == 0 {
        return Err(value_err("ps must have at least 1 column".to_string()));
    }
    Ok((ak_b, bk_b, ps_b, ncol, nlev_h - 1))
}

fn dict_2d_entries<'py>(
    py: Python<'py>,
    entries: Vec<(&str, OwnedFloatVec, usize, usize)>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, vec, rows, cols) in entries {
        dict.set_item(name, into_pyarray_float_2d(py, vec, rows, cols)?)?;
    }
    Ok(dict)
}

fn as_slice_t<'a, T: FfiFloat>(s: FloatSlice<'a>) -> &'a [T] {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: `T` is `f32` and all inputs were borrowed as `f32`.
        unsafe { std::mem::transmute::<&[f32], &[T]>(s.as_f32()) }
    } else {
        // SAFETY: `T` is `f64` and all inputs were borrowed as `f64`.
        unsafe { std::mem::transmute::<&[f64], &[T]>(s.as_f64()) }
    }
}

fn wrap_vec_t<T: FfiFloat>(v: Vec<T>) -> OwnedFloatVec {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: `T` is `f32`.
        let vf32 = unsafe {
            let mut md = std::mem::ManuallyDrop::new(v);
            Vec::from_raw_parts(md.as_mut_ptr() as *mut f32, md.len(), md.capacity())
        };
        OwnedFloatVec::F32(vf32)
    } else {
        // SAFETY: `T` is `f64`.
        let vf64 = unsafe {
            let mut md = std::mem::ManuallyDrop::new(v);
            Vec::from_raw_parts(md.as_mut_ptr() as *mut f64, md.len(), md.capacity())
        };
        OwnedFloatVec::F64(vf64)
    }
}

/// Immutable, validated CY49R1 hybrid-coordinate discretization configuration (`YDCVER` / `TOPPRES`).
#[pyclass(
    name = "HybridDynamicsConstants",
    frozen,
    module = "fullpos._fullpos_rs"
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HybridDynamicsConstants {
    pub(crate) inner: RustHybridDynamicsConstants,
}

#[pymethods]
impl HybridDynamicsConstants {
    #[new]
    #[pyo3(signature = (*, top_pressure_pa=None, ndlnpr=None))]
    fn new(
        top_pressure_pa: Option<&Bound<'_, PyAny>>,
        ndlnpr: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let p_top = extract_opt_f64(top_pressure_pa, "top_pressure_pa")?;
        let ndl = match ndlnpr.filter(|v| !v.is_none()) {
            Some(v) => extract_ndlnpr(v)?,
            None => 0,
        };
        let inner = RustHybridDynamicsConstants {
            top_pressure_pa: p_top,
            ndlnpr: ndl,
        };
        inner.validate().map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let inner = parse_hd_mapping(cls.py(), mapping)?;
        Ok(Self { inner })
    }

    #[getter]
    fn top_pressure_pa(&self) -> Option<f64> {
        self.inner.top_pressure_pa
    }

    #[getter]
    fn ndlnpr(&self) -> u8 {
        self.inner.ndlnpr
    }

    #[getter]
    fn is_default(&self) -> bool {
        self.inner == RustHybridDynamicsConstants::default()
    }

    fn effective_top_pressure(&self) -> PyResult<f64> {
        self.inner.effective_top_pressure().map_err(error_to_py)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("top_pressure_pa", self.inner.top_pressure_pa)?;
        d.set_item("ndlnpr", self.inner.ndlnpr)?;
        Ok(d)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustHybridDynamicsConstants::default();
        let d = PyDict::new(py);
        if self.inner.top_pressure_pa != def.top_pressure_pa {
            d.set_item("top_pressure_pa", self.inner.top_pressure_pa)?;
        }
        if self.inner.ndlnpr != def.ndlnpr {
            d.set_item("ndlnpr", self.inner.ndlnpr)?;
        }
        Ok(d)
    }

    #[pyo3(signature = (*, top_pressure_pa=None, ndlnpr=None))]
    fn replace(
        &self,
        top_pressure_pa: Option<&Bound<'_, PyAny>>,
        ndlnpr: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let next_top = match top_pressure_pa.filter(|v| !v.is_none()) {
            Some(v) => extract_opt_f64(Some(v), "top_pressure_pa")?,
            None => self.inner.top_pressure_pa,
        };
        let next_ndlnpr = match ndlnpr.filter(|v| !v.is_none()) {
            Some(v) => extract_ndlnpr(v)?,
            None => self.inner.ndlnpr,
        };
        let inner = RustHybridDynamicsConstants {
            top_pressure_pa: next_top,
            ndlnpr: next_ndlnpr,
        };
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
            return "HybridDynamicsConstants()".to_string();
        }
        let mut parts = Vec::new();
        if let Some(p) = self.inner.top_pressure_pa {
            parts.push(format!("top_pressure_pa={p:?}"));
        }
        if self.inner.ndlnpr != 0 {
            parts.push(format!("ndlnpr={}", self.inner.ndlnpr));
        }
        format!("HybridDynamicsConstants({})", parts.join(", "))
    }
}

/// Compute extended `GPHPRE` hybrid-level pressures and `XYB` factors (`rpre`, `rpp`).
#[pyfunction]
#[pyo3(signature = (ak, bk, ps, *, laprxpk=true, constants=None, hd_constants=None))]
fn gphpre_extended<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    laprxpk: bool,
    constants: Option<&Bound<'py, PyAny>>,
    hd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (ak_b, bk_b, ps_b, _, _) = extract_hybrid_coords(py, ak, bk, ps)?;
    let tc = resolve_thermo(py, constants)?;
    let hdc = extract_hd_constants(py, hd_constants)?;
    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
    let res = detach_scoped(py, || {
        gphpre_extended_with_constants(ak_s, bk_s, ps_s, laprxpk, &hdc, &tc)
    })
    .map_err(error_to_py)?;
    let (ncol, nlev) = (res.ncol, res.nlev);
    let dict = PyDict::new(py);
    dict.set_item("presh", into_c_pyarray2(py, res.presh, ncol, nlev + 1)?)?;
    for (name, vec) in [
        ("presf", res.presf),
        ("delp", res.delp),
        ("rdelp", res.rdelp),
        ("lnpr", res.lnpr),
        ("alph", res.alph),
        ("rtgr", res.rtgr),
        ("rpre", res.rpre),
        ("rpp", res.rpp),
    ] {
        dict.set_item(name, into_c_pyarray2(py, vec, ncol, nlev)?)?;
    }
    Ok(dict)
}

/// Compute CY49R1 `GPGRXYB` horizontal derivatives of `alpha` and `delta`.
#[pyfunction]
#[pyo3(signature = (ak, bk, ps, prel, prem, *, hd_constants=None))]
fn gpgrxyb<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    prel: &Bound<'py, PyAny>,
    prem: &Bound<'py, PyAny>,
    hd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (ak_b, bk_b, ps_b, ncol, nlev) = extract_hybrid_coords(py, ak, bk, ps)?;
    let hdc = extract_hd_constants(py, hd_constants)?;
    let use_f32 = all_inputs_f32(py, &[prel, prem], &[]);
    let prel_b = borrow_col_1d(py, prel, "prel", ncol, use_f32)?;
    let prem_b = borrow_col_1d(py, prem, "prem", ncol, use_f32)?;

    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
    let (cd, ll, lm, ca, capl, al, am, apl, apm) = dispatch_f32_f64!(use_f32, |T| {
        let prel_s = as_slice_t::<T>(prel_b.as_slice());
        let prem_s = as_slice_t::<T>(prem_b.as_slice());
        let res = detach_scoped(py, || {
            gpgrxyb_batch_with_constants::<T>(ak_s, bk_s, ps_s, prel_s, prem_s, &hdc)
        })
        .map_err(error_to_py)?;
        (
            wrap_vec_t(res.coefd),
            wrap_vec_t(res.lnprl_der),
            wrap_vec_t(res.lnprm_der),
            wrap_vec_t(res.coefa),
            wrap_vec_t(res.coefapl),
            wrap_vec_t(res.alphl_der),
            wrap_vec_t(res.alphm_der),
            wrap_vec_t(res.alphpll_der),
            wrap_vec_t(res.alphplm_der),
        )
    });

    dict_2d_entries(
        py,
        vec![
            ("coefd", cd, ncol, nlev),
            ("lnprl_der", ll, ncol, nlev),
            ("lnprm_der", lm, ncol, nlev),
            ("coefa", ca, ncol, nlev),
            ("coefapl", capl, ncol, nlev),
            ("alphl_der", al, ncol, nlev),
            ("alphm_der", am, ncol, nlev),
            ("alphpll_der", apl, ncol, nlev),
            ("alphplm_der", apm, ncol, nlev),
        ],
    )
}

/// Compute CY49R1 `GPGRGEO` half- and full-level geopotential horizontal gradients.
#[pyfunction]
#[pyo3(signature = (rt, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der, alphm_der, orogl, orogm))]
#[allow(clippy::too_many_arguments)]
fn gpgrgeo<'py>(
    py: Python<'py>,
    rt: &Bound<'py, PyAny>,
    rtl: &Bound<'py, PyAny>,
    rtm: &Bound<'py, PyAny>,
    lnpr: &Bound<'py, PyAny>,
    alph: &Bound<'py, PyAny>,
    lnprl_der: &Bound<'py, PyAny>,
    lnprm_der: &Bound<'py, PyAny>,
    alphl_der: &Bound<'py, PyAny>,
    alphm_der: &Bound<'py, PyAny>,
    orogl: &Bound<'py, PyAny>,
    orogm: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let use_f32 = all_inputs_f32(
        py,
        &[
            rt, rtl, rtm, lnpr, alph, lnprl_der, lnprm_der, alphl_der, alphm_der, orogl, orogm,
        ],
        &[],
    );
    let rt_b = borrow_float_2d_c(py, rt, "rt", use_f32)?;
    let (ncol, nlev) = rt_b.shape();
    let rtl_b = borrow_float_2d_c_checked(py, rtl, "rtl", (ncol, nlev), use_f32)?;
    let rtm_b = borrow_float_2d_c_checked(py, rtm, "rtm", (ncol, nlev), use_f32)?;
    let lnpr_b = borrow_float_2d_c_checked(py, lnpr, "lnpr", (ncol, nlev), use_f32)?;
    let alph_b = borrow_float_2d_c_checked(py, alph, "alph", (ncol, nlev), use_f32)?;
    let lnprl_b = borrow_float_2d_c_checked(py, lnprl_der, "lnprl_der", (ncol, nlev), use_f32)?;
    let lnprm_b = borrow_float_2d_c_checked(py, lnprm_der, "lnprm_der", (ncol, nlev), use_f32)?;
    let alphl_b = borrow_float_2d_c_checked(py, alphl_der, "alphl_der", (ncol, nlev), use_f32)?;
    let alphm_b = borrow_float_2d_c_checked(py, alphm_der, "alphm_der", (ncol, nlev), use_f32)?;
    let orogl_b = borrow_col_1d(py, orogl, "orogl", ncol, use_f32)?;
    let orogm_b = borrow_col_1d(py, orogm, "orogm", ncol, use_f32)?;

    let (phihl, phihm, phifl, phifm) = dispatch_f32_f64!(use_f32, |T| {
        let rt_s = as_slice_t::<T>(rt_b.as_slice());
        let rtl_s = as_slice_t::<T>(rtl_b.as_slice());
        let rtm_s = as_slice_t::<T>(rtm_b.as_slice());
        let lnpr_s = as_slice_t::<T>(lnpr_b.as_slice());
        let alph_s = as_slice_t::<T>(alph_b.as_slice());
        let lnprl_s = as_slice_t::<T>(lnprl_b.as_slice());
        let lnprm_s = as_slice_t::<T>(lnprm_b.as_slice());
        let alphl_s = as_slice_t::<T>(alphl_b.as_slice());
        let alphm_s = as_slice_t::<T>(alphm_b.as_slice());
        let orogl_s = as_slice_t::<T>(orogl_b.as_slice());
        let orogm_s = as_slice_t::<T>(orogm_b.as_slice());
        let res = detach_scoped(py, || {
            gpgrgeo_batch_with_constants::<T>(
                ncol, nlev, rt_s, rtl_s, rtm_s, lnpr_s, alph_s, lnprl_s, lnprm_s, alphl_s, alphm_s,
                orogl_s, orogm_s,
            )
        })
        .map_err(error_to_py)?;
        (
            wrap_vec_t(res.phihl),
            wrap_vec_t(res.phihm),
            wrap_vec_t(res.phifl),
            wrap_vec_t(res.phifm),
        )
    });

    dict_2d_entries(
        py,
        vec![
            ("phihl", phihl, ncol, nlev + 1),
            ("phihm", phihm, ncol, nlev + 1),
            ("phifl", phifl, ncol, nlev),
            ("phifm", phifm, ncol, nlev),
        ],
    )
}

/// Compute CY49R1 `GPGRP` cancellation-free terrain-following pressure gradient force.
#[pyfunction]
#[pyo3(signature = (rt, rtl, rtm, alph, alphpll_der, alphplm_der, phihl, phihm))]
#[allow(clippy::too_many_arguments)]
fn gpgrp<'py>(
    py: Python<'py>,
    rt: &Bound<'py, PyAny>,
    rtl: &Bound<'py, PyAny>,
    rtm: &Bound<'py, PyAny>,
    alph: &Bound<'py, PyAny>,
    alphpll_der: &Bound<'py, PyAny>,
    alphplm_der: &Bound<'py, PyAny>,
    phihl: &Bound<'py, PyAny>,
    phihm: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let use_f32 = all_inputs_f32(
        py,
        &[rt, rtl, rtm, alph, alphpll_der, alphplm_der, phihl, phihm],
        &[],
    );
    let rt_b = borrow_float_2d_c(py, rt, "rt", use_f32)?;
    let (ncol, nlev) = rt_b.shape();
    let rtl_b = borrow_float_2d_c_checked(py, rtl, "rtl", (ncol, nlev), use_f32)?;
    let rtm_b = borrow_float_2d_c_checked(py, rtm, "rtm", (ncol, nlev), use_f32)?;
    let alph_b = borrow_float_2d_c_checked(py, alph, "alph", (ncol, nlev), use_f32)?;
    let apl_b = borrow_float_2d_c_checked(py, alphpll_der, "alphpll_der", (ncol, nlev), use_f32)?;
    let apm_b = borrow_float_2d_c_checked(py, alphplm_der, "alphplm_der", (ncol, nlev), use_f32)?;
    let phihl_b = borrow_float_2d_c_checked(py, phihl, "phihl", (ncol, nlev + 1), use_f32)?;
    let phihm_b = borrow_float_2d_c_checked(py, phihm, "phihm", (ncol, nlev + 1), use_f32)?;

    let (psgrtl, psgrtm) = dispatch_f32_f64!(use_f32, |T| {
        let rt_s = as_slice_t::<T>(rt_b.as_slice());
        let rtl_s = as_slice_t::<T>(rtl_b.as_slice());
        let rtm_s = as_slice_t::<T>(rtm_b.as_slice());
        let alph_s = as_slice_t::<T>(alph_b.as_slice());
        let apl_s = as_slice_t::<T>(apl_b.as_slice());
        let apm_s = as_slice_t::<T>(apm_b.as_slice());
        let phihl_s = as_slice_t::<T>(phihl_b.as_slice());
        let phihm_s = as_slice_t::<T>(phihm_b.as_slice());
        let res = detach_scoped(py, || {
            gpgrp_batch_with_constants::<T>(
                ncol, nlev, rt_s, rtl_s, rtm_s, alph_s, apl_s, apm_s, phihl_s, phihm_s,
            )
        })
        .map_err(error_to_py)?;
        (wrap_vec_t(res.psgrtl), wrap_vec_t(res.psgrtm))
    });

    dict_2d_entries(
        py,
        vec![
            ("psgrtl", psgrtl, ncol, nlev),
            ("psgrtm", psgrtm, ncol, nlev),
        ],
    )
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn run_fused_geo_or_pgf<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    prel: &Bound<'py, PyAny>,
    prem: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    tl: &Bound<'py, PyAny>,
    tm: &Bound<'py, PyAny>,
    orogl: &Bound<'py, PyAny>,
    orogm: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    ql: Option<&Bound<'py, PyAny>>,
    qm: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    hd_constants: Option<&Bound<'py, PyAny>>,
    compute_pgf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (ak_b, bk_b, ps_b, ncol, nlev) = extract_hybrid_coords(py, ak, bk, ps)?;
    let tc = resolve_thermo(py, constants)?;
    let hdc = extract_hd_constants(py, hd_constants)?;
    let use_f32 = all_inputs_f32(py, &[prel, prem, t, tl, tm, orogl, orogm], &[q, ql, qm]);

    let prel_b = borrow_col_1d(py, prel, "prel", ncol, use_f32)?;
    let prem_b = borrow_col_1d(py, prem, "prem", ncol, use_f32)?;
    let orogl_b = borrow_col_1d(py, orogl, "orogl", ncol, use_f32)?;
    let orogm_b = borrow_col_1d(py, orogm, "orogm", ncol, use_f32)?;
    let t_b = borrow_float_2d_c_checked(py, t, "t", (ncol, nlev), use_f32)?;
    let tl_b = borrow_float_2d_c_checked(py, tl, "tl", (ncol, nlev), use_f32)?;
    let tm_b = borrow_float_2d_c_checked(py, tm, "tm", (ncol, nlev), use_f32)?;
    let q_b = borrow_opt_float_2d_c_checked(py, q, "q", (ncol, nlev), use_f32)?;
    let ql_b = borrow_opt_float_2d_c_checked(py, ql, "ql", (ncol, nlev), use_f32)?;
    let qm_b = borrow_opt_float_2d_c_checked(py, qm, "qm", (ncol, nlev), use_f32)?;

    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
    let (phihl, phihm, phifl, phifm, pgf_opt) = dispatch_f32_f64!(use_f32, |T| {
        let prel_s = as_slice_t::<T>(prel_b.as_slice());
        let prem_s = as_slice_t::<T>(prem_b.as_slice());
        let t_s = as_slice_t::<T>(t_b.as_slice());
        let tl_s = as_slice_t::<T>(tl_b.as_slice());
        let tm_s = as_slice_t::<T>(tm_b.as_slice());
        let orogl_s = as_slice_t::<T>(orogl_b.as_slice());
        let orogm_s = as_slice_t::<T>(orogm_b.as_slice());
        let q_s = q_b.as_ref().map(|b| as_slice_t::<T>(b.as_slice()));
        let ql_s = ql_b.as_ref().map(|b| as_slice_t::<T>(b.as_slice()));
        let qm_s = qm_b.as_ref().map(|b| as_slice_t::<T>(b.as_slice()));
        if compute_pgf {
            let res = detach_scoped(py, || {
                diagnose_pressure_gradient_force_batch::<T>(
                    ak_s, bk_s, ps_s, prel_s, prem_s, t_s, tl_s, tm_s, orogl_s, orogm_s, q_s, ql_s,
                    qm_s, &tc, &hdc,
                )
            })
            .map_err(error_to_py)?;
            (
                wrap_vec_t(res.phihl),
                wrap_vec_t(res.phihm),
                wrap_vec_t(res.phifl),
                wrap_vec_t(res.phifm),
                Some((wrap_vec_t(res.psgrtl), wrap_vec_t(res.psgrtm))),
            )
        } else {
            let res = detach_scoped(py, || {
                diagnose_geopotential_gradient_batch::<T>(
                    ak_s, bk_s, ps_s, prel_s, prem_s, t_s, tl_s, tm_s, orogl_s, orogm_s, q_s, ql_s,
                    qm_s, &tc, &hdc,
                )
            })
            .map_err(error_to_py)?;
            (
                wrap_vec_t(res.phihl),
                wrap_vec_t(res.phihm),
                wrap_vec_t(res.phifl),
                wrap_vec_t(res.phifm),
                None,
            )
        }
    });

    let mut entries = vec![
        ("phihl", phihl, ncol, nlev + 1),
        ("phihm", phihm, ncol, nlev + 1),
        ("phifl", phifl, ncol, nlev),
        ("phifm", phifm, ncol, nlev),
    ];
    if let Some((psgrtl, psgrtm)) = pgf_opt {
        entries.push(("psgrtl", psgrtl, ncol, nlev));
        entries.push(("psgrtm", psgrtm, ncol, nlev));
    }
    dict_2d_entries(py, entries)
}

/// Fused single-pass `GPHPRE + GPGRXYB + GPRCP + GPGRGEO` diagnostic.
#[pyfunction]
#[pyo3(signature = (ak, bk, ps, prel, prem, t, tl, tm, orogl, orogm, q=None, ql=None, qm=None, *, constants=None, hd_constants=None))]
#[allow(clippy::too_many_arguments)]
fn diagnose_geopotential_gradient<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    prel: &Bound<'py, PyAny>,
    prem: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    tl: &Bound<'py, PyAny>,
    tm: &Bound<'py, PyAny>,
    orogl: &Bound<'py, PyAny>,
    orogm: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    ql: Option<&Bound<'py, PyAny>>,
    qm: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    hd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    run_fused_geo_or_pgf(
        py,
        ak,
        bk,
        ps,
        prel,
        prem,
        t,
        tl,
        tm,
        orogl,
        orogm,
        q,
        ql,
        qm,
        constants,
        hd_constants,
        false,
    )
}

/// Fused single-pass `GPHPRE + GPGRXYB + GPRCP + GPGRGEO + GPGRP` pressure gradient force diagnostic.
#[pyfunction]
#[pyo3(signature = (ak, bk, ps, prel, prem, t, tl, tm, orogl, orogm, q=None, ql=None, qm=None, *, constants=None, hd_constants=None))]
#[allow(clippy::too_many_arguments)]
fn diagnose_pressure_gradient_force<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    prel: &Bound<'py, PyAny>,
    prem: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    tl: &Bound<'py, PyAny>,
    tm: &Bound<'py, PyAny>,
    orogl: &Bound<'py, PyAny>,
    orogm: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    ql: Option<&Bound<'py, PyAny>>,
    qm: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    hd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    run_fused_geo_or_pgf(
        py,
        ak,
        bk,
        ps,
        prel,
        prem,
        t,
        tl,
        tm,
        orogl,
        orogm,
        q,
        ql,
        qm,
        constants,
        hd_constants,
        true,
    )
}

/// Compute all 7 CY49R1 `GPCTY` continuity fields in one cache-tiled pass.
#[pyfunction]
#[pyo3(signature = (ak, bk, ps, u, v, div, prel, prem, pevt=None, dphycty=None, *, ldrubc=false, hd_constants=None))]
#[allow(clippy::too_many_arguments)]
fn gpcty<'py>(
    py: Python<'py>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    div: &Bound<'py, PyAny>,
    prel: &Bound<'py, PyAny>,
    prem: &Bound<'py, PyAny>,
    pevt: Option<&Bound<'py, PyAny>>,
    dphycty: Option<&Bound<'py, PyAny>>,
    ldrubc: bool,
    hd_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (ak_b, bk_b, ps_b, ncol, nlev) = extract_hybrid_coords(py, ak, bk, ps)?;
    let hdc = extract_hd_constants(py, hd_constants)?;
    let use_f32 = all_inputs_f32(py, &[u, v, div, prel, prem], &[pevt, dphycty]);

    let u_b = borrow_float_2d_c_checked(py, u, "u", (ncol, nlev), use_f32)?;
    let v_b = borrow_float_2d_c_checked(py, v, "v", (ncol, nlev), use_f32)?;
    let div_b = borrow_float_2d_c_checked(py, div, "div", (ncol, nlev), use_f32)?;
    let prel_b = borrow_col_1d(py, prel, "prel", ncol, use_f32)?;
    let prem_b = borrow_col_1d(py, prem, "prem", ncol, use_f32)?;
    let pevt_b = borrow_opt_col_1d(py, pevt, "pevt", ncol, use_f32)?;
    let dphy_b = borrow_opt_float_2d_c_checked(py, dphycty, "dphycty", (ncol, nlev), use_f32)?;

    let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
    let (evel, vvel, omega, psdiv, psdvbc, divdp, dps_dt) = dispatch_f32_f64!(use_f32, |T| {
        let u_s = as_slice_t::<T>(u_b.as_slice());
        let v_s = as_slice_t::<T>(v_b.as_slice());
        let div_s = as_slice_t::<T>(div_b.as_slice());
        let prel_s = as_slice_t::<T>(prel_b.as_slice());
        let prem_s = as_slice_t::<T>(prem_b.as_slice());
        let pevt_s = pevt_b.as_ref().map(|b| as_slice_t::<T>(b.as_slice()));
        let dphy_s = dphy_b.as_ref().map(|b| as_slice_t::<T>(b.as_slice()));
        let res = detach_scoped(py, || {
            gpcty_batch_with_constants::<T>(
                ak_s, bk_s, ps_s, u_s, v_s, div_s, prel_s, prem_s, pevt_s, dphy_s, ldrubc, &hdc,
            )
        })
        .map_err(error_to_py)?;
        (
            wrap_vec_t(res.evel),
            wrap_vec_t(res.vvel),
            wrap_vec_t(res.omega),
            wrap_vec_t(res.psdiv),
            wrap_vec_t(res.psdvbc),
            wrap_vec_t(res.divdp),
            wrap_vec_t(res.dps_dt),
        )
    });

    let dict = dict_2d_entries(
        py,
        vec![
            ("evel", evel, ncol, nlev + 1),
            ("vvel", vvel, ncol, nlev),
            ("omega", omega, ncol, nlev),
            ("psdiv", psdiv, ncol, nlev + 1),
            ("psdvbc", psdvbc, ncol, nlev + 1),
            ("divdp", divdp, ncol, nlev),
        ],
    )?;
    dict.set_item("dps_dt", into_pyarray_float_1d(py, dps_dt))?;
    Ok(dict)
}

/// Compute CY49R1 `GPPWC` cumulative top-down column tracer mass [kg m-2].
#[pyfunction]
#[pyo3(signature = (q, *, ak=None, bk=None, ps=None, presh=None, constants=None))]
fn gppwc<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    presh: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc = resolve_thermo(py, constants)?;
    let presh_opt = presh.filter(|v| !v.is_none());
    let has_hybrid = ak.is_some_and(|v| !v.is_none())
        || bk.is_some_and(|v| !v.is_none())
        || ps.is_some_and(|v| !v.is_none());

    match (presh_opt, has_hybrid) {
        (Some(ph_obj), false) => {
            let use_f32 = all_inputs_f32(py, &[q, ph_obj], &[]);
            let q_b = borrow_float_2d_c(py, q, "q", use_f32)?;
            let (ncol, nlev) = q_b.shape();
            let ph_b = borrow_float_2d_c_checked(py, ph_obj, "presh", (ncol, nlev + 1), use_f32)?;
            let out = dispatch_f32_f64!(use_f32, |T| {
                let q_s = as_slice_t::<T>(q_b.as_slice());
                let ph_s = as_slice_t::<T>(ph_b.as_slice());
                let res = detach_scoped(py, || {
                    gppwc_presh_batch_with_constants::<T>(q_s, ph_s, ncol, nlev, &tc)
                })
                .map_err(error_to_py)?;
                wrap_vec_t(res)
            });
            into_pyarray_float_2d(py, out, ncol, nlev + 1)
        }
        (None, true) => {
            let (Some(ak_o), Some(bk_o), Some(ps_o)) = (
                ak.filter(|v| !v.is_none()),
                bk.filter(|v| !v.is_none()),
                ps.filter(|v| !v.is_none()),
            ) else {
                return Err(value_err(
                    "gppwc hybrid mode requires all of ak, bk, and ps".to_string(),
                ));
            };
            let (ak_b, bk_b, ps_b, ncol, nlev) = extract_hybrid_coords(py, ak_o, bk_o, ps_o)?;
            let use_f32 = is_f32_ndarray(py, q);
            let q_b = borrow_float_2d_c_checked(py, q, "q", (ncol, nlev), use_f32)?;
            let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
            let out = dispatch_f32_f64!(use_f32, |T| {
                let q_s = as_slice_t::<T>(q_b.as_slice());
                let res = detach_scoped(py, || {
                    gppwc_hybrid_batch_with_constants::<T>(ak_s, bk_s, ps_s, q_s, &tc)
                })
                .map_err(error_to_py)?;
                wrap_vec_t(res)
            });
            into_pyarray_float_2d(py, out, ncol, nlev + 1)
        }
        _ => Err(value_err(
            "gppwc requires either presh or (ak, bk, ps), not both or neither".to_string(),
        )),
    }
}

/// Compute CY49R1 `GPTCO3` total column tracer mass [kg m-2].
#[pyfunction]
#[pyo3(signature = (o3, *, ak=None, bk=None, ps=None, delp=None, constants=None))]
fn gptco3<'py>(
    py: Python<'py>,
    o3: &Bound<'py, PyAny>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    delp: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc = resolve_thermo(py, constants)?;
    let delp_opt = delp.filter(|v| !v.is_none());
    let has_hybrid = ak.is_some_and(|v| !v.is_none())
        || bk.is_some_and(|v| !v.is_none())
        || ps.is_some_and(|v| !v.is_none());

    match (delp_opt, has_hybrid) {
        (Some(dp_obj), false) => {
            let use_f32 = all_inputs_f32(py, &[o3, dp_obj], &[]);
            let o3_b = borrow_float_2d_c(py, o3, "o3", use_f32)?;
            let (ncol, nlev) = o3_b.shape();
            let dp_b = borrow_float_2d_c_checked(py, dp_obj, "delp", (ncol, nlev), use_f32)?;
            let out = dispatch_f32_f64!(use_f32, |T| {
                let o3_s = as_slice_t::<T>(o3_b.as_slice());
                let dp_s = as_slice_t::<T>(dp_b.as_slice());
                let res = detach_scoped(py, || {
                    gptco3_delp_batch_with_constants::<T>(o3_s, dp_s, ncol, nlev, &tc)
                })
                .map_err(error_to_py)?;
                wrap_vec_t(res)
            });
            Ok(into_pyarray_float_1d(py, out))
        }
        (None, true) => {
            let (Some(ak_o), Some(bk_o), Some(ps_o)) = (
                ak.filter(|v| !v.is_none()),
                bk.filter(|v| !v.is_none()),
                ps.filter(|v| !v.is_none()),
            ) else {
                return Err(value_err(
                    "gptco3 hybrid mode requires all of ak, bk, and ps".to_string(),
                ));
            };
            let (ak_b, bk_b, ps_b, ncol, nlev) = extract_hybrid_coords(py, ak_o, bk_o, ps_o)?;
            let use_f32 = is_f32_ndarray(py, o3);
            let o3_b = borrow_float_2d_c_checked(py, o3, "o3", (ncol, nlev), use_f32)?;
            let (ak_s, bk_s, ps_s) = (ak_b.as_slice(), bk_b.as_slice(), ps_b.as_slice());
            let out = dispatch_f32_f64!(use_f32, |T| {
                let o3_s = as_slice_t::<T>(o3_b.as_slice());
                let res = detach_scoped(py, || {
                    gptco3_hybrid_batch_with_constants::<T>(ak_s, bk_s, ps_s, o3_s, &tc)
                })
                .map_err(error_to_py)?;
                wrap_vec_t(res)
            });
            Ok(into_pyarray_float_1d(py, out))
        }
        _ => Err(value_err(
            "gptco3 requires either delp or (ak, bk, ps), not both or neither".to_string(),
        )),
    }
}

/// Bounded-memory `O(ncol)` streaming accumulator for CY49R1 `GPPWC` / `GPTCO3`.
#[pyclass(
    name = "StreamingColumnTracerAccumulator",
    module = "fullpos._fullpos_rs"
)]
pub(crate) struct StreamingColumnTracerAccumulator {
    inner: RsStreamingColumnTracerAccumulator,
}

#[pymethods]
impl StreamingColumnTracerAccumulator {
    #[classmethod]
    #[pyo3(signature = (ak, bk, ps, *, constants=None, input_itemsize=8))]
    fn hybrid(
        cls: &Bound<'_, pyo3::types::PyType>,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        ps: &Bound<'_, PyAny>,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
    ) -> PyResult<Self> {
        let py = cls.py();
        let (ak_b, bk_b, ps_b, _, _) = extract_hybrid_coords(py, ak, bk, ps)?;
        let tc = resolve_thermo(py, constants)?;
        let inner = RsStreamingColumnTracerAccumulator::new_hybrid(
            ak_b.as_slice(),
            bk_b.as_slice(),
            ps_b.as_slice(),
            tc,
            input_itemsize,
        )
        .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[classmethod]
    #[pyo3(signature = (ncol, nlev, *, constants=None, input_itemsize=8))]
    fn delp(
        cls: &Bound<'_, pyo3::types::PyType>,
        ncol: usize,
        nlev: usize,
        constants: Option<&Bound<'_, PyAny>>,
        input_itemsize: usize,
    ) -> PyResult<Self> {
        let tc = resolve_thermo(cls.py(), constants)?;
        let inner = RsStreamingColumnTracerAccumulator::new_delp(ncol, nlev, tc, input_itemsize)
            .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn ncol(&self) -> usize {
        self.inner.ncol()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn levels_accumulated(&self) -> usize {
        self.inner.levels_accumulated()
    }

    fn estimate_memory_bytes<'py>(
        &self,
        py: Python<'py>,
        chunk_levels: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let est = self
            .inner
            .estimate_memory_bytes(chunk_levels)
            .map_err(error_to_py)?;
        mem_est_to_pydict(py, est)
    }

    #[pyo3(signature = (k_start, k_stop, tracer, delp=None, *, emit_pwch=false))]
    fn update<'py>(
        &mut self,
        py: Python<'py>,
        k_start: isize,
        k_stop: isize,
        tracer: &Bound<'py, PyAny>,
        delp: Option<&Bound<'py, PyAny>>,
        emit_pwch: bool,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        if k_start < 0 || k_stop <= k_start {
            return Err(value_err(format!(
                "invalid chunk bounds [{k_start}, {k_stop})"
            )));
        }
        let ks = k_start as usize;
        let ke = k_stop as usize;
        let cl = ke - ks;
        let ncol = self.inner.ncol();
        let delp_opt = delp.filter(|v| !v.is_none());
        let use_f32 = all_inputs_f32(py, &[tracer], &[delp_opt]);
        let tr_b = borrow_float_2d_c_checked(py, tracer, "tracer", (ncol, cl), use_f32)?;
        let dp_b = borrow_opt_float_2d_c_checked(py, delp_opt, "delp", (ncol, cl), use_f32)?;

        if !emit_pwch {
            dispatch_f32_f64!(use_f32, |T| {
                let tr_s = as_slice_t::<T>(tr_b.as_slice());
                match dp_b.as_ref() {
                    Some(dp) => {
                        let dp_s = as_slice_t::<T>(dp.as_slice());
                        detach_scoped(py, || self.inner.update_delp_chunk::<T>(ks, ke, tr_s, dp_s))
                    }
                    None => detach_scoped(py, || self.inner.update_hybrid_chunk::<T>(ks, ke, tr_s)),
                }
                .map_err(error_to_py)?;
            });
            return Ok(None);
        }

        let out_nlev = cl + usize::from(ks == 0);
        let out = dispatch_f32_f64!(use_f32, |T| {
            let tr_s = as_slice_t::<T>(tr_b.as_slice());
            let vec = match dp_b.as_ref() {
                Some(dp) => {
                    let dp_s = as_slice_t::<T>(dp.as_slice());
                    detach_scoped(py, || {
                        self.inner.update_delp_chunk_pwch::<T>(ks, ke, tr_s, dp_s)
                    })
                }
                None => detach_scoped(py, || {
                    self.inner.update_hybrid_chunk_pwch::<T>(ks, ke, tr_s)
                }),
            }
            .map_err(error_to_py)?;
            wrap_vec_t(vec)
        });
        Ok(Some(into_pyarray_float_2d(py, out, ncol, out_nlev)?))
    }

    #[pyo3(signature = (consume=false))]
    fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyAny>> {
        let out = self
            .inner
            .finalize_with_consume(consume)
            .map_err(error_to_py)?;
        Ok(into_pyarray1(py, out))
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<HybridDynamicsConstants>()?;
    m.add_class::<StreamingColumnTracerAccumulator>()?;
    m.add_function(wrap_pyfunction!(gphpre_extended, m)?)?;
    m.add_function(wrap_pyfunction!(gpgrxyb, m)?)?;
    m.add_function(wrap_pyfunction!(gpgrgeo, m)?)?;
    m.add_function(wrap_pyfunction!(gpgrp, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_geopotential_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_pressure_gradient_force, m)?)?;
    m.add_function(wrap_pyfunction!(gpcty, m)?)?;
    m.add_function(wrap_pyfunction!(gppwc, m)?)?;
    m.add_function(wrap_pyfunction!(gptco3, m)?)?;
    Ok(())
}
