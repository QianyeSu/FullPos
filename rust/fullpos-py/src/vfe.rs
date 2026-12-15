//! PyO3 bindings for Pure-Rust OpenIFS CY50R1 VFE operators (`VERDERFE` / `VERINTS`).
//!
//! Uses `crate::ffi` zero-copy borrowing and `crate::detach_scoped` GIL release
//! with zero `rayon` imports in `fullpos-py` and non-generic `f64` inner dispatch.

use std::collections::HashSet;

use fullpos_vertical::vfe::{verderfe_level_major_batch, verints_level_major_batch};
use fullpos_vertical::{
    verderfe_batch, verints_batch, VfeConfig as RustVfeConfig, VfeSlice, VfeSliceMut,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

use crate::ffi::{
    borrow_1d, borrow_2d_c, borrow_float_1d, borrow_float_2d_c, borrow_float_2d_c_checked,
    extract_mapping_items, extract_opt_f64, extract_opt_float_1d, into_pyarray_float_1d,
    into_pyarray_float_2d, is_f32_ndarray, len_mismatch_err, type_name_str, unknown_key_err,
    value_err, FloatBuf1D, FloatBuf2D, FloatSlice, OwnedFloatVec,
};
use crate::{detach_scoped, error_to_py};

const VFE_CONFIG_FIELDS: &[&str] = &[
    "default_pcorr",
    "apply_pcorr",
    "pinte_row",
    "validate_inputs",
];

#[inline(never)]
fn extract_opt_bool_vfe(obj: Option<&Bound<'_, PyAny>>, field: &str) -> PyResult<Option<bool>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if val.is_instance_of::<PyBool>() {
        return Ok(Some(val.extract::<bool>()?));
    }
    Err(PyTypeError::new_err(format!(
        "{field} must be a bool or None, got {}",
        type_name_str(val)
    )))
}

#[inline(never)]
fn extract_opt_nonneg_usize_vfe(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<usize>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be a non-negative integer or None, got bool"
        )));
    }
    let v: i128 = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field} must be a non-negative integer or None, got {}",
            type_name_str(val)
        ))
    })?;
    if v < 0 {
        return Err(PyValueError::new_err(format!(
            "{field} must be >= 0, got {v}"
        )));
    }
    usize::try_from(v)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("{field} value {v} exceeds usize::MAX")))
}

fn set_vfe_config_field(
    inner: &mut RustVfeConfig,
    key: &str,
    val: Option<&Bound<'_, PyAny>>,
) -> PyResult<&'static str> {
    match key {
        "default_pcorr" => {
            if let Some(parsed) = extract_opt_f64(val, "default_pcorr")? {
                inner.default_pcorr = parsed;
            }
            Ok("default_pcorr")
        }
        "apply_pcorr" => {
            if let Some(parsed) = extract_opt_bool_vfe(val, "apply_pcorr")? {
                inner.apply_pcorr = parsed;
            }
            Ok("apply_pcorr")
        }
        "pinte_row" => {
            if let Some(v) = val {
                inner.pinte_row = extract_opt_nonneg_usize_vfe(Some(v), "pinte_row")?;
            }
            Ok("pinte_row")
        }
        "validate_inputs" => {
            if let Some(parsed) = extract_opt_bool_vfe(val, "validate_inputs")? {
                inner.validate_inputs = parsed;
            }
            Ok("validate_inputs")
        }
        _ => Err(unknown_key_err("VfeConfig", key, VFE_CONFIG_FIELDS)),
    }
}

fn vfe_config_to_dict<'py>(
    py: Python<'py>,
    c: &RustVfeConfig,
    only_overrides: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let def = RustVfeConfig::default();
    let d = PyDict::new(py);
    if !only_overrides || c.default_pcorr != def.default_pcorr {
        d.set_item("default_pcorr", c.default_pcorr)?;
    }
    if !only_overrides || c.apply_pcorr != def.apply_pcorr {
        d.set_item("apply_pcorr", c.apply_pcorr)?;
    }
    if !only_overrides || c.pinte_row != def.pinte_row {
        d.set_item("pinte_row", c.pinte_row)?;
    }
    if !only_overrides || c.validate_inputs != def.validate_inputs {
        d.set_item("validate_inputs", c.validate_inputs)?;
    }
    Ok(d)
}

#[inline(never)]
fn parse_vfe_config_mapping(py: Python<'_>, mapping: &Bound<'_, PyAny>) -> PyResult<RustVfeConfig> {
    let items = extract_mapping_items(py, mapping, "VfeConfig")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(VFE_CONFIG_FIELDS.len());
    let mut inner = RustVfeConfig::default();
    for (k, v) in items {
        let canon = set_vfe_config_field(&mut inner, &k, Some(&v))?;
        if !seen.insert(canon) {
            return Err(value_err(format!("duplicate VfeConfig field {k:?}")));
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(inner)
}

fn extract_vfe_config(py: Python<'_>, obj: Option<&Bound<'_, PyAny>>) -> PyResult<RustVfeConfig> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(RustVfeConfig::default());
    };
    if let Ok(cfg) = val.extract::<PyRef<'_, VfeConfig>>() {
        return Ok(cfg.inner);
    }
    parse_vfe_config_mapping(py, val)
}

/// Configuration knobs for OpenIFS CY50R1 VFE operators (`VERDERFE` / `VERINTS`).
#[pyclass(name = "VfeConfig", module = "fullpos._fullpos_rs")]
#[derive(Clone)]
pub(crate) struct VfeConfig {
    pub(crate) inner: RustVfeConfig,
}

#[pymethods]
impl VfeConfig {
    #[new]
    #[pyo3(signature = (*, default_pcorr=None, apply_pcorr=None, pinte_row=None, validate_inputs=None))]
    fn new(
        default_pcorr: Option<&Bound<'_, PyAny>>,
        apply_pcorr: Option<&Bound<'_, PyAny>>,
        pinte_row: Option<&Bound<'_, PyAny>>,
        validate_inputs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = RustVfeConfig::default();
        set_vfe_config_field(&mut inner, "default_pcorr", default_pcorr)?;
        set_vfe_config_field(&mut inner, "apply_pcorr", apply_pcorr)?;
        set_vfe_config_field(&mut inner, "pinte_row", pinte_row)?;
        set_vfe_config_field(&mut inner, "validate_inputs", validate_inputs)?;
        inner.validate().map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_mapping(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_vfe_config_mapping(py, mapping)?,
        })
    }

    #[getter]
    fn default_pcorr(&self) -> f64 {
        self.inner.default_pcorr
    }

    #[getter]
    fn apply_pcorr(&self) -> bool {
        self.inner.apply_pcorr
    }

    #[getter]
    fn pinte_row(&self) -> Option<usize> {
        self.inner.pinte_row
    }

    #[getter]
    fn validate_inputs(&self) -> bool {
        self.inner.validate_inputs
    }

    #[getter]
    fn is_default(&self) -> bool {
        self.inner == RustVfeConfig::default()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        vfe_config_to_dict(py, &self.inner, false)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        vfe_config_to_dict(py, &self.inner, true)
    }

    #[pyo3(signature = (**kwargs))]
    fn replace(&self, py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = self.inner;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let key: String = k.extract()?;
                set_vfe_config_field(&mut inner, &key, Some(&v))?;
            }
        }
        inner.validate().map_err(error_to_py)?;
        let _ = py;
        Ok(Self { inner })
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        if self.inner == RustVfeConfig::default() {
            return Ok("VfeConfig()".to_string());
        }
        let ov = vfe_config_to_dict(py, &self.inner, true)?;
        let mut parts = Vec::with_capacity(ov.len());
        for (k, v) in ov.iter() {
            let ks: String = k.extract()?;
            let vs: String = v.repr()?.extract()?;
            parts.push(format!("{ks}={vs}"));
        }
        Ok(format!("VfeConfig({})", parts.join(", ")))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(rhs) = other.extract::<PyRef<'_, VfeConfig>>() {
            Ok(self.inner == rhs.inner)
        } else {
            Ok(false)
        }
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyDict>,))> {
        let cls = py.get_type::<VfeConfig>().getattr("from_mapping")?.unbind();
        let d = vfe_config_to_dict(py, &self.inner, false)?;
        Ok((cls, (d,)))
    }
}

enum FloatBuf1Or2D<'py> {
    D1(FloatBuf1D<'py>),
    D2(FloatBuf2D<'py>),
}

impl<'py> FloatBuf1Or2D<'py> {
    fn as_vfe_slice(&self) -> VfeSlice<'_> {
        let s = match self {
            Self::D1(b) => b.as_slice(),
            Self::D2(b) => b.as_slice(),
        };
        match s {
            FloatSlice::F32(v) => VfeSlice::F32(v),
            FloatSlice::F64(v) => VfeSlice::F64(v),
        }
    }
}

fn borrow_float_1d_or_2d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    dim0: usize,
    dim1: usize,
    expected_1d_len: usize,
    use_f32: bool,
) -> PyResult<FloatBuf1Or2D<'py>> {
    let ndim: usize = obj.getattr("ndim").and_then(|v| v.extract()).unwrap_or(2);
    if ndim == 1 {
        let b = borrow_float_1d(py, obj, name, use_f32)?;
        let len = match b.as_slice() {
            FloatSlice::F32(s) => s.len(),
            FloatSlice::F64(s) => s.len(),
        };
        if len != expected_1d_len {
            return Err(len_mismatch_err(name, len, expected_1d_len));
        }
        Ok(FloatBuf1Or2D::D1(b))
    } else {
        Ok(FloatBuf1Or2D::D2(borrow_float_2d_c_checked(
            py,
            obj,
            name,
            (dim0, dim1),
            use_f32,
        )?))
    }
}

#[inline]
fn to_vfe_slice(s: FloatSlice<'_>) -> VfeSlice<'_> {
    match s {
        FloatSlice::F32(v) => VfeSlice::F32(v),
        FloatSlice::F64(v) => VfeSlice::F64(v),
    }
}

/// Apply OpenIFS CY50R1 `VERDERFE` compatible finite-element tridiagonal solver.
#[pyfunction]
#[pyo3(signature = (deta_ratio, delph, rdelpf, pin, *, pcorr=None, config=None, axis_first=false))]
#[allow(clippy::too_many_arguments)]
fn vfe_verderfe<'py>(
    py: Python<'py>,
    deta_ratio: &Bound<'py, PyAny>,
    delph: &Bound<'py, PyAny>,
    rdelpf: &Bound<'py, PyAny>,
    pin: &Bound<'py, PyAny>,
    pcorr: Option<&Bound<'py, PyAny>>,
    config: Option<&Bound<'py, PyAny>>,
    axis_first: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let cfg = extract_vfe_config(py, config)?;
    let deta_b = borrow_1d::<f64>(py, deta_ratio, "deta_ratio", "float64")?;
    let nlev = deta_b.len();
    if nlev == 0 {
        return Err(value_err("deta_ratio must be non-empty".to_string()));
    }
    let nh = nlev + 1;
    let pcorr_opt = pcorr.filter(|v| !v.is_none());
    let use_f32 = is_f32_ndarray(py, delph)
        && is_f32_ndarray(py, rdelpf)
        && is_f32_ndarray(py, pin)
        && pcorr_opt.is_none_or(|v| is_f32_ndarray(py, v));

    let pin_b = borrow_float_2d_c(py, pin, "pin", use_f32)?;
    let (ncol, pin_nh) = if axis_first {
        let (h, c) = pin_b.shape();
        (c, h)
    } else {
        pin_b.shape()
    };
    if pin_nh != nh {
        return Err(len_mismatch_err("pin half-level dimension", pin_nh, nh));
    }
    if ncol == 0 {
        return Err(value_err("pin must have at least 1 column".to_string()));
    }
    let (dp_d0, dp_d1) = if axis_first {
        (nlev, ncol)
    } else {
        (ncol, nlev)
    };
    let (rd_d0, rd_d1) = if axis_first { (nh, ncol) } else { (ncol, nh) };
    let delph_b = borrow_float_1d_or_2d(py, delph, "delph", dp_d0, dp_d1, nlev, use_f32)?;
    let rdelpf_b = borrow_float_1d_or_2d(py, rdelpf, "rdelpf", rd_d0, rd_d1, nh, use_f32)?;
    let pcorr_b = extract_opt_float_1d(py, pcorr_opt, "pcorr", use_f32)?;
    if let Some(ref pc) = pcorr_b {
        let pc_len = match pc.as_slice() {
            FloatSlice::F32(s) => s.len(),
            FloatSlice::F64(s) => s.len(),
        };
        if pc_len != ncol {
            return Err(len_mismatch_err("pcorr", pc_len, ncol));
        }
    }

    let deta_s = deta_b.as_slice();
    let delph_s = delph_b.as_vfe_slice();
    let rdelpf_s = rdelpf_b.as_vfe_slice();
    let pin_s = to_vfe_slice(pin_b.as_slice());
    let pcorr_s = pcorr_b.as_ref().map(|b| to_vfe_slice(b.as_slice()));

    let out = if use_f32 {
        let mut buf = vec![0.0_f32; ncol * nh];
        detach_scoped(py, || {
            let out_slice = VfeSliceMut::F32(&mut buf);
            if axis_first {
                verderfe_level_major_batch(
                    deta_s, delph_s, rdelpf_s, pin_s, pcorr_s, ncol, nlev, &cfg, out_slice,
                )
            } else {
                verderfe_batch(
                    deta_s, delph_s, rdelpf_s, pin_s, pcorr_s, ncol, nlev, &cfg, out_slice,
                )
            }
        })
        .map_err(error_to_py)?;
        OwnedFloatVec::F32(buf)
    } else {
        let mut buf = vec![0.0_f64; ncol * nh];
        detach_scoped(py, || {
            let out_slice = VfeSliceMut::F64(&mut buf);
            if axis_first {
                verderfe_level_major_batch(
                    deta_s, delph_s, rdelpf_s, pin_s, pcorr_s, ncol, nlev, &cfg, out_slice,
                )
            } else {
                verderfe_batch(
                    deta_s, delph_s, rdelpf_s, pin_s, pcorr_s, ncol, nlev, &cfg, out_slice,
                )
            }
        })
        .map_err(error_to_py)?;
        OwnedFloatVec::F64(buf)
    };

    if axis_first {
        into_pyarray_float_2d(py, out, nh, ncol)
    } else {
        into_pyarray_float_2d(py, out, ncol, nh)
    }
}

/// Apply OpenIFS CY50R1 `VERINTS` full vertical integral contraction.
#[pyfunction]
#[pyo3(signature = (pinte, pin, *, config=None, axis_first=false))]
fn vfe_verints<'py>(
    py: Python<'py>,
    pinte: &Bound<'py, PyAny>,
    pin: &Bound<'py, PyAny>,
    config: Option<&Bound<'py, PyAny>>,
    axis_first: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let cfg = extract_vfe_config(py, config)?;
    let pinte_b = borrow_2d_c::<f64>(py, pinte, "pinte", "float64")?;
    let (klevout, klevin) = pinte_b.shape();
    if klevout == 0 || klevin == 0 {
        return Err(value_err(format!(
            "pinte must be non-empty 2D, got ({klevout}, {klevin})"
        )));
    }
    let use_f32 = is_f32_ndarray(py, pin);
    let pin_b = borrow_float_2d_c(py, pin, "pin", use_f32)?;
    let (ncol, pin_klevin) = if axis_first {
        let (k, c) = pin_b.shape();
        (c, k)
    } else {
        pin_b.shape()
    };
    if pin_klevin != klevin {
        return Err(len_mismatch_err("pin level dimension", pin_klevin, klevin));
    }
    if ncol == 0 {
        return Err(value_err("pin must have at least 1 column".to_string()));
    }

    let pinte_s = pinte_b.as_slice();
    let pin_s = to_vfe_slice(pin_b.as_slice());
    let out = if use_f32 {
        let mut buf = vec![0.0_f32; ncol];
        detach_scoped(py, || {
            let out_slice = VfeSliceMut::F32(&mut buf);
            if axis_first {
                verints_level_major_batch(pinte_s, klevout, klevin, pin_s, ncol, &cfg, out_slice)
            } else {
                verints_batch(pinte_s, klevout, klevin, pin_s, ncol, &cfg, out_slice)
            }
        })
        .map_err(error_to_py)?;
        OwnedFloatVec::F32(buf)
    } else {
        let mut buf = vec![0.0_f64; ncol];
        detach_scoped(py, || {
            let out_slice = VfeSliceMut::F64(&mut buf);
            if axis_first {
                verints_level_major_batch(pinte_s, klevout, klevin, pin_s, ncol, &cfg, out_slice)
            } else {
                verints_batch(pinte_s, klevout, klevin, pin_s, ncol, &cfg, out_slice)
            }
        })
        .map_err(error_to_py)?;
        OwnedFloatVec::F64(buf)
    };

    Ok(into_pyarray_float_1d(py, out))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VfeConfig>()?;
    m.add_function(wrap_pyfunction!(vfe_verderfe, m)?)?;
    m.add_function(wrap_pyfunction!(vfe_verints, m)?)?;
    Ok(())
}
