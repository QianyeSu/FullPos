//! PyO3 bindings and fast-path coercion for [`fullpos_vertical::ThermodynamicConstants`].

use std::collections::HashSet;

use fullpos_vertical::ThermodynamicConstants as RustThermodynamicConstants;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyTuple};

use crate::error_to_py;

const FIELD_NAMES: [&str; 9] = [
    "rd", "rv", "retv", "g", "cp_dry", "cp_vapor", "c_liquid", "lv", "t_ref",
];

fn extract_opt_float(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<f64>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "ThermodynamicConstants.{name} must be a real float, got bool"
        )));
    }
    let f: f64 = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "ThermodynamicConstants.{name} must be a finite float, got {}",
            val.get_type()
                .name()
                .map(|s| s.to_string())
                .unwrap_or_else(|_| "object".to_string())
        ))
    })?;
    Ok(Some(f))
}

fn parse_mapping_to_rust(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustThermodynamicConstants> {
    let items: Vec<(String, Bound<'_, PyAny>)> = if let Ok(d) = mapping.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            let ks: String = k.extract().map_err(|_| {
                PyTypeError::new_err("ThermodynamicConstants mapping keys must be str")
            })?;
            out.push((ks, v));
        }
        out
    } else {
        let abc = py.import("collections.abc")?;
        let mapping_cls = abc.getattr("Mapping")?;
        if !mapping.is_instance(&mapping_cls)? {
            return Err(PyTypeError::new_err(format!(
                "constants must be a ThermodynamicConstants, Mapping[str, float], or None; got {}",
                mapping
                    .get_type()
                    .name()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|_| "object".to_string())
            )));
        }
        let items_obj = mapping.call_method0("items")?;
        let mut out = Vec::new();
        for pair in items_obj.try_iter()? {
            let pair = pair?;
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
            let ks: String = k.extract().map_err(|_| {
                PyTypeError::new_err("ThermodynamicConstants mapping keys must be str")
            })?;
            out.push((ks, v));
        }
        out
    };

    let mut seen: HashSet<&'static str> = HashSet::with_capacity(9);
    let mut rd = None;
    let mut rv = None;
    let mut retv = None;
    let mut g = None;
    let mut cp_dry = None;
    let mut cp_vapor = None;
    let mut c_liquid = None;
    let mut lv = None;
    let mut t_ref = None;

    for (k, v) in items {
        let slot: (&'static str, &mut Option<f64>) = match k.as_str() {
            "rd" => ("rd", &mut rd),
            "rv" => ("rv", &mut rv),
            "retv" => ("retv", &mut retv),
            "g" => ("g", &mut g),
            "cp_dry" => ("cp_dry", &mut cp_dry),
            "cp_vapor" => ("cp_vapor", &mut cp_vapor),
            "c_liquid" => ("c_liquid", &mut c_liquid),
            "lv" => ("lv", &mut lv),
            "t_ref" => ("t_ref", &mut t_ref),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown ThermodynamicConstants field {k:?}; expected one of {}",
                    FIELD_NAMES.join(", ")
                )));
            }
        };
        if !seen.insert(slot.0) {
            return Err(PyValueError::new_err(format!(
                "duplicate ThermodynamicConstants field {k:?}"
            )));
        }
        *slot.1 = extract_opt_float(Some(&v), slot.0)?;
    }

    RustThermodynamicConstants::from_overrides(
        rd, rv, retv, g, cp_dry, cp_vapor, c_liquid, lv, t_ref,
    )
    .map_err(error_to_py)
}

/// Extract optional thermodynamic constants for kernel bindings.
///
/// Returns `Ok(None)` when `obj` is `None` or equals the OpenIFS CY49R1 `YOMCST` default
/// bit-for-bit, preserving the zero-overhead default fast path.
pub(crate) fn extract_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustThermodynamicConstants>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if let Ok(tc) = val.extract::<PyRef<'_, ThermodynamicConstants>>() {
        if tc.inner.is_default() {
            return Ok(None);
        }
        return Ok(Some(tc.inner));
    }
    let parsed = parse_mapping_to_rust(py, val)?;
    if parsed.is_default() {
        Ok(None)
    } else {
        Ok(Some(parsed))
    }
}

/// Immutable, validated thermodynamic and gravitational constants (default = OpenIFS CY49R1 `YOMCST`).
#[pyclass(frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ThermodynamicConstants {
    pub(crate) inner: RustThermodynamicConstants,
}

#[pymethods]
impl ThermodynamicConstants {
    #[new]
    #[pyo3(signature = (
        *,
        rd=None,
        rv=None,
        retv=None,
        g=None,
        cp_dry=None,
        cp_vapor=None,
        c_liquid=None,
        lv=None,
        t_ref=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        rd: Option<&Bound<'_, PyAny>>,
        rv: Option<&Bound<'_, PyAny>>,
        retv: Option<&Bound<'_, PyAny>>,
        g: Option<&Bound<'_, PyAny>>,
        cp_dry: Option<&Bound<'_, PyAny>>,
        cp_vapor: Option<&Bound<'_, PyAny>>,
        c_liquid: Option<&Bound<'_, PyAny>>,
        lv: Option<&Bound<'_, PyAny>>,
        t_ref: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = RustThermodynamicConstants::from_overrides(
            extract_opt_float(rd, "rd")?,
            extract_opt_float(rv, "rv")?,
            extract_opt_float(retv, "retv")?,
            extract_opt_float(g, "g")?,
            extract_opt_float(cp_dry, "cp_dry")?,
            extract_opt_float(cp_vapor, "cp_vapor")?,
            extract_opt_float(c_liquid, "c_liquid")?,
            extract_opt_float(lv, "lv")?,
            extract_opt_float(t_ref, "t_ref")?,
        )
        .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let inner = parse_mapping_to_rust(cls.py(), mapping)?;
        Ok(Self { inner })
    }

    #[getter]
    fn rd(&self) -> f64 {
        self.inner.rd
    }

    #[getter]
    fn rv(&self) -> f64 {
        self.inner.rv
    }

    #[getter]
    fn retv(&self) -> f64 {
        self.inner.retv
    }

    #[getter]
    fn g(&self) -> f64 {
        self.inner.g
    }

    #[getter]
    fn cp_dry(&self) -> f64 {
        self.inner.cp_dry
    }

    #[getter]
    fn cp_vapor(&self) -> f64 {
        self.inner.cp_vapor
    }

    #[getter]
    fn c_liquid(&self) -> f64 {
        self.inner.c_liquid
    }

    #[getter]
    fn lv(&self) -> f64 {
        self.inner.lv
    }

    #[getter]
    fn t_ref(&self) -> f64 {
        self.inner.t_ref
    }

    #[getter]
    fn rkappa(&self) -> f64 {
        self.inner.rkappa()
    }

    #[getter]
    fn is_default(&self) -> bool {
        self.inner.is_default()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("rd", self.inner.rd)?;
        d.set_item("rv", self.inner.rv)?;
        d.set_item("retv", self.inner.retv)?;
        d.set_item("g", self.inner.g)?;
        d.set_item("cp_dry", self.inner.cp_dry)?;
        d.set_item("cp_vapor", self.inner.cp_vapor)?;
        d.set_item("c_liquid", self.inner.c_liquid)?;
        d.set_item("lv", self.inner.lv)?;
        d.set_item("t_ref", self.inner.t_ref)?;
        Ok(d)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustThermodynamicConstants::default();
        let d = PyDict::new(py);
        if self.inner.rd != def.rd {
            d.set_item("rd", self.inner.rd)?;
        }
        if self.inner.rv != def.rv {
            d.set_item("rv", self.inner.rv)?;
        }
        if self.inner.retv != def.retv {
            d.set_item("retv", self.inner.retv)?;
        }
        if self.inner.g != def.g {
            d.set_item("g", self.inner.g)?;
        }
        if self.inner.cp_dry != def.cp_dry {
            d.set_item("cp_dry", self.inner.cp_dry)?;
        }
        if self.inner.cp_vapor != def.cp_vapor {
            d.set_item("cp_vapor", self.inner.cp_vapor)?;
        }
        if self.inner.c_liquid != def.c_liquid {
            d.set_item("c_liquid", self.inner.c_liquid)?;
        }
        if self.inner.lv != def.lv {
            d.set_item("lv", self.inner.lv)?;
        }
        if self.inner.t_ref != def.t_ref {
            d.set_item("t_ref", self.inner.t_ref)?;
        }
        Ok(d)
    }

    #[pyo3(signature = (
        *,
        rd=None,
        rv=None,
        retv=None,
        g=None,
        cp_dry=None,
        cp_vapor=None,
        c_liquid=None,
        lv=None,
        t_ref=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn replace(
        &self,
        rd: Option<&Bound<'_, PyAny>>,
        rv: Option<&Bound<'_, PyAny>>,
        retv: Option<&Bound<'_, PyAny>>,
        g: Option<&Bound<'_, PyAny>>,
        cp_dry: Option<&Bound<'_, PyAny>>,
        cp_vapor: Option<&Bound<'_, PyAny>>,
        c_liquid: Option<&Bound<'_, PyAny>>,
        lv: Option<&Bound<'_, PyAny>>,
        t_ref: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let new_rd = extract_opt_float(rd, "rd")?;
        let new_rv = extract_opt_float(rv, "rv")?;
        let new_retv = extract_opt_float(retv, "retv")?;
        let final_rd = new_rd.unwrap_or(self.inner.rd);
        let final_rv = new_rv.unwrap_or(self.inner.rv);
        let was_derived_retv = self.inner.retv == (self.inner.rv / self.inner.rd - 1.0);
        let effective_retv = match new_retv {
            Some(v) => Some(v),
            None => {
                if (new_rd.is_some() || new_rv.is_some()) && was_derived_retv {
                    None
                } else {
                    Some(self.inner.retv)
                }
            }
        };
        let inner = RustThermodynamicConstants::from_overrides(
            Some(final_rd),
            Some(final_rv),
            effective_retv,
            Some(extract_opt_float(g, "g")?.unwrap_or(self.inner.g)),
            Some(extract_opt_float(cp_dry, "cp_dry")?.unwrap_or(self.inner.cp_dry)),
            Some(extract_opt_float(cp_vapor, "cp_vapor")?.unwrap_or(self.inner.cp_vapor)),
            Some(extract_opt_float(c_liquid, "c_liquid")?.unwrap_or(self.inner.c_liquid)),
            Some(extract_opt_float(lv, "lv")?.unwrap_or(self.inner.lv)),
            Some(extract_opt_float(t_ref, "t_ref")?.unwrap_or(self.inner.t_ref)),
        )
        .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        if self.inner.is_default() {
            return "ThermodynamicConstants()".to_string();
        }
        let def = RustThermodynamicConstants::default();
        let mut parts = Vec::new();
        if self.inner.rd != def.rd {
            parts.push(format!("rd={:?}", self.inner.rd));
        }
        if self.inner.rv != def.rv {
            parts.push(format!("rv={:?}", self.inner.rv));
        }
        if self.inner.retv != def.retv {
            parts.push(format!("retv={:?}", self.inner.retv));
        }
        if self.inner.g != def.g {
            parts.push(format!("g={:?}", self.inner.g));
        }
        if self.inner.cp_dry != def.cp_dry {
            parts.push(format!("cp_dry={:?}", self.inner.cp_dry));
        }
        if self.inner.cp_vapor != def.cp_vapor {
            parts.push(format!("cp_vapor={:?}", self.inner.cp_vapor));
        }
        if self.inner.c_liquid != def.c_liquid {
            parts.push(format!("c_liquid={:?}", self.inner.c_liquid));
        }
        if self.inner.lv != def.lv {
            parts.push(format!("lv={:?}", self.inner.lv));
        }
        if self.inner.t_ref != def.t_ref {
            parts.push(format!("t_ref={:?}", self.inner.t_ref));
        }
        format!("ThermodynamicConstants({})", parts.join(", "))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(rhs) = other.extract::<PyRef<'_, Self>>() {
            Ok((self.inner == rhs.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind())
        } else {
            Ok(py.NotImplemented())
        }
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let cls = slf.get_type();
        let from_mapping = cls.getattr("from_mapping")?;
        let d = slf.borrow().to_dict(py)?;
        let args = PyTuple::new(py, [d.into_any()])?;
        PyTuple::new(py, [from_mapping, args.into_any()])
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ThermodynamicConstants>()?;
    Ok(())
}
