//! PyO3 bindings and fast-path coercion for [`fullpos_core::ThermodynamicConstants`].

use fullpos_core::ThermodynamicConstants as RustThermodynamicConstants;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::const_desc::{
    py_const_eq_opt, py_const_overrides_f64, py_const_reduce, py_const_repr_f64,
    py_const_to_dict_f64, unexpected_kwarg_err,
};
use crate::error_to_py;
use crate::ffi::{extract_mapping_items, extract_opt_f64, unknown_key_err};

const FIELD_NAMES: [&str; 19] = [
    "rd",
    "rv",
    "retv",
    "g",
    "cp_dry",
    "cp_vapor",
    "c_liquid",
    "lv",
    "t_ref",
    "top_pressure",
    "standard_surface_pressure",
    "es_triple_point",
    "r3les",
    "r4les",
    "r3ies",
    "r4ies",
    "rtice_offset",
    "bolton_lcl_t_offset",
    "bolton_lcl_denom",
];

fn field_vals(c: &RustThermodynamicConstants) -> [f64; 19] {
    [
        c.rd,
        c.rv,
        c.retv,
        c.g,
        c.cp_dry,
        c.cp_vapor,
        c.c_liquid,
        c.lv,
        c.t_ref,
        c.top_pressure,
        c.standard_surface_pressure,
        c.es_triple_point,
        c.r3les,
        c.r4les,
        c.r3ies,
        c.r4ies,
        c.rtice_offset,
        c.bolton_lcl_t_offset,
        c.bolton_lcl_denom,
    ]
}

fn from_opt_array(v: [Option<f64>; 19]) -> PyResult<RustThermodynamicConstants> {
    RustThermodynamicConstants::from_overrides_extended(
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13],
        v[14], v[15], v[16], v[17], v[18],
    )
    .map_err(error_to_py)
}

fn parse_kwargs_to_opt(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<[Option<f64>; 19]> {
    let mut vals = [None; 19];
    let Some(dict) = kwargs else {
        return Ok(vals);
    };
    for (k_obj, v_obj) in dict.iter() {
        let k: String = k_obj.extract()?;
        let Some(idx) = FIELD_NAMES.iter().position(|&f| f == k.as_str()) else {
            return Err(unexpected_kwarg_err("ThermodynamicConstants", &k));
        };
        vals[idx] = extract_opt_f64(Some(&v_obj), FIELD_NAMES[idx])?;
    }
    Ok(vals)
}

fn parse_mapping_to_rust(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustThermodynamicConstants> {
    let items = extract_mapping_items(py, mapping, "ThermodynamicConstants")?;
    let mut seen = [false; 19];
    let mut vals = [None; 19];

    for (k, v) in items {
        let Some(idx) = FIELD_NAMES.iter().position(|&f| f == k.as_str()) else {
            return Err(unknown_key_err("ThermodynamicConstants", &k, &FIELD_NAMES));
        };
        if seen[idx] {
            return Err(PyValueError::new_err(format!(
                "duplicate ThermodynamicConstants field {k:?}"
            )));
        }
        seen[idx] = true;
        vals[idx] = extract_opt_f64(Some(&v), FIELD_NAMES[idx])?;
    }

    from_opt_array(vals)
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
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let inner = from_opt_array(parse_kwargs_to_opt(kwargs)?)?;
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
    fn top_pressure(&self) -> f64 {
        self.inner.top_pressure
    }

    #[getter]
    fn standard_surface_pressure(&self) -> f64 {
        self.inner.standard_surface_pressure
    }

    #[getter]
    fn es_triple_point(&self) -> f64 {
        self.inner.es_triple_point
    }

    #[getter]
    fn r3les(&self) -> f64 {
        self.inner.r3les
    }

    #[getter]
    fn r4les(&self) -> f64 {
        self.inner.r4les
    }

    #[getter]
    fn r3ies(&self) -> f64 {
        self.inner.r3ies
    }

    #[getter]
    fn r4ies(&self) -> f64 {
        self.inner.r4ies
    }

    #[getter]
    fn rtice_offset(&self) -> f64 {
        self.inner.rtice_offset
    }

    #[getter]
    fn bolton_lcl_t_offset(&self) -> f64 {
        self.inner.bolton_lcl_t_offset
    }

    #[getter]
    fn bolton_lcl_denom(&self) -> f64 {
        self.inner.bolton_lcl_denom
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
        py_const_to_dict_f64(py, &FIELD_NAMES, &field_vals(&self.inner))
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustThermodynamicConstants::default();
        py_const_overrides_f64(
            py,
            &FIELD_NAMES,
            &field_vals(&self.inner),
            &field_vals(&def),
        )
    }

    #[pyo3(signature = (**kwargs))]
    fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let parsed = parse_kwargs_to_opt(kwargs)?;
        let cur = field_vals(&self.inner);
        let new_rd = parsed[0];
        let new_rv = parsed[1];
        let new_retv = parsed[2];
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
        let mut merged = [None; 19];
        merged[0] = Some(new_rd.unwrap_or(cur[0]));
        merged[1] = Some(new_rv.unwrap_or(cur[1]));
        merged[2] = effective_retv;
        for i in 3..19 {
            merged[i] = Some(parsed[i].unwrap_or(cur[i]));
        }
        let inner = from_opt_array(merged)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        let def = RustThermodynamicConstants::default();
        py_const_repr_f64(
            "ThermodynamicConstants",
            self.inner.is_default(),
            &FIELD_NAMES,
            &field_vals(&self.inner),
            &field_vals(&def),
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        py_const_eq_opt(
            other.py(),
            other
                .extract::<PyRef<'_, Self>>()
                .ok()
                .map(|rhs| self.inner == rhs.inner),
        )
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let dict = slf.borrow().to_dict(slf.py())?;
        py_const_reduce(&slf.get_type(), dict)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ThermodynamicConstants>()?;
    Ok(())
}
