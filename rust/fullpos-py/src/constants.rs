//! PyO3 bindings and fast-path coercion for [`fullpos_core::ThermodynamicConstants`].

use std::collections::HashSet;

use fullpos_core::ThermodynamicConstants as RustThermodynamicConstants;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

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

fn field_pairs(c: &RustThermodynamicConstants) -> [(&'static str, f64); 19] {
    [
        ("rd", c.rd),
        ("rv", c.rv),
        ("retv", c.retv),
        ("g", c.g),
        ("cp_dry", c.cp_dry),
        ("cp_vapor", c.cp_vapor),
        ("c_liquid", c.c_liquid),
        ("lv", c.lv),
        ("t_ref", c.t_ref),
        ("top_pressure", c.top_pressure),
        ("standard_surface_pressure", c.standard_surface_pressure),
        ("es_triple_point", c.es_triple_point),
        ("r3les", c.r3les),
        ("r4les", c.r4les),
        ("r3ies", c.r3ies),
        ("r4ies", c.r4ies),
        ("rtice_offset", c.rtice_offset),
        ("bolton_lcl_t_offset", c.bolton_lcl_t_offset),
        ("bolton_lcl_denom", c.bolton_lcl_denom),
    ]
}

fn parse_mapping_to_rust(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustThermodynamicConstants> {
    let items = extract_mapping_items(py, mapping, "ThermodynamicConstants")?;

    let mut seen: HashSet<&'static str> = HashSet::with_capacity(FIELD_NAMES.len());
    let mut rd = None;
    let mut rv = None;
    let mut retv = None;
    let mut g = None;
    let mut cp_dry = None;
    let mut cp_vapor = None;
    let mut c_liquid = None;
    let mut lv = None;
    let mut t_ref = None;
    let mut top_pressure = None;
    let mut standard_surface_pressure = None;
    let mut es_triple_point = None;
    let mut r3les = None;
    let mut r4les = None;
    let mut r3ies = None;
    let mut r4ies = None;
    let mut rtice_offset = None;
    let mut bolton_lcl_t_offset = None;
    let mut bolton_lcl_denom = None;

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
            "top_pressure" => ("top_pressure", &mut top_pressure),
            "standard_surface_pressure" => {
                ("standard_surface_pressure", &mut standard_surface_pressure)
            }
            "es_triple_point" => ("es_triple_point", &mut es_triple_point),
            "r3les" => ("r3les", &mut r3les),
            "r4les" => ("r4les", &mut r4les),
            "r3ies" => ("r3ies", &mut r3ies),
            "r4ies" => ("r4ies", &mut r4ies),
            "rtice_offset" => ("rtice_offset", &mut rtice_offset),
            "bolton_lcl_t_offset" => ("bolton_lcl_t_offset", &mut bolton_lcl_t_offset),
            "bolton_lcl_denom" => ("bolton_lcl_denom", &mut bolton_lcl_denom),
            _ => {
                return Err(unknown_key_err("ThermodynamicConstants", &k, &FIELD_NAMES));
            }
        };
        if !seen.insert(slot.0) {
            return Err(PyValueError::new_err(format!(
                "duplicate ThermodynamicConstants field {k:?}"
            )));
        }
        *slot.1 = extract_opt_f64(Some(&v), slot.0)?;
    }

    RustThermodynamicConstants::from_overrides_extended(
        rd,
        rv,
        retv,
        g,
        cp_dry,
        cp_vapor,
        c_liquid,
        lv,
        t_ref,
        top_pressure,
        standard_surface_pressure,
        es_triple_point,
        r3les,
        r4les,
        r3ies,
        r4ies,
        rtice_offset,
        bolton_lcl_t_offset,
        bolton_lcl_denom,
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
        t_ref=None,
        top_pressure=None,
        standard_surface_pressure=None,
        es_triple_point=None,
        r3les=None,
        r4les=None,
        r3ies=None,
        r4ies=None,
        rtice_offset=None,
        bolton_lcl_t_offset=None,
        bolton_lcl_denom=None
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
        top_pressure: Option<&Bound<'_, PyAny>>,
        standard_surface_pressure: Option<&Bound<'_, PyAny>>,
        es_triple_point: Option<&Bound<'_, PyAny>>,
        r3les: Option<&Bound<'_, PyAny>>,
        r4les: Option<&Bound<'_, PyAny>>,
        r3ies: Option<&Bound<'_, PyAny>>,
        r4ies: Option<&Bound<'_, PyAny>>,
        rtice_offset: Option<&Bound<'_, PyAny>>,
        bolton_lcl_t_offset: Option<&Bound<'_, PyAny>>,
        bolton_lcl_denom: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = RustThermodynamicConstants::from_overrides_extended(
            extract_opt_f64(rd, "rd")?,
            extract_opt_f64(rv, "rv")?,
            extract_opt_f64(retv, "retv")?,
            extract_opt_f64(g, "g")?,
            extract_opt_f64(cp_dry, "cp_dry")?,
            extract_opt_f64(cp_vapor, "cp_vapor")?,
            extract_opt_f64(c_liquid, "c_liquid")?,
            extract_opt_f64(lv, "lv")?,
            extract_opt_f64(t_ref, "t_ref")?,
            extract_opt_f64(top_pressure, "top_pressure")?,
            extract_opt_f64(standard_surface_pressure, "standard_surface_pressure")?,
            extract_opt_f64(es_triple_point, "es_triple_point")?,
            extract_opt_f64(r3les, "r3les")?,
            extract_opt_f64(r4les, "r4les")?,
            extract_opt_f64(r3ies, "r3ies")?,
            extract_opt_f64(r4ies, "r4ies")?,
            extract_opt_f64(rtice_offset, "rtice_offset")?,
            extract_opt_f64(bolton_lcl_t_offset, "bolton_lcl_t_offset")?,
            extract_opt_f64(bolton_lcl_denom, "bolton_lcl_denom")?,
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
        let d = PyDict::new(py);
        for (name, val) in field_pairs(&self.inner) {
            d.set_item(name, val)?;
        }
        Ok(d)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustThermodynamicConstants::default();
        let d = PyDict::new(py);
        for ((name, val), (_, def_val)) in
            field_pairs(&self.inner).into_iter().zip(field_pairs(&def))
        {
            if val != def_val {
                d.set_item(name, val)?;
            }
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
        t_ref=None,
        top_pressure=None,
        standard_surface_pressure=None,
        es_triple_point=None,
        r3les=None,
        r4les=None,
        r3ies=None,
        r4ies=None,
        rtice_offset=None,
        bolton_lcl_t_offset=None,
        bolton_lcl_denom=None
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
        top_pressure: Option<&Bound<'_, PyAny>>,
        standard_surface_pressure: Option<&Bound<'_, PyAny>>,
        es_triple_point: Option<&Bound<'_, PyAny>>,
        r3les: Option<&Bound<'_, PyAny>>,
        r4les: Option<&Bound<'_, PyAny>>,
        r3ies: Option<&Bound<'_, PyAny>>,
        r4ies: Option<&Bound<'_, PyAny>>,
        rtice_offset: Option<&Bound<'_, PyAny>>,
        bolton_lcl_t_offset: Option<&Bound<'_, PyAny>>,
        bolton_lcl_denom: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let new_rd = extract_opt_f64(rd, "rd")?;
        let new_rv = extract_opt_f64(rv, "rv")?;
        let new_retv = extract_opt_f64(retv, "retv")?;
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
        let inner = RustThermodynamicConstants::from_overrides_extended(
            Some(final_rd),
            Some(final_rv),
            effective_retv,
            Some(extract_opt_f64(g, "g")?.unwrap_or(self.inner.g)),
            Some(extract_opt_f64(cp_dry, "cp_dry")?.unwrap_or(self.inner.cp_dry)),
            Some(extract_opt_f64(cp_vapor, "cp_vapor")?.unwrap_or(self.inner.cp_vapor)),
            Some(extract_opt_f64(c_liquid, "c_liquid")?.unwrap_or(self.inner.c_liquid)),
            Some(extract_opt_f64(lv, "lv")?.unwrap_or(self.inner.lv)),
            Some(extract_opt_f64(t_ref, "t_ref")?.unwrap_or(self.inner.t_ref)),
            Some(extract_opt_f64(top_pressure, "top_pressure")?.unwrap_or(self.inner.top_pressure)),
            Some(
                extract_opt_f64(standard_surface_pressure, "standard_surface_pressure")?
                    .unwrap_or(self.inner.standard_surface_pressure),
            ),
            Some(
                extract_opt_f64(es_triple_point, "es_triple_point")?
                    .unwrap_or(self.inner.es_triple_point),
            ),
            Some(extract_opt_f64(r3les, "r3les")?.unwrap_or(self.inner.r3les)),
            Some(extract_opt_f64(r4les, "r4les")?.unwrap_or(self.inner.r4les)),
            Some(extract_opt_f64(r3ies, "r3ies")?.unwrap_or(self.inner.r3ies)),
            Some(extract_opt_f64(r4ies, "r4ies")?.unwrap_or(self.inner.r4ies)),
            Some(extract_opt_f64(rtice_offset, "rtice_offset")?.unwrap_or(self.inner.rtice_offset)),
            Some(
                extract_opt_f64(bolton_lcl_t_offset, "bolton_lcl_t_offset")?
                    .unwrap_or(self.inner.bolton_lcl_t_offset),
            ),
            Some(
                extract_opt_f64(bolton_lcl_denom, "bolton_lcl_denom")?
                    .unwrap_or(self.inner.bolton_lcl_denom),
            ),
        )
        .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        if self.inner.is_default() {
            return "ThermodynamicConstants()".to_string();
        }
        let def = RustThermodynamicConstants::default();
        let parts: Vec<String> = field_pairs(&self.inner)
            .into_iter()
            .zip(field_pairs(&def))
            .filter_map(|((name, val), (_, def_val))| {
                (val != def_val).then(|| format!("{name}={val:?}"))
            })
            .collect();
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
