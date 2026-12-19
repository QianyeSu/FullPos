//! Native-precision (`f32`/`f64`) PyO3 bindings for OpenIFS CY50R1 upper-level
//! `DIAG_TURB` turbulence EDR and 3-layer `SUEDRD` / `TYPES_FPCAT` multi-level EDR.

use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::FullposFloat;
use fullpos_physics::turbulence_edr::{
    diagnose_multilayer_edr_batch, diagnose_upper_level_edr_batch, CatIndexCurve,
    DiagTurbClimatology, DiagTurbResolution, LowLevelWindInput, MultiLayerCatIndices,
    MultiLayerEdrConstants as RustMultiLayerEdrConstants, PressureLevels, UpperConvectiveGwdInput,
    UpperF3dInput, UpperGradKinematicsInput, UpperLevelEdrConstants as RustUpperLevelEdrConstants,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d, borrow_nd_c, dispatch_f32_f64, extract_mapping_items, extract_opt_f64,
    extract_opt_f64_array, extract_opt_fixed_vec, extract_opt_nonneg_usize, into_pyarray_dyn,
    unknown_key_err, value_err, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_one, borrow_req_shaped, box_dict,
    extract_opt_bool, py_const_overrides, py_const_to_dict, require_opt_arg, slices_of,
};

// ---------------------------------------------------------------------------
// Shared Constants Binding Helpers
// ---------------------------------------------------------------------------

fn extract_constants_or_mapping<'py, T, R>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    to_inner: fn(&T) -> R,
    is_default: fn(&R) -> bool,
    parse_mapping: fn(Python<'py>, &Bound<'py, PyAny>) -> PyResult<R>,
) -> PyResult<Option<R>>
where
    T: pyo3::PyClass,
    R: Copy,
{
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(bound) = val.extract::<PyRef<'_, T>>() {
        let inner = to_inner(&bound);
        return Ok((!is_default(&inner)).then_some(inner));
    }
    let parsed = parse_mapping(py, val)?;
    Ok((!is_default(&parsed)).then_some(parsed))
}

fn format_constants_repr(
    cls_name: &str,
    is_default: bool,
    overrides: Bound<'_, PyDict>,
) -> PyResult<String> {
    if is_default {
        return Ok(format!("{cls_name}()"));
    }
    let mut parts = Vec::with_capacity(overrides.len());
    for (k, v) in overrides.iter() {
        let ks: String = k.extract()?;
        let vs: String = v.repr()?.extract()?;
        parts.push(format!("{ks}={vs}"));
    }
    Ok(format!("{cls_name}({})", parts.join(", ")))
}

// ---------------------------------------------------------------------------
// UpperLevelEdrConstants (`DIAG_TURB`)
// ---------------------------------------------------------------------------

const UPPER_F64_FIELDS: &[&str] = &[
    "c1",
    "c2",
    "c_eps",
    "diss_exp",
    "cgwd_exp",
    "cat_scale",
    "ellrod_scale",
    "edr_cap",
    "orog_max_m",
    "orog_std_min_m",
    "cgwd_heat_threshold",
    "cgwd_heat_offset",
    "cgwd_tke_max",
    "ellrod_ri_floor",
    "ellrod_ri_num",
    "f3d_deltheta_min",
    "p_ref_pa",
    "sev_sigma_obs",
    "sev_sigma_mod",
    "sev_mu_obs",
    "sev_mu_mod",
];

fn upper_f64_slot<'a>(c: &'a mut RustUpperLevelEdrConstants, key: &str) -> Option<&'a mut f64> {
    match key {
        "c1" => Some(&mut c.c1),
        "c2" => Some(&mut c.c2),
        "c_eps" => Some(&mut c.c_eps),
        "diss_exp" => Some(&mut c.diss_exp),
        "cgwd_exp" => Some(&mut c.cgwd_exp),
        "cat_scale" => Some(&mut c.cat_scale),
        "ellrod_scale" => Some(&mut c.ellrod_scale),
        "edr_cap" => Some(&mut c.edr_cap),
        "orog_max_m" => Some(&mut c.orog_max_m),
        "orog_std_min_m" => Some(&mut c.orog_std_min_m),
        "cgwd_heat_threshold" => Some(&mut c.cgwd_heat_threshold),
        "cgwd_heat_offset" => Some(&mut c.cgwd_heat_offset),
        "cgwd_tke_max" => Some(&mut c.cgwd_tke_max),
        "ellrod_ri_floor" => Some(&mut c.ellrod_ri_floor),
        "ellrod_ri_num" => Some(&mut c.ellrod_ri_num),
        "f3d_deltheta_min" => Some(&mut c.f3d_deltheta_min),
        "p_ref_pa" => Some(&mut c.p_ref_pa),
        "sev_sigma_obs" => Some(&mut c.sev_sigma_obs),
        "sev_sigma_mod" => Some(&mut c.sev_sigma_mod),
        "sev_mu_obs" => Some(&mut c.sev_mu_obs),
        "sev_mu_mod" => Some(&mut c.sev_mu_mod),
        _ => None,
    }
}

fn upper_f64_vals(c: &RustUpperLevelEdrConstants) -> [f64; 21] {
    [
        c.c1,
        c.c2,
        c.c_eps,
        c.diss_exp,
        c.cgwd_exp,
        c.cat_scale,
        c.ellrod_scale,
        c.edr_cap,
        c.orog_max_m,
        c.orog_std_min_m,
        c.cgwd_heat_threshold,
        c.cgwd_heat_offset,
        c.cgwd_tke_max,
        c.ellrod_ri_floor,
        c.ellrod_ri_num,
        c.f3d_deltheta_min,
        c.p_ref_pa,
        c.sev_sigma_obs,
        c.sev_sigma_mod,
        c.sev_mu_obs,
        c.sev_mu_mod,
    ]
}

fn parse_climatology(s: &str) -> PyResult<DiagTurbClimatology> {
    match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "ko_bechtold_2024" | "kobechtold2024" | "ko2024" | "2024" => {
            Ok(DiagTurbClimatology::KoBechtold2024)
        }
        "sharman_2017" | "sharman2017" | "sharman" | "2017" => Ok(DiagTurbClimatology::Sharman2017),
        other => Err(PyValueError::new_err(format!(
            "unknown climatology {other:?}; expected 'ko_bechtold_2024' or 'sharman_2017'"
        ))),
    }
}

fn parse_resolution(s: &str) -> PyResult<DiagTurbResolution> {
    match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "tco1279" | "1279" => Ok(DiagTurbResolution::Tco1279),
        "tco639" | "639" => Ok(DiagTurbResolution::Tco639),
        other => Err(PyValueError::new_err(format!(
            "unknown resolution {other:?}; expected 'tco1279' or 'tco639'"
        ))),
    }
}

fn parse_upper_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustUpperLevelEdrConstants> {
    let mut inner = RustUpperLevelEdrConstants::default();
    let mut allowed = Vec::with_capacity(UPPER_F64_FIELDS.len() + 2);
    allowed.extend_from_slice(UPPER_F64_FIELDS);
    allowed.extend_from_slice(&["ev", "sd"]);

    let items = extract_mapping_items(py, mapping, "UpperLevelEdrConstants")?;
    let mut seen = vec![false; allowed.len()];
    for (k, v) in items {
        let Some(pos) = allowed.iter().position(|&f| f == k.as_str()) else {
            return Err(unknown_key_err("UpperLevelEdrConstants", &k, &allowed));
        };
        if seen[pos] {
            return Err(PyValueError::new_err(format!(
                "duplicate UpperLevelEdrConstants field {k:?}"
            )));
        }
        seen[pos] = true;
        match k.as_str() {
            "ev" => {
                if let Some(arr) = extract_opt_f64_array::<5>(Some(&v), "ev")? {
                    inner.ev = arr;
                }
            }
            "sd" => {
                if let Some(arr) = extract_opt_f64_array::<5>(Some(&v), "sd")? {
                    inner.sd = arr;
                }
            }
            _ => {
                let slot = upper_f64_slot(&mut inner, &k).ok_or_else(|| {
                    value_err(format!("unknown UpperLevelEdrConstants field {k:?}"))
                })?;
                if let Some(val) = extract_opt_f64(Some(&v), &k)? {
                    *slot = val;
                }
            }
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(inner)
}

pub(crate) fn extract_upper_edr_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustUpperLevelEdrConstants>> {
    extract_constants_or_mapping::<UpperLevelEdrConstants, RustUpperLevelEdrConstants>(
        py,
        obj,
        |b| b.inner,
        RustUpperLevelEdrConstants::is_default,
        parse_upper_mapping,
    )
}

/// Immutable, validated OpenIFS CY50R1 `DIAG_TURB` upper-level EDR constants.
#[pyclass(frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct UpperLevelEdrConstants {
    pub(crate) inner: RustUpperLevelEdrConstants,
}

impl UpperLevelEdrConstants {
    fn apply_kwargs(
        mut inner: RustUpperLevelEdrConstants,
        scalars: &[Option<&Bound<'_, PyAny>>],
        ev: Option<&Bound<'_, PyAny>>,
        sd: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        for (&name, &opt) in UPPER_F64_FIELDS.iter().zip(scalars.iter()) {
            if let Some(v) = extract_opt_f64(opt, name)? {
                let slot = upper_f64_slot(&mut inner, name).ok_or_else(|| {
                    value_err(format!("unknown UpperLevelEdrConstants field {name:?}"))
                })?;
                *slot = v;
            }
        }
        if let Some(arr) = extract_opt_f64_array::<5>(ev, "ev")? {
            inner.ev = arr;
        }
        if let Some(arr) = extract_opt_f64_array::<5>(sd, "sd")? {
            inner.sd = arr;
        }
        inner.validate().map_err(error_to_py)?;
        Ok(Self { inner })
    }
}

macro_rules! impl_upper_edr_pymethods {
    (scalars: [$($field:ident),+ $(,)?]) => {
        #[pymethods]
        impl UpperLevelEdrConstants {
            #[new]
            #[pyo3(signature = (
                *,
                $($field = None,)+
                ev = None,
                sd = None,
            ))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                $($field: Option<&Bound<'_, PyAny>>,)+
                ev: Option<&Bound<'_, PyAny>>,
                sd: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                Self::apply_kwargs(
                    RustUpperLevelEdrConstants::default(),
                    &[$($field),+],
                    ev,
                    sd,
                )
            }

            #[classmethod]
            #[pyo3(signature = (climatology="ko_bechtold_2024", resolution="tco1279"))]
            fn from_preset(
                _cls: &Bound<'_, pyo3::types::PyType>,
                climatology: &str,
                resolution: &str,
            ) -> PyResult<Self> {
                let clim = parse_climatology(climatology)?;
                let res = parse_resolution(resolution)?;
                let inner = RustUpperLevelEdrConstants::from_preset(clim, res);
                inner.validate().map_err(error_to_py)?;
                Ok(Self { inner })
            }

            #[classmethod]
            fn from_mapping(
                cls: &Bound<'_, pyo3::types::PyType>,
                mapping: &Bound<'_, PyAny>,
            ) -> PyResult<Self> {
                Ok(Self {
                    inner: parse_upper_mapping(cls.py(), mapping)?,
                })
            }

            $(
                #[getter]
                fn $field(&self) -> f64 {
                    self.inner.$field
                }
            )+

            #[getter]
            fn ev<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, self.inner.ev)
            }

            #[getter]
            fn sd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, self.inner.sd)
            }

            #[getter]
            fn zea<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                let (zea, _) = self.inner.resolve_mapping();
                PyTuple::new(py, zea)
            }

            #[getter]
            fn zb<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                let (_, zb) = self.inner.resolve_mapping();
                PyTuple::new(py, zb)
            }

            fn resolve_mapping<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyTuple>)> {
                let (zea, zb) = self.inner.resolve_mapping();
                Ok((PyTuple::new(py, zea)?, PyTuple::new(py, zb)?))
            }

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = py_const_to_dict(py, UPPER_F64_FIELDS, &upper_f64_vals(&self.inner))?;
                d.set_item("ev", PyTuple::new(py, self.inner.ev)?)?;
                d.set_item("sd", PyTuple::new(py, self.inner.sd)?)?;
                Ok(d)
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let def = RustUpperLevelEdrConstants::default();
                let d = py_const_overrides(
                    py,
                    UPPER_F64_FIELDS,
                    &upper_f64_vals(&self.inner),
                    &upper_f64_vals(&def),
                )?;
                if self.inner.ev != def.ev {
                    d.set_item("ev", PyTuple::new(py, self.inner.ev)?)?;
                }
                if self.inner.sd != def.sd {
                    d.set_item("sd", PyTuple::new(py, self.inner.sd)?)?;
                }
                Ok(d)
            }

            #[pyo3(signature = (
                *,
                $($field = None,)+
                ev = None,
                sd = None,
            ))]
            #[allow(clippy::too_many_arguments)]
            fn replace(
                &self,
                $($field: Option<&Bound<'_, PyAny>>,)+
                ev: Option<&Bound<'_, PyAny>>,
                sd: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                Self::apply_kwargs(
                    self.inner,
                    &[$($field),+],
                    ev,
                    sd,
                )
            }

            fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
                format_constants_repr(
                    "UpperLevelEdrConstants",
                    self.inner.is_default(),
                    self.overrides(py)?,
                )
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
                let from_mapping = slf.get_type().getattr("from_mapping")?;
                let args = PyTuple::new(py, [slf.borrow().to_dict(py)?.into_any()])?;
                PyTuple::new(py, [from_mapping, args.into_any()])
            }
        }
    };
}

impl_upper_edr_pymethods!(scalars: [
    c1, c2, c_eps, diss_exp, cgwd_exp, cat_scale, ellrod_scale, edr_cap,
    orog_max_m, orog_std_min_m, cgwd_heat_threshold, cgwd_heat_offset, cgwd_tke_max,
    ellrod_ri_floor, ellrod_ri_num, f3d_deltheta_min, p_ref_pa,
    sev_sigma_obs, sev_sigma_mod, sev_mu_obs, sev_mu_mod
]);

// ---------------------------------------------------------------------------
// MultiLayerEdrConstants (`SUEDRD` / `TYPES_FPCAT`)
// ---------------------------------------------------------------------------

const MULTI_F64_FIELDS: &[&str] = &[
    "p_high_top_pa",
    "p_high_med_pa",
    "p_med_low_pa",
    "p_delta_pa",
    "max_low_height_m",
    "bvf_threshold",
    "ri_threshold",
];

const CURVE_NAMES: [&str; 8] = [
    "dfr", "edr", "tke", "invritw", "vvsq", "wnd", "dut", "edrdc",
];

fn multi_f64_vals(c: &RustMultiLayerEdrConstants) -> [f64; 7] {
    [
        c.p_high_top_pa,
        c.p_high_med_pa,
        c.p_med_low_pa,
        c.p_delta_pa,
        c.max_low_height_m,
        c.bvf_threshold,
        c.ri_threshold,
    ]
}

fn curve_slot<'a>(
    c: &'a mut RustMultiLayerEdrConstants,
    name: &str,
) -> Option<&'a mut CatIndexCurve> {
    match name {
        "dfr" => Some(&mut c.dfr),
        "edr" => Some(&mut c.edr),
        "tke" => Some(&mut c.tke),
        "invritw" => Some(&mut c.invritw),
        "vvsq" => Some(&mut c.vvsq),
        "wnd" => Some(&mut c.wnd),
        "dut" => Some(&mut c.dut),
        "edrdc" => Some(&mut c.edrdc),
        _ => None,
    }
}

fn curve_ref<'a>(c: &'a RustMultiLayerEdrConstants, name: &str) -> &'a CatIndexCurve {
    match name {
        "dfr" => &c.dfr,
        "edr" => &c.edr,
        "tke" => &c.tke,
        "invritw" => &c.invritw,
        "vvsq" => &c.vvsq,
        "wnd" => &c.wnd,
        "dut" => &c.dut,
        "edrdc" => &c.edrdc,
        _ => unreachable!("known curve"),
    }
}

#[inline(never)]
fn extract_opt_bool_array3(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<[bool; 3]>> {
    let Some(vec) = extract_opt_fixed_vec(obj, field, 3, "bool", |item| {
        extract_opt_bool(Some(item), field)?
            .ok_or_else(|| PyTypeError::new_err(format!("{field} element must be a bool")))
    })?
    else {
        return Ok(None);
    };
    Ok(Some([vec[0], vec[1], vec[2]]))
}

fn curve_to_dict<'py>(py: Python<'py>, curve: &CatIndexCurve) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("delta", PyTuple::new(py, curve.delta)?)?;
    d.set_item("ratio", PyTuple::new(py, curve.ratio)?)?;
    d.set_item("combine", PyTuple::new(py, curve.combine)?)?;
    d.set_item("convert_edr", curve.convert_edr)?;
    Ok(d)
}

fn apply_curve_mapping(
    py: Python<'_>,
    curve: &mut CatIndexCurve,
    name: &str,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<()> {
    const CURVE_FIELDS: &[&str] = &["delta", "ratio", "combine", "convert_edr"];
    let items = extract_mapping_items(py, mapping, name)?;
    let mut seen = [false; 4];
    for (k, v) in items {
        let Some(pos) = CURVE_FIELDS.iter().position(|&f| f == k.as_str()) else {
            return Err(unknown_key_err(name, &k, CURVE_FIELDS));
        };
        if seen[pos] {
            return Err(PyValueError::new_err(format!(
                "duplicate {name} field {k:?}"
            )));
        }
        seen[pos] = true;
        match k.as_str() {
            "delta" => {
                if let Some(arr) = extract_opt_f64_array::<3>(Some(&v), &format!("{name}.delta"))? {
                    curve.delta = arr;
                }
            }
            "ratio" => {
                if let Some(arr) = extract_opt_f64_array::<3>(Some(&v), &format!("{name}.ratio"))? {
                    curve.ratio = arr;
                }
            }
            "combine" => {
                if let Some(arr) = extract_opt_bool_array3(Some(&v), &format!("{name}.combine"))? {
                    curve.combine = arr;
                }
            }
            "convert_edr" => {
                if let Some(b) = extract_opt_bool(Some(&v), &format!("{name}.convert_edr"))? {
                    curve.convert_edr = b;
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

fn allowed_multi_keys() -> Vec<String> {
    let mut keys: Vec<String> = MULTI_F64_FIELDS.iter().map(|s| (*s).to_string()).collect();
    keys.push("convert_edr_all".to_string());
    for &c in &CURVE_NAMES {
        keys.push(c.to_string());
        for suffix in ["delta", "ratio", "combine", "convert_edr"] {
            keys.push(format!("{c}_{suffix}"));
        }
    }
    keys
}

macro_rules! assign_multi_f64_kv {
    ($inner:expr, $key:expr, $val:expr, [$($field:ident),+ $(,)?]) => {
        match $key {
            $(
                stringify!($field) => {
                    if let Some(v) = extract_opt_f64(Some($val), $key)? {
                        $inner.$field = v;
                    }
                    return Ok(());
                }
            )+
            _ => {}
        }
    };
}

fn apply_multi_kv(
    py: Python<'_>,
    inner: &mut RustMultiLayerEdrConstants,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    assign_multi_f64_kv!(
        inner,
        key,
        val,
        [
            p_high_top_pa,
            p_high_med_pa,
            p_med_low_pa,
            p_delta_pa,
            max_low_height_m,
            bvf_threshold,
            ri_threshold
        ]
    );
    if key == "convert_edr_all" {
        if let Some(b) = extract_opt_bool(Some(val), key)? {
            inner.convert_edr_all = b;
        }
        return Ok(());
    }
    if let Some(curve) = curve_slot(inner, key) {
        if !val.is_none() {
            apply_curve_mapping(py, curve, key, val)?;
        }
        return Ok(());
    }
    for &c_name in &CURVE_NAMES {
        if let Some(rest) = key.strip_prefix(c_name).and_then(|s| s.strip_prefix('_')) {
            let curve = curve_slot(inner, c_name).ok_or_else(|| {
                value_err(format!("unknown MultiLayerEdrConstants curve {c_name:?}"))
            })?;
            match rest {
                "delta" => {
                    if let Some(arr) = extract_opt_f64_array::<3>(Some(val), key)? {
                        curve.delta = arr;
                    }
                    return Ok(());
                }
                "ratio" => {
                    if let Some(arr) = extract_opt_f64_array::<3>(Some(val), key)? {
                        curve.ratio = arr;
                    }
                    return Ok(());
                }
                "combine" => {
                    if let Some(arr) = extract_opt_bool_array3(Some(val), key)? {
                        curve.combine = arr;
                    }
                    return Ok(());
                }
                "convert_edr" => {
                    if let Some(b) = extract_opt_bool(Some(val), key)? {
                        curve.convert_edr = b;
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
    }
    let allowed = allowed_multi_keys();
    let allowed_refs: Vec<&str> = allowed.iter().map(String::as_str).collect();
    Err(unknown_key_err(
        "MultiLayerEdrConstants",
        key,
        &allowed_refs,
    ))
}

fn parse_multi_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustMultiLayerEdrConstants> {
    let mut inner = RustMultiLayerEdrConstants::default();
    let items = extract_mapping_items(py, mapping, "MultiLayerEdrConstants")?;
    let mut seen = std::collections::HashSet::new();
    for (k, v) in items {
        if !seen.insert(k.clone()) {
            return Err(PyValueError::new_err(format!(
                "duplicate MultiLayerEdrConstants field {k:?}"
            )));
        }
        apply_multi_kv(py, &mut inner, &k, &v)?;
    }
    inner.validate().map_err(error_to_py)?;
    Ok(inner)
}

pub(crate) fn extract_multilayer_edr_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustMultiLayerEdrConstants>> {
    extract_constants_or_mapping::<MultiLayerEdrConstants, RustMultiLayerEdrConstants>(
        py,
        obj,
        |b| b.inner,
        RustMultiLayerEdrConstants::is_default,
        parse_multi_mapping,
    )
}

/// Immutable, validated OpenIFS CY50R1 `SUEDRD` / `TYPES_FPCAT` 3-layer EDR constants.
#[pyclass(frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MultiLayerEdrConstants {
    pub(crate) inner: RustMultiLayerEdrConstants,
}

impl MultiLayerEdrConstants {
    fn apply_args(
        py: Python<'_>,
        mut inner: RustMultiLayerEdrConstants,
        named: &[(&str, Option<&Bound<'_, PyAny>>)],
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        for &(name, opt) in named {
            if let Some(val) = opt {
                apply_multi_kv(py, &mut inner, name, val)?;
            }
        }
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let ks: String = k.extract().map_err(|_| {
                    PyTypeError::new_err("MultiLayerEdrConstants keyword names must be strings")
                })?;
                apply_multi_kv(py, &mut inner, &ks, &v)?;
            }
        }
        inner.validate().map_err(error_to_py)?;
        Ok(Self { inner })
    }
}

macro_rules! impl_multi_edr_pymethods {
    (
        f64_scalars: [$($sfield:ident),+ $(,)?],
        curves: [$($curve:ident, $delta:ident, $ratio:ident, $combine:ident, $conv:ident);+ $(;)?]
    ) => {
        #[pymethods]
        impl MultiLayerEdrConstants {
            #[new]
            #[pyo3(signature = (
                *,
                $($sfield = None,)+
                convert_edr_all = None,
                $($curve = None,)+
                **kwargs
            ))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                py: Python<'_>,
                $($sfield: Option<&Bound<'_, PyAny>>,)+
                convert_edr_all: Option<&Bound<'_, PyAny>>,
                $($curve: Option<&Bound<'_, PyAny>>,)+
                kwargs: Option<&Bound<'_, PyDict>>,
            ) -> PyResult<Self> {
                Self::apply_args(
                    py,
                    RustMultiLayerEdrConstants::default(),
                    &[
                        $((stringify!($sfield), $sfield),)+
                        ("convert_edr_all", convert_edr_all),
                        $((stringify!($curve), $curve),)+
                    ],
                    kwargs,
                )
            }

            #[classmethod]
            fn from_mapping(
                cls: &Bound<'_, pyo3::types::PyType>,
                mapping: &Bound<'_, PyAny>,
            ) -> PyResult<Self> {
                Ok(Self {
                    inner: parse_multi_mapping(cls.py(), mapping)?,
                })
            }

            $(
                #[getter]
                fn $sfield(&self) -> f64 {
                    self.inner.$sfield
                }
            )+

            #[getter]
            fn convert_edr_all(&self) -> bool {
                self.inner.convert_edr_all
            }

            $(
                #[getter]
                fn $curve<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                    curve_to_dict(py, &self.inner.$curve)
                }
                #[getter]
                fn $delta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                    PyTuple::new(py, self.inner.$curve.delta)
                }
                #[getter]
                fn $ratio<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                    PyTuple::new(py, self.inner.$curve.ratio)
                }
                #[getter]
                fn $combine<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                    PyTuple::new(py, self.inner.$curve.combine)
                }
                #[getter]
                fn $conv(&self) -> bool {
                    self.inner.$curve.convert_edr
                }
            )+

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = py_const_to_dict(py, MULTI_F64_FIELDS, &multi_f64_vals(&self.inner))?;
                d.set_item("convert_edr_all", self.inner.convert_edr_all)?;
                for &c in &CURVE_NAMES {
                    d.set_item(c, curve_to_dict(py, curve_ref(&self.inner, c))?)?;
                }
                Ok(d)
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let def = RustMultiLayerEdrConstants::default();
                let d = py_const_overrides(
                    py,
                    MULTI_F64_FIELDS,
                    &multi_f64_vals(&self.inner),
                    &multi_f64_vals(&def),
                )?;
                if self.inner.convert_edr_all != def.convert_edr_all {
                    d.set_item("convert_edr_all", self.inner.convert_edr_all)?;
                }
                for &c in &CURVE_NAMES {
                    let cur = curve_ref(&self.inner, c);
                    let base = curve_ref(&def, c);
                    if cur.delta != base.delta {
                        d.set_item(format!("{c}_delta"), PyTuple::new(py, cur.delta)?)?;
                    }
                    if cur.ratio != base.ratio {
                        d.set_item(format!("{c}_ratio"), PyTuple::new(py, cur.ratio)?)?;
                    }
                    if cur.combine != base.combine {
                        d.set_item(format!("{c}_combine"), PyTuple::new(py, cur.combine)?)?;
                    }
                    if cur.convert_edr != base.convert_edr {
                        d.set_item(format!("{c}_convert_edr"), cur.convert_edr)?;
                    }
                }
                Ok(d)
            }

            #[pyo3(signature = (
                *,
                $($sfield = None,)+
                convert_edr_all = None,
                $($curve = None,)+
                **kwargs
            ))]
            #[allow(clippy::too_many_arguments)]
            fn replace(
                &self,
                py: Python<'_>,
                $($sfield: Option<&Bound<'_, PyAny>>,)+
                convert_edr_all: Option<&Bound<'_, PyAny>>,
                $($curve: Option<&Bound<'_, PyAny>>,)+
                kwargs: Option<&Bound<'_, PyDict>>,
            ) -> PyResult<Self> {
                Self::apply_args(
                    py,
                    self.inner,
                    &[
                        $((stringify!($sfield), $sfield),)+
                        ("convert_edr_all", convert_edr_all),
                        $((stringify!($curve), $curve),)+
                    ],
                    kwargs,
                )
            }

            fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
                format_constants_repr(
                    "MultiLayerEdrConstants",
                    self.inner.is_default(),
                    self.overrides(py)?,
                )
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
                let from_mapping = slf.get_type().getattr("from_mapping")?;
                let args = PyTuple::new(py, [slf.borrow().to_dict(py)?.into_any()])?;
                PyTuple::new(py, [from_mapping, args.into_any()])
            }
        }
    };
}

impl_multi_edr_pymethods!(
    f64_scalars: [
        p_high_top_pa,
        p_high_med_pa,
        p_med_low_pa,
        p_delta_pa,
        max_low_height_m,
        bvf_threshold,
        ri_threshold
    ],
    curves: [
        dfr, dfr_delta, dfr_ratio, dfr_combine, dfr_convert_edr;
        edr, edr_delta, edr_ratio, edr_combine, edr_convert_edr;
        tke, tke_delta, tke_ratio, tke_combine, tke_convert_edr;
        invritw, invritw_delta, invritw_ratio, invritw_combine, invritw_convert_edr;
        vvsq, vvsq_delta, vvsq_ratio, vvsq_combine, vvsq_convert_edr;
        wnd, wnd_delta, wnd_ratio, wnd_combine, wnd_convert_edr;
        dut, dut_delta, dut_ratio, dut_combine, dut_convert_edr;
        edrdc, edrdc_delta, edrdc_ratio, edrdc_combine, edrdc_convert_edr
    ]
);

// ---------------------------------------------------------------------------
// Native-precision PyO3 Entrypoints
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_upper_level_edr_typed<'py, T: FfiFloat + FullposFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    tend_udif: &Bound<'py, PyAny>,
    tend_vdif: &Bound<'py, PyAny>,
    tenogw_u: &Bound<'py, PyAny>,
    tenogw_v: &Bound<'py, PyAny>,
    disscu: &Bound<'py, PyAny>,
    k_top_u: usize,
    compute_ellrod: bool,
    severe_turb_opt: bool,
    need_grad: bool,
    f3d_active: bool,
    has_gwd: bool,
    grad_opts: [Option<&Bound<'py, PyAny>>; 7],
    ri: Option<&Bound<'py, PyAny>>,
    dtdx: Option<&Bound<'py, PyAny>>,
    dtdy: Option<&Bound<'py, PyAny>>,
    orog: Option<&Bound<'py, PyAny>>,
    orog_std: Option<&Bound<'py, PyAny>>,
    k950_u: Option<usize>,
    k850_u: Option<usize>,
    uv_low: Option<&Bound<'py, PyAny>>,
    k_type: Option<&Bound<'py, PyAny>>,
    k_launch: Option<&Bound<'py, PyAny>>,
    k_heat_top: Option<&Bound<'py, PyAny>>,
    k_heat_bot: Option<&Bound<'py, PyAny>>,
    tend_t: Option<&Bound<'py, PyAny>>,
    paph: Option<&Bound<'py, PyAny>>,
    tc: Option<&ThermodynamicConstants>,
    ec: Option<&RustUpperLevelEdrConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, req_bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("u", u),
            ("v", v),
            ("tend_udif", tend_udif),
            ("tend_vdif", tend_vdif),
            ("tenogw_u", tenogw_u),
            ("tenogw_v", tenogw_v),
            ("disscu", disscu),
        ],
    )?;
    let req_s = slices_of(&req_bufs);

    let grad_bufs = if need_grad {
        let names = ["t", "p", "geom", "dudx", "dvdx", "vor", "div"];
        let mut items = Vec::with_capacity(names.len());
        for (name, opt) in names.into_iter().zip(grad_opts) {
            let obj = opt.filter(|v| !v.is_none()).ok_or_else(|| {
                value_err(format!(
                    "{name} is required when compute_ellrod or dtdx/dtdy is enabled"
                ))
            })?;
            items.push((name, obj));
        }
        Some(borrow_req_shaped::<T>(py, &items, &[nlev, ncol])?)
    } else {
        None
    };

    let ri_buf = if compute_ellrod {
        borrow_opt_typed::<T>(py, &[("ri", ri)], &[nlev, ncol])?
            .into_iter()
            .next()
            .flatten()
    } else {
        None
    };

    let f3d_bufs = if f3d_active {
        let dx = require_opt_arg(dtdx, "dtdx is required for f3d")?;
        let dy = require_opt_arg(dtdy, "dtdy is required for f3d")?;
        let or = require_opt_arg(orog, "orog is required for f3d")?;
        let os = require_opt_arg(orog_std, "orog_std is required for f3d")?;
        let dtd_bufs = borrow_req_shaped::<T>(py, &[("dtdx", dx), ("dtdy", dy)], &[nlev, ncol])?;
        let orog_b = borrow_req_one::<T>(py, "orog", or, &[ncol])?;
        let orog_std_b = borrow_req_one::<T>(py, "orog_std", os, &[ncol])?;
        let uv_low_b = match uv_low.filter(|v| !v.is_none()) {
            Some(uv) => Some(borrow_req_one::<T>(py, "uv_low", uv, &[ncol])?),
            None => None,
        };
        Some((dtd_bufs, orog_b, orog_std_b, uv_low_b))
    } else {
        None
    };

    let gwd_bufs = if has_gwd {
        let kt_obj = require_opt_arg(k_type, "k_type is required for GWD")?;
        let kt = borrow_1d::<i32>(py, kt_obj, "k_type", "int32")?;
        if kt.len() != ncol {
            return Err(value_err(format!(
                "k_type length {} does not match ncol {ncol}",
                kt.len()
            )));
        }
        let kl = extract_opt_nonneg_usize(k_launch, "k_launch")?
            .ok_or_else(|| value_err("k_launch is required for GWD".to_owned()))?;
        let kht = extract_opt_nonneg_usize(k_heat_top, "k_heat_top")?
            .ok_or_else(|| value_err("k_heat_top is required for GWD".to_owned()))?;
        let khb = extract_opt_nonneg_usize(k_heat_bot, "k_heat_bot")?
            .ok_or_else(|| value_err("k_heat_bot is required for GWD".to_owned()))?;
        let tt_obj = require_opt_arg(tend_t, "tend_t is required for GWD")?;
        let ph_obj = require_opt_arg(paph, "paph is required for GWD")?;
        let tt = borrow_req_one::<T>(py, "tend_t", tt_obj, &[nlev, ncol])?;
        let ph = borrow_req_one::<T>(py, "paph", ph_obj, &[nlev + 1, ncol])?;
        Some((kt, kl, kht, khb, tt, ph))
    } else {
        None
    };

    let grad_slices = grad_bufs.as_ref().map(|b| slices_of(b));
    let grad_in = grad_slices.as_ref().map(|g| UpperGradKinematicsInput {
        t: g[0],
        p: g[1],
        geom: g[2],
        dudx: g[3],
        dvdx: g[4],
        vor: g[5],
        div: g[6],
    });
    let ri_slice = ri_buf.as_ref().map(|b| b.as_slice());
    let f3d_slices = f3d_bufs.as_ref().map(|(dtd, or, os, uvl)| {
        (
            slices_of(dtd),
            or.as_slice(),
            os.as_slice(),
            uvl.as_ref().map(|b| b.as_slice()),
        )
    });
    let f3d_in = f3d_slices.as_ref().map(|(ds, or, os, uvl)| UpperF3dInput {
        dtdx: ds[0],
        dtdy: ds[1],
        orog: or,
        orog_std: os,
        low_wind: match (k950_u, k850_u, *uvl) {
            (Some(k9), Some(k8), None) => LowLevelWindInput::Levels {
                k_950: k9,
                k_850: k8,
            },
            (None, None, Some(uvl)) => LowLevelWindInput::UvLow(uvl),
            _ => unreachable!("validated low_wind"),
        },
    });
    let gwd_in = gwd_bufs
        .as_ref()
        .map(|(kt, kl, kht, khb, tt, ph)| UpperConvectiveGwdInput {
            k_type: kt.as_slice(),
            k_launch: *kl,
            k_heat_top: *kht,
            k_heat_bot: *khb,
            tend_t: tt.as_slice(),
            paph: ph.as_slice(),
        });

    let res = detach_scoped(py, || {
        diagnose_upper_level_edr_batch::<T>(
            req_s[0],
            req_s[1],
            req_s[2],
            req_s[3],
            req_s[4],
            req_s[5],
            req_s[6],
            nlev,
            ncol,
            k_top_u,
            compute_ellrod,
            severe_turb_opt,
            grad_in.as_ref(),
            ri_slice,
            f3d_in.as_ref(),
            gwd_in.as_ref(),
            tc,
            ec,
        )
    })
    .map_err(error_to_py)?;

    let mut entries = vec![("edr_cat", res.edr_cat), ("edr_mwt", res.edr_mwt)];
    if let Some(el1) = res.ellrod1 {
        entries.push(("ellrod1", el1));
    }
    if let Some(edr_el) = res.edr_ellrod {
        entries.push(("edr_ellrod", edr_el));
    }
    if let Some(f3) = res.f3d_abs {
        entries.push(("f3d_abs", f3));
    }
    box_dict(py, entries, &[nlev, ncol])
}

/// Diagnose OpenIFS CY50R1 `DIAG_TURB` upper-level CAT and MWT turbulence EDR.
#[pyfunction]
#[pyo3(signature = (
    u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu,
    *,
    k_top=None,
    compute_ellrod=false,
    severe_turb_opt=false,
    t=None,
    p=None,
    geom=None,
    dudx=None,
    dvdx=None,
    vor=None,
    div=None,
    ri=None,
    dtdx=None,
    dtdy=None,
    orog=None,
    orog_std=None,
    k_950=None,
    k_850=None,
    uv_low=None,
    k_type=None,
    k_launch=None,
    k_heat_top=None,
    k_heat_bot=None,
    tend_t=None,
    paph=None,
    constants=None,
    edr_constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_upper_level_edr<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    tend_udif: &Bound<'py, PyAny>,
    tend_vdif: &Bound<'py, PyAny>,
    tenogw_u: &Bound<'py, PyAny>,
    tenogw_v: &Bound<'py, PyAny>,
    disscu: &Bound<'py, PyAny>,
    k_top: Option<&Bound<'py, PyAny>>,
    compute_ellrod: bool,
    severe_turb_opt: bool,
    t: Option<&Bound<'py, PyAny>>,
    p: Option<&Bound<'py, PyAny>>,
    geom: Option<&Bound<'py, PyAny>>,
    dudx: Option<&Bound<'py, PyAny>>,
    dvdx: Option<&Bound<'py, PyAny>>,
    vor: Option<&Bound<'py, PyAny>>,
    div: Option<&Bound<'py, PyAny>>,
    ri: Option<&Bound<'py, PyAny>>,
    dtdx: Option<&Bound<'py, PyAny>>,
    dtdy: Option<&Bound<'py, PyAny>>,
    orog: Option<&Bound<'py, PyAny>>,
    orog_std: Option<&Bound<'py, PyAny>>,
    k_950: Option<&Bound<'py, PyAny>>,
    k_850: Option<&Bound<'py, PyAny>>,
    uv_low: Option<&Bound<'py, PyAny>>,
    k_type: Option<&Bound<'py, PyAny>>,
    k_launch: Option<&Bound<'py, PyAny>>,
    k_heat_top: Option<&Bound<'py, PyAny>>,
    k_heat_bot: Option<&Bound<'py, PyAny>>,
    tend_t: Option<&Bound<'py, PyAny>>,
    paph: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    edr_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let k_top_u = extract_opt_nonneg_usize(k_top, "k_top")?.unwrap_or(0);
    let tc = extract_constants(py, constants)?;
    let ec = extract_upper_edr_constants(py, edr_constants)?;

    let f3d_active = dtdx.is_some_and(|v| !v.is_none()) || dtdy.is_some_and(|v| !v.is_none());
    if f3d_active && (dtdx.is_none_or(|v| v.is_none()) || dtdy.is_none_or(|v| v.is_none())) {
        return Err(PyValueError::new_err(
            "dtdx and dtdy must both be provided together",
        ));
    }

    let gwd_present = [
        k_type.is_some_and(|v| !v.is_none()),
        k_launch.is_some_and(|v| !v.is_none()),
        k_heat_top.is_some_and(|v| !v.is_none()),
        k_heat_bot.is_some_and(|v| !v.is_none()),
        tend_t.is_some_and(|v| !v.is_none()),
        paph.is_some_and(|v| !v.is_none()),
    ];
    let has_gwd = if gwd_present.iter().all(|&b| !b) {
        false
    } else if gwd_present.iter().all(|&b| b) {
        true
    } else {
        return Err(PyValueError::new_err(
            "convective GWD inputs (k_type, k_launch, k_heat_top, k_heat_bot, tend_t, paph) must all be provided together",
        ));
    };

    let need_grad = compute_ellrod || f3d_active;
    let grad_opts = [t, p, geom, dudx, dvdx, vor, div];
    if need_grad && grad_opts.iter().any(|o| o.is_none_or(|v| v.is_none())) {
        return Err(PyValueError::new_err(
            "t, p, geom, dudx, dvdx, vor, and div are required when compute_ellrod or dtdx/dtdy is enabled",
        ));
    }

    let k950_u = extract_opt_nonneg_usize(k_950, "k_950")?;
    let k850_u = extract_opt_nonneg_usize(k_850, "k_850")?;
    if k950_u.is_some() != k850_u.is_some() {
        return Err(PyValueError::new_err(
            "k_950 and k_850 must both be provided together",
        ));
    }
    let has_uv_low = uv_low.is_some_and(|v| !v.is_none());
    if k950_u.is_some() && has_uv_low {
        return Err(PyValueError::new_err(
            "specify either (k_950, k_850) or uv_low, not both",
        ));
    }
    if f3d_active
        && (orog.is_none_or(|v| v.is_none())
            || orog_std.is_none_or(|v| v.is_none())
            || (k950_u.is_none() && !has_uv_low))
    {
        return Err(PyValueError::new_err(
            "f3d requires orog, orog_std, and either (k_950, k_850) or uv_low",
        ));
    }

    let use_f32 = all_f32(
        py,
        &[u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu],
        &[
            t, p, geom, dudx, dvdx, vor, div, ri, dtdx, dtdy, orog, orog_std, uv_low, tend_t, paph,
        ],
    );

    dispatch_f32_f64!(
        use_f32,
        run_upper_level_edr_typed,
        (
            py,
            u,
            v,
            tend_udif,
            tend_vdif,
            tenogw_u,
            tenogw_v,
            disscu,
            k_top_u,
            compute_ellrod,
            severe_turb_opt,
            need_grad,
            f3d_active,
            has_gwd,
            grad_opts,
            ri,
            dtdx,
            dtdy,
            orog,
            orog_std,
            k950_u,
            k850_u,
            uv_low,
            k_type,
            k_launch,
            k_heat_top,
            k_heat_bot,
            tend_t,
            paph,
            tc.as_ref(),
            ec.as_ref()
        )
    )
}

fn run_multilayer_edr_typed<'py, T: FfiFloat + FullposFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    active_objs: &[(&str, &Bound<'py, PyAny>)],
    cfg: Option<&RustMultiLayerEdrConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, active_bufs) = borrow_2d_cols::<T>(py, active_objs)?;
    let p_buf = borrow_nd_c::<T>(py, pressure, "pressure", T::DTYPE_NAME)?;
    let p_is_1d = match p_buf.shape() {
        [pl] if *pl == nlev => true,
        [pl, pc] if *pl == nlev && *pc == ncol => false,
        other => {
            return Err(value_err(format!(
                "pressure shape {other:?} does not match expected ({nlev},) or ({nlev}, {ncol})"
            )));
        }
    };

    let active_slices = slices_of(&active_bufs);
    let named_slices: Vec<(&str, &[T])> = active_objs
        .iter()
        .zip(active_slices.iter())
        .map(|(&(name, _), &s)| (name, s))
        .collect();

    let find_slice = |target: &str| -> Option<&[T]> {
        named_slices
            .iter()
            .find(|&&(n, _)| n == target)
            .map(|&(_, s)| s)
    };

    let p_levels = if p_is_1d {
        PressureLevels::Uniform1D(p_buf.as_slice())
    } else {
        PressureLevels::Full2D(p_buf.as_slice())
    };
    let indices = MultiLayerCatIndices {
        dfr: find_slice("dfr"),
        edr: find_slice("edr"),
        tke: find_slice("tke"),
        invritw: find_slice("invritw"),
        vvsq: find_slice("vvsq"),
        wnd: find_slice("wnd"),
        dut: find_slice("dut"),
    };

    let res = detach_scoped(py, || {
        diagnose_multilayer_edr_batch::<T>(p_levels, &indices, nlev, ncol, cfg)
    })
    .map_err(error_to_py)?;

    let dict = box_dict(
        py,
        vec![
            ("edrdc_high", res.edrdc_high),
            ("edrdc_medium", res.edrdc_medium),
            ("edrdc_low", res.edrdc_low),
        ],
        &[ncol],
    )?;
    dict.set_item("edrdc", into_pyarray_dyn(py, res.edrdc, &[nlev, ncol])?)?;
    Ok(dict)
}

/// Diagnose OpenIFS CY50R1 `SUEDRD` / `TYPES_FPCAT` 3-layer multi-level CAT EDR.
#[pyfunction]
#[pyo3(signature = (
    pressure,
    *,
    dfr=None,
    edr=None,
    tke=None,
    invritw=None,
    vvsq=None,
    wnd=None,
    dut=None,
    constants=None
))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_multilayer_edr<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    dfr: Option<&Bound<'py, PyAny>>,
    edr: Option<&Bound<'py, PyAny>>,
    tke: Option<&Bound<'py, PyAny>>,
    invritw: Option<&Bound<'py, PyAny>>,
    vvsq: Option<&Bound<'py, PyAny>>,
    wnd: Option<&Bound<'py, PyAny>>,
    dut: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = extract_multilayer_edr_constants(py, constants)?;
    let opt_pairs: [(&str, Option<&Bound<'py, PyAny>>); 7] = [
        ("dfr", dfr),
        ("edr", edr),
        ("tke", tke),
        ("invritw", invritw),
        ("vvsq", vvsq),
        ("wnd", wnd),
        ("dut", dut),
    ];

    let active_objs: Vec<(&str, &Bound<'py, PyAny>)> = opt_pairs
        .iter()
        .filter_map(|&(name, opt)| opt.filter(|v| !v.is_none()).map(|obj| (name, obj)))
        .collect();
    if active_objs.is_empty() {
        return Err(PyValueError::new_err(
            "physics_diagnose_multilayer_edr requires at least one of dfr, edr, tke, invritw, vvsq, wnd, or dut",
        ));
    }

    let use_f32 = all_f32(py, &[pressure], &[dfr, edr, tke, invritw, vvsq, wnd, dut]);
    dispatch_f32_f64!(
        use_f32,
        run_multilayer_edr_typed,
        (py, pressure, &active_objs, cfg.as_ref())
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<UpperLevelEdrConstants>()?;
    m.add_class::<MultiLayerEdrConstants>()?;
    m.add_function(wrap_pyfunction!(physics_diagnose_upper_level_edr, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_multilayer_edr, m)?)?;
    Ok(())
}
