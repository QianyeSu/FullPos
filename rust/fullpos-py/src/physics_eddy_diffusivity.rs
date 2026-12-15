//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY50R1 `FPEDRD_LL` low-level CAT EDR
//! and `VDFEXCU` upper-level / PBL vertical eddy diffusivity with stratospheric short-tail
//! diffusion.

use std::collections::HashSet;

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::convection::NO_LEVEL_U32;
use fullpos_physics::eddy_diffusivity::{
    diagnose_eddy_diffusivity_batch_with_constants, diagnose_low_level_edr_batch,
    EddyDiffusivityConstants as RustEddyDiffusivityConstants,
    LowLevelEdrConfig as RustLowLevelEdrConfig,
};
use fullpos_physics::surface_layer::SurfaceLayerConstants as RustSurfaceLayerConstants;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d, borrow_nd_c, dispatch_f32_f64, extract_mapping_items, extract_opt_f64,
    extract_opt_u64, into_pyarray_dyn, unknown_key_err, value_err, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::physics_convection::{borrow_req_elem, set_arrays};
use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, extract_opt_bool, extract_surface_constants,
    opt_slices_of, slices_of,
};

#[inline(never)]
fn extract_opt_u8(obj: Option<&Bound<'_, PyAny>>, field: &str) -> PyResult<Option<u8>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let u = extract_opt_u64(Some(val), field)?
        .ok_or_else(|| PyTypeError::new_err(format!("{field} must be a non-negative integer")))?;
    u8::try_from(u)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("{field} value {u} out of u8 range")))
}

fn mixed_repr<'py>(name: &str, is_default: bool, ov: Bound<'py, PyDict>) -> PyResult<String> {
    if is_default {
        return Ok(format!("{name}()"));
    }
    let mut parts = Vec::with_capacity(ov.len());
    for (k, v) in ov.iter() {
        let ks: String = k.extract()?;
        let vs: String = v.repr()?.extract()?;
        parts.push(format!("{ks}={vs}"));
    }
    Ok(format!("{name}({})", parts.join(", ")))
}

// ---------------------------------------------------------------------------
// LowLevelEdrConfig (`FPEDRD_LL`)
// ---------------------------------------------------------------------------

const EDR_LL_FIELDS: &[&str] = &[
    "max_height_m",
    "wnd_delta",
    "wnd_ratio",
    "combine_wind",
    "edr_delta",
    "edr_ratio",
    "combine_edr",
    "tke_delta",
    "tke_ratio",
    "combine_tke",
    "edrdc_delta",
    "edrdc_ratio",
    "convert_edrdc",
];

fn edr_ll_f64_mut<'a>(
    c: &'a mut RustLowLevelEdrConfig,
    key: &str,
) -> Option<(&'static str, &'a mut f64)> {
    match key {
        "max_height_m" => Some(("max_height_m", &mut c.max_height_m)),
        "wnd_delta" => Some(("wnd_delta", &mut c.wnd_delta)),
        "wnd_ratio" => Some(("wnd_ratio", &mut c.wnd_ratio)),
        "edr_delta" => Some(("edr_delta", &mut c.edr_delta)),
        "edr_ratio" => Some(("edr_ratio", &mut c.edr_ratio)),
        "tke_delta" => Some(("tke_delta", &mut c.tke_delta)),
        "tke_ratio" => Some(("tke_ratio", &mut c.tke_ratio)),
        "edrdc_delta" => Some(("edrdc_delta", &mut c.edrdc_delta)),
        "edrdc_ratio" => Some(("edrdc_ratio", &mut c.edrdc_ratio)),
        _ => None,
    }
}

fn edr_ll_bool_mut<'a>(
    c: &'a mut RustLowLevelEdrConfig,
    key: &str,
) -> Option<(&'static str, &'a mut bool)> {
    match key {
        "combine_wind" => Some(("combine_wind", &mut c.combine_wind)),
        "combine_edr" => Some(("combine_edr", &mut c.combine_edr)),
        "combine_tke" => Some(("combine_tke", &mut c.combine_tke)),
        "convert_edrdc" => Some(("convert_edrdc", &mut c.convert_edrdc)),
        _ => None,
    }
}

fn edr_ll_to_dict<'py>(
    py: Python<'py>,
    c: &RustLowLevelEdrConfig,
    only_overrides: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut cur = *c;
    let mut def = RustLowLevelEdrConfig::default();
    let d = PyDict::new(py);
    for &key in EDR_LL_FIELDS {
        if let Some((_, slot)) = edr_ll_f64_mut(&mut cur, key) {
            let (_, dslot) = edr_ll_f64_mut(&mut def, key).expect("known f64 field");
            if !only_overrides || *slot != *dslot {
                d.set_item(key, *slot)?;
            }
        } else if let Some((_, slot)) = edr_ll_bool_mut(&mut cur, key) {
            let (_, dslot) = edr_ll_bool_mut(&mut def, key).expect("known bool field");
            if !only_overrides || *slot != *dslot {
                d.set_item(key, *slot)?;
            }
        }
    }
    Ok(d)
}

fn set_edr_ll_field(
    inner: &mut RustLowLevelEdrConfig,
    key: &str,
    val: Option<&Bound<'_, PyAny>>,
) -> PyResult<&'static str> {
    if let Some((canon, slot)) = edr_ll_f64_mut(inner, key) {
        if let Some(parsed) = extract_opt_f64(val, canon)? {
            *slot = parsed;
        }
        return Ok(canon);
    }
    if let Some((canon, slot)) = edr_ll_bool_mut(inner, key) {
        if let Some(parsed) = extract_opt_bool(val, canon)? {
            *slot = parsed;
        }
        return Ok(canon);
    }
    Err(unknown_key_err("LowLevelEdrConfig", key, EDR_LL_FIELDS))
}

#[inline(never)]
fn parse_low_level_edr_config_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustLowLevelEdrConfig> {
    let items = extract_mapping_items(py, mapping, "LowLevelEdrConfig")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(EDR_LL_FIELDS.len());
    let mut inner = RustLowLevelEdrConfig::default();
    for (k, v) in items {
        let canon = set_edr_ll_field(&mut inner, &k, Some(&v))?;
        if !seen.insert(canon) {
            return Err(PyValueError::new_err(format!(
                "duplicate LowLevelEdrConfig field {k:?}"
            )));
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(inner)
}

fn apply_edr_ll_kwargs(
    mut inner: RustLowLevelEdrConfig,
    pairs: &[(&str, Option<&Bound<'_, PyAny>>)],
) -> PyResult<PyLowLevelEdrConfig> {
    for &(name, opt) in pairs {
        if opt.is_some() {
            set_edr_ll_field(&mut inner, name, opt)?;
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(PyLowLevelEdrConfig { inner })
}

/// Immutable, validated OpenIFS CY50R1 `FPEDRD_LL` (`SUEDRD` / `TYPES_FPCAT`) configuration.
#[pyclass(name = "LowLevelEdrConfig", frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PyLowLevelEdrConfig {
    pub(crate) inner: RustLowLevelEdrConfig,
}

#[pymethods]
impl PyLowLevelEdrConfig {
    #[new]
    #[pyo3(signature = (
        *,
        max_height_m=None,
        wnd_delta=None,
        wnd_ratio=None,
        combine_wind=None,
        edr_delta=None,
        edr_ratio=None,
        combine_edr=None,
        tke_delta=None,
        tke_ratio=None,
        combine_tke=None,
        edrdc_delta=None,
        edrdc_ratio=None,
        convert_edrdc=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_height_m: Option<&Bound<'_, PyAny>>,
        wnd_delta: Option<&Bound<'_, PyAny>>,
        wnd_ratio: Option<&Bound<'_, PyAny>>,
        combine_wind: Option<&Bound<'_, PyAny>>,
        edr_delta: Option<&Bound<'_, PyAny>>,
        edr_ratio: Option<&Bound<'_, PyAny>>,
        combine_edr: Option<&Bound<'_, PyAny>>,
        tke_delta: Option<&Bound<'_, PyAny>>,
        tke_ratio: Option<&Bound<'_, PyAny>>,
        combine_tke: Option<&Bound<'_, PyAny>>,
        edrdc_delta: Option<&Bound<'_, PyAny>>,
        edrdc_ratio: Option<&Bound<'_, PyAny>>,
        convert_edrdc: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        apply_edr_ll_kwargs(
            RustLowLevelEdrConfig::default(),
            &[
                ("max_height_m", max_height_m),
                ("wnd_delta", wnd_delta),
                ("wnd_ratio", wnd_ratio),
                ("combine_wind", combine_wind),
                ("edr_delta", edr_delta),
                ("edr_ratio", edr_ratio),
                ("combine_edr", combine_edr),
                ("tke_delta", tke_delta),
                ("tke_ratio", tke_ratio),
                ("combine_tke", combine_tke),
                ("edrdc_delta", edrdc_delta),
                ("edrdc_ratio", edrdc_ratio),
                ("convert_edrdc", convert_edrdc),
            ],
        )
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_low_level_edr_config_mapping(cls.py(), mapping)?,
        })
    }

    #[getter]
    fn max_height_m(&self) -> f64 {
        self.inner.max_height_m
    }
    #[getter]
    fn wnd_delta(&self) -> f64 {
        self.inner.wnd_delta
    }
    #[getter]
    fn wnd_ratio(&self) -> f64 {
        self.inner.wnd_ratio
    }
    #[getter]
    fn combine_wind(&self) -> bool {
        self.inner.combine_wind
    }
    #[getter]
    fn edr_delta(&self) -> f64 {
        self.inner.edr_delta
    }
    #[getter]
    fn edr_ratio(&self) -> f64 {
        self.inner.edr_ratio
    }
    #[getter]
    fn combine_edr(&self) -> bool {
        self.inner.combine_edr
    }
    #[getter]
    fn tke_delta(&self) -> f64 {
        self.inner.tke_delta
    }
    #[getter]
    fn tke_ratio(&self) -> f64 {
        self.inner.tke_ratio
    }
    #[getter]
    fn combine_tke(&self) -> bool {
        self.inner.combine_tke
    }
    #[getter]
    fn edrdc_delta(&self) -> f64 {
        self.inner.edrdc_delta
    }
    #[getter]
    fn edrdc_ratio(&self) -> f64 {
        self.inner.edrdc_ratio
    }
    #[getter]
    fn convert_edrdc(&self) -> bool {
        self.inner.convert_edrdc
    }
    #[getter]
    fn is_default(&self) -> bool {
        self.inner.is_default()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        edr_ll_to_dict(py, &self.inner, false)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        edr_ll_to_dict(py, &self.inner, true)
    }

    #[pyo3(signature = (
        *,
        max_height_m=None,
        wnd_delta=None,
        wnd_ratio=None,
        combine_wind=None,
        edr_delta=None,
        edr_ratio=None,
        combine_edr=None,
        tke_delta=None,
        tke_ratio=None,
        combine_tke=None,
        edrdc_delta=None,
        edrdc_ratio=None,
        convert_edrdc=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn replace(
        &self,
        max_height_m: Option<&Bound<'_, PyAny>>,
        wnd_delta: Option<&Bound<'_, PyAny>>,
        wnd_ratio: Option<&Bound<'_, PyAny>>,
        combine_wind: Option<&Bound<'_, PyAny>>,
        edr_delta: Option<&Bound<'_, PyAny>>,
        edr_ratio: Option<&Bound<'_, PyAny>>,
        combine_edr: Option<&Bound<'_, PyAny>>,
        tke_delta: Option<&Bound<'_, PyAny>>,
        tke_ratio: Option<&Bound<'_, PyAny>>,
        combine_tke: Option<&Bound<'_, PyAny>>,
        edrdc_delta: Option<&Bound<'_, PyAny>>,
        edrdc_ratio: Option<&Bound<'_, PyAny>>,
        convert_edrdc: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        apply_edr_ll_kwargs(
            self.inner,
            &[
                ("max_height_m", max_height_m),
                ("wnd_delta", wnd_delta),
                ("wnd_ratio", wnd_ratio),
                ("combine_wind", combine_wind),
                ("edr_delta", edr_delta),
                ("edr_ratio", edr_ratio),
                ("combine_edr", combine_edr),
                ("tke_delta", tke_delta),
                ("tke_ratio", tke_ratio),
                ("combine_tke", combine_tke),
                ("edrdc_delta", edrdc_delta),
                ("edrdc_ratio", edrdc_ratio),
                ("convert_edrdc", convert_edrdc),
            ],
        )
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let ov = edr_ll_to_dict(py, &self.inner, true)?;
        mixed_repr("LowLevelEdrConfig", self.inner.is_default(), ov)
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

fn extract_low_level_edr_config(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustLowLevelEdrConfig>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(bound) = val.extract::<PyRef<'_, PyLowLevelEdrConfig>>() {
        return Ok((!bound.inner.is_default()).then_some(bound.inner));
    }
    let parsed = parse_low_level_edr_config_mapping(py, val)?;
    Ok((!parsed.is_default()).then_some(parsed))
}

// ---------------------------------------------------------------------------
// EddyDiffusivityConstants (`VDFEXCU`)
// ---------------------------------------------------------------------------

const EDDY_ALL_FIELDS: &[&str] = &[
    "lrdiff_strato",
    "ndiff_strato",
    "truncate_ptrop_pa",
    "trop_press_diff_pa",
    "rdiff_strato_upper_pa",
    "strato_ri_crit",
    "strato_min_factor",
    "plam",
    "lmin_m",
    "lmax_stable_m",
    "zcb",
    "zcd",
    "zricri",
    "zentrsfc",
    "zentrrad",
    "k_max_m2_s",
    "rplrg",
    "rpldare",
    "troplev_n2_threshold",
    "troplev_p_min_pa",
    "troplev_p_max_pa",
    "zeps",
    "zdtv_min_k",
];

fn eddy_f64_mut<'a>(
    c: &'a mut RustEddyDiffusivityConstants,
    key: &str,
) -> Option<(&'static str, &'a mut f64)> {
    match key {
        "trop_press_diff_pa" => Some(("trop_press_diff_pa", &mut c.trop_press_diff_pa)),
        "rdiff_strato_upper_pa" => Some(("rdiff_strato_upper_pa", &mut c.rdiff_strato_upper_pa)),
        "strato_ri_crit" => Some(("strato_ri_crit", &mut c.strato_ri_crit)),
        "strato_min_factor" => Some(("strato_min_factor", &mut c.strato_min_factor)),
        "plam" => Some(("plam", &mut c.plam)),
        "lmin_m" => Some(("lmin_m", &mut c.lmin_m)),
        "lmax_stable_m" => Some(("lmax_stable_m", &mut c.lmax_stable_m)),
        "zcb" => Some(("zcb", &mut c.zcb)),
        "zcd" => Some(("zcd", &mut c.zcd)),
        "zricri" => Some(("zricri", &mut c.zricri)),
        "zentrsfc" => Some(("zentrsfc", &mut c.zentrsfc)),
        "zentrrad" => Some(("zentrrad", &mut c.zentrrad)),
        "k_max_m2_s" => Some(("k_max_m2_s", &mut c.k_max_m2_s)),
        "rplrg" => Some(("rplrg", &mut c.rplrg)),
        "rpldare" => Some(("rpldare", &mut c.rpldare)),
        "troplev_n2_threshold" => Some(("troplev_n2_threshold", &mut c.troplev_n2_threshold)),
        "troplev_p_min_pa" => Some(("troplev_p_min_pa", &mut c.troplev_p_min_pa)),
        "troplev_p_max_pa" => Some(("troplev_p_max_pa", &mut c.troplev_p_max_pa)),
        "zeps" => Some(("zeps", &mut c.zeps)),
        "zdtv_min_k" => Some(("zdtv_min_k", &mut c.zdtv_min_k)),
        _ => None,
    }
}

fn eddy_bool_mut<'a>(
    c: &'a mut RustEddyDiffusivityConstants,
    key: &str,
) -> Option<(&'static str, &'a mut bool)> {
    match key {
        "lrdiff_strato" => Some(("lrdiff_strato", &mut c.lrdiff_strato)),
        "truncate_ptrop_pa" => Some(("truncate_ptrop_pa", &mut c.truncate_ptrop_pa)),
        _ => None,
    }
}

#[inline(never)]
fn eddy_to_dict<'py>(
    py: Python<'py>,
    c: &RustEddyDiffusivityConstants,
    only_overrides: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut cur = *c;
    let mut def = RustEddyDiffusivityConstants::default();
    let d = PyDict::new(py);
    for &key in EDDY_ALL_FIELDS {
        if key == "ndiff_strato" {
            if !only_overrides || cur.ndiff_strato != def.ndiff_strato {
                d.set_item(key, cur.ndiff_strato)?;
            }
        } else if let Some((_, slot)) = eddy_f64_mut(&mut cur, key) {
            let (_, dslot) = eddy_f64_mut(&mut def, key).expect("known f64 field");
            if !only_overrides || *slot != *dslot {
                d.set_item(key, *slot)?;
            }
        } else if let Some((_, slot)) = eddy_bool_mut(&mut cur, key) {
            let (_, dslot) = eddy_bool_mut(&mut def, key).expect("known bool field");
            if !only_overrides || *slot != *dslot {
                d.set_item(key, *slot)?;
            }
        }
    }
    Ok(d)
}

fn set_eddy_field(
    inner: &mut RustEddyDiffusivityConstants,
    key: &str,
    val: Option<&Bound<'_, PyAny>>,
) -> PyResult<&'static str> {
    if key == "ndiff_strato" {
        if let Some(parsed) = extract_opt_u8(val, "ndiff_strato")? {
            inner.ndiff_strato = parsed;
        }
        return Ok("ndiff_strato");
    }
    if let Some((canon, slot)) = eddy_f64_mut(inner, key) {
        if let Some(parsed) = extract_opt_f64(val, canon)? {
            *slot = parsed;
        }
        return Ok(canon);
    }
    if let Some((canon, slot)) = eddy_bool_mut(inner, key) {
        if let Some(parsed) = extract_opt_bool(val, canon)? {
            *slot = parsed;
        }
        return Ok(canon);
    }
    Err(unknown_key_err(
        "EddyDiffusivityConstants",
        key,
        EDDY_ALL_FIELDS,
    ))
}

#[inline(never)]
fn parse_eddy_constants_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustEddyDiffusivityConstants> {
    let items = extract_mapping_items(py, mapping, "EddyDiffusivityConstants")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(EDDY_ALL_FIELDS.len());
    let mut inner = RustEddyDiffusivityConstants::default();
    for (k, v) in items {
        let canon = set_eddy_field(&mut inner, &k, Some(&v))?;
        if !seen.insert(canon) {
            return Err(PyValueError::new_err(format!(
                "duplicate EddyDiffusivityConstants field {k:?}"
            )));
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(inner)
}

#[inline(never)]
fn apply_eddy_kwargs(
    mut inner: RustEddyDiffusivityConstants,
    pairs: &[(&str, Option<&Bound<'_, PyAny>>)],
) -> PyResult<PyEddyDiffusivityConstants> {
    for &(name, opt) in pairs {
        if opt.is_some() {
            set_eddy_field(&mut inner, name, opt)?;
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(PyEddyDiffusivityConstants { inner })
}

/// Immutable, validated OpenIFS CY50R1 `VDFEXCU` / `SUGWD` vertical eddy diffusivity constants.
#[pyclass(
    name = "EddyDiffusivityConstants",
    frozen,
    module = "fullpos._fullpos_rs"
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PyEddyDiffusivityConstants {
    pub(crate) inner: RustEddyDiffusivityConstants,
}

#[pymethods]
impl PyEddyDiffusivityConstants {
    #[new]
    #[pyo3(signature = (
        *,
        lrdiff_strato=None,
        ndiff_strato=None,
        truncate_ptrop_pa=None,
        trop_press_diff_pa=None,
        rdiff_strato_upper_pa=None,
        strato_ri_crit=None,
        strato_min_factor=None,
        plam=None,
        lmin_m=None,
        lmax_stable_m=None,
        zcb=None,
        zcd=None,
        zricri=None,
        zentrsfc=None,
        zentrrad=None,
        k_max_m2_s=None,
        rplrg=None,
        rpldare=None,
        troplev_n2_threshold=None,
        troplev_p_min_pa=None,
        troplev_p_max_pa=None,
        zeps=None,
        zdtv_min_k=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        lrdiff_strato: Option<&Bound<'_, PyAny>>,
        ndiff_strato: Option<&Bound<'_, PyAny>>,
        truncate_ptrop_pa: Option<&Bound<'_, PyAny>>,
        trop_press_diff_pa: Option<&Bound<'_, PyAny>>,
        rdiff_strato_upper_pa: Option<&Bound<'_, PyAny>>,
        strato_ri_crit: Option<&Bound<'_, PyAny>>,
        strato_min_factor: Option<&Bound<'_, PyAny>>,
        plam: Option<&Bound<'_, PyAny>>,
        lmin_m: Option<&Bound<'_, PyAny>>,
        lmax_stable_m: Option<&Bound<'_, PyAny>>,
        zcb: Option<&Bound<'_, PyAny>>,
        zcd: Option<&Bound<'_, PyAny>>,
        zricri: Option<&Bound<'_, PyAny>>,
        zentrsfc: Option<&Bound<'_, PyAny>>,
        zentrrad: Option<&Bound<'_, PyAny>>,
        k_max_m2_s: Option<&Bound<'_, PyAny>>,
        rplrg: Option<&Bound<'_, PyAny>>,
        rpldare: Option<&Bound<'_, PyAny>>,
        troplev_n2_threshold: Option<&Bound<'_, PyAny>>,
        troplev_p_min_pa: Option<&Bound<'_, PyAny>>,
        troplev_p_max_pa: Option<&Bound<'_, PyAny>>,
        zeps: Option<&Bound<'_, PyAny>>,
        zdtv_min_k: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        apply_eddy_kwargs(
            RustEddyDiffusivityConstants::default(),
            &[
                ("lrdiff_strato", lrdiff_strato),
                ("ndiff_strato", ndiff_strato),
                ("truncate_ptrop_pa", truncate_ptrop_pa),
                ("trop_press_diff_pa", trop_press_diff_pa),
                ("rdiff_strato_upper_pa", rdiff_strato_upper_pa),
                ("strato_ri_crit", strato_ri_crit),
                ("strato_min_factor", strato_min_factor),
                ("plam", plam),
                ("lmin_m", lmin_m),
                ("lmax_stable_m", lmax_stable_m),
                ("zcb", zcb),
                ("zcd", zcd),
                ("zricri", zricri),
                ("zentrsfc", zentrsfc),
                ("zentrrad", zentrrad),
                ("k_max_m2_s", k_max_m2_s),
                ("rplrg", rplrg),
                ("rpldare", rpldare),
                ("troplev_n2_threshold", troplev_n2_threshold),
                ("troplev_p_min_pa", troplev_p_min_pa),
                ("troplev_p_max_pa", troplev_p_max_pa),
                ("zeps", zeps),
                ("zdtv_min_k", zdtv_min_k),
            ],
        )
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_eddy_constants_mapping(cls.py(), mapping)?,
        })
    }

    #[getter]
    fn lrdiff_strato(&self) -> bool {
        self.inner.lrdiff_strato
    }
    #[getter]
    fn ndiff_strato(&self) -> u8 {
        self.inner.ndiff_strato
    }
    #[getter]
    fn truncate_ptrop_pa(&self) -> bool {
        self.inner.truncate_ptrop_pa
    }
    #[getter]
    fn trop_press_diff_pa(&self) -> f64 {
        self.inner.trop_press_diff_pa
    }
    #[getter]
    fn rdiff_strato_upper_pa(&self) -> f64 {
        self.inner.rdiff_strato_upper_pa
    }
    #[getter]
    fn strato_ri_crit(&self) -> f64 {
        self.inner.strato_ri_crit
    }
    #[getter]
    fn strato_min_factor(&self) -> f64 {
        self.inner.strato_min_factor
    }
    #[getter]
    fn plam(&self) -> f64 {
        self.inner.plam
    }
    #[getter]
    fn lmin_m(&self) -> f64 {
        self.inner.lmin_m
    }
    #[getter]
    fn lmax_stable_m(&self) -> f64 {
        self.inner.lmax_stable_m
    }
    #[getter]
    fn zcb(&self) -> f64 {
        self.inner.zcb
    }
    #[getter]
    fn zcd(&self) -> f64 {
        self.inner.zcd
    }
    #[getter]
    fn zricri(&self) -> f64 {
        self.inner.zricri
    }
    #[getter]
    fn zentrsfc(&self) -> f64 {
        self.inner.zentrsfc
    }
    #[getter]
    fn zentrrad(&self) -> f64 {
        self.inner.zentrrad
    }
    #[getter]
    fn k_max_m2_s(&self) -> f64 {
        self.inner.k_max_m2_s
    }
    #[getter]
    fn rplrg(&self) -> f64 {
        self.inner.rplrg
    }
    #[getter]
    fn rpldare(&self) -> f64 {
        self.inner.rpldare
    }
    #[getter]
    fn troplev_n2_threshold(&self) -> f64 {
        self.inner.troplev_n2_threshold
    }
    #[getter]
    fn troplev_p_min_pa(&self) -> f64 {
        self.inner.troplev_p_min_pa
    }
    #[getter]
    fn troplev_p_max_pa(&self) -> f64 {
        self.inner.troplev_p_max_pa
    }
    #[getter]
    fn zeps(&self) -> f64 {
        self.inner.zeps
    }
    #[getter]
    fn zdtv_min_k(&self) -> f64 {
        self.inner.zdtv_min_k
    }
    #[getter]
    fn is_default(&self) -> bool {
        self.inner.is_default()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        eddy_to_dict(py, &self.inner, false)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        eddy_to_dict(py, &self.inner, true)
    }

    #[pyo3(signature = (
        *,
        lrdiff_strato=None,
        ndiff_strato=None,
        truncate_ptrop_pa=None,
        trop_press_diff_pa=None,
        rdiff_strato_upper_pa=None,
        strato_ri_crit=None,
        strato_min_factor=None,
        plam=None,
        lmin_m=None,
        lmax_stable_m=None,
        zcb=None,
        zcd=None,
        zricri=None,
        zentrsfc=None,
        zentrrad=None,
        k_max_m2_s=None,
        rplrg=None,
        rpldare=None,
        troplev_n2_threshold=None,
        troplev_p_min_pa=None,
        troplev_p_max_pa=None,
        zeps=None,
        zdtv_min_k=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn replace(
        &self,
        lrdiff_strato: Option<&Bound<'_, PyAny>>,
        ndiff_strato: Option<&Bound<'_, PyAny>>,
        truncate_ptrop_pa: Option<&Bound<'_, PyAny>>,
        trop_press_diff_pa: Option<&Bound<'_, PyAny>>,
        rdiff_strato_upper_pa: Option<&Bound<'_, PyAny>>,
        strato_ri_crit: Option<&Bound<'_, PyAny>>,
        strato_min_factor: Option<&Bound<'_, PyAny>>,
        plam: Option<&Bound<'_, PyAny>>,
        lmin_m: Option<&Bound<'_, PyAny>>,
        lmax_stable_m: Option<&Bound<'_, PyAny>>,
        zcb: Option<&Bound<'_, PyAny>>,
        zcd: Option<&Bound<'_, PyAny>>,
        zricri: Option<&Bound<'_, PyAny>>,
        zentrsfc: Option<&Bound<'_, PyAny>>,
        zentrrad: Option<&Bound<'_, PyAny>>,
        k_max_m2_s: Option<&Bound<'_, PyAny>>,
        rplrg: Option<&Bound<'_, PyAny>>,
        rpldare: Option<&Bound<'_, PyAny>>,
        troplev_n2_threshold: Option<&Bound<'_, PyAny>>,
        troplev_p_min_pa: Option<&Bound<'_, PyAny>>,
        troplev_p_max_pa: Option<&Bound<'_, PyAny>>,
        zeps: Option<&Bound<'_, PyAny>>,
        zdtv_min_k: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        apply_eddy_kwargs(
            self.inner,
            &[
                ("lrdiff_strato", lrdiff_strato),
                ("ndiff_strato", ndiff_strato),
                ("truncate_ptrop_pa", truncate_ptrop_pa),
                ("trop_press_diff_pa", trop_press_diff_pa),
                ("rdiff_strato_upper_pa", rdiff_strato_upper_pa),
                ("strato_ri_crit", strato_ri_crit),
                ("strato_min_factor", strato_min_factor),
                ("plam", plam),
                ("lmin_m", lmin_m),
                ("lmax_stable_m", lmax_stable_m),
                ("zcb", zcb),
                ("zcd", zcd),
                ("zricri", zricri),
                ("zentrsfc", zentrsfc),
                ("zentrrad", zentrrad),
                ("k_max_m2_s", k_max_m2_s),
                ("rplrg", rplrg),
                ("rpldare", rpldare),
                ("troplev_n2_threshold", troplev_n2_threshold),
                ("troplev_p_min_pa", troplev_p_min_pa),
                ("troplev_p_max_pa", troplev_p_max_pa),
                ("zeps", zeps),
                ("zdtv_min_k", zdtv_min_k),
            ],
        )
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let ov = eddy_to_dict(py, &self.inner, true)?;
        mixed_repr("EddyDiffusivityConstants", self.inner.is_default(), ov)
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

fn extract_eddy_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustEddyDiffusivityConstants>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(bound) = val.extract::<PyRef<'_, PyEddyDiffusivityConstants>>() {
        return Ok((!bound.inner.is_default()).then_some(bound.inner));
    }
    let parsed = parse_eddy_constants_mapping(py, val)?;
    Ok((!parsed.is_default()).then_some(parsed))
}

// ---------------------------------------------------------------------------
// FFI wrappers for `FPEDRD_LL` and `VDFEXCU`
// ---------------------------------------------------------------------------

fn borrow_opt_2d_edr<'py, T: FfiFloat>(
    py: Python<'py>,
    name: &str,
    obj: Option<&Bound<'py, PyAny>>,
    nlev: usize,
    ncol_ref: &mut Option<usize>,
) -> PyResult<Option<BufND<'py, T>>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let buf = borrow_nd_c::<T>(py, val, name, T::DTYPE_NAME)?;
    if buf.shape().len() != 2 {
        return Err(value_err(format!(
            "{name} must be 2D (nlev, ncol), got shape {:?}",
            buf.shape()
        )));
    }
    if buf.shape()[0] != nlev {
        return Err(value_err(format!(
            "{name} first dimension {} does not match len(height_levels)={nlev}",
            buf.shape()[0]
        )));
    }
    match *ncol_ref {
        None => *ncol_ref = Some(buf.shape()[1]),
        Some(c) if buf.shape()[1] != c => {
            return Err(value_err(format!(
                "{name} column count {} does not match expected {c}",
                buf.shape()[1]
            )));
        }
        _ => {}
    }
    Ok(Some(buf))
}

#[inline(never)]
fn run_low_level_edr_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    height_levels: &Bound<'py, PyAny>,
    wind_speed: Option<&Bound<'py, PyAny>>,
    edr: Option<&Bound<'py, PyAny>>,
    tke: Option<&Bound<'py, PyAny>>,
    height_level_mode: bool,
    cfg: Option<RustLowLevelEdrConfig>,
) -> PyResult<Bound<'py, PyAny>> {
    let h_buf = borrow_1d::<f64>(py, height_levels, "height_levels", "float64")?;
    let nlev = h_buf.len();
    let mut ncol_opt: Option<usize> = None;
    let w_buf = borrow_opt_2d_edr::<T>(py, "wind_speed", wind_speed, nlev, &mut ncol_opt)?;
    let e_buf = borrow_opt_2d_edr::<T>(py, "edr", edr, nlev, &mut ncol_opt)?;
    let t_buf = borrow_opt_2d_edr::<T>(py, "tke", tke, nlev, &mut ncol_opt)?;
    let ncol = ncol_opt.ok_or_else(|| {
        value_err("at least one of wind_speed, edr, or tke must be provided".to_string())
    })?;

    let h_s = h_buf.as_slice();
    let w_s = w_buf.as_ref().map(BufND::as_slice);
    let e_s = e_buf.as_ref().map(BufND::as_slice);
    let t_s = t_buf.as_ref().map(BufND::as_slice);
    let out = detach_scoped(py, || {
        diagnose_low_level_edr_batch(h_s, w_s, e_s, t_s, ncol, height_level_mode, cfg.as_ref())
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &[nlev, ncol])
}

/// Diagnose OpenIFS CY50R1 `FPEDRD_LL` low-level CAT EDR (`EDRDC`).
#[pyfunction]
#[pyo3(signature = (
    height_levels,
    *,
    wind_speed=None,
    edr=None,
    tke=None,
    height_level_mode=true,
    config=None
))]
#[inline(never)]
fn physics_diagnose_low_level_edr<'py>(
    py: Python<'py>,
    height_levels: &Bound<'py, PyAny>,
    wind_speed: Option<&Bound<'py, PyAny>>,
    edr: Option<&Bound<'py, PyAny>>,
    tke: Option<&Bound<'py, PyAny>>,
    height_level_mode: bool,
    config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let cfg = extract_low_level_edr_config(py, config)?;
    let has_any = [wind_speed, edr, tke]
        .into_iter()
        .flatten()
        .any(|o| !o.is_none());
    if !has_any {
        return Err(value_err(
            "physics_diagnose_low_level_edr requires at least one of wind_speed, edr, or tke"
                .to_string(),
        ));
    }
    let use_f32 = all_f32(py, &[], &[wind_speed, edr, tke]);
    dispatch_f32_f64!(
        use_f32,
        run_low_level_edr_typed,
        (
            py,
            height_levels,
            wind_speed,
            edr,
            tke,
            height_level_mode,
            cfg
        )
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_eddy_diffusivity_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    p_full: &Bound<'py, PyAny>,
    geom_full: &Bound<'py, PyAny>,
    cptgz: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geom_half: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    kmfl: &Bound<'py, PyAny>,
    khfl: &Bound<'py, PyAny>,
    kqfl: &Bound<'py, PyAny>,
    khvfl: &Bound<'py, PyAny>,
    k_inv: Option<&Bound<'py, PyAny>>,
    k_cbase: Option<&Bound<'py, PyAny>>,
    k_ctop: Option<&Bound<'py, PyAny>>,
    pbl_type: Option<&Bound<'py, PyAny>>,
    phr_lw: Option<&Bound<'py, PyAny>>,
    phr_sw: Option<&Bound<'py, PyAny>>,
    pri: Option<&Bound<'py, PyAny>>,
    zinv: Option<&Bound<'py, PyAny>>,
    ed: Option<RustEddyDiffusivityConstants>,
    sc: Option<RustSurfaceLayerConstants>,
    tc: Option<ThermodynamicConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("u", u),
            ("v", v),
            ("t", t),
            ("q", q),
            ("p_full", p_full),
            ("geom_full", geom_full),
            ("cptgz", cptgz),
        ],
    )?;
    let full_opt = borrow_opt_typed::<T>(
        py,
        &[("phr_lw", phr_lw), ("phr_sw", phr_sw), ("pri", pri)],
        &[nlev, ncol],
    )?;
    let half = borrow_req_elem::<T>(
        py,
        &[("p_half", p_half), ("geom_half", geom_half)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let sfc = borrow_req_elem::<T>(
        py,
        &[
            ("z0m", z0m),
            ("kmfl", kmfl),
            ("khfl", khfl),
            ("kqfl", kqfl),
            ("khvfl", khvfl),
        ],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let zinv_opt = borrow_opt_typed::<T>(py, &[("zinv", zinv)], &[ncol])?;

    let borrow_opt_u32 =
        |name: &str, opt: Option<&Bound<'py, PyAny>>| -> PyResult<Option<BufND<'py, u32>>> {
            match opt.filter(|o| !o.is_none()) {
                Some(obj) => Ok(Some(
                    borrow_req_elem::<u32>(py, &[(name, obj)], "uint32", &[ncol])?
                        .into_iter()
                        .next()
                        .expect("single elem"),
                )),
                None => Ok(None),
            }
        };
    let kinv_buf = borrow_opt_u32("k_inv", k_inv)?;
    let kcbase_buf = borrow_opt_u32("k_cbase", k_cbase)?;
    let kctop_buf = borrow_opt_u32("k_ctop", k_ctop)?;
    let pbl_buf = match pbl_type.filter(|o| !o.is_none()) {
        Some(obj) => Some(
            borrow_req_elem::<u8>(py, &[("pbl_type", obj)], "uint8", &[ncol])?
                .into_iter()
                .next()
                .expect("single elem"),
        ),
        None => None,
    };

    let kinv_def = kinv_buf
        .is_none()
        .then(|| vec![nlev.saturating_sub(1) as u32; ncol]);
    let kcbase_def = kcbase_buf.is_none().then(|| vec![NO_LEVEL_U32; ncol]);
    let kctop_def = kctop_buf.is_none().then(|| vec![NO_LEVEL_U32; ncol]);
    let pbl_def = pbl_buf.is_none().then(|| vec![0_u8; ncol]);

    let fs = slices_of(&full);
    let fos = opt_slices_of(&full_opt);
    let hs = slices_of(&half);
    let ss = slices_of(&sfc);
    let zinv_s = zinv_opt[0].as_ref().map(BufND::as_slice);
    let kinv_s = kinv_buf
        .as_ref()
        .map_or_else(|| kinv_def.as_deref().unwrap_or(&[]), BufND::as_slice);
    let kcbase_s = kcbase_buf
        .as_ref()
        .map_or_else(|| kcbase_def.as_deref().unwrap_or(&[]), BufND::as_slice);
    let kctop_s = kctop_buf
        .as_ref()
        .map_or_else(|| kctop_def.as_deref().unwrap_or(&[]), BufND::as_slice);
    let pbl_s = pbl_buf
        .as_ref()
        .map_or_else(|| pbl_def.as_deref().unwrap_or(&[]), BufND::as_slice);

    let res = detach_scoped(py, || {
        diagnose_eddy_diffusivity_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            fs[3],
            fs[4],
            fs[5],
            fs[6],
            fos[0],
            fos[1],
            fos[2],
            hs[0],
            hs[1],
            ss[0],
            ss[1],
            ss[2],
            ss[3],
            ss[4],
            zinv_s,
            kinv_s,
            kcbase_s,
            kctop_s,
            pbl_s,
            nlev,
            ncol,
            ed.as_ref(),
            sc.as_ref(),
            tc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![
            ("km", res.km),
            ("kh", res.kh),
            ("cfm", res.cfm),
            ("cfh", res.cfh),
        ],
        &[nlev, ncol],
    )?;
    set_arrays(py, &d, vec![("k_trop", res.k_trop)], &[ncol])?;
    Ok(d)
}

/// Diagnose OpenIFS CY50R1 `VDFEXCU` upper-level and PBL vertical eddy diffusivity.
#[pyfunction]
#[pyo3(signature = (
    u, v, t, q, p_full, geom_full, cptgz, p_half, geom_half,
    z0m, kmfl, khfl, kqfl, khvfl,
    k_inv=None, k_cbase=None, k_ctop=None, pbl_type=None,
    *,
    phr_lw=None, phr_sw=None, pri=None, zinv=None,
    eddy_constants=None, surface_constants=None, constants=None
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn physics_diagnose_eddy_diffusivity<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    p_full: &Bound<'py, PyAny>,
    geom_full: &Bound<'py, PyAny>,
    cptgz: &Bound<'py, PyAny>,
    p_half: &Bound<'py, PyAny>,
    geom_half: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    kmfl: &Bound<'py, PyAny>,
    khfl: &Bound<'py, PyAny>,
    kqfl: &Bound<'py, PyAny>,
    khvfl: &Bound<'py, PyAny>,
    k_inv: Option<&Bound<'py, PyAny>>,
    k_cbase: Option<&Bound<'py, PyAny>>,
    k_ctop: Option<&Bound<'py, PyAny>>,
    pbl_type: Option<&Bound<'py, PyAny>>,
    phr_lw: Option<&Bound<'py, PyAny>>,
    phr_sw: Option<&Bound<'py, PyAny>>,
    pri: Option<&Bound<'py, PyAny>>,
    zinv: Option<&Bound<'py, PyAny>>,
    eddy_constants: Option<&Bound<'py, PyAny>>,
    surface_constants: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ed = extract_eddy_constants(py, eddy_constants)?;
    let sc = extract_surface_constants(py, surface_constants)?;
    let tc = extract_constants(py, constants)?;
    let use_f32 = all_f32(
        py,
        &[
            u, v, t, q, p_full, geom_full, cptgz, p_half, geom_half, z0m, kmfl, khfl, kqfl, khvfl,
        ],
        &[phr_lw, phr_sw, pri, zinv],
    );
    dispatch_f32_f64!(
        use_f32,
        run_eddy_diffusivity_typed,
        (
            py, u, v, t, q, p_full, geom_full, cptgz, p_half, geom_half, z0m, kmfl, khfl, kqfl,
            khvfl, k_inv, k_cbase, k_ctop, pbl_type, phr_lw, phr_sw, pri, zinv, ed, sc, tc
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLowLevelEdrConfig>()?;
    m.add_class::<PyEddyDiffusivityConstants>()?;
    m.add_function(wrap_pyfunction!(physics_diagnose_low_level_edr, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_eddy_diffusivity, m)?)?;
    Ok(())
}
