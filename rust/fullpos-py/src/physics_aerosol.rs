//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY49R1 aerosol surface emissions,
//! 550 nm optical properties (`AER_RAD`), and 532 nm lidar backscatter (`AER_LIDSIM`).

use std::collections::HashSet;

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::aerosol::{
    diagnose_aerosol_lidar_532nm_batch_with_constants,
    diagnose_aerosol_optics_550nm_batch_with_constants,
    diagnose_dust_emission_potential_batch_with_constants,
    diagnose_sea_salt_emission_batch_with_constants, AerosolConstants as RustAerosolConstants,
    AerosolExtinctionModel, AerosolSpeciesSlices,
    CamsHygroscopicExtinction as RustCamsHygroscopicExtinction, SeaSaltScheme,
    ZeroAerosolExtinction, NUM_AERO_SPECIES,
};
use fullpos_physics::moist_thermo::MoistThermoConstants as RustMoistThermoConstants;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    dispatch_f32_f64, extract_mapping_items, extract_opt_f64, extract_opt_u64, into_pyarray1,
    into_pyarray_dyn, type_name_str, unknown_key_err, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::{
    all_f32, borrow_2d_cols, borrow_req_typed, box_dict, extract_moist_constants, parse_enum_arg,
    slices_of,
};

/// Immutable, validated OpenIFS CY49R1 aerosol emission, 550 nm optics, and 532 nm lidar constants.
#[pyclass(frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AerosolConstants {
    pub(crate) inner: RustAerosolConstants,
}

const AEROSOL_F64_FIELDS: &[&str] = &[
    "rssflx_bin1",
    "rssflx_bin2",
    "rssflx_bin3",
    "rss_rh80_massfac",
    "rss_dry_massfac",
    "ssalt_wind_exp",
    "ssalt_grythe_rho",
    "ssalt_albert_scale",
    "lake_threshold",
    "dust_u_thresh_base",
    "dust_c_saltation",
    "dust_clay_moisture_weight",
    "dust_snow_max",
    "opt_scale_ss",
    "opt_scale_dd",
    "opt_scale_om",
    "opt_scale_bc",
    "opt_scale_su",
    "epstau",
];

const AEROSOL_ALL_FIELDS: &[&str] = &[
    "rssflx_bin1",
    "rssflx_bin2",
    "rssflx_bin3",
    "rss_rh80_massfac",
    "rss_dry_massfac",
    "ssalt_wind_exp",
    "ssalt_grythe_rho",
    "ssalt_albert_scale",
    "lake_threshold",
    "dust_u_thresh_base",
    "dust_c_saltation",
    "dust_clay_moisture_weight",
    "dust_snow_max",
    "opt_scale_ss",
    "opt_scale_dd",
    "opt_scale_om",
    "opt_scale_bc",
    "opt_scale_su",
    "epstau",
    "om_hydrophobic_rh_idx",
];

fn aerosol_f64_mut<'a>(
    c: &'a mut RustAerosolConstants,
    key: &str,
) -> Option<(&'static str, &'a mut f64)> {
    match key {
        "rssflx_bin1" => Some(("rssflx_bin1", &mut c.rssflx_bin1)),
        "rssflx_bin2" => Some(("rssflx_bin2", &mut c.rssflx_bin2)),
        "rssflx_bin3" => Some(("rssflx_bin3", &mut c.rssflx_bin3)),
        "rss_rh80_massfac" => Some(("rss_rh80_massfac", &mut c.rss_rh80_massfac)),
        "rss_dry_massfac" => Some(("rss_dry_massfac", &mut c.rss_dry_massfac)),
        "ssalt_wind_exp" => Some(("ssalt_wind_exp", &mut c.ssalt_wind_exp)),
        "ssalt_grythe_rho" => Some(("ssalt_grythe_rho", &mut c.ssalt_grythe_rho)),
        "ssalt_albert_scale" => Some(("ssalt_albert_scale", &mut c.ssalt_albert_scale)),
        "lake_threshold" => Some(("lake_threshold", &mut c.lake_threshold)),
        "dust_u_thresh_base" => Some(("dust_u_thresh_base", &mut c.dust_u_thresh_base)),
        "dust_c_saltation" => Some(("dust_c_saltation", &mut c.dust_c_saltation)),
        "dust_clay_moisture_weight" => Some((
            "dust_clay_moisture_weight",
            &mut c.dust_clay_moisture_weight,
        )),
        "dust_snow_max" => Some(("dust_snow_max", &mut c.dust_snow_max)),
        "opt_scale_ss" => Some(("opt_scale_ss", &mut c.opt_scale_ss)),
        "opt_scale_dd" => Some(("opt_scale_dd", &mut c.opt_scale_dd)),
        "opt_scale_om" => Some(("opt_scale_om", &mut c.opt_scale_om)),
        "opt_scale_bc" => Some(("opt_scale_bc", &mut c.opt_scale_bc)),
        "opt_scale_su" => Some(("opt_scale_su", &mut c.opt_scale_su)),
        "epstau" => Some(("epstau", &mut c.epstau)),
        _ => None,
    }
}

fn aerosol_f64_values(c: &RustAerosolConstants) -> [f64; 19] {
    [
        c.rssflx_bin1,
        c.rssflx_bin2,
        c.rssflx_bin3,
        c.rss_rh80_massfac,
        c.rss_dry_massfac,
        c.ssalt_wind_exp,
        c.ssalt_grythe_rho,
        c.ssalt_albert_scale,
        c.lake_threshold,
        c.dust_u_thresh_base,
        c.dust_c_saltation,
        c.dust_clay_moisture_weight,
        c.dust_snow_max,
        c.opt_scale_ss,
        c.opt_scale_dd,
        c.opt_scale_om,
        c.opt_scale_bc,
        c.opt_scale_su,
        c.epstau,
    ]
}

fn parse_aerosol_constants_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustAerosolConstants> {
    let items = extract_mapping_items(py, mapping, "AerosolConstants")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(AEROSOL_ALL_FIELDS.len());
    let mut inner = RustAerosolConstants::default();
    for (k, v) in items {
        if k == "om_hydrophobic_rh_idx" {
            if !seen.insert("om_hydrophobic_rh_idx") {
                return Err(PyValueError::new_err(format!(
                    "duplicate AerosolConstants field {k:?}"
                )));
            }
            if let Some(idx) = extract_opt_u64(Some(&v), "om_hydrophobic_rh_idx")? {
                inner.om_hydrophobic_rh_idx = usize::try_from(idx).map_err(|_| {
                    PyValueError::new_err("om_hydrophobic_rh_idx exceeds usize::MAX")
                })?;
            }
            continue;
        }
        let Some((canon, slot)) = aerosol_f64_mut(&mut inner, &k) else {
            return Err(unknown_key_err("AerosolConstants", &k, AEROSOL_ALL_FIELDS));
        };
        if !seen.insert(canon) {
            return Err(PyValueError::new_err(format!(
                "duplicate AerosolConstants field {k:?}"
            )));
        }
        if let Some(parsed) = extract_opt_f64(Some(&v), canon)? {
            *slot = parsed;
        }
    }
    inner.validate().map_err(error_to_py)?;
    Ok(inner)
}

fn extract_aerosol_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustAerosolConstants>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(bound) = val.extract::<PyRef<'_, AerosolConstants>>() {
        return Ok((!bound.inner.is_default()).then_some(bound.inner));
    }
    let parsed = parse_aerosol_constants_mapping(py, val)?;
    Ok((!parsed.is_default()).then_some(parsed))
}

#[allow(clippy::too_many_arguments)]
fn apply_aerosol_kwargs(
    mut inner: RustAerosolConstants,
    vals: [(&str, Option<&Bound<'_, PyAny>>); 19],
    om_hydrophobic_rh_idx: Option<&Bound<'_, PyAny>>,
) -> PyResult<AerosolConstants> {
    for (name, opt) in vals {
        if let Some(v) = extract_opt_f64(opt, name)? {
            let (_, slot) = aerosol_f64_mut(&mut inner, name).expect("valid field");
            *slot = v;
        }
    }
    if let Some(idx) = extract_opt_u64(om_hydrophobic_rh_idx, "om_hydrophobic_rh_idx")? {
        inner.om_hydrophobic_rh_idx = usize::try_from(idx)
            .map_err(|_| PyValueError::new_err("om_hydrophobic_rh_idx exceeds usize::MAX"))?;
    }
    inner.validate().map_err(error_to_py)?;
    Ok(AerosolConstants { inner })
}

macro_rules! impl_aerosol_constants {
    (
        getters => [$($field:ident),+ $(,)?],
        methods => { $($methods:tt)* }
    ) => {
        #[pymethods]
        impl AerosolConstants {
            $(
                #[getter]
                fn $field(&self) -> f64 {
                    self.inner.$field
                }
            )+
            $($methods)*
        }
    };
}

impl_aerosol_constants!(
    getters => [
        rssflx_bin1,
        rssflx_bin2,
        rssflx_bin3,
        rss_rh80_massfac,
        rss_dry_massfac,
        ssalt_wind_exp,
        ssalt_grythe_rho,
        ssalt_albert_scale,
        lake_threshold,
        dust_u_thresh_base,
        dust_c_saltation,
        dust_clay_moisture_weight,
        dust_snow_max,
        opt_scale_ss,
        opt_scale_dd,
        opt_scale_om,
        opt_scale_bc,
        opt_scale_su,
        epstau,
    ],
    methods => {
    #[new]
    #[pyo3(signature = (
        *,
        rssflx_bin1=None, rssflx_bin2=None, rssflx_bin3=None,
        rss_rh80_massfac=None, rss_dry_massfac=None,
        ssalt_wind_exp=None, ssalt_grythe_rho=None, ssalt_albert_scale=None,
        lake_threshold=None, dust_u_thresh_base=None, dust_c_saltation=None,
        dust_clay_moisture_weight=None, dust_snow_max=None,
        opt_scale_ss=None, opt_scale_dd=None, opt_scale_om=None,
        opt_scale_bc=None, opt_scale_su=None, epstau=None, om_hydrophobic_rh_idx=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        rssflx_bin1: Option<&Bound<'_, PyAny>>,
        rssflx_bin2: Option<&Bound<'_, PyAny>>,
        rssflx_bin3: Option<&Bound<'_, PyAny>>,
        rss_rh80_massfac: Option<&Bound<'_, PyAny>>,
        rss_dry_massfac: Option<&Bound<'_, PyAny>>,
        ssalt_wind_exp: Option<&Bound<'_, PyAny>>,
        ssalt_grythe_rho: Option<&Bound<'_, PyAny>>,
        ssalt_albert_scale: Option<&Bound<'_, PyAny>>,
        lake_threshold: Option<&Bound<'_, PyAny>>,
        dust_u_thresh_base: Option<&Bound<'_, PyAny>>,
        dust_c_saltation: Option<&Bound<'_, PyAny>>,
        dust_clay_moisture_weight: Option<&Bound<'_, PyAny>>,
        dust_snow_max: Option<&Bound<'_, PyAny>>,
        opt_scale_ss: Option<&Bound<'_, PyAny>>,
        opt_scale_dd: Option<&Bound<'_, PyAny>>,
        opt_scale_om: Option<&Bound<'_, PyAny>>,
        opt_scale_bc: Option<&Bound<'_, PyAny>>,
        opt_scale_su: Option<&Bound<'_, PyAny>>,
        epstau: Option<&Bound<'_, PyAny>>,
        om_hydrophobic_rh_idx: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        apply_aerosol_kwargs(
            RustAerosolConstants::default(),
            [
                ("rssflx_bin1", rssflx_bin1),
                ("rssflx_bin2", rssflx_bin2),
                ("rssflx_bin3", rssflx_bin3),
                ("rss_rh80_massfac", rss_rh80_massfac),
                ("rss_dry_massfac", rss_dry_massfac),
                ("ssalt_wind_exp", ssalt_wind_exp),
                ("ssalt_grythe_rho", ssalt_grythe_rho),
                ("ssalt_albert_scale", ssalt_albert_scale),
                ("lake_threshold", lake_threshold),
                ("dust_u_thresh_base", dust_u_thresh_base),
                ("dust_c_saltation", dust_c_saltation),
                ("dust_clay_moisture_weight", dust_clay_moisture_weight),
                ("dust_snow_max", dust_snow_max),
                ("opt_scale_ss", opt_scale_ss),
                ("opt_scale_dd", opt_scale_dd),
                ("opt_scale_om", opt_scale_om),
                ("opt_scale_bc", opt_scale_bc),
                ("opt_scale_su", opt_scale_su),
                ("epstau", epstau),
            ],
            om_hydrophobic_rh_idx,
        )
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_aerosol_constants_mapping(cls.py(), mapping)?,
        })
    }

    #[getter]
    fn om_hydrophobic_rh_idx(&self) -> usize {
        self.inner.om_hydrophobic_rh_idx
    }

    #[getter]
    fn is_default(&self) -> bool {
        self.inner.is_default()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (&name, val) in AEROSOL_F64_FIELDS
            .iter()
            .zip(aerosol_f64_values(&self.inner))
        {
            d.set_item(name, val)?;
        }
        d.set_item("om_hydrophobic_rh_idx", self.inner.om_hydrophobic_rh_idx)?;
        Ok(d)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustAerosolConstants::default();
        let d = PyDict::new(py);
        for ((&name, val), dval) in AEROSOL_F64_FIELDS
            .iter()
            .zip(aerosol_f64_values(&self.inner))
            .zip(aerosol_f64_values(&def))
        {
            if val != dval {
                d.set_item(name, val)?;
            }
        }
        if self.inner.om_hydrophobic_rh_idx != def.om_hydrophobic_rh_idx {
            d.set_item("om_hydrophobic_rh_idx", self.inner.om_hydrophobic_rh_idx)?;
        }
        Ok(d)
    }

    #[pyo3(signature = (
        *,
        rssflx_bin1=None, rssflx_bin2=None, rssflx_bin3=None,
        rss_rh80_massfac=None, rss_dry_massfac=None,
        ssalt_wind_exp=None, ssalt_grythe_rho=None, ssalt_albert_scale=None,
        lake_threshold=None, dust_u_thresh_base=None, dust_c_saltation=None,
        dust_clay_moisture_weight=None, dust_snow_max=None,
        opt_scale_ss=None, opt_scale_dd=None, opt_scale_om=None,
        opt_scale_bc=None, opt_scale_su=None, epstau=None, om_hydrophobic_rh_idx=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn replace(
        &self,
        rssflx_bin1: Option<&Bound<'_, PyAny>>,
        rssflx_bin2: Option<&Bound<'_, PyAny>>,
        rssflx_bin3: Option<&Bound<'_, PyAny>>,
        rss_rh80_massfac: Option<&Bound<'_, PyAny>>,
        rss_dry_massfac: Option<&Bound<'_, PyAny>>,
        ssalt_wind_exp: Option<&Bound<'_, PyAny>>,
        ssalt_grythe_rho: Option<&Bound<'_, PyAny>>,
        ssalt_albert_scale: Option<&Bound<'_, PyAny>>,
        lake_threshold: Option<&Bound<'_, PyAny>>,
        dust_u_thresh_base: Option<&Bound<'_, PyAny>>,
        dust_c_saltation: Option<&Bound<'_, PyAny>>,
        dust_clay_moisture_weight: Option<&Bound<'_, PyAny>>,
        dust_snow_max: Option<&Bound<'_, PyAny>>,
        opt_scale_ss: Option<&Bound<'_, PyAny>>,
        opt_scale_dd: Option<&Bound<'_, PyAny>>,
        opt_scale_om: Option<&Bound<'_, PyAny>>,
        opt_scale_bc: Option<&Bound<'_, PyAny>>,
        opt_scale_su: Option<&Bound<'_, PyAny>>,
        epstau: Option<&Bound<'_, PyAny>>,
        om_hydrophobic_rh_idx: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        apply_aerosol_kwargs(
            self.inner,
            [
                ("rssflx_bin1", rssflx_bin1),
                ("rssflx_bin2", rssflx_bin2),
                ("rssflx_bin3", rssflx_bin3),
                ("rss_rh80_massfac", rss_rh80_massfac),
                ("rss_dry_massfac", rss_dry_massfac),
                ("ssalt_wind_exp", ssalt_wind_exp),
                ("ssalt_grythe_rho", ssalt_grythe_rho),
                ("ssalt_albert_scale", ssalt_albert_scale),
                ("lake_threshold", lake_threshold),
                ("dust_u_thresh_base", dust_u_thresh_base),
                ("dust_c_saltation", dust_c_saltation),
                ("dust_clay_moisture_weight", dust_clay_moisture_weight),
                ("dust_snow_max", dust_snow_max),
                ("opt_scale_ss", opt_scale_ss),
                ("opt_scale_dd", opt_scale_dd),
                ("opt_scale_om", opt_scale_om),
                ("opt_scale_bc", opt_scale_bc),
                ("opt_scale_su", opt_scale_su),
                ("epstau", epstau),
            ],
            om_hydrophobic_rh_idx,
        )
    }

    fn __repr__(&self) -> String {
        if self.inner.is_default() {
            return "AerosolConstants()".to_string();
        }
        let def = RustAerosolConstants::default();
        let mut parts = Vec::new();
        for ((&name, val), dval) in AEROSOL_F64_FIELDS
            .iter()
            .zip(aerosol_f64_values(&self.inner))
            .zip(aerosol_f64_values(&def))
        {
            if val != dval {
                parts.push(format!("{name}={val:?}"));
            }
        }
        if self.inner.om_hydrophobic_rh_idx != def.om_hydrophobic_rh_idx {
            parts.push(format!(
                "om_hydrophobic_rh_idx={}",
                self.inner.om_hydrophobic_rh_idx
            ));
        }
        format!("AerosolConstants({})", parts.join(", "))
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
);

/// CAMS CY49R1 550 nm hygroscopic aerosol mass-extinction model.
#[pyclass(frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CamsHygroscopicExtinction {
    pub(crate) inner: RustCamsHygroscopicExtinction,
}

fn parse_species_fractions(obj: Option<&Bound<'_, PyAny>>) -> PyResult<[f64; NUM_AERO_SPECIES]> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(RustCamsHygroscopicExtinction::default().species_fractions);
    };
    let vec: Vec<f64> = val.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "species_fractions must be an 11-element float sequence, got {}",
            type_name_str(val)
        ))
    })?;
    if vec.len() != NUM_AERO_SPECIES {
        return Err(PyValueError::new_err(format!(
            "species_fractions must have {NUM_AERO_SPECIES} elements, got {}",
            vec.len()
        )));
    }
    let mut out = [0.0_f64; NUM_AERO_SPECIES];
    out.copy_from_slice(&vec);
    Ok(out)
}

#[pymethods]
impl CamsHygroscopicExtinction {
    #[new]
    #[pyo3(signature = (*, species_fractions=None, ss_rh80_flag=true, aerosol_constants=None))]
    fn new(
        py: Python<'_>,
        species_fractions: Option<&Bound<'_, PyAny>>,
        ss_rh80_flag: bool,
        aerosol_constants: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let frac = parse_species_fractions(species_fractions)?;
        let ac = extract_aerosol_constants(py, aerosol_constants)?.unwrap_or_default();
        let inner =
            RustCamsHygroscopicExtinction::new(frac, ss_rh80_flag, ac).map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[classmethod]
    #[pyo3(signature = (*, ss_rh80_flag=true, aerosol_constants=None))]
    fn cams_tropospheric_mix(
        cls: &Bound<'_, pyo3::types::PyType>,
        ss_rh80_flag: bool,
        aerosol_constants: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = RustCamsHygroscopicExtinction::cams_tropospheric_mix();
        inner.ss_rh80_flag = ss_rh80_flag;
        if let Some(ac) = extract_aerosol_constants(cls.py(), aerosol_constants)? {
            inner.constants = ac;
        }
        let validated = RustCamsHygroscopicExtinction::new(
            inner.species_fractions,
            inner.ss_rh80_flag,
            inner.constants,
        )
        .map_err(error_to_py)?;
        Ok(Self { inner: validated })
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let py = cls.py();
        let items = extract_mapping_items(py, mapping, "CamsHygroscopicExtinction")?;
        let mut frac = RustCamsHygroscopicExtinction::default().species_fractions;
        let mut ss_rh80_flag = true;
        let mut ac = RustAerosolConstants::default();
        for (k, v) in items {
            match k.as_str() {
                "species_fractions" => frac = parse_species_fractions(Some(&v))?,
                "ss_rh80_flag" => {
                    ss_rh80_flag = v
                        .extract::<bool>()
                        .map_err(|_| PyTypeError::new_err("ss_rh80_flag must be a bool"))?;
                }
                "aerosol_constants" | "constants" => {
                    ac = extract_aerosol_constants(py, Some(&v))?.unwrap_or_default();
                }
                other => {
                    return Err(unknown_key_err(
                        "CamsHygroscopicExtinction",
                        other,
                        &["species_fractions", "ss_rh80_flag", "aerosol_constants"],
                    ));
                }
            }
        }
        let inner =
            RustCamsHygroscopicExtinction::new(frac, ss_rh80_flag, ac).map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn species_fractions(&self) -> Vec<f64> {
        self.inner.species_fractions.to_vec()
    }
    #[getter]
    fn ss_rh80_flag(&self) -> bool {
        self.inner.ss_rh80_flag
    }
    #[getter]
    fn aerosol_constants(&self) -> AerosolConstants {
        AerosolConstants {
            inner: self.inner.constants,
        }
    }

    fn extinction_coeff(&self, rh: f64, mass_conc: f64) -> f64 {
        self.inner.extinction_coeff(rh, mass_conc)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("species_fractions", self.inner.species_fractions.to_vec())?;
        d.set_item("ss_rh80_flag", self.inner.ss_rh80_flag)?;
        d.set_item(
            "aerosol_constants",
            AerosolConstants {
                inner: self.inner.constants,
            }
            .to_dict(py)?,
        )?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "CamsHygroscopicExtinction(species_fractions={:?}, ss_rh80_flag={})",
            self.inner.species_fractions, self.inner.ss_rh80_flag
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

fn parse_sea_salt_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<SeaSaltScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        SeaSaltScheme::Gong,
        &[
            (0, SeaSaltScheme::Gong),
            (1, SeaSaltScheme::Grythe2014),
            (2, SeaSaltScheme::Albert2016),
        ],
        &[
            ("0", SeaSaltScheme::Gong),
            ("gong", SeaSaltScheme::Gong),
            ("monahan", SeaSaltScheme::Gong),
            ("1", SeaSaltScheme::Grythe2014),
            ("grythe2014", SeaSaltScheme::Grythe2014),
            ("grythe", SeaSaltScheme::Grythe2014),
            ("2", SeaSaltScheme::Albert2016),
            ("albert2016", SeaSaltScheme::Albert2016),
            ("albert", SeaSaltScheme::Albert2016),
        ],
    )
}

pub(crate) enum PyAerosolModel {
    Zero(ZeroAerosolExtinction),
    Cams(RustCamsHygroscopicExtinction),
}

pub(crate) fn extract_aerosol_model(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyAerosolModel> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(PyAerosolModel::Zero(ZeroAerosolExtinction));
    };
    if let Ok(cams) = val.extract::<PyRef<'_, CamsHygroscopicExtinction>>() {
        return Ok(PyAerosolModel::Cams(cams.inner));
    }
    if let Ok(s) = val.extract::<&str>() {
        return match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "zero" | "clean" | "none" => Ok(PyAerosolModel::Zero(ZeroAerosolExtinction)),
            "cams" | "default" | "sulfate" => {
                Ok(PyAerosolModel::Cams(RustCamsHygroscopicExtinction::default()))
            }
            "cams_tropospheric_mix" | "tropospheric_mix" | "trop" => Ok(PyAerosolModel::Cams(
                RustCamsHygroscopicExtinction::cams_tropospheric_mix(),
            )),
            other => Err(PyValueError::new_err(format!(
                "unknown aerosol_model {other:?}; expected CamsHygroscopicExtinction, 'zero', 'cams', or 'cams_tropospheric_mix'"
            ))),
        };
    }
    let parsed =
        CamsHygroscopicExtinction::from_mapping(&py.get_type::<CamsHygroscopicExtinction>(), val)?;
    Ok(PyAerosolModel::Cams(parsed.inner))
}

fn species_from_slices<'a, T>(s: &[&'a [T]], offset: usize) -> AerosolSpeciesSlices<'a, T> {
    AerosolSpeciesSlices {
        ss1: s[offset],
        ss2: s[offset + 1],
        ss3: s[offset + 2],
        dd1: s[offset + 3],
        dd2: s[offset + 4],
        dd3: s[offset + 5],
        om_phil: s[offset + 6],
        om_phob: s[offset + 7],
        bc_phil: s[offset + 8],
        bc_phob: s[offset + 9],
        su: s[offset + 10],
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sea_salt_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    wind10: &Bound<'py, PyAny>,
    lsm: &Bound<'py, PyAny>,
    lake_cover: &Bound<'py, PyAny>,
    sea_ice: &Bound<'py, PyAny>,
    sst: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    scheme: SeaSaltScheme,
    tc: Option<ThermodynamicConstants>,
    ac: Option<RustAerosolConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("wind10", wind10),
            ("lsm", lsm),
            ("lake_cover", lake_cover),
            ("sea_ice", sea_ice),
            ("sst", sst),
            ("rh", rh),
        ],
    )?;
    let s = slices_of(&bufs);
    let out = detach_scoped(py, || {
        diagnose_sea_salt_emission_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            scheme,
            tc.as_ref(),
            ac.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let mut out_shape = Vec::with_capacity(shape.len() + 1);
    out_shape.push(3);
    out_shape.extend_from_slice(&shape);
    into_pyarray_dyn(py, out, &out_shape)
}

#[allow(clippy::too_many_arguments)]
fn run_dust_potential_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u_star: &Bound<'py, PyAny>,
    wind_gust: &Bound<'py, PyAny>,
    bare_soil_frac: &Bound<'py, PyAny>,
    clay_frac: &Bound<'py, PyAny>,
    soil_moisture: &Bound<'py, PyAny>,
    snow_depth: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    rho_air: &Bound<'py, PyAny>,
    tc: Option<ThermodynamicConstants>,
    ac: Option<RustAerosolConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("u_star", u_star),
            ("wind_gust", wind_gust),
            ("bare_soil_frac", bare_soil_frac),
            ("clay_frac", clay_frac),
            ("soil_moisture", soil_moisture),
            ("snow_depth", snow_depth),
            ("z0m", z0m),
            ("rho_air", rho_air),
        ],
    )?;
    let s = slices_of(&bufs);
    let out = detach_scoped(py, || {
        diagnose_dust_emission_potential_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            tc.as_ref(),
            ac.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let mut out_shape = Vec::with_capacity(shape.len() + 1);
    out_shape.push(3);
    out_shape.extend_from_slice(&shape);
    into_pyarray_dyn(py, out, &out_shape)
}

#[allow(clippy::too_many_arguments)]
fn run_aerosol_optics_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    dp: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ss1: &Bound<'py, PyAny>,
    ss2: &Bound<'py, PyAny>,
    ss3: &Bound<'py, PyAny>,
    dd1: &Bound<'py, PyAny>,
    dd2: &Bound<'py, PyAny>,
    dd3: &Bound<'py, PyAny>,
    om_phil: &Bound<'py, PyAny>,
    om_phob: &Bound<'py, PyAny>,
    bc_phil: &Bound<'py, PyAny>,
    bc_phob: &Bound<'py, PyAny>,
    su: &Bound<'py, PyAny>,
    ss_rh80_flag: bool,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
    ac: Option<RustAerosolConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("p", p),
            ("dp", dp),
            ("t", t),
            ("q", q),
            ("ss1", ss1),
            ("ss2", ss2),
            ("ss3", ss3),
            ("dd1", dd1),
            ("dd2", dd2),
            ("dd3", dd3),
            ("om_phil", om_phil),
            ("om_phob", om_phob),
            ("bc_phil", bc_phil),
            ("bc_phob", bc_phob),
            ("su", su),
        ],
    )?;
    let s = slices_of(&bufs);
    let species = species_from_slices(&s, 4);
    let res = detach_scoped(py, || {
        diagnose_aerosol_optics_550nm_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            species,
            nlev,
            ncol,
            ss_rh80_flag,
            tc.as_ref(),
            mc.as_ref(),
            ac.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = box_dict(
        py,
        vec![
            ("extinction_m1", res.extinction_m1),
            ("aod_550", res.aod_550),
            ("ssa_550", res.ssa_550),
            ("asymmetry_550", res.asymmetry_550),
        ],
        &[nlev, ncol],
    )?;
    d.set_item("total_aod_550", into_pyarray1(py, res.total_aod_550))?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_aerosol_lidar_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    dp: &Bound<'py, PyAny>,
    dz: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    ss1: &Bound<'py, PyAny>,
    ss2: &Bound<'py, PyAny>,
    ss3: &Bound<'py, PyAny>,
    dd1: &Bound<'py, PyAny>,
    dd2: &Bound<'py, PyAny>,
    dd3: &Bound<'py, PyAny>,
    om_phil: &Bound<'py, PyAny>,
    om_phob: &Bound<'py, PyAny>,
    bc_phil: &Bound<'py, PyAny>,
    bc_phob: &Bound<'py, PyAny>,
    su: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    ss_rh80_flag: bool,
    tc: Option<ThermodynamicConstants>,
    ac: Option<RustAerosolConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_2d_cols::<T>(
        py,
        &[
            ("p", p),
            ("dp", dp),
            ("dz", dz),
            ("t", t),
            ("ss1", ss1),
            ("ss2", ss2),
            ("ss3", ss3),
            ("dd1", dd1),
            ("dd2", dd2),
            ("dd3", dd3),
            ("om_phil", om_phil),
            ("om_phob", om_phob),
            ("bc_phil", bc_phil),
            ("bc_phob", bc_phob),
            ("su", su),
            ("rh", rh),
        ],
    )?;
    let s = slices_of(&bufs);
    let species = species_from_slices(&s, 4);
    let res = detach_scoped(py, || {
        diagnose_aerosol_lidar_532nm_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            species,
            s[15],
            nlev,
            ncol,
            ss_rh80_flag,
            tc.as_ref(),
            ac.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("backscatter_mol", res.backscatter_mol),
            ("backscatter_aer", res.backscatter_aer),
            ("attenuated_surface", res.attenuated_surface),
            ("attenuated_satellite", res.attenuated_satellite),
        ],
        &[nlev, ncol],
    )
}

/// Diagnose 3-bin CY49R1 sea-salt surface emission fluxes `[kg m-2 s-1]` with shape `(3, *shape)`.
#[pyfunction]
#[pyo3(signature = (wind10, lsm, lake_cover, sea_ice, sst, rh, *, scheme=None, constants=None, aerosol_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_sea_salt_emission<'py>(
    py: Python<'py>,
    wind10: &Bound<'py, PyAny>,
    lsm: &Bound<'py, PyAny>,
    lake_cover: &Bound<'py, PyAny>,
    sea_ice: &Bound<'py, PyAny>,
    sst: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    scheme: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    aerosol_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let scheme_e = parse_sea_salt_scheme(scheme)?;
    let tc = extract_constants(py, constants)?;
    let ac = extract_aerosol_constants(py, aerosol_constants)?;
    let use_f32 = all_f32(py, &[wind10, lsm, lake_cover, sea_ice, sst, rh], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_sea_salt_typed,
        (py, wind10, lsm, lake_cover, sea_ice, sst, rh, scheme_e, tc, ac)
    )
}

/// Diagnose 3-bin CY49R1 desert dust surface emission potential `[kg m-2 s-1]` with shape `(3, *shape)`.
#[pyfunction]
#[pyo3(signature = (u_star, wind_gust, bare_soil_frac, clay_frac, soil_moisture, snow_depth, z0m, rho_air, *, constants=None, aerosol_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_dust_emission_potential<'py>(
    py: Python<'py>,
    u_star: &Bound<'py, PyAny>,
    wind_gust: &Bound<'py, PyAny>,
    bare_soil_frac: &Bound<'py, PyAny>,
    clay_frac: &Bound<'py, PyAny>,
    soil_moisture: &Bound<'py, PyAny>,
    snow_depth: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    rho_air: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    aerosol_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc = extract_constants(py, constants)?;
    let ac = extract_aerosol_constants(py, aerosol_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            u_star,
            wind_gust,
            bare_soil_frac,
            clay_frac,
            soil_moisture,
            snow_depth,
            z0m,
            rho_air,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_dust_potential_typed,
        (
            py,
            u_star,
            wind_gust,
            bare_soil_frac,
            clay_frac,
            soil_moisture,
            snow_depth,
            z0m,
            rho_air,
            tc,
            ac
        )
    )
}

/// Diagnose CY49R1 `AER_RAD` 550 nm hygroscopic aerosol optical properties.
#[pyfunction]
#[pyo3(signature = (p, dp, t, q, ss1, ss2, ss3, dd1, dd2, dd3, om_phil, om_phob, bc_phil, bc_phob, su, *, ss_rh80_flag=true, constants=None, moist_constants=None, aerosol_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_aerosol_optics_550nm<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    dp: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    ss1: &Bound<'py, PyAny>,
    ss2: &Bound<'py, PyAny>,
    ss3: &Bound<'py, PyAny>,
    dd1: &Bound<'py, PyAny>,
    dd2: &Bound<'py, PyAny>,
    dd3: &Bound<'py, PyAny>,
    om_phil: &Bound<'py, PyAny>,
    om_phob: &Bound<'py, PyAny>,
    bc_phil: &Bound<'py, PyAny>,
    bc_phob: &Bound<'py, PyAny>,
    su: &Bound<'py, PyAny>,
    ss_rh80_flag: bool,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
    aerosol_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let ac = extract_aerosol_constants(py, aerosol_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            p, dp, t, q, ss1, ss2, ss3, dd1, dd2, dd3, om_phil, om_phob, bc_phil, bc_phob, su,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_aerosol_optics_typed,
        (
            py,
            p,
            dp,
            t,
            q,
            ss1,
            ss2,
            ss3,
            dd1,
            dd2,
            dd3,
            om_phil,
            om_phob,
            bc_phil,
            bc_phob,
            su,
            ss_rh80_flag,
            tc,
            mc,
            ac
        )
    )
}

/// Diagnose CY49R1 `AER_LIDSIM` 532 nm molecular/aerosol lidar backscatter and attenuated signals.
#[pyfunction]
#[pyo3(signature = (p, dp, dz, t, ss1, ss2, ss3, dd1, dd2, dd3, om_phil, om_phob, bc_phil, bc_phob, su, rh, *, ss_rh80_flag=true, constants=None, aerosol_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_aerosol_lidar_532nm<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    dp: &Bound<'py, PyAny>,
    dz: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    ss1: &Bound<'py, PyAny>,
    ss2: &Bound<'py, PyAny>,
    ss3: &Bound<'py, PyAny>,
    dd1: &Bound<'py, PyAny>,
    dd2: &Bound<'py, PyAny>,
    dd3: &Bound<'py, PyAny>,
    om_phil: &Bound<'py, PyAny>,
    om_phob: &Bound<'py, PyAny>,
    bc_phil: &Bound<'py, PyAny>,
    bc_phob: &Bound<'py, PyAny>,
    su: &Bound<'py, PyAny>,
    rh: &Bound<'py, PyAny>,
    ss_rh80_flag: bool,
    constants: Option<&Bound<'py, PyAny>>,
    aerosol_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let ac = extract_aerosol_constants(py, aerosol_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            p, dp, dz, t, ss1, ss2, ss3, dd1, dd2, dd3, om_phil, om_phob, bc_phil, bc_phob, su, rh,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_aerosol_lidar_typed,
        (
            py,
            p,
            dp,
            dz,
            t,
            ss1,
            ss2,
            ss3,
            dd1,
            dd2,
            dd3,
            om_phil,
            om_phob,
            bc_phil,
            bc_phob,
            su,
            rh,
            ss_rh80_flag,
            tc,
            ac
        )
    )
}

pub(crate) fn register_physics_aerosol(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AerosolConstants>()?;
    m.add_class::<CamsHygroscopicExtinction>()?;
    m.add_function(wrap_pyfunction!(physics_diagnose_sea_salt_emission, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_dust_emission_potential,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_aerosol_optics_550nm, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_aerosol_lidar_532nm, m)?)?;
    Ok(())
}
