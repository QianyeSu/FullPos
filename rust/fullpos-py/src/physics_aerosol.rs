//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY49R1 aerosol surface emissions,
//! 550 nm optical properties (`AER_RAD`), and 532 nm lidar backscatter (`AER_LIDSIM`).

use std::collections::HashSet;

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::aerosol::{
    diagnose_aerosol_lidar_532nm_batch_with_constants,
    diagnose_aerosol_optics_550nm_batch_with_constants,
    diagnose_dust_emission_potential_batch_with_scheme,
    diagnose_sea_salt_emission_batch_with_constants, AerosolConstants as RustAerosolConstants,
    AerosolExtinctionModel, AerosolSpeciesSlices,
    CamsHygroscopicExtinction as RustCamsHygroscopicExtinction, DustEmissionScheme, SeaSaltScheme,
    ZeroAerosolExtinction, NUM_AERO_SPECIES,
};
use fullpos_physics::moist_thermo::MoistThermoConstants as RustMoistThermoConstants;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    dispatch_f32_f64, extract_mapping_items, extract_opt_f64, extract_opt_f64_array,
    extract_opt_u64, into_pyarray1, into_pyarray_dyn, type_name_str, unknown_key_err, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, borrow_req_typed, box_dict, extract_moist_constants,
    opt_slices_of, parse_enum_arg, slices_of,
};

/// Immutable, validated OpenIFS CY49R1 aerosol emission, 550 nm optics, and 532 nm lidar constants.
#[pyclass(frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AerosolConstants {
    pub(crate) inner: RustAerosolConstants,
}

#[inline(never)]
fn parse_aerosol_constants_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustAerosolConstants> {
    let items = extract_mapping_items(py, mapping, "AerosolConstants")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(AEROSOL_ALL_FIELDS.len());
    let mut inner = RustAerosolConstants::default();
    for (k, v) in items {
        match k.as_str() {
            "om_hydrophobic_rh_idx" => {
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
            }
            "dust_bin_weights" => {
                if !seen.insert("dust_bin_weights") {
                    return Err(PyValueError::new_err(format!(
                        "duplicate AerosolConstants field {k:?}"
                    )));
                }
                if let Some(arr) = extract_opt_f64_array::<3>(Some(&v), "dust_bin_weights")? {
                    inner.dust_bin_weights = arr;
                }
            }
            "grythe_d_um" => {
                if !seen.insert("grythe_d_um") {
                    return Err(PyValueError::new_err(format!(
                        "duplicate AerosolConstants field {k:?}"
                    )));
                }
                if let Some(arr) = extract_opt_f64_array::<3>(Some(&v), "grythe_d_um")? {
                    inner.grythe_d_um = arr;
                }
            }
            _ => {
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

macro_rules! define_aerosol_constants_bindings {
    ($($field:ident),+ $(,)?) => {
        const AEROSOL_F64_FIELDS: &[&str] = &[$(stringify!($field)),+];
        const AEROSOL_ALL_FIELDS: &[&str] = &[
            $(stringify!($field)),+,
            "om_hydrophobic_rh_idx",
            "dust_bin_weights",
            "grythe_d_um",
        ];

        fn aerosol_f64_mut<'a>(
            c: &'a mut RustAerosolConstants,
            key: &str,
        ) -> Option<(&'static str, &'a mut f64)> {
            match key {
                $(stringify!($field) => Some((stringify!($field), &mut c.$field)),)+
                _ => None,
            }
        }

        fn aerosol_f64_values(c: &RustAerosolConstants) -> [f64; AEROSOL_F64_FIELDS.len()] {
            [$(c.$field),+]
        }

        #[inline(never)]
        fn apply_aerosol_kwargs(
            mut inner: RustAerosolConstants,
            vals: &[Option<&Bound<'_, PyAny>>],
            om_hydrophobic_rh_idx: Option<&Bound<'_, PyAny>>,
            dust_bin_weights: Option<&Bound<'_, PyAny>>,
            grythe_d_um: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<AerosolConstants> {
            for (&name, opt) in AEROSOL_F64_FIELDS.iter().zip(vals.iter().copied()) {
                if let Some(v) = extract_opt_f64(opt, name)? {
                    let (_, slot) = aerosol_f64_mut(&mut inner, name).expect("valid field");
                    *slot = v;
                }
            }
            if let Some(idx) = extract_opt_u64(om_hydrophobic_rh_idx, "om_hydrophobic_rh_idx")? {
                inner.om_hydrophobic_rh_idx = usize::try_from(idx)
                    .map_err(|_| PyValueError::new_err("om_hydrophobic_rh_idx exceeds usize::MAX"))?;
            }
            if let Some(arr) = extract_opt_f64_array::<3>(dust_bin_weights, "dust_bin_weights")? {
                inner.dust_bin_weights = arr;
            }
            if let Some(arr) = extract_opt_f64_array::<3>(grythe_d_um, "grythe_d_um")? {
                inner.grythe_d_um = arr;
            }
            inner.validate().map_err(error_to_py)?;
            Ok(AerosolConstants { inner })
        }

        #[pymethods]
        impl AerosolConstants {
            $(
                #[getter]
                fn $field(&self) -> f64 {
                    self.inner.$field
                }
            )+

            #[new]
            #[pyo3(signature = (*, $($field = None),+, om_hydrophobic_rh_idx = None, dust_bin_weights = None, grythe_d_um = None))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                $($field: Option<&Bound<'_, PyAny>>),+,
                om_hydrophobic_rh_idx: Option<&Bound<'_, PyAny>>,
                dust_bin_weights: Option<&Bound<'_, PyAny>>,
                grythe_d_um: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                apply_aerosol_kwargs(
                    RustAerosolConstants::default(),
                    &[$($field),+],
                    om_hydrophobic_rh_idx,
                    dust_bin_weights,
                    grythe_d_um,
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
            fn dust_bin_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, self.inner.dust_bin_weights)
            }

            #[getter]
            fn grythe_d_um<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, self.inner.grythe_d_um)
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
                d.set_item("dust_bin_weights", PyTuple::new(py, self.inner.dust_bin_weights)?)?;
                d.set_item("grythe_d_um", PyTuple::new(py, self.inner.grythe_d_um)?)?;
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
                if self.inner.dust_bin_weights != def.dust_bin_weights {
                    d.set_item("dust_bin_weights", PyTuple::new(py, self.inner.dust_bin_weights)?)?;
                }
                if self.inner.grythe_d_um != def.grythe_d_um {
                    d.set_item("grythe_d_um", PyTuple::new(py, self.inner.grythe_d_um)?)?;
                }
                Ok(d)
            }

            #[pyo3(signature = (*, $($field = None),+, om_hydrophobic_rh_idx = None, dust_bin_weights = None, grythe_d_um = None))]
            #[allow(clippy::too_many_arguments)]
            fn replace(
                &self,
                $($field: Option<&Bound<'_, PyAny>>),+,
                om_hydrophobic_rh_idx: Option<&Bound<'_, PyAny>>,
                dust_bin_weights: Option<&Bound<'_, PyAny>>,
                grythe_d_um: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                apply_aerosol_kwargs(
                    self.inner,
                    &[$($field),+],
                    om_hydrophobic_rh_idx,
                    dust_bin_weights,
                    grythe_d_um,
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
                if self.inner.dust_bin_weights != def.dust_bin_weights {
                    parts.push(format!("dust_bin_weights={:?}", self.inner.dust_bin_weights));
                }
                if self.inner.grythe_d_um != def.grythe_d_um {
                    parts.push(format!("grythe_d_um={:?}", self.inner.grythe_d_um));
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
    };
}

define_aerosol_constants_bindings!(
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
    ssalt_tactic_rmmd_bin1,
    ssalt_tactic_rmmd_bin2,
    ssalt_tactic_rmmd_bin3,
    ssalt_tactic_rho,
    ssalt_tactic_c1,
    ssalt_tactic_c2,
    ssalt_tactic_c3,
    ssalt_tactic_c4,
    ssalt_tactic_lim1,
    ssalt_tactic_lim2,
    ssalt_tactic_lim3,
    ssalt_tactic_lim4,
    dust_tactic_rcoefdust,
    dust_tactic_rho,
    dust_tactic_z0sal,
    dust_tactic_repsdd,
    dust_tactic_rcv_kok,
    dust_tactic_lambda_kok,
    dust_tactic_ds_kok,
    dust_tactic_sigmas_kok,
    dust_tactic_rwpwp,
    dust_tactic_rwsat,
    dust_tactic_lsm_min,
    dust_tactic_bare_min,
    tactic_dust_rvonkar,
    dust_z0s_m,
    lidar_wl_532_m,
    lidar_rlidelt,
    tactic_dust_dp0_cm,
    tactic_dust_deldp,
    lidar_rlins,
    lidar_zboltz,
    lidar_rlicls,
    lidar_max_two_way_tau,
    alf_550_bc,
    omg_550_bc,
    asy_550_bc,
    alf_532_bc,
    rali_532_bc,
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
            (3, SeaSaltScheme::Tactic),
            (4, SeaSaltScheme::TacticNoSst),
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
            ("3", SeaSaltScheme::Tactic),
            ("tactic", SeaSaltScheme::Tactic),
            ("tactic_sst", SeaSaltScheme::Tactic),
            ("4", SeaSaltScheme::TacticNoSst),
            ("tactic_nosst", SeaSaltScheme::TacticNoSst),
            ("tactic_no_sst", SeaSaltScheme::TacticNoSst),
        ],
    )
}

fn parse_dust_emission_scheme(obj: Option<&Bound<'_, PyAny>>) -> PyResult<DustEmissionScheme> {
    parse_enum_arg(
        obj,
        "scheme",
        DustEmissionScheme::Cy49r1,
        &[
            (0, DustEmissionScheme::Cy49r1),
            (1, DustEmissionScheme::Tactic),
        ],
        &[
            ("0", DustEmissionScheme::Cy49r1),
            ("cy49r1", DustEmissionScheme::Cy49r1),
            ("ifs", DustEmissionScheme::Cy49r1),
            ("default", DustEmissionScheme::Cy49r1),
            ("aer_dustemis", DustEmissionScheme::Cy49r1),
            ("1", DustEmissionScheme::Tactic),
            ("tactic", DustEmissionScheme::Tactic),
            ("tactic_cmip6", DustEmissionScheme::Tactic),
            ("nddust2", DustEmissionScheme::Tactic),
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
    sand_frac: Option<&Bound<'py, PyAny>>,
    lsm: Option<&Bound<'py, PyAny>>,
    scheme: DustEmissionScheme,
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
    let opt_bufs = borrow_opt_typed::<T>(py, &[("sand_frac", sand_frac), ("lsm", lsm)], &shape)?;
    let s = slices_of(&bufs);
    let opt_s = opt_slices_of(&opt_bufs);
    let out = detach_scoped(py, || {
        diagnose_dust_emission_potential_batch_with_scheme(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            opt_s[0],
            opt_s[1],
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

/// Diagnose 3-bin OpenIFS desert dust surface emission `[kg m-2 s-1]` with shape `(3, *shape)`.
#[pyfunction]
#[pyo3(signature = (u_star, wind_gust, bare_soil_frac, clay_frac, soil_moisture, snow_depth, z0m, rho_air, *, sand_frac=None, lsm=None, scheme=None, constants=None, aerosol_constants=None))]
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
    sand_frac: Option<&Bound<'py, PyAny>>,
    lsm: Option<&Bound<'py, PyAny>>,
    scheme: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    aerosol_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let scheme_e = parse_dust_emission_scheme(scheme)?;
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
        &[sand_frac, lsm],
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
            sand_frac,
            lsm,
            scheme_e,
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
