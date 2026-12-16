//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY49R1/CY50R1 convection (`CUININ`, `CUANCAPE2`,
//! `CUBASEN`, `VDFHGHTN`, `CUASCN`, `CUCCDIA`, `CUDLFSN`, `CUDDRAFN`, `CUPDRA`), lightning (`CULIGHT`),
//! and lightning NOx (`CULINOX`).

#[path = "physics_convection_downdraft.rs"]
mod downdraft;
#[path = "physics_convection_lightning.rs"]
mod lightning;

use std::collections::HashSet;

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::convection::cape_plume::{
    diagnose_cape_cin_batch_with_constants, diagnose_convective_base_batch_with_constants,
    diagnose_edmf_pbl_batch_with_constants,
};
use fullpos_physics::convection::updraft::{
    diagnose_convective_ascent_batch_with_constants,
    diagnose_convective_cloud_diag_batch_with_constants,
};
use fullpos_physics::convection::{
    compute_njkt_from_pressure, diagnose_convective_env_init_batch_with_constants,
    ConvectionConstants as RustConvectionConstants,
    ConvectionDiagConfig as RustConvectionDiagConfig, NjktLevels as RustNjktLevels,
};
use numpy::Element;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d, borrow_nd_c, dispatch_f32_f64, extract_mapping_items, extract_opt_f64,
    extract_opt_f64_array, extract_opt_u64, into_pyarray1, into_pyarray_dyn, type_name_str,
    unknown_key_err, value_err, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, extract_opt_bool, opt_slices_of, slices_of,
};

macro_rules! define_convection_constants {
    (
        floats: [$($f:ident),+ $(,)?],
        arrays5: [$($a:ident),+ $(,)?],
        bools: [$($b:ident),+ $(,)?]
    ) => {
        /// Immutable, validated OpenIFS CY49R1 convection, EDMF PBL, and lightning constants.
        #[pyclass(name = "ConvectionConstants", frozen, module = "fullpos._fullpos_rs")]
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub(crate) struct PyConvectionConstants {
            pub(crate) inner: RustConvectionConstants,
        }

        const CONV_F64_FIELDS: &[&str] = &[$(stringify!($f)),+];
        const CONV_ARR5_FIELDS: &[&str] = &[$(stringify!($a)),+];
        const CONV_BOOL_FIELDS: &[&str] = &[$(stringify!($b)),+];
        const CONV_ALL_FIELDS: &[&str] = &[
            $(stringify!($f),)+ $(stringify!($a),)+ $(stringify!($b)),+
        ];

        fn conv_f64_mut<'a>(
            c: &'a mut RustConvectionConstants,
            key: &str,
        ) -> Option<(&'static str, &'a mut f64)> {
            match key {
                $(stringify!($f) => Some((stringify!($f), &mut c.$f)),)+
                _ => None,
            }
        }

        fn conv_arr5_mut<'a>(
            c: &'a mut RustConvectionConstants,
            key: &str,
        ) -> Option<(&'static str, &'a mut [f64; 5])> {
            match key {
                $(stringify!($a) => Some((stringify!($a), &mut c.$a)),)+
                _ => None,
            }
        }

        fn conv_bool_mut<'a>(
            c: &'a mut RustConvectionConstants,
            key: &str,
        ) -> Option<(&'static str, &'a mut bool)> {
            match key {
                $(stringify!($b) => Some((stringify!($b), &mut c.$b)),)+
                _ => None,
            }
        }

        fn conv_f64_values(c: &RustConvectionConstants) -> [f64; CONV_F64_FIELDS.len()] {
            [$(c.$f),+]
        }

        fn conv_arr5_values(c: &RustConvectionConstants) -> [[f64; 5]; CONV_ARR5_FIELDS.len()] {
            [$(c.$a),+]
        }

        fn conv_bool_values(c: &RustConvectionConstants) -> [bool; CONV_BOOL_FIELDS.len()] {
            [$(c.$b),+]
        }

        #[inline(never)]
        fn parse_conv_constants_mapping(
            py: Python<'_>,
            mapping: &Bound<'_, PyAny>,
        ) -> PyResult<RustConvectionConstants> {
            let items = extract_mapping_items(py, mapping, "ConvectionConstants")?;
            let mut seen: HashSet<&'static str> = HashSet::with_capacity(CONV_ALL_FIELDS.len());
            let mut inner = RustConvectionConstants::default();
            for (k, v) in items {
                let canon = if let Some((canon, slot)) = conv_f64_mut(&mut inner, &k) {
                    if let Some(parsed) = extract_opt_f64(Some(&v), canon)? {
                        *slot = parsed;
                    }
                    canon
                } else if let Some((canon, slot)) = conv_arr5_mut(&mut inner, &k) {
                    if let Some(parsed) = extract_opt_f64_array::<5>(Some(&v), canon)? {
                        *slot = parsed;
                    }
                    canon
                } else if let Some((canon, slot)) = conv_bool_mut(&mut inner, &k) {
                    if let Some(parsed) = extract_opt_bool(Some(&v), canon)? {
                        *slot = parsed;
                    }
                    canon
                } else {
                    return Err(unknown_key_err("ConvectionConstants", &k, CONV_ALL_FIELDS));
                };
                if !seen.insert(canon) {
                    return Err(PyValueError::new_err(format!(
                        "duplicate ConvectionConstants field {k:?}"
                    )));
                }
            }
            inner.validate().map_err(error_to_py)?;
            Ok(inner)
        }

        #[inline(never)]
        fn apply_conv_kwargs(
            mut inner: RustConvectionConstants,
            fvals: &[Option<&Bound<'_, PyAny>>],
            avals: &[Option<&Bound<'_, PyAny>>],
            bvals: &[Option<&Bound<'_, PyAny>>],
        ) -> PyResult<PyConvectionConstants> {
            for (&name, opt) in CONV_F64_FIELDS.iter().zip(fvals.iter().copied()) {
                if let Some(v) = extract_opt_f64(opt, name)? {
                    let (_, slot) = conv_f64_mut(&mut inner, name).expect("valid field");
                    *slot = v;
                }
            }
            for (&name, opt) in CONV_ARR5_FIELDS.iter().zip(avals.iter().copied()) {
                if let Some(v) = extract_opt_f64_array::<5>(opt, name)? {
                    let (_, slot) = conv_arr5_mut(&mut inner, name).expect("valid field");
                    *slot = v;
                }
            }
            for (&name, opt) in CONV_BOOL_FIELDS.iter().zip(bvals.iter().copied()) {
                if let Some(v) = extract_opt_bool(opt, name)? {
                    let (_, slot) = conv_bool_mut(&mut inner, name).expect("valid field");
                    *slot = v;
                }
            }
            inner.validate().map_err(error_to_py)?;
            Ok(PyConvectionConstants { inner })
        }

        #[inline(never)]
        fn conv_fields_to_dict<'py>(
            py: Python<'py>,
            c: &RustConvectionConstants,
            only_overrides: bool,
        ) -> PyResult<Bound<'py, PyDict>> {
            let def = RustConvectionConstants::default();
            let d = PyDict::new(py);
            for ((&name, val), dval) in CONV_F64_FIELDS
                .iter()
                .zip(conv_f64_values(c))
                .zip(conv_f64_values(&def))
            {
                if !only_overrides || val != dval {
                    d.set_item(name, val)?;
                }
            }
            for ((&name, val), dval) in CONV_ARR5_FIELDS
                .iter()
                .zip(conv_arr5_values(c))
                .zip(conv_arr5_values(&def))
            {
                if !only_overrides || val != dval {
                    d.set_item(name, PyTuple::new(py, val)?)?;
                }
            }
            for ((&name, val), dval) in CONV_BOOL_FIELDS
                .iter()
                .zip(conv_bool_values(c))
                .zip(conv_bool_values(&def))
            {
                if !only_overrides || val != dval {
                    d.set_item(name, val)?;
                }
            }
            Ok(d)
        }

        #[pymethods]
        impl PyConvectionConstants {
            #[new]
            #[pyo3(signature = (*, $($f = None,)+ $($a = None,)+ $($b = None),+))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                $($f: Option<&Bound<'_, PyAny>>,)+
                $($a: Option<&Bound<'_, PyAny>>,)+
                $($b: Option<&Bound<'_, PyAny>>,)+
            ) -> PyResult<Self> {
                apply_conv_kwargs(
                    RustConvectionConstants::default(),
                    &[$($f),+],
                    &[$($a),+],
                    &[$($b),+],
                )
            }

            #[classmethod]
            fn from_mapping(
                cls: &Bound<'_, pyo3::types::PyType>,
                mapping: &Bound<'_, PyAny>,
            ) -> PyResult<Self> {
                Ok(Self {
                    inner: parse_conv_constants_mapping(cls.py(), mapping)?,
                })
            }

            $(
                #[getter]
                fn $f(&self) -> f64 {
                    self.inner.$f
                }
            )+
            $(
                #[getter]
                fn $a<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                    PyTuple::new(py, self.inner.$a)
                }
            )+
            $(
                #[getter]
                fn $b(&self) -> bool {
                    self.inner.$b
                }
            )+

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                conv_fields_to_dict(py, &self.inner, false)
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                conv_fields_to_dict(py, &self.inner, true)
            }

            #[pyo3(signature = (*, $($f = None,)+ $($a = None,)+ $($b = None),+))]
            #[allow(clippy::too_many_arguments)]
            fn replace(
                &self,
                $($f: Option<&Bound<'_, PyAny>>,)+
                $($a: Option<&Bound<'_, PyAny>>,)+
                $($b: Option<&Bound<'_, PyAny>>,)+
            ) -> PyResult<Self> {
                apply_conv_kwargs(self.inner, &[$($f),+], &[$($a),+], &[$($b),+])
            }

            fn __repr__(&self) -> String {
                if self.inner.is_default() {
                    return "ConvectionConstants()".to_string();
                }
                let def = RustConvectionConstants::default();
                let mut parts = Vec::new();
                for ((&name, val), dval) in CONV_F64_FIELDS
                    .iter()
                    .zip(conv_f64_values(&self.inner))
                    .zip(conv_f64_values(&def))
                {
                    if val != dval {
                        parts.push(format!("{name}={val:?}"));
                    }
                }
                for ((&name, val), dval) in CONV_ARR5_FIELDS
                    .iter()
                    .zip(conv_arr5_values(&self.inner))
                    .zip(conv_arr5_values(&def))
                {
                    if val != dval {
                        parts.push(format!("{name}={val:?}"));
                    }
                }
                for ((&name, val), dval) in CONV_BOOL_FIELDS
                    .iter()
                    .zip(conv_bool_values(&self.inner))
                    .zip(conv_bool_values(&def))
                {
                    if val != dval {
                        parts.push(format!("{name}={val:?}"));
                    }
                }
                format!("ConvectionConstants({})", parts.join(", "))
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

define_convection_constants!(
    floats: [
        entrorg,
        entr_rh,
        entshalp,
        detrpen,
        entstpc1,
        entstpc2,
        entstpc3,
        entrdd,
        rmfdeps,
        rmfdepss,
        dd_precip_flux_factor,
        dd_lfs_mix_frac,
        dd_max_entr_frac,
        dd_max_mf_up_frac,
        dd_t_min_k,
        dd_t_max_k,
        cupdra_entr_org_factor,
        cupdra_cldmax,
        cupdra_precip_frac,
        cupdra_buo_weight,
        cupdra_drag_weight,
        rprcon,
        rmfcmin,
        rmfcfl,
        rmflia,
        rdepths,
        rcucov,
        rcpecons,
        rcvrfactor,
        rtaumel,
        rhebc,
        rtaua,
        rtaulim,
        rtaufac,
        rxmin,
        rmincape,
        rmincin,
        rcapdcycl,
        rcapqadv,
        rbase0,
        rlmin,
        rplrg,
        rpldare,
        cuancape_p_low_pa,
        cuancape_ml50_pa,
        cuancape_ml100_pa,
        cuancape_max_dp_pa,
        bolton_lcl_c0,
        bolton_lcl_c1,
        bolton_lcl_c2,
        lcl_t_min_k,
        cape_q_mix_min,
        cape_q_sat_min,
        cape_ml_scan_dp_pa,
        cape_ml_depth_pa,
        cape_cin_cutoff_j_kg,
        cubasen_ustar_min_m_s,
        cubasen_buoy_scale,
        cubasen_wstar_scale,
        cubasen_wu2h_offset,
        cubasen_sfc_dt_max_k,
        cubasen_sfc_dq_max,
        cubasen_plume_dt_max_k,
        cubasen_plume_dq_max,
        cubasen_land_rh_trigger,
        cubasen_land_qa_boost,
        cubasen_land_dq_floor,
        cubasen_ml_scan_dp_pa,
        cubasen_ml_depth_pa,
        cubasen_qmax,
        vdf_parcel_excess_k,
        vdf_parcel_q_excess,
        vdf_ri_cap,
        vdf_eis_sc_threshold_k,
        vdf_repdu2,
        vdf_cm,
        edmf_dry_mflx_exp,
        ligh_cdepth_min,
        ligh_cold_depth_min,
        ligh_cape_min,
        ligh_cbase_min_km,
        ligh_cbase_max_km,
        ligh_zhbmax_km,
        ligh_precmx_min,
        ligh_land_beta,
        ligh_sea_beta,
        ligh_charge_scale,
        ligh_linox_scaling,
        ligh_graup_fall_ms,
        ligh_snow_fall_ms,
        ligh_area_ref_scale,
        ligh_area_exp,
        ligh_flash_energy_j,
        ligh_no_per_j,
        ligh_no_molar_mass_kg,
        glaciated_rticecu_offset,
        unglaciated_rticecu_offset,
        rtbercu_offset,
        ligh_grewe_coeff,
        ligh_grewe_exp,
        ligh_ap_area_ref_km2,
        ligh_ap_precip_min_mm_day,
        ligh_ap_precip_cap_mm_day,
        ligh_ap_cold_depth_min_km,
        ligh_ap_cold_depth_cg_thresh_km,
        ligh_ap_cg_min_frac,
        ligh_lopez1_warm_depth_min_km,
        ligh_lopez1_land_coeff,
        ligh_lopez1_sea_coeff,
        ligh_lopez2_warm_depth_min_km,
        ligh_lopez2_cdepth_min_km,
        ligh_lopez2_w_min_ms,
        ligh_lopez2_land_coeff,
        ligh_lopez2_sea_coeff,
        ligh_lopez3_warm_depth_min_km,
        ligh_lopez3_cdepth_min_km,
        ligh_lopez3_w_min_ms,
        ligh_lopez3_land_coeff,
        ligh_lopez3_sea_coeff,
        ligh_meijer_cdepth_min_km,
        ligh_meijer_flash_scale,
        ligh_meijer_sea_factor,
        ligh_pr93_land_coeff,
        ligh_pr93_land_exp,
        ligh_pr93_sea_coeff,
        ligh_pr93_sea_exp,
        ligh_pr94_cold_depth_min_km,
        ligh_pr94_cold_depth_max_km
    ],
    arrays5: [
        ligh_ap_land_poly,
        ligh_ap_ocean_poly,
        ligh_pr94_cg_poly
    ],
    bools: [
        lmfpen,
        lmfscv,
        lmfmid,
        lmfdd,
        lmfglac,
        lscvliq,
        lmfwetb,
        lmfenthcons,
        lnewtau,
        ligh_cshape
    ]
);

/// Diagnostic configuration for convective plume entrainment and CAPE threshold.
#[pyclass(name = "ConvectionDiagConfig", frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PyConvectionDiagConfig {
    pub(crate) inner: RustConvectionDiagConfig,
}

impl PyConvectionDiagConfig {
    fn validate_inner(inner: &RustConvectionDiagConfig) -> PyResult<()> {
        inner
            .to_convection_constants()
            .validate()
            .map_err(error_to_py)
    }
}

fn parse_diag_config_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustConvectionDiagConfig> {
    const FIELDS: &[&str] = &["entrainment_rate", "cape_threshold_j_kg"];
    let items = extract_mapping_items(py, mapping, "ConvectionDiagConfig")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(FIELDS.len());
    let mut inner = RustConvectionDiagConfig::default();
    for (k, v) in items {
        let (canon, slot): (&'static str, &mut f64) = match k.as_str() {
            "entrainment_rate" => ("entrainment_rate", &mut inner.entrainment_rate),
            "cape_threshold_j_kg" => ("cape_threshold_j_kg", &mut inner.cape_threshold_j_kg),
            _ => return Err(unknown_key_err("ConvectionDiagConfig", &k, FIELDS)),
        };
        if !seen.insert(canon) {
            return Err(PyValueError::new_err(format!(
                "duplicate ConvectionDiagConfig field {k:?}"
            )));
        }
        if let Some(parsed) = extract_opt_f64(Some(&v), canon)? {
            *slot = parsed;
        }
    }
    PyConvectionDiagConfig::validate_inner(&inner)?;
    Ok(inner)
}

#[pymethods]
impl PyConvectionDiagConfig {
    #[new]
    #[pyo3(signature = (*, entrainment_rate=None, cape_threshold_j_kg=None))]
    fn new(
        entrainment_rate: Option<&Bound<'_, PyAny>>,
        cape_threshold_j_kg: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = RustConvectionDiagConfig::default();
        if let Some(v) = extract_opt_f64(entrainment_rate, "entrainment_rate")? {
            inner.entrainment_rate = v;
        }
        if let Some(v) = extract_opt_f64(cape_threshold_j_kg, "cape_threshold_j_kg")? {
            inner.cape_threshold_j_kg = v;
        }
        Self::validate_inner(&inner)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_diag_config_mapping(cls.py(), mapping)?,
        })
    }

    #[getter]
    fn entrainment_rate(&self) -> f64 {
        self.inner.entrainment_rate
    }
    #[getter]
    fn cape_threshold_j_kg(&self) -> f64 {
        self.inner.cape_threshold_j_kg
    }
    #[getter]
    fn is_default(&self) -> bool {
        self.inner == RustConvectionDiagConfig::default()
    }

    fn to_convection_constants(&self) -> PyConvectionConstants {
        PyConvectionConstants {
            inner: self.inner.to_convection_constants(),
        }
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("entrainment_rate", self.inner.entrainment_rate)?;
        d.set_item("cape_threshold_j_kg", self.inner.cape_threshold_j_kg)?;
        Ok(d)
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustConvectionDiagConfig::default();
        let d = PyDict::new(py);
        if self.inner.entrainment_rate != def.entrainment_rate {
            d.set_item("entrainment_rate", self.inner.entrainment_rate)?;
        }
        if self.inner.cape_threshold_j_kg != def.cape_threshold_j_kg {
            d.set_item("cape_threshold_j_kg", self.inner.cape_threshold_j_kg)?;
        }
        Ok(d)
    }

    #[pyo3(signature = (*, entrainment_rate=None, cape_threshold_j_kg=None))]
    fn replace(
        &self,
        entrainment_rate: Option<&Bound<'_, PyAny>>,
        cape_threshold_j_kg: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = self.inner;
        if let Some(v) = extract_opt_f64(entrainment_rate, "entrainment_rate")? {
            inner.entrainment_rate = v;
        }
        if let Some(v) = extract_opt_f64(cape_threshold_j_kg, "cape_threshold_j_kg")? {
            inner.cape_threshold_j_kg = v;
        }
        Self::validate_inner(&inner)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        if self.is_default() {
            return "ConvectionDiagConfig()".to_string();
        }
        let def = RustConvectionDiagConfig::default();
        let mut parts = Vec::new();
        if self.inner.entrainment_rate != def.entrainment_rate {
            parts.push(format!(
                "entrainment_rate={:?}",
                self.inner.entrainment_rate
            ));
        }
        if self.inner.cape_threshold_j_kg != def.cape_threshold_j_kg {
            parts.push(format!(
                "cape_threshold_j_kg={:?}",
                self.inner.cape_threshold_j_kg
            ));
        }
        format!("ConvectionDiagConfig({})", parts.join(", "))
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

/// 0-based vertical pressure-threshold level indices (`NJKT1..8`) from OpenIFS CY49R1 `SUCUMF`.
#[pyclass(name = "NjktLevels", frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PyNjktLevels {
    pub(crate) inner: RustNjktLevels,
}

const NJKT_FIELDS: &[&str] = &[
    "njkt1", "njkt2", "njkt3", "njkt4", "njkt5", "njkt6", "njkt7", "njkt8",
];

fn njkt_slot<'a>(n: &'a mut RustNjktLevels, key: &str) -> Option<(&'static str, &'a mut usize)> {
    match key {
        "njkt1" => Some(("njkt1", &mut n.njkt1)),
        "njkt2" => Some(("njkt2", &mut n.njkt2)),
        "njkt3" => Some(("njkt3", &mut n.njkt3)),
        "njkt4" => Some(("njkt4", &mut n.njkt4)),
        "njkt5" => Some(("njkt5", &mut n.njkt5)),
        "njkt6" => Some(("njkt6", &mut n.njkt6)),
        "njkt7" => Some(("njkt7", &mut n.njkt7)),
        "njkt8" => Some(("njkt8", &mut n.njkt8)),
        _ => None,
    }
}

pub(super) fn parse_idx_arg(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    let val = extract_opt_u64(Some(obj), name)?
        .ok_or_else(|| PyTypeError::new_err(format!("{name} must be a non-negative integer")))?;
    usize::try_from(val).map_err(|_| PyValueError::new_err(format!("{name} exceeds usize::MAX")))
}

pub(super) fn parse_opt_idx_arg(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<usize>> {
    obj.filter(|v| !v.is_none())
        .map(|v| parse_idx_arg(v, name))
        .transpose()
}

fn parse_njkt_mapping(py: Python<'_>, mapping: &Bound<'_, PyAny>) -> PyResult<RustNjktLevels> {
    let items = extract_mapping_items(py, mapping, "NjktLevels")?;
    let mut seen: HashSet<&'static str> = HashSet::with_capacity(NJKT_FIELDS.len());
    let mut inner = RustNjktLevels::default();
    for (k, v) in items {
        let Some((canon, slot)) = njkt_slot(&mut inner, &k) else {
            return Err(unknown_key_err("NjktLevels", &k, NJKT_FIELDS));
        };
        if !seen.insert(canon) {
            return Err(PyValueError::new_err(format!(
                "duplicate NjktLevels field {k:?}"
            )));
        }
        if let Some(u) = extract_opt_u64(Some(&v), canon)? {
            *slot = usize::try_from(u)
                .map_err(|_| PyValueError::new_err(format!("{canon} exceeds usize::MAX")))?;
        }
    }
    Ok(inner)
}

#[pymethods]
impl PyNjktLevels {
    #[new]
    #[pyo3(signature = (*, njkt1=None, njkt2=None, njkt3=None, njkt4=None, njkt5=None, njkt6=None, njkt7=None, njkt8=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        njkt1: Option<&Bound<'_, PyAny>>,
        njkt2: Option<&Bound<'_, PyAny>>,
        njkt3: Option<&Bound<'_, PyAny>>,
        njkt4: Option<&Bound<'_, PyAny>>,
        njkt5: Option<&Bound<'_, PyAny>>,
        njkt6: Option<&Bound<'_, PyAny>>,
        njkt7: Option<&Bound<'_, PyAny>>,
        njkt8: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = RustNjktLevels {
            njkt1: parse_opt_idx_arg(njkt1, "njkt1")?.unwrap_or(0),
            njkt2: parse_opt_idx_arg(njkt2, "njkt2")?.unwrap_or(0),
            njkt3: parse_opt_idx_arg(njkt3, "njkt3")?.unwrap_or(0),
            njkt4: parse_opt_idx_arg(njkt4, "njkt4")?.unwrap_or(0),
            njkt5: parse_opt_idx_arg(njkt5, "njkt5")?.unwrap_or(0),
            njkt6: parse_opt_idx_arg(njkt6, "njkt6")?.unwrap_or(0),
            njkt7: parse_opt_idx_arg(njkt7, "njkt7")?.unwrap_or(0),
            njkt8: parse_opt_idx_arg(njkt8, "njkt8")?.unwrap_or(0),
        };
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_mapping(
        cls: &Bound<'_, pyo3::types::PyType>,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: parse_njkt_mapping(cls.py(), mapping)?,
        })
    }

    #[getter]
    fn njkt1(&self) -> usize {
        self.inner.njkt1
    }
    #[getter]
    fn njkt2(&self) -> usize {
        self.inner.njkt2
    }
    #[getter]
    fn njkt3(&self) -> usize {
        self.inner.njkt3
    }
    #[getter]
    fn njkt4(&self) -> usize {
        self.inner.njkt4
    }
    #[getter]
    fn njkt5(&self) -> usize {
        self.inner.njkt5
    }
    #[getter]
    fn njkt6(&self) -> usize {
        self.inner.njkt6
    }
    #[getter]
    fn njkt7(&self) -> usize {
        self.inner.njkt7
    }
    #[getter]
    fn njkt8(&self) -> usize {
        self.inner.njkt8
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("njkt1", self.inner.njkt1)?;
        d.set_item("njkt2", self.inner.njkt2)?;
        d.set_item("njkt3", self.inner.njkt3)?;
        d.set_item("njkt4", self.inner.njkt4)?;
        d.set_item("njkt5", self.inner.njkt5)?;
        d.set_item("njkt6", self.inner.njkt6)?;
        d.set_item("njkt7", self.inner.njkt7)?;
        d.set_item("njkt8", self.inner.njkt8)?;
        Ok(d)
    }

    #[pyo3(signature = (*, njkt1=None, njkt2=None, njkt3=None, njkt4=None, njkt5=None, njkt6=None, njkt7=None, njkt8=None))]
    #[allow(clippy::too_many_arguments)]
    fn replace(
        &self,
        njkt1: Option<&Bound<'_, PyAny>>,
        njkt2: Option<&Bound<'_, PyAny>>,
        njkt3: Option<&Bound<'_, PyAny>>,
        njkt4: Option<&Bound<'_, PyAny>>,
        njkt5: Option<&Bound<'_, PyAny>>,
        njkt6: Option<&Bound<'_, PyAny>>,
        njkt7: Option<&Bound<'_, PyAny>>,
        njkt8: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = self.inner;
        if let Some(v) = parse_opt_idx_arg(njkt1, "njkt1")? {
            inner.njkt1 = v;
        }
        if let Some(v) = parse_opt_idx_arg(njkt2, "njkt2")? {
            inner.njkt2 = v;
        }
        if let Some(v) = parse_opt_idx_arg(njkt3, "njkt3")? {
            inner.njkt3 = v;
        }
        if let Some(v) = parse_opt_idx_arg(njkt4, "njkt4")? {
            inner.njkt4 = v;
        }
        if let Some(v) = parse_opt_idx_arg(njkt5, "njkt5")? {
            inner.njkt5 = v;
        }
        if let Some(v) = parse_opt_idx_arg(njkt6, "njkt6")? {
            inner.njkt6 = v;
        }
        if let Some(v) = parse_opt_idx_arg(njkt7, "njkt7")? {
            inner.njkt7 = v;
        }
        if let Some(v) = parse_opt_idx_arg(njkt8, "njkt8")? {
            inner.njkt8 = v;
        }
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "NjktLevels(njkt1={}, njkt2={}, njkt3={}, njkt4={}, njkt5={}, njkt6={}, njkt7={}, njkt8={})",
            self.inner.njkt1,
            self.inner.njkt2,
            self.inner.njkt3,
            self.inner.njkt4,
            self.inner.njkt5,
            self.inner.njkt6,
            self.inner.njkt7,
            self.inner.njkt8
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

// ---------------------------------------------------------------------------
// Extraction, enum parsing, and array marshaling helpers
// ---------------------------------------------------------------------------

pub(super) fn extract_conv_constants(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustConvectionConstants>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(cfg) = val.extract::<PyRef<'_, PyConvectionDiagConfig>>() {
        let cc = cfg.inner.to_convection_constants();
        return Ok((!cc.is_default()).then_some(cc));
    }
    if let Ok(bound) = val.extract::<PyRef<'_, PyConvectionConstants>>() {
        return Ok((!bound.inner.is_default()).then_some(bound.inner));
    }
    let parsed = parse_conv_constants_mapping(py, val)?;
    Ok((!parsed.is_default()).then_some(parsed))
}

fn extract_njkt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<RustNjktLevels>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(bound) = val.extract::<PyRef<'_, PyNjktLevels>>() {
        return Ok(Some(bound.inner));
    }
    Ok(Some(parse_njkt_mapping(py, val)?))
}

pub(super) fn parse_dtype_is_f32(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
    let Some(obj) = dtype.filter(|v| !v.is_none()) else {
        return Ok(false);
    };
    let name: String = if let Ok(s) = obj.extract::<String>() {
        s
    } else if let Ok(attr) = obj.getattr("name") {
        attr.extract()?
    } else {
        return Err(PyTypeError::new_err(format!(
            "dtype must be 'float32' or 'float64', got {}",
            type_name_str(obj)
        )));
    };
    match name.trim().to_ascii_lowercase().as_str() {
        "float32" | "f32" => Ok(true),
        "float64" | "f64" => Ok(false),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype {other:?}; expected 'float32' or 'float64'"
        ))),
    }
}

pub(super) fn borrow_req_elem<'py, E: Element + Copy>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
    dtype_name: &str,
    expected_shape: &[usize],
) -> PyResult<Vec<BufND<'py, E>>> {
    let mut out = Vec::with_capacity(items.len());
    for &(name, obj) in items {
        let buf = borrow_nd_c::<E>(py, obj, name, dtype_name)?;
        if buf.shape() != expected_shape {
            return Err(value_err(format!(
                "{name} shape {:?} does not match expected shape {expected_shape:?}",
                buf.shape()
            )));
        }
        out.push(buf);
    }
    Ok(out)
}

pub(super) fn borrow_opt_elem<'py, E: Element + Copy>(
    py: Python<'py>,
    items: &[(&str, Option<&Bound<'py, PyAny>>)],
    dtype_name: &str,
    expected_shape: &[usize],
) -> PyResult<Vec<Option<BufND<'py, E>>>> {
    let mut out = Vec::with_capacity(items.len());
    for &(name, opt) in items {
        let Some(obj) = opt.filter(|v| !v.is_none()) else {
            out.push(None);
            continue;
        };
        let buf = borrow_nd_c::<E>(py, obj, name, dtype_name)?;
        if buf.shape() != expected_shape {
            return Err(value_err(format!(
                "{name} shape {:?} does not match expected shape {expected_shape:?}",
                buf.shape()
            )));
        }
        out.push(Some(buf));
    }
    Ok(out)
}

pub(super) fn set_arrays<'py, E: Element>(
    py: Python<'py>,
    dict: &Bound<'py, PyDict>,
    entries: Vec<(&str, Vec<E>)>,
    shape: &[usize],
) -> PyResult<()> {
    for (name, vec) in entries {
        dict.set_item(name, into_pyarray_dyn(py, vec, shape)?)?;
    }
    Ok(())
}

fn run_cape_cin_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    njkt: Option<RustNjktLevels>,
    ldphylin: bool,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(py, &[("p", p), ("t", t), ("q", q)])?;
    let half = borrow_req_elem::<T>(py, &[("p_h", p_h)], T::DTYPE_NAME, &[nlev + 1, ncol])?;
    let fs = slices_of(&full);
    let ph_s = half[0].as_slice();
    let res = detach_scoped(py, || {
        diagnose_cape_cin_batch_with_constants(
            fs[0],
            ph_s,
            fs[1],
            fs[2],
            nlev,
            ncol,
            njkt,
            ldphylin,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![
            ("cape_thetae", res.cape_thetae),
            ("mucape", res.mucape),
            ("mlcape_50", res.mlcape_50),
            ("mlcape_100", res.mlcape_100),
            ("mucin", res.mucin),
            ("mlcin_50", res.mlcin_50),
            ("mlcin_100", res.mlcin_100),
            ("p_depl", res.p_depl),
        ],
        &[ncol],
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_env_init_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t_en: &Bound<'py, PyAny>,
    q_en: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    u_en: Option<&Bound<'py, PyAny>>,
    v_en: Option<&Bound<'py, PyAny>>,
    njkt2: Option<usize>,
    ldphylin: bool,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("t_en", t_en),
            ("q_en", q_en),
            ("q_sen", q_sen),
            ("geom", geom),
        ],
    )?;
    let opt = borrow_opt_typed::<T>(py, &[("u_en", u_en), ("v_en", v_en)], &[nlev, ncol])?;
    let half = borrow_req_elem::<T>(
        py,
        &[("geom_h", geom_h), ("p_h", p_h)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let fs = slices_of(&full);
    let os = opt_slices_of(&opt);
    let hs = slices_of(&half);
    let res = detach_scoped(py, || {
        diagnose_convective_env_init_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            os[0],
            os[1],
            fs[3],
            hs[0],
            hs[1],
            nlev,
            ncol,
            njkt2,
            ldphylin,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![
            ("t_enh", res.t_enh),
            ("q_enh", res.q_enh),
            ("q_senh", res.q_senh),
            ("t_u", res.t_u),
            ("q_u", res.q_u),
            ("t_d", res.t_d),
            ("q_d", res.q_d),
            ("u_u", res.u_u),
            ("v_u", res.v_u),
            ("u_d", res.u_d),
            ("v_d", res.v_d),
            ("l_u", res.l_u),
        ],
        &[nlev, ncol],
    )?;
    d.set_item("klab", into_pyarray_dyn(py, res.klab, &[nlev, ncol])?)?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_conv_base_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t_enh: &Bound<'py, PyAny>,
    q_enh: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    q_hfl_sfc: &Bound<'py, PyAny>,
    ahfs_sfc: &Bound<'py, PyAny>,
    kmfl_sfc: &Bound<'py, PyAny>,
    t_en: &Bound<'py, PyAny>,
    q_en: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    t_enqa: Option<&Bound<'py, PyAny>>,
    ldmixs: bool,
    ldtdkmf: bool,
    kindex: Option<usize>,
    njkt: Option<RustNjktLevels>,
    ldphylin: bool,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("t_enh", t_enh),
            ("q_enh", q_enh),
            ("t_en", t_en),
            ("q_en", q_en),
            ("q_sen", q_sen),
            ("geom", geom),
        ],
    )?;
    let opt_full = borrow_opt_typed::<T>(py, &[("t_enqa", t_enqa)], &[nlev, ncol])?;
    let half = borrow_req_elem::<T>(
        py,
        &[("geom_h", geom_h), ("p_h", p_h)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let sfc = borrow_req_elem::<T>(
        py,
        &[
            ("q_hfl_sfc", q_hfl_sfc),
            ("ahfs_sfc", ahfs_sfc),
            ("kmfl_sfc", kmfl_sfc),
        ],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let b_land = borrow_req_elem::<bool>(py, &[("ldland", ldland)], "bool", &[ncol])?;
    let (fs, hs, ss) = (slices_of(&full), slices_of(&half), slices_of(&sfc));
    let t_enqa_s = opt_full[0].as_ref().map(BufND::as_slice);
    let ldland_s = b_land[0].as_slice();
    let res = detach_scoped(py, || {
        diagnose_convective_base_batch_with_constants(
            fs[0],
            fs[1],
            hs[0],
            hs[1],
            ss[0],
            ss[1],
            t_enqa_s,
            ss[2],
            fs[2],
            fs[3],
            fs[4],
            fs[5],
            ldland_s,
            ldmixs,
            ldtdkmf,
            kindex,
            njkt,
            ldphylin,
            nlev,
            ncol,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![
            ("t_u", res.t_u),
            ("q_u", res.q_u),
            ("l_u", res.l_u),
            ("wu2_h", res.wu2_h),
        ],
        &[nlev, ncol],
    )?;
    d.set_item("klab", into_pyarray_dyn(py, res.klab, &[nlev, ncol])?)?;
    set_arrays(
        py,
        &d,
        vec![("w_ubase", res.w_ubase), ("cape", res.cape)],
        &[ncol],
    )?;
    set_arrays(
        py,
        &d,
        vec![("ldcum", res.ldcum), ("ldsc", res.ldsc)],
        &[ncol],
    )?;
    set_arrays(
        py,
        &d,
        vec![
            ("kcbot", res.kcbot),
            ("kbotsc", res.kbotsc),
            ("kctop", res.kctop),
            ("kdpl", res.kdpl),
        ],
        &[ncol],
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_edmf_pbl_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    pblh: &Bound<'py, PyAny>,
    kmfl: &Bound<'py, PyAny>,
    khfl: &Bound<'py, PyAny>,
    kqfl: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    slgsm1: Option<&Bound<'py, PyAny>>,
    qe: Option<&Bound<'py, PyAny>>,
    ptmst: f64,
    use_eis: bool,
    ldphylin: bool,
    njkt: Option<RustNjktLevels>,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("t", t),
            ("q", q),
            ("u", u),
            ("v", v),
            ("p", p),
            ("geom", geom),
        ],
    )?;
    let opt_full = borrow_opt_typed::<T>(py, &[("slgsm1", slgsm1), ("qe", qe)], &[nlev, ncol])?;
    let half = borrow_req_elem::<T>(
        py,
        &[("p_h", p_h), ("geom_h", geom_h)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let sfc = borrow_req_elem::<T>(
        py,
        &[
            ("pblh", pblh),
            ("kmfl", kmfl),
            ("khfl", khfl),
            ("kqfl", kqfl),
        ],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let b_land = borrow_req_elem::<bool>(py, &[("ldland", ldland)], "bool", &[ncol])?;
    let (fs, os, hs, ss) = (
        slices_of(&full),
        opt_slices_of(&opt_full),
        slices_of(&half),
        slices_of(&sfc),
    );
    let ldland_s = b_land[0].as_slice();
    let res = detach_scoped(py, || {
        diagnose_edmf_pbl_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            fs[3],
            fs[4],
            hs[0],
            fs[5],
            hs[1],
            ss[0],
            ss[1],
            ss[2],
            ss[3],
            os[0],
            os[1],
            ldland_s,
            ptmst,
            use_eis,
            ldphylin,
            njkt,
            nlev,
            ncol,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    d.set_item("kpbltype", into_pyarray1(py, res.kpbltype))?;
    set_arrays(
        py,
        &d,
        vec![
            ("zinv", res.zinv),
            ("zcldbase", res.zcldbase),
            ("khvfl", res.khvfl),
            ("eis", res.eis),
        ],
        &[ncol],
    )?;
    set_arrays(
        py,
        &d,
        vec![
            ("kcldbase", res.kcldbase),
            ("kcldtop", res.kcldtop),
            ("kinv", res.kinv),
        ],
        &[ncol],
    )?;
    set_arrays(
        py,
        &d,
        vec![
            ("mflx", res.mflx),
            ("slg_uh", res.slg_uh),
            ("qt_uh", res.qt_uh),
        ],
        &[nlev + 1, ncol],
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_conv_ascent_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t_enh: &Bound<'py, PyAny>,
    q_enh: &Bound<'py, PyAny>,
    t_en: &Bound<'py, PyAny>,
    q_en: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    litot: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    vervel: &Bound<'py, PyAny>,
    t_u: &Bound<'py, PyAny>,
    q_u: &Bound<'py, PyAny>,
    l_u: &Bound<'py, PyAny>,
    klab: &Bound<'py, PyAny>,
    w_ubase: &Bound<'py, PyAny>,
    mfub: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    ktype: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kdpl: &Bound<'py, PyAny>,
    ptsphy: f64,
    ldtdkmf: bool,
    ldphylin: bool,
    njkt7: Option<usize>,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("t_enh", t_enh),
            ("q_enh", q_enh),
            ("t_en", t_en),
            ("q_en", q_en),
            ("q_sen", q_sen),
            ("litot", litot),
            ("geom", geom),
            ("p", p),
            ("vervel", vervel),
            ("t_u", t_u),
            ("q_u", q_u),
            ("l_u", l_u),
        ],
    )?;
    let half = borrow_req_elem::<T>(
        py,
        &[("geom_h", geom_h), ("p_h", p_h)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let klab_b = borrow_req_elem::<u8>(py, &[("klab", klab)], "uint8", &[nlev, ncol])?;
    let sfc_f = borrow_req_elem::<T>(
        py,
        &[("w_ubase", w_ubase), ("mfub", mfub)],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let sfc_b = borrow_req_elem::<bool>(py, &[("ldcum", ldcum)], "bool", &[ncol])?;
    let sfc_u8 = borrow_req_elem::<u8>(py, &[("ktype", ktype)], "uint8", &[ncol])?;
    let sfc_u32 =
        borrow_req_elem::<u32>(py, &[("kcbot", kcbot), ("kdpl", kdpl)], "uint32", &[ncol])?;
    let (fs, hs, sf) = (slices_of(&full), slices_of(&half), slices_of(&sfc_f));
    let (klab_s, ldcum_s, ktype_s, u32s) = (
        klab_b[0].as_slice(),
        sfc_b[0].as_slice(),
        sfc_u8[0].as_slice(),
        slices_of(&sfc_u32),
    );
    let res = detach_scoped(py, || {
        diagnose_convective_ascent_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            fs[3],
            fs[4],
            fs[5],
            fs[6],
            hs[0],
            fs[7],
            hs[1],
            fs[8],
            fs[9],
            fs[10],
            fs[11],
            klab_s,
            sf[0],
            sf[1],
            ldcum_s,
            ktype_s,
            u32s[0],
            u32s[1],
            ptsphy,
            ldtdkmf,
            ldphylin,
            njkt7,
            nlev,
            ncol,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![
            ("t_u", res.t_u),
            ("q_u", res.q_u),
            ("l_u", res.l_u),
            ("l_rain", res.l_rain),
            ("mfu", res.mfu),
            ("mfu_s", res.mfu_s),
            ("mfu_q", res.mfu_q),
            ("mfu_l", res.mfu_l),
            ("lude", res.lude),
            ("mfude_rate", res.mfude_rate),
            ("dmfup", res.dmfup),
            ("dmfen", res.dmfen),
            ("kine_u", res.kine_u),
        ],
        &[nlev, ncol],
    )?;
    d.set_item("klab", into_pyarray_dyn(py, res.klab, &[nlev, ncol])?)?;
    d.set_item("w_mean", into_pyarray1(py, res.w_mean))?;
    set_arrays(
        py,
        &d,
        vec![("kctop", res.kctop), ("kcbot", res.kcbot)],
        &[ncol],
    )?;
    d.set_item("ktype", into_pyarray1(py, res.ktype))?;
    set_arrays(
        py,
        &d,
        vec![("ldcum", res.ldcum), ("lscvflag", res.lscvflag)],
        &[ncol],
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_conv_cloud_diag_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    q_u: &Bound<'py, PyAny>,
    l_u: &Bound<'py, PyAny>,
    mfu: &Bound<'py, PyAny>,
    rain: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    arprc_in: Option<&Bound<'py, PyAny>>,
    ktopc_in: Option<&Bound<'py, PyAny>>,
    kbasec_in: Option<&Bound<'py, PyAny>>,
    kstep: usize,
    nradfr: usize,
    lecumf: bool,
    leradi: bool,
    ldphylin: bool,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(py, &[("q_u", q_u), ("l_u", l_u), ("mfu", mfu)])?;
    let rain_b = borrow_req_elem::<T>(py, &[("rain", rain)], T::DTYPE_NAME, &[ncol])?;
    let arprc_opt = borrow_opt_typed::<T>(py, &[("arprc_in", arprc_in)], &[ncol])?;
    let u32_req =
        borrow_req_elem::<u32>(py, &[("kcbot", kcbot), ("kctop", kctop)], "uint32", &[ncol])?;
    let u32_opt = borrow_opt_elem::<u32>(
        py,
        &[("ktopc_in", ktopc_in), ("kbasec_in", kbasec_in)],
        "uint32",
        &[ncol],
    )?;
    let b_req = borrow_req_elem::<bool>(py, &[("ldcum", ldcum)], "bool", &[ncol])?;
    let (fs, u32s, u32os) = (
        slices_of(&full),
        slices_of(&u32_req),
        opt_slices_of(&u32_opt),
    );
    let rain_s = rain_b[0].as_slice();
    let arprc_s = arprc_opt[0].as_ref().map(BufND::as_slice);
    let ldcum_s = b_req[0].as_slice();
    let res = detach_scoped(py, || {
        diagnose_convective_cloud_diag_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            rain_s,
            u32s[0],
            u32s[1],
            ldcum_s,
            arprc_s,
            u32os[0],
            u32os[1],
            kstep,
            nradfr,
            lecumf,
            leradi,
            ldphylin,
            nlev,
            ncol,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = PyDict::new(py);
    d.set_item("arprc", into_pyarray1(py, res.arprc))?;
    set_arrays(
        py,
        &d,
        vec![("ktopc", res.ktopc), ("kbasec", res.kbasec)],
        &[ncol],
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
/// Compute 0-based `NjktLevels` from a top-down reference pressure profile `p_ref` [Pa].
#[pyfunction]
fn physics_compute_njkt_from_pressure(
    py: Python<'_>,
    p_ref: &Bound<'_, PyAny>,
) -> PyResult<PyNjktLevels> {
    let buf = borrow_1d::<f64>(py, p_ref, "p_ref", "float64")?;
    Ok(PyNjktLevels {
        inner: compute_njkt_from_pressure(buf.as_slice()),
    })
}

/// Diagnose OpenIFS CY49R1 `CUANCAPE2` CAPE/CIN diagnostics across `(nlev, ncol)` columns.
#[pyfunction]
#[pyo3(signature = (p, p_h, t, q, *, njkt=None, ldphylin=false, constants=None, conv_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cape_cin<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    njkt: Option<&Bound<'py, PyAny>>,
    ldphylin: bool,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let njkt_v = extract_njkt(py, njkt)?;
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(py, &[p, p_h, t, q], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_cape_cin_typed,
        (py, p, p_h, t, q, njkt_v, ldphylin, tc, cc)
    )
}

/// Diagnose OpenIFS CY49R1 `CUININ` half-level convective environment initialization.
#[pyfunction]
#[pyo3(signature = (
    t_en, q_en, q_sen, geom, geom_h, p_h,
    *, u_en=None, v_en=None, njkt2=None, ldphylin=false, constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_convective_env_init<'py>(
    py: Python<'py>,
    t_en: &Bound<'py, PyAny>,
    q_en: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    u_en: Option<&Bound<'py, PyAny>>,
    v_en: Option<&Bound<'py, PyAny>>,
    njkt2: Option<&Bound<'py, PyAny>>,
    ldphylin: bool,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let njkt2_v = parse_opt_idx_arg(njkt2, "njkt2")?;
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(py, &[t_en, q_en, q_sen, geom, geom_h, p_h], &[u_en, v_en]);
    dispatch_f32_f64!(
        use_f32,
        run_env_init_typed,
        (py, t_en, q_en, q_sen, geom, geom_h, p_h, u_en, v_en, njkt2_v, ldphylin, tc, cc)
    )
}

/// Diagnose OpenIFS CY49R1 `CUBASEN` convective cloud base, top, departure level, and plume CAPE.
#[pyfunction]
#[pyo3(signature = (
    t_enh, q_enh, geom_h, p_h, q_hfl_sfc, ahfs_sfc, kmfl_sfc, t_en, q_en, q_sen, geom, ldland,
    *, t_enqa=None, ldmixs=true, ldtdkmf=true, kindex=None, njkt=None, ldphylin=false,
    constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_convective_base<'py>(
    py: Python<'py>,
    t_enh: &Bound<'py, PyAny>,
    q_enh: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    q_hfl_sfc: &Bound<'py, PyAny>,
    ahfs_sfc: &Bound<'py, PyAny>,
    kmfl_sfc: &Bound<'py, PyAny>,
    t_en: &Bound<'py, PyAny>,
    q_en: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    t_enqa: Option<&Bound<'py, PyAny>>,
    ldmixs: bool,
    ldtdkmf: bool,
    kindex: Option<&Bound<'py, PyAny>>,
    njkt: Option<&Bound<'py, PyAny>>,
    ldphylin: bool,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let kindex_v = parse_opt_idx_arg(kindex, "kindex")?;
    let njkt_v = extract_njkt(py, njkt)?;
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            t_enh, q_enh, geom_h, p_h, q_hfl_sfc, ahfs_sfc, kmfl_sfc, t_en, q_en, q_sen, geom,
        ],
        &[t_enqa],
    );
    dispatch_f32_f64!(
        use_f32,
        run_conv_base_typed,
        (
            py, t_enh, q_enh, geom_h, p_h, q_hfl_sfc, ahfs_sfc, kmfl_sfc, t_en, q_en, q_sen, geom,
            ldland, t_enqa, ldmixs, ldtdkmf, kindex_v, njkt_v, ldphylin, tc, cc
        )
    )
}

/// Diagnose OpenIFS CY49R1 `VDFHGHTN` EDMF PBL type, inversion height, and dry mass flux.
#[pyfunction]
#[pyo3(signature = (
    t, q, u, v, p, p_h, geom, geom_h, pblh, kmfl, khfl, kqfl, ldland,
    *, slgsm1=None, qe=None, ptmst=1800.0, use_eis=true, ldphylin=false, njkt=None,
    constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_edmf_pbl<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    pblh: &Bound<'py, PyAny>,
    kmfl: &Bound<'py, PyAny>,
    khfl: &Bound<'py, PyAny>,
    kqfl: &Bound<'py, PyAny>,
    ldland: &Bound<'py, PyAny>,
    slgsm1: Option<&Bound<'py, PyAny>>,
    qe: Option<&Bound<'py, PyAny>>,
    ptmst: f64,
    use_eis: bool,
    ldphylin: bool,
    njkt: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let njkt_v = extract_njkt(py, njkt)?;
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(
        py,
        &[t, q, u, v, p, p_h, geom, geom_h, pblh, kmfl, khfl, kqfl],
        &[slgsm1, qe],
    );
    dispatch_f32_f64!(
        use_f32,
        run_edmf_pbl_typed,
        (
            py, t, q, u, v, p, p_h, geom, geom_h, pblh, kmfl, khfl, kqfl, ldland, slgsm1, qe,
            ptmst, use_eis, ldphylin, njkt_v, tc, cc
        )
    )
}

/// Diagnose OpenIFS CY49R1 `CUASCN` entraining convective updraft ascent.
#[pyfunction]
#[pyo3(signature = (
    t_enh, q_enh, t_en, q_en, q_sen, litot, geom, geom_h, p, p_h, vervel,
    t_u, q_u, l_u, klab, w_ubase, mfub, ldcum, ktype, kcbot, kdpl,
    *, ptsphy=900.0, ldtdkmf=true, ldphylin=false, njkt7=None, constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_convective_ascent<'py>(
    py: Python<'py>,
    t_enh: &Bound<'py, PyAny>,
    q_enh: &Bound<'py, PyAny>,
    t_en: &Bound<'py, PyAny>,
    q_en: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    litot: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    vervel: &Bound<'py, PyAny>,
    t_u: &Bound<'py, PyAny>,
    q_u: &Bound<'py, PyAny>,
    l_u: &Bound<'py, PyAny>,
    klab: &Bound<'py, PyAny>,
    w_ubase: &Bound<'py, PyAny>,
    mfub: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    ktype: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kdpl: &Bound<'py, PyAny>,
    ptsphy: f64,
    ldtdkmf: bool,
    ldphylin: bool,
    njkt7: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let njkt7_v = parse_opt_idx_arg(njkt7, "njkt7")?;
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            t_enh, q_enh, t_en, q_en, q_sen, litot, geom, geom_h, p, p_h, vervel, t_u, q_u, l_u,
            w_ubase, mfub,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_conv_ascent_typed,
        (
            py, t_enh, q_enh, t_en, q_en, q_sen, litot, geom, geom_h, p, p_h, vervel, t_u, q_u,
            l_u, klab, w_ubase, mfub, ldcum, ktype, kcbot, kdpl, ptsphy, ldtdkmf, ldphylin,
            njkt7_v, tc, cc
        )
    )
}

/// Diagnose OpenIFS CY49R1 `CUCCDIA` convective cloud radiation diagnostics.
#[pyfunction]
#[pyo3(signature = (
    q_u, l_u, mfu, rain, kcbot, kctop, ldcum,
    *, arprc_in=None, ktopc_in=None, kbasec_in=None, kstep=None, nradfr=None,
    lecumf=true, leradi=true, ldphylin=false, constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_convective_cloud_diag<'py>(
    py: Python<'py>,
    q_u: &Bound<'py, PyAny>,
    l_u: &Bound<'py, PyAny>,
    mfu: &Bound<'py, PyAny>,
    rain: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    arprc_in: Option<&Bound<'py, PyAny>>,
    ktopc_in: Option<&Bound<'py, PyAny>>,
    kbasec_in: Option<&Bound<'py, PyAny>>,
    kstep: Option<&Bound<'py, PyAny>>,
    nradfr: Option<&Bound<'py, PyAny>>,
    lecumf: bool,
    leradi: bool,
    ldphylin: bool,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let kstep_v = parse_opt_idx_arg(kstep, "kstep")?.unwrap_or(0);
    let nradfr_v = parse_opt_idx_arg(nradfr, "nradfr")?.unwrap_or(1);
    if nradfr_v == 0 {
        return Err(PyValueError::new_err("nradfr must be >= 1, got 0"));
    }
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(py, &[q_u, l_u, mfu, rain], &[arprc_in]);
    dispatch_f32_f64!(
        use_f32,
        run_conv_cloud_diag_typed,
        (
            py, q_u, l_u, mfu, rain, kcbot, kctop, ldcum, arprc_in, ktopc_in, kbasec_in, kstep_v,
            nradfr_v, lecumf, leradi, ldphylin, tc, cc
        )
    )
}

pub(crate) fn register_physics_convection(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyConvectionConstants>()?;
    m.add_class::<PyConvectionDiagConfig>()?;
    m.add_class::<PyNjktLevels>()?;
    m.add_function(wrap_pyfunction!(physics_compute_njkt_from_pressure, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_cape_cin, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_convective_env_init, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_convective_base, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_edmf_pbl, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_convective_ascent, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_convective_cloud_diag, m)?)?;
    downdraft::register_convection_downdraft(m)?;
    lightning::register_convection_lightning(m)?;
    Ok(())
}
