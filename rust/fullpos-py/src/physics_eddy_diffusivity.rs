//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY50R1 `FPEDRD_LL` low-level CAT EDR
//! and `VDFEXCU` upper-level / PBL vertical eddy diffusivity with stratospheric short-tail
//! diffusion.

use fullpos_core::ThermodynamicConstants;
use fullpos_physics::convection::NO_LEVEL_U32;
use fullpos_physics::eddy_diffusivity::{
    diagnose_eddy_diffusivity_batch_with_constants, diagnose_low_level_edr_batch,
    EddyDiffusivityConstants as RustEddyDiffusivityConstants,
    LowLevelEdrConfig as RustLowLevelEdrConfig,
};
use fullpos_physics::surface_layer::SurfaceLayerConstants as RustSurfaceLayerConstants;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::const_desc::{
    py_const_eq_opt, py_const_overrides_mixed, py_const_parse_kwargs_mixed,
    py_const_parse_mapping_mixed, py_const_reduce, py_const_repr_mixed, py_const_to_dict_mixed,
    ConstKind, ConstOwned, ConstRef,
};
use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d, borrow_nd_c, dispatch_f32_f64, into_pyarray_dyn, value_err, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::physics_convection::{borrow_req_elem, set_arrays};
use super::{
    all_f32, borrow_2d_cols, borrow_opt_typed, extract_surface_constants, opt_slices_of, slices_of,
};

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
const EDR_LL_KINDS: &[ConstKind] = &[
    ConstKind::F64,
    ConstKind::F64,
    ConstKind::F64,
    ConstKind::Bool,
    ConstKind::F64,
    ConstKind::F64,
    ConstKind::Bool,
    ConstKind::F64,
    ConstKind::F64,
    ConstKind::Bool,
    ConstKind::F64,
    ConstKind::F64,
    ConstKind::Bool,
];

fn edr_ll_to_refs(c: &RustLowLevelEdrConfig) -> [ConstRef<'_>; EDR_LL_FIELDS.len()] {
    [
        ConstRef::F64(c.max_height_m),
        ConstRef::F64(c.wnd_delta),
        ConstRef::F64(c.wnd_ratio),
        ConstRef::Bool(c.combine_wind),
        ConstRef::F64(c.edr_delta),
        ConstRef::F64(c.edr_ratio),
        ConstRef::Bool(c.combine_edr),
        ConstRef::F64(c.tke_delta),
        ConstRef::F64(c.tke_ratio),
        ConstRef::Bool(c.combine_tke),
        ConstRef::F64(c.edrdc_delta),
        ConstRef::F64(c.edrdc_ratio),
        ConstRef::Bool(c.convert_edrdc),
    ]
}

fn edr_ll_set_field(c: &mut RustLowLevelEdrConfig, idx: usize, val: ConstOwned) {
    match (idx, val) {
        (0, ConstOwned::F64(v)) => c.max_height_m = v,
        (1, ConstOwned::F64(v)) => c.wnd_delta = v,
        (2, ConstOwned::F64(v)) => c.wnd_ratio = v,
        (3, ConstOwned::Bool(v)) => c.combine_wind = v,
        (4, ConstOwned::F64(v)) => c.edr_delta = v,
        (5, ConstOwned::F64(v)) => c.edr_ratio = v,
        (6, ConstOwned::Bool(v)) => c.combine_edr = v,
        (7, ConstOwned::F64(v)) => c.tke_delta = v,
        (8, ConstOwned::F64(v)) => c.tke_ratio = v,
        (9, ConstOwned::Bool(v)) => c.combine_tke = v,
        (10, ConstOwned::F64(v)) => c.edrdc_delta = v,
        (11, ConstOwned::F64(v)) => c.edrdc_ratio = v,
        (12, ConstOwned::Bool(v)) => c.convert_edrdc = v,
        _ => {}
    }
}

#[inline(never)]
fn parse_low_level_edr_config_mapping(
    py: Python<'_>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<RustLowLevelEdrConfig> {
    let mut inner = RustLowLevelEdrConfig::default();
    py_const_parse_mapping_mixed(
        py,
        "LowLevelEdrConfig",
        mapping,
        EDR_LL_FIELDS,
        EDR_LL_KINDS,
        &mut |i, v| edr_ll_set_field(&mut inner, i, v),
    )?;
    inner.validate().map_err(error_to_py)?;
    Ok(inner)
}

#[inline(never)]
fn apply_edr_ll_kwargs(
    mut inner: RustLowLevelEdrConfig,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyLowLevelEdrConfig> {
    py_const_parse_kwargs_mixed(
        "LowLevelEdrConfig",
        kwargs,
        EDR_LL_FIELDS,
        EDR_LL_KINDS,
        &mut |i, v| edr_ll_set_field(&mut inner, i, v),
    )?;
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
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        apply_edr_ll_kwargs(RustLowLevelEdrConfig::default(), kwargs)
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
        py_const_to_dict_mixed(py, EDR_LL_FIELDS, &edr_ll_to_refs(&self.inner))
    }

    fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let def = RustLowLevelEdrConfig::default();
        py_const_overrides_mixed(
            py,
            EDR_LL_FIELDS,
            &edr_ll_to_refs(&self.inner),
            &edr_ll_to_refs(&def),
        )
    }

    #[pyo3(signature = (**kwargs))]
    fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        apply_edr_ll_kwargs(self.inner, kwargs)
    }

    fn __repr__(&self) -> String {
        let def = RustLowLevelEdrConfig::default();
        py_const_repr_mixed(
            "LowLevelEdrConfig",
            self.inner.is_default(),
            EDR_LL_FIELDS,
            &edr_ll_to_refs(&self.inner),
            &edr_ll_to_refs(&def),
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let eq = other
            .extract::<PyRef<'_, Self>>()
            .ok()
            .map(|rhs| self.inner == rhs.inner);
        py_const_eq_opt(other.py(), eq)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let dict = slf.borrow().to_dict(slf.py())?;
        py_const_reduce(&slf.get_type(), dict)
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

macro_rules! define_eddy_constants {
    (
        bools: [$($b:ident),+ $(,)?],
        u8s: [$($u:ident),+ $(,)?],
        floats: [$($f:ident),+ $(,)?]
    ) => {
        const EDDY_ALL_FIELDS: &[&str] = &[
            $(stringify!($b),)+ $(stringify!($u),)+ $(stringify!($f)),+
        ];
        const EDDY_ALL_KINDS: &[ConstKind] = &[
            $({ let _ = stringify!($b); ConstKind::Bool },)+
            $({ let _ = stringify!($u); ConstKind::U8 },)+
            $({ let _ = stringify!($f); ConstKind::F64 }),+
        ];

        fn eddy_to_refs(c: &RustEddyDiffusivityConstants) -> [ConstRef<'_>; EDDY_ALL_FIELDS.len()] {
            [
                $(ConstRef::Bool(c.$b),)+
                $(ConstRef::U8(c.$u),)+
                $(ConstRef::F64(c.$f)),+
            ]
        }

        fn eddy_set_field(c: &mut RustEddyDiffusivityConstants, idx: usize, val: ConstOwned) {
            let mut i = 0usize;
            $(
                if idx == i {
                    if let ConstOwned::Bool(v) = val { c.$b = v; }
                    return;
                }
                i += 1;
            )+
            $(
                if idx == i {
                    if let ConstOwned::U8(v) = val { c.$u = v; }
                    return;
                }
                i += 1;
            )+
            $(
                if idx == i {
                    if let ConstOwned::F64(v) = val { c.$f = v; }
                    return;
                }
                i += 1;
            )+
            let _ = i;
        }

        #[inline(never)]
        fn parse_eddy_constants_mapping(
            py: Python<'_>,
            mapping: &Bound<'_, PyAny>,
        ) -> PyResult<RustEddyDiffusivityConstants> {
            let mut inner = RustEddyDiffusivityConstants::default();
            py_const_parse_mapping_mixed(
                py,
                "EddyDiffusivityConstants",
                mapping,
                EDDY_ALL_FIELDS,
                EDDY_ALL_KINDS,
                &mut |i, v| eddy_set_field(&mut inner, i, v),
            )?;
            inner.validate().map_err(error_to_py)?;
            Ok(inner)
        }

        #[inline(never)]
        fn apply_eddy_kwargs(
            mut inner: RustEddyDiffusivityConstants,
            kwargs: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<PyEddyDiffusivityConstants> {
            py_const_parse_kwargs_mixed(
                "EddyDiffusivityConstants",
                kwargs,
                EDDY_ALL_FIELDS,
                EDDY_ALL_KINDS,
                &mut |i, v| eddy_set_field(&mut inner, i, v),
            )?;
            inner.validate().map_err(error_to_py)?;
            Ok(PyEddyDiffusivityConstants { inner })
        }

        /// Immutable, validated OpenIFS CY50R1 `VDFEXCU` / `SUGWD` vertical eddy diffusivity constants.
        #[pyclass(
            name = "EddyDiffusivityConstants",
            frozen,
            eq,
            module = "fullpos._fullpos_rs"
        )]
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub(crate) struct PyEddyDiffusivityConstants {
            pub(crate) inner: RustEddyDiffusivityConstants,
        }

        #[pymethods]
        impl PyEddyDiffusivityConstants {
            #[new]
            #[pyo3(signature = (**kwargs))]
            fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                apply_eddy_kwargs(RustEddyDiffusivityConstants::default(), kwargs)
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

            $(
                #[getter]
                fn $b(&self) -> bool {
                    self.inner.$b
                }
            )+
            $(
                #[getter]
                fn $u(&self) -> u8 {
                    self.inner.$u
                }
            )+
            $(
                #[getter]
                fn $f(&self) -> f64 {
                    self.inner.$f
                }
            )+

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                py_const_to_dict_mixed(py, EDDY_ALL_FIELDS, &eddy_to_refs(&self.inner))
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let def = RustEddyDiffusivityConstants::default();
                py_const_overrides_mixed(
                    py,
                    EDDY_ALL_FIELDS,
                    &eddy_to_refs(&self.inner),
                    &eddy_to_refs(&def),
                )
            }

            #[pyo3(signature = (**kwargs))]
            fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
                apply_eddy_kwargs(self.inner, kwargs)
            }

            fn __repr__(&self) -> String {
                let def = RustEddyDiffusivityConstants::default();
                py_const_repr_mixed(
                    "EddyDiffusivityConstants",
                    self.inner.is_default(),
                    EDDY_ALL_FIELDS,
                    &eddy_to_refs(&self.inner),
                    &eddy_to_refs(&def),
                )
            }

            fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
                let dict = slf.borrow().to_dict(slf.py())?;
                py_const_reduce(&slf.get_type(), dict)
            }
        }
    };
}

define_eddy_constants!(
    bools: [lrdiff_strato, truncate_ptrop_pa],
    u8s: [ndiff_strato],
    floats: [
        trop_press_diff_pa,
        rdiff_strato_upper_pa,
        strato_upper_lo_factor,
        strato_upper_hi_factor,
        strato_ri_crit,
        strato_min_factor,
        plam,
        lmin_m,
        lmax_stable_m,
        stable_l_pbl_factor,
        zcb,
        zcd,
        zricri,
        zentrsfc,
        zentrrad,
        k_max_m2_s,
        rplrg,
        rpldare,
        troplev_n2_threshold,
        troplev_p_min_pa,
        troplev_p_max_pa,
        zeps,
        zdtv_min_k,
        businger_heat_coeff,
        businger_mom_coeff,
        cloud_shf_threshold,
        cloud_shf_lhf_ratio,
        sc_k_factor,
    ]
);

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

    fn borrow_opt_1d_elem<'py, E: numpy::Element + Copy>(
        py: Python<'py>,
        name: &str,
        opt: Option<&Bound<'py, PyAny>>,
        dtype_name: &str,
        ncol: usize,
    ) -> PyResult<Option<BufND<'py, E>>> {
        let Some(obj) = opt.filter(|o| !o.is_none()) else {
            return Ok(None);
        };
        let buf = borrow_nd_c::<E>(py, obj, name, dtype_name)?;
        if buf.shape() != [ncol] {
            return Err(value_err(format!(
                "{name} shape {:?} does not match expected shape [{ncol}]",
                buf.shape()
            )));
        }
        Ok(Some(buf))
    }
    let kinv_buf = borrow_opt_1d_elem::<u32>(py, "k_inv", k_inv, "uint32", ncol)?;
    let kcbase_buf = borrow_opt_1d_elem::<u32>(py, "k_cbase", k_cbase, "uint32", ncol)?;
    let kctop_buf = borrow_opt_1d_elem::<u32>(py, "k_ctop", k_ctop, "uint32", ncol)?;
    let pbl_buf = borrow_opt_1d_elem::<u8>(py, "pbl_type", pbl_type, "uint8", ncol)?;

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
