//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY49R1 PBL, inversion, turbulence EDR,
//! refractivity ducting, and turbulent orographic form drag diagnostics (`fullpos-physics::pbl`).

use std::collections::HashSet;

use fullpos_core::streaming::StreamingAccumulator;
use fullpos_core::ThermodynamicConstants;
use fullpos_physics::moist_thermo::MoistThermoConstants as RustMoistThermoConstants;
use fullpos_physics::pbl::{
    diagnose_cat_ellrod_batch_with_constants,
    diagnose_convective_velocity_scale_batch_with_constants, diagnose_eis_batch_with_constants,
    diagnose_inversion_strength_batch_with_constants,
    diagnose_layer_richardson_batch_with_constants, diagnose_pbl_height_batch_with_constants,
    diagnose_refractivity_ducting_batch_with_constants, diagnose_tofd_batch_with_constants,
    diagnose_turbulence_edr_batch_with_constants, ConvectiveGwdInput, DuctingBatch,
    InversionStrengthBatch, PblConstants as RustPblConstants, PblHeightBatch,
    StreamingDuctingAccumulator as RsStreamingDuctingAccumulator,
    StreamingInversionAccumulator as RsStreamingInversionAccumulator,
    StreamingPblHeightAccumulator as RsStreamingPblHeightAccumulator,
};
use numpy::Element;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d, borrow_nd_c, dispatch_f32_f64, extract_mapping_items, extract_opt_f64,
    extract_opt_f64_array, into_pyarray1, into_pyarray_dyn, mem_est_to_pydict, type_name_str,
    unknown_key_err, value_err, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

use super::{
    all_f32, borrow_opt_typed, borrow_req_typed, box_dict, extract_moist_constants, opt_slices_of,
    slices_of,
};

/// Immutable, validated OpenIFS CY49R1 PBL, EIS, TOFD, ducting, and turbulence EDR constants.
#[pyclass(frozen, module = "fullpos._fullpos_rs")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PblConstants {
    pub(crate) inner: RustPblConstants,
}

macro_rules! define_pbl_constants_bindings {
    ($($field:ident),+ $(,)?) => {
        const PBL_F64_FIELDS: &[&str] = &[$(stringify!($field)),+];
        const PBL_ALL_FIELDS: &[&str] = &[$(stringify!($field)),+, "edr_zea", "edr_zb"];

        fn pbl_f64_mut<'a>(
            c: &'a mut RustPblConstants,
            key: &str,
        ) -> Option<(&'static str, &'a mut f64)> {
            match key {
                $(stringify!($field) => Some((stringify!($field), &mut c.$field)),)+
                _ => None,
            }
        }

        fn pbl_f64_values(c: &RustPblConstants) -> [f64; PBL_F64_FIELDS.len()] {
            [$(c.$field),+]
        }

        #[inline(never)]
        fn parse_pbl_constants_mapping(
            py: Python<'_>,
            mapping: &Bound<'_, PyAny>,
        ) -> PyResult<RustPblConstants> {
            let items = extract_mapping_items(py, mapping, "PblConstants")?;
            let mut seen: HashSet<&'static str> = HashSet::with_capacity(PBL_ALL_FIELDS.len());
            let mut inner = RustPblConstants::default();
            for (k, v) in items {
                match k.as_str() {
                    "edr_zea" => {
                        if !seen.insert("edr_zea") {
                            return Err(PyValueError::new_err(format!(
                                "duplicate PblConstants field {k:?}"
                            )));
                        }
                        if let Some(arr) = extract_opt_f64_array::<5>(Some(&v), "edr_zea")? {
                            inner.edr_zea = arr;
                        }
                    }
                    "edr_zb" => {
                        if !seen.insert("edr_zb") {
                            return Err(PyValueError::new_err(format!(
                                "duplicate PblConstants field {k:?}"
                            )));
                        }
                        if let Some(arr) = extract_opt_f64_array::<5>(Some(&v), "edr_zb")? {
                            inner.edr_zb = arr;
                        }
                    }
                    _ => {
                        let Some((canon, slot)) = pbl_f64_mut(&mut inner, &k) else {
                            return Err(unknown_key_err("PblConstants", &k, PBL_ALL_FIELDS));
                        };
                        if !seen.insert(canon) {
                            return Err(PyValueError::new_err(format!(
                                "duplicate PblConstants field {k:?}"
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

        pub(crate) fn extract_pbl_constants(
            py: Python<'_>,
            obj: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Option<RustPblConstants>> {
            let Some(val) = obj.filter(|v| !v.is_none()) else {
                return Ok(None);
            };
            if let Ok(bound) = val.extract::<PyRef<'_, PblConstants>>() {
                return Ok((!bound.inner.is_default()).then_some(bound.inner));
            }
            let parsed = parse_pbl_constants_mapping(py, val)?;
            Ok((!parsed.is_default()).then_some(parsed))
        }

        #[inline(never)]
        fn apply_pbl_kwargs(
            mut inner: RustPblConstants,
            vals: &[Option<&Bound<'_, PyAny>>],
            edr_zea: Option<&Bound<'_, PyAny>>,
            edr_zb: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<PblConstants> {
            for (&name, opt) in PBL_F64_FIELDS.iter().zip(vals.iter().copied()) {
                if let Some(v) = extract_opt_f64(opt, name)? {
                    let (_, slot) = pbl_f64_mut(&mut inner, name).expect("valid field");
                    *slot = v;
                }
            }
            if let Some(arr) = extract_opt_f64_array::<5>(edr_zea, "edr_zea")? {
                inner.edr_zea = arr;
            }
            if let Some(arr) = extract_opt_f64_array::<5>(edr_zb, "edr_zb")? {
                inner.edr_zb = arr;
            }
            inner.validate().map_err(error_to_py)?;
            Ok(PblConstants { inner })
        }

        #[pymethods]
        impl PblConstants {
            $(
                #[getter]
                fn $field(&self) -> f64 {
                    self.inner.$field
                }
            )+

            #[getter]
            fn edr_zea<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, self.inner.edr_zea)
            }

            #[getter]
            fn edr_zb<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, self.inner.edr_zb)
            }

            #[new]
            #[pyo3(signature = (*, $($field = None),+, edr_zea = None, edr_zb = None))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                $($field: Option<&Bound<'_, PyAny>>),+,
                edr_zea: Option<&Bound<'_, PyAny>>,
                edr_zb: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                apply_pbl_kwargs(
                    RustPblConstants::default(),
                    &[$($field),+],
                    edr_zea,
                    edr_zb,
                )
            }

            #[classmethod]
            fn from_mapping(
                cls: &Bound<'_, pyo3::types::PyType>,
                mapping: &Bound<'_, PyAny>,
            ) -> PyResult<Self> {
                Ok(Self {
                    inner: parse_pbl_constants_mapping(cls.py(), mapping)?,
                })
            }

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                for (&name, val) in PBL_F64_FIELDS.iter().zip(pbl_f64_values(&self.inner)) {
                    d.set_item(name, val)?;
                }
                d.set_item("edr_zea", PyTuple::new(py, self.inner.edr_zea)?)?;
                d.set_item("edr_zb", PyTuple::new(py, self.inner.edr_zb)?)?;
                Ok(d)
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let def = RustPblConstants::default();
                let d = PyDict::new(py);
                for ((&name, val), dval) in PBL_F64_FIELDS
                    .iter()
                    .zip(pbl_f64_values(&self.inner))
                    .zip(pbl_f64_values(&def))
                {
                    if val != dval {
                        d.set_item(name, val)?;
                    }
                }
                if self.inner.edr_zea != def.edr_zea {
                    d.set_item("edr_zea", PyTuple::new(py, self.inner.edr_zea)?)?;
                }
                if self.inner.edr_zb != def.edr_zb {
                    d.set_item("edr_zb", PyTuple::new(py, self.inner.edr_zb)?)?;
                }
                Ok(d)
            }

            #[pyo3(signature = (*, $($field = None),+, edr_zea = None, edr_zb = None))]
            #[allow(clippy::too_many_arguments)]
            fn replace(
                &self,
                $($field: Option<&Bound<'_, PyAny>>),+,
                edr_zea: Option<&Bound<'_, PyAny>>,
                edr_zb: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<Self> {
                apply_pbl_kwargs(
                    self.inner,
                    &[$($field),+],
                    edr_zea,
                    edr_zb,
                )
            }

            fn __repr__(&self) -> String {
                if self.inner.is_default() {
                    return "PblConstants()".to_string();
                }
                let def = RustPblConstants::default();
                let mut parts = Vec::new();
                for ((&name, val), dval) in PBL_F64_FIELDS
                    .iter()
                    .zip(pbl_f64_values(&self.inner))
                    .zip(pbl_f64_values(&def))
                {
                    if val != dval {
                        parts.push(format!("{name}={val:?}"));
                    }
                }
                if self.inner.edr_zea != def.edr_zea {
                    parts.push(format!("edr_zea={:?}", self.inner.edr_zea));
                }
                if self.inner.edr_zb != def.edr_zb {
                    parts.push(format!("edr_zb={:?}", self.inner.edr_zb));
                }
                format!("PblConstants({})", parts.join(", "))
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

define_pbl_constants_bindings!(
    ri_crit,
    default_blh_m,
    sv_eps,
    repdu2,
    pbl_ri_cap,
    rplrg,
    eis_sc_threshold_k,
    eis_espy_coeff,
    eis_q_min,
    eis_e0_pa,
    eis_p_ref_pa,
    eis_p_upper_pa,
    eis_p_mid_pa,
    inversion_search_max_z_m,
    tofd_alpha,
    tofd_beta,
    tofd_cmd,
    tofd_corr,
    tofd_k1,
    tofd_ih,
    tofd_kflt,
    tofd_n1,
    tofd_n2,
    tofd_ic,
    tofd_iz_m,
    tofd_in,
    tofd_zmax_m,
    tofd_zfact2,
    duct_c1,
    duct_c2,
    duct_earth_curvature,
    duct_zmax_m,
    duct_missing_value,
    edr_c1,
    edr_c2,
    edr_c_eps,
    diag_turb_diss_exp,
    diag_turb_cgwd_exp,
    edr_cat_scale,
    edr_ellrod_scale,
    edr_ev_ellrod,
    edr_sd_ellrod,
    edr_ev_f3d,
    edr_sd_f3d,
    edr_ev_mwt,
    edr_sd_mwt,
    edr_ev_gwd,
    edr_sd_gwd,
    edr_ev_turb,
    edr_sd_turb,
    edr_orog_max_m,
    edr_orog_std_min_m
);

#[inline(never)]
fn parse_nonneg_index_val(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, got bool"
        )));
    }
    let v: isize = obj.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, got {}",
            type_name_str(obj)
        ))
    })?;
    if v < 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be >= 0, got {v}"
        )));
    }
    Ok(v as usize)
}

#[inline(never)]
fn parse_opt_index_val(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<usize>> {
    obj.filter(|v| !v.is_none())
        .map(|v| parse_nonneg_index_val(v, name))
        .transpose()
}

#[inline(never)]
fn parse_acc_is_f32(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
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

fn borrow_col_2d_req<'py, T: FfiFloat>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
) -> PyResult<(usize, usize, Vec<BufND<'py, T>>)> {
    let (shape, bufs) = borrow_req_typed::<T>(py, items)?;
    if shape.len() != 2 {
        return Err(value_err(format!(
            "expected 2D (nlev, ncol) arrays, got shape {shape:?}"
        )));
    }
    Ok((shape[0], shape[1], bufs))
}

fn borrow_chunk_arrays<'py, T: FfiFloat>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
    cl: usize,
    ncol: usize,
) -> PyResult<Vec<BufND<'py, T>>> {
    let mut out = Vec::with_capacity(items.len());
    for &(name, obj) in items {
        let buf = borrow_nd_c::<T>(py, obj, name, T::DTYPE_NAME)?;
        let sh = buf.shape();
        if sh.len() < 2 || sh[0] != cl || sh[1..].iter().product::<usize>() != ncol {
            return Err(value_err(format!(
                "{name} chunk shape {sh:?} does not match ({cl}, {ncol})"
            )));
        }
        out.push(buf);
    }
    Ok(out)
}

fn pbl_height_batch_to_py<'py, T: Element>(
    py: Python<'py>,
    res: PblHeightBatch<T>,
    ncol: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mut entries = vec![("blh", res.blh)];
    if let Some(ws) = res.w_star {
        entries.push(("w_star", ws));
    }
    box_dict(py, entries, &[ncol])
}

fn inversion_batch_to_py<'py, T: Element>(
    py: Python<'py>,
    res: InversionStrengthBatch<T>,
    ncol: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = box_dict(
        py,
        vec![
            ("eis", res.eis),
            ("lts", res.lts),
            ("lcl_m", res.lcl_m),
            ("gamma_m_850", res.gamma_m_850),
            ("inversion_base_m", res.inversion_base_m),
            ("inversion_top_m", res.inversion_top_m),
            ("inversion_strength_k", res.inversion_strength_k),
        ],
        &[ncol],
    )?;
    d.set_item("is_stratocumulus", into_pyarray1(py, res.is_stratocumulus))?;
    Ok(d)
}

fn ducting_batch_to_py<'py, T: Element>(
    py: Python<'py>,
    res: DuctingBatch<T>,
    nlev: usize,
    ncol: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = box_dict(
        py,
        vec![
            ("dndz_min", res.dndz_min),
            ("dndz_avg", res.dndz_avg),
            ("duct_base_height", res.duct_base_height),
            ("trapping_base_height", res.trapping_base_height),
            ("trapping_top_height", res.trapping_top_height),
        ],
        &[ncol],
    )?;
    if let Some(refr) = res.refractivity {
        d.set_item("refractivity", into_pyarray_dyn(py, refr, &[nlev, ncol])?)?;
    }
    Ok(d)
}

trait FeedTqpgAcc<T: FfiFloat>: Send {
    fn feed_tqpg(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        ks: usize,
        ke: usize,
    ) -> fullpos_core::Result<bool>;
}

impl<T: FfiFloat> FeedTqpgAcc<T> for RsStreamingInversionAccumulator<T> {
    fn feed_tqpg(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        ks: usize,
        ke: usize,
    ) -> fullpos_core::Result<bool> {
        self.feed_chunk(t, q, p, geom, ks, ke)
    }
}

impl<T: FfiFloat> FeedTqpgAcc<T> for RsStreamingDuctingAccumulator<T> {
    fn feed_tqpg(
        &mut self,
        t: &[T],
        q: &[T],
        p: &[T],
        geom: &[T],
        ks: usize,
        ke: usize,
    ) -> fullpos_core::Result<bool> {
        self.feed_chunk(t, q, p, geom, ks, ke)
    }
}

#[allow(clippy::too_many_arguments)]
fn feed_tqpg_chunk<A32: FeedTqpgAcc<f32>, A64: FeedTqpgAcc<f64>>(
    py: Python<'_>,
    inner: &mut DualAcc<A32, A64>,
    ncol: usize,
    t: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    geom: &Bound<'_, PyAny>,
    k_start: &Bound<'_, PyAny>,
    k_stop: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let ks = parse_nonneg_index_val(k_start, "k_start")?;
    let ke = parse_nonneg_index_val(k_stop, "k_stop")?;
    let cl = ke.saturating_sub(ks);
    let items = [("t", t), ("q", q), ("p", p), ("geom", geom)];
    match inner {
        DualAcc::F32(acc) => {
            let bufs = borrow_chunk_arrays::<f32>(py, &items, cl, ncol)?;
            let s = slices_of(&bufs);
            detach_scoped(py, || acc.feed_tqpg(s[0], s[1], s[2], s[3], ks, ke)).map_err(error_to_py)
        }
        DualAcc::F64(acc) => {
            let bufs = borrow_chunk_arrays::<f64>(py, &items, cl, ncol)?;
            let s = slices_of(&bufs);
            detach_scoped(py, || acc.feed_tqpg(s[0], s[1], s[2], s[3], ks, ke)).map_err(error_to_py)
        }
    }
}

enum DualAcc<A32, A64> {
    F32(A32),
    F64(A64),
}

macro_rules! impl_pbl_streaming_methods {
    (
        $PyAcc:ident,
        |$self_:ident, $py:ident, $consume:ident| $finalize_body:expr,
        { $($custom:tt)* }
    ) => {
        #[pymethods]
        impl $PyAcc {
            $($custom)*

            #[getter]
            fn direction(&self) -> &'static str {
                "bottom_up"
            }

            #[getter]
            fn nlev(&self) -> usize {
                self.nlev
            }

            #[getter]
            fn ncol(&self) -> usize {
                self.ncol
            }

            fn estimate_memory_bytes<'py>(
                &self,
                py: Python<'py>,
                chunk_levels: usize,
            ) -> PyResult<Bound<'py, PyDict>> {
                let est = match &self.inner {
                    DualAcc::F32(acc) => acc.estimate_memory_bytes(chunk_levels),
                    DualAcc::F64(acc) => acc.estimate_memory_bytes(chunk_levels),
                }
                .map_err(error_to_py)?;
                mem_est_to_pydict(py, est)
            }

            fn reset(&mut self) {
                match &mut self.inner {
                    DualAcc::F32(acc) => acc.reset(),
                    DualAcc::F64(acc) => acc.reset(),
                }
            }

            #[pyo3(signature = (consume=false))]
            fn finalize<'py>(
                &mut $self_,
                $py: Python<'py>,
                $consume: bool,
            ) -> PyResult<Bound<'py, PyDict>> {
                $finalize_body
            }
        }
    };
    (
        tqpg: $PyAcc:ident,
        |$self_:ident, $py:ident, $consume:ident| $finalize_body:expr,
        { $($custom:tt)* }
    ) => {
        impl_pbl_streaming_methods!(
            $PyAcc,
            |$self_, $py, $consume| $finalize_body,
            {
                $($custom)*

                #[allow(clippy::too_many_arguments)]
                fn feed_chunk(
                    &mut self,
                    py: Python<'_>,
                    t: &Bound<'_, PyAny>,
                    q: &Bound<'_, PyAny>,
                    p: &Bound<'_, PyAny>,
                    geom: &Bound<'_, PyAny>,
                    k_start: &Bound<'_, PyAny>,
                    k_stop: &Bound<'_, PyAny>,
                ) -> PyResult<bool> {
                    feed_tqpg_chunk(
                        py,
                        &mut self.inner,
                        self.ncol,
                        t,
                        q,
                        p,
                        geom,
                        k_start,
                        k_stop,
                    )
                }
            }
        );
    };
}

/// Bottom-up streaming accumulator for CY49R1 `VDFDPBL` bulk-Richardson PBL height.
#[pyclass(name = "StreamingPblHeightAccumulator", module = "fullpos._fullpos_rs")]
pub(crate) struct StreamingPblHeightAccumulator {
    inner: DualAcc<RsStreamingPblHeightAccumulator<f32>, RsStreamingPblHeightAccumulator<f64>>,
    nlev: usize,
    ncol: usize,
}

impl_pbl_streaming_methods!(
    StreamingPblHeightAccumulator,
    |self, py, consume| {
        match &mut self.inner {
            DualAcc::F32(acc) => {
                let res = detach_scoped(py, || acc.finalize_with_consume(consume))
                    .map_err(error_to_py)?;
                pbl_height_batch_to_py(py, res, self.ncol)
            }
            DualAcc::F64(acc) => {
                let res = detach_scoped(py, || acc.finalize_with_consume(consume))
                    .map_err(error_to_py)?;
                pbl_height_batch_to_py(py, res, self.ncol)
            }
        }
    },
    {
        #[new]
        #[pyo3(signature = (nlev, ncol, *, khfl=None, kqfl=None, constants=None, pbl_constants=None, dtype=None))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            py: Python<'_>,
            nlev: &Bound<'_, PyAny>,
            ncol: &Bound<'_, PyAny>,
            khfl: Option<&Bound<'_, PyAny>>,
            kqfl: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            pbl_constants: Option<&Bound<'_, PyAny>>,
            dtype: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let nlev_u = parse_nonneg_index_val(nlev, "nlev")?;
            let ncol_u = parse_nonneg_index_val(ncol, "ncol")?;
            let use_f32 = parse_acc_is_f32(dtype)?;
            let tc = extract_constants(py, constants)?;
            let pc = extract_pbl_constants(py, pbl_constants)?;
            let kh_opt = khfl.filter(|v| !v.is_none());
            let kq_opt = kqfl.filter(|v| !v.is_none());
            if kh_opt.is_some() != kq_opt.is_some() {
                return Err(PyValueError::new_err(
                    "khfl and kqfl must both be provided or both be None",
                ));
            }

            let inner = if use_f32 {
                let mut acc = RsStreamingPblHeightAccumulator::<f32>::new(
                    nlev_u,
                    ncol_u,
                    tc.as_ref(),
                    pc.as_ref(),
                )
                .map_err(error_to_py)?;
                if let (Some(kh), Some(kq)) = (kh_opt, kq_opt) {
                    let b = borrow_opt_typed::<f32>(
                        py,
                        &[("khfl", Some(kh)), ("kqfl", Some(kq))],
                        &[ncol_u],
                    )?;
                    acc.set_surface_fluxes(
                        b[0].as_ref().expect("some").as_slice(),
                        b[1].as_ref().expect("some").as_slice(),
                    )
                    .map_err(error_to_py)?;
                }
                DualAcc::F32(acc)
            } else {
                let mut acc = RsStreamingPblHeightAccumulator::<f64>::new(
                    nlev_u,
                    ncol_u,
                    tc.as_ref(),
                    pc.as_ref(),
                )
                .map_err(error_to_py)?;
                if let (Some(kh), Some(kq)) = (kh_opt, kq_opt) {
                    let b = borrow_opt_typed::<f64>(
                        py,
                        &[("khfl", Some(kh)), ("kqfl", Some(kq))],
                        &[ncol_u],
                    )?;
                    acc.set_surface_fluxes(
                        b[0].as_ref().expect("some").as_slice(),
                        b[1].as_ref().expect("some").as_slice(),
                    )
                    .map_err(error_to_py)?;
                }
                DualAcc::F64(acc)
            };
            Ok(Self {
                inner,
                nlev: nlev_u,
                ncol: ncol_u,
            })
        }

        #[allow(clippy::too_many_arguments)]
        fn feed_chunk(
            &mut self,
            py: Python<'_>,
            u: &Bound<'_, PyAny>,
            v: &Bound<'_, PyAny>,
            t: &Bound<'_, PyAny>,
            q: &Bound<'_, PyAny>,
            geom: &Bound<'_, PyAny>,
            k_start: &Bound<'_, PyAny>,
            k_stop: &Bound<'_, PyAny>,
        ) -> PyResult<bool> {
            let ks = parse_nonneg_index_val(k_start, "k_start")?;
            let ke = parse_nonneg_index_val(k_stop, "k_stop")?;
            let cl = ke.saturating_sub(ks);
            let items = [("u", u), ("v", v), ("t", t), ("q", q), ("geom", geom)];
            match &mut self.inner {
                DualAcc::F32(acc) => {
                    let bufs = borrow_chunk_arrays::<f32>(py, &items, cl, self.ncol)?;
                    let s = slices_of(&bufs);
                    detach_scoped(py, || acc.feed_chunk(s[0], s[1], s[2], s[3], s[4], ks, ke))
                        .map_err(error_to_py)
                }
                DualAcc::F64(acc) => {
                    let bufs = borrow_chunk_arrays::<f64>(py, &items, cl, self.ncol)?;
                    let s = slices_of(&bufs);
                    detach_scoped(py, || acc.feed_chunk(s[0], s[1], s[2], s[3], s[4], ks, ke))
                        .map_err(error_to_py)
                }
            }
        }
    }
);

/// Bottom-up streaming accumulator for CY49R1 `VDFEIS` EIS and marine BL inversion.
#[pyclass(name = "StreamingInversionAccumulator", module = "fullpos._fullpos_rs")]
pub(crate) struct StreamingInversionAccumulator {
    inner: DualAcc<RsStreamingInversionAccumulator<f32>, RsStreamingInversionAccumulator<f64>>,
    nlev: usize,
    ncol: usize,
}

impl_pbl_streaming_methods!(
    tqpg: StreamingInversionAccumulator,
    |self, py, consume| {
        match &mut self.inner {
            DualAcc::F32(acc) => {
                let res = detach_scoped(py, || acc.finalize_with_consume(consume))
                    .map_err(error_to_py)?;
                inversion_batch_to_py(py, res, self.ncol)
            }
            DualAcc::F64(acc) => {
                let res = detach_scoped(py, || acc.finalize_with_consume(consume))
                    .map_err(error_to_py)?;
                inversion_batch_to_py(py, res, self.ncol)
            }
        }
    },
    {
        #[new]
        #[pyo3(signature = (nlev, ncol, *, k_upper=None, k_mid=None, lcl=None, constants=None, moist_constants=None, pbl_constants=None, dtype=None))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            py: Python<'_>,
            nlev: &Bound<'_, PyAny>,
            ncol: &Bound<'_, PyAny>,
            k_upper: Option<&Bound<'_, PyAny>>,
            k_mid: Option<&Bound<'_, PyAny>>,
            lcl: Option<&Bound<'_, PyAny>>,
            constants: Option<&Bound<'_, PyAny>>,
            moist_constants: Option<&Bound<'_, PyAny>>,
            pbl_constants: Option<&Bound<'_, PyAny>>,
            dtype: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let nlev_u = parse_nonneg_index_val(nlev, "nlev")?;
            let ncol_u = parse_nonneg_index_val(ncol, "ncol")?;
            let ku = parse_opt_index_val(k_upper, "k_upper")?;
            let km = parse_opt_index_val(k_mid, "k_mid")?;
            let use_f32 = parse_acc_is_f32(dtype)?;
            let tc = extract_constants(py, constants)?;
            let mc = extract_moist_constants(py, moist_constants)?;
            let pc = extract_pbl_constants(py, pbl_constants)?;
            let lcl_opt = lcl.filter(|v| !v.is_none());

            let inner = if use_f32 {
                let mut acc = RsStreamingInversionAccumulator::<f32>::new(
                    nlev_u,
                    ncol_u,
                    ku,
                    km,
                    tc.as_ref(),
                    mc.as_ref(),
                    pc.as_ref(),
                )
                .map_err(error_to_py)?;
                if let Some(lv) = lcl_opt {
                    let b = borrow_opt_typed::<f32>(py, &[("lcl", Some(lv))], &[ncol_u])?;
                    acc.set_lcl(b[0].as_ref().expect("some").as_slice())
                        .map_err(error_to_py)?;
                }
                DualAcc::F32(acc)
            } else {
                let mut acc = RsStreamingInversionAccumulator::<f64>::new(
                    nlev_u,
                    ncol_u,
                    ku,
                    km,
                    tc.as_ref(),
                    mc.as_ref(),
                    pc.as_ref(),
                )
                .map_err(error_to_py)?;
                if let Some(lv) = lcl_opt {
                    let b = borrow_opt_typed::<f64>(py, &[("lcl", Some(lv))], &[ncol_u])?;
                    acc.set_lcl(b[0].as_ref().expect("some").as_slice())
                        .map_err(error_to_py)?;
                }
                DualAcc::F64(acc)
            };
            Ok(Self {
                inner,
                nlev: nlev_u,
                ncol: ncol_u,
            })
        }
    }
);

/// Bottom-up streaming accumulator for CY49R1 `DUCTDIA` refractivity ducting diagnostics.
#[pyclass(name = "StreamingDuctingAccumulator", module = "fullpos._fullpos_rs")]
pub(crate) struct StreamingDuctingAccumulator {
    inner: DualAcc<RsStreamingDuctingAccumulator<f32>, RsStreamingDuctingAccumulator<f64>>,
    nlev: usize,
    ncol: usize,
}

impl_pbl_streaming_methods!(
    tqpg: StreamingDuctingAccumulator,
    |self, py, consume| {
        match &mut self.inner {
            DualAcc::F32(acc) => {
                let res = detach_scoped(py, || acc.finalize_with_consume(consume))
                    .map_err(error_to_py)?;
                ducting_batch_to_py(py, res, self.nlev, self.ncol)
            }
            DualAcc::F64(acc) => {
                let res = detach_scoped(py, || acc.finalize_with_consume(consume))
                    .map_err(error_to_py)?;
                ducting_batch_to_py(py, res, self.nlev, self.ncol)
            }
        }
    },
    {
        #[new]
        #[pyo3(signature = (nlev, ncol, *, constants=None, pbl_constants=None, dtype=None))]
        fn new(
            py: Python<'_>,
            nlev: &Bound<'_, PyAny>,
            ncol: &Bound<'_, PyAny>,
            constants: Option<&Bound<'_, PyAny>>,
            pbl_constants: Option<&Bound<'_, PyAny>>,
            dtype: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
            let nlev_u = parse_nonneg_index_val(nlev, "nlev")?;
            let ncol_u = parse_nonneg_index_val(ncol, "ncol")?;
            let use_f32 = parse_acc_is_f32(dtype)?;
            let tc = extract_constants(py, constants)?;
            let pc = extract_pbl_constants(py, pbl_constants)?;
            let inner = if use_f32 {
                DualAcc::F32(
                    RsStreamingDuctingAccumulator::<f32>::new(
                        nlev_u,
                        ncol_u,
                        tc.as_ref(),
                        pc.as_ref(),
                    )
                    .map_err(error_to_py)?,
                )
            } else {
                DualAcc::F64(
                    RsStreamingDuctingAccumulator::<f64>::new(
                        nlev_u,
                        ncol_u,
                        tc.as_ref(),
                        pc.as_ref(),
                    )
                    .map_err(error_to_py)?,
                )
            };
            Ok(Self {
                inner,
                nlev: nlev_u,
                ncol: ncol_u,
            })
        }
    }
);

#[allow(clippy::too_many_arguments)]
fn run_pbl_height_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    khfl: Option<&Bound<'py, PyAny>>,
    kqfl: Option<&Bound<'py, PyAny>>,
    tc: Option<ThermodynamicConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_col_2d_req::<T>(
        py,
        &[("u", u), ("v", v), ("t", t), ("q", q), ("geom", geom)],
    )?;
    let opt = borrow_opt_typed::<T>(py, &[("khfl", khfl), ("kqfl", kqfl)], &[ncol])?;
    let s = slices_of(&bufs);
    let kh = opt[0].as_ref().map(BufND::as_slice);
    let kq = opt[1].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        diagnose_pbl_height_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            nlev,
            ncol,
            kh,
            kq,
            tc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    pbl_height_batch_to_py(py, res, ncol)
}

#[allow(clippy::too_many_arguments)]
fn run_eis_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t_sfc: &Bound<'py, PyAny>,
    q_sfc: &Bound<'py, PyAny>,
    p_sfc: &Bound<'py, PyAny>,
    t_upper: &Bound<'py, PyAny>,
    p_upper: &Bound<'py, PyAny>,
    geom_upper: &Bound<'py, PyAny>,
    p_mid: &Bound<'py, PyAny>,
    lcl: Option<&Bound<'py, PyAny>>,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("t_sfc", t_sfc),
            ("q_sfc", q_sfc),
            ("p_sfc", p_sfc),
            ("t_upper", t_upper),
            ("p_upper", p_upper),
            ("geom_upper", geom_upper),
            ("p_mid", p_mid),
        ],
    )?;
    let opt = borrow_opt_typed::<T>(py, &[("lcl", lcl)], &shape)?;
    let s = slices_of(&bufs);
    let lcl_s = opt[0].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        diagnose_eis_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            lcl_s,
            tc.as_ref(),
            mc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let d = box_dict(
        py,
        vec![
            ("eis", res.eis),
            ("lts", res.lts),
            ("lcl_m", res.lcl_m),
            ("gamma_m_850", res.gamma_m_850),
        ],
        &shape,
    )?;
    d.set_item(
        "is_stratocumulus",
        into_pyarray_dyn(py, res.is_stratocumulus, &shape)?,
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_inversion_strength_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    k_upper: Option<usize>,
    k_mid: Option<usize>,
    lcl: Option<&Bound<'py, PyAny>>,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) =
        borrow_col_2d_req::<T>(py, &[("t", t), ("q", q), ("p", p), ("geom", geom)])?;
    let opt = borrow_opt_typed::<T>(py, &[("lcl", lcl)], &[ncol])?;
    let s = slices_of(&bufs);
    let lcl_s = opt[0].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        diagnose_inversion_strength_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            nlev,
            ncol,
            k_upper,
            k_mid,
            lcl_s,
            tc.as_ref(),
            mc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    inversion_batch_to_py(py, res, ncol)
}

#[allow(clippy::too_many_arguments)]
fn run_conv_vel_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    khfl: &Bound<'py, PyAny>,
    kqfl: &Bound<'py, PyAny>,
    t_bot: &Bound<'py, PyAny>,
    q_bot: &Bound<'py, PyAny>,
    blh: &Bound<'py, PyAny>,
    tc: Option<ThermodynamicConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("khfl", khfl),
            ("kqfl", kqfl),
            ("t_bot", t_bot),
            ("q_bot", q_bot),
            ("blh", blh),
        ],
    )?;
    let s = slices_of(&bufs);
    let res = detach_scoped(py, || {
        diagnose_convective_velocity_scale_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            tc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![("khvfl", res.khvfl), ("w_star", res.w_star)],
        &shape,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_layer_ri_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    tc: Option<ThermodynamicConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (nlev, ncol, bufs) = borrow_col_2d_req::<T>(
        py,
        &[("u", u), ("v", v), ("t", t), ("q", q), ("geom", geom)],
    )?;
    let s = slices_of(&bufs);
    let out = detach_scoped(py, || {
        diagnose_layer_richardson_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            nlev,
            ncol,
            tc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &[nlev, ncol])
}

struct GwdArgs<'a, 'py> {
    k_type: &'a Bound<'py, PyAny>,
    k_launch: usize,
    k_heat_top: usize,
    k_heat_bot: usize,
    tend_t: &'a Bound<'py, PyAny>,
    paph: &'a Bound<'py, PyAny>,
}

#[allow(clippy::too_many_arguments)]
fn run_turb_edr_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    tend_udif: &Bound<'py, PyAny>,
    tend_vdif: &Bound<'py, PyAny>,
    tenogw_u: &Bound<'py, PyAny>,
    tenogw_v: &Bound<'py, PyAny>,
    disscu: &Bound<'py, PyAny>,
    k_top: usize,
    gwd_args: Option<GwdArgs<'_, 'py>>,
    tc: Option<ThermodynamicConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_col_2d_req::<T>(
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
    let gwd_bufs = match gwd_args {
        None => None,
        Some(g) => {
            let kt = borrow_1d::<i32>(py, g.k_type, "k_type", "int32")?;
            if kt.len() != ncol {
                return Err(value_err(format!(
                    "k_type length {} does not match ncol {ncol}",
                    kt.len()
                )));
            }
            let tt = borrow_nd_c::<T>(py, g.tend_t, "tend_t", T::DTYPE_NAME)?;
            if tt.shape() != [nlev, ncol] {
                return Err(value_err(format!(
                    "tend_t shape {:?} does not match ({nlev}, {ncol})",
                    tt.shape()
                )));
            }
            let ph = borrow_nd_c::<T>(py, g.paph, "paph", T::DTYPE_NAME)?;
            if ph.shape() != [nlev + 1, ncol] {
                return Err(value_err(format!(
                    "paph shape {:?} does not match ({}, {ncol})",
                    ph.shape(),
                    nlev + 1
                )));
            }
            Some((kt, g.k_launch, g.k_heat_top, g.k_heat_bot, tt, ph))
        }
    };

    let s = slices_of(&bufs);
    let gwd_input = gwd_bufs
        .as_ref()
        .map(|(kt, kl, kht, khb, tt, ph)| ConvectiveGwdInput {
            k_type: kt.as_slice(),
            k_launch: *kl,
            k_heat_top: *kht,
            k_heat_bot: *khb,
            tend_t: tt.as_slice(),
            paph: ph.as_slice(),
        });
    let res = detach_scoped(py, || {
        diagnose_turbulence_edr_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            nlev,
            ncol,
            k_top,
            gwd_input.as_ref(),
            tc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![("edr_cat", res.edr_cat), ("edr_mwt", res.edr_mwt)],
        &[nlev, ncol],
    )
}

#[allow(clippy::too_many_arguments)]
fn run_cat_ellrod_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    dudx: &Bound<'py, PyAny>,
    dvdx: &Bound<'py, PyAny>,
    vor: &Bound<'py, PyAny>,
    div: &Bound<'py, PyAny>,
    k_top: usize,
    ri: Option<&Bound<'py, PyAny>>,
    dtdx: Option<&Bound<'py, PyAny>>,
    dtdy: Option<&Bound<'py, PyAny>>,
    orog: Option<&Bound<'py, PyAny>>,
    orog_std: Option<&Bound<'py, PyAny>>,
    uv_low: Option<&Bound<'py, PyAny>>,
    tc: Option<ThermodynamicConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) = borrow_col_2d_req::<T>(
        py,
        &[
            ("u", u),
            ("v", v),
            ("t", t),
            ("p", p),
            ("geom", geom),
            ("dudx", dudx),
            ("dvdx", dvdx),
            ("vor", vor),
            ("div", div),
        ],
    )?;
    let opt3 = borrow_opt_typed::<T>(
        py,
        &[("ri", ri), ("dtdx", dtdx), ("dtdy", dtdy)],
        &[nlev, ncol],
    )?;
    let opt2 = borrow_opt_typed::<T>(
        py,
        &[("orog", orog), ("orog_std", orog_std), ("uv_low", uv_low)],
        &[ncol],
    )?;
    let s = slices_of(&bufs);
    let s3 = opt_slices_of(&opt3);
    let s2 = opt_slices_of(&opt2);
    let res = detach_scoped(py, || {
        diagnose_cat_ellrod_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            nlev,
            ncol,
            k_top,
            s3[0],
            s3[1],
            s3[2],
            s2[0],
            s2[1],
            s2[2],
            tc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    let mut entries = vec![
        ("shear", res.shear),
        ("deformation", res.deformation),
        ("ellrod1", res.ellrod1),
        ("edr_ellrod", res.edr_ellrod),
    ];
    if let (Some(f3d), Some(mwt)) = (res.f3d, res.edr_mwt) {
        entries.push(("f3d", f3d));
        entries.push(("edr_mwt", mwt));
    }
    box_dict(py, entries, &[nlev, ncol])
}

#[allow(clippy::too_many_arguments)]
fn run_ducting_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    return_refractivity: bool,
    tc: Option<ThermodynamicConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, bufs) =
        borrow_col_2d_req::<T>(py, &[("t", t), ("q", q), ("p", p), ("geom", geom)])?;
    let s = slices_of(&bufs);
    let res = detach_scoped(py, || {
        diagnose_refractivity_ducting_batch_with_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            nlev,
            ncol,
            return_refractivity,
            tc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    ducting_batch_to_py(py, res, nlev, ncol)
}

fn run_tofd_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    sigflt: &Bound<'py, PyAny>,
    tc: Option<ThermodynamicConstants>,
    pc: Option<RustPblConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (nlev, ncol, bufs) = borrow_col_2d_req::<T>(py, &[("u", u), ("v", v), ("geom", geom)])?;
    let sig_buf = borrow_opt_typed::<T>(py, &[("sigflt", Some(sigflt))], &[ncol])?;
    let s = slices_of(&bufs);
    let sig_s = sig_buf[0].as_ref().expect("some").as_slice();
    let out = detach_scoped(py, || {
        diagnose_tofd_batch_with_constants(
            s[0],
            s[1],
            s[2],
            sig_s,
            nlev,
            ncol,
            tc.as_ref(),
            pc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &[nlev, ncol])
}

/// Diagnose CY49R1 `VDFDPBL` bulk-Richardson PBL height and optional `w_*`.
#[pyfunction]
#[pyo3(signature = (u, v, t, q, geom, *, khfl=None, kqfl=None, constants=None, pbl_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_pbl_height<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    khfl: Option<&Bound<'py, PyAny>>,
    kqfl: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(py, &[u, v, t, q, geom], &[khfl, kqfl]);
    dispatch_f32_f64!(
        use_f32,
        run_pbl_height_typed,
        (py, u, v, t, q, geom, khfl, kqfl, tc, pc)
    )
}

/// Diagnose 2D CY49R1 `VDFEIS` Estimated Inversion Strength (`EIS`), `LTS`, `LCL`, and Sc mask.
#[pyfunction]
#[pyo3(signature = (t_sfc, q_sfc, p_sfc, t_upper, p_upper, geom_upper, p_mid, *, lcl=None, constants=None, moist_constants=None, pbl_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_eis<'py>(
    py: Python<'py>,
    t_sfc: &Bound<'py, PyAny>,
    q_sfc: &Bound<'py, PyAny>,
    p_sfc: &Bound<'py, PyAny>,
    t_upper: &Bound<'py, PyAny>,
    p_upper: &Bound<'py, PyAny>,
    geom_upper: &Bound<'py, PyAny>,
    p_mid: &Bound<'py, PyAny>,
    lcl: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(
        py,
        &[t_sfc, q_sfc, p_sfc, t_upper, p_upper, geom_upper, p_mid],
        &[lcl],
    );
    dispatch_f32_f64!(
        use_f32,
        run_eis_typed,
        (py, t_sfc, q_sfc, p_sfc, t_upper, p_upper, geom_upper, p_mid, lcl, tc, mc, pc)
    )
}

/// Diagnose CY49R1 `VDFHGHTN` kinematic virtual heat flux `khvfl` and convective velocity `w_*`.
#[pyfunction]
#[pyo3(signature = (khfl, kqfl, t_bot, q_bot, blh, *, constants=None, pbl_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_convective_velocity_scale<'py>(
    py: Python<'py>,
    khfl: &Bound<'py, PyAny>,
    kqfl: &Bound<'py, PyAny>,
    t_bot: &Bound<'py, PyAny>,
    q_bot: &Bound<'py, PyAny>,
    blh: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(py, &[khfl, kqfl, t_bot, q_bot, blh], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_conv_vel_typed,
        (py, khfl, kqfl, t_bot, q_bot, blh, tc, pc)
    )
}

/// Diagnose CY49R1 `VDFHGHTN` layer-to-layer Richardson number `PRI`.
#[pyfunction]
#[pyo3(signature = (u, v, t, q, geom, *, constants=None, pbl_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_layer_richardson<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc = extract_constants(py, constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(py, &[u, v, t, q, geom], &[]);
    dispatch_f32_f64!(use_f32, run_layer_ri_typed, (py, u, v, t, q, geom, tc, pc))
}

/// Diagnose CY49R1 `DIAG_TURB` operational clear-air & mountain-wave turbulence EDR.
#[pyfunction]
#[pyo3(signature = (
    u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu,
    *,
    k_top=None,
    k_type=None,
    k_launch=None,
    k_heat_top=None,
    k_heat_bot=None,
    tend_t=None,
    paph=None,
    constants=None,
    pbl_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_turbulence_edr<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    tend_udif: &Bound<'py, PyAny>,
    tend_vdif: &Bound<'py, PyAny>,
    tenogw_u: &Bound<'py, PyAny>,
    tenogw_v: &Bound<'py, PyAny>,
    disscu: &Bound<'py, PyAny>,
    k_top: Option<&Bound<'py, PyAny>>,
    k_type: Option<&Bound<'py, PyAny>>,
    k_launch: Option<&Bound<'py, PyAny>>,
    k_heat_top: Option<&Bound<'py, PyAny>>,
    k_heat_bot: Option<&Bound<'py, PyAny>>,
    tend_t: Option<&Bound<'py, PyAny>>,
    paph: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let k_top_u = parse_opt_index_val(k_top, "k_top")?.unwrap_or(0);
    let gwd_present = [
        k_type.filter(|v| !v.is_none()).is_some(),
        k_launch.filter(|v| !v.is_none()).is_some(),
        k_heat_top.filter(|v| !v.is_none()).is_some(),
        k_heat_bot.filter(|v| !v.is_none()).is_some(),
        tend_t.filter(|v| !v.is_none()).is_some(),
        paph.filter(|v| !v.is_none()).is_some(),
    ];
    let gwd_args = if gwd_present.iter().all(|&b| !b) {
        None
    } else if gwd_present.iter().all(|&b| b) {
        Some(GwdArgs {
            k_type: k_type.expect("checked"),
            k_launch: parse_nonneg_index_val(k_launch.expect("checked"), "k_launch")?,
            k_heat_top: parse_nonneg_index_val(k_heat_top.expect("checked"), "k_heat_top")?,
            k_heat_bot: parse_nonneg_index_val(k_heat_bot.expect("checked"), "k_heat_bot")?,
            tend_t: tend_t.expect("checked"),
            paph: paph.expect("checked"),
        })
    } else {
        return Err(PyValueError::new_err(
            "convective GWD inputs (k_type, k_launch, k_heat_top, k_heat_bot, tend_t, paph) must all be provided together",
        ));
    };

    let tc = extract_constants(py, constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(
        py,
        &[u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu],
        &[tend_t, paph],
    );
    dispatch_f32_f64!(
        use_f32,
        run_turb_edr_typed,
        (py, u, v, tend_udif, tend_vdif, tenogw_u, tenogw_v, disscu, k_top_u, gwd_args, tc, pc)
    )
}

/// Diagnose CY49R1 `DIAG_TURB` Ellrod-1 CAT and optional 3D frontogenesis MWT diagnostics.
#[pyfunction]
#[pyo3(signature = (
    u, v, t, p, geom, dudx, dvdx, vor, div,
    *,
    k_top=None,
    ri=None,
    dtdx=None,
    dtdy=None,
    orog=None,
    orog_std=None,
    uv_low=None,
    constants=None,
    pbl_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_cat_ellrod<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    dudx: &Bound<'py, PyAny>,
    dvdx: &Bound<'py, PyAny>,
    vor: &Bound<'py, PyAny>,
    div: &Bound<'py, PyAny>,
    k_top: Option<&Bound<'py, PyAny>>,
    ri: Option<&Bound<'py, PyAny>>,
    dtdx: Option<&Bound<'py, PyAny>>,
    dtdy: Option<&Bound<'py, PyAny>>,
    orog: Option<&Bound<'py, PyAny>>,
    orog_std: Option<&Bound<'py, PyAny>>,
    uv_low: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let k_top_u = parse_opt_index_val(k_top, "k_top")?.unwrap_or(0);
    let tc = extract_constants(py, constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(
        py,
        &[u, v, t, p, geom, dudx, dvdx, vor, div],
        &[ri, dtdx, dtdy, orog, orog_std, uv_low],
    );
    dispatch_f32_f64!(
        use_f32,
        run_cat_ellrod_typed,
        (
            py, u, v, t, p, geom, dudx, dvdx, vor, div, k_top_u, ri, dtdx, dtdy, orog, orog_std,
            uv_low, tc, pc
        )
    )
}

/// Diagnose 3D CY49R1 `VDFEIS` + marine BL inversion strength over `(nlev, ncol)` columns.
#[pyfunction]
#[pyo3(signature = (t, q, p, geom, *, k_upper=None, k_mid=None, lcl=None, constants=None, moist_constants=None, pbl_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_inversion_strength<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    k_upper: Option<&Bound<'py, PyAny>>,
    k_mid: Option<&Bound<'py, PyAny>>,
    lcl: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ku = parse_opt_index_val(k_upper, "k_upper")?;
    let km = parse_opt_index_val(k_mid, "k_mid")?;
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(py, &[t, q, p, geom], &[lcl]);
    dispatch_f32_f64!(
        use_f32,
        run_inversion_strength_typed,
        (py, t, q, p, geom, ku, km, lcl, tc, mc, pc)
    )
}

/// Diagnose CY49R1 `DUCTDIA` atmospheric refractivity and radar ducting.
#[pyfunction]
#[pyo3(signature = (t, q, p, geom, *, return_refractivity=false, constants=None, pbl_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_refractivity_ducting<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    return_refractivity: bool,
    constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(py, &[t, q, p, geom], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_ducting_typed,
        (py, t, q, p, geom, return_refractivity, tc, pc)
    )
}

/// Diagnose CY49R1 `VDFTOFDC` turbulent orographic form drag coefficients `ptofdc`.
#[pyfunction]
#[pyo3(signature = (u, v, geom, sigflt, *, constants=None, pbl_constants=None))]
fn physics_diagnose_tofd<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    sigflt: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    pbl_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc = extract_constants(py, constants)?;
    let pc = extract_pbl_constants(py, pbl_constants)?;
    let use_f32 = all_f32(py, &[u, v, geom, sigflt], &[]);
    dispatch_f32_f64!(use_f32, run_tofd_typed, (py, u, v, geom, sigflt, tc, pc))
}

pub(crate) fn register_physics_pbl(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PblConstants>()?;
    m.add_class::<StreamingPblHeightAccumulator>()?;
    m.add_class::<StreamingInversionAccumulator>()?;
    m.add_class::<StreamingDuctingAccumulator>()?;
    m.add_function(wrap_pyfunction!(physics_diagnose_pbl_height, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_eis, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_inversion_strength, m)?)?;
    m.add_function(wrap_pyfunction!(
        physics_diagnose_convective_velocity_scale,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_layer_richardson, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_turbulence_edr, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_cat_ellrod, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_refractivity_ducting, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_tofd, m)?)?;
    Ok(())
}
