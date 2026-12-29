//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY49R1 atmospheric physics (`fullpos-physics`).

use fullpos_core::ThermodynamicConstants;
use fullpos_kernels::physics::{
    cuadjtq_batch_with_moist_constants, diagnose_ocean_skin_batch_with_surface_constants,
    diagnose_screen_level_batch_with_surface_constants, lcl_batch_with_moist_constants,
    monin_obukhov_from_fluxes_batch_with_surface_constants,
    monin_obukhov_from_profile_batch_with_surface_constants,
    qsupersatclip_batch_with_moist_constants, satur_batch_with_moist_constants,
    sea_roughness_batch_with_surface_constants, wet_bulb_temperature_batch_with_moist_constants,
};
use fullpos_physics::execution::capabilities;
use fullpos_physics::moist_thermo::{
    CuadjtqMode, MoistThermoConstants as RustMoistThermoConstants, SaturFlag,
};
use fullpos_physics::surface_layer::{
    FluxSignConvention, MoninObukhovFluxConfig, MoninObukhovProfileConfig, OceanSkinConfig,
    SurfaceLayerConstants as RustSurfaceLayerConstants,
};
use numpy::Element;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_nd_c, dispatch_f32_f64, into_pyarray_dyn, is_f32_ndarray, type_name_str, value_err,
    BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

#[inline(never)]
pub(crate) fn py_const_parse_mapping(
    py: Python<'_>,
    cls_name: &str,
    mapping: &Bound<'_, PyAny>,
    fields: &[&'static str],
    vals: &mut [f64],
) -> PyResult<()> {
    let items = crate::ffi::extract_mapping_items(py, mapping, cls_name)?;
    let mut seen = vec![false; fields.len()];
    for (k, v) in items {
        let Some(idx) = fields.iter().position(|&f| f == k.as_str()) else {
            return Err(crate::ffi::unknown_key_err(cls_name, &k, fields));
        };
        if seen[idx] {
            return Err(PyValueError::new_err(format!(
                "duplicate {cls_name} field {k:?}"
            )));
        }
        seen[idx] = true;
        if let Some(parsed) = crate::ffi::extract_opt_f64(Some(&v), fields[idx])? {
            vals[idx] = parsed;
        }
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn py_const_apply_kwargs(
    fields: &[&'static str],
    opts: &[Option<&Bound<'_, PyAny>>],
    vals: &mut [f64],
) -> PyResult<()> {
    for ((&name, opt), slot) in fields.iter().zip(opts.iter().copied()).zip(vals.iter_mut()) {
        if let Some(v) = crate::ffi::extract_opt_f64(opt, name)? {
            *slot = v;
        }
    }
    Ok(())
}

#[inline(never)]
pub(crate) fn py_const_to_dict<'py>(
    py: Python<'py>,
    fields: &[&'static str],
    vals: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (&name, &val) in fields.iter().zip(vals.iter()) {
        d.set_item(name, val)?;
    }
    Ok(d)
}

#[inline(never)]
pub(crate) fn py_const_overrides<'py>(
    py: Python<'py>,
    fields: &[&'static str],
    vals: &[f64],
    defs: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for ((&name, &val), &dval) in fields.iter().zip(vals.iter()).zip(defs.iter()) {
        if val != dval {
            d.set_item(name, val)?;
        }
    }
    Ok(d)
}

#[inline(never)]
pub(crate) fn py_const_repr(
    cls_name: &str,
    is_default: bool,
    fields: &[&'static str],
    vals: &[f64],
    defs: &[f64],
) -> String {
    if is_default {
        return format!("{cls_name}()");
    }
    let mut parts = Vec::new();
    for ((&name, &val), &dval) in fields.iter().zip(vals.iter()).zip(defs.iter()) {
        if val != dval {
            parts.push(format!("{name}={val:?}"));
        }
    }
    format!("{cls_name}({})", parts.join(", "))
}

macro_rules! define_py_constants {
    (
        $PyName:ident,
        $RustName:ident,
        $parse_fn:ident,
        $extract_fn:ident,
        $doc:literal,
        [$($field:ident),+ $(,)?]
        $(; $($extra:tt)*)?
    ) => {
        const _: () = ();

        #[doc = $doc]
        #[pyclass(frozen, module = "fullpos._fullpos_rs")]
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub(crate) struct $PyName {
            pub(crate) inner: $RustName,
        }

        impl $PyName {
            const FIELDS: &'static [&'static str] = &[$(stringify!($field)),+];

            fn to_arr(c: &$RustName) -> [f64; Self::FIELDS.len()] {
                [$(c.$field),+]
            }

            fn from_arr(vals: &[f64; Self::FIELDS.len()]) -> PyResult<$RustName> {
                let mut inner = $RustName::default();
                let mut i = 0usize;
                $(
                    inner.$field = vals[i];
                    i += 1;
                )+
                let _ = i;
                inner.validate().map_err($crate::error_to_py)?;
                Ok(inner)
            }
        }

        pub(crate) fn $parse_fn(
            py: Python<'_>,
            mapping: &Bound<'_, PyAny>,
        ) -> PyResult<$RustName> {
            let mut vals = $PyName::to_arr(&$RustName::default());
            $crate::physics::py_const_parse_mapping(
                py,
                stringify!($PyName),
                mapping,
                $PyName::FIELDS,
                &mut vals,
            )?;
            $PyName::from_arr(&vals)
        }

        pub(crate) fn $extract_fn(
            py: Python<'_>,
            obj: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Option<$RustName>> {
            let Some(val) = obj else {
                return Ok(None);
            };
            if val.is_none() {
                return Ok(None);
            }
            if let Ok(bound) = val.extract::<PyRef<'_, $PyName>>() {
                return Ok((!bound.inner.is_default()).then_some(bound.inner));
            }
            let parsed = $parse_fn(py, val)?;
            Ok((!parsed.is_default()).then_some(parsed))
        }

        #[pymethods]
        impl $PyName {
            #[new]
            #[pyo3(signature = (*, $($field = None),+))]
            #[allow(clippy::too_many_arguments)]
            fn new($($field: Option<&Bound<'_, PyAny>>),+) -> PyResult<Self> {
                let mut vals = Self::to_arr(&$RustName::default());
                $crate::physics::py_const_apply_kwargs(Self::FIELDS, &[$($field),+], &mut vals)?;
                Ok(Self {
                    inner: Self::from_arr(&vals)?,
                })
            }

            #[classmethod]
            fn from_mapping(
                cls: &Bound<'_, pyo3::types::PyType>,
                mapping: &Bound<'_, PyAny>,
            ) -> PyResult<Self> {
                Ok(Self {
                    inner: $parse_fn(cls.py(), mapping)?,
                })
            }

            $(
                #[getter]
                fn $field(&self) -> f64 {
                    self.inner.$field
                }
            )+

            #[getter]
            fn is_default(&self) -> bool {
                self.inner.is_default()
            }

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
                $crate::physics::py_const_to_dict(py, Self::FIELDS, &Self::to_arr(&self.inner))
            }

            fn overrides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
                $crate::physics::py_const_overrides(
                    py,
                    Self::FIELDS,
                    &Self::to_arr(&self.inner),
                    &Self::to_arr(&$RustName::default()),
                )
            }

            #[pyo3(signature = (*, $($field = None),+))]
            #[allow(clippy::too_many_arguments)]
            fn replace(&self, $($field: Option<&Bound<'_, PyAny>>),+) -> PyResult<Self> {
                let mut vals = Self::to_arr(&self.inner);
                $crate::physics::py_const_apply_kwargs(Self::FIELDS, &[$($field),+], &mut vals)?;
                Ok(Self {
                    inner: Self::from_arr(&vals)?,
                })
            }

            fn __repr__(&self) -> String {
                $crate::physics::py_const_repr(
                    stringify!($PyName),
                    self.inner.is_default(),
                    Self::FIELDS,
                    &Self::to_arr(&self.inner),
                    &Self::to_arr(&$RustName::default()),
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

            fn __reduce__<'py>(
                slf: &Bound<'py, Self>,
            ) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
                let py = slf.py();
                let cls = slf.get_type();
                let from_mapping = cls.getattr("from_mapping")?;
                let d = slf.borrow().to_dict(py)?;
                let args = pyo3::types::PyTuple::new(py, [d.into_any()])?;
                pyo3::types::PyTuple::new(py, [from_mapping, args.into_any()])
            }
            $($($extra)*)?
        }
    };
}

pub(crate) enum DualStreamAcc<A32, A64> {
    F32(A32),
    F64(A64),
}

macro_rules! match_dual {
    ($inner:expr, |$acc:ident| $body:expr) => {
        match $inner {
            $crate::physics::DualStreamAcc::F32($acc) => $body,
            $crate::physics::DualStreamAcc::F64($acc) => $body,
        }
    };
}

macro_rules! impl_dual_stream_acc_common {
    ($PyAcc:ident, $dir:literal, |$self_:ident, $py:ident, $consume:ident| $fin:expr, { $($extra:tt)* }) => {
        #[pymethods]
        impl $PyAcc {
            $($extra)*

            #[getter]
            fn direction(&self) -> &'static str {
                $dir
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
                let est = match_dual!(&self.inner, |acc| acc.estimate_memory_bytes(chunk_levels))
                    .map_err($crate::error_to_py)?;
                $crate::ffi::mem_est_to_pydict(py, est)
            }

            fn reset(&mut self) {
                match_dual!(&mut self.inner, |acc| acc.reset());
            }

            #[pyo3(signature = (consume=false))]
            fn finalize<'py>(
                &mut $self_,
                $py: Python<'py>,
                $consume: bool,
            ) -> PyResult<Bound<'py, PyDict>> {
                $fin
            }
        }
    };
}

#[path = "physics_aerosol.rs"]
mod physics_aerosol;
#[path = "physics_aerosol_deposition.rs"]
mod physics_aerosol_deposition;
#[path = "physics_cloud_optics_constants.rs"]
mod physics_cloud_optics_constants;
#[path = "physics_cloud_optics_mcica.rs"]
mod physics_cloud_optics_mcica;
#[path = "physics_clouds_fog.rs"]
mod physics_clouds_fog;
#[path = "physics_convection.rs"]
mod physics_convection;
#[path = "physics_eddy_diffusivity.rs"]
mod physics_eddy_diffusivity;
#[path = "physics_gravity_wave.rs"]
mod physics_gravity_wave;
#[path = "physics_land_surface.rs"]
mod physics_land_surface;
#[path = "physics_pbl.rs"]
mod physics_pbl;
#[path = "physics_rad_micro.rs"]
mod physics_rad_micro;
#[path = "physics_supersat.rs"]
mod physics_supersat;
#[path = "physics_turbulence_edr.rs"]
mod physics_turbulence_edr;

define_py_constants!(
    MoistThermoConstants,
    RustMoistThermoConstants,
    parse_moist_constants_mapping,
    extract_moist_constants,
    "Immutable, validated moist thermodynamic saturation/linearized-physics constants.",
    [
        r3les,
        r3ies,
        r4les,
        r4ies,
        es_triple_point,
        rtice_offset,
        rticecu_offset,
        zqmax,
        rlpal1,
        rlpal2
    ]
);

define_py_constants!(
    SurfaceLayerConstants,
    RustSurfaceLayerConstants,
    parse_surface_constants_mapping,
    extract_surface_constants,
    "Immutable, validated OpenIFS CY49R1 surface-layer and ocean-skin constants.",
    [
        kappa,
        charnock,
        repdu2,
        repust,
        rnu,
        rnum_coeff,
        rnuh_coeff,
        rnuq_coeff,
        pbl_height_m,
        rcdhalf,
        rchba,
        rchbb,
        rchbc,
        rchbd,
        rchbhdl,
        rcheta,
        rchetb,
        rz0ice,
        z0hq_min,
        zcdfc,
        knmi_zscale,
        knmi_zlimval,
        ocean_rho_w,
        ocean_rho_a,
        ocean_cp_w,
        ocean_kw,
        ocean_csa,
        ocean_cra,
        ocean_dzc,
        ocean_nu_profile,
        louis_b,
        louis_c,
        louis_d,
        az0ice,
        bz0ice,
        cz0ice,
        ocean_t0_k,
        ocean_nuw_c0,
        ocean_nuw_c1,
        ocean_nuw_c2,
        ocean_zeps,
        ocean_alpha_min,
        ocean_alpha_coeff,
        ocean_alpha_exp,
        ocean_alpha_offset_k
    ]
);

pub(crate) fn all_f32(
    py: Python<'_>,
    required: &[&Bound<'_, PyAny>],
    optional: &[Option<&Bound<'_, PyAny>>],
) -> bool {
    required.iter().all(|obj| is_f32_ndarray(py, obj))
        && optional
            .iter()
            .flatten()
            .filter(|obj| !obj.is_none())
            .all(|obj| is_f32_ndarray(py, obj))
}

pub(crate) fn borrow_req_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
) -> PyResult<(Vec<usize>, Vec<BufND<'py, T>>)> {
    let mut bufs = Vec::with_capacity(items.len());
    let mut expected_shape: Option<Vec<usize>> = None;
    for &(name, obj) in items {
        let buf = borrow_nd_c::<T>(py, obj, name, T::DTYPE_NAME)?;
        match &expected_shape {
            None => expected_shape = Some(buf.shape().to_vec()),
            Some(exp) if buf.shape() != exp.as_slice() => {
                return Err(value_err(format!(
                    "{name} shape {:?} does not match expected shape {exp:?}",
                    buf.shape()
                )));
            }
            _ => {}
        }
        bufs.push(buf);
    }
    Ok((expected_shape.unwrap_or_default(), bufs))
}

pub(crate) fn borrow_req_one<'py, T: FfiFloat>(
    py: Python<'py>,
    name: &str,
    obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<BufND<'py, T>> {
    if obj.is_none() {
        return Err(value_err(format!("{name} must not be None")));
    }
    let buf = borrow_nd_c::<T>(py, obj, name, T::DTYPE_NAME)?;
    if buf.shape() != expected_shape {
        return Err(value_err(format!(
            "{name} shape {:?} does not match expected shape {expected_shape:?}",
            buf.shape()
        )));
    }
    Ok(buf)
}

pub(crate) fn borrow_req_shaped<'py, T: FfiFloat>(
    py: Python<'py>,
    items: &[(&str, &Bound<'py, PyAny>)],
    expected_shape: &[usize],
) -> PyResult<Vec<BufND<'py, T>>> {
    items
        .iter()
        .map(|&(name, obj)| borrow_req_one::<T>(py, name, obj, expected_shape))
        .collect()
}

pub(crate) fn require_opt_arg<'a, 'py>(
    opt: Option<&'a Bound<'py, PyAny>>,
    msg: &str,
) -> PyResult<&'a Bound<'py, PyAny>> {
    opt.filter(|v| !v.is_none())
        .ok_or_else(|| value_err(msg.to_owned()))
}

pub(crate) fn borrow_opt_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    items: &[(&str, Option<&Bound<'py, PyAny>>)],
    expected_shape: &[usize],
) -> PyResult<Vec<Option<BufND<'py, T>>>> {
    let mut out = Vec::with_capacity(items.len());
    for &(name, opt) in items {
        let Some(obj) = opt.filter(|v| !v.is_none()) else {
            out.push(None);
            continue;
        };
        let buf = borrow_nd_c::<T>(py, obj, name, T::DTYPE_NAME)?;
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

#[inline]
pub(crate) fn slices_of<'a, T: Element>(bufs: &'a [BufND<'_, T>]) -> Vec<&'a [T]> {
    bufs.iter().map(BufND::as_slice).collect()
}

#[inline]
pub(crate) fn opt_slices_of<'a, T: Element>(
    bufs: &'a [Option<BufND<'_, T>>],
) -> Vec<Option<&'a [T]>> {
    bufs.iter()
        .map(|opt| opt.as_ref().map(BufND::as_slice))
        .collect()
}

pub(crate) fn borrow_2d_cols<'py, T: FfiFloat>(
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

pub(crate) fn parse_enum_arg<E: Copy>(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
    default_val: E,
    codes: &[(isize, E)],
    aliases: &[(&str, E)],
) -> PyResult<E> {
    let Some(obj) = obj.filter(|v| !v.is_none()) else {
        return Ok(default_val);
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a string or integer, got bool"
        )));
    }
    if let Ok(code) = obj.extract::<isize>() {
        if let Some(&(_, val)) = codes.iter().find(|&&(k, _)| k == code) {
            return Ok(val);
        }
        return Err(PyValueError::new_err(format!("unknown {name} code {code}")));
    }
    if let Ok(s) = obj.extract::<&str>() {
        let norm = s.trim().to_ascii_lowercase().replace('-', "_");
        if let Some(&(_, val)) = aliases.iter().find(|&&(k, _)| k == norm.as_str()) {
            return Ok(val);
        }
        return Err(PyValueError::new_err(format!("unknown {name} {norm:?}")));
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be str or int, got {}",
        type_name_str(obj)
    )))
}

pub(crate) fn extract_opt_bool(
    obj: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<bool>> {
    let Some(val) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if val.is_instance_of::<PyBool>() {
        return val.extract::<bool>().map(Some);
    }
    if val
        .get_type()
        .name()
        .is_ok_and(|name| name.to_string_lossy() == "bool_")
    {
        return val.is_truthy().map(Some);
    }
    Err(PyTypeError::new_err(format!(
        "{field} must be a bool, got {}",
        type_name_str(val)
    )))
}

fn box_tuple2<'py, T: Element>(
    py: Python<'py>,
    a: Vec<T>,
    b: Vec<T>,
    shape: &[usize],
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    Ok((
        into_pyarray_dyn(py, a, shape)?,
        into_pyarray_dyn(py, b, shape)?,
    ))
}

fn box_tuple3<'py, T: Element>(
    py: Python<'py>,
    a: Vec<T>,
    b: Vec<T>,
    c: Vec<T>,
    shape: &[usize],
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    Ok((
        into_pyarray_dyn(py, a, shape)?,
        into_pyarray_dyn(py, b, shape)?,
        into_pyarray_dyn(py, c, shape)?,
    ))
}

pub(crate) fn box_dict<'py, T: Element>(
    py: Python<'py>,
    entries: Vec<(&str, Vec<T>)>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, vec) in entries {
        dict.set_item(name, into_pyarray_dyn(py, vec, shape)?)?;
    }
    Ok(dict)
}

fn parse_satur_flag(obj: Option<&Bound<'_, PyAny>>) -> PyResult<SaturFlag> {
    let Some(obj) = obj.filter(|v| !v.is_none()) else {
        return Ok(SaturFlag::Cloud);
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "flag must be 'convection'/'cloud' or integer 1/2, got bool",
        ));
    }
    if let Ok(code) = obj.extract::<isize>() {
        return match code {
            1 => Ok(SaturFlag::Convection),
            2 => Ok(SaturFlag::Cloud),
            other => Err(PyValueError::new_err(format!(
                "unknown satur flag {other}; expected 1 ('convection') or 2 ('cloud')"
            ))),
        };
    }
    if let Ok(s) = obj.extract::<&str>() {
        return match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "1" | "conv" | "convection" | "cu" => Ok(SaturFlag::Convection),
            "2" | "cld" | "cloud" => Ok(SaturFlag::Cloud),
            other => Err(PyValueError::new_err(format!(
                "unknown satur flag {other:?}; expected 'convection' (1) or 'cloud' (2)"
            ))),
        };
    }
    Err(PyTypeError::new_err(format!(
        "flag must be str or int, got {}",
        type_name_str(obj)
    )))
}

fn parse_cuadjtq_mode(obj: Option<&Bound<'_, PyAny>>) -> PyResult<CuadjtqMode> {
    let Some(obj) = obj.filter(|v| !v.is_none()) else {
        return Ok(CuadjtqMode::MoistSaturationMasked);
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "mode must be a cuadjtq mode name or integer 0..6, got bool",
        ));
    }
    if let Ok(code) = obj.extract::<isize>() {
        return match code {
            0 => Ok(CuadjtqMode::EnvInit),
            1 => Ok(CuadjtqMode::UpdraftCondensation),
            2 => Ok(CuadjtqMode::DowndraftEvaporation),
            3 => Ok(CuadjtqMode::ConvectiveSaturation),
            4 => Ok(CuadjtqMode::MoistSaturationMasked),
            5 => Ok(CuadjtqMode::MoistSaturation),
            6 => Ok(CuadjtqMode::UpdraftCondensationMaskedWater),
            other => Err(PyValueError::new_err(format!(
                "unknown cuadjtq mode {other}; expected integer 0..6"
            ))),
        };
    }
    if let Ok(s) = obj.extract::<&str>() {
        return match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "0" | "env_init" => Ok(CuadjtqMode::EnvInit),
            "1" | "updraft" | "updraft_condensation" => Ok(CuadjtqMode::UpdraftCondensation),
            "2" | "downdraft" | "downdraft_evaporation" => Ok(CuadjtqMode::DowndraftEvaporation),
            "3" | "convective" | "convective_saturation" => Ok(CuadjtqMode::ConvectiveSaturation),
            "4" | "moist_masked" | "moist_saturation_masked" => {
                Ok(CuadjtqMode::MoistSaturationMasked)
            }
            "5" | "moist" | "moist_saturation" => Ok(CuadjtqMode::MoistSaturation),
            "6" | "updraft_water" | "updraft_condensation_masked_water" => {
                Ok(CuadjtqMode::UpdraftCondensationMaskedWater)
            }
            other => Err(PyValueError::new_err(format!(
                "unknown cuadjtq mode {other:?}; expected 0..6 or 'env_init', 'updraft', 'downdraft', 'convective', 'moist_masked', 'moist', 'updraft_water'"
            ))),
        };
    }
    Err(PyTypeError::new_err(format!(
        "mode must be str or int, got {}",
        type_name_str(obj)
    )))
}

fn parse_flux_sign(s: &str) -> PyResult<FluxSignConvention> {
    match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "ecmwf_downward" | "ecmwf" | "downward" => Ok(FluxSignConvention::EcmwfDownward),
        "upward_positive" | "upward" => Ok(FluxSignConvention::UpwardPositive),
        other => Err(PyValueError::new_err(format!(
            "unknown flux_sign {other:?}; expected 'ecmwf_downward' or 'upward_positive'"
        ))),
    }
}

fn parse_kitt(obj: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    let Some(obj) = obj.filter(|v| !v.is_none()) else {
        return Ok(3);
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "kitt must be a positive integer, got bool",
        ));
    }
    let v: isize = obj.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "kitt must be a positive integer, got {}",
            type_name_str(obj)
        ))
    })?;
    if v < 1 {
        return Err(PyValueError::new_err(format!("kitt must be >= 1, got {v}")));
    }
    Ok(v as usize)
}

fn run_satur_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    flag: SaturFlag,
    linear_mixed: bool,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) =
        borrow_req_typed::<T>(py, &[("pressure", pressure), ("temperature", temperature)])?;
    let (p, t) = (bufs[0].as_slice(), bufs[1].as_slice());
    let out = detach_scoped(py, || {
        satur_batch_with_moist_constants(p, t, flag, linear_mixed, tc.as_ref(), mc.as_ref())
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

#[allow(clippy::too_many_arguments)]
fn run_cuadjtq_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    mode: CuadjtqMode,
    linear_mixed: bool,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
        ],
    )?;
    let (p, t, q) = (bufs[0].as_slice(), bufs[1].as_slice(), bufs[2].as_slice());
    let (t_adj, q_adj) = detach_scoped(py, || {
        cuadjtq_batch_with_moist_constants(p, t, q, mode, linear_mixed, tc.as_ref(), mc.as_ref())
    })
    .map_err(error_to_py)?;
    box_tuple2(py, t_adj, q_adj, &shape)
}

fn run_wet_bulb_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
        ],
    )?;
    let (p, t, q) = (bufs[0].as_slice(), bufs[1].as_slice(), bufs[2].as_slice());
    let out = detach_scoped(py, || {
        wet_bulb_temperature_batch_with_moist_constants(p, t, q, tc.as_ref(), mc.as_ref())
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

fn run_lcl_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
        ],
    )?;
    let (p, t, q) = (bufs[0].as_slice(), bufs[1].as_slice(), bufs[2].as_slice());
    let (p_lcl, t_lcl) = detach_scoped(py, || {
        lcl_batch_with_moist_constants(p, t, q, tc.as_ref(), mc.as_ref())
    })
    .map_err(error_to_py)?;
    box_tuple2(py, p_lcl, t_lcl, &shape)
}

fn run_qsupersatclip_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    flag: SaturFlag,
    tc: Option<ThermodynamicConstants>,
    mc: Option<RustMoistThermoConstants>,
) -> PyResult<Bound<'py, PyAny>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("pressure", pressure),
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
        ],
    )?;
    let (p, t, q) = (bufs[0].as_slice(), bufs[1].as_slice(), bufs[2].as_slice());
    let out = detach_scoped(py, || {
        qsupersatclip_batch_with_moist_constants(p, t, q, flag, tc.as_ref(), mc.as_ref())
    })
    .map_err(error_to_py)?;
    into_pyarray_dyn(py, out, &shape)
}

#[allow(clippy::too_many_arguments)]
fn run_mo_from_fluxes_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    sshf: &Bound<'py, PyAny>,
    slhf: &Bound<'py, PyAny>,
    ewss: &Bound<'py, PyAny>,
    nsss: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    height_m: &Bound<'py, PyAny>,
    cfg: MoninObukhovFluxConfig,
    tc: Option<ThermodynamicConstants>,
    sc: Option<RustSurfaceLayerConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("sshf", sshf),
            ("slhf", slhf),
            ("ewss", ewss),
            ("nsss", nsss),
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
            ("pressure", pressure),
            ("height_m", height_m),
        ],
    )?;
    let s: Vec<&[T]> = bufs.iter().map(BufND::as_slice).collect();
    let res = detach_scoped(py, || {
        monin_obukhov_from_fluxes_batch_with_surface_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            &cfg,
            tc.as_ref(),
            sc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("u_star", res.u_star),
            ("w_star", res.w_star),
            ("buoyancy_flux", res.buoyancy_flux),
            ("obukhov_length", res.obukhov_length),
            ("zeta", res.zeta),
            ("rho", res.rho),
            ("z0m", res.z0m),
            ("z0h", res.z0h),
            ("z0q", res.z0q),
        ],
        &shape,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mo_from_profile_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    dry_static_energy: &Bound<'py, PyAny>,
    surface_dry_static_energy: &Bound<'py, PyAny>,
    surface_specific_humidity: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    z0h: &Bound<'py, PyAny>,
    z0q: &Bound<'py, PyAny>,
    buoyancy_flux: &Bound<'py, PyAny>,
    u_curr: Option<&Bound<'py, PyAny>>,
    v_curr: Option<&Bound<'py, PyAny>>,
    init_zdl: Option<&Bound<'py, PyAny>>,
    cfg: MoninObukhovProfileConfig,
    tc: Option<ThermodynamicConstants>,
    sc: Option<RustSurfaceLayerConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("u", u),
            ("v", v),
            ("temperature", temperature),
            ("specific_humidity", specific_humidity),
            ("pressure", pressure),
            ("geopotential", geopotential),
            ("dry_static_energy", dry_static_energy),
            ("surface_dry_static_energy", surface_dry_static_energy),
            ("surface_specific_humidity", surface_specific_humidity),
            ("z0m", z0m),
            ("z0h", z0h),
            ("z0q", z0q),
            ("buoyancy_flux", buoyancy_flux),
        ],
    )?;
    let opt_bufs = borrow_opt_typed::<T>(
        py,
        &[
            ("u_curr", u_curr),
            ("v_curr", v_curr),
            ("init_zdl", init_zdl),
        ],
        &shape,
    )?;
    let s: Vec<&[T]> = bufs.iter().map(BufND::as_slice).collect();
    let uc = opt_bufs[0].as_ref().map(BufND::as_slice);
    let vc = opt_bufs[1].as_ref().map(BufND::as_slice);
    let iz = opt_bufs[2].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        monin_obukhov_from_profile_batch_with_surface_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            s[9],
            s[10],
            s[11],
            s[12],
            uc,
            vc,
            iz,
            &cfg,
            tc.as_ref(),
            sc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("u_star", res.u_star),
            ("w_star", res.w_star),
            ("obukhov_length", res.obukhov_length),
            ("zeta", res.zeta),
            ("cd", res.cd),
            ("ch", res.ch),
            ("cq", res.cq),
            ("cfm", res.cfm),
            ("cfh", res.cfh),
            ("cfq", res.cfq),
            ("kh", res.kh),
            ("kc", res.kc),
            ("psi_m", res.psi_m),
            ("psi_h", res.psi_h),
        ],
        &shape,
    )
}

fn run_sea_roughness_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u_star: &Bound<'py, PyAny>,
    charnock: Option<f64>,
    sea_state_heat: bool,
    charnock_hq: Option<f64>,
    tc: Option<ThermodynamicConstants>,
    sc: Option<RustSurfaceLayerConstants>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (shape, bufs) = borrow_req_typed::<T>(py, &[("u_star", u_star)])?;
    let u_s = bufs[0].as_slice();
    let (z0m, z0h, z0q) = detach_scoped(py, || {
        sea_roughness_batch_with_surface_constants(
            u_s,
            charnock,
            sea_state_heat,
            charnock_hq,
            tc.as_ref(),
            sc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_tuple3(py, z0m, z0h, z0q, &shape)
}

#[allow(clippy::too_many_arguments)]
fn run_screen_level_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    surface_dry_static_energy: &Bound<'py, PyAny>,
    dry_static_energy: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    zdl_wind: &Bound<'py, PyAny>,
    z0ms: &Bound<'py, PyAny>,
    z0h: &Bound<'py, PyAny>,
    z0q: &Bound<'py, PyAny>,
    zdl: &Bound<'py, PyAny>,
    surface_specific_humidity: &Bound<'py, PyAny>,
    pblend: Option<&Bound<'py, PyAny>>,
    fblend: Option<&Bound<'py, PyAny>>,
    u_curr: Option<&Bound<'py, PyAny>>,
    v_curr: Option<&Bound<'py, PyAny>>,
    compute_wind: bool,
    tc: Option<ThermodynamicConstants>,
    sc: Option<RustSurfaceLayerConstants>,
    mc: Option<RustMoistThermoConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("u", u),
            ("v", v),
            ("specific_humidity", specific_humidity),
            ("geopotential", geopotential),
            ("surface_dry_static_energy", surface_dry_static_energy),
            ("dry_static_energy", dry_static_energy),
            ("pressure", pressure),
            ("z0m", z0m),
            ("zdl_wind", zdl_wind),
            ("z0ms", z0ms),
            ("z0h", z0h),
            ("z0q", z0q),
            ("zdl", zdl),
            ("surface_specific_humidity", surface_specific_humidity),
        ],
    )?;
    let opt_bufs = borrow_opt_typed::<T>(
        py,
        &[
            ("pblend", pblend),
            ("fblend", fblend),
            ("u_curr", u_curr),
            ("v_curr", v_curr),
        ],
        &shape,
    )?;
    let s: Vec<&[T]> = bufs.iter().map(BufND::as_slice).collect();
    let pb_opt = opt_bufs[0].as_ref().map(BufND::as_slice);
    let fb_opt = opt_bufs[1].as_ref().map(BufND::as_slice);
    let uc = opt_bufs[2].as_ref().map(BufND::as_slice);
    let vc = opt_bufs[3].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        diagnose_screen_level_batch_with_surface_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            s[9],
            s[10],
            s[11],
            s[12],
            s[13],
            pb_opt,
            fb_opt,
            uc,
            vc,
            compute_wind,
            tc.as_ref(),
            sc.as_ref(),
            mc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("u10", res.u10),
            ("v10", res.v10),
            ("u10n", res.u10n),
            ("v10n", res.v10n),
            ("u_star", res.u_star),
            ("t2m", res.t2m),
            ("d2m", res.d2m),
            ("q2m", res.q2m),
        ],
        &shape,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_ocean_skin_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    ssr: &Bound<'py, PyAny>,
    slr: &Bound<'py, PyAny>,
    sshf: &Bound<'py, PyAny>,
    slhf: &Bound<'py, PyAny>,
    ewss: &Bound<'py, PyAny>,
    nsss: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t_skin_prev: &Bound<'py, PyAny>,
    sst: &Bound<'py, PyAny>,
    u_stokes: Option<&Bound<'py, PyAny>>,
    v_stokes: Option<&Bound<'py, PyAny>>,
    cfg: OceanSkinConfig,
    tc: Option<ThermodynamicConstants>,
    sc: Option<RustSurfaceLayerConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (shape, bufs) = borrow_req_typed::<T>(
        py,
        &[
            ("ssr", ssr),
            ("slr", slr),
            ("sshf", sshf),
            ("slhf", slhf),
            ("ewss", ewss),
            ("nsss", nsss),
            ("u", u),
            ("v", v),
            ("t_skin_prev", t_skin_prev),
            ("sst", sst),
        ],
    )?;
    let opt_bufs = borrow_opt_typed::<T>(
        py,
        &[("u_stokes", u_stokes), ("v_stokes", v_stokes)],
        &shape,
    )?;
    let s: Vec<&[T]> = bufs.iter().map(BufND::as_slice).collect();
    let ust = opt_bufs[0].as_ref().map(BufND::as_slice);
    let vst = opt_bufs[1].as_ref().map(BufND::as_slice);
    let res = detach_scoped(py, || {
        diagnose_ocean_skin_batch_with_surface_constants(
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            s[9],
            ust,
            vst,
            &cfg,
            tc.as_ref(),
            sc.as_ref(),
        )
    })
    .map_err(error_to_py)?;
    box_dict(
        py,
        vec![
            ("t_skin", res.t_skin),
            ("delta_cool", res.delta_cool),
            ("delta_warm", res.delta_warm),
            ("u_star_air", res.u_star_air),
        ],
        &shape,
    )
}

/// Return capability metadata for the `fullpos-physics` Rust backend.
#[pyfunction]
fn physics_capabilities(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let caps = capabilities();
    let dict = PyDict::new(py);
    dict.set_item("crate", caps.crate_name)?;
    dict.set_item("openifs_cycle", caps.openifs_cycle)?;
    dict.set_item("enabled", caps.enabled)?;
    dict.set_item("precisions", caps.precisions.to_vec())?;
    dict.set_item("modules", caps.modules.to_vec())?;
    Ok(dict)
}

/// Compute OpenIFS CY49R1 `SATUR` saturation specific humidity `qsat`.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, *, flag=None, linear_mixed=false, constants=None, moist_constants=None))]
fn physics_satur<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    flag: Option<&Bound<'py, PyAny>>,
    linear_mixed: bool,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let parsed_flag = parse_satur_flag(flag)?;
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let use_f32 = all_f32(py, &[pressure, temperature], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_satur_typed,
        (py, pressure, temperature, parsed_flag, linear_mixed, tc, mc)
    )
}

/// Compute OpenIFS CY49R1 `CUADJTQ` iterative saturation adjustment `(t_adj, q_adj)`.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, specific_humidity, *, mode=None, linear_mixed=false, constants=None, moist_constants=None))]
#[allow(clippy::too_many_arguments)]
fn physics_cuadjtq<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    mode: Option<&Bound<'py, PyAny>>,
    linear_mixed: bool,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let parsed_mode = parse_cuadjtq_mode(mode)?;
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let use_f32 = all_f32(py, &[pressure, temperature, specific_humidity], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_cuadjtq_typed,
        (
            py,
            pressure,
            temperature,
            specific_humidity,
            parsed_mode,
            linear_mixed,
            tc,
            mc
        )
    )
}

/// Compute isobaric wet-bulb temperature `tw` consistent with OpenIFS `CUADJTQ`.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, specific_humidity, *, constants=None, moist_constants=None))]
fn physics_wet_bulb_temperature<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let use_f32 = all_f32(py, &[pressure, temperature, specific_humidity], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_wet_bulb_typed,
        (py, pressure, temperature, specific_humidity, tc, mc)
    )
}

/// Compute Lifting Condensation Level pressure and temperature `(p_lcl, t_lcl)`.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, specific_humidity, *, constants=None, moist_constants=None))]
fn physics_lcl<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let use_f32 = all_f32(py, &[pressure, temperature, specific_humidity], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_lcl_typed,
        (py, pressure, temperature, specific_humidity, tc, mc)
    )
}

/// Clip specific humidity to `[0, qsat(p, T)]` using OpenIFS CY49R1 `SATUR`.
#[pyfunction]
#[pyo3(signature = (pressure, temperature, specific_humidity, *, flag=None, constants=None, moist_constants=None))]
fn physics_qsupersatclip<'py>(
    py: Python<'py>,
    pressure: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    flag: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let parsed_flag = parse_satur_flag(flag)?;
    let tc = extract_constants(py, constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let use_f32 = all_f32(py, &[pressure, temperature, specific_humidity], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_qsupersatclip_typed,
        (
            py,
            pressure,
            temperature,
            specific_humidity,
            parsed_flag,
            tc,
            mc
        )
    )
}

/// Diagnose Monin-Obukhov scales and sea roughness from turbulent surface fluxes (`VUPDZ0`).
#[pyfunction]
#[pyo3(signature = (
    sshf, slhf, ewss, nsss, temperature, specific_humidity, pressure, height_m,
    *,
    flux_sign="ecmwf_downward",
    accum_seconds=1.0,
    pbl_height_m=None,
    include_wstar_gustiness=true,
    charnock=None,
    constants=None,
    surface_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_monin_obukhov_from_fluxes<'py>(
    py: Python<'py>,
    sshf: &Bound<'py, PyAny>,
    slhf: &Bound<'py, PyAny>,
    ewss: &Bound<'py, PyAny>,
    nsss: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    height_m: &Bound<'py, PyAny>,
    flux_sign: &str,
    accum_seconds: f64,
    pbl_height_m: Option<f64>,
    include_wstar_gustiness: bool,
    charnock: Option<f64>,
    constants: Option<&Bound<'py, PyAny>>,
    surface_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = MoninObukhovFluxConfig {
        flux_sign: parse_flux_sign(flux_sign)?,
        accum_seconds,
        pbl_height_m,
        include_wstar_gustiness,
        charnock,
    };
    let tc = extract_constants(py, constants)?;
    let sc = extract_surface_constants(py, surface_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            sshf,
            slhf,
            ewss,
            nsss,
            temperature,
            specific_humidity,
            pressure,
            height_m,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_mo_from_fluxes_typed,
        (
            py,
            sshf,
            slhf,
            ewss,
            nsss,
            temperature,
            specific_humidity,
            pressure,
            height_m,
            cfg,
            tc,
            sc
        )
    )
}

/// Diagnose Monin-Obukhov stability and surface exchange coefficients via OpenIFS `VEXCS`.
#[pyfunction]
#[pyo3(signature = (
    u, v, temperature, specific_humidity, pressure, geopotential,
    dry_static_energy, surface_dry_static_energy, surface_specific_humidity,
    z0m, z0h, z0q, buoyancy_flux,
    *,
    u_curr=None,
    v_curr=None,
    init_zdl=None,
    kitt=None,
    pbl_height_m=None,
    constants=None,
    surface_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_monin_obukhov_from_profile<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    temperature: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    dry_static_energy: &Bound<'py, PyAny>,
    surface_dry_static_energy: &Bound<'py, PyAny>,
    surface_specific_humidity: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    z0h: &Bound<'py, PyAny>,
    z0q: &Bound<'py, PyAny>,
    buoyancy_flux: &Bound<'py, PyAny>,
    u_curr: Option<&Bound<'py, PyAny>>,
    v_curr: Option<&Bound<'py, PyAny>>,
    init_zdl: Option<&Bound<'py, PyAny>>,
    kitt: Option<&Bound<'py, PyAny>>,
    pbl_height_m: Option<f64>,
    constants: Option<&Bound<'py, PyAny>>,
    surface_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = MoninObukhovProfileConfig {
        kitt: parse_kitt(kitt)?,
        pbl_height_m,
    };
    let tc = extract_constants(py, constants)?;
    let sc = extract_surface_constants(py, surface_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            u,
            v,
            temperature,
            specific_humidity,
            pressure,
            geopotential,
            dry_static_energy,
            surface_dry_static_energy,
            surface_specific_humidity,
            z0m,
            z0h,
            z0q,
            buoyancy_flux,
        ],
        &[u_curr, v_curr, init_zdl],
    );
    dispatch_f32_f64!(
        use_f32,
        run_mo_from_profile_typed,
        (
            py,
            u,
            v,
            temperature,
            specific_humidity,
            pressure,
            geopotential,
            dry_static_energy,
            surface_dry_static_energy,
            surface_specific_humidity,
            z0m,
            z0h,
            z0q,
            buoyancy_flux,
            u_curr,
            v_curr,
            init_zdl,
            cfg,
            tc,
            sc
        )
    )
}

/// Compute OpenIFS CY49R1 sea roughness lengths `(z0m, z0h, z0q)`.
#[pyfunction]
#[pyo3(signature = (u_star, *, charnock=None, sea_state_heat=false, charnock_hq=None, constants=None, surface_constants=None))]
fn physics_sea_roughness<'py>(
    py: Python<'py>,
    u_star: &Bound<'py, PyAny>,
    charnock: Option<f64>,
    sea_state_heat: bool,
    charnock_hq: Option<f64>,
    constants: Option<&Bound<'py, PyAny>>,
    surface_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let tc = extract_constants(py, constants)?;
    let sc = extract_surface_constants(py, surface_constants)?;
    let use_f32 = all_f32(py, &[u_star], &[]);
    dispatch_f32_f64!(
        use_f32,
        run_sea_roughness_typed,
        (py, u_star, charnock, sea_state_heat, charnock_hq, tc, sc)
    )
}

/// Compute OpenIFS CY49R1 screen-level 10 m winds and 2 m T/Td/q via `SPPCFL`.
#[pyfunction]
#[pyo3(signature = (
    u, v, specific_humidity, geopotential, surface_dry_static_energy,
    dry_static_energy, pressure, z0m, zdl_wind, z0ms, z0h, z0q, zdl,
    surface_specific_humidity,
    *,
    pblend=None,
    fblend=None,
    u_curr=None,
    v_curr=None,
    compute_wind=true,
    constants=None,
    surface_constants=None,
    moist_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_screen_level<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    specific_humidity: &Bound<'py, PyAny>,
    geopotential: &Bound<'py, PyAny>,
    surface_dry_static_energy: &Bound<'py, PyAny>,
    dry_static_energy: &Bound<'py, PyAny>,
    pressure: &Bound<'py, PyAny>,
    z0m: &Bound<'py, PyAny>,
    zdl_wind: &Bound<'py, PyAny>,
    z0ms: &Bound<'py, PyAny>,
    z0h: &Bound<'py, PyAny>,
    z0q: &Bound<'py, PyAny>,
    zdl: &Bound<'py, PyAny>,
    surface_specific_humidity: &Bound<'py, PyAny>,
    pblend: Option<&Bound<'py, PyAny>>,
    fblend: Option<&Bound<'py, PyAny>>,
    u_curr: Option<&Bound<'py, PyAny>>,
    v_curr: Option<&Bound<'py, PyAny>>,
    compute_wind: bool,
    constants: Option<&Bound<'py, PyAny>>,
    surface_constants: Option<&Bound<'py, PyAny>>,
    moist_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let sc = extract_surface_constants(py, surface_constants)?;
    let mc = extract_moist_constants(py, moist_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            u,
            v,
            specific_humidity,
            geopotential,
            surface_dry_static_energy,
            dry_static_energy,
            pressure,
            z0m,
            zdl_wind,
            z0ms,
            z0h,
            z0q,
            zdl,
            surface_specific_humidity,
        ],
        &[pblend, fblend, u_curr, v_curr],
    );
    dispatch_f32_f64!(
        use_f32,
        run_screen_level_typed,
        (
            py,
            u,
            v,
            specific_humidity,
            geopotential,
            surface_dry_static_energy,
            dry_static_energy,
            pressure,
            z0m,
            zdl_wind,
            z0ms,
            z0h,
            z0q,
            zdl,
            surface_specific_humidity,
            pblend,
            fblend,
            u_curr,
            v_curr,
            compute_wind,
            tc,
            sc,
            mc
        )
    )
}

/// Compute OpenIFS CY49R1 ocean cool-skin and warm-layer skin temperature via `VOSKIN`.
#[pyfunction]
#[pyo3(signature = (
    ssr, slr, sshf, slhf, ewss, nsss, u, v, t_skin_prev, sst,
    *,
    u_stokes=None,
    v_stokes=None,
    dt_seconds=900.0,
    cool_skin=true,
    warm_layer=true,
    langmuir=true,
    constants=None,
    surface_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_ocean_skin_temperature<'py>(
    py: Python<'py>,
    ssr: &Bound<'py, PyAny>,
    slr: &Bound<'py, PyAny>,
    sshf: &Bound<'py, PyAny>,
    slhf: &Bound<'py, PyAny>,
    ewss: &Bound<'py, PyAny>,
    nsss: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    t_skin_prev: &Bound<'py, PyAny>,
    sst: &Bound<'py, PyAny>,
    u_stokes: Option<&Bound<'py, PyAny>>,
    v_stokes: Option<&Bound<'py, PyAny>>,
    dt_seconds: f64,
    cool_skin: bool,
    warm_layer: bool,
    langmuir: bool,
    constants: Option<&Bound<'py, PyAny>>,
    surface_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = OceanSkinConfig {
        dt_seconds,
        cool_skin,
        warm_layer,
        langmuir,
    };
    let tc = extract_constants(py, constants)?;
    let sc = extract_surface_constants(py, surface_constants)?;
    let use_f32 = all_f32(
        py,
        &[ssr, slr, sshf, slhf, ewss, nsss, u, v, t_skin_prev, sst],
        &[u_stokes, v_stokes],
    );
    dispatch_f32_f64!(
        use_f32,
        run_ocean_skin_typed,
        (
            py,
            ssr,
            slr,
            sshf,
            slhf,
            ewss,
            nsss,
            u,
            v,
            t_skin_prev,
            sst,
            u_stokes,
            v_stokes,
            cfg,
            tc,
            sc
        )
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MoistThermoConstants>()?;
    m.add_class::<SurfaceLayerConstants>()?;
    m.add_function(wrap_pyfunction!(physics_capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(physics_satur, m)?)?;
    m.add_function(wrap_pyfunction!(physics_cuadjtq, m)?)?;
    m.add_function(wrap_pyfunction!(physics_wet_bulb_temperature, m)?)?;
    m.add_function(wrap_pyfunction!(physics_lcl, m)?)?;
    m.add_function(wrap_pyfunction!(physics_qsupersatclip, m)?)?;
    m.add_function(wrap_pyfunction!(physics_monin_obukhov_from_fluxes, m)?)?;
    m.add_function(wrap_pyfunction!(physics_monin_obukhov_from_profile, m)?)?;
    m.add_function(wrap_pyfunction!(physics_sea_roughness, m)?)?;
    m.add_function(wrap_pyfunction!(physics_screen_level, m)?)?;
    m.add_function(wrap_pyfunction!(physics_ocean_skin_temperature, m)?)?;
    physics_pbl::register_physics_pbl(m)?;
    physics_clouds_fog::register_physics_clouds_fog(m)?;
    physics_aerosol::register_physics_aerosol(m)?;
    physics_convection::register_physics_convection(m)?;
    physics_eddy_diffusivity::register(m)?;
    physics_gravity_wave::register_physics_gravity_wave(m)?;
    physics_rad_micro::register(m)?;
    physics_supersat::register(m)?;
    physics_land_surface::register(m)?;
    physics_aerosol_deposition::register(m)?;
    physics_cloud_optics_constants::register(m)?;
    physics_cloud_optics_mcica::register(m)?;
    physics_turbulence_edr::register(m)?;
    Ok(())
}
