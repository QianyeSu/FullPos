//! PyO3 zero-copy bindings for Pure-Rust OpenIFS weather diagnostic kernels
//! (`fullpos-vertical::weather`):
//! - `diagnose_freezing_level` (OpenIFS `FPZ0`)
//! - `diagnose_wind_gust` (OpenIFS `FPGUST` / `FG10`)
//! - `diagnose_precipitation_type` (OpenIFS `PTYPE` / WMO 4.201)
//! - `diagnose_cloud_base` (cloud base & BKN ceiling + LCL fallback)
//!
//! Performance & memory invariants:
//! - Zero-copy C-contiguous NumPy borrows across arbitrary `(n_outer, nlev, n_inner)` layouts.
//! - Native `float32` / `float64` execution without promoting full-grid `f32` buffers.
//! - Python GIL released (`crate::detach_scoped(...)`) across all Rayon-tiled kernels.
//! - Zero-copy NumPy output transfer (`ArrayD::from_shape_vec(...).into_pyarray(py)`).

use fullpos_vertical::ocean::{StridedLayout, SurfaceLayout};
use fullpos_vertical::weather::{
    diagnose_cloud_base_hybrid, diagnose_cloud_base_hybrid_with_constants,
    diagnose_cloud_base_pressure, diagnose_cloud_base_pressure_with_constants,
    diagnose_freezing_level_hybrid, diagnose_freezing_level_hybrid_with_constants,
    diagnose_freezing_level_pressure, diagnose_freezing_level_pressure_with_constants,
    diagnose_precipitation_type_hybrid_with_thresholds,
    diagnose_precipitation_type_pressure_with_thresholds,
    diagnose_wind_gust_with_config as rust_diagnose_wind_gust_with_config, FreezingCrossingMode,
    PtypeThresholds, SubfreezingMode, WindGustConfig,
};
use fullpos_vertical::ThermodynamicConstants;
use numpy::Element;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::ffi::{
    apply_f64_mapping_overrides, borrow_1d, borrow_nd_c, borrow_opt_nd_c, dispatch_f32_f64,
    into_pyarray_dyn, is_f32_ndarray, normalize_axis, Buf1D, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

#[inline(never)]
pub(crate) fn ptype_thresholds_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<PtypeThresholds> {
    let mut pt = PtypeThresholds::default();
    let _ = apply_f64_mapping_overrides(
        py,
        obj,
        "PtypeThresholds",
        &mut [
            ("t_melt", &mut pt.t_melt),
            ("pa_complete_melt", &mut pt.pa_complete_melt),
            ("t_warm_complete_offset", &mut pt.t_warm_complete_offset),
            ("na_refreeze_base", &mut pt.na_refreeze_base),
            ("na_refreeze_slope", &mut pt.na_refreeze_slope),
            ("pa_weak_nose_min", &mut pt.pa_weak_nose_min),
            ("pa_weak_nose_frzr", &mut pt.pa_weak_nose_frzr),
            ("na_weak_nose_pellets", &mut pt.na_weak_nose_pellets),
            ("t_sfc_rain_offset", &mut pt.t_sfc_rain_offset),
            ("t_sfc_sleet_offset", &mut pt.t_sfc_sleet_offset),
        ],
    )?;
    pt.validate().map_err(error_to_py)?;
    Ok(pt)
}

#[inline(never)]
pub(crate) fn wind_gust_config_from_opt(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
    mut cfg: WindGustConfig,
) -> PyResult<WindGustConfig> {
    let _ = apply_f64_mapping_overrides(
        py,
        obj,
        "WindGustConfig",
        &mut [
            ("c_ugn", &mut cfg.c_ugn),
            ("c_conv", &mut cfg.c_conv),
            ("pbl_height", &mut cfg.pbl_height),
            ("default_roughness", &mut cfg.default_roughness),
            ("conv_precip_threshold", &mut cfg.conv_precip_threshold),
            ("conv_precip_scale", &mut cfg.conv_precip_scale),
            ("von_karman", &mut cfg.von_karman),
            ("shear_low_pressure_pa", &mut cfg.shear_low_pressure_pa),
            ("shear_high_pressure_pa", &mut cfg.shear_high_pressure_pa),
            ("zeta_max", &mut cfg.zeta_max),
            ("thermal_zeta_max", &mut cfg.thermal_zeta_max),
            ("t_bar_min_k", &mut cfg.t_bar_min_k),
            ("wind_floor_ms", &mut cfg.wind_floor_ms),
            ("z0_min_m", &mut cfg.z0_min_m),
            ("z0_max_m", &mut cfg.z0_max_m),
            ("stab_ratio", &mut cfg.stab_ratio),
            ("ref_height_m", &mut cfg.ref_height_m),
            ("unstable_coeff", &mut cfg.unstable_coeff),
            ("unstable_exp", &mut cfg.unstable_exp),
            ("stable_coeff", &mut cfg.stable_coeff),
            ("stable_cap", &mut cfg.stable_cap),
        ],
    )?;
    cfg.validate().map_err(error_to_py)?;
    Ok(cfg)
}

#[inline]
fn prod(dims: &[usize]) -> usize {
    dims.iter().copied().product::<usize>()
}

struct VerticalAxes<'a> {
    leading: &'a [usize],
    nlev: usize,
    trailing: &'a [usize],
    n_outer: usize,
    n_inner: usize,
    out_shape: Vec<usize>,
}

impl<'a> VerticalAxes<'a> {
    fn from_shape(shape: &'a [usize], axis: isize) -> PyResult<Self> {
        let ax = normalize_axis(axis, shape.len(), "vertical diagnostic")?;
        let leading = &shape[..ax];
        let nlev = shape[ax];
        let trailing = &shape[ax + 1..];
        let mut out_shape = Vec::with_capacity(shape.len() - 1);
        out_shape.extend_from_slice(leading);
        out_shape.extend_from_slice(trailing);
        Ok(Self {
            leading,
            nlev,
            trailing,
            n_outer: prod(leading),
            n_inner: prod(trailing),
            out_shape,
        })
    }

    fn strided<'b, T: Element + Copy>(
        &self,
        buf: &'b BufND<'_, T>,
        name: &str,
    ) -> PyResult<StridedLayout<'b, T>> {
        classify_strided(buf, self.leading, self.nlev, self.trailing, name)
    }

    fn surface<'b, T: Element + Copy>(
        &self,
        buf: &'b BufND<'_, T>,
        name: &str,
    ) -> PyResult<SurfaceLayout<'b, T>> {
        classify_surface(buf, self.leading, self.trailing, name)
    }

    fn opt_strided<'b, T: Element + Copy>(
        &self,
        buf: &'b Option<BufND<'_, T>>,
        name: &str,
    ) -> PyResult<Option<StridedLayout<'b, T>>> {
        buf.as_ref().map(|b| self.strided(b, name)).transpose()
    }

    fn opt_surface<'b, T: Element + Copy>(
        &self,
        buf: &'b Option<BufND<'_, T>>,
        name: &str,
    ) -> PyResult<Option<SurfaceLayout<'b, T>>> {
        buf.as_ref().map(|b| self.surface(b, name)).transpose()
    }
}

struct HybridInputs<'py, T: Element> {
    ak: Buf1D<'py, f64>,
    bk: Buf1D<'py, f64>,
    sp: BufND<'py, T>,
}

fn borrow_hybrid_inputs<'py, T: FfiFloat>(
    py: Python<'py>,
    ak_obj: &Bound<'py, PyAny>,
    bk_obj: &Bound<'py, PyAny>,
    sp_obj: &Bound<'py, PyAny>,
) -> PyResult<HybridInputs<'py, T>> {
    Ok(HybridInputs {
        ak: borrow_1d::<f64>(py, ak_obj, "ak", "float64")?,
        bk: borrow_1d::<f64>(py, bk_obj, "bk", "float64")?,
        sp: borrow_nd_c::<T>(py, sp_obj, "array", T::DTYPE_NAME)?,
    })
}

fn borrow_opt_matching<'py, T: FfiFloat>(
    py: Python<'py>,
    arg: Option<&Bound<'py, PyAny>>,
    shape: &[usize],
    name: &str,
) -> PyResult<Option<BufND<'py, T>>> {
    let Some(b) = borrow_opt_nd_c::<T>(py, arg, "array", T::DTYPE_NAME)? else {
        return Ok(None);
    };
    if b.shape() != shape {
        return Err(PyValueError::new_err(format!(
            "{name} shape {:?} must match u10 shape {shape:?}",
            b.shape()
        )));
    }
    Ok(Some(b))
}

fn classify_strided<'a, T: Element + Copy>(
    buf: &'a BufND<'_, T>,
    leading: &[usize],
    nlev_expected: usize,
    trailing: &[usize],
    name: &str,
) -> PyResult<StridedLayout<'a, T>> {
    let shape = buf.shape();
    let slice = buf.as_slice();
    if shape.len() == 1 && shape[0] == nlev_expected && !(leading.is_empty() && trailing.is_empty())
    {
        return Ok(StridedLayout::Uniform1D(slice));
    }
    if shape.len() == leading.len() + 1 + trailing.len()
        && &shape[..leading.len()] == leading
        && shape[leading.len()] == nlev_expected
        && &shape[leading.len() + 1..] == trailing
    {
        return Ok(StridedLayout::Full3D(slice));
    }
    if !trailing.is_empty()
        && shape.len() == 1 + trailing.len()
        && shape[0] == nlev_expected
        && &shape[1..] == trailing
    {
        return Ok(StridedLayout::Spatial2D(slice));
    }
    Err(PyValueError::new_err(format!(
        "{name} shape {shape:?} is incompatible with leading={leading:?}, nlev={nlev_expected}, trailing={trailing:?}"
    )))
}

fn classify_surface<'a, T: Element + Copy>(
    buf: &'a BufND<'_, T>,
    leading: &[usize],
    trailing: &[usize],
    name: &str,
) -> PyResult<SurfaceLayout<'a, T>> {
    let shape = buf.shape();
    let slice = buf.as_slice();
    if shape.len() == leading.len() + trailing.len()
        && &shape[..leading.len()] == leading
        && &shape[leading.len()..] == trailing
    {
        return Ok(SurfaceLayout::Full2D(slice));
    }
    if !trailing.is_empty() && shape == trailing {
        return Ok(SurfaceLayout::Spatial1D(slice));
    }
    if leading.is_empty() && trailing.is_empty() && slice.len() == 1 {
        return Ok(SurfaceLayout::Full2D(slice));
    }
    Err(PyValueError::new_err(format!(
        "{name} shape {shape:?} is incompatible with horizontal shape leading={leading:?}, trailing={trailing:?}"
    )))
}

fn parse_crossing_mode(mode: &str) -> PyResult<FreezingCrossingMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "highest" | "top" => Ok(FreezingCrossingMode::Highest),
        "lowest" | "bottom" => Ok(FreezingCrossingMode::Lowest),
        "surface_zero" | "surface" => Ok(FreezingCrossingMode::SurfaceZero),
        other => Err(PyValueError::new_err(format!(
            "unknown crossing_mode {other:?}; expected 'highest', 'lowest', or 'surface_zero'"
        ))),
    }
}

fn parse_subfreezing_mode(mode: &str) -> PyResult<SubfreezingMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "nan" => Ok(SubfreezingMode::Nan),
        "surface" | "zero" => Ok(SubfreezingMode::Surface),
        other => Err(PyValueError::new_err(format!(
            "unknown subfreezing_mode {other:?}; expected 'nan' or 'surface'"
        ))),
    }
}

// ============================================================================
// PyO3 Entry Points
// ============================================================================

/// Diagnose OpenIFS `FPZ0` 0°C isotherm height (`m`), height AGL (`m`), and pressure (`Pa`).
#[pyfunction]
#[pyo3(signature = (
    temperature,
    *,
    pressure=None,
    geopotential_height=None,
    specific_humidity=None,
    ak=None,
    bk=None,
    surface_pressure=None,
    z_sfc=None,
    axis=-1,
    target_temp=273.15,
    crossing_mode="highest",
    subfreezing_mode="nan",
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_freezing_level<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    geopotential_height: Option<&Bound<'py, PyAny>>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    surface_pressure: Option<&Bound<'py, PyAny>>,
    z_sfc: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] target_temp: f64,
    crossing_mode: &str,
    subfreezing_mode: &str,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let tc_opt = extract_constants(py, constants)?;
    let c_mode = parse_crossing_mode(crossing_mode)?;
    let s_mode = parse_subfreezing_mode(subfreezing_mode)?;
    let use_f32 = [
        Some(temperature),
        pressure,
        geopotential_height,
        specific_humidity,
        surface_pressure,
        z_sfc,
    ]
    .into_iter()
    .flatten()
    .all(|o| is_f32_ndarray(py, o));

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: FfiFloat>(
        py: Python<'py>,
        temperature: &Bound<'py, PyAny>,
        pressure: Option<&Bound<'py, PyAny>>,
        geopotential_height: Option<&Bound<'py, PyAny>>,
        specific_humidity: Option<&Bound<'py, PyAny>>,
        ak: Option<&Bound<'py, PyAny>>,
        bk: Option<&Bound<'py, PyAny>>,
        surface_pressure: Option<&Bound<'py, PyAny>>,
        z_sfc: Option<&Bound<'py, PyAny>>,
        axis: isize,
        target_temp: f64,
        c_mode: FreezingCrossingMode,
        s_mode: SubfreezingMode,
        tc_opt: Option<ThermodynamicConstants>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let t_buf = borrow_nd_c::<T>(py, temperature, "array", T::DTYPE_NAME)?;
        let axes = VerticalAxes::from_shape(t_buf.shape(), axis)?;

        let q_buf = borrow_opt_nd_c::<T>(py, specific_humidity, "array", T::DTYPE_NAME)?;
        let q_layout = axes.opt_strided(&q_buf, "specific_humidity")?;
        let zs_buf = borrow_opt_nd_c::<T>(py, z_sfc, "array", T::DTYPE_NAME)?;
        let zs_layout = axes.opt_surface(&zs_buf, "z_sfc")?;
        let t_layout = StridedLayout::Full3D(t_buf.as_slice());

        let res = if let (Some(ak_obj), Some(bk_obj), Some(sp_obj)) = (ak, bk, surface_pressure) {
            let hyb = borrow_hybrid_inputs::<T>(py, ak_obj, bk_obj, sp_obj)?;
            let sp_layout = axes.surface(&hyb.sp, "surface_pressure")?;
            let (ak_s, bk_s) = (hyb.ak.as_slice(), hyb.bk.as_slice());
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => diagnose_freezing_level_hybrid_with_constants(
                    t_layout,
                    q_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    zs_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    target_temp,
                    c_mode,
                    s_mode,
                    tc,
                ),
                None => diagnose_freezing_level_hybrid(
                    t_layout,
                    q_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    zs_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    target_temp,
                    c_mode,
                    s_mode,
                ),
            })
            .map_err(error_to_py)?
        } else if let Some(p_obj) = pressure {
            let p_b = borrow_nd_c::<T>(py, p_obj, "array", T::DTYPE_NAME)?;
            let p_layout = axes.strided(&p_b, "pressure")?;
            let gh_b = borrow_opt_nd_c::<T>(py, geopotential_height, "array", T::DTYPE_NAME)?;
            let gh_layout = axes.opt_strided(&gh_b, "geopotential_height")?;
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => diagnose_freezing_level_pressure_with_constants(
                    t_layout,
                    p_layout,
                    gh_layout,
                    q_layout,
                    zs_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    target_temp,
                    c_mode,
                    s_mode,
                    tc,
                ),
                None => diagnose_freezing_level_pressure(
                    t_layout,
                    p_layout,
                    gh_layout,
                    q_layout,
                    zs_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    target_temp,
                    c_mode,
                    s_mode,
                ),
            })
            .map_err(error_to_py)?
        } else {
            return Err(PyValueError::new_err(
                "diagnose_freezing_level requires either (ak, bk, surface_pressure) or pressure",
            ));
        };

        Ok((
            into_pyarray_dyn(py, res.height, &axes.out_shape)?,
            into_pyarray_dyn(py, res.height_above_orography, &axes.out_shape)?,
            into_pyarray_dyn(py, res.pressure, &axes.out_shape)?,
        ))
    }

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            temperature,
            pressure,
            geopotential_height,
            specific_humidity,
            ak,
            bk,
            surface_pressure,
            z_sfc,
            axis,
            target_temp,
            c_mode,
            s_mode,
            tc_opt,
        )
    )
}

/// Diagnose 10 m wind gust [m s-1] (`FPGUST` / `FG10`).
#[pyfunction]
#[pyo3(signature = (
    u10,
    v10=None,
    *,
    u_star=None,
    roughness_length=None,
    obukhov_length=None,
    t2m=None,
    t_skin=None,
    u850=None,
    v850=None,
    u950=None,
    v950=None,
    convective_precip=None,
    c_ugn=7.71,
    c_conv=0.3,
    pbl_height=1000.0,
    default_roughness=0.03,
    conv_precip_threshold=0.0,
    conv_precip_scale=0.0,
    constants=None,
    von_karman=0.4,
    config=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_wind_gust<'py>(
    py: Python<'py>,
    u10: &Bound<'py, PyAny>,
    v10: Option<&Bound<'py, PyAny>>,
    u_star: Option<&Bound<'py, PyAny>>,
    roughness_length: Option<&Bound<'py, PyAny>>,
    obukhov_length: Option<&Bound<'py, PyAny>>,
    t2m: Option<&Bound<'py, PyAny>>,
    t_skin: Option<&Bound<'py, PyAny>>,
    u850: Option<&Bound<'py, PyAny>>,
    v850: Option<&Bound<'py, PyAny>>,
    u950: Option<&Bound<'py, PyAny>>,
    v950: Option<&Bound<'py, PyAny>>,
    convective_precip: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] c_ugn: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] c_conv: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pbl_height: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] default_roughness: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] conv_precip_threshold: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] conv_precip_scale: f64,
    constants: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] von_karman: f64,
    config: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let base_cfg = WindGustConfig {
        c_ugn,
        c_conv,
        pbl_height,
        default_roughness,
        conv_precip_threshold,
        conv_precip_scale,
        von_karman,
        ..WindGustConfig::default()
    };
    let gust_cfg = wind_gust_config_from_opt(py, config, base_cfg)?;
    let tc_opt = extract_constants(py, constants)?;
    let use_f32 = [
        Some(u10),
        v10,
        u_star,
        roughness_length,
        obukhov_length,
        t2m,
        t_skin,
        u850,
        v850,
        u950,
        v950,
        convective_precip,
    ]
    .into_iter()
    .flatten()
    .all(|o| is_f32_ndarray(py, o));

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: FfiFloat>(
        py: Python<'py>,
        u10: &Bound<'py, PyAny>,
        v10: Option<&Bound<'py, PyAny>>,
        u_star: Option<&Bound<'py, PyAny>>,
        roughness_length: Option<&Bound<'py, PyAny>>,
        obukhov_length: Option<&Bound<'py, PyAny>>,
        t2m: Option<&Bound<'py, PyAny>>,
        t_skin: Option<&Bound<'py, PyAny>>,
        u850: Option<&Bound<'py, PyAny>>,
        v850: Option<&Bound<'py, PyAny>>,
        u950: Option<&Bound<'py, PyAny>>,
        v950: Option<&Bound<'py, PyAny>>,
        convective_precip: Option<&Bound<'py, PyAny>>,
        gust_cfg: WindGustConfig,
        tc_opt: Option<ThermodynamicConstants>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let u_b = borrow_nd_c::<T>(py, u10, "array", T::DTYPE_NAME)?;
        let shape = u_b.shape().to_vec();
        let opt_bufs: [Option<BufND<'py, T>>; 11] = [
            (v10, "v10"),
            (u_star, "u_star"),
            (roughness_length, "roughness_length"),
            (obukhov_length, "obukhov_length"),
            (t2m, "t2m"),
            (t_skin, "t_skin"),
            (u850, "u850"),
            (v850, "v850"),
            (u950, "u950"),
            (v950, "v950"),
            (convective_precip, "convective_precip"),
        ]
        .into_iter()
        .map(|(arg, name)| borrow_opt_matching(py, arg, &shape, name))
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .unwrap_or_else(|_| unreachable!());

        let u_s = u_b.as_slice();
        let [v10_s, ust_s, z0_s, ob_s, t2_s, ts_s, u8_s, v8_s, u9_s, v9_s, cp_s] =
            opt_bufs.each_ref().map(|b| b.as_ref().map(BufND::as_slice));

        let out = detach_scoped(py, || {
            rust_diagnose_wind_gust_with_config(
                u_s,
                v10_s,
                ust_s,
                z0_s,
                ob_s,
                t2_s,
                ts_s,
                u8_s,
                v8_s,
                u9_s,
                v9_s,
                cp_s,
                &gust_cfg,
                tc_opt.as_ref(),
            )
        })
        .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &shape)
    }

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            u10,
            v10,
            u_star,
            roughness_length,
            obukhov_length,
            t2m,
            t_skin,
            u850,
            v850,
            u950,
            v950,
            convective_precip,
            gust_cfg,
            tc_opt,
        )
    )
}

/// Diagnose OpenIFS `PTYPE` (WMO code-table 4.201) precipitation type (`int32`).
#[pyfunction]
#[pyo3(signature = (
    temperature,
    *,
    pressure=None,
    specific_humidity=None,
    ak=None,
    bk=None,
    surface_pressure=None,
    t_sfc=None,
    precip=None,
    axis=-1,
    use_wet_bulb=true,
    precip_threshold=0.0,
    constants=None,
    thresholds=None
))]
#[allow(clippy::too_many_arguments)]
fn diagnose_precipitation_type<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    surface_pressure: Option<&Bound<'py, PyAny>>,
    t_sfc: Option<&Bound<'py, PyAny>>,
    precip: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
    use_wet_bulb: bool,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] precip_threshold: f64,
    constants: Option<&Bound<'py, PyAny>>,
    thresholds: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let ptype_thresholds = ptype_thresholds_from_opt(py, thresholds)?;
    let use_f32 = [
        Some(temperature),
        pressure,
        specific_humidity,
        surface_pressure,
        t_sfc,
        precip,
    ]
    .into_iter()
    .flatten()
    .all(|o| is_f32_ndarray(py, o));

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: FfiFloat>(
        py: Python<'py>,
        temperature: &Bound<'py, PyAny>,
        pressure: Option<&Bound<'py, PyAny>>,
        specific_humidity: Option<&Bound<'py, PyAny>>,
        ak: Option<&Bound<'py, PyAny>>,
        bk: Option<&Bound<'py, PyAny>>,
        surface_pressure: Option<&Bound<'py, PyAny>>,
        t_sfc: Option<&Bound<'py, PyAny>>,
        precip: Option<&Bound<'py, PyAny>>,
        axis: isize,
        use_wet_bulb: bool,
        precip_threshold: f64,
        tc_opt: Option<ThermodynamicConstants>,
        thresholds: &PtypeThresholds,
    ) -> PyResult<Bound<'py, PyAny>> {
        let t_buf = borrow_nd_c::<T>(py, temperature, "array", T::DTYPE_NAME)?;
        let axes = VerticalAxes::from_shape(t_buf.shape(), axis)?;

        let q_buf = borrow_opt_nd_c::<T>(py, specific_humidity, "array", T::DTYPE_NAME)?;
        let q_layout = axes.opt_strided(&q_buf, "specific_humidity")?;
        let ts_buf = borrow_opt_nd_c::<T>(py, t_sfc, "array", T::DTYPE_NAME)?;
        let ts_layout = axes.opt_surface(&ts_buf, "t_sfc")?;
        let pr_buf = borrow_opt_nd_c::<T>(py, precip, "array", T::DTYPE_NAME)?;
        let pr_layout = axes.opt_surface(&pr_buf, "precip")?;
        let t_layout = StridedLayout::Full3D(t_buf.as_slice());

        let out = if let (Some(ak_obj), Some(bk_obj), Some(sp_obj)) = (ak, bk, surface_pressure) {
            let hyb = borrow_hybrid_inputs::<T>(py, ak_obj, bk_obj, sp_obj)?;
            let sp_layout = axes.surface(&hyb.sp, "surface_pressure")?;
            let (ak_s, bk_s) = (hyb.ak.as_slice(), hyb.bk.as_slice());
            detach_scoped(py, || {
                diagnose_precipitation_type_hybrid_with_thresholds(
                    t_layout,
                    q_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    ts_layout,
                    pr_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    use_wet_bulb,
                    precip_threshold,
                    tc_opt.as_ref(),
                    thresholds,
                )
            })
            .map_err(error_to_py)?
        } else if let Some(p_obj) = pressure {
            let p_b = borrow_nd_c::<T>(py, p_obj, "array", T::DTYPE_NAME)?;
            let p_layout = axes.strided(&p_b, "pressure")?;
            detach_scoped(py, || {
                diagnose_precipitation_type_pressure_with_thresholds(
                    t_layout,
                    p_layout,
                    q_layout,
                    ts_layout,
                    pr_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    use_wet_bulb,
                    precip_threshold,
                    tc_opt.as_ref(),
                    thresholds,
                )
            })
            .map_err(error_to_py)?
        } else {
            return Err(PyValueError::new_err(
                "diagnose_precipitation_type requires either (ak, bk, surface_pressure) or pressure",
            ));
        };

        into_pyarray_dyn(py, out, &axes.out_shape)
    }

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            temperature,
            pressure,
            specific_humidity,
            ak,
            bk,
            surface_pressure,
            t_sfc,
            precip,
            axis,
            use_wet_bulb,
            precip_threshold,
            tc_opt,
            &ptype_thresholds,
        )
    )
}

/// Diagnose cloud base and BKN ceiling height [m] (and pressure [Pa] when available).
#[pyfunction]
#[pyo3(signature = (
    cloud_cover,
    *,
    pressure=None,
    height=None,
    temperature=None,
    specific_humidity=None,
    ak=None,
    bk=None,
    surface_pressure=None,
    z_sfc=None,
    axis=-1,
    base_threshold=0.01,
    ceiling_threshold=0.5,
    lcl_fallback=false,
    interpolate=false,
    constants=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn diagnose_cloud_base<'py>(
    py: Python<'py>,
    cloud_cover: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    height: Option<&Bound<'py, PyAny>>,
    temperature: Option<&Bound<'py, PyAny>>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    surface_pressure: Option<&Bound<'py, PyAny>>,
    z_sfc: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] base_threshold: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
)> {
    let tc_opt = extract_constants(py, constants)?;
    let use_f32 = [
        Some(cloud_cover),
        pressure,
        height,
        temperature,
        specific_humidity,
        surface_pressure,
        z_sfc,
    ]
    .into_iter()
    .flatten()
    .all(|o| is_f32_ndarray(py, o));
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_typed<'py, T: FfiFloat>(
        py: Python<'py>,
        cloud_cover: &Bound<'py, PyAny>,
        pressure: Option<&Bound<'py, PyAny>>,
        height: Option<&Bound<'py, PyAny>>,
        temperature: Option<&Bound<'py, PyAny>>,
        specific_humidity: Option<&Bound<'py, PyAny>>,
        ak: Option<&Bound<'py, PyAny>>,
        bk: Option<&Bound<'py, PyAny>>,
        surface_pressure: Option<&Bound<'py, PyAny>>,
        z_sfc: Option<&Bound<'py, PyAny>>,
        axis: isize,
        base_threshold: f64,
        ceiling_threshold: f64,
        lcl_fallback: bool,
        interpolate: bool,
        tc_opt: Option<ThermodynamicConstants>,
    ) -> PyResult<(
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Option<Bound<'py, PyAny>>,
        Option<Bound<'py, PyAny>>,
    )> {
        let cc_buf = borrow_nd_c::<T>(py, cloud_cover, "array", T::DTYPE_NAME)?;
        let axes = VerticalAxes::from_shape(cc_buf.shape(), axis)?;

        let t_buf = borrow_opt_nd_c::<T>(py, temperature, "array", T::DTYPE_NAME)?;
        let t_layout = axes.opt_strided(&t_buf, "temperature")?;
        let q_buf = borrow_opt_nd_c::<T>(py, specific_humidity, "array", T::DTYPE_NAME)?;
        let q_layout = axes.opt_strided(&q_buf, "specific_humidity")?;
        let zs_buf = borrow_opt_nd_c::<T>(py, z_sfc, "array", T::DTYPE_NAME)?;
        let zs_layout = axes.opt_surface(&zs_buf, "z_sfc")?;
        let cc_layout = StridedLayout::Full3D(cc_buf.as_slice());

        let res = if let (Some(ak_obj), Some(bk_obj), Some(sp_obj)) = (ak, bk, surface_pressure) {
            let hyb = borrow_hybrid_inputs::<T>(py, ak_obj, bk_obj, sp_obj)?;
            let sp_layout = axes.surface(&hyb.sp, "surface_pressure")?;
            let (ak_s, bk_s) = (hyb.ak.as_slice(), hyb.bk.as_slice());
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => diagnose_cloud_base_hybrid_with_constants(
                    cc_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    t_layout,
                    q_layout,
                    zs_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    base_threshold,
                    ceiling_threshold,
                    lcl_fallback,
                    interpolate,
                    tc,
                ),
                None => diagnose_cloud_base_hybrid(
                    cc_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    t_layout,
                    q_layout,
                    zs_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    base_threshold,
                    ceiling_threshold,
                    lcl_fallback,
                    interpolate,
                ),
            })
            .map_err(error_to_py)?
        } else {
            let p_b = borrow_opt_nd_c::<T>(py, pressure, "array", T::DTYPE_NAME)?;
            let p_layout = axes.opt_strided(&p_b, "pressure")?;
            let h_b = borrow_opt_nd_c::<T>(py, height, "array", T::DTYPE_NAME)?;
            let h_layout = axes.opt_strided(&h_b, "height")?;
            detach_scoped(py, || match tc_opt.as_ref() {
                Some(tc) => diagnose_cloud_base_pressure_with_constants(
                    cc_layout,
                    p_layout,
                    h_layout,
                    t_layout,
                    q_layout,
                    zs_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    base_threshold,
                    ceiling_threshold,
                    lcl_fallback,
                    interpolate,
                    tc,
                ),
                None => diagnose_cloud_base_pressure(
                    cc_layout,
                    p_layout,
                    h_layout,
                    t_layout,
                    q_layout,
                    zs_layout,
                    axes.n_outer,
                    axes.nlev,
                    axes.n_inner,
                    base_threshold,
                    ceiling_threshold,
                    lcl_fallback,
                    interpolate,
                ),
            })
            .map_err(error_to_py)?
        };

        let pb_py = res
            .cloud_base_pressure
            .map(|v| into_pyarray_dyn(py, v, &axes.out_shape))
            .transpose()?;
        let pc_py = res
            .ceiling_pressure
            .map(|v| into_pyarray_dyn(py, v, &axes.out_shape))
            .transpose()?;
        Ok((
            into_pyarray_dyn(py, res.cloud_base, &axes.out_shape)?,
            into_pyarray_dyn(py, res.ceiling, &axes.out_shape)?,
            into_pyarray_dyn(py, res.cloud_base_above_orography, &axes.out_shape)?,
            into_pyarray_dyn(py, res.ceiling_above_orography, &axes.out_shape)?,
            pb_py,
            pc_py,
        ))
    }

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            cloud_cover,
            pressure,
            height,
            temperature,
            specific_humidity,
            ak,
            bk,
            surface_pressure,
            z_sfc,
            axis,
            base_threshold,
            ceiling_threshold,
            lcl_fallback,
            interpolate,
            tc_opt,
        )
    )
}

/// Register OpenIFS weather diagnostic bindings into `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(diagnose_freezing_level, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_wind_gust, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_precipitation_type, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_cloud_base, m)?)?;
    Ok(())
}
