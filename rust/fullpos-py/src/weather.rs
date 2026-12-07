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
//! - Python GIL released (`py.detach(...)`) across all Rayon-tiled kernels.
//! - Zero-copy NumPy output transfer (`ArrayD::from_shape_vec(...).into_pyarray(py)`).

use fullpos_core::FullposFloat;
use fullpos_vertical::ocean::{StridedLayout, SurfaceLayout};
use fullpos_vertical::weather::{
    diagnose_cloud_base_hybrid, diagnose_cloud_base_hybrid_with_constants,
    diagnose_cloud_base_pressure, diagnose_cloud_base_pressure_with_constants,
    diagnose_freezing_level_hybrid, diagnose_freezing_level_hybrid_with_constants,
    diagnose_freezing_level_pressure, diagnose_freezing_level_pressure_with_constants,
    diagnose_precipitation_type_hybrid, diagnose_precipitation_type_hybrid_with_constants,
    diagnose_precipitation_type_pressure, diagnose_precipitation_type_pressure_with_constants,
    diagnose_wind_gust as rust_diagnose_wind_gust,
    diagnose_wind_gust_with_constants as rust_diagnose_wind_gust_with_constants,
    FreezingCrossingMode, SubfreezingMode,
};
use fullpos_vertical::ThermodynamicConstants;
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{Element, IntoPyArray, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::error_to_py;

enum Borrowed1D<'py, T: Element> {
    ZeroCopy(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<T: Element + Copy> Borrowed1D<'_, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy(arr) => arr
                .as_slice()
                .expect("ZeroCopy 1D borrow verified C-contiguous"),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

enum BorrowedNdC<'py, T: Element> {
    ZeroCopy {
        arr: PyReadonlyArrayDyn<'py, T>,
        shape: Vec<usize>,
    },
    Owned {
        data: Vec<T>,
        shape: Vec<usize>,
    },
}

impl<T: Element + Copy> BorrowedNdC<'_, T> {
    #[inline]
    fn shape(&self) -> &[usize] {
        match self {
            Self::ZeroCopy { shape, .. } | Self::Owned { shape, .. } => shape.as_slice(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::ZeroCopy { arr, .. } => arr
                .as_slice()
                .expect("ZeroCopy ND borrow verified C-contiguous"),
            Self::Owned { data, .. } => data.as_slice(),
        }
    }
}

#[inline]
fn is_f32_array(obj: &Bound<'_, PyAny>) -> bool {
    obj.extract::<PyReadonlyArrayDyn<'_, f32>>().is_ok()
}

fn borrow_1d_f64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Borrowed1D<'py, f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed1D::ZeroCopy(arr));
        }
        return Ok(Borrowed1D::Owned(arr.as_array().iter().copied().collect()));
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, "float64"))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D array, got {ndim}D"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray1<'py, f64>>()?;
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(Borrowed1D::ZeroCopy(arr))
    } else {
        Ok(Borrowed1D::Owned(arr.as_array().iter().copied().collect()))
    }
}

fn borrow_nd_c<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
) -> PyResult<BorrowedNdC<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'py, T>>() {
        let shape = arr.shape().to_vec();
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(BorrowedNdC::ZeroCopy { arr, shape });
        }
        return Ok(BorrowedNdC::Owned {
            data: arr.as_array().iter().copied().collect(),
            shape,
        });
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let arr = coerced.extract::<PyReadonlyArrayDyn<'py, T>>()?;
    let shape = arr.shape().to_vec();
    if arr.is_c_contiguous() && arr.as_slice().is_ok() {
        Ok(BorrowedNdC::ZeroCopy { arr, shape })
    } else {
        Ok(BorrowedNdC::Owned {
            data: arr.as_array().iter().copied().collect(),
            shape,
        })
    }
}

fn into_pyarray_dyn<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|err| PyValueError::new_err(format!("output shape {shape:?} error: {err}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

fn normalize_axis(axis: isize, ndim: usize) -> PyResult<usize> {
    if ndim == 0 {
        return Err(PyValueError::new_err(
            "vertical diagnostic requires at least a 1D array",
        ));
    }
    let nd = ndim as isize;
    let resolved = if axis < 0 { axis + nd } else { axis };
    if resolved < 0 || resolved >= nd {
        return Err(PyValueError::new_err(format!(
            "axis {axis} is out of bounds for array of dimension {ndim}"
        )));
    }
    Ok(resolved as usize)
}

#[inline]
fn prod(dims: &[usize]) -> usize {
    dims.iter().copied().product::<usize>()
}

fn classify_strided<'a, T: Element + Copy>(
    buf: &'a BorrowedNdC<'_, T>,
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
    buf: &'a BorrowedNdC<'_, T>,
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
    axis: isize,
    target_temp: f64,
    crossing_mode: &str,
    subfreezing_mode: &str,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let tc_opt = extract_constants(py, constants)?;
    let c_mode = parse_crossing_mode(crossing_mode)?;
    let s_mode = parse_subfreezing_mode(subfreezing_mode)?;
    let use_f32 = is_f32_array(temperature);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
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
        dtype_name: &str,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let t_buf = borrow_nd_c::<T>(py, temperature, dtype_name)?;
        let t_shape = t_buf.shape();
        let ax = normalize_axis(axis, t_shape.len())?;
        let leading = &t_shape[..ax];
        let nlev = t_shape[ax];
        let trailing = &t_shape[ax + 1..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let mut out_shape = Vec::with_capacity(t_shape.len() - 1);
        out_shape.extend_from_slice(leading);
        out_shape.extend_from_slice(trailing);

        let q_buf = specific_humidity
            .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
            .transpose()?;
        let q_layout = q_buf
            .as_ref()
            .map(|b| classify_strided(b, leading, nlev, trailing, "specific_humidity"))
            .transpose()?;
        let zs_buf = z_sfc
            .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
            .transpose()?;
        let zs_layout = zs_buf
            .as_ref()
            .map(|b| classify_surface(b, leading, trailing, "z_sfc"))
            .transpose()?;

        let t_layout = StridedLayout::Full3D(t_buf.as_slice());

        let res = if let (Some(ak_obj), Some(bk_obj), Some(sp_obj)) = (ak, bk, surface_pressure) {
            let ak_b = borrow_1d_f64(py, ak_obj, "ak")?;
            let bk_b = borrow_1d_f64(py, bk_obj, "bk")?;
            let sp_b = borrow_nd_c::<T>(py, sp_obj, dtype_name)?;
            let sp_layout = classify_surface(&sp_b, leading, trailing, "surface_pressure")?;
            let ak_s = ak_b.as_slice();
            let bk_s = bk_b.as_slice();
            py.detach(|| match tc_opt.as_ref() {
                Some(tc) => diagnose_freezing_level_hybrid_with_constants(
                    t_layout,
                    q_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    zs_layout,
                    n_outer,
                    nlev,
                    n_inner,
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
                    n_outer,
                    nlev,
                    n_inner,
                    target_temp,
                    c_mode,
                    s_mode,
                ),
            })
            .map_err(error_to_py)?
        } else if let Some(p_obj) = pressure {
            let p_b = borrow_nd_c::<T>(py, p_obj, dtype_name)?;
            let p_layout = classify_strided(&p_b, leading, nlev, trailing, "pressure")?;
            let gh_b = geopotential_height
                .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
                .transpose()?;
            let gh_layout = gh_b
                .as_ref()
                .map(|b| classify_strided(b, leading, nlev, trailing, "geopotential_height"))
                .transpose()?;
            py.detach(|| match tc_opt.as_ref() {
                Some(tc) => diagnose_freezing_level_pressure_with_constants(
                    t_layout,
                    p_layout,
                    gh_layout,
                    q_layout,
                    zs_layout,
                    n_outer,
                    nlev,
                    n_inner,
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
                    n_outer,
                    nlev,
                    n_inner,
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
            into_pyarray_dyn(py, res.height, &out_shape)?,
            into_pyarray_dyn(py, res.height_above_orography, &out_shape)?,
            into_pyarray_dyn(py, res.pressure, &out_shape)?,
        ))
    }

    if use_f32 {
        run_typed::<f32>(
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
            "float32",
        )
    } else {
        run_typed::<f64>(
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
            "float64",
        )
    }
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
    c_conv=0.6,
    pbl_height=1000.0,
    default_roughness=0.03,
    conv_precip_threshold=0.0,
    conv_precip_scale=0.0,
    constants=None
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
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let use_f32 = is_f32_array(u10);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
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
        c_ugn: f64,
        c_conv: f64,
        pbl_height: f64,
        default_roughness: f64,
        conv_precip_threshold: f64,
        conv_precip_scale: f64,
        tc_opt: Option<ThermodynamicConstants>,
        dtype_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let u_b = borrow_nd_c::<T>(py, u10, dtype_name)?;
        let shape = u_b.shape().to_vec();
        let opt = |arg: Option<&Bound<'py, PyAny>>,
                   name: &str|
         -> PyResult<Option<BorrowedNdC<'py, T>>> {
            let Some(o) = arg else {
                return Ok(None);
            };
            let b = borrow_nd_c::<T>(py, o, dtype_name)?;
            if b.shape() != shape.as_slice() {
                return Err(PyValueError::new_err(format!(
                    "{name} shape {:?} must match u10 shape {:?}",
                    b.shape(),
                    shape
                )));
            }
            Ok(Some(b))
        };

        let v10_b = opt(v10, "v10")?;
        let ust_b = opt(u_star, "u_star")?;
        let z0_b = opt(roughness_length, "roughness_length")?;
        let ob_b = opt(obukhov_length, "obukhov_length")?;
        let t2_b = opt(t2m, "t2m")?;
        let ts_b = opt(t_skin, "t_skin")?;
        let u8_b = opt(u850, "u850")?;
        let v8_b = opt(v850, "v850")?;
        let u9_b = opt(u950, "u950")?;
        let v9_b = opt(v950, "v950")?;
        let cp_b = opt(convective_precip, "convective_precip")?;

        let u_s = u_b.as_slice();
        let v10_s = v10_b.as_ref().map(|b| b.as_slice());
        let ust_s = ust_b.as_ref().map(|b| b.as_slice());
        let z0_s = z0_b.as_ref().map(|b| b.as_slice());
        let ob_s = ob_b.as_ref().map(|b| b.as_slice());
        let t2_s = t2_b.as_ref().map(|b| b.as_slice());
        let ts_s = ts_b.as_ref().map(|b| b.as_slice());
        let u8_s = u8_b.as_ref().map(|b| b.as_slice());
        let v8_s = v8_b.as_ref().map(|b| b.as_slice());
        let u9_s = u9_b.as_ref().map(|b| b.as_slice());
        let v9_s = v9_b.as_ref().map(|b| b.as_slice());
        let cp_s = cp_b.as_ref().map(|b| b.as_slice());

        let out = py
            .detach(|| match tc_opt.as_ref() {
                Some(tc) => rust_diagnose_wind_gust_with_constants(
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
                    c_ugn,
                    c_conv,
                    pbl_height,
                    default_roughness,
                    conv_precip_threshold,
                    conv_precip_scale,
                    tc,
                ),
                None => rust_diagnose_wind_gust(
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
                    c_ugn,
                    c_conv,
                    pbl_height,
                    default_roughness,
                    conv_precip_threshold,
                    conv_precip_scale,
                ),
            })
            .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &shape)
    }

    if use_f32 {
        run_typed::<f32>(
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
            c_ugn,
            c_conv,
            pbl_height,
            default_roughness,
            conv_precip_threshold,
            conv_precip_scale,
            tc_opt,
            "float32",
        )
    } else {
        run_typed::<f64>(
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
            c_ugn,
            c_conv,
            pbl_height,
            default_roughness,
            conv_precip_threshold,
            conv_precip_scale,
            tc_opt,
            "float64",
        )
    }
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
    constants=None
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
    axis: isize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let use_f32 = is_f32_array(temperature);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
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
        dtype_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let t_buf = borrow_nd_c::<T>(py, temperature, dtype_name)?;
        let t_shape = t_buf.shape();
        let ax = normalize_axis(axis, t_shape.len())?;
        let leading = &t_shape[..ax];
        let nlev = t_shape[ax];
        let trailing = &t_shape[ax + 1..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let mut out_shape = Vec::with_capacity(t_shape.len() - 1);
        out_shape.extend_from_slice(leading);
        out_shape.extend_from_slice(trailing);

        let q_buf = specific_humidity
            .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
            .transpose()?;
        let q_layout = q_buf
            .as_ref()
            .map(|b| classify_strided(b, leading, nlev, trailing, "specific_humidity"))
            .transpose()?;
        let ts_buf = t_sfc
            .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
            .transpose()?;
        let ts_layout = ts_buf
            .as_ref()
            .map(|b| classify_surface(b, leading, trailing, "t_sfc"))
            .transpose()?;
        let pr_buf = precip
            .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
            .transpose()?;
        let pr_layout = pr_buf
            .as_ref()
            .map(|b| classify_surface(b, leading, trailing, "precip"))
            .transpose()?;

        let t_layout = StridedLayout::Full3D(t_buf.as_slice());

        let out = if let (Some(ak_obj), Some(bk_obj), Some(sp_obj)) = (ak, bk, surface_pressure) {
            let ak_b = borrow_1d_f64(py, ak_obj, "ak")?;
            let bk_b = borrow_1d_f64(py, bk_obj, "bk")?;
            let sp_b = borrow_nd_c::<T>(py, sp_obj, dtype_name)?;
            let sp_layout = classify_surface(&sp_b, leading, trailing, "surface_pressure")?;
            let ak_s = ak_b.as_slice();
            let bk_s = bk_b.as_slice();
            py.detach(|| match tc_opt.as_ref() {
                Some(tc) => diagnose_precipitation_type_hybrid_with_constants(
                    t_layout,
                    q_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    ts_layout,
                    pr_layout,
                    n_outer,
                    nlev,
                    n_inner,
                    use_wet_bulb,
                    precip_threshold,
                    tc,
                ),
                None => diagnose_precipitation_type_hybrid(
                    t_layout,
                    q_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    ts_layout,
                    pr_layout,
                    n_outer,
                    nlev,
                    n_inner,
                    use_wet_bulb,
                    precip_threshold,
                ),
            })
            .map_err(error_to_py)?
        } else if let Some(p_obj) = pressure {
            let p_b = borrow_nd_c::<T>(py, p_obj, dtype_name)?;
            let p_layout = classify_strided(&p_b, leading, nlev, trailing, "pressure")?;
            py.detach(|| match tc_opt.as_ref() {
                Some(tc) => diagnose_precipitation_type_pressure_with_constants(
                    t_layout,
                    p_layout,
                    q_layout,
                    ts_layout,
                    pr_layout,
                    n_outer,
                    nlev,
                    n_inner,
                    use_wet_bulb,
                    precip_threshold,
                    tc,
                ),
                None => diagnose_precipitation_type_pressure(
                    t_layout,
                    p_layout,
                    q_layout,
                    ts_layout,
                    pr_layout,
                    n_outer,
                    nlev,
                    n_inner,
                    use_wet_bulb,
                    precip_threshold,
                ),
            })
            .map_err(error_to_py)?
        } else {
            return Err(PyValueError::new_err(
                "diagnose_precipitation_type requires either (ak, bk, surface_pressure) or pressure",
            ));
        };

        into_pyarray_dyn(py, out, &out_shape)
    }

    if use_f32 {
        run_typed::<f32>(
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
            "float32",
        )
    } else {
        run_typed::<f64>(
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
            "float64",
        )
    }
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
    axis: isize,
    base_threshold: f64,
    ceiling_threshold: f64,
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
    let use_f32 = is_f32_array(cloud_cover);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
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
        dtype_name: &str,
    ) -> PyResult<(
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Bound<'py, PyAny>,
        Option<Bound<'py, PyAny>>,
        Option<Bound<'py, PyAny>>,
    )> {
        let cc_buf = borrow_nd_c::<T>(py, cloud_cover, dtype_name)?;
        let cc_shape = cc_buf.shape();
        let ax = normalize_axis(axis, cc_shape.len())?;
        let leading = &cc_shape[..ax];
        let nlev = cc_shape[ax];
        let trailing = &cc_shape[ax + 1..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let mut out_shape = Vec::with_capacity(cc_shape.len() - 1);
        out_shape.extend_from_slice(leading);
        out_shape.extend_from_slice(trailing);

        let t_buf = temperature
            .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
            .transpose()?;
        let t_layout = t_buf
            .as_ref()
            .map(|b| classify_strided(b, leading, nlev, trailing, "temperature"))
            .transpose()?;
        let q_buf = specific_humidity
            .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
            .transpose()?;
        let q_layout = q_buf
            .as_ref()
            .map(|b| classify_strided(b, leading, nlev, trailing, "specific_humidity"))
            .transpose()?;
        let zs_buf = z_sfc
            .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
            .transpose()?;
        let zs_layout = zs_buf
            .as_ref()
            .map(|b| classify_surface(b, leading, trailing, "z_sfc"))
            .transpose()?;

        let cc_layout = StridedLayout::Full3D(cc_buf.as_slice());

        let res = if let (Some(ak_obj), Some(bk_obj), Some(sp_obj)) = (ak, bk, surface_pressure) {
            let ak_b = borrow_1d_f64(py, ak_obj, "ak")?;
            let bk_b = borrow_1d_f64(py, bk_obj, "bk")?;
            let sp_b = borrow_nd_c::<T>(py, sp_obj, dtype_name)?;
            let sp_layout = classify_surface(&sp_b, leading, trailing, "surface_pressure")?;
            let ak_s = ak_b.as_slice();
            let bk_s = bk_b.as_slice();
            py.detach(|| match tc_opt.as_ref() {
                Some(tc) => diagnose_cloud_base_hybrid_with_constants(
                    cc_layout,
                    ak_s,
                    bk_s,
                    sp_layout,
                    t_layout,
                    q_layout,
                    zs_layout,
                    n_outer,
                    nlev,
                    n_inner,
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
                    n_outer,
                    nlev,
                    n_inner,
                    base_threshold,
                    ceiling_threshold,
                    lcl_fallback,
                    interpolate,
                ),
            })
            .map_err(error_to_py)?
        } else {
            let p_b = pressure
                .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
                .transpose()?;
            let p_layout = p_b
                .as_ref()
                .map(|b| classify_strided(b, leading, nlev, trailing, "pressure"))
                .transpose()?;
            let h_b = height
                .map(|o| borrow_nd_c::<T>(py, o, dtype_name))
                .transpose()?;
            let h_layout = h_b
                .as_ref()
                .map(|b| classify_strided(b, leading, nlev, trailing, "height"))
                .transpose()?;
            py.detach(|| match tc_opt.as_ref() {
                Some(tc) => diagnose_cloud_base_pressure_with_constants(
                    cc_layout,
                    p_layout,
                    h_layout,
                    t_layout,
                    q_layout,
                    zs_layout,
                    n_outer,
                    nlev,
                    n_inner,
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
                    n_outer,
                    nlev,
                    n_inner,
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
            .map(|v| into_pyarray_dyn(py, v, &out_shape))
            .transpose()?;
        let pc_py = res
            .ceiling_pressure
            .map(|v| into_pyarray_dyn(py, v, &out_shape))
            .transpose()?;
        Ok((
            into_pyarray_dyn(py, res.cloud_base, &out_shape)?,
            into_pyarray_dyn(py, res.ceiling, &out_shape)?,
            into_pyarray_dyn(py, res.cloud_base_above_orography, &out_shape)?,
            into_pyarray_dyn(py, res.ceiling_above_orography, &out_shape)?,
            pb_py,
            pc_py,
        ))
    }

    if use_f32 {
        run_typed::<f32>(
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
            "float32",
        )
    } else {
        run_typed::<f64>(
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
            "float64",
        )
    }
}

/// Register OpenIFS weather diagnostic bindings into `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(diagnose_freezing_level, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_wind_gust, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_precipitation_type, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_cloud_base, m)?)?;
    Ok(())
}
