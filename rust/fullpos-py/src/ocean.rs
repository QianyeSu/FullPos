//! PyO3 zero-copy bindings for Pure-Rust ocean vertical coordinate interpolation
//! and seawater potential density diagnostics (`fullpos-vertical::ocean`).
//!
//! Performance & memory invariants:
//! - Zero-copy C-contiguous NumPy borrows (`BorrowedNdC` / `Borrowed1D`) across arbitrary
//!   `(leading, nlev, trailing)` axis layouts — zero full-grid transpose copies!
//! - Native `float32` / `float64` execution without promoting full-grid `f32` buffers.
//! - Python GIL released (`py.detach(...)`) across all Rayon-tiled ocean kernels.
//! - Zero-copy NumPy output transfer (`ArrayD::from_shape_vec(...).into_pyarray(py)`).

use fullpos_core::FullposFloat;
use fullpos_vertical::ocean::{
    ocean_conservative_remap_depth_strided, ocean_potential_density_typed,
    ocean_sigma_to_depth_strided, ocean_vertical_interp_depth_strided,
    ocean_vertical_interp_isopycnal_strided, ocean_vertical_interp_sigma_strided,
    IsopycnalInversionMode, OceanDepthMethod, OceanEos, OceanExtrapolateMode, StridedLayout,
    SurfaceLayout,
};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{Element, IntoPyArray, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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

fn is_f32_array(obj: &Bound<'_, PyAny>) -> bool {
    obj.extract::<PyReadonlyArrayDyn<'_, f32>>().is_ok()
}

fn borrow_1d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    name: &str,
) -> PyResult<Borrowed1D<'py, T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, T>>() {
        if arr.is_c_contiguous() && arr.as_slice().is_ok() {
            return Ok(Borrowed1D::ZeroCopy(arr));
        }
        return Ok(Borrowed1D::Owned(arr.as_array().iter().copied().collect()));
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, dtype_name))?;
    let ndim: usize = coerced.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D array, got {ndim}D"
        )));
    }
    let arr = coerced.extract::<PyReadonlyArray1<'py, T>>()?;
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
            "vertical interpolation requires at least a 1D array",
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

fn parse_eos(eos: &str) -> PyResult<OceanEos> {
    match eos.trim().to_ascii_lowercase().as_str() {
        "teos10" | "teos-10" | "gsw" | "roquet2015" => Ok(OceanEos::Teos10),
        "eos80" | "eos-80" | "unesco83" | "unesco1983" => Ok(OceanEos::Eos80),
        "jm95" | "jmd95" | "eos80_theta" | "jackett_mcdougall_1995" => {
            Ok(OceanEos::JackettMcDougall95)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown ocean equation of state {other:?}; expected 'teos10', 'eos80', or 'jm95'"
        ))),
    }
}

fn parse_depth_method(method: &str) -> PyResult<OceanDepthMethod> {
    match method.trim().to_ascii_lowercase().as_str() {
        "linear" => Ok(OceanDepthMethod::Linear),
        "pchip" | "cubic_hermite" | "monotone_cubic" => Ok(OceanDepthMethod::Pchip),
        other => Err(PyValueError::new_err(format!(
            "unknown ocean vertical interpolation method {other:?}; expected 'linear' or 'pchip'"
        ))),
    }
}

fn parse_extrapolate(mode: &str) -> PyResult<OceanExtrapolateMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "nan" | "mask" | "none" => Ok(OceanExtrapolateMode::Nan),
        "clamp" | "constant" | "nearest" => Ok(OceanExtrapolateMode::Clamp),
        other => Err(PyValueError::new_err(format!(
            "unknown extrapolate mode {other:?}; expected 'nan' or 'clamp'"
        ))),
    }
}

fn parse_inversion_mode(mode: &str) -> PyResult<IsopycnalInversionMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "first_crossing" | "first" | "shallowest" => Ok(IsopycnalInversionMode::FirstCrossing),
        "deepest_crossing" | "deepest" | "last" => Ok(IsopycnalInversionMode::DeepestCrossing),
        "monotone_envelope" | "envelope" | "monotone" => {
            Ok(IsopycnalInversionMode::MonotoneEnvelope)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown isopycnal inversion_mode {other:?}; expected 'first_crossing', 'deepest_crossing', or 'monotone_envelope'"
        ))),
    }
}

/// Classify a coordinate/field array against `(leading, nlev_expected, trailing)` into
/// [`StridedLayout`] without copying.
fn classify_strided_layout<'a, T: Element + Copy>(
    buf: &'a BorrowedNdC<'_, T>,
    leading: &[usize],
    nlev_expected: Option<usize>,
    trailing: &[usize],
    name: &str,
) -> PyResult<(StridedLayout<'a, T>, usize)> {
    let shape = buf.shape();
    let slice = buf.as_slice();

    // 1. Uniform1D: `(nlev,)`
    if shape.len() == 1 {
        let nl = shape[0];
        if let Some(exp) = nlev_expected {
            if nl != exp {
                // Could still match Full3D if leading=[] and trailing=[] — already same check
                return Err(PyValueError::new_err(format!(
                    "{name} 1D length {nl} does not match expected level count {exp}"
                )));
            }
        }
        return Ok((StridedLayout::Uniform1D(slice), nl));
    }

    // 2. Full3D: `(*leading, nlev, *trailing)`
    if shape.len() == leading.len() + 1 + trailing.len()
        && &shape[..leading.len()] == leading
        && &shape[leading.len() + 1..] == trailing
    {
        let nl = shape[leading.len()];
        if let Some(exp) = nlev_expected {
            if nl != exp {
                return Err(PyValueError::new_err(format!(
                    "{name} level axis size {nl} does not match expected {exp}"
                )));
            }
        }
        return Ok((StridedLayout::Full3D(slice), nl));
    }

    // 3. Spatial2D: `(nlev, *trailing)` when `trailing` is non-empty
    if !trailing.is_empty() && shape.len() == 1 + trailing.len() && &shape[1..] == trailing {
        let nl = shape[0];
        if let Some(exp) = nlev_expected {
            if nl != exp {
                return Err(PyValueError::new_err(format!(
                    "{name} level axis size {nl} does not match expected {exp}"
                )));
            }
        }
        return Ok((StridedLayout::Spatial2D(slice), nl));
    }

    Err(PyValueError::new_err(format!(
        "{name} shape {shape:?} is incompatible with leading={leading:?}, trailing={trailing:?}"
    )))
}

/// Classify a 2D horizontal surface array (`bathymetry` or `ssh`) against `(leading, trailing)`.
fn classify_surface_layout<'a, T: Element + Copy>(
    buf: &'a BorrowedNdC<'_, T>,
    leading: &[usize],
    trailing: &[usize],
    name: &str,
) -> PyResult<SurfaceLayout<'a, T>> {
    let shape = buf.shape();
    let slice = buf.as_slice();

    // Full2D: `(*leading, *trailing)`
    if shape.len() == leading.len() + trailing.len()
        && &shape[..leading.len()] == leading
        && &shape[leading.len()..] == trailing
    {
        return Ok(SurfaceLayout::Full2D(slice));
    }

    // Spatial1D: `(*trailing)` when `trailing` is non-empty
    if !trailing.is_empty() && shape == trailing {
        return Ok(SurfaceLayout::Spatial1D(slice));
    }

    Err(PyValueError::new_err(format!(
        "{name} shape {shape:?} is incompatible with horizontal shape leading={leading:?}, trailing={trailing:?}"
    )))
}

fn prod(dims: &[usize]) -> usize {
    dims.iter().copied().product::<usize>()
}

// ============================================================================
// PyO3 Entry Points
// ============================================================================

/// Compute ocean seawater density `rho` or potential density anomaly `sigma = rho - 1000` [kg m^-3].
#[pyfunction]
#[pyo3(signature = (temperature, salinity, pressure=None, p_ref=0.0, eos="teos10", anomaly=true))]
fn ocean_potential_density<'py>(
    py: Python<'py>,
    temperature: &Bound<'py, PyAny>,
    salinity: &Bound<'py, PyAny>,
    pressure: Option<&Bound<'py, PyAny>>,
    p_ref: f64,
    eos: &str,
    anomaly: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let eos_kind = parse_eos(eos)?;
    let use_f32 =
        is_f32_array(temperature) && is_f32_array(salinity) && pressure.map_or(true, is_f32_array);

    fn run_typed<'py, T: Element + Copy + FullposFloat>(
        py: Python<'py>,
        temperature: &Bound<'py, PyAny>,
        salinity: &Bound<'py, PyAny>,
        pressure: Option<&Bound<'py, PyAny>>,
        p_ref: f64,
        eos: OceanEos,
        anomaly: bool,
        dtype_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let t_buf = borrow_nd_c::<T>(py, temperature, dtype_name)?;
        let s_buf = borrow_nd_c::<T>(py, salinity, dtype_name)?;
        if t_buf.shape() != s_buf.shape() {
            return Err(PyValueError::new_err(format!(
                "temperature shape {:?} must match salinity shape {:?}",
                t_buf.shape(),
                s_buf.shape()
            )));
        }
        let p_buf = match pressure {
            Some(p_obj) => {
                let pb = borrow_nd_c::<T>(py, p_obj, dtype_name)?;
                if pb.shape() != t_buf.shape() {
                    return Err(PyValueError::new_err(format!(
                        "pressure shape {:?} must match temperature shape {:?}",
                        pb.shape(),
                        t_buf.shape()
                    )));
                }
                Some(pb)
            }
            None => None,
        };
        let out_shape = t_buf.shape().to_vec();
        let t_sl = t_buf.as_slice();
        let s_sl = s_buf.as_slice();
        let p_sl = p_buf.as_ref().map(|b| b.as_slice());

        let out = py
            .detach(|| ocean_potential_density_typed(t_sl, s_sl, p_sl, p_ref, eos, anomaly))
            .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &out_shape)
    }

    if use_f32 {
        run_typed::<f32>(
            py,
            temperature,
            salinity,
            pressure,
            p_ref,
            eos_kind,
            anomaly,
            "float32",
        )
    } else {
        run_typed::<f64>(
            py,
            temperature,
            salinity,
            pressure,
            p_ref,
            eos_kind,
            anomaly,
            "float64",
        )
    }
}

/// Interpolate ocean fields along depth (`z` / `z*` / precomputed `sigma` depth) columns
/// using Linear or Fritsch–Carlson monotone PCHIP interpolation.
#[pyfunction]
#[pyo3(signature = (values, src_z, dst_z, axis=-1, method="linear", extrapolate="nan", bottom_depth=None, positive_down=None))]
#[allow(clippy::too_many_arguments)]
fn ocean_vertical_interp_depth<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_z: &Bound<'py, PyAny>,
    dst_z: &Bound<'py, PyAny>,
    axis: isize,
    method: &str,
    extrapolate: &str,
    bottom_depth: Option<&Bound<'py, PyAny>>,
    positive_down: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    let depth_method = parse_depth_method(method)?;
    let extrap_mode = parse_extrapolate(extrapolate)?;
    let use_f32 = is_f32_array(values);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        src_z: &Bound<'py, PyAny>,
        dst_z: &Bound<'py, PyAny>,
        axis: isize,
        method: OceanDepthMethod,
        extrapolate: OceanExtrapolateMode,
        bottom_depth: Option<&Bound<'py, PyAny>>,
        positive_down: Option<bool>,
        dtype_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v_buf = borrow_nd_c::<T>(py, values, dtype_name)?;
        let v_shape = v_buf.shape();
        let ax = normalize_axis(axis, v_shape.len())?;
        let leading = &v_shape[..ax];
        let nlev = v_shape[ax];
        let trailing = &v_shape[ax + 1..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let sz_buf = borrow_nd_c::<T>(py, src_z, dtype_name)?;
        let dz_buf = borrow_nd_c::<T>(py, dst_z, dtype_name)?;
        let (sz_layout, _) =
            classify_strided_layout(&sz_buf, leading, Some(nlev), trailing, "src_z")?;
        let (dz_layout, nout) = classify_strided_layout(&dz_buf, leading, None, trailing, "dst_z")?;

        let bd_buf = match bottom_depth {
            Some(obj) => Some(borrow_nd_c::<T>(py, obj, dtype_name)?),
            None => None,
        };
        let bd_layout = match bd_buf.as_ref() {
            Some(b) => Some(classify_surface_layout(
                b,
                leading,
                trailing,
                "bottom_depth",
            )?),
            None => None,
        };

        let mut out_shape = v_shape.to_vec();
        out_shape[ax] = nout;
        let v_sl = v_buf.as_slice();

        let out = py
            .detach(|| {
                ocean_vertical_interp_depth_strided(
                    v_sl,
                    n_outer,
                    nlev,
                    n_inner,
                    sz_layout,
                    dz_layout,
                    nout,
                    method,
                    extrapolate,
                    bd_layout,
                    positive_down,
                )
            })
            .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &out_shape)
    }

    if use_f32 {
        run_typed::<f32>(
            py,
            values,
            src_z,
            dst_z,
            axis,
            depth_method,
            extrap_mode,
            bottom_depth,
            positive_down,
            "float32",
        )
    } else {
        run_typed::<f64>(
            py,
            values,
            src_z,
            dst_z,
            axis,
            depth_method,
            extrap_mode,
            bottom_depth,
            positive_down,
            "float64",
        )
    }
}

/// Conservative layer-thickness remapping over ocean cell interfaces `[z_{k-1/2}, z_{k+1/2}]`.
#[pyfunction]
#[pyo3(signature = (values, src_edges, dst_edges, axis=-1, bottom_depth=None, positive_down=None))]
fn ocean_conservative_remap_depth<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_edges: &Bound<'py, PyAny>,
    dst_edges: &Bound<'py, PyAny>,
    axis: isize,
    bottom_depth: Option<&Bound<'py, PyAny>>,
    positive_down: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    let use_f32 = is_f32_array(values);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        src_edges: &Bound<'py, PyAny>,
        dst_edges: &Bound<'py, PyAny>,
        axis: isize,
        bottom_depth: Option<&Bound<'py, PyAny>>,
        positive_down: Option<bool>,
        dtype_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v_buf = borrow_nd_c::<T>(py, values, dtype_name)?;
        let v_shape = v_buf.shape();
        let ax = normalize_axis(axis, v_shape.len())?;
        let leading = &v_shape[..ax];
        let nlev = v_shape[ax];
        let trailing = &v_shape[ax + 1..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let se_buf = borrow_nd_c::<T>(py, src_edges, dtype_name)?;
        let de_buf = borrow_nd_c::<T>(py, dst_edges, dtype_name)?;
        let (se_layout, _) =
            classify_strided_layout(&se_buf, leading, Some(nlev + 1), trailing, "src_edges")?;
        let (de_layout, nout_edges) =
            classify_strided_layout(&de_buf, leading, None, trailing, "dst_edges")?;
        if nout_edges < 2 {
            return Err(PyValueError::new_err(format!(
                "dst_edges must have at least 2 interface levels, got {nout_edges}"
            )));
        }
        let nout = nout_edges - 1;

        let bd_buf = match bottom_depth {
            Some(obj) => Some(borrow_nd_c::<T>(py, obj, dtype_name)?),
            None => None,
        };
        let bd_layout = match bd_buf.as_ref() {
            Some(b) => Some(classify_surface_layout(
                b,
                leading,
                trailing,
                "bottom_depth",
            )?),
            None => None,
        };

        let mut out_shape = v_shape.to_vec();
        out_shape[ax] = nout;
        let v_sl = v_buf.as_slice();

        let out = py
            .detach(|| {
                ocean_conservative_remap_depth_strided(
                    v_sl,
                    n_outer,
                    nlev,
                    n_inner,
                    se_layout,
                    de_layout,
                    nout,
                    bd_layout,
                    positive_down,
                )
            })
            .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &out_shape)
    }

    if use_f32 {
        run_typed::<f32>(
            py,
            values,
            src_edges,
            dst_edges,
            axis,
            bottom_depth,
            positive_down,
            "float32",
        )
    } else {
        run_typed::<f64>(
            py,
            values,
            src_edges,
            dst_edges,
            axis,
            bottom_depth,
            positive_down,
            "float64",
        )
    }
}

/// On-the-fly ocean interpolation from depth (`z` / `z*`) to terrain-following (`sigma` / `s`)
/// coordinates without allocating an intermediate full-grid target depth array.
#[pyfunction]
#[pyo3(signature = (values, src_z, s_levels, bathymetry, axis=-1, method="linear", extrapolate="nan", ssh=None, cs=None, hc=0.0, vtransform=2, positive_down=None))]
#[allow(clippy::too_many_arguments)]
fn ocean_vertical_interp_sigma<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_z: &Bound<'py, PyAny>,
    s_levels: &Bound<'py, PyAny>,
    bathymetry: &Bound<'py, PyAny>,
    axis: isize,
    method: &str,
    extrapolate: &str,
    ssh: Option<&Bound<'py, PyAny>>,
    cs: Option<&Bound<'py, PyAny>>,
    hc: f64,
    vtransform: u8,
    positive_down: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    let method_lc = method.trim().to_ascii_lowercase();
    let (depth_method, conservative) = match method_lc.as_str() {
        "conservative" => (OceanDepthMethod::Linear, true),
        other => (parse_depth_method(other)?, false),
    };
    let extrap_mode = parse_extrapolate(extrapolate)?;
    let use_f32 = is_f32_array(values);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        src_z: &Bound<'py, PyAny>,
        s_levels: &Bound<'py, PyAny>,
        bathymetry: &Bound<'py, PyAny>,
        axis: isize,
        method: OceanDepthMethod,
        conservative: bool,
        extrapolate: OceanExtrapolateMode,
        ssh: Option<&Bound<'py, PyAny>>,
        cs: Option<&Bound<'py, PyAny>>,
        hc: f64,
        vtransform: u8,
        positive_down: Option<bool>,
        dtype_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v_buf = borrow_nd_c::<T>(py, values, dtype_name)?;
        let v_shape = v_buf.shape();
        let ax = normalize_axis(axis, v_shape.len())?;
        let leading = &v_shape[..ax];
        let nlev = v_shape[ax];
        let trailing = &v_shape[ax + 1..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let expected_sz = if conservative { nlev + 1 } else { nlev };
        let sz_buf = borrow_nd_c::<T>(py, src_z, dtype_name)?;
        let (sz_layout, _) =
            classify_strided_layout(&sz_buf, leading, Some(expected_sz), trailing, "src_z")?;

        let s_buf = borrow_1d::<T>(py, s_levels, dtype_name, "s_levels")?;
        let s_sl = s_buf.as_slice();
        let nout = if conservative {
            if s_sl.len() < 2 {
                return Err(PyValueError::new_err(
                    "conservative sigma remapping requires at least 2 s_levels interfaces",
                ));
            }
            s_sl.len() - 1
        } else {
            s_sl.len()
        };

        let bathy_buf = borrow_nd_c::<T>(py, bathymetry, dtype_name)?;
        let bathy_layout = classify_surface_layout(&bathy_buf, leading, trailing, "bathymetry")?;

        let ssh_buf = match ssh {
            Some(obj) => Some(borrow_nd_c::<T>(py, obj, dtype_name)?),
            None => None,
        };
        let ssh_layout = match ssh_buf.as_ref() {
            Some(b) => Some(classify_surface_layout(b, leading, trailing, "ssh")?),
            None => None,
        };

        let cs_buf = match cs {
            Some(obj) => Some(borrow_1d::<T>(py, obj, dtype_name, "cs")?),
            None => None,
        };
        let cs_sl = cs_buf.as_ref().map(|b| b.as_slice());

        let mut out_shape = v_shape.to_vec();
        out_shape[ax] = nout;
        let v_sl = v_buf.as_slice();

        let out = py
            .detach(|| {
                ocean_vertical_interp_sigma_strided(
                    v_sl,
                    n_outer,
                    nlev,
                    n_inner,
                    sz_layout,
                    s_sl,
                    bathy_layout,
                    ssh_layout,
                    cs_sl,
                    hc,
                    vtransform,
                    method,
                    conservative,
                    extrapolate,
                    positive_down,
                )
            })
            .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &out_shape)
    }

    if use_f32 {
        run_typed::<f32>(
            py,
            values,
            src_z,
            s_levels,
            bathymetry,
            axis,
            depth_method,
            conservative,
            extrap_mode,
            ssh,
            cs,
            hc,
            vtransform,
            positive_down,
            "float32",
        )
    } else {
        run_typed::<f64>(
            py,
            values,
            src_z,
            s_levels,
            bathymetry,
            axis,
            depth_method,
            conservative,
            extrap_mode,
            ssh,
            cs,
            hc,
            vtransform,
            positive_down,
            "float64",
        )
    }
}

/// Remap ocean tracers (or 1D/ND depth `z`) onto target potential-density (`isopycnal`) surfaces.
#[pyfunction]
#[pyo3(signature = (values, density, target_sigma, axis=-1, method="linear", inversion_mode="first_crossing", extrapolate="nan"))]
#[allow(clippy::too_many_arguments)]
fn ocean_vertical_interp_isopycnal<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    density: &Bound<'py, PyAny>,
    target_sigma: &Bound<'py, PyAny>,
    axis: isize,
    method: &str,
    inversion_mode: &str,
    extrapolate: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let depth_method = parse_depth_method(method)?;
    let inv_mode = parse_inversion_mode(inversion_mode)?;
    let extrap_mode = parse_extrapolate(extrapolate)?;
    let use_f32 = is_f32_array(values) && is_f32_array(density);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        density: &Bound<'py, PyAny>,
        target_sigma: &Bound<'py, PyAny>,
        axis: isize,
        method: OceanDepthMethod,
        inversion_mode: IsopycnalInversionMode,
        extrapolate: OceanExtrapolateMode,
        dtype_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v_buf = borrow_nd_c::<T>(py, values, dtype_name)?;
        let d_buf = borrow_nd_c::<T>(py, density, dtype_name)?;
        let ts_buf = borrow_nd_c::<T>(py, target_sigma, dtype_name)?;

        // Anchor the full multidimensional shape on whichever of `values` / `density` has higher rank.
        // This allows zero-copy remapping of 1D `deptht(nlev,)` against 3D/4D `density(...)`!
        let base_shape = if d_buf.shape().len() >= v_buf.shape().len() {
            d_buf.shape()
        } else {
            v_buf.shape()
        };
        let ax = normalize_axis(axis, base_shape.len())?;
        let leading = &base_shape[..ax];
        let nlev = base_shape[ax];
        let trailing = &base_shape[ax + 1..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let (v_layout, _) =
            classify_strided_layout(&v_buf, leading, Some(nlev), trailing, "values")?;
        let (d_layout, _) =
            classify_strided_layout(&d_buf, leading, Some(nlev), trailing, "density")?;
        let (ts_layout, nout) =
            classify_strided_layout(&ts_buf, leading, None, trailing, "target_sigma")?;

        let mut out_shape = base_shape.to_vec();
        out_shape[ax] = nout;

        let out = py
            .detach(|| {
                ocean_vertical_interp_isopycnal_strided(
                    v_layout,
                    d_layout,
                    n_outer,
                    nlev,
                    n_inner,
                    ts_layout,
                    nout,
                    method,
                    inversion_mode,
                    extrapolate,
                )
            })
            .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &out_shape)
    }

    if use_f32 {
        run_typed::<f32>(
            py,
            values,
            density,
            target_sigma,
            axis,
            depth_method,
            inv_mode,
            extrap_mode,
            "float32",
        )
    } else {
        run_typed::<f64>(
            py,
            values,
            density,
            target_sigma,
            axis,
            depth_method,
            inv_mode,
            extrap_mode,
            "float64",
        )
    }
}

/// Compute physical depth array from ROMS / NEMO terrain-following `s_levels` and `bathymetry`.
#[pyfunction]
#[pyo3(signature = (s_levels, bathymetry, ssh=None, cs=None, hc=0.0, vtransform=2, positive_down=true, axis=0))]
#[allow(clippy::too_many_arguments)]
fn ocean_sigma_to_depth<'py>(
    py: Python<'py>,
    s_levels: &Bound<'py, PyAny>,
    bathymetry: &Bound<'py, PyAny>,
    ssh: Option<&Bound<'py, PyAny>>,
    cs: Option<&Bound<'py, PyAny>>,
    hc: f64,
    vtransform: u8,
    positive_down: bool,
    axis: isize,
) -> PyResult<Bound<'py, PyAny>> {
    let use_f32 = is_f32_array(bathymetry) && ssh.map_or(true, is_f32_array);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: Element + Copy + FullposFloat>(
        py: Python<'py>,
        s_levels: &Bound<'py, PyAny>,
        bathymetry: &Bound<'py, PyAny>,
        ssh: Option<&Bound<'py, PyAny>>,
        cs: Option<&Bound<'py, PyAny>>,
        hc: f64,
        vtransform: u8,
        positive_down: bool,
        axis: isize,
        dtype_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let s_buf = borrow_1d::<T>(py, s_levels, dtype_name, "s_levels")?;
        let bathy_buf = borrow_nd_c::<T>(py, bathymetry, dtype_name)?;
        let ssh_buf = match ssh {
            Some(obj) => Some(borrow_nd_c::<T>(py, obj, dtype_name)?),
            None => None,
        };
        let cs_buf = match cs {
            Some(obj) => Some(borrow_1d::<T>(py, obj, dtype_name, "cs")?),
            None => None,
        };

        let horiz_shape = match ssh_buf.as_ref() {
            Some(z) if z.shape().len() > bathy_buf.shape().len() => z.shape(),
            _ => bathy_buf.shape(),
        };
        let out_ndim = horiz_shape.len() + 1;
        let ax = normalize_axis(axis, out_ndim)?;
        let leading = &horiz_shape[..ax];
        let trailing = &horiz_shape[ax..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let bathy_layout = classify_surface_layout(&bathy_buf, leading, trailing, "bathymetry")?;
        let ssh_layout = match ssh_buf.as_ref() {
            Some(b) => Some(classify_surface_layout(b, leading, trailing, "ssh")?),
            None => None,
        };

        let s_sl = s_buf.as_slice();
        let cs_sl = cs_buf.as_ref().map(|b| b.as_slice());

        let mut out_shape = Vec::with_capacity(out_ndim);
        out_shape.extend_from_slice(leading);
        out_shape.push(s_sl.len());
        out_shape.extend_from_slice(trailing);

        let out = py
            .detach(|| {
                ocean_sigma_to_depth_strided(
                    s_sl,
                    bathy_layout,
                    ssh_layout,
                    n_outer,
                    n_inner,
                    cs_sl,
                    hc,
                    vtransform,
                    positive_down,
                )
            })
            .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &out_shape)
    }

    if use_f32 {
        run_typed::<f32>(
            py,
            s_levels,
            bathymetry,
            ssh,
            cs,
            hc,
            vtransform,
            positive_down,
            axis,
            "float32",
        )
    } else {
        run_typed::<f64>(
            py,
            s_levels,
            bathymetry,
            ssh,
            cs,
            hc,
            vtransform,
            positive_down,
            axis,
            "float64",
        )
    }
}

/// Register ocean vertical interpolation and density bindings into `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ocean_potential_density, m)?)?;
    m.add_function(wrap_pyfunction!(ocean_vertical_interp_depth, m)?)?;
    m.add_function(wrap_pyfunction!(ocean_conservative_remap_depth, m)?)?;
    m.add_function(wrap_pyfunction!(ocean_vertical_interp_sigma, m)?)?;
    m.add_function(wrap_pyfunction!(ocean_vertical_interp_isopycnal, m)?)?;
    m.add_function(wrap_pyfunction!(ocean_sigma_to_depth, m)?)?;
    Ok(())
}
