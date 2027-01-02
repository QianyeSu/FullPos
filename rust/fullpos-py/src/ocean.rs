//! PyO3 zero-copy bindings for Pure-Rust ocean vertical coordinate interpolation
//! and seawater potential density diagnostics (`fullpos-vertical::ocean`).
//!
//! Performance & memory invariants:
//! - Zero-copy C-contiguous NumPy borrows (`BorrowedNdC` / `Borrowed1D`) across arbitrary
//!   `(leading, nlev, trailing)` axis layouts — zero full-grid transpose copies!
//! - Native `float32` / `float64` execution without promoting full-grid `f32` buffers.
//! - Python GIL released (`crate::detach_scoped(...)`) across all Rayon-tiled ocean kernels.
//! - Zero-copy NumPy output transfer (`ArrayD::from_shape_vec(...).into_pyarray(py)`).

use fullpos_vertical::ocean::{
    ocean_conservative_remap_depth_strided, ocean_potential_density_typed,
    ocean_sigma_to_depth_strided, ocean_vertical_interp_depth_strided,
    ocean_vertical_interp_isopycnal_strided, ocean_vertical_interp_sigma_strided,
    IsopycnalInversionMode, OceanDepthMethod, OceanEos, OceanExtrapolateMode, StridedLayout,
    SurfaceLayout,
};
use numpy::{Element, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ffi::{
    borrow_1d, borrow_nd_c, borrow_opt_nd_c, dispatch_f32_f64, into_pyarray_dyn, is_f32_ndarray,
    normalize_axis, BufND, FfiFloat,
};
use crate::{detach_scoped, error_to_py};

fn is_1d_ndarray(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyUntypedArray>().is_ok_and(|a| a.ndim() == 1)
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
    buf: &'a BufND<'_, T>,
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
    buf: &'a BufND<'_, T>,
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

    // Spatial1D: `(*trailing)` (or `(1, ..., *trailing)` with size-1 leading axes) when `trailing` is non-empty
    if !trailing.is_empty()
        && (shape == trailing
            || (shape.len() == leading.len() + trailing.len()
                && &shape[leading.len()..] == trailing
                && shape[..leading.len()].iter().all(|&d| d == 1)))
    {
        return Ok(SurfaceLayout::Spatial1D(slice));
    }

    Err(PyValueError::new_err(format!(
        "{name} shape {shape:?} is incompatible with horizontal shape leading={leading:?}, trailing={trailing:?}"
    )))
}

fn prod(dims: &[usize]) -> usize {
    dims.iter().copied().product::<usize>()
}

fn split_vertical_axis(
    shape: &[usize],
    axis: isize,
) -> PyResult<(usize, &[usize], usize, &[usize], usize, usize)> {
    let ax = normalize_axis(axis, shape.len(), "vertical interpolation")?;
    let leading = &shape[..ax];
    let nlev = shape[ax];
    let trailing = &shape[ax + 1..];
    Ok((ax, leading, nlev, trailing, prod(leading), prod(trailing)))
}

fn classify_opt_surface<'b, T: Element + Copy>(
    buf: &'b Option<BufND<'_, T>>,
    leading: &[usize],
    trailing: &[usize],
    name: &str,
) -> PyResult<Option<SurfaceLayout<'b, T>>> {
    buf.as_ref()
        .map(|b| classify_surface_layout(b, leading, trailing, name))
        .transpose()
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] p_ref: f64,
    eos: &str,
    anomaly: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let eos_kind = parse_eos(eos)?;
    let use_f32 = is_f32_ndarray(py, temperature)
        && is_f32_ndarray(py, salinity)
        && pressure.is_none_or(|o| is_f32_ndarray(py, o));

    fn run_typed<'py, T: FfiFloat>(
        py: Python<'py>,
        temperature: &Bound<'py, PyAny>,
        salinity: &Bound<'py, PyAny>,
        pressure: Option<&Bound<'py, PyAny>>,
        p_ref: f64,
        eos: OceanEos,
        anomaly: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let t_buf = borrow_nd_c::<T>(py, temperature, "array", T::DTYPE_NAME)?;
        let s_buf = borrow_nd_c::<T>(py, salinity, "array", T::DTYPE_NAME)?;
        if t_buf.shape() != s_buf.shape() {
            return Err(PyValueError::new_err(format!(
                "temperature shape {:?} must match salinity shape {:?}",
                t_buf.shape(),
                s_buf.shape()
            )));
        }
        let p_buf = borrow_opt_nd_c::<T>(py, pressure, "array", T::DTYPE_NAME)?;
        if let Some(ref pb) = p_buf {
            if pb.shape() != t_buf.shape() {
                return Err(PyValueError::new_err(format!(
                    "pressure shape {:?} must match temperature shape {:?}",
                    pb.shape(),
                    t_buf.shape()
                )));
            }
        }
        let out_shape = t_buf.shape().to_vec();
        let t_sl = t_buf.as_slice();
        let s_sl = s_buf.as_slice();
        let p_sl = p_buf.as_ref().map(|b| b.as_slice());

        let out = detach_scoped(py, || {
            ocean_potential_density_typed(t_sl, s_sl, p_sl, p_ref, eos, anomaly)
        })
        .map_err(error_to_py)?;
        into_pyarray_dyn(py, out, &out_shape)
    }

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            temperature,
            salinity,
            pressure,
            p_ref,
            eos_kind,
            anomaly
        )
    )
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
    method: &str,
    extrapolate: &str,
    bottom_depth: Option<&Bound<'py, PyAny>>,
    positive_down: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    let depth_method = parse_depth_method(method)?;
    let extrap_mode = parse_extrapolate(extrapolate)?;
    let use_f32 = is_f32_ndarray(py, values)
        && (is_1d_ndarray(src_z) || is_f32_ndarray(py, src_z))
        && (is_1d_ndarray(dst_z) || is_f32_ndarray(py, dst_z))
        && bottom_depth.is_none_or(|o| is_f32_ndarray(py, o));

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: FfiFloat>(
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        src_z: &Bound<'py, PyAny>,
        dst_z: &Bound<'py, PyAny>,
        axis: isize,
        method: OceanDepthMethod,
        extrapolate: OceanExtrapolateMode,
        bottom_depth: Option<&Bound<'py, PyAny>>,
        positive_down: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v_buf = borrow_nd_c::<T>(py, values, "array", T::DTYPE_NAME)?;
        let v_shape = v_buf.shape();
        let (ax, leading, nlev, trailing, n_outer, n_inner) = split_vertical_axis(v_shape, axis)?;

        let sz_buf = borrow_nd_c::<T>(py, src_z, "array", T::DTYPE_NAME)?;
        let dz_buf = borrow_nd_c::<T>(py, dst_z, "array", T::DTYPE_NAME)?;
        let (sz_layout, _) =
            classify_strided_layout(&sz_buf, leading, Some(nlev), trailing, "src_z")?;
        let (dz_layout, nout) = classify_strided_layout(&dz_buf, leading, None, trailing, "dst_z")?;

        let bd_buf = borrow_opt_nd_c::<T>(py, bottom_depth, "array", T::DTYPE_NAME)?;
        let bd_layout = classify_opt_surface(&bd_buf, leading, trailing, "bottom_depth")?;

        let mut out_shape = v_shape.to_vec();
        out_shape[ax] = nout;
        let v_sl = v_buf.as_slice();

        let out = detach_scoped(py, || {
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

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            values,
            src_z,
            dst_z,
            axis,
            depth_method,
            extrap_mode,
            bottom_depth,
            positive_down,
        )
    )
}

/// Conservative layer-thickness remapping over ocean cell interfaces `[z_{k-1/2}, z_{k+1/2}]`.
#[pyfunction]
#[pyo3(signature = (values, src_edges, dst_edges, axis=-1, bottom_depth=None, positive_down=None))]
fn ocean_conservative_remap_depth<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    src_edges: &Bound<'py, PyAny>,
    dst_edges: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
    bottom_depth: Option<&Bound<'py, PyAny>>,
    positive_down: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    let use_f32 = is_f32_ndarray(py, values)
        && (is_1d_ndarray(src_edges) || is_f32_ndarray(py, src_edges))
        && (is_1d_ndarray(dst_edges) || is_f32_ndarray(py, dst_edges))
        && bottom_depth.is_none_or(|o| is_f32_ndarray(py, o));

    fn run_typed<'py, T: FfiFloat>(
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        src_edges: &Bound<'py, PyAny>,
        dst_edges: &Bound<'py, PyAny>,
        axis: isize,
        bottom_depth: Option<&Bound<'py, PyAny>>,
        positive_down: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v_buf = borrow_nd_c::<T>(py, values, "array", T::DTYPE_NAME)?;
        let v_shape = v_buf.shape();
        let (ax, leading, nlev, trailing, n_outer, n_inner) = split_vertical_axis(v_shape, axis)?;

        let se_buf = borrow_nd_c::<T>(py, src_edges, "array", T::DTYPE_NAME)?;
        let de_buf = borrow_nd_c::<T>(py, dst_edges, "array", T::DTYPE_NAME)?;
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

        let bd_buf = borrow_opt_nd_c::<T>(py, bottom_depth, "array", T::DTYPE_NAME)?;
        let bd_layout = classify_opt_surface(&bd_buf, leading, trailing, "bottom_depth")?;

        let mut out_shape = v_shape.to_vec();
        out_shape[ax] = nout;
        let v_sl = v_buf.as_slice();

        let out = detach_scoped(py, || {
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

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            values,
            src_edges,
            dst_edges,
            axis,
            bottom_depth,
            positive_down,
        )
    )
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
    method: &str,
    extrapolate: &str,
    ssh: Option<&Bound<'py, PyAny>>,
    cs: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] hc: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u8)] vtransform: u8,
    positive_down: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    let method_lc = method.trim().to_ascii_lowercase();
    let (depth_method, conservative) = match method_lc.as_str() {
        "conservative" => (OceanDepthMethod::Linear, true),
        other => (parse_depth_method(other)?, false),
    };
    let extrap_mode = parse_extrapolate(extrapolate)?;
    let use_f32 = is_f32_ndarray(py, values)
        && (is_1d_ndarray(src_z) || is_f32_ndarray(py, src_z))
        && is_f32_ndarray(py, bathymetry)
        && ssh.is_none_or(|o| is_f32_ndarray(py, o));

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: FfiFloat>(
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
    ) -> PyResult<Bound<'py, PyAny>> {
        let v_buf = borrow_nd_c::<T>(py, values, "array", T::DTYPE_NAME)?;
        let v_shape = v_buf.shape();
        let (ax, leading, nlev, trailing, n_outer, n_inner) = split_vertical_axis(v_shape, axis)?;

        let expected_sz = if conservative { nlev + 1 } else { nlev };
        let sz_buf = borrow_nd_c::<T>(py, src_z, "array", T::DTYPE_NAME)?;
        let (sz_layout, _) =
            classify_strided_layout(&sz_buf, leading, Some(expected_sz), trailing, "src_z")?;

        let s_buf = borrow_1d::<T>(py, s_levels, "s_levels", T::DTYPE_NAME)?;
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

        let bathy_buf = borrow_nd_c::<T>(py, bathymetry, "array", T::DTYPE_NAME)?;
        let bathy_layout = classify_surface_layout(&bathy_buf, leading, trailing, "bathymetry")?;

        let ssh_buf = borrow_opt_nd_c::<T>(py, ssh, "array", T::DTYPE_NAME)?;
        let ssh_layout = classify_opt_surface(&ssh_buf, leading, trailing, "ssh")?;

        let cs_buf = cs
            .map(|obj| borrow_1d::<T>(py, obj, "cs", T::DTYPE_NAME))
            .transpose()?;
        let cs_sl = cs_buf.as_ref().map(|b| b.as_slice());

        let mut out_shape = v_shape.to_vec();
        out_shape[ax] = nout;
        let v_sl = v_buf.as_slice();

        let out = detach_scoped(py, || {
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

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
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
        )
    )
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
    method: &str,
    inversion_mode: &str,
    extrapolate: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let depth_method = parse_depth_method(method)?;
    let inv_mode = parse_inversion_mode(inversion_mode)?;
    let extrap_mode = parse_extrapolate(extrapolate)?;
    let use_f32 = is_f32_ndarray(py, values)
        && is_f32_ndarray(py, density)
        && (is_1d_ndarray(target_sigma) || is_f32_ndarray(py, target_sigma));

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: FfiFloat>(
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        density: &Bound<'py, PyAny>,
        target_sigma: &Bound<'py, PyAny>,
        axis: isize,
        method: OceanDepthMethod,
        inversion_mode: IsopycnalInversionMode,
        extrapolate: OceanExtrapolateMode,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v_buf = borrow_nd_c::<T>(py, values, "array", T::DTYPE_NAME)?;
        let d_buf = borrow_nd_c::<T>(py, density, "array", T::DTYPE_NAME)?;
        let ts_buf = borrow_nd_c::<T>(py, target_sigma, "array", T::DTYPE_NAME)?;

        // Anchor the full multidimensional shape on whichever of `values` / `density` has higher rank.
        // This allows zero-copy remapping of 1D `deptht(nlev,)` against 3D/4D `density(...)`!
        let base_shape = if d_buf.shape().len() >= v_buf.shape().len() {
            d_buf.shape()
        } else {
            v_buf.shape()
        };
        let (ax, leading, nlev, trailing, n_outer, n_inner) =
            split_vertical_axis(base_shape, axis)?;

        let (v_layout, _) =
            classify_strided_layout(&v_buf, leading, Some(nlev), trailing, "values")?;
        let (d_layout, _) =
            classify_strided_layout(&d_buf, leading, Some(nlev), trailing, "density")?;
        let (ts_layout, nout) =
            classify_strided_layout(&ts_buf, leading, None, trailing, "target_sigma")?;

        let mut out_shape = base_shape.to_vec();
        out_shape[ax] = nout;

        let out = detach_scoped(py, || {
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

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            values,
            density,
            target_sigma,
            axis,
            depth_method,
            inv_mode,
            extrap_mode,
        )
    )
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] hc: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_u8)] vtransform: u8,
    positive_down: bool,
    #[pyo3(from_py_with = crate::ffi::extract_strict_isize)] axis: isize,
) -> PyResult<Bound<'py, PyAny>> {
    let use_f32 = is_f32_ndarray(py, bathymetry) && ssh.is_none_or(|o| is_f32_ndarray(py, o));

    #[allow(clippy::too_many_arguments)]
    fn run_typed<'py, T: FfiFloat>(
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
        let s_buf = borrow_1d::<T>(py, s_levels, "s_levels", T::DTYPE_NAME)?;
        let bathy_buf = borrow_nd_c::<T>(py, bathymetry, "array", T::DTYPE_NAME)?;
        let ssh_buf = borrow_opt_nd_c::<T>(py, ssh, "array", T::DTYPE_NAME)?;
        let cs_buf = cs
            .map(|obj| borrow_1d::<T>(py, obj, "cs", T::DTYPE_NAME))
            .transpose()?;

        let horiz_shape: Vec<usize> = match ssh_buf.as_ref() {
            Some(z) => {
                let bs = bathy_buf.shape();
                let zs = z.shape();
                if zs.len() > bs.len() {
                    zs.to_vec()
                } else if bs.len() > zs.len() {
                    bs.to_vec()
                } else {
                    bs.iter()
                        .zip(zs.iter())
                        .map(|(&a, &b)| if a == 1 { b } else { a })
                        .collect()
                }
            }
            None => bathy_buf.shape().to_vec(),
        };
        let out_ndim = horiz_shape.len() + 1;
        let ax = normalize_axis(axis, out_ndim, "vertical interpolation")?;
        let leading = &horiz_shape[..ax];
        let trailing = &horiz_shape[ax..];
        let n_outer = prod(leading);
        let n_inner = prod(trailing);

        let bathy_layout = classify_surface_layout(&bathy_buf, leading, trailing, "bathymetry")?;
        let ssh_layout = classify_opt_surface(&ssh_buf, leading, trailing, "ssh")?;

        let s_sl = s_buf.as_slice();
        let cs_sl = cs_buf.as_ref().map(|b| b.as_slice());

        let mut out_shape = Vec::with_capacity(out_ndim);
        out_shape.extend_from_slice(leading);
        out_shape.push(s_sl.len());
        out_shape.extend_from_slice(trailing);

        let out = detach_scoped(py, || {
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

    dispatch_f32_f64!(
        use_f32,
        run_typed,
        (
            py,
            s_levels,
            bathymetry,
            ssh,
            cs,
            hc,
            vtransform,
            positive_down,
            axis,
        )
    )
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
