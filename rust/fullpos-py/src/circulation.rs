//! PyO3 bindings for `column_cumsum`, multi-grid `mass_streamfunction`, continuity
//! `vertical_velocity`, and zero-3D `Streaming*Accumulator` classes (`fullpos-vertical`).

use fullpos_horizontal::{global_nabla_cache, FeMesh, NablaGrid};
use fullpos_vertical::{
    column_cumsum_strided_with_constants, mass_streamfunction_hybrid,
    mass_streamfunction_pressure_1d, vertical_velocity_strided, vertical_velocity_strided_fused,
    BelowSurfacePolicy, ColumnCumsumConfig, CumsumDirection, FusedUGradLnps, LevelLocation,
    MsfAxis, MsfHorizontalMap, StreamingAccumulator, StreamingColumnCumsumState,
    StreamingMassStreamfunctionState, StreamingVerticalVelocityState, VerticalVelocityConfig,
    VerticalVelocityOutput, ZeroAllocFloat, DEFAULT_EARTH_RADIUS,
};
use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::constants::extract_constants;
use crate::ffi::{
    dispatch_f32_f64, extract_opt_1d_f64, extract_req_nonneg_usize, mem_est_to_pydict, FfiFloat,
};
use crate::vertical_io::{
    extract_1d, extract_bound_arg, extract_ps_optional, extract_ps_required,
    extract_values_2d_or_3d, extract_vertical_coord, is_f32_values, resolve_coord_kind, run_coord,
    validate_matching_shape, vec_to_collapsed_pyarray, vec_to_vertical_pyarray, Buf1D, Buf2Or3D,
    CoordKind,
};
use crate::{detach_scoped, error_to_py, extract_truthy};

fn parse_direction(raw: &str) -> PyResult<CumsumDirection> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "top_down" | "top-down" | "topdown" | "down" => Ok(CumsumDirection::TopDown),
        "bottom_up" | "bottom-up" | "bottomup" | "up" => Ok(CumsumDirection::BottomUp),
        other => Err(PyValueError::new_err(format!(
            "unsupported direction {other:?}; expected 'top_down' or 'bottom_up'"
        ))),
    }
}

fn parse_level_location(raw: &str) -> PyResult<LevelLocation> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "full" | "full_levels" | "center" | "centers" => Ok(LevelLocation::Full),
        "half" | "half_levels" | "interface" | "interfaces" => Ok(LevelLocation::Half),
        other => Err(PyValueError::new_err(format!(
            "unsupported level_location {other:?}; expected 'full' or 'half'"
        ))),
    }
}

fn parse_msf_axis(raw: &str) -> PyResult<MsfAxis> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "meridional" | "lat" | "latitude" | "hadley" => Ok(MsfAxis::Meridional),
        "zonal" | "lon" | "longitude" | "walker" => Ok(MsfAxis::Zonal),
        other => Err(PyValueError::new_err(format!(
            "unsupported axis {other:?}; expected 'meridional' or 'zonal'"
        ))),
    }
}

fn parse_below_surface(raw: &str) -> PyResult<BelowSurfacePolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mask" | "nan" => Ok(BelowSurfacePolicy::Mask),
        "clamp" | "extrapolate" => Ok(BelowSurfacePolicy::Clamp),
        "zero" => Ok(BelowSurfacePolicy::Zero),
        other => Err(PyValueError::new_err(format!(
            "unsupported below_surface policy {other:?}; expected 'mask', 'clamp', or 'zero'"
        ))),
    }
}

fn parse_vvel_output(raw: &str) -> PyResult<VerticalVelocityOutput> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "omega" => Ok(VerticalVelocityOutput::Omega),
        "w" => Ok(VerticalVelocityOutput::W),
        "sigma_dot" | "sigmadot" | "eta_dot" | "etadot" => Ok(VerticalVelocityOutput::SigmaDot),
        other => Err(PyValueError::new_err(format!(
            "unsupported output {other:?}; expected 'omega', 'w', or 'sigma_dot'"
        ))),
    }
}

fn parse_dtype_is_f32(dtype: &str) -> PyResult<bool> {
    match dtype.trim().to_ascii_lowercase().as_str() {
        "float32" | "f32" => Ok(true),
        "float64" | "f64" => Ok(false),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype {other:?}; expected 'float32' or 'float64'"
        ))),
    }
}

fn dict_req<'py>(dict: &Bound<'py, PyDict>, key: &str, ctx: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("{ctx} requires '{key}'")))
}

fn dict_bool_or(dict: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match dict.get_item(key)?.filter(|v| !v.is_none()) {
        Some(v) => v.is_truthy(),
        None => Ok(default),
    }
}

fn extract_opt_values<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    expected: (bool, usize, usize, usize),
) -> PyResult<Option<Buf2Or3D<'py, T>>> {
    obj.filter(|v| !v.is_none())
        .map(|o| {
            let (is_3d, n_outer, nlev, n_inner, buf) =
                extract_values_2d_or_3d::<T>(py, o, name, T::DTYPE_NAME)?;
            validate_matching_shape(
                name, expected.0, expected.1, expected.2, expected.3, is_3d, n_outer, nlev, n_inner,
            )?;
            Ok(buf)
        })
        .transpose()
}

fn extract_hybrid_inputs<'py>(
    py: Python<'py>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    ncol: usize,
) -> PyResult<(Buf1D<'py, f64>, Buf1D<'py, f64>, Buf1D<'py, f64>)> {
    let ak_obj =
        ak.ok_or_else(|| PyValueError::new_err("ak is required for hybrid coordinates"))?;
    let bk_obj =
        bk.ok_or_else(|| PyValueError::new_err("bk is required for hybrid coordinates"))?;
    Ok((
        extract_1d::<f64>(py, ak_obj, "ak", "float64")?,
        extract_1d::<f64>(py, bk_obj, "bk", "float64")?,
        extract_ps_required(py, ps, ncol)?,
    ))
}

fn extract_pressure_1d_and_ps<'py>(
    py: Python<'py>,
    kind: &CoordKind,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    ncol: usize,
) -> PyResult<(bool, Buf1D<'py, f64>, Option<Buf1D<'py, f64>>)> {
    let is_full = matches!(kind, CoordKind::FullPressures);
    let p_obj = if is_full { p_full } else { p_half }.ok_or_else(|| {
        PyValueError::new_err(if is_full {
            "p_full is required for full-pressure coordinates"
        } else {
            "p_half is required for half-pressure coordinates"
        })
    })?;
    let p_b = extract_1d::<f64>(py, p_obj, "pressure", "float64")?;
    let ps_opt = extract_ps_optional(py, ps, ncol)?;
    Ok((is_full, p_b, ps_opt))
}

#[allow(clippy::too_many_arguments)]
fn parse_msf_horizontal_map(
    py: Python<'_>,
    spec: &Bound<'_, PyDict>,
    axis: MsfAxis,
    lat_min_deg: f64,
    lat_max_deg: f64,
    n_bins: Option<usize>,
    bin_edges: Option<&Bound<'_, PyAny>>,
    radius: f64,
) -> PyResult<MsfHorizontalMap> {
    let kind_str: String = dict_req(spec, "kind", "grid_spec")?.extract()?;
    let bin_edges_buf = extract_opt_1d_f64(py, bin_edges, "bin_edges")?;
    let bin_edges_s = bin_edges_buf.as_ref().map(Buf1D::as_slice);

    let kind_norm = kind_str.trim().to_ascii_lowercase();
    match kind_norm.as_str() {
        "regular_2d" => {
            let lats = extract_1d::<f64>(
                py,
                &dict_req(spec, "lats_deg", "regular_2d")?,
                "lats_deg",
                "float64",
            )?;
            let lons = extract_1d::<f64>(
                py,
                &dict_req(spec, "lons_deg", "regular_2d")?,
                "lons_deg",
                "float64",
            )?;
            let lat_bounds = extract_opt_1d_f64(
                py,
                spec.get_item("lat_bounds_deg")?.as_ref(),
                "lat_bounds_deg",
            )?;
            MsfHorizontalMap::from_regular_2d(
                lats.as_slice(),
                lons.as_slice(),
                axis,
                lat_min_deg,
                lat_max_deg,
                radius,
                lat_bounds.as_ref().map(Buf1D::as_slice),
            )
            .map_err(error_to_py)
        }
        "reduced_gaussian" => {
            let lats = extract_1d::<f64>(
                py,
                &dict_req(spec, "lats_deg", "reduced_gaussian")?,
                "lats_deg",
                "float64",
            )?;
            let pl_i64 = extract_1d::<i64>(
                py,
                &dict_req(spec, "pl", "reduced_gaussian")?,
                "pl",
                "int64",
            )?;
            let mut pl = Vec::with_capacity(pl_i64.as_slice().len());
            for (r, &v) in pl_i64.as_slice().iter().enumerate() {
                if v <= 0 {
                    return Err(PyValueError::new_err(format!("pl[{r}] must be positive")));
                }
                pl.push(v as usize);
            }
            let lat_bounds = extract_opt_1d_f64(
                py,
                spec.get_item("lat_bounds_deg")?.as_ref(),
                "lat_bounds_deg",
            )?;
            MsfHorizontalMap::from_reduced_gaussian(
                lats.as_slice(),
                &pl,
                axis,
                lat_min_deg,
                lat_max_deg,
                bin_edges_s,
                n_bins,
                radius,
                lat_bounds.as_ref().map(Buf1D::as_slice),
            )
            .map_err(error_to_py)
        }
        "area_binned" => {
            let lats = extract_1d::<f64>(
                py,
                &dict_req(spec, "lats_deg", "area_binned")?,
                "lats_deg",
                "float64",
            )?;
            let lons = extract_1d::<f64>(
                py,
                &dict_req(spec, "lons_deg", "area_binned")?,
                "lons_deg",
                "float64",
            )?;
            let areas = extract_1d::<f64>(
                py,
                &dict_req(spec, "cell_areas_sr", "area_binned")?,
                "cell_areas_sr",
                "float64",
            )?;
            let is_global = dict_bool_or(spec, "is_global", true)?;
            MsfHorizontalMap::from_area_binned(
                lats.as_slice(),
                lons.as_slice(),
                areas.as_slice(),
                axis,
                bin_edges_s,
                n_bins,
                lat_min_deg,
                lat_max_deg,
                is_global,
                radius,
            )
            .map_err(error_to_py)
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported grid_spec kind {other:?}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_column_cumsum<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    kind: &CoordKind,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    cfg: ColumnCumsumConfig,
    tc: &fullpos_vertical::ThermodynamicConstants,
) -> PyResult<Bound<'py, PyAny>> {
    let (is_3d, n_outer, nlev, n_inner, val_buf) =
        extract_values_2d_or_3d::<T>(py, values, "values", T::DTYPE_NAME)?;
    let out_nlev = match cfg.level_location {
        LevelLocation::Full => nlev,
        LevelLocation::Half => nlev + 1,
    };
    let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
    let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;
    let val_s = val_buf.as_slice();
    let pt_s = pt_buf.as_spec();
    let pb_s = pb_buf.as_spec();
    let coord_data = extract_vertical_coord(
        py, kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, true, true,
    )?;
    let out: Vec<T> = run_coord!(py, &coord_data, |c| {
        column_cumsum_strided_with_constants::<T, _>(
            val_s, n_outer, nlev, n_inner, c, pt_s, pb_s, cfg, tc,
        )
    })?;
    vec_to_vertical_pyarray(py, out, is_3d, n_outer, out_nlev, n_inner)
}

/// Cumulative pressure-weighted vertical column integral (`column_cumsum`).
#[pyfunction]
#[pyo3(signature = (
    values,
    *,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    p_top=None,
    p_bottom=None,
    direction="top_down",
    level_location="full",
    divide_by_g=None,
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn column_cumsum<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    p_top: Option<&Bound<'py, PyAny>>,
    p_bottom: Option<&Bound<'py, PyAny>>,
    direction: &str,
    level_location: &str,
    divide_by_g: Option<&Bound<'py, PyAny>>,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let dir = parse_direction(direction)?;
    let loc = parse_level_location(level_location)?;
    let cfg = ColumnCumsumConfig {
        direction: dir,
        level_location: loc,
        divide_by_g: extract_truthy(divide_by_g, true)?,
        skipna: extract_truthy(skipna, false)?,
    };
    dispatch_f32_f64!(
        is_f32_values(py, values),
        run_column_cumsum,
        (py, values, &kind, p_half, p_full, ak, bk, ps, p_top, p_bottom, cfg, &tc)
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mass_streamfunction_native<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    wind: &Bound<'py, PyAny>,
    kind: &CoordKind,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    is_3d: bool,
    n_outer: usize,
    nlev: usize,
    hmap: &MsfHorizontalMap,
    ps_s: Option<&[f64]>,
    targets_s: Option<&[f64]>,
    bw_s: Option<&[f64]>,
    bs_policy: BelowSurfacePolicy,
    skipna_b: bool,
    tc: &fullpos_vertical::ThermodynamicConstants,
) -> PyResult<Bound<'py, PyTuple>> {
    let (_, _, _, _, w_buf) = extract_values_2d_or_3d::<T>(py, wind, "wind", T::DTYPE_NAME)?;
    let w_s = w_buf.as_slice();
    let n_axis = hmap.n_axis();
    let axis_coords = hmap.axis_coords_deg().to_vec();
    let out_nlev;
    let out_vec: Vec<f64> = match kind {
        CoordKind::Hybrid => {
            let ak_obj =
                ak.ok_or_else(|| PyValueError::new_err("ak is required for hybrid coordinates"))?;
            let bk_obj =
                bk.ok_or_else(|| PyValueError::new_err("bk is required for hybrid coordinates"))?;
            let ak_b = extract_1d::<f64>(py, ak_obj, "ak", "float64")?;
            let bk_b = extract_1d::<f64>(py, bk_obj, "bk", "float64")?;
            let ps_req = ps_s.ok_or_else(|| {
                PyValueError::new_err("surface_pressure (ps) is required for hybrid coordinates")
            })?;
            let tgt_s = targets_s.ok_or_else(|| {
                PyValueError::new_err("target_pressures is required for hybrid mass_streamfunction")
            })?;
            out_nlev = tgt_s.len();
            let ak_s = ak_b.as_slice();
            let bk_s = bk_b.as_slice();
            detach_scoped(py, || {
                mass_streamfunction_hybrid::<T>(
                    w_s, n_outer, nlev, hmap, ak_s, bk_s, ps_req, tgt_s, bs_policy, skipna_b, bw_s,
                    tc,
                )
            })
            .map_err(error_to_py)?
        }
        CoordKind::HalfPressures | CoordKind::FullPressures => {
            let is_full = matches!(kind, CoordKind::FullPressures);
            let p_obj = if is_full { p_full } else { p_half }.ok_or_else(|| {
                PyValueError::new_err(if is_full {
                    "p_full is required for full-pressure coordinates"
                } else {
                    "p_half is required for half-pressure coordinates"
                })
            })?;
            let p_b = extract_1d::<f64>(py, p_obj, "pressure", "float64")?;
            let p_s = p_b.as_slice();
            out_nlev = targets_s.map_or(nlev, <[f64]>::len);
            detach_scoped(py, || {
                mass_streamfunction_pressure_1d::<T, f64>(
                    w_s, n_outer, nlev, hmap, p_s, is_full, ps_s, targets_s, bs_policy, skipna_b,
                    bw_s, tc,
                )
            })
            .map_err(error_to_py)?
        }
    };
    let psi_arr = if is_3d {
        vec_to_vertical_pyarray(py, out_vec, true, n_outer, out_nlev, n_axis)?
    } else {
        vec_to_vertical_pyarray(py, out_vec, false, out_nlev, n_axis, 1)?
    };
    let ax_arr = PyArray1::from_vec(py, axis_coords).into_any();
    PyTuple::new(py, [psi_arr, ax_arr])
}

/// Multi-grid overturning mass streamfunction (`mass_streamfunction_native`).
#[pyfunction]
#[pyo3(signature = (
    wind,
    *,
    grid_spec,
    ak=None,
    bk=None,
    p_half=None,
    p_full=None,
    ps=None,
    target_pressures=None,
    axis="meridional",
    lat_min=-5.0,
    lat_max=5.0,
    n_bins=None,
    bin_edges=None,
    radius=DEFAULT_EARTH_RADIUS,
    below_surface="mask",
    skipna=None,
    barotropic_wind=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn mass_streamfunction_native<'py>(
    py: Python<'py>,
    wind: &Bound<'py, PyAny>,
    grid_spec: &Bound<'py, PyDict>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    target_pressures: Option<&Bound<'py, PyAny>>,
    axis: &str,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lat_min: f64,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lat_max: f64,
    n_bins: Option<crate::ffi::StrictUsize>,
    bin_edges: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] radius: f64,
    below_surface: &str,
    skipna: Option<&Bound<'py, PyAny>>,
    barotropic_wind: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let n_bins = n_bins.map(|v| v.0);
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let msf_axis = parse_msf_axis(axis)?;
    let bs_policy = parse_below_surface(below_surface)?;
    let skipna_b = extract_truthy(skipna, false)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let hmap = parse_msf_horizontal_map(
        py, grid_spec, msf_axis, lat_min, lat_max, n_bins, bin_edges, radius,
    )?;

    let targets_buf = extract_opt_1d_f64(py, target_pressures, "target_pressures")?;

    let (is_3d, n_outer, nlev, n_inner) = {
        let untyped = wind.cast::<PyUntypedArray>().ok();
        if let Some(u) = untyped {
            let s = u.shape();
            match s.len() {
                2 => (false, 1_usize, s[0], s[1]),
                3 => (true, s[0], s[1], s[2]),
                _ => {
                    return Err(PyValueError::new_err(
                        "wind must be 2D (nlev, npoints) or 3D (n_outer, nlev, npoints)",
                    ))
                }
            }
        } else {
            return Err(PyValueError::new_err(
                "wind must be a 2D (nlev, npoints) or 3D (n_outer, nlev, npoints) array",
            ));
        }
    };
    if n_inner != hmap.npoints() {
        return Err(PyValueError::new_err(format!(
            "wind horizontal size {n_inner} does not match grid npoints {}",
            hmap.npoints()
        )));
    }
    let total_cols = n_outer * n_inner;
    let ps_opt = extract_ps_optional(py, ps, total_cols)?;
    let bw_opt = extract_opt_1d_f64(py, barotropic_wind, "barotropic_wind")?;
    if let Some(ref b) = bw_opt {
        if b.as_slice().len() != total_cols {
            return Err(PyValueError::new_err(format!(
                "barotropic_wind length {} does not match {total_cols}",
                b.as_slice().len()
            )));
        }
    }

    let ps_s = ps_opt.as_ref().map(Buf1D::as_slice);
    let targets_s = targets_buf.as_ref().map(Buf1D::as_slice);
    let bw_s = bw_opt.as_ref().map(Buf1D::as_slice);
    dispatch_f32_f64!(
        is_f32_values(py, wind),
        run_mass_streamfunction_native,
        (
            py, wind, &kind, ak, bk, p_half, p_full, is_3d, n_outer, nlev, &hmap, ps_s, targets_s,
            bw_s, bs_policy, skipna_b, &tc,
        )
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn extract_fused_ugrad_args<'py, T: FfiFloat>(
    py: Python<'py>,
    fused_args: [Option<&Bound<'py, PyAny>>; 4],
    has_ug: bool,
    expected: (bool, usize, usize, usize),
    ug_name: &str,
) -> PyResult<
    Option<(
        Buf2Or3D<'py, T>,
        Buf2Or3D<'py, T>,
        Buf1D<'py, f64>,
        Buf1D<'py, f64>,
    )>,
> {
    let [fu, fv, fgx, fgy] = fused_args;
    let fused_given = [fu, fv, fgx, fgy].iter().filter(|a| a.is_some()).count();
    if fused_given == 0 {
        return Ok(None);
    }
    if fused_given != 4 {
        return Err(PyValueError::new_err(
            "u, v, grad_lnps_x and grad_lnps_y must be provided together",
        ));
    }
    if has_ug {
        return Err(PyValueError::new_err(format!(
            "{ug_name} cannot be combined with u, v, grad_lnps_x and grad_lnps_y"
        )));
    }
    let msg = "u, v, grad_lnps_x and grad_lnps_y must be provided together";
    let (Some(u_b), Some(v_b), Some(gx_b), Some(gy_b)) = (
        extract_opt_values::<T>(py, fu, "u", expected)?,
        extract_opt_values::<T>(py, fv, "v", expected)?,
        extract_opt_1d_f64(py, fgx, "grad_lnps_x")?,
        extract_opt_1d_f64(py, fgy, "grad_lnps_y")?,
    ) else {
        return Err(PyValueError::new_err(msg));
    };
    Ok(Some((u_b, v_b, gx_b, gy_b)))
}

fn run_vertical_velocity<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
    div: &Bound<'py, PyAny>,
    u_grad_lnps: Option<&Bound<'py, PyAny>>,
    fused_args: [Option<&Bound<'py, PyAny>>; 4],
    dlnps_dt: Option<&Bound<'py, PyAny>>,
    temperature: Option<&Bound<'py, PyAny>>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    kind: &CoordKind,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    cfg: VerticalVelocityConfig,
    tc: &fullpos_vertical::ThermodynamicConstants,
) -> PyResult<Bound<'py, PyAny>> {
    let (is_3d, n_outer, nlev, n_inner, div_buf) =
        extract_values_2d_or_3d::<T>(py, div, "div", T::DTYPE_NAME)?;
    let expected = (is_3d, n_outer, nlev, n_inner);
    let out_nlev = match cfg.level_location {
        LevelLocation::Full => nlev,
        LevelLocation::Half => nlev + 1,
    };
    let ug_buf = extract_opt_values::<T>(py, u_grad_lnps, "u_grad_lnps", expected)?;
    let fused_bufs =
        extract_fused_ugrad_args::<T>(py, fused_args, ug_buf.is_some(), expected, "u_grad_lnps")?;
    let dt_buf = extract_opt_1d_f64(py, dlnps_dt, "dlnps_dt")?;
    let t_buf = extract_opt_values::<T>(py, temperature, "temperature", expected)?;
    let q_buf = extract_opt_values::<T>(py, specific_humidity, "specific_humidity", expected)?;
    let div_s = div_buf.as_slice();
    let ug_s = ug_buf.as_ref().map(Buf2Or3D::as_slice);
    let dt_s = dt_buf.as_ref().map(Buf1D::as_slice);
    let t_s = t_buf.as_ref().map(Buf2Or3D::as_slice);
    let q_s = q_buf.as_ref().map(Buf2Or3D::as_slice);
    let coord_data = extract_vertical_coord(
        py, kind, p_half, p_full, ak, bk, ps, is_3d, n_outer, nlev, n_inner, false, true,
    )?;
    let fused_s = match &fused_bufs {
        Some((u, v, gx, gy)) => Some(FusedUGradLnps {
            u: u.as_slice(),
            v: v.as_slice(),
            grad_lnps_x: gx.as_slice(),
            grad_lnps_y: gy.as_slice(),
        }),
        _ => None,
    };
    let out: Vec<T> = run_coord!(f64_only, py, &coord_data, |c| {
        match fused_s {
            Some(f) => vertical_velocity_strided_fused::<T, _>(
                div_s, f, dt_s, t_s, q_s, n_outer, nlev, n_inner, c, cfg, tc,
            ),
            None => vertical_velocity_strided::<T, _>(
                div_s, ug_s, dt_s, t_s, q_s, n_outer, nlev, n_inner, c, cfg, tc,
            ),
        }
    })?;
    vec_to_vertical_pyarray(py, out, is_3d, n_outer, out_nlev, n_inner)
}

/// Continuity-based vertical velocity (`omega`, `w`, or `sigma_dot`) built atop `column_cumsum`.
#[pyfunction]
#[pyo3(signature = (
    div,
    *,
    u_grad_lnps=None,
    u=None,
    v=None,
    grad_lnps_x=None,
    grad_lnps_y=None,
    dlnps_dt=None,
    temperature=None,
    specific_humidity=None,
    p_half=None,
    p_full=None,
    ak=None,
    bk=None,
    ps=None,
    output="omega",
    level_location="full",
    skipna=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn vertical_velocity_continuity<'py>(
    py: Python<'py>,
    div: &Bound<'py, PyAny>,
    u_grad_lnps: Option<&Bound<'py, PyAny>>,
    u: Option<&Bound<'py, PyAny>>,
    v: Option<&Bound<'py, PyAny>>,
    grad_lnps_x: Option<&Bound<'py, PyAny>>,
    grad_lnps_y: Option<&Bound<'py, PyAny>>,
    dlnps_dt: Option<&Bound<'py, PyAny>>,
    temperature: Option<&Bound<'py, PyAny>>,
    specific_humidity: Option<&Bound<'py, PyAny>>,
    p_half: Option<&Bound<'py, PyAny>>,
    p_full: Option<&Bound<'py, PyAny>>,
    ak: Option<&Bound<'py, PyAny>>,
    bk: Option<&Bound<'py, PyAny>>,
    ps: Option<&Bound<'py, PyAny>>,
    output: &str,
    level_location: &str,
    skipna: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
    let out_kind = parse_vvel_output(output)?;
    let loc = parse_level_location(level_location)?;
    let tc = extract_constants(py, constants)?.unwrap_or_default();
    let cfg = VerticalVelocityConfig {
        output: out_kind,
        level_location: loc,
        skipna: extract_truthy(skipna, false)?,
    };
    dispatch_f32_f64!(
        is_f32_values(py, div),
        run_vertical_velocity,
        (
            py,
            div,
            u_grad_lnps,
            [u, v, grad_lnps_x, grad_lnps_y],
            dlnps_dt,
            temperature,
            specific_humidity,
            &kind,
            p_half,
            p_full,
            ak,
            bk,
            ps,
            cfg,
            &tc,
        )
    )
}

macro_rules! impl_streaming_pymethods {
    ($ty:ty, getters: [$($getter:ident),* $(,)?], { $($custom:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($custom)*

            #[pyo3(signature = (chunk_levels=1))]
            fn estimate_memory_bytes<'py>(
                &self,
                py: Python<'py>,
                #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] chunk_levels: usize,
            ) -> PyResult<Bound<'py, PyDict>> {
                let est = self
                    .inner
                    .estimate_memory_bytes(chunk_levels)
                    .map_err(error_to_py)?;
                mem_est_to_pydict(py, est)
            }

            fn reset(&mut self) {
                self.inner.reset();
            }

            $(
                #[getter]
                fn $getter(&self) -> usize {
                    self.inner.$getter()
                }
            )*
        }
    };
}

/// Zero-3D cross-chunk cumulative vertical integration accumulator.
#[pyclass(name = "StreamingColumnCumsumAccumulator")]
pub struct PyStreamingColumnCumsumAccumulator {
    inner: StreamingColumnCumsumState,
    is_3d: bool,
    is_f32: bool,
}

impl PyStreamingColumnCumsumAccumulator {
    fn update_typed<'py, T: FfiFloat + ZeroAllocFloat>(
        &mut self,
        py: Python<'py>,
        chunk: &Bound<'py, PyAny>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (in_3d, n_outer, chunk_levels, n_inner, buf) =
            extract_values_2d_or_3d::<T>(py, chunk, "chunk", T::DTYPE_NAME)?;
        if in_3d != self.is_3d || n_outer != self.inner.n_outer() || n_inner != self.inner.n_inner()
        {
            return Err(PyValueError::new_err(format!(
                "chunk shape ({n_outer}, {chunk_levels}, {n_inner}) does not match accumulator ({}, ..., {})",
                self.inner.n_outer(),
                self.inner.n_inner()
            )));
        }
        let out_nlev = self.inner.next_chunk_output_levels(chunk_levels);
        let s = buf.as_slice();
        let out = detach_scoped(py, || {
            self.inner
                .update_chunk::<T>(s, chunk_levels, k_start, k_stop)
        })
        .map_err(error_to_py)?;
        vec_to_vertical_pyarray(py, out, self.is_3d, n_outer, out_nlev, n_inner)
    }

    fn update_dispatch<'py>(
        &mut self,
        py: Python<'py>,
        chunk: &Bound<'py, PyAny>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let promote = self.is_f32 && !is_f32_values(py, chunk);
        let is_f32 = self.is_f32 && !promote;
        let out = dispatch_f32_f64!(is_f32, |T| self
            .update_typed::<T>(py, chunk, k_start, k_stop))?;
        if promote {
            self.is_f32 = false;
            self.inner.set_input_is_f32(false);
        }
        Ok(out)
    }
}

impl_streaming_pymethods!(
    PyStreamingColumnCumsumAccumulator,
    getters: [steps_done, nlev],
    {
        #[new]
        #[pyo3(signature = (
            n_outer,
            nlev,
            n_inner=1,
            *,
            p_half=None,
            p_full=None,
            ak=None,
            bk=None,
            ps=None,
            p_top=None,
            p_bottom=None,
            direction="top_down",
            level_location="full",
            divide_by_g=true,
            skipna=false,
            dtype="float64",
            is_3d=true,
            constants=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            py: Python<'_>,
            n_outer: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] n_inner: usize,
            p_half: Option<&Bound<'_, PyAny>>,
            p_full: Option<&Bound<'_, PyAny>>,
            ak: Option<&Bound<'_, PyAny>>,
            bk: Option<&Bound<'_, PyAny>>,
            ps: Option<&Bound<'_, PyAny>>,
            p_top: Option<&Bound<'_, PyAny>>,
            p_bottom: Option<&Bound<'_, PyAny>>,
            direction: &str,
            level_location: &str,
            divide_by_g: bool,
            skipna: bool,
            dtype: &str,
            is_3d: bool,
            constants: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
    let n_outer = n_outer.0;
    let nlev = nlev.0;
            let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
            let cfg = ColumnCumsumConfig {
                direction: parse_direction(direction)?,
                level_location: parse_level_location(level_location)?,
                divide_by_g,
                skipna,
            };
            let tc = extract_constants(py, constants)?.unwrap_or_default();
            let is_f32 = parse_dtype_is_f32(dtype)?;
            let ncol = n_outer * n_inner;
            let pt_buf = extract_bound_arg(py, p_top, is_3d, n_outer, n_inner, "p_top")?;
            let pb_buf = extract_bound_arg(py, p_bottom, is_3d, n_outer, n_inner, "p_bottom")?;

            let state = match kind {
                CoordKind::Hybrid => {
                    let (ak_b, bk_b, ps_b) = extract_hybrid_inputs(py, ak, bk, ps, ncol)?;
                    StreamingColumnCumsumState::new_hybrid(
                        n_outer,
                        nlev,
                        n_inner,
                        ak_b.as_slice(),
                        bk_b.as_slice(),
                        ps_b.as_slice(),
                        pt_buf.as_spec(),
                        pb_buf.as_spec(),
                        cfg,
                        tc,
                    )
                    .map_err(error_to_py)?
                }
                CoordKind::HalfPressures | CoordKind::FullPressures => {
                    let (is_full, p_b, ps_opt) =
                        extract_pressure_1d_and_ps(py, &kind, p_half, p_full, ps, ncol)?;
                    StreamingColumnCumsumState::new_pressure_1d(
                        n_outer,
                        nlev,
                        n_inner,
                        p_b.as_slice(),
                        is_full,
                        ps_opt.as_ref().map(Buf1D::as_slice),
                        pt_buf.as_spec(),
                        pb_buf.as_spec(),
                        cfg,
                        tc,
                    )
                    .map_err(error_to_py)?
                }
            }
            .with_input_is_f32(is_f32);

            Ok(Self {
                inner: state,
                is_3d,
                is_f32,
            })
        }

        #[pyo3(signature = (chunk, *, k_start=None, k_stop=None))]
        fn update<'py>(
            &mut self,
            py: Python<'py>,
            chunk: &Bound<'py, PyAny>,
            k_start: Option<crate::ffi::StrictUsize>,
            k_stop: Option<crate::ffi::StrictUsize>,
        ) -> PyResult<Bound<'py, PyAny>> {
    let k_start = k_start.map(|v| v.0);
    let k_stop = k_stop.map(|v| v.0);
            self.update_dispatch(py, chunk, k_start, k_stop)
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyAny>> {
            if self.is_f32 {
                let out = self
                    .inner
                    .finalize_with_consume::<f32>(consume)
                    .map_err(error_to_py)?;
                vec_to_collapsed_pyarray(
                    py,
                    out,
                    self.is_3d,
                    self.inner.n_outer(),
                    self.inner.n_inner(),
                )
            } else {
                let out = self
                    .inner
                    .finalize_f64_with_consume(consume)
                    .map_err(error_to_py)?;
                vec_to_collapsed_pyarray(
                    py,
                    out,
                    self.is_3d,
                    self.inner.n_outer(),
                    self.inner.n_inner(),
                )
            }
        }
    }
);

/// Zero-3D cross-chunk multi-grid overturning mass streamfunction accumulator.
#[pyclass(name = "StreamingMassStreamfunctionAccumulator")]
pub struct PyStreamingMassStreamfunctionAccumulator {
    inner: StreamingMassStreamfunctionState,
    is_3d: bool,
    n_outer: usize,
}

impl PyStreamingMassStreamfunctionAccumulator {
    fn update_typed<T: FfiFloat + ZeroAllocFloat>(
        &mut self,
        py: Python<'_>,
        wind_chunk: &Bound<'_, PyAny>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<()> {
        let (in_3d, n_outer, chunk_levels, _n_inner, buf) =
            extract_values_2d_or_3d::<T>(py, wind_chunk, "wind_chunk", T::DTYPE_NAME)?;
        let (eo, el) = if in_3d {
            (n_outer, chunk_levels)
        } else {
            (1, n_outer)
        };
        if eo != self.n_outer {
            return Err(PyValueError::new_err(format!(
                "wind_chunk outer size {eo} does not match {}",
                self.n_outer
            )));
        }
        let s = buf.as_slice();
        detach_scoped(py, || self.inner.update_chunk::<T>(s, el, k_start, k_stop))
            .map_err(error_to_py)
    }

    fn update_dispatch(
        &mut self,
        py: Python<'_>,
        wind_chunk: &Bound<'_, PyAny>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<()> {
        let is_f32 = is_f32_values(py, wind_chunk);
        dispatch_f32_f64!(is_f32, |T| self
            .update_typed::<T>(py, wind_chunk, k_start, k_stop))
    }
}

impl_streaming_pymethods!(
    PyStreamingMassStreamfunctionAccumulator,
    getters: [],
    {
        #[new]
        #[pyo3(signature = (
            n_outer,
            nlev,
            grid_spec,
            target_pressures,
            *,
            ak=None,
            bk=None,
            p_half=None,
            p_full=None,
            ps=None,
            axis="meridional",
            lat_min=-5.0,
            lat_max=5.0,
            n_bins=None,
            bin_edges=None,
            radius=DEFAULT_EARTH_RADIUS,
            direction="top_down",
            below_surface="mask",
            skipna=false,
            dtype="float64",
            is_3d=true,
            constants=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            py: Python<'_>,
            n_outer: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            grid_spec: &Bound<'_, PyDict>,
            target_pressures: &Bound<'_, PyAny>,
            ak: Option<&Bound<'_, PyAny>>,
            bk: Option<&Bound<'_, PyAny>>,
            p_half: Option<&Bound<'_, PyAny>>,
            p_full: Option<&Bound<'_, PyAny>>,
            ps: Option<&Bound<'_, PyAny>>,
            axis: &str,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lat_min: f64,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] lat_max: f64,
            n_bins: Option<crate::ffi::StrictUsize>,
            bin_edges: Option<&Bound<'_, PyAny>>,
            #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] radius: f64,
            direction: &str,
            below_surface: &str,
            skipna: bool,
            dtype: &str,
            is_3d: bool,
            constants: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
    let n_outer = n_outer.0;
    let nlev = nlev.0;
    let n_bins = n_bins.map(|v| v.0);
            let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
            let msf_axis = parse_msf_axis(axis)?;
            let dir = parse_direction(direction)?;
            let bs_policy = parse_below_surface(below_surface)?;
            let tc = extract_constants(py, constants)?.unwrap_or_default();
            let is_f32 = parse_dtype_is_f32(dtype)?;
            let hmap = parse_msf_horizontal_map(
                py, grid_spec, msf_axis, lat_min, lat_max, n_bins, bin_edges, radius,
            )?;
            let targets_b = extract_1d::<f64>(py, target_pressures, "target_pressures", "float64")?;
            let total_cols = n_outer * hmap.npoints();

            let state = match kind {
                CoordKind::Hybrid => {
                    let (ak_b, bk_b, ps_b) = extract_hybrid_inputs(py, ak, bk, ps, total_cols)?;
                    StreamingMassStreamfunctionState::new_hybrid(
                        n_outer,
                        nlev,
                        hmap,
                        ak_b.as_slice(),
                        bk_b.as_slice(),
                        ps_b.as_slice(),
                        targets_b.as_slice(),
                        dir,
                        bs_policy,
                        skipna,
                        tc,
                    )
                    .map_err(error_to_py)?
                }
                CoordKind::HalfPressures | CoordKind::FullPressures => {
                    let (is_full, p_b, ps_opt) =
                        extract_pressure_1d_and_ps(py, &kind, p_half, p_full, ps, total_cols)?;
                    StreamingMassStreamfunctionState::new_pressure_1d(
                        n_outer,
                        nlev,
                        hmap,
                        p_b.as_slice(),
                        is_full,
                        ps_opt.as_ref().map(Buf1D::as_slice),
                        targets_b.as_slice(),
                        dir,
                        bs_policy,
                        skipna,
                        tc,
                    )
                    .map_err(error_to_py)?
                }
            }
            .with_input_is_f32(is_f32);

            Ok(Self {
                inner: state,
                is_3d,
                n_outer,
            })
        }

        #[pyo3(signature = (wind_chunk, *, k_start=None, k_stop=None))]
        fn update(
            &mut self,
            py: Python<'_>,
            wind_chunk: &Bound<'_, PyAny>,
            k_start: Option<crate::ffi::StrictUsize>,
            k_stop: Option<crate::ffi::StrictUsize>,
        ) -> PyResult<()> {
    let k_start = k_start.map(|v| v.0);
    let k_stop = k_stop.map(|v| v.0);
            self.update_dispatch(py, wind_chunk, k_start, k_stop)
        }

        #[pyo3(signature = (consume=false, *, barotropic_wind=None))]
        fn finalize<'py>(
            &mut self,
            py: Python<'py>,
            consume: bool,
            barotropic_wind: Option<&Bound<'py, PyAny>>,
        ) -> PyResult<Bound<'py, PyTuple>> {
            let bw_opt = extract_opt_1d_f64(py, barotropic_wind, "barotropic_wind")?;
            let bw_s = bw_opt.as_ref().map(Buf1D::as_slice);
            let out_vec = detach_scoped(py, || {
                self.inner.finalize_with_barotropic_consume(bw_s, consume)
            })
            .map_err(error_to_py)?;
            let psi_arr = if self.is_3d {
                vec_to_vertical_pyarray(
                    py,
                    out_vec,
                    true,
                    self.n_outer,
                    self.inner.n_plev(),
                    self.inner.n_axis(),
                )?
            } else {
                vec_to_vertical_pyarray(
                    py,
                    out_vec,
                    false,
                    self.inner.n_plev(),
                    self.inner.n_axis(),
                    1,
                )?
            };
            let ax_arr = PyArray1::from_vec(py, self.inner.axis_coords_deg().to_vec()).into_any();
            PyTuple::new(py, [psi_arr, ax_arr])
        }

        #[getter]
        fn axis_coords_deg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            PyArray1::from_vec(py, self.inner.axis_coords_deg().to_vec())
        }
    }
);

/// Zero-3D cross-chunk continuity vertical velocity accumulator.
#[pyclass(name = "StreamingVerticalVelocityAccumulator")]
pub struct PyStreamingVerticalVelocityAccumulator {
    inner: StreamingVerticalVelocityState,
    is_3d: bool,
    is_f32: bool,
}

impl PyStreamingVerticalVelocityAccumulator {
    #[allow(clippy::too_many_arguments)]
    fn update_typed<'py, T: FfiFloat + ZeroAllocFloat>(
        &mut self,
        py: Python<'py>,
        div_chunk: &Bound<'py, PyAny>,
        u_grad_lnps_chunk: Option<&Bound<'py, PyAny>>,
        fused_args: [Option<&Bound<'py, PyAny>>; 4],
        temperature_chunk: Option<&Bound<'py, PyAny>>,
        specific_humidity_chunk: Option<&Bound<'py, PyAny>>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (in_3d, n_outer, chunk_levels, n_inner, div_buf) =
            extract_values_2d_or_3d::<T>(py, div_chunk, "div_chunk", T::DTYPE_NAME)?;
        if in_3d != self.is_3d || n_outer != self.inner.n_outer() || n_inner != self.inner.n_inner()
        {
            return Err(PyValueError::new_err(
                "div_chunk shape does not match StreamingVerticalVelocityAccumulator",
            ));
        }
        let expected = (in_3d, n_outer, chunk_levels, n_inner);
        let ug_buf = extract_opt_values::<T>(py, u_grad_lnps_chunk, "u_grad_lnps_chunk", expected)?;
        let fused_bufs = extract_fused_ugrad_args::<T>(
            py,
            fused_args,
            ug_buf.is_some(),
            expected,
            "u_grad_lnps_chunk",
        )?;
        let t_buf = extract_opt_values::<T>(py, temperature_chunk, "temperature_chunk", expected)?;
        let q_buf = extract_opt_values::<T>(
            py,
            specific_humidity_chunk,
            "specific_humidity_chunk",
            expected,
        )?;
        let out_nlev = self.inner.next_chunk_output_levels(chunk_levels);
        let div_s = div_buf.as_slice();
        let ug_s = ug_buf.as_ref().map(Buf2Or3D::as_slice);
        let fused_s = fused_bufs.as_ref().map(|(u, v, gx, gy)| FusedUGradLnps {
            u: u.as_slice(),
            v: v.as_slice(),
            grad_lnps_x: gx.as_slice(),
            grad_lnps_y: gy.as_slice(),
        });
        let t_s = t_buf.as_ref().map(Buf2Or3D::as_slice);
        let q_s = q_buf.as_ref().map(Buf2Or3D::as_slice);
        let out = detach_scoped(py, || match fused_s {
            Some(f) => self.inner.update_chunk_fused::<T>(
                div_s,
                f,
                t_s,
                q_s,
                chunk_levels,
                k_start,
                k_stop,
            ),
            None => {
                self.inner
                    .update_chunk::<T>(div_s, ug_s, t_s, q_s, chunk_levels, k_start, k_stop)
            }
        })
        .map_err(error_to_py)?;
        vec_to_vertical_pyarray(py, out, self.is_3d, n_outer, out_nlev, n_inner)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_dispatch<'py>(
        &mut self,
        py: Python<'py>,
        div_chunk: &Bound<'py, PyAny>,
        u_grad_lnps_chunk: Option<&Bound<'py, PyAny>>,
        fused_args: [Option<&Bound<'py, PyAny>>; 4],
        temperature_chunk: Option<&Bound<'py, PyAny>>,
        specific_humidity_chunk: Option<&Bound<'py, PyAny>>,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let opt_is_f32 = |opt: Option<&Bound<'py, PyAny>>| {
            opt.filter(|v| !v.is_none())
                .is_none_or(|c| is_f32_values(py, c))
        };
        let all_f32 = is_f32_values(py, div_chunk)
            && opt_is_f32(u_grad_lnps_chunk)
            && opt_is_f32(fused_args[0])
            && opt_is_f32(fused_args[1])
            && opt_is_f32(temperature_chunk)
            && opt_is_f32(specific_humidity_chunk);
        let promote = self.is_f32 && !all_f32;
        let is_f32 = self.is_f32 && !promote;
        let out = dispatch_f32_f64!(is_f32, |T| self.update_typed::<T>(
            py,
            div_chunk,
            u_grad_lnps_chunk,
            fused_args,
            temperature_chunk,
            specific_humidity_chunk,
            k_start,
            k_stop,
        ))?;
        if promote {
            self.is_f32 = false;
            self.inner.set_input_is_f32(false);
        }
        Ok(out)
    }
}

impl_streaming_pymethods!(
    PyStreamingVerticalVelocityAccumulator,
    getters: [steps_done, nlev],
    {
        #[new]
        #[pyo3(signature = (
            n_outer,
            nlev,
            n_inner=1,
            *,
            p_half=None,
            p_full=None,
            ak=None,
            bk=None,
            ps=None,
            dlnps_dt=None,
            output="omega",
            level_location="full",
            skipna=false,
            dtype="float64",
            is_3d=true,
            constants=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            py: Python<'_>,
            n_outer: crate::ffi::StrictUsize,
            nlev: crate::ffi::StrictUsize,
            #[pyo3(from_py_with = crate::ffi::extract_strict_usize)] n_inner: usize,
            p_half: Option<&Bound<'_, PyAny>>,
            p_full: Option<&Bound<'_, PyAny>>,
            ak: Option<&Bound<'_, PyAny>>,
            bk: Option<&Bound<'_, PyAny>>,
            ps: Option<&Bound<'_, PyAny>>,
            dlnps_dt: Option<&Bound<'_, PyAny>>,
            output: &str,
            level_location: &str,
            skipna: bool,
            dtype: &str,
            is_3d: bool,
            constants: Option<&Bound<'_, PyAny>>,
        ) -> PyResult<Self> {
    let n_outer = n_outer.0;
    let nlev = nlev.0;
            let kind = resolve_coord_kind(p_half, p_full, ak, bk)?;
            let cfg = VerticalVelocityConfig {
                output: parse_vvel_output(output)?,
                level_location: parse_level_location(level_location)?,
                skipna,
            };
            let tc = extract_constants(py, constants)?.unwrap_or_default();
            let is_f32 = parse_dtype_is_f32(dtype)?;
            let ncol = n_outer * n_inner;
            let dt_opt = extract_opt_1d_f64(py, dlnps_dt, "dlnps_dt")?;

            let state = match kind {
                CoordKind::Hybrid => {
                    let (ak_b, bk_b, ps_b) = extract_hybrid_inputs(py, ak, bk, ps, ncol)?;
                    StreamingVerticalVelocityState::new_hybrid(
                        n_outer,
                        nlev,
                        n_inner,
                        ak_b.as_slice(),
                        bk_b.as_slice(),
                        ps_b.as_slice(),
                        dt_opt.as_ref().map(Buf1D::as_slice),
                        cfg,
                        tc,
                    )
                    .map_err(error_to_py)?
                }
                CoordKind::HalfPressures | CoordKind::FullPressures => {
                    let (is_full, p_b, ps_opt) =
                        extract_pressure_1d_and_ps(py, &kind, p_half, p_full, ps, ncol)?;
                    StreamingVerticalVelocityState::new_pressure_1d(
                        n_outer,
                        nlev,
                        n_inner,
                        p_b.as_slice(),
                        is_full,
                        ps_opt.as_ref().map(Buf1D::as_slice),
                        cfg,
                        tc,
                    )
                    .map_err(error_to_py)?
                }
            }
            .with_input_is_f32(is_f32);

            Ok(Self {
                inner: state,
                is_3d,
                is_f32,
            })
        }

        #[pyo3(signature = (
            div_chunk,
            *,
            u_grad_lnps_chunk=None,
            u_chunk=None,
            v_chunk=None,
            grad_lnps_x=None,
            grad_lnps_y=None,
            temperature_chunk=None,
            specific_humidity_chunk=None,
            k_start=None,
            k_stop=None
        ))]
        #[allow(clippy::too_many_arguments)]
        fn update<'py>(
            &mut self,
            py: Python<'py>,
            div_chunk: &Bound<'py, PyAny>,
            u_grad_lnps_chunk: Option<&Bound<'py, PyAny>>,
            u_chunk: Option<&Bound<'py, PyAny>>,
            v_chunk: Option<&Bound<'py, PyAny>>,
            grad_lnps_x: Option<&Bound<'py, PyAny>>,
            grad_lnps_y: Option<&Bound<'py, PyAny>>,
            temperature_chunk: Option<&Bound<'py, PyAny>>,
            specific_humidity_chunk: Option<&Bound<'py, PyAny>>,
            k_start: Option<crate::ffi::StrictUsize>,
            k_stop: Option<crate::ffi::StrictUsize>,
        ) -> PyResult<Bound<'py, PyAny>> {
    let k_start = k_start.map(|v| v.0);
    let k_stop = k_stop.map(|v| v.0);
            self.update_dispatch(
                py,
                div_chunk,
                u_grad_lnps_chunk,
                [u_chunk, v_chunk, grad_lnps_x, grad_lnps_y],
                temperature_chunk,
                specific_humidity_chunk,
                k_start,
                k_stop,
            )
        }

        #[pyo3(signature = (consume=false))]
        fn finalize<'py>(&mut self, py: Python<'py>, consume: bool) -> PyResult<Bound<'py, PyAny>> {
            let out = self
                .inner
                .finalize_with_consume(consume)
                .map_err(error_to_py)?;
            vec_to_collapsed_pyarray(
                py,
                out,
                self.is_3d,
                self.inner.n_outer(),
                self.inner.n_inner(),
            )
        }
    }
);

fn extract_connectivity<const N: usize>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<[u32; N]>> {
    let c = crate::ffi::coerce_contiguous(py, obj, "uint32", false)?;
    let arr = c.extract::<PyReadonlyArray2<'_, u32>>()?;
    let s = arr.shape();
    if s[1] != N {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, {N})"
        )));
    }
    let sl = arr.as_slice()?;
    Ok(sl
        .chunks_exact(N)
        .map(|ch| core::array::from_fn(|i| ch[i]))
        .collect())
}

/// Compute unit-sphere dual cell solid angles [steradians] for curvilinear or unstructured grids.
#[pyfunction]
fn mesh_cell_areas_sr<'py>(
    py: Python<'py>,
    grid_spec: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kind: String = dict_req(grid_spec, "kind", "grid_spec")?.extract()?;
    let lats_obj = dict_req(grid_spec, "lats_rad", "grid_spec")?;
    let lons_obj = dict_req(grid_spec, "lons_rad", "grid_spec")?;
    let lats_rad = extract_1d::<f64>(py, &lats_obj, "lats_rad", "float64")?
        .as_slice()
        .to_vec();
    let lons_rad = extract_1d::<f64>(py, &lons_obj, "lons_rad", "float64")?
        .as_slice()
        .to_vec();

    let ngrid = match kind.trim().to_ascii_lowercase().as_str() {
        "curvilinear" => {
            let ny = extract_req_nonneg_usize(&dict_req(grid_spec, "ny", "curvilinear")?, "ny")?;
            let nx = extract_req_nonneg_usize(&dict_req(grid_spec, "nx", "curvilinear")?, "nx")?;
            let periodic_x = dict_bool_or(grid_spec, "periodic_x", false)?;
            let tripolar_north = dict_bool_or(grid_spec, "tripolar_north", false)?;
            NablaGrid::Curvilinear {
                lats_rad,
                lons_rad,
                ny,
                nx,
                periodic_x,
                tripolar_north,
            }
        }
        "unstructured" => {
            let off_opt = grid_spec.get_item("cell_offsets")?.filter(|v| !v.is_none());
            let vert_opt = grid_spec
                .get_item("cell_vertices")?
                .filter(|v| !v.is_none());
            let tris_opt = grid_spec.get_item("triangles")?.filter(|v| !v.is_none());
            let quads_opt = grid_spec.get_item("quads")?.filter(|v| !v.is_none());
            if let (Some(off), Some(vert)) = (off_opt, vert_opt) {
                let offsets = extract_1d::<u32>(py, &off, "cell_offsets", "uint32")?
                    .as_slice()
                    .to_vec();
                let vertices = extract_1d::<u32>(py, &vert, "cell_vertices", "uint32")?
                    .as_slice()
                    .to_vec();
                let mesh = FeMesh::from_mixed(lats_rad, lons_rad, offsets, vertices)
                    .map_err(error_to_py)?;
                NablaGrid::UnstructuredMesh(mesh)
            } else if let Some(t_obj) = tris_opt {
                let tris = extract_connectivity::<3>(py, &t_obj, "triangles")?;
                let mesh = FeMesh::from_triangles(lats_rad, lons_rad, tris).map_err(error_to_py)?;
                NablaGrid::UnstructuredMesh(mesh)
            } else if let Some(q_obj) = quads_opt {
                let quads = extract_connectivity::<4>(py, &q_obj, "quads")?;
                let mesh = FeMesh::from_quads(lats_rad, lons_rad, quads).map_err(error_to_py)?;
                NablaGrid::UnstructuredMesh(mesh)
            } else {
                NablaGrid::UnstructuredPoints { lats_rad, lons_rad }
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "mesh_cell_areas_sr expects 'curvilinear' or 'unstructured', got {other:?}"
            )))
        }
    };

    let areas = detach_scoped(py, || {
        let plan = global_nabla_cache().get_or_build(&ngrid)?;
        Ok::<Vec<f64>, fullpos_core::FullposError>(plan.cell_areas_unit())
    })
    .map_err(error_to_py)?;
    Ok(PyArray1::from_vec(py, areas))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(column_cumsum, m)?)?;
    m.add_function(wrap_pyfunction!(mass_streamfunction_native, m)?)?;
    m.add_function(wrap_pyfunction!(vertical_velocity_continuity, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_cell_areas_sr, m)?)?;
    m.add_class::<PyStreamingColumnCumsumAccumulator>()?;
    m.add_class::<PyStreamingMassStreamfunctionAccumulator>()?;
    m.add_class::<PyStreamingVerticalVelocityAccumulator>()?;
    Ok(())
}
