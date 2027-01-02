//! PyO3 bindings for [`fullpos_core::runtime_config`].

use fullpos_core::runtime_config::{
    reset_runtime_config as rs_reset_runtime_config, set_runtime_config as rs_set_runtime_config,
    snapshot, RuntimeConfig, RuntimeConfigUpdate,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error_to_py;
use crate::ffi::{
    extract_opt_f64, extract_opt_mem_bytes, extract_opt_u64, extract_opt_usize, unknown_key_err,
    value_err,
};

const RUNTIME_CONFIG_FIELDS: [&str; 57] = [
    "spectral_plan_cache_size",
    "lam_plan_cache_size",
    "healpix_spectral_cache_size",
    "stretched_filter_cache_size",
    "horizontal_plan_cache_size",
    "fe_plan_cache_size",
    "nabla_plan_cache_size",
    "healpix_coord_cache_size",
    "thread_pool_cache_size",
    "spectral_cache_max_bytes",
    "horizontal_cache_max_bytes",
    "fourier_scratch_bytes",
    "max_fields_per_chunk",
    "schmidt_tier3_max_trunc",
    "vertical_tile_cols",
    "stream_tile_cols",
    "rh_tile_cols",
    "strided_tile_cols",
    "apache_strided_tile_cols",
    "weather_sub_tile_cols",
    "gust_chunk_size",
    "ftinv_lat_tile",
    "legendre_setup_lat_tile",
    "schmidt_point_tile",
    "lam_row_tile",
    "horizontal_target_tile_size",
    "fe_target_tile_size",
    "fe_build_tile_size",
    "voronoi_target_tile_size",
    "nabla_tile_size",
    "gridbox_target_tile_size",
    "fct_l1_subtile",
    "vector_tile_size",
    "cgrid_tile_pts",
    "cape_t_min",
    "cape_t_max",
    "cape_q_min",
    "cape_q_max",
    "cape_min_deriv",
    "saturation_q_max",
    "top_pressure_pa",
    "fe_epsilon",
    "fe_max_epsilon_attempts",
    "fe_quad_newton_max_iters",
    "mir_351_tol_rad",
    "conservative_max_iters",
    "schmidt_pole_tol_deg",
    "schmidt_pole_cos_tol",
    "nabla_pole_tol_rad",
    "area_lat_tol",
    "area_lon_tol",
    "area_seam_tol",
    "knn_distance_tolerance_m",
    "weno_eps",
    "healpix_polar_zero_trim_eps",
    "unit_stretch_tol",
    "weight_prune_epsilon",
];

#[inline(never)]
fn apply_update_side_effects(update: &RuntimeConfigUpdate) {
    if update.cache_limits_changed {
        fullpos_core::sync_pool_cache_limit();
        fullpos_core::sync_healpix_lut_cache_limit();
        fullpos_horizontal::sync_cache_limits();
        fullpos_spectral::sync_cache_limits();
        crate::horizontal::sync_py_fe_cache_limit();
    }
    if update.plan_tolerances_changed {
        crate::clear_caches_internal(false);
    }
}

#[inline(never)]
fn config_to_dict<'py>(py: Python<'py>, cfg: &RuntimeConfig) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    macro_rules! set_fields {
        ($($field:ident),* $(,)?) => {
            $(d.set_item(stringify!($field), cfg.$field)?;)*
        };
    }
    set_fields!(
        spectral_plan_cache_size,
        lam_plan_cache_size,
        healpix_spectral_cache_size,
        stretched_filter_cache_size,
        horizontal_plan_cache_size,
        fe_plan_cache_size,
        nabla_plan_cache_size,
        healpix_coord_cache_size,
        thread_pool_cache_size,
        spectral_cache_max_bytes,
        horizontal_cache_max_bytes,
        fourier_scratch_bytes,
        max_fields_per_chunk,
        schmidt_tier3_max_trunc,
        vertical_tile_cols,
        stream_tile_cols,
        rh_tile_cols,
        strided_tile_cols,
        apache_strided_tile_cols,
        weather_sub_tile_cols,
        gust_chunk_size,
        ftinv_lat_tile,
        legendre_setup_lat_tile,
        schmidt_point_tile,
        lam_row_tile,
        horizontal_target_tile_size,
        fe_target_tile_size,
        fe_build_tile_size,
        voronoi_target_tile_size,
        nabla_tile_size,
        gridbox_target_tile_size,
        fct_l1_subtile,
        vector_tile_size,
        cgrid_tile_pts,
        cape_t_min,
        cape_t_max,
        cape_q_min,
        cape_q_max,
        cape_min_deriv,
        saturation_q_max,
        top_pressure_pa,
        fe_epsilon,
        fe_max_epsilon_attempts,
        fe_quad_newton_max_iters,
        mir_351_tol_rad,
        conservative_max_iters,
        schmidt_pole_tol_deg,
        schmidt_pole_cos_tol,
        nabla_pole_tol_rad,
        area_lat_tol,
        area_lon_tol,
        area_seam_tol,
        knn_distance_tolerance_m,
        weno_eps,
        healpix_polar_zero_trim_eps,
        unit_stretch_tol,
        weight_prune_epsilon,
    );
    Ok(d)
}

/// Snapshot the active global runtime configuration as a Python `dict`.
#[pyfunction]
fn get_runtime_config(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    config_to_dict(py, &snapshot())
}

/// Apply partial runtime configuration updates (`None` or `"auto"` resets a field to its default).
#[pyfunction]
fn set_runtime_config<'py>(
    py: Python<'py>,
    updates: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut cfg = snapshot();
    let def = RuntimeConfig::default();

    for (k, v) in updates.iter() {
        let key: String = k
            .extract()
            .map_err(|_| PyTypeError::new_err("RuntimeConfig keys must be str"))?;
        match key.as_str() {
            "spectral_cache_max_bytes" => {
                cfg.spectral_cache_max_bytes =
                    match extract_opt_mem_bytes(Some(&v), "spectral_cache_max_bytes")? {
                        Some(bytes) => usize::try_from(bytes).map_err(|_| {
                            value_err(format!(
                                "spectral_cache_max_bytes {bytes} exceeds usize::MAX"
                            ))
                        })?,
                        None => def.spectral_cache_max_bytes,
                    };
            }
            "horizontal_cache_max_bytes" => {
                cfg.horizontal_cache_max_bytes =
                    match extract_opt_mem_bytes(Some(&v), "horizontal_cache_max_bytes")? {
                        Some(bytes) => usize::try_from(bytes).map_err(|_| {
                            value_err(format!(
                                "horizontal_cache_max_bytes {bytes} exceeds usize::MAX"
                            ))
                        })?,
                        None => def.horizontal_cache_max_bytes,
                    };
            }
            "fourier_scratch_bytes" => {
                cfg.fourier_scratch_bytes =
                    match extract_opt_mem_bytes(Some(&v), "fourier_scratch_bytes")? {
                        Some(bytes) => usize::try_from(bytes).map_err(|_| {
                            value_err(format!("fourier_scratch_bytes {bytes} exceeds usize::MAX"))
                        })?,
                        None => def.fourier_scratch_bytes,
                    };
            }
            "schmidt_tier3_max_trunc" => {
                cfg.schmidt_tier3_max_trunc =
                    match extract_opt_u64(Some(&v), "schmidt_tier3_max_trunc")? {
                        Some(n) => usize::try_from(n).map_err(|_| {
                            value_err(format!("schmidt_tier3_max_trunc {n} exceeds usize::MAX"))
                        })?,
                        None => def.schmidt_tier3_max_trunc,
                    };
            }
            "spectral_plan_cache_size" => {
                cfg.spectral_plan_cache_size =
                    extract_opt_usize(Some(&v), "spectral_plan_cache_size")?
                        .unwrap_or(def.spectral_plan_cache_size);
            }
            "lam_plan_cache_size" => {
                cfg.lam_plan_cache_size = extract_opt_usize(Some(&v), "lam_plan_cache_size")?
                    .unwrap_or(def.lam_plan_cache_size);
            }
            "healpix_spectral_cache_size" => {
                cfg.healpix_spectral_cache_size =
                    extract_opt_usize(Some(&v), "healpix_spectral_cache_size")?
                        .unwrap_or(def.healpix_spectral_cache_size);
            }
            "stretched_filter_cache_size" => {
                cfg.stretched_filter_cache_size =
                    extract_opt_usize(Some(&v), "stretched_filter_cache_size")?
                        .unwrap_or(def.stretched_filter_cache_size);
            }
            "horizontal_plan_cache_size" => {
                cfg.horizontal_plan_cache_size =
                    extract_opt_usize(Some(&v), "horizontal_plan_cache_size")?
                        .unwrap_or(def.horizontal_plan_cache_size);
            }
            "fe_plan_cache_size" => {
                cfg.fe_plan_cache_size = extract_opt_usize(Some(&v), "fe_plan_cache_size")?
                    .unwrap_or(def.fe_plan_cache_size);
            }
            "nabla_plan_cache_size" => {
                cfg.nabla_plan_cache_size = extract_opt_usize(Some(&v), "nabla_plan_cache_size")?
                    .unwrap_or(def.nabla_plan_cache_size);
            }
            "healpix_coord_cache_size" => {
                cfg.healpix_coord_cache_size =
                    extract_opt_usize(Some(&v), "healpix_coord_cache_size")?
                        .unwrap_or(def.healpix_coord_cache_size);
            }
            "thread_pool_cache_size" => {
                cfg.thread_pool_cache_size = extract_opt_usize(Some(&v), "thread_pool_cache_size")?
                    .unwrap_or(def.thread_pool_cache_size);
            }
            "max_fields_per_chunk" => {
                cfg.max_fields_per_chunk = extract_opt_usize(Some(&v), "max_fields_per_chunk")?
                    .unwrap_or(def.max_fields_per_chunk);
            }
            "vertical_tile_cols" => {
                cfg.vertical_tile_cols = extract_opt_usize(Some(&v), "vertical_tile_cols")?
                    .unwrap_or(def.vertical_tile_cols);
            }
            "stream_tile_cols" => {
                cfg.stream_tile_cols = extract_opt_usize(Some(&v), "stream_tile_cols")?
                    .unwrap_or(def.stream_tile_cols);
            }
            "rh_tile_cols" => {
                cfg.rh_tile_cols =
                    extract_opt_usize(Some(&v), "rh_tile_cols")?.unwrap_or(def.rh_tile_cols);
            }
            "strided_tile_cols" => {
                cfg.strided_tile_cols = extract_opt_usize(Some(&v), "strided_tile_cols")?
                    .unwrap_or(def.strided_tile_cols);
            }
            "apache_strided_tile_cols" => {
                cfg.apache_strided_tile_cols =
                    extract_opt_usize(Some(&v), "apache_strided_tile_cols")?
                        .unwrap_or(def.apache_strided_tile_cols);
            }
            "weather_sub_tile_cols" => {
                cfg.weather_sub_tile_cols = extract_opt_usize(Some(&v), "weather_sub_tile_cols")?
                    .unwrap_or(def.weather_sub_tile_cols);
            }
            "gust_chunk_size" => {
                cfg.gust_chunk_size =
                    extract_opt_usize(Some(&v), "gust_chunk_size")?.unwrap_or(def.gust_chunk_size);
            }
            "ftinv_lat_tile" => {
                cfg.ftinv_lat_tile =
                    extract_opt_usize(Some(&v), "ftinv_lat_tile")?.unwrap_or(def.ftinv_lat_tile);
            }
            "legendre_setup_lat_tile" => {
                cfg.legendre_setup_lat_tile =
                    extract_opt_usize(Some(&v), "legendre_setup_lat_tile")?
                        .unwrap_or(def.legendre_setup_lat_tile);
            }
            "schmidt_point_tile" => {
                cfg.schmidt_point_tile = extract_opt_usize(Some(&v), "schmidt_point_tile")?
                    .unwrap_or(def.schmidt_point_tile);
            }
            "lam_row_tile" => {
                cfg.lam_row_tile =
                    extract_opt_usize(Some(&v), "lam_row_tile")?.unwrap_or(def.lam_row_tile);
            }
            "horizontal_target_tile_size" => {
                cfg.horizontal_target_tile_size =
                    extract_opt_usize(Some(&v), "horizontal_target_tile_size")?
                        .unwrap_or(def.horizontal_target_tile_size);
            }
            "fe_target_tile_size" => {
                cfg.fe_target_tile_size = extract_opt_usize(Some(&v), "fe_target_tile_size")?
                    .unwrap_or(def.fe_target_tile_size);
            }
            "fe_build_tile_size" => {
                cfg.fe_build_tile_size = extract_opt_usize(Some(&v), "fe_build_tile_size")?
                    .unwrap_or(def.fe_build_tile_size);
            }
            "voronoi_target_tile_size" => {
                cfg.voronoi_target_tile_size =
                    extract_opt_usize(Some(&v), "voronoi_target_tile_size")?
                        .unwrap_or(def.voronoi_target_tile_size);
            }
            "nabla_tile_size" => {
                cfg.nabla_tile_size =
                    extract_opt_usize(Some(&v), "nabla_tile_size")?.unwrap_or(def.nabla_tile_size);
            }
            "gridbox_target_tile_size" => {
                cfg.gridbox_target_tile_size =
                    extract_opt_usize(Some(&v), "gridbox_target_tile_size")?
                        .unwrap_or(def.gridbox_target_tile_size);
            }
            "fct_l1_subtile" => {
                cfg.fct_l1_subtile =
                    extract_opt_usize(Some(&v), "fct_l1_subtile")?.unwrap_or(def.fct_l1_subtile);
            }
            "vector_tile_size" => {
                cfg.vector_tile_size = extract_opt_usize(Some(&v), "vector_tile_size")?
                    .unwrap_or(def.vector_tile_size);
            }
            "cgrid_tile_pts" => {
                cfg.cgrid_tile_pts =
                    extract_opt_usize(Some(&v), "cgrid_tile_pts")?.unwrap_or(def.cgrid_tile_pts);
            }
            "fe_max_epsilon_attempts" => {
                cfg.fe_max_epsilon_attempts =
                    extract_opt_usize(Some(&v), "fe_max_epsilon_attempts")?
                        .unwrap_or(def.fe_max_epsilon_attempts);
            }
            "fe_quad_newton_max_iters" => {
                cfg.fe_quad_newton_max_iters =
                    extract_opt_usize(Some(&v), "fe_quad_newton_max_iters")?
                        .unwrap_or(def.fe_quad_newton_max_iters);
            }
            "conservative_max_iters" => {
                cfg.conservative_max_iters = extract_opt_usize(Some(&v), "conservative_max_iters")?
                    .unwrap_or(def.conservative_max_iters);
            }
            "cape_t_min" => {
                cfg.cape_t_min = extract_opt_f64(Some(&v), "cape_t_min")?.unwrap_or(def.cape_t_min);
            }
            "cape_t_max" => {
                cfg.cape_t_max = extract_opt_f64(Some(&v), "cape_t_max")?.unwrap_or(def.cape_t_max);
            }
            "cape_q_min" => {
                cfg.cape_q_min = extract_opt_f64(Some(&v), "cape_q_min")?.unwrap_or(def.cape_q_min);
            }
            "cape_q_max" => {
                cfg.cape_q_max = extract_opt_f64(Some(&v), "cape_q_max")?.unwrap_or(def.cape_q_max);
            }
            "cape_min_deriv" => {
                cfg.cape_min_deriv =
                    extract_opt_f64(Some(&v), "cape_min_deriv")?.unwrap_or(def.cape_min_deriv);
            }
            "saturation_q_max" => {
                cfg.saturation_q_max =
                    extract_opt_f64(Some(&v), "saturation_q_max")?.unwrap_or(def.saturation_q_max);
            }
            "top_pressure_pa" => {
                cfg.top_pressure_pa =
                    extract_opt_f64(Some(&v), "top_pressure_pa")?.unwrap_or(def.top_pressure_pa);
            }
            "fe_epsilon" => {
                cfg.fe_epsilon = extract_opt_f64(Some(&v), "fe_epsilon")?.unwrap_or(def.fe_epsilon);
            }
            "mir_351_tol_rad" => {
                cfg.mir_351_tol_rad =
                    extract_opt_f64(Some(&v), "mir_351_tol_rad")?.unwrap_or(def.mir_351_tol_rad);
            }
            "schmidt_pole_tol_deg" => {
                cfg.schmidt_pole_tol_deg = extract_opt_f64(Some(&v), "schmidt_pole_tol_deg")?
                    .unwrap_or(def.schmidt_pole_tol_deg);
            }
            "schmidt_pole_cos_tol" => {
                cfg.schmidt_pole_cos_tol = extract_opt_f64(Some(&v), "schmidt_pole_cos_tol")?
                    .unwrap_or(def.schmidt_pole_cos_tol);
            }
            "nabla_pole_tol_rad" => {
                cfg.nabla_pole_tol_rad = extract_opt_f64(Some(&v), "nabla_pole_tol_rad")?
                    .unwrap_or(def.nabla_pole_tol_rad);
            }
            "area_lat_tol" => {
                cfg.area_lat_tol =
                    extract_opt_f64(Some(&v), "area_lat_tol")?.unwrap_or(def.area_lat_tol);
            }
            "area_lon_tol" => {
                cfg.area_lon_tol =
                    extract_opt_f64(Some(&v), "area_lon_tol")?.unwrap_or(def.area_lon_tol);
            }
            "area_seam_tol" => {
                cfg.area_seam_tol =
                    extract_opt_f64(Some(&v), "area_seam_tol")?.unwrap_or(def.area_seam_tol);
            }
            "knn_distance_tolerance_m" => {
                cfg.knn_distance_tolerance_m =
                    extract_opt_f64(Some(&v), "knn_distance_tolerance_m")?
                        .unwrap_or(def.knn_distance_tolerance_m);
            }
            "weno_eps" => {
                cfg.weno_eps = extract_opt_f64(Some(&v), "weno_eps")?.unwrap_or(def.weno_eps);
            }
            "healpix_polar_zero_trim_eps" => {
                cfg.healpix_polar_zero_trim_eps =
                    extract_opt_f64(Some(&v), "healpix_polar_zero_trim_eps")?
                        .unwrap_or(def.healpix_polar_zero_trim_eps);
            }
            "unit_stretch_tol" => {
                cfg.unit_stretch_tol =
                    extract_opt_f64(Some(&v), "unit_stretch_tol")?.unwrap_or(def.unit_stretch_tol);
            }
            "weight_prune_epsilon" => {
                cfg.weight_prune_epsilon = extract_opt_f64(Some(&v), "weight_prune_epsilon")?
                    .unwrap_or(def.weight_prune_epsilon);
            }
            _ => {
                return Err(unknown_key_err(
                    "RuntimeConfig",
                    &key,
                    &RUNTIME_CONFIG_FIELDS,
                ));
            }
        }
    }

    let update = rs_set_runtime_config(cfg).map_err(error_to_py)?;
    apply_update_side_effects(&update);
    get_runtime_config(py)
}

/// Reset all runtime configuration knobs to their calibrated defaults.
#[pyfunction]
fn reset_runtime_config(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let update = rs_reset_runtime_config();
    apply_update_side_effects(&update);
    get_runtime_config(py)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(get_runtime_config, m)?)?;
    m.add_function(wrap_pyfunction!(set_runtime_config, m)?)?;
    m.add_function(wrap_pyfunction!(reset_runtime_config, m)?)?;
    Ok(())
}
