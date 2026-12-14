//! PyO3 bindings for OpenIFS CY49R1/CY50R1 3D Semi-Lagrangian point and trajectory interpolation.
//!
//! Exposes GIL-released, Rayon-parallel, native `f32`/`f64` entry points:
//! - `sl3d_apply_qm_limiter`
//! - `sl3d_interpolate_pressure` / `sl3d_interpolate_pressure_many`
//! - `sl3d_interpolate_hybrid` / `sl3d_interpolate_hybrid_many`
//! - `Sl3dPlan` (`from_pressure`, `from_hybrid`, `apply`) for zero-redundant-weight
//!   multi-variable Dataset interpolation.

use fullpos_vertical::sl3d::{
    apply_qm_limiter as rs_apply_qm_limiter,
    sl3d_interpolate_hybrid_into_with_options as rs_sl3d_interpolate_hybrid_into,
    sl3d_interpolate_hybrid_many_into_with_options as rs_sl3d_interpolate_hybrid_many_into,
    sl3d_interpolate_hybrid_many_with_options as rs_sl3d_interpolate_hybrid_many,
    sl3d_interpolate_hybrid_with_options as rs_sl3d_interpolate_hybrid,
    sl3d_interpolate_pressure_into_with_options as rs_sl3d_interpolate_pressure_into,
    sl3d_interpolate_pressure_many_into_with_options as rs_sl3d_interpolate_pressure_many_into,
    sl3d_interpolate_pressure_many_with_options as rs_sl3d_interpolate_pressure_many,
    sl3d_interpolate_pressure_with_options as rs_sl3d_interpolate_pressure,
};
use fullpos_vertical::{
    Sl3dApplyOptions, Sl3dBounds, Sl3dComadWeights, Sl3dHorizontalGrid, Sl3dMethod, Sl3dPlan,
    Sl3dStencil,
};
use pyo3::prelude::*;
use pyo3::types::PyBool;

use crate::ffi::{
    borrow_1d, borrow_float_2d_c, borrow_float_2d_c_checked, borrow_mut_c_array, borrow_nd_c,
    dispatch_f32_f64, into_c_pyarray2, into_pyarray1, into_pyarray_1d_or_2d, into_pyarray_float_2d,
    is_f32_ndarray, value_err, Buf1D, BufND, FfiFloat, FloatSlice, OwnedFloatVec,
};
use crate::{detach_scoped, error_to_py, extract_truthy};

enum ComadInput<'py> {
    None,
    Scalar(f64),
    Array(Buf1D<'py, f64>),
}

impl ComadInput<'_> {
    fn as_slice(&self) -> Option<&[f64]> {
        match self {
            Self::None => None,
            Self::Scalar(v) => Some(core::slice::from_ref(v)),
            Self::Array(b) => Some(b.as_slice()),
        }
    }
}

struct ComadBuffers<'py> {
    enabled: bool,
    horiz: bool,
    vert: bool,
    stddis_u: ComadInput<'py>,
    stddis_v: ComadInput<'py>,
    stddis_w: ComadInput<'py>,
}

impl ComadBuffers<'_> {
    fn as_weights(&self) -> Sl3dComadWeights<'_> {
        Sl3dComadWeights {
            enabled: self.enabled,
            horiz: self.horiz,
            vert: self.vert,
            stddis_u: self.stddis_u.as_slice(),
            stddis_v: self.stddis_v.as_slice(),
            stddis_w: self.stddis_w.as_slice(),
        }
    }
}

fn borrow_opt_stddis<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
) -> PyResult<ComadInput<'py>> {
    let Some(v) = obj.filter(|x| !x.is_none()) else {
        return Ok(ComadInput::None);
    };
    if !v.is_instance_of::<PyBool>() && !v.is_instance_of::<numpy::PyUntypedArray>() {
        if let Ok(scalar) = v.extract::<f64>() {
            return Ok(ComadInput::Scalar(scalar));
        }
    }
    borrow_1d::<f64>(py, v, name, "float64").map(ComadInput::Array)
}

#[allow(clippy::too_many_arguments)]
fn borrow_comad_buffers<'py>(
    py: Python<'py>,
    comad: bool,
    comad_horiz: bool,
    comad_vert: bool,
    stddis_u: Option<&Bound<'py, PyAny>>,
    stddis_v: Option<&Bound<'py, PyAny>>,
    stddis_w: Option<&Bound<'py, PyAny>>,
) -> PyResult<ComadBuffers<'py>> {
    Ok(ComadBuffers {
        enabled: comad,
        horiz: comad_horiz,
        vert: comad_vert,
        stddis_u: borrow_opt_stddis(py, stddis_u, "stddis_u")?,
        stddis_v: borrow_opt_stddis(py, stddis_v, "stddis_v")?,
        stddis_w: borrow_opt_stddis(py, stddis_w, "stddis_w")?,
    })
}

#[allow(clippy::manual_is_multiple_of)]
fn expected_out_pts(
    n_pts: usize,
    two_dimensional: bool,
    nlev_out: Option<usize>,
) -> PyResult<usize> {
    if !two_dimensional {
        return Ok(n_pts);
    }
    let nl = nlev_out.unwrap_or(1);
    if nl == 0 {
        return Err(value_err("nlev_out must be at least 1".to_string()));
    }
    if n_pts % nl != 0 {
        return Err(value_err(format!(
            "n_pts ({n_pts}) must be divisible by nlev_out ({nl})"
        )));
    }
    Ok(n_pts / nl)
}

struct Sl3dSetup {
    grid: Sl3dHorizontalGrid,
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    bounds: Sl3dBounds,
}

impl Sl3dSetup {
    #[allow(clippy::too_many_arguments)]
    fn target<'a>(
        &'a self,
        qlat: &'a [f64],
        qlon: &'a [f64],
        qlev: &'a [f64],
        log_p: bool,
        comad: Sl3dComadWeights<'a>,
        opts: Sl3dApplyOptions<'a>,
    ) -> Sl3dTarget<'a> {
        Sl3dTarget {
            grid: &self.grid,
            qlat,
            qlon,
            qlev,
            method: self.method,
            stencil: self.stencil,
            log_p,
            bounds: self.bounds,
            comad,
            opts,
        }
    }
}

struct Sl3dTarget<'a> {
    grid: &'a Sl3dHorizontalGrid,
    qlat: &'a [f64],
    qlon: &'a [f64],
    qlev: &'a [f64],
    method: Sl3dMethod,
    stencil: Sl3dStencil,
    log_p: bool,
    bounds: Sl3dBounds,
    comad: Sl3dComadWeights<'a>,
    opts: Sl3dApplyOptions<'a>,
}

fn borrow_opt_vetah<'py>(
    py: Python<'py>,
    vetah: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Buf1D<'py, f64>>> {
    match vetah.filter(|v| !v.is_none()) {
        Some(v) => Ok(Some(borrow_1d::<f64>(py, v, "vetah", "float64")?)),
        None => Ok(None),
    }
}

fn parse_data_shape(
    shape: &[usize],
    batch_fields: bool,
    npts_horiz: usize,
) -> PyResult<(usize, usize)> {
    if batch_fields {
        match shape.len() {
            3 => {
                if shape[2] != npts_horiz {
                    return Err(value_err(format!(
                        "batched packed data trailing dim {} does not match npts_horiz {npts_horiz}",
                        shape[2]
                    )));
                }
                Ok((shape[0], shape[1]))
            }
            4 => {
                if shape[2] * shape[3] != npts_horiz {
                    return Err(value_err(format!(
                        "batched regular data horizontal shape ({}, {}) does not match npts_horiz {npts_horiz}",
                        shape[2], shape[3]
                    )));
                }
                Ok((shape[0], shape[1]))
            }
            d => Err(value_err(format!(
                "batched data must be 3D (nbatch, nlev, npts) or 4D (nbatch, nlev, nlat, nlon), got {d}D"
            ))),
        }
    } else {
        match shape.len() {
            2 => {
                if shape[1] != npts_horiz {
                    return Err(value_err(format!(
                        "packed data trailing dim {} does not match npts_horiz {npts_horiz}",
                        shape[1]
                    )));
                }
                Ok((1, shape[0]))
            }
            3 => {
                if shape[1] * shape[2] != npts_horiz {
                    return Err(value_err(format!(
                        "regular data horizontal shape ({}, {}) does not match npts_horiz {npts_horiz}",
                        shape[1], shape[2]
                    )));
                }
                Ok((1, shape[0]))
            }
            d => Err(value_err(format!(
                "data must be 2D (nlev, npts) or 3D (nlev, nlat, nlon), got {d}D"
            ))),
        }
    }
}

fn parse_sp_shape(shape: &[usize], nbatch: usize, npts_horiz: usize) -> PyResult<bool> {
    match shape.len() {
        1 => {
            if shape[0] != npts_horiz {
                return Err(value_err(format!(
                    "1D sp length {} does not match npts_horiz {npts_horiz}",
                    shape[0]
                )));
            }
            Ok(true)
        }
        2 => {
            if shape[0] * shape[1] == npts_horiz {
                Ok(true)
            } else if shape[0] == nbatch && shape[1] == npts_horiz {
                Ok(false)
            } else {
                Err(value_err(format!(
                    "2D sp shape {shape:?} does not match npts_horiz {npts_horiz} or (nbatch={nbatch}, npts_horiz={npts_horiz})"
                )))
            }
        }
        3 => {
            if shape[0] == nbatch && shape[1] * shape[2] == npts_horiz {
                Ok(false)
            } else {
                Err(value_err(format!(
                    "3D sp shape {shape:?} does not match (nbatch={nbatch}, npts_horiz={npts_horiz})"
                )))
            }
        }
        d => Err(value_err(format!("sp must be 1D, 2D, or 3D, got {d}D"))),
    }
}

fn build_horiz_grid(
    py: Python<'_>,
    nloen: &Bound<'_, PyAny>,
    src_lats_rad: &Bound<'_, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
) -> PyResult<Sl3dHorizontalGrid> {
    let nloen_b = borrow_1d::<i32>(py, nloen, "nloen", "int32")?;
    let lats_b = borrow_1d::<f64>(py, src_lats_rad, "src_lats_rad", "float64")?;
    let nloen_usize: Vec<usize> = nloen_b
        .as_slice()
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if v <= 0 {
                Err(value_err(format!("nloen[{i}] must be positive, got {v}")))
            } else {
                Ok(v as usize)
            }
        })
        .collect::<PyResult<_>>()?;
    Sl3dHorizontalGrid::new(&nloen_usize, lats_b.as_slice(), lon0_rad, lat_reversed)
        .map_err(error_to_py)
}

fn out_to_py<'py, T: FfiFloat>(
    py: Python<'py>,
    out: Vec<T>,
    batch_fields: bool,
    nbatch: usize,
    n_pts: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let ndim = if batch_fields { 2 } else { 1 };
    into_pyarray_1d_or_2d(py, out, ndim, nbatch, n_pts)
}

#[allow(clippy::too_many_arguments)]
fn prepare_sl3d_setup(
    py: Python<'_>,
    nloen: &Bound<'_, PyAny>,
    src_lats_rad: &Bound<'_, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    method: &str,
    stencil: Option<&str>,
    bounds: &str,
) -> PyResult<Sl3dSetup> {
    let (method, default_s) =
        Sl3dMethod::parse_with_default_stencil(method).map_err(error_to_py)?;
    let stencil = match stencil {
        Some(st) => Sl3dStencil::parse(st).map_err(error_to_py)?,
        None => default_s,
    };
    let bounds = Sl3dBounds::parse(bounds).map_err(error_to_py)?;
    let grid = build_horiz_grid(py, nloen, src_lats_rad, lon0_rad, lat_reversed)?;
    Ok(Sl3dSetup {
        grid,
        method,
        stencil,
        bounds,
    })
}

fn borrow_target_coords<'py>(
    py: Python<'py>,
    target_lats_rad: &Bound<'py, PyAny>,
    target_lons_rad: &Bound<'py, PyAny>,
    target_levels: &Bound<'py, PyAny>,
) -> PyResult<(Buf1D<'py, f64>, Buf1D<'py, f64>, Buf1D<'py, f64>)> {
    Ok((
        borrow_1d::<f64>(py, target_lats_rad, "target_lats_rad", "float64")?,
        borrow_1d::<f64>(py, target_lons_rad, "target_lons_rad", "float64")?,
        borrow_1d::<f64>(py, target_levels, "target_levels", "float64")?,
    ))
}

fn borrow_many_fields<'py, T: FfiFloat>(
    py: Python<'py>,
    fields: &[Bound<'py, PyAny>],
    batched: bool,
    npts_horiz: usize,
    expected_nlev: Option<usize>,
) -> PyResult<(Vec<BufND<'py, T>>, usize, usize)> {
    let mut bufs = Vec::with_capacity(fields.len());
    let mut common_nbatch: Option<usize> = None;
    let mut common_nlev: Option<usize> = expected_nlev;
    for f in fields {
        let buf = borrow_nd_c::<T>(py, f, "fields", T::DTYPE_NAME)?;
        let (nbatch, nlev) = parse_data_shape(buf.shape(), batched, npts_horiz)?;
        if let Some(prev_l) = common_nlev {
            if prev_l != nlev {
                return Err(value_err(match expected_nlev {
                    Some(exp) => format!("data nlev {nlev} does not match levels length {exp}"),
                    None => format!("all fields must have identical nlev ({prev_l} vs {nlev})"),
                }));
            }
        } else {
            common_nlev = Some(nlev);
        }
        if let Some(prev_b) = common_nbatch {
            if prev_b != nbatch {
                return Err(value_err(format!(
                    "all fields must have identical batch count ({prev_b} vs {nbatch})"
                )));
            }
        } else {
            common_nbatch = Some(nbatch);
        }
        bufs.push(buf);
    }
    Ok((bufs, common_nbatch.unwrap_or(1), common_nlev.unwrap_or(0)))
}

fn collect_field_slices<'a, T: FfiFloat>(
    bufs: &'a [BufND<'_, T>],
    nbatch: usize,
    field_len: usize,
) -> Vec<&'a [T]> {
    let mut slices = Vec::with_capacity(bufs.len() * nbatch);
    for b in bufs {
        let s = b.as_slice();
        for bi in 0..nbatch {
            slices.push(&s[bi * field_len..(bi + 1) * field_len]);
        }
    }
    slices
}

/// Reusable precomputed 3D Semi-Lagrangian stencil plan shared across Dataset variables.
#[pyclass(name = "Sl3dPlan", frozen)]
pub(crate) struct PySl3dPlan {
    inner: Sl3dPlan,
}

impl PySl3dPlan {
    #[allow(clippy::too_many_arguments)]
    fn apply_typed<'py, T: FfiFloat>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        batched: bool,
        out: Option<&Bound<'py, PyAny>>,
        opts: Sl3dApplyOptions<'_>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let buf = borrow_nd_c::<T>(py, data, "data", T::DTYPE_NAME)?;
        let (nbatch, nlev) = parse_data_shape(buf.shape(), batched, self.inner.npts_horiz())?;
        if nlev != self.inner.nlev() {
            return Err(value_err(format!(
                "data nlev {nlev} does not match plan nlev {}",
                self.inner.nlev()
            )));
        }
        let out_pts = expected_out_pts(self.inner.n_pts(), opts.two_dimensional, opts.nlev_out)?;
        let s = buf.as_slice();
        if let Some(out_arr) = out.filter(|v| !v.is_none()) {
            let expected_len = nbatch
                .checked_mul(out_pts)
                .ok_or_else(|| value_err("output buffer length overflows usize".to_string()))?;
            let mut out_rw = borrow_mut_c_array::<T>(out_arr, T::DTYPE_NAME, "out", expected_len)?;
            let out_slice = out_rw
                .as_slice_mut()
                .map_err(|e| value_err(format!("out buffer error: {e}")))?;
            detach_scoped(py, || {
                self.inner
                    .apply_batch_into_with_options(s, nbatch, out_slice, opts)
            })
            .map_err(error_to_py)?;
            return Ok(out_arr.clone());
        }
        let out_vec = detach_scoped(py, || self.inner.apply_batch_with_options(s, nbatch, opts))
            .map_err(error_to_py)?;
        out_to_py(py, out_vec, batched, nbatch, out_pts)
    }
}

#[pymethods]
impl PySl3dPlan {
    #[staticmethod]
    #[pyo3(signature = (
        nloen,
        src_lats_rad,
        lon0_rad,
        lat_reversed,
        levels,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method = "cubic_qm",
        log_p = false,
        bounds = "clamp",
        stencil = None,
        comad = false,
        comad_horiz = true,
        comad_vert = true,
        stddis_u = None,
        stddis_v = None,
        stddis_w = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_pressure(
        py: Python<'_>,
        nloen: &Bound<'_, PyAny>,
        src_lats_rad: &Bound<'_, PyAny>,
        lon0_rad: f64,
        lat_reversed: bool,
        levels: &Bound<'_, PyAny>,
        target_lats_rad: &Bound<'_, PyAny>,
        target_lons_rad: &Bound<'_, PyAny>,
        target_levels: &Bound<'_, PyAny>,
        method: &str,
        log_p: bool,
        bounds: &str,
        stencil: Option<&str>,
        comad: bool,
        comad_horiz: bool,
        comad_vert: bool,
        stddis_u: Option<&Bound<'_, PyAny>>,
        stddis_v: Option<&Bound<'_, PyAny>>,
        stddis_w: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let s = prepare_sl3d_setup(
            py,
            nloen,
            src_lats_rad,
            lon0_rad,
            lat_reversed,
            method,
            stencil,
            bounds,
        )?;
        let levels_b = borrow_1d::<f64>(py, levels, "levels", "float64")?;
        let (qlat_b, qlon_b, qlev_b) =
            borrow_target_coords(py, target_lats_rad, target_lons_rad, target_levels)?;
        let comad_buf = borrow_comad_buffers(
            py,
            comad,
            comad_horiz,
            comad_vert,
            stddis_u,
            stddis_v,
            stddis_w,
        )?;
        let (lev_s, qlat_s, qlon_s, qlev_s) = (
            levels_b.as_slice(),
            qlat_b.as_slice(),
            qlon_b.as_slice(),
            qlev_b.as_slice(),
        );
        let comad_w = comad_buf.as_weights();
        let inner = detach_scoped(py, || {
            Sl3dPlan::from_pressure_with_comad(
                &s.grid, lev_s, qlat_s, qlon_s, qlev_s, s.method, s.stencil, log_p, s.bounds,
                comad_w,
            )
        })
        .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (
        nloen,
        src_lats_rad,
        lon0_rad,
        lat_reversed,
        ak,
        bk,
        sp,
        nlev,
        target_lats_rad,
        target_lons_rad,
        target_levels,
        method = "cubic_qm",
        log_p = false,
        bounds = "clamp",
        stencil = None,
        comad = false,
        comad_horiz = true,
        comad_vert = true,
        stddis_u = None,
        stddis_v = None,
        stddis_w = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_hybrid(
        py: Python<'_>,
        nloen: &Bound<'_, PyAny>,
        src_lats_rad: &Bound<'_, PyAny>,
        lon0_rad: f64,
        lat_reversed: bool,
        ak: &Bound<'_, PyAny>,
        bk: &Bound<'_, PyAny>,
        sp: &Bound<'_, PyAny>,
        nlev: usize,
        target_lats_rad: &Bound<'_, PyAny>,
        target_lons_rad: &Bound<'_, PyAny>,
        target_levels: &Bound<'_, PyAny>,
        method: &str,
        log_p: bool,
        bounds: &str,
        stencil: Option<&str>,
        comad: bool,
        comad_horiz: bool,
        comad_vert: bool,
        stddis_u: Option<&Bound<'_, PyAny>>,
        stddis_v: Option<&Bound<'_, PyAny>>,
        stddis_w: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let s = prepare_sl3d_setup(
            py,
            nloen,
            src_lats_rad,
            lon0_rad,
            lat_reversed,
            method,
            stencil,
            bounds,
        )?;
        let ak_b = borrow_1d::<f64>(py, ak, "ak", "float64")?;
        let bk_b = borrow_1d::<f64>(py, bk, "bk", "float64")?;
        let (qlat_b, qlon_b, qlev_b) =
            borrow_target_coords(py, target_lats_rad, target_lons_rad, target_levels)?;
        let comad_buf = borrow_comad_buffers(
            py,
            comad,
            comad_horiz,
            comad_vert,
            stddis_u,
            stddis_v,
            stddis_w,
        )?;

        let sp_b = borrow_nd_c::<f64>(py, sp, "sp", "float64")?;
        let sp_shared = parse_sp_shape(sp_b.shape(), 1, s.grid.npts_horiz)?;
        if !sp_shared {
            return Err(value_err(
                "Sl3dPlan.from_hybrid requires a single 2D/1D surface pressure field".to_string(),
            ));
        }
        let (ak_s, bk_s, sp_s, qlat_s, qlon_s, qlev_s) = (
            ak_b.as_slice(),
            bk_b.as_slice(),
            sp_b.as_slice(),
            qlat_b.as_slice(),
            qlon_b.as_slice(),
            qlev_b.as_slice(),
        );
        let comad_w = comad_buf.as_weights();
        let inner = detach_scoped(py, || {
            Sl3dPlan::from_hybrid_with_comad(
                &s.grid, ak_s, bk_s, sp_s, nlev, qlat_s, qlon_s, qlev_s, s.method, s.stencil,
                log_p, s.bounds, comad_w,
            )
        })
        .map_err(error_to_py)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (
        data,
        batch_fields = None,
        conserve_vertical = false,
        vetah = None,
        nlev_out = None,
        out = None,
        add = false,
        two_dimensional = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn apply<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        batch_fields: Option<&Bound<'py, PyAny>>,
        conserve_vertical: bool,
        vetah: Option<&Bound<'py, PyAny>>,
        nlev_out: Option<usize>,
        out: Option<&Bound<'py, PyAny>>,
        add: bool,
        two_dimensional: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batched = extract_truthy(batch_fields, false)?;
        let vetah_b = borrow_opt_vetah(py, vetah)?;
        let opts = Sl3dApplyOptions {
            add,
            two_dimensional,
            conserve_vertical,
            vetah: vetah_b.as_ref().map(|b| b.as_slice()),
            nlev_out,
        };
        dispatch_f32_f64!(is_f32_ndarray(py, data), |T| {
            self.apply_typed::<T>(py, data, batched, out, opts)
        })
    }

    #[getter]
    fn n_pts(&self) -> usize {
        self.inner.n_pts()
    }

    #[getter]
    fn nlev(&self) -> usize {
        self.inner.nlev()
    }

    #[getter]
    fn npts_horiz(&self) -> usize {
        self.inner.npts_horiz()
    }
}

/// Apply CY50R1 `LAQMLIMITER` (`LDQM3DCONS`) vertical ILMC mass-conserving 3D QM limiter
/// on C-contiguous 2D `(nlev, ncol)` arrays.
#[pyfunction]
#[pyo3(signature = (field, field_min, field_max, vetah = None, conserve_vertical = true))]
#[inline(never)]
fn sl3d_apply_qm_limiter<'py>(
    py: Python<'py>,
    field: &Bound<'py, PyAny>,
    field_min: &Bound<'py, PyAny>,
    field_max: &Bound<'py, PyAny>,
    vetah: Option<&Bound<'py, PyAny>>,
    conserve_vertical: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let use_f32 =
        is_f32_ndarray(py, field) && is_f32_ndarray(py, field_min) && is_f32_ndarray(py, field_max);
    let field_b = borrow_float_2d_c(py, field, "field", use_f32)?;
    let (nlev, ncol) = field_b.shape();
    let min_b = borrow_float_2d_c_checked(py, field_min, "field_min", (nlev, ncol), use_f32)?;
    let max_b = borrow_float_2d_c_checked(py, field_max, "field_max", (nlev, ncol), use_f32)?;
    let vetah_b = borrow_opt_vetah(py, vetah)?;
    let vetah_s = vetah_b.as_ref().map(|b| b.as_slice());

    let out = match (field_b.as_slice(), min_b.as_slice(), max_b.as_slice()) {
        (FloatSlice::F32(pxf), FloatSlice::F32(zmin), FloatSlice::F32(zmax)) => OwnedFloatVec::F32(
            detach_scoped(py, || {
                rs_apply_qm_limiter(pxf, zmin, zmax, vetah_s, nlev, ncol, conserve_vertical)
            })
            .map_err(error_to_py)?,
        ),
        (FloatSlice::F64(pxf), FloatSlice::F64(zmin), FloatSlice::F64(zmax)) => OwnedFloatVec::F64(
            detach_scoped(py, || {
                rs_apply_qm_limiter(pxf, zmin, zmax, vetah_s, nlev, ncol, conserve_vertical)
            })
            .map_err(error_to_py)?,
        ),
        _ => unreachable!("mismatched float buffer precision"),
    };
    into_pyarray_float_2d(py, out, nlev, ncol)
}

fn sl3d_pressure_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    batched: bool,
    lev_s: &[f64],
    tgt: &Sl3dTarget<'_>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let buf = borrow_nd_c::<T>(py, data, "data", T::DTYPE_NAME)?;
    let (nbatch, nlev) = parse_data_shape(buf.shape(), batched, tgt.grid.npts_horiz)?;
    if nlev != lev_s.len() {
        return Err(value_err(format!(
            "data nlev {nlev} does not match levels length {}",
            lev_s.len()
        )));
    }
    let out_pts = expected_out_pts(tgt.qlat.len(), tgt.opts.two_dimensional, tgt.opts.nlev_out)?;
    let d_s = buf.as_slice();
    if let Some(out_arr) = out.filter(|v| !v.is_none()) {
        let expected_len = nbatch
            .checked_mul(out_pts)
            .ok_or_else(|| value_err("output buffer length overflows usize".to_string()))?;
        let mut out_rw = borrow_mut_c_array::<T>(out_arr, T::DTYPE_NAME, "out", expected_len)?;
        let out_slice = out_rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("out buffer error: {e}")))?;
        detach_scoped(py, || {
            rs_sl3d_interpolate_pressure_into(
                d_s,
                nbatch,
                tgt.grid,
                lev_s,
                tgt.qlat,
                tgt.qlon,
                tgt.qlev,
                tgt.method,
                tgt.stencil,
                tgt.log_p,
                tgt.bounds,
                tgt.comad,
                tgt.opts,
                out_slice,
            )
        })
        .map_err(error_to_py)?;
        return Ok(out_arr.clone());
    }
    let out_vec = detach_scoped(py, || {
        rs_sl3d_interpolate_pressure(
            d_s,
            nbatch,
            tgt.grid,
            lev_s,
            tgt.qlat,
            tgt.qlon,
            tgt.qlev,
            tgt.method,
            tgt.stencil,
            tgt.log_p,
            tgt.bounds,
            tgt.comad,
            tgt.opts,
        )
    })
    .map_err(error_to_py)?;
    out_to_py(py, out_vec, batched, nbatch, out_pts)
}

/// 3D Semi-Lagrangian point/trajectory interpolation on pressure levels.
#[pyfunction]
#[pyo3(signature = (
    data,
    nloen,
    src_lats_rad,
    lon0_rad,
    lat_reversed,
    levels,
    target_lats_rad,
    target_lons_rad,
    target_levels,
    method = "cubic_qm",
    log_p = false,
    bounds = "clamp",
    batch_fields = None,
    stencil = None,
    conserve_vertical = false,
    vetah = None,
    nlev_out = None,
    comad = false,
    comad_horiz = true,
    comad_vert = true,
    stddis_u = None,
    stddis_v = None,
    stddis_w = None,
    out = None,
    add = false,
    two_dimensional = false,
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn sl3d_interpolate_pressure<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    nloen: &Bound<'_, PyAny>,
    src_lats_rad: &Bound<'_, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    levels: &Bound<'_, PyAny>,
    target_lats_rad: &Bound<'_, PyAny>,
    target_lons_rad: &Bound<'_, PyAny>,
    target_levels: &Bound<'_, PyAny>,
    method: &str,
    log_p: bool,
    bounds: &str,
    batch_fields: Option<&Bound<'_, PyAny>>,
    stencil: Option<&str>,
    conserve_vertical: bool,
    vetah: Option<&Bound<'_, PyAny>>,
    nlev_out: Option<usize>,
    comad: bool,
    comad_horiz: bool,
    comad_vert: bool,
    stddis_u: Option<&Bound<'_, PyAny>>,
    stddis_v: Option<&Bound<'_, PyAny>>,
    stddis_w: Option<&Bound<'_, PyAny>>,
    out: Option<&Bound<'py, PyAny>>,
    add: bool,
    two_dimensional: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let batched = extract_truthy(batch_fields, false)?;
    let s = prepare_sl3d_setup(
        py,
        nloen,
        src_lats_rad,
        lon0_rad,
        lat_reversed,
        method,
        stencil,
        bounds,
    )?;
    let levels_b = borrow_1d::<f64>(py, levels, "levels", "float64")?;
    let (qlat_b, qlon_b, qlev_b) =
        borrow_target_coords(py, target_lats_rad, target_lons_rad, target_levels)?;
    let vetah_b = borrow_opt_vetah(py, vetah)?;
    let comad_buf = borrow_comad_buffers(
        py,
        comad,
        comad_horiz,
        comad_vert,
        stddis_u,
        stddis_v,
        stddis_w,
    )?;
    let opts = Sl3dApplyOptions {
        add,
        two_dimensional,
        conserve_vertical,
        vetah: vetah_b.as_ref().map(|b| b.as_slice()),
        nlev_out,
    };
    let tgt = s.target(
        qlat_b.as_slice(),
        qlon_b.as_slice(),
        qlev_b.as_slice(),
        log_p,
        comad_buf.as_weights(),
        opts,
    );
    dispatch_f32_f64!(
        is_f32_ndarray(py, data),
        sl3d_pressure_typed,
        (py, data, batched, levels_b.as_slice(), &tgt, out)
    )
}

fn many_outs_to_py<'py, T: FfiFloat>(
    py: Python<'py>,
    outs: Vec<Vec<T>>,
    n_fields: usize,
    batched: bool,
    nbatch: usize,
    n_pts: usize,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if !batched {
        return Ok(outs.into_iter().map(|v| into_pyarray1(py, v)).collect());
    }
    let mut result = Vec::with_capacity(n_fields);
    let mut iter = outs.into_iter();
    for _ in 0..n_fields {
        let mut flat = Vec::with_capacity(nbatch * n_pts);
        for _ in 0..nbatch {
            flat.extend_from_slice(&iter.next().expect("matching field slice count"));
        }
        result.push(into_c_pyarray2(py, flat, nbatch, n_pts)?);
    }
    Ok(result)
}

fn borrow_many_outs<'py, T: FfiFloat>(
    outs: &'py [Bound<'py, PyAny>],
    n_fields: usize,
    nbatch: usize,
    out_pts: usize,
) -> PyResult<Vec<numpy::PyReadwriteArrayDyn<'py, T>>> {
    if outs.len() != n_fields {
        return Err(value_err(format!(
            "out sequence length {} does not match fields length {n_fields}",
            outs.len()
        )));
    }
    let expected_len = nbatch
        .checked_mul(out_pts)
        .ok_or_else(|| value_err("output buffer length overflows usize".to_string()))?;
    let mut rws = Vec::with_capacity(n_fields);
    for (idx, arr) in outs.iter().enumerate() {
        rws.push(borrow_mut_c_array::<T>(
            arr,
            T::DTYPE_NAME,
            &format!("out[{idx}]"),
            expected_len,
        )?);
    }
    Ok(rws)
}

fn collect_mut_out_slices<'a, T: FfiFloat>(
    rws: &'a mut [numpy::PyReadwriteArrayDyn<'_, T>],
    nbatch: usize,
    out_pts: usize,
) -> PyResult<Vec<&'a mut [T]>> {
    let mut slices = Vec::with_capacity(rws.len() * nbatch);
    for rw in rws {
        let s = rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("out buffer error: {e}")))?;
        for chunk in s.chunks_mut(out_pts) {
            slices.push(chunk);
        }
    }
    Ok(slices)
}

fn sl3d_pressure_many_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    fields: &[Bound<'py, PyAny>],
    batched: bool,
    lev_s: &[f64],
    tgt: &Sl3dTarget<'_>,
    out: Option<Vec<Bound<'py, PyAny>>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let (bufs, nbatch, nlev) =
        borrow_many_fields::<T>(py, fields, batched, tgt.grid.npts_horiz, Some(lev_s.len()))?;
    let out_pts = expected_out_pts(tgt.qlat.len(), tgt.opts.two_dimensional, tgt.opts.nlev_out)?;
    let slices = collect_field_slices(&bufs, nbatch, nlev * tgt.grid.npts_horiz);
    if let Some(out_list) = out {
        {
            let mut rws = borrow_many_outs::<T>(&out_list, fields.len(), nbatch, out_pts)?;
            let mut out_slices = collect_mut_out_slices(&mut rws, nbatch, out_pts)?;
            detach_scoped(py, || {
                rs_sl3d_interpolate_pressure_many_into(
                    &slices,
                    tgt.grid,
                    lev_s,
                    tgt.qlat,
                    tgt.qlon,
                    tgt.qlev,
                    tgt.method,
                    tgt.stencil,
                    tgt.log_p,
                    tgt.bounds,
                    tgt.comad,
                    tgt.opts,
                    &mut out_slices,
                )
            })
            .map_err(error_to_py)?;
        }
        return Ok(out_list);
    }
    let outs = detach_scoped(py, || {
        rs_sl3d_interpolate_pressure_many(
            &slices,
            tgt.grid,
            lev_s,
            tgt.qlat,
            tgt.qlon,
            tgt.qlev,
            tgt.method,
            tgt.stencil,
            tgt.log_p,
            tgt.bounds,
            tgt.comad,
            tgt.opts,
        )
    })
    .map_err(error_to_py)?;
    many_outs_to_py(py, outs, fields.len(), batched, nbatch, out_pts)
}

/// Zero-plan fused multi-variable 3D interpolation on pressure levels.
#[pyfunction]
#[pyo3(signature = (
    fields,
    nloen,
    src_lats_rad,
    lon0_rad,
    lat_reversed,
    levels,
    target_lats_rad,
    target_lons_rad,
    target_levels,
    method = "cubic_qm",
    log_p = false,
    bounds = "clamp",
    batch_fields = None,
    stencil = None,
    conserve_vertical = false,
    vetah = None,
    nlev_out = None,
    comad = false,
    comad_horiz = true,
    comad_vert = true,
    stddis_u = None,
    stddis_v = None,
    stddis_w = None,
    out = None,
    add = false,
    two_dimensional = false,
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn sl3d_interpolate_pressure_many<'py>(
    py: Python<'py>,
    fields: Vec<Bound<'py, PyAny>>,
    nloen: &Bound<'_, PyAny>,
    src_lats_rad: &Bound<'_, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    levels: &Bound<'_, PyAny>,
    target_lats_rad: &Bound<'_, PyAny>,
    target_lons_rad: &Bound<'_, PyAny>,
    target_levels: &Bound<'_, PyAny>,
    method: &str,
    log_p: bool,
    bounds: &str,
    batch_fields: Option<&Bound<'_, PyAny>>,
    stencil: Option<&str>,
    conserve_vertical: bool,
    vetah: Option<&Bound<'_, PyAny>>,
    nlev_out: Option<usize>,
    comad: bool,
    comad_horiz: bool,
    comad_vert: bool,
    stddis_u: Option<&Bound<'_, PyAny>>,
    stddis_v: Option<&Bound<'_, PyAny>>,
    stddis_w: Option<&Bound<'_, PyAny>>,
    out: Option<Vec<Bound<'py, PyAny>>>,
    add: bool,
    two_dimensional: bool,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let batched = extract_truthy(batch_fields, false)?;
    let s = prepare_sl3d_setup(
        py,
        nloen,
        src_lats_rad,
        lon0_rad,
        lat_reversed,
        method,
        stencil,
        bounds,
    )?;
    let levels_b = borrow_1d::<f64>(py, levels, "levels", "float64")?;
    let (qlat_b, qlon_b, qlev_b) =
        borrow_target_coords(py, target_lats_rad, target_lons_rad, target_levels)?;
    let vetah_b = borrow_opt_vetah(py, vetah)?;
    let comad_buf = borrow_comad_buffers(
        py,
        comad,
        comad_horiz,
        comad_vert,
        stddis_u,
        stddis_v,
        stddis_w,
    )?;
    if fields.is_empty() {
        if let Some(out_list) = out {
            if !out_list.is_empty() {
                return Err(value_err(format!(
                    "out sequence length {} does not match empty fields",
                    out_list.len()
                )));
            }
            return Ok(out_list);
        }
        return Ok(Vec::new());
    }
    let opts = Sl3dApplyOptions {
        add,
        two_dimensional,
        conserve_vertical,
        vetah: vetah_b.as_ref().map(|b| b.as_slice()),
        nlev_out,
    };
    let tgt = s.target(
        qlat_b.as_slice(),
        qlon_b.as_slice(),
        qlev_b.as_slice(),
        log_p,
        comad_buf.as_weights(),
        opts,
    );
    dispatch_f32_f64!(
        is_f32_ndarray(py, &fields[0]),
        sl3d_pressure_many_typed,
        (py, &fields, batched, levels_b.as_slice(), &tgt, out)
    )
}

#[allow(clippy::too_many_arguments)]
fn sl3d_hybrid_many_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    fields: &[Bound<'py, PyAny>],
    sp: &Bound<'py, PyAny>,
    batched: bool,
    ak_s: &[f64],
    bk_s: &[f64],
    tgt: &Sl3dTarget<'_>,
    out: Option<Vec<Bound<'py, PyAny>>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let (bufs, nbatch, nlev) =
        borrow_many_fields::<T>(py, fields, batched, tgt.grid.npts_horiz, None)?;
    let sp_b = borrow_nd_c::<T>(py, sp, "sp", T::DTYPE_NAME)?;
    let sp_shared = parse_sp_shape(sp_b.shape(), nbatch, tgt.grid.npts_horiz)?;
    if !sp_shared {
        return Err(value_err(
            "sl3d_interpolate_hybrid_many requires shared 2D/1D surface pressure `sp`".to_string(),
        ));
    }
    let out_pts = expected_out_pts(tgt.qlat.len(), tgt.opts.two_dimensional, tgt.opts.nlev_out)?;
    let sp_s = sp_b.as_slice();
    let slices = collect_field_slices(&bufs, nbatch, nlev * tgt.grid.npts_horiz);
    if let Some(out_list) = out {
        {
            let mut rws = borrow_many_outs::<T>(&out_list, fields.len(), nbatch, out_pts)?;
            let mut out_slices = collect_mut_out_slices(&mut rws, nbatch, out_pts)?;
            detach_scoped(py, || {
                rs_sl3d_interpolate_hybrid_many_into(
                    &slices,
                    nlev,
                    tgt.grid,
                    ak_s,
                    bk_s,
                    sp_s,
                    tgt.qlat,
                    tgt.qlon,
                    tgt.qlev,
                    tgt.method,
                    tgt.stencil,
                    tgt.log_p,
                    tgt.bounds,
                    tgt.comad,
                    tgt.opts,
                    &mut out_slices,
                )
            })
            .map_err(error_to_py)?;
        }
        return Ok(out_list);
    }
    let outs = detach_scoped(py, || {
        rs_sl3d_interpolate_hybrid_many(
            &slices,
            nlev,
            tgt.grid,
            ak_s,
            bk_s,
            sp_s,
            tgt.qlat,
            tgt.qlon,
            tgt.qlev,
            tgt.method,
            tgt.stencil,
            tgt.log_p,
            tgt.bounds,
            tgt.comad,
            tgt.opts,
        )
    })
    .map_err(error_to_py)?;
    many_outs_to_py(py, outs, fields.len(), batched, nbatch, out_pts)
}

/// Zero-plan fused multi-variable 3D interpolation on hybrid `(ak, bk, sp)` model levels.
#[pyfunction]
#[pyo3(signature = (
    fields,
    nloen,
    src_lats_rad,
    lon0_rad,
    lat_reversed,
    ak,
    bk,
    sp,
    target_lats_rad,
    target_lons_rad,
    target_levels,
    method = "cubic_qm",
    log_p = false,
    bounds = "clamp",
    batch_fields = None,
    stencil = None,
    conserve_vertical = false,
    vetah = None,
    nlev_out = None,
    comad = false,
    comad_horiz = true,
    comad_vert = true,
    stddis_u = None,
    stddis_v = None,
    stddis_w = None,
    out = None,
    add = false,
    two_dimensional = false,
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn sl3d_interpolate_hybrid_many<'py>(
    py: Python<'py>,
    fields: Vec<Bound<'py, PyAny>>,
    nloen: &Bound<'_, PyAny>,
    src_lats_rad: &Bound<'_, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    ak: &Bound<'_, PyAny>,
    bk: &Bound<'_, PyAny>,
    sp: &Bound<'py, PyAny>,
    target_lats_rad: &Bound<'_, PyAny>,
    target_lons_rad: &Bound<'_, PyAny>,
    target_levels: &Bound<'_, PyAny>,
    method: &str,
    log_p: bool,
    bounds: &str,
    batch_fields: Option<&Bound<'_, PyAny>>,
    stencil: Option<&str>,
    conserve_vertical: bool,
    vetah: Option<&Bound<'_, PyAny>>,
    nlev_out: Option<usize>,
    comad: bool,
    comad_horiz: bool,
    comad_vert: bool,
    stddis_u: Option<&Bound<'_, PyAny>>,
    stddis_v: Option<&Bound<'_, PyAny>>,
    stddis_w: Option<&Bound<'_, PyAny>>,
    out: Option<Vec<Bound<'py, PyAny>>>,
    add: bool,
    two_dimensional: bool,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let batched = extract_truthy(batch_fields, false)?;
    let s = prepare_sl3d_setup(
        py,
        nloen,
        src_lats_rad,
        lon0_rad,
        lat_reversed,
        method,
        stencil,
        bounds,
    )?;
    let ak_b = borrow_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = borrow_1d::<f64>(py, bk, "bk", "float64")?;
    let (qlat_b, qlon_b, qlev_b) =
        borrow_target_coords(py, target_lats_rad, target_lons_rad, target_levels)?;
    let vetah_b = borrow_opt_vetah(py, vetah)?;
    let comad_buf = borrow_comad_buffers(
        py,
        comad,
        comad_horiz,
        comad_vert,
        stddis_u,
        stddis_v,
        stddis_w,
    )?;
    if fields.is_empty() {
        if let Some(out_list) = out {
            if !out_list.is_empty() {
                return Err(value_err(format!(
                    "out sequence length {} does not match empty fields",
                    out_list.len()
                )));
            }
            return Ok(out_list);
        }
        return Ok(Vec::new());
    }
    let opts = Sl3dApplyOptions {
        add,
        two_dimensional,
        conserve_vertical,
        vetah: vetah_b.as_ref().map(|b| b.as_slice()),
        nlev_out,
    };
    let tgt = s.target(
        qlat_b.as_slice(),
        qlon_b.as_slice(),
        qlev_b.as_slice(),
        log_p,
        comad_buf.as_weights(),
        opts,
    );
    dispatch_f32_f64!(
        is_f32_ndarray(py, &fields[0]),
        sl3d_hybrid_many_typed,
        (
            py,
            &fields,
            sp,
            batched,
            ak_b.as_slice(),
            bk_b.as_slice(),
            &tgt,
            out,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn sl3d_hybrid_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    sp: &Bound<'py, PyAny>,
    batched: bool,
    ak_s: &[f64],
    bk_s: &[f64],
    tgt: &Sl3dTarget<'_>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let buf = borrow_nd_c::<T>(py, data, "data", T::DTYPE_NAME)?;
    let (nbatch, nlev) = parse_data_shape(buf.shape(), batched, tgt.grid.npts_horiz)?;
    let sp_b = borrow_nd_c::<T>(py, sp, "sp", T::DTYPE_NAME)?;
    let sp_shared = parse_sp_shape(sp_b.shape(), nbatch, tgt.grid.npts_horiz)?;
    let out_pts = expected_out_pts(tgt.qlat.len(), tgt.opts.two_dimensional, tgt.opts.nlev_out)?;
    let (d_s, sp_s) = (buf.as_slice(), sp_b.as_slice());
    if let Some(out_arr) = out.filter(|v| !v.is_none()) {
        let expected_len = nbatch
            .checked_mul(out_pts)
            .ok_or_else(|| value_err("output buffer length overflows usize".to_string()))?;
        let mut out_rw = borrow_mut_c_array::<T>(out_arr, T::DTYPE_NAME, "out", expected_len)?;
        let out_slice = out_rw
            .as_slice_mut()
            .map_err(|e| value_err(format!("out buffer error: {e}")))?;
        detach_scoped(py, || {
            rs_sl3d_interpolate_hybrid_into(
                d_s,
                nbatch,
                nlev,
                tgt.grid,
                ak_s,
                bk_s,
                sp_s,
                sp_shared,
                tgt.qlat,
                tgt.qlon,
                tgt.qlev,
                tgt.method,
                tgt.stencil,
                tgt.log_p,
                tgt.bounds,
                tgt.comad,
                tgt.opts,
                out_slice,
            )
        })
        .map_err(error_to_py)?;
        return Ok(out_arr.clone());
    }
    let out_vec = detach_scoped(py, || {
        rs_sl3d_interpolate_hybrid(
            d_s,
            nbatch,
            nlev,
            tgt.grid,
            ak_s,
            bk_s,
            sp_s,
            sp_shared,
            tgt.qlat,
            tgt.qlon,
            tgt.qlev,
            tgt.method,
            tgt.stencil,
            tgt.log_p,
            tgt.bounds,
            tgt.comad,
            tgt.opts,
        )
    })
    .map_err(error_to_py)?;
    out_to_py(py, out_vec, batched, nbatch, out_pts)
}

/// 3D Semi-Lagrangian point/trajectory interpolation on hybrid `(ak, bk, sp)` model levels.
#[pyfunction]
#[pyo3(signature = (
    data,
    nloen,
    src_lats_rad,
    lon0_rad,
    lat_reversed,
    ak,
    bk,
    sp,
    target_lats_rad,
    target_lons_rad,
    target_levels,
    method = "cubic_qm",
    log_p = false,
    bounds = "clamp",
    batch_fields = None,
    stencil = None,
    conserve_vertical = false,
    vetah = None,
    nlev_out = None,
    comad = false,
    comad_horiz = true,
    comad_vert = true,
    stddis_u = None,
    stddis_v = None,
    stddis_w = None,
    out = None,
    add = false,
    two_dimensional = false,
))]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn sl3d_interpolate_hybrid<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    nloen: &Bound<'_, PyAny>,
    src_lats_rad: &Bound<'_, PyAny>,
    lon0_rad: f64,
    lat_reversed: bool,
    ak: &Bound<'_, PyAny>,
    bk: &Bound<'_, PyAny>,
    sp: &Bound<'py, PyAny>,
    target_lats_rad: &Bound<'_, PyAny>,
    target_lons_rad: &Bound<'_, PyAny>,
    target_levels: &Bound<'_, PyAny>,
    method: &str,
    log_p: bool,
    bounds: &str,
    batch_fields: Option<&Bound<'_, PyAny>>,
    stencil: Option<&str>,
    conserve_vertical: bool,
    vetah: Option<&Bound<'_, PyAny>>,
    nlev_out: Option<usize>,
    comad: bool,
    comad_horiz: bool,
    comad_vert: bool,
    stddis_u: Option<&Bound<'_, PyAny>>,
    stddis_v: Option<&Bound<'_, PyAny>>,
    stddis_w: Option<&Bound<'_, PyAny>>,
    out: Option<&Bound<'py, PyAny>>,
    add: bool,
    two_dimensional: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let batched = extract_truthy(batch_fields, false)?;
    let s = prepare_sl3d_setup(
        py,
        nloen,
        src_lats_rad,
        lon0_rad,
        lat_reversed,
        method,
        stencil,
        bounds,
    )?;
    let ak_b = borrow_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = borrow_1d::<f64>(py, bk, "bk", "float64")?;
    let (qlat_b, qlon_b, qlev_b) =
        borrow_target_coords(py, target_lats_rad, target_lons_rad, target_levels)?;
    let vetah_b = borrow_opt_vetah(py, vetah)?;
    let comad_buf = borrow_comad_buffers(
        py,
        comad,
        comad_horiz,
        comad_vert,
        stddis_u,
        stddis_v,
        stddis_w,
    )?;
    let opts = Sl3dApplyOptions {
        add,
        two_dimensional,
        conserve_vertical,
        vetah: vetah_b.as_ref().map(|b| b.as_slice()),
        nlev_out,
    };
    let tgt = s.target(
        qlat_b.as_slice(),
        qlon_b.as_slice(),
        qlev_b.as_slice(),
        log_p,
        comad_buf.as_weights(),
        opts,
    );
    dispatch_f32_f64!(
        is_f32_ndarray(py, data),
        sl3d_hybrid_typed,
        (
            py,
            data,
            sp,
            batched,
            ak_b.as_slice(),
            bk_b.as_slice(),
            &tgt,
            out,
        )
    )
}

/// Register 3D Semi-Lagrangian bindings on `fullpos._fullpos_rs`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySl3dPlan>()?;
    m.add_function(wrap_pyfunction!(sl3d_apply_qm_limiter, m)?)?;
    m.add_function(wrap_pyfunction!(sl3d_interpolate_pressure, m)?)?;
    m.add_function(wrap_pyfunction!(sl3d_interpolate_pressure_many, m)?)?;
    m.add_function(wrap_pyfunction!(sl3d_interpolate_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(sl3d_interpolate_hybrid_many, m)?)?;
    Ok(())
}
