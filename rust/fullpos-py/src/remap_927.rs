//! PyO3 bindings for OpenIFS CY49R1 `APACHE` `927` (`PORO1 != PORO2`) and `FPPS` terrain
//! surface-pressure correction (`fullpos-vertical`).
//!
//! Performance & memory invariants:
//! - Zero-copy C-contiguous input borrows (`Buf1D`, `Buf1Or2D`, `Buf2Or3D`).
//! - Native `f32`/`f64` precision preservation via `ZeroAllocFloat` (`calloc`).
//! - On-the-fly target hybrid `(ak_tgt, bk_tgt, target_ps)` and 1D constant `target_levels`
//!   (zero 3D `target_pressures` allocation).
//! - GIL released (`crate::detach_scoped(...)`) across all Rayon-tiled kernels.
//! - Zero-copy output transfer (`Array2`/`Array3::from_shape_vec(...).into_pyarray(py)`).

use fullpos_vertical::{
    apache_remap_927_strided, apache_remap_927_strided_with_constants, fpps_terrain_ps_strided,
    fpps_terrain_ps_strided_with_constants, ApacheConfig, ApacheTarget, ThermodynamicConstants,
    ZeroAllocFloat,
};
use numpy::Element;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d as extract_1d, borrow_1d_or_2d as extract_1d_or_2d,
    borrow_2d_or_3d as extract_2d_or_3d, into_c_pyarray2, into_pyarray1,
    into_pyarray_2d_or_3d as vec_to_py_values, is_f32_ndim_range, Buf1Or2D, Buf2Or3D,
};
use crate::{detach_scoped, error_to_py};

#[inline]
fn is_f32_values(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    is_f32_ndim_range(py, obj, 2, 3)
}

fn check_layout_match(
    expected: (bool, usize, usize, usize),
    actual: (bool, usize, usize, usize),
    name: &str,
) -> PyResult<()> {
    if expected != actual {
        return Err(PyValueError::new_err(format!(
            "{name} layout/shape (is_3d={}, {}, {}, {}) must match t (is_3d={}, {}, {}, {})",
            actual.0, actual.1, actual.2, actual.3, expected.0, expected.1, expected.2, expected.3
        )));
    }
    Ok(())
}

type Apache927PyReturn<'py> = (
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
    Vec<Bound<'py, PyAny>>,
);

#[allow(clippy::too_many_arguments)]
fn run_apache_927_typed<'py, T: Element + Copy + ZeroAllocFloat>(
    py: Python<'py>,
    dtype_name: &str,
    t: &Bound<'py, PyAny>,
    u: Option<&Bound<'py, PyAny>>,
    v: Option<&Bound<'py, PyAny>>,
    q: Option<&Bound<'py, PyAny>>,
    tracer_objs: &[Bound<'py, PyAny>],
    ak_s: &[f64],
    bk_s: &[f64],
    ps_s: &[f64],
    target: ApacheTarget<'_>,
    nout: usize,
    tps_s: Option<&[f64]>,
    oro1_s: Option<&[f64]>,
    oro2_s: Option<&[f64]>,
    pts1_s: Option<&[f64]>,
    pts2_s: Option<&[f64]>,
    config: ApacheConfig,
    tc_opt: Option<ThermodynamicConstants>,
) -> PyResult<Apache927PyReturn<'py>> {
    let (is_3d, n_outer, nlev, n_inner, t_b) = extract_2d_or_3d::<T>(py, t, "t", dtype_name)?;
    let expected = (is_3d, n_outer, nlev, n_inner);

    let u_b = match u {
        Some(obj) => {
            let (u3, uo, ul, ui, buf) = extract_2d_or_3d::<T>(py, obj, "u", dtype_name)?;
            check_layout_match(expected, (u3, uo, ul, ui), "u")?;
            Some(buf)
        }
        None => None,
    };
    let v_b = match v {
        Some(obj) => {
            let (v3, vo, vl, vi, buf) = extract_2d_or_3d::<T>(py, obj, "v", dtype_name)?;
            check_layout_match(expected, (v3, vo, vl, vi), "v")?;
            Some(buf)
        }
        None => None,
    };
    let q_b = match q {
        Some(obj) => {
            let (q3, qo, ql, qi, buf) = extract_2d_or_3d::<T>(py, obj, "q", dtype_name)?;
            check_layout_match(expected, (q3, qo, ql, qi), "q")?;
            Some(buf)
        }
        None => None,
    };

    let mut tr_bufs: Vec<Buf2Or3D<'py, T>> = Vec::with_capacity(tracer_objs.len());
    for (idx, obj) in tracer_objs.iter().enumerate() {
        let (tr3, tro, trl, tri, buf) =
            extract_2d_or_3d::<T>(py, obj, &format!("tracers[{idx}]"), dtype_name)?;
        check_layout_match(expected, (tr3, tro, trl, tri), &format!("tracers[{idx}]"))?;
        tr_bufs.push(buf);
    }

    let t_s = t_b.as_slice();
    let u_s = u_b.as_ref().map(Buf2Or3D::as_slice);
    let v_s = v_b.as_ref().map(Buf2Or3D::as_slice);
    let q_s = q_b.as_ref().map(Buf2Or3D::as_slice);
    let tr_slices: Vec<&[T]> = tr_bufs.iter().map(Buf2Or3D::as_slice).collect();

    let res = detach_scoped(py, || match tc_opt.as_ref() {
        Some(tc) => apache_remap_927_strided_with_constants(
            n_outer, nlev, n_inner, nout, t_s, u_s, v_s, q_s, &tr_slices, ak_s, bk_s, ps_s, target,
            tps_s, oro1_s, oro2_s, pts1_s, pts2_s, config, tc,
        ),
        None => apache_remap_927_strided(
            n_outer, nlev, n_inner, nout, t_s, u_s, v_s, q_s, &tr_slices, ak_s, bk_s, ps_s, target,
            tps_s, oro1_s, oro2_s, pts1_s, pts2_s, config,
        ),
    })
    .map_err(error_to_py)?;

    let t_out = vec_to_py_values(py, res.temperature, is_3d, n_outer, nout, n_inner)?;
    let u_out = res
        .u
        .map(|buf| vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner))
        .transpose()?;
    let v_out = res
        .v
        .map(|buf| vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner))
        .transpose()?;
    let q_out = res
        .q
        .map(|buf| vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner))
        .transpose()?;
    let mut tr_outs = Vec::with_capacity(res.tracers.len());
    for buf in res.tracers {
        tr_outs.push(vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner)?);
    }
    Ok((t_out, u_out, v_out, q_out, tr_outs))
}

/// General OpenIFS CY49R1 `APACHE` `927` coupled vertical interpolation (`PORO1 != PORO2`).
#[pyfunction]
#[pyo3(signature = (
    t,
    ak,
    bk,
    ps,
    *,
    u=None,
    v=None,
    q=None,
    tracers=None,
    target_levels=None,
    target_pressures=None,
    target_ak=None,
    target_bk=None,
    target_ps=None,
    source_orography=None,
    target_orography=None,
    pts1=None,
    pts2=None,
    enable_lescale=true,
    pdpblc=0.0,
    use_ctstar=None,
    constants=None
))]
#[allow(clippy::too_many_arguments)]
fn apache_remap_927<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    u: Option<&Bound<'py, PyAny>>,
    v: Option<&Bound<'py, PyAny>>,
    q: Option<&Bound<'py, PyAny>>,
    tracers: Option<&Bound<'py, PyAny>>,
    target_levels: Option<&Bound<'py, PyAny>>,
    target_pressures: Option<&Bound<'py, PyAny>>,
    target_ak: Option<&Bound<'py, PyAny>>,
    target_bk: Option<&Bound<'py, PyAny>>,
    target_ps: Option<&Bound<'py, PyAny>>,
    source_orography: Option<&Bound<'py, PyAny>>,
    target_orography: Option<&Bound<'py, PyAny>>,
    pts1: Option<&Bound<'py, PyAny>>,
    pts2: Option<&Bound<'py, PyAny>>,
    enable_lescale: bool,
    pdpblc: f64,
    use_ctstar: Option<bool>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Apache927PyReturn<'py>> {
    if u.is_some() != v.is_some() {
        return Err(PyValueError::new_err(
            "u and v must either both be provided or both be None",
        ));
    }
    let tc_opt = extract_constants(py, constants)?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let (_, _, _, ps_b) = extract_1d_or_2d::<f64>(py, ps, "ps", "float64")?;
    let tps_b = match target_ps {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "target_ps", "float64")?.3),
        None => None,
    };
    let oro1_b = match source_orography {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "source_orography", "float64")?.3),
        None => None,
    };
    let oro2_b = match target_orography {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "target_orography", "float64")?.3),
        None => None,
    };
    let pts1_b = match pts1 {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "pts1", "float64")?.3),
        None => None,
    };
    let pts2_b = match pts2 {
        Some(obj) => Some(extract_1d_or_2d::<f64>(py, obj, "pts2", "float64")?.3),
        None => None,
    };

    let mode_count = usize::from(target_levels.is_some())
        + usize::from(target_pressures.is_some())
        + usize::from(target_ak.is_some() || target_bk.is_some());
    if mode_count != 1 {
        return Err(PyValueError::new_err(
            "specify exactly one of target_levels, target_pressures, or (target_ak, target_bk)",
        ));
    }

    let tlv_b = match target_levels {
        Some(obj) => Some(extract_1d::<f64>(py, obj, "target_levels", "float64")?),
        None => None,
    };
    let tp_b = match target_pressures {
        Some(obj) => Some(extract_2d_or_3d::<f64>(
            py,
            obj,
            "target_pressures",
            "float64",
        )?),
        None => None,
    };
    let tak_b = match (target_ak, target_bk) {
        (Some(a), Some(b)) => Some((
            extract_1d::<f64>(py, a, "target_ak", "float64")?,
            extract_1d::<f64>(py, b, "target_bk", "float64")?,
        )),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "target_ak and target_bk must be provided together",
            ));
        }
    };

    let (target, nout): (ApacheTarget<'_>, usize) = if let Some(ref b) = tlv_b {
        let s = b.as_slice();
        (ApacheTarget::Constant(s), s.len())
    } else if let Some((_, _, nout_tp, _, ref b)) = tp_b {
        (ApacheTarget::PerColumn(b.as_slice()), nout_tp)
    } else if let Some((ref ak_t, ref bk_t)) = tak_b {
        let a_s = ak_t.as_slice();
        let b_s = bk_t.as_slice();
        if a_s.len() < 2 {
            return Err(PyValueError::new_err(
                "target_ak/target_bk must contain at least 2 half levels",
            ));
        }
        (ApacheTarget::Hybrid { ak: a_s, bk: b_s }, a_s.len() - 1)
    } else {
        unreachable!("validated mode_count == 1");
    };

    let mut tracer_objs: Vec<Bound<'py, PyAny>> = Vec::new();
    if let Some(seq) = tracers {
        for item in seq.try_iter()? {
            tracer_objs.push(item?);
        }
    }

    let all_f32 = is_f32_values(py, t)
        && u.is_none_or(|x| is_f32_values(py, x))
        && v.is_none_or(|x| is_f32_values(py, x))
        && q.is_none_or(|x| is_f32_values(py, x))
        && tracer_objs.iter().all(|x| is_f32_values(py, x));

    let config = ApacheConfig {
        enable_lescale,
        pdpblc,
        use_ctstar: use_ctstar.unwrap_or(false),
    };

    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tps_s = tps_b.as_ref().map(Buf1Or2D::as_slice);
    let oro1_s = oro1_b.as_ref().map(Buf1Or2D::as_slice);
    let oro2_s = oro2_b.as_ref().map(Buf1Or2D::as_slice);
    let pts1_s = pts1_b.as_ref().map(Buf1Or2D::as_slice);
    let pts2_s = pts2_b.as_ref().map(Buf1Or2D::as_slice);

    if all_f32 {
        run_apache_927_typed::<f32>(
            py,
            "float32",
            t,
            u,
            v,
            q,
            &tracer_objs,
            ak_s,
            bk_s,
            ps_s,
            target,
            nout,
            tps_s,
            oro1_s,
            oro2_s,
            pts1_s,
            pts2_s,
            config,
            tc_opt,
        )
    } else {
        run_apache_927_typed::<f64>(
            py,
            "float64",
            t,
            u,
            v,
            q,
            &tracer_objs,
            ak_s,
            bk_s,
            ps_s,
            target,
            nout,
            tps_s,
            oro1_s,
            oro2_s,
            pts1_s,
            pts2_s,
            config,
            tc_opt,
        )
    }
}

/// Compute target surface pressure (`PEPS2`) via OpenIFS CY49R1 `GPHPRE` + `GPGEO` + `CTSTAR` + `FPPS`.
#[pyfunction]
#[pyo3(signature = (t, ak, bk, ps, source_orography, target_orography, q=None, *, constants=None))]
#[allow(clippy::too_many_arguments)]
fn fpps_terrain_ps<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    ak: &Bound<'py, PyAny>,
    bk: &Bound<'py, PyAny>,
    ps: &Bound<'py, PyAny>,
    source_orography: &Bound<'py, PyAny>,
    target_orography: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let tc_opt = extract_constants(py, constants)?;
    let ak_b = extract_1d::<f64>(py, ak, "ak", "float64")?;
    let bk_b = extract_1d::<f64>(py, bk, "bk", "float64")?;
    let (ps_2d, ps_d0, ps_d1, ps_b) = extract_1d_or_2d::<f64>(py, ps, "ps", "float64")?;
    let (_, _, _, oro1_b) =
        extract_1d_or_2d::<f64>(py, source_orography, "source_orography", "float64")?;
    let (_, _, _, oro2_b) =
        extract_1d_or_2d::<f64>(py, target_orography, "target_orography", "float64")?;

    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let oro1_s = oro1_b.as_slice();
    let oro2_s = oro2_b.as_slice();

    let all_f32 = is_f32_values(py, t) && q.is_none_or(|x| is_f32_values(py, x));
    let out_vec = if all_f32 {
        let (is_3d, n_outer, nlev, n_inner, t_b) = extract_2d_or_3d::<f32>(py, t, "t", "float32")?;
        let q_b = match q {
            Some(obj) => {
                let (q3, qo, ql, qi, buf) = extract_2d_or_3d::<f32>(py, obj, "q", "float32")?;
                check_layout_match((is_3d, n_outer, nlev, n_inner), (q3, qo, ql, qi), "q")?;
                Some(buf)
            }
            None => None,
        };
        let t_s = t_b.as_slice();
        let q_s = q_b.as_ref().map(Buf2Or3D::as_slice);
        detach_scoped(py, || match tc_opt.as_ref() {
            Some(tc) => fpps_terrain_ps_strided_with_constants(
                t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s, tc,
            ),
            None => fpps_terrain_ps_strided(
                t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s,
            ),
        })
        .map_err(error_to_py)?
    } else {
        let (is_3d, n_outer, nlev, n_inner, t_b) = extract_2d_or_3d::<f64>(py, t, "t", "float64")?;
        let q_b = match q {
            Some(obj) => {
                let (q3, qo, ql, qi, buf) = extract_2d_or_3d::<f64>(py, obj, "q", "float64")?;
                check_layout_match((is_3d, n_outer, nlev, n_inner), (q3, qo, ql, qi), "q")?;
                Some(buf)
            }
            None => None,
        };
        let t_s = t_b.as_slice();
        let q_s = q_b.as_ref().map(Buf2Or3D::as_slice);
        detach_scoped(py, || match tc_opt.as_ref() {
            Some(tc) => fpps_terrain_ps_strided_with_constants(
                t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s, tc,
            ),
            None => fpps_terrain_ps_strided(
                t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s,
            ),
        })
        .map_err(error_to_py)?
    };

    if ps_2d {
        into_c_pyarray2(py, out_vec, ps_d0, ps_d1)
    } else {
        Ok(into_pyarray1(py, out_vec))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(apache_remap_927, m)?)?;
    m.add_function(wrap_pyfunction!(fpps_terrain_ps, m)?)?;
    Ok(())
}
