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
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constants::extract_constants;
use crate::ffi::{
    borrow_1d as extract_1d, borrow_1d_or_2d as extract_1d_or_2d,
    borrow_2d_or_3d as extract_2d_or_3d, borrow_float_2d_or_3d, dispatch_f32_f64,
    extract_opt_1d_f64, into_c_pyarray2, into_pyarray1, into_pyarray_2d_or_3d as vec_to_py_values,
    Buf1Or2D, Buf2Or3D, FfiFloat,
};
use crate::vertical_io::is_f32_values;
use crate::{detach_scoped, error_to_py};

fn extract_2d_or_3d_checked<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected: (bool, usize, usize, usize),
) -> PyResult<Buf2Or3D<'py, T>> {
    let (b3, bo, bl, bi, buf) = extract_2d_or_3d::<T>(py, obj, name, T::DTYPE_NAME)?;
    check_layout_match(expected, (b3, bo, bl, bi), name)?;
    Ok(buf)
}

fn extract_opt_2d_or_3d_checked<'py, T: FfiFloat>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
    expected: (bool, usize, usize, usize),
) -> PyResult<Option<Buf2Or3D<'py, T>>> {
    obj.filter(|o| !o.is_none())
        .map(|o| extract_2d_or_3d_checked::<T>(py, o, name, expected))
        .transpose()
}

fn extract_opt_1d_or_2d_f64<'py>(
    py: Python<'py>,
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
) -> PyResult<Option<(bool, usize, usize, Buf1Or2D<'py, f64>)>> {
    obj.filter(|o| !o.is_none())
        .map(|o| extract_1d_or_2d::<f64>(py, o, name, "float64"))
        .transpose()
}

fn check_surface_layout(
    is_2d: bool,
    d0: usize,
    d1: usize,
    t_is_3d: bool,
    n_outer: usize,
    n_inner: usize,
    name: &str,
) -> PyResult<()> {
    if is_2d {
        if !t_is_3d || d0 != n_outer || d1 != n_inner {
            return Err(PyValueError::new_err(format!(
                "{name} 2D shape ({d0}, {d1}) does not match t column layout (is_3d={t_is_3d}, {n_outer}, {n_inner})"
            )));
        }
    } else if d0 != n_outer * n_inner {
        return Err(PyValueError::new_err(format!(
            "{name} length {d0} does not match ncol ({})",
            n_outer * n_inner
        )));
    }
    Ok(())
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
fn run_apache_927_typed<'py, T: FfiFloat + ZeroAllocFloat>(
    py: Python<'py>,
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
    tp_layout: Option<(bool, usize, usize, usize)>,
    surface_layouts: &[(&str, Option<(bool, usize, usize)>)],
    tps_s: Option<&[f64]>,
    oro1_s: Option<&[f64]>,
    oro2_s: Option<&[f64]>,
    pts1_s: Option<&[f64]>,
    pts2_s: Option<&[f64]>,
    config: ApacheConfig,
    tc_opt: Option<ThermodynamicConstants>,
) -> PyResult<Apache927PyReturn<'py>> {
    let (is_3d, n_outer, nlev, n_inner, t_b) = extract_2d_or_3d::<T>(py, t, "t", T::DTYPE_NAME)?;
    let expected = (is_3d, n_outer, nlev, n_inner);

    if let Some(tp_l) = tp_layout {
        check_layout_match((is_3d, n_outer, nout, n_inner), tp_l, "target_pressures")?;
    }
    for &(sname, slayout) in surface_layouts {
        if let Some((is_2d, d0, d1)) = slayout {
            check_surface_layout(is_2d, d0, d1, is_3d, n_outer, n_inner, sname)?;
        }
    }

    let u_b = extract_opt_2d_or_3d_checked::<T>(py, u, "u", expected)?;
    let v_b = extract_opt_2d_or_3d_checked::<T>(py, v, "v", expected)?;
    let q_b = extract_opt_2d_or_3d_checked::<T>(py, q, "q", expected)?;

    let mut tr_bufs: Vec<Buf2Or3D<'py, T>> = Vec::with_capacity(tracer_objs.len());
    for (idx, obj) in tracer_objs.iter().enumerate() {
        tr_bufs.push(extract_2d_or_3d_checked::<T>(
            py,
            obj,
            &format!("tracers[{idx}]"),
            expected,
        )?);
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

    let pack = |buf| vec_to_py_values(py, buf, is_3d, n_outer, nout, n_inner);
    let t_out = pack(res.temperature)?;
    let u_out = res.u.map(&pack).transpose()?;
    let v_out = res.v.map(&pack).transpose()?;
    let q_out = res.q.map(&pack).transpose()?;
    let tr_outs = res
        .tracers
        .into_iter()
        .map(&pack)
        .collect::<PyResult<Vec<_>>>()?;
    Ok((t_out, u_out, v_out, q_out, tr_outs))
}

#[allow(clippy::too_many_arguments)]
fn run_fpps_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    q: Option<&Bound<'py, PyAny>>,
    ak_s: &[f64],
    bk_s: &[f64],
    ps_s: &[f64],
    oro1_s: &[f64],
    oro2_s: &[f64],
    surface_layouts: &[(&str, (bool, usize, usize))],
    tc_opt: Option<&ThermodynamicConstants>,
) -> PyResult<Vec<f64>> {
    let (is_3d, n_outer, nlev, n_inner, t_b) = extract_2d_or_3d::<T>(py, t, "t", T::DTYPE_NAME)?;
    for &(sname, (is_2d, d0, d1)) in surface_layouts {
        check_surface_layout(is_2d, d0, d1, is_3d, n_outer, n_inner, sname)?;
    }
    let q_b = extract_opt_2d_or_3d_checked::<T>(py, q, "q", (is_3d, n_outer, nlev, n_inner))?;
    let t_s = t_b.as_slice();
    let q_s = q_b.as_ref().map(Buf2Or3D::as_slice);
    detach_scoped(py, || match tc_opt {
        Some(tc) => fpps_terrain_ps_strided_with_constants(
            t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s, tc,
        ),
        None => fpps_terrain_ps_strided(
            t_s, q_s, n_outer, nlev, n_inner, ak_s, bk_s, ps_s, oro1_s, oro2_s,
        ),
    })
    .map_err(error_to_py)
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
    #[pyo3(from_py_with = crate::ffi::extract_strict_f64)] pdpblc: f64,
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
    let (ps_2d, ps_d0, ps_d1, ps_b) = extract_1d_or_2d::<f64>(py, ps, "ps", "float64")?;
    let tps_ex = extract_opt_1d_or_2d_f64(py, target_ps, "target_ps")?;
    let oro1_ex = extract_opt_1d_or_2d_f64(py, source_orography, "source_orography")?;
    let oro2_ex = extract_opt_1d_or_2d_f64(py, target_orography, "target_orography")?;
    let pts1_ex = extract_opt_1d_or_2d_f64(py, pts1, "pts1")?;
    let pts2_ex = extract_opt_1d_or_2d_f64(py, pts2, "pts2")?;

    let mode_count = usize::from(target_levels.is_some())
        + usize::from(target_pressures.is_some())
        + usize::from(target_ak.is_some() || target_bk.is_some());
    if mode_count != 1 {
        return Err(PyValueError::new_err(
            "specify exactly one of target_levels, target_pressures, or (target_ak, target_bk)",
        ));
    }

    let tlv_b = extract_opt_1d_f64(py, target_levels, "target_levels")?;
    let tp_b = target_pressures
        .map(|obj| borrow_float_2d_or_3d(py, obj, "target_pressures", is_f32_values(py, obj)))
        .transpose()?;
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

    let (target, nout, tp_layout): (ApacheTarget<'_>, usize, Option<(bool, usize, usize, usize)>) =
        if let Some(ref b) = tlv_b {
            let s = b.as_slice();
            (ApacheTarget::Constant(s), s.len(), None)
        } else if let Some((tp_is_3d, tp_outer, nout_tp, tp_inner, ref b)) = tp_b {
            (
                ApacheTarget::PerColumn(b.as_slice_ref()),
                nout_tp,
                Some((tp_is_3d, tp_outer, nout_tp, tp_inner)),
            )
        } else if let Some((ref ak_t, ref bk_t)) = tak_b {
            let a_s = ak_t.as_slice();
            let b_s = bk_t.as_slice();
            if a_s.len() < 2 {
                return Err(PyValueError::new_err(
                    "target_ak/target_bk must contain at least 2 half levels",
                ));
            }
            (
                ApacheTarget::Hybrid { ak: a_s, bk: b_s },
                a_s.len() - 1,
                None,
            )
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
        && [u, v, q]
            .into_iter()
            .flatten()
            .all(|x| is_f32_values(py, x))
        && tracer_objs.iter().all(|x| is_f32_values(py, x));

    let config = ApacheConfig {
        enable_lescale,
        pdpblc,
        use_ctstar: use_ctstar.unwrap_or(false),
    };

    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let tps_s = tps_ex.as_ref().map(|x| x.3.as_slice());
    let oro1_s = oro1_ex.as_ref().map(|x| x.3.as_slice());
    let oro2_s = oro2_ex.as_ref().map(|x| x.3.as_slice());
    let pts1_s = pts1_ex.as_ref().map(|x| x.3.as_slice());
    let pts2_s = pts2_ex.as_ref().map(|x| x.3.as_slice());
    let surface_layouts = [
        ("ps", Some((ps_2d, ps_d0, ps_d1))),
        ("target_ps", tps_ex.as_ref().map(|x| (x.0, x.1, x.2))),
        (
            "source_orography",
            oro1_ex.as_ref().map(|x| (x.0, x.1, x.2)),
        ),
        (
            "target_orography",
            oro2_ex.as_ref().map(|x| (x.0, x.1, x.2)),
        ),
        ("pts1", pts1_ex.as_ref().map(|x| (x.0, x.1, x.2))),
        ("pts2", pts2_ex.as_ref().map(|x| (x.0, x.1, x.2))),
    ];

    dispatch_f32_f64!(
        all_f32,
        run_apache_927_typed,
        (
            py,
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
            tp_layout,
            &surface_layouts,
            tps_s,
            oro1_s,
            oro2_s,
            pts1_s,
            pts2_s,
            config,
            tc_opt,
        )
    )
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
    let (oro1_2d, oro1_d0, oro1_d1, oro1_b) =
        extract_1d_or_2d::<f64>(py, source_orography, "source_orography", "float64")?;
    let (oro2_2d, oro2_d0, oro2_d1, oro2_b) =
        extract_1d_or_2d::<f64>(py, target_orography, "target_orography", "float64")?;

    let ak_s = ak_b.as_slice();
    let bk_s = bk_b.as_slice();
    let ps_s = ps_b.as_slice();
    let oro1_s = oro1_b.as_slice();
    let oro2_s = oro2_b.as_slice();
    let surface_layouts = [
        ("ps", (ps_2d, ps_d0, ps_d1)),
        ("source_orography", (oro1_2d, oro1_d0, oro1_d1)),
        ("target_orography", (oro2_2d, oro2_d0, oro2_d1)),
    ];

    let all_f32 = is_f32_values(py, t) && q.is_none_or(|x| is_f32_values(py, x));
    let out_vec = dispatch_f32_f64!(
        all_f32,
        run_fpps_typed,
        (
            py,
            t,
            q,
            ak_s,
            bk_s,
            ps_s,
            oro1_s,
            oro2_s,
            &surface_layouts,
            tc_opt.as_ref()
        )
    )?;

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
