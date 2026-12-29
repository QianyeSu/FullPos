//! PyO3 bindings for Pure-Rust ECMWF OpenIFS CY50R1 convective LFS (`CUDLFSN`),
//! downdraft descent (`CUDDRAFN`), and simplified updraft (`CUPDRA`).

use fullpos_core::ThermodynamicConstants;
use fullpos_kernels::physics::{
    diagnose_convective_downdraft_batch_with_constants,
    diagnose_convective_lfs_batch_with_constants, diagnose_simplified_updraft_batch_with_constants,
};
use fullpos_physics::convection::downdraft::SimplifiedUpdraftOptions;
use fullpos_physics::convection::ConvectionConstants as RustConvectionConstants;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::constants::extract_constants;
use crate::ffi::{dispatch_f32_f64, into_pyarray1, into_pyarray_dyn, BufND, FfiFloat};
use crate::{detach_scoped, error_to_py};

use super::{
    borrow_opt_elem, borrow_req_elem, extract_conv_constants, parse_opt_idx_arg, set_arrays,
};
use crate::physics::{all_f32, borrow_2d_cols, borrow_opt_typed, opt_slices_of, slices_of};

#[allow(clippy::too_many_arguments)]
fn run_conv_lfs_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t_enh: &Bound<'py, PyAny>,
    q_enh: &Bound<'py, PyAny>,
    t_en: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    t_u: &Bound<'py, PyAny>,
    q_u: &Bound<'py, PyAny>,
    mfub: &Bound<'py, PyAny>,
    prfl: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    ktype: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    ldphylin: bool,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("t_enh", t_enh),
            ("q_enh", q_enh),
            ("t_en", t_en),
            ("q_sen", q_sen),
            ("geom", geom),
            ("t_u", t_u),
            ("q_u", q_u),
        ],
    )?;
    let half = borrow_req_elem::<T>(
        py,
        &[("geom_h", geom_h), ("p_h", p_h)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let sfc_f = borrow_req_elem::<T>(
        py,
        &[("mfub", mfub), ("prfl", prfl)],
        T::DTYPE_NAME,
        &[ncol],
    )?;
    let sfc_u32 =
        borrow_req_elem::<u32>(py, &[("kcbot", kcbot), ("kctop", kctop)], "uint32", &[ncol])?;
    let sfc_u8 = borrow_req_elem::<u8>(py, &[("ktype", ktype)], "uint8", &[ncol])?;
    let sfc_b = borrow_req_elem::<bool>(py, &[("ldcum", ldcum)], "bool", &[ncol])?;

    let (fs, hs, sf, u32s) = (
        slices_of(&full),
        slices_of(&half),
        slices_of(&sfc_f),
        slices_of(&sfc_u32),
    );
    let ktype_s = sfc_u8[0].as_slice();
    let ldcum_s = sfc_b[0].as_slice();

    let res = detach_scoped(py, || {
        diagnose_convective_lfs_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            fs[3],
            fs[4],
            hs[0],
            hs[1],
            fs[5],
            fs[6],
            sf[0],
            sf[1],
            u32s[0],
            u32s[1],
            ktype_s,
            ldcum_s,
            ldphylin,
            nlev,
            ncol,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    d.set_item("prfl", into_pyarray1(py, res.prfl))?;
    set_arrays(
        py,
        &d,
        vec![
            ("t_d", res.t_d),
            ("q_d", res.q_d),
            ("mfd", res.mfd),
            ("mfd_s", res.mfd_s),
            ("mfd_q", res.mfd_q),
            ("dmf_dp", res.dmf_dp),
        ],
        &[nlev, ncol],
    )?;
    d.set_item("kdtop", into_pyarray1(py, res.kdtop))?;
    d.set_item("lddraf", into_pyarray1(py, res.lddraf))?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_conv_downdraft_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    t_enh: &Bound<'py, PyAny>,
    q_enh: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    t_d: &Bound<'py, PyAny>,
    q_d: &Bound<'py, PyAny>,
    mfu: &Bound<'py, PyAny>,
    mfd: &Bound<'py, PyAny>,
    mfd_s: &Bound<'py, PyAny>,
    mfd_q: &Bound<'py, PyAny>,
    prfl: &Bound<'py, PyAny>,
    lddraf: &Bound<'py, PyAny>,
    dmf_dp_in: Option<&Bound<'py, PyAny>>,
    njkt3: Option<usize>,
    ldphylin: bool,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("t_enh", t_enh),
            ("q_enh", q_enh),
            ("geom", geom),
            ("t_d", t_d),
            ("q_d", q_d),
            ("mfu", mfu),
            ("mfd", mfd),
            ("mfd_s", mfd_s),
            ("mfd_q", mfd_q),
        ],
    )?;
    let opt_full = borrow_opt_typed::<T>(py, &[("dmf_dp_in", dmf_dp_in)], &[nlev, ncol])?;
    let half = borrow_req_elem::<T>(
        py,
        &[("geom_h", geom_h), ("p_h", p_h)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let sfc_f = borrow_req_elem::<T>(py, &[("prfl", prfl)], T::DTYPE_NAME, &[ncol])?;
    let sfc_b = borrow_req_elem::<bool>(py, &[("lddraf", lddraf)], "bool", &[ncol])?;

    let (fs, hs) = (slices_of(&full), slices_of(&half));
    let prfl_s = sfc_f[0].as_slice();
    let lddraf_s = sfc_b[0].as_slice();
    let dmf_dp_s = opt_full[0].as_ref().map(BufND::as_slice);

    let res = detach_scoped(py, || {
        diagnose_convective_downdraft_batch_with_constants(
            fs[0],
            fs[1],
            fs[2],
            hs[0],
            hs[1],
            fs[3],
            fs[4],
            fs[5],
            fs[6],
            fs[7],
            fs[8],
            prfl_s,
            lddraf_s,
            dmf_dp_s,
            njkt3,
            ldphylin,
            nlev,
            ncol,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    d.set_item("prfl", into_pyarray1(py, res.prfl))?;
    set_arrays(
        py,
        &d,
        vec![
            ("t_d", res.t_d),
            ("q_d", res.q_d),
            ("mfd", res.mfd),
            ("mfd_s", res.mfd_s),
            ("mfd_q", res.mfd_q),
            ("dmf_dp", res.dmf_dp),
            ("dmf_de", res.dmf_de),
            ("mfd_de_rate", res.mfd_de_rate),
            ("kine_d", res.kine_d),
        ],
        &[nlev, ncol],
    )?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn run_simplified_updraft_typed<'py, T: FfiFloat>(
    py: Python<'py>,
    q_enh: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    s_enh: &Bound<'py, PyAny>,
    t_u: &Bound<'py, PyAny>,
    q_u: &Bound<'py, PyAny>,
    l_u: &Bound<'py, PyAny>,
    wu2_h: &Bound<'py, PyAny>,
    s_uh: &Bound<'py, PyAny>,
    buo_h: &Bound<'py, PyAny>,
    klab: &Bound<'py, PyAny>,
    llgo_on: &Bound<'py, PyAny>,
    l_glac_in: Option<&Bound<'py, PyAny>>,
    q_prcv_in: Option<&Bound<'py, PyAny>>,
    ldcum_in: Option<&Bound<'py, PyAny>>,
    ldsc_in: Option<&Bound<'py, PyAny>>,
    kcbot_in: Option<&Bound<'py, PyAny>>,
    kbotsc_in: Option<&Bound<'py, PyAny>>,
    kctop_in: Option<&Bound<'py, PyAny>>,
    kstup_in: Option<&Bound<'py, PyAny>>,
    kindex: Option<usize>,
    k_jkstart: Option<usize>,
    njkt2: Option<usize>,
    ldrain1d: bool,
    ldmixs: bool,
    ldphylin: bool,
    tc: Option<ThermodynamicConstants>,
    cc: Option<RustConvectionConstants>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nlev, ncol, full) = borrow_2d_cols::<T>(
        py,
        &[
            ("q_enh", q_enh),
            ("geom", geom),
            ("q_sen", q_sen),
            ("t_u", t_u),
            ("q_u", q_u),
            ("l_u", l_u),
            ("wu2_h", wu2_h),
            ("s_uh", s_uh),
            ("buo_h", buo_h),
        ],
    )?;
    let opt_full = borrow_opt_typed::<T>(
        py,
        &[("l_glac_in", l_glac_in), ("q_prcv_in", q_prcv_in)],
        &[nlev, ncol],
    )?;
    let half = borrow_req_elem::<T>(
        py,
        &[("geom_h", geom_h), ("p_h", p_h), ("s_enh", s_enh)],
        T::DTYPE_NAME,
        &[nlev + 1, ncol],
    )?;
    let klab_b = borrow_req_elem::<u8>(py, &[("klab", klab)], "uint8", &[nlev, ncol])?;
    let llgo_b = borrow_req_elem::<bool>(py, &[("llgo_on", llgo_on)], "bool", &[ncol])?;
    let b_opt = borrow_opt_elem::<bool>(
        py,
        &[("ldcum_in", ldcum_in), ("ldsc_in", ldsc_in)],
        "bool",
        &[ncol],
    )?;
    let u32_opt = borrow_opt_elem::<u32>(
        py,
        &[
            ("kcbot_in", kcbot_in),
            ("kbotsc_in", kbotsc_in),
            ("kctop_in", kctop_in),
            ("kstup_in", kstup_in),
        ],
        "uint32",
        &[ncol],
    )?;

    let (fs, os, hs, bos, u32os) = (
        slices_of(&full),
        opt_slices_of(&opt_full),
        slices_of(&half),
        opt_slices_of(&b_opt),
        opt_slices_of(&u32_opt),
    );
    let klab_s = klab_b[0].as_slice();
    let llgo_s = llgo_b[0].as_slice();

    let res = detach_scoped(py, || {
        let opts = SimplifiedUpdraftOptions {
            l_glac_in: os[0],
            q_prcv_in: os[1],
            ldcum_in: bos[0],
            ldsc_in: bos[1],
            kcbot_in: u32os[0],
            kbotsc_in: u32os[1],
            kctop_in: u32os[2],
            kstup_in: u32os[3],
            kindex,
            k_jkstart,
            njkt2,
            ldrain1d,
            ldmixs,
            ldphylin,
        };
        diagnose_simplified_updraft_batch_with_constants(
            fs[0],
            fs[1],
            hs[0],
            hs[1],
            fs[2],
            hs[2],
            fs[3],
            fs[4],
            fs[5],
            fs[6],
            fs[7],
            fs[8],
            klab_s,
            llgo_s,
            opts,
            nlev,
            ncol,
            tc.as_ref(),
            cc.as_ref(),
        )
    })
    .map_err(error_to_py)?;

    let d = PyDict::new(py);
    set_arrays(
        py,
        &d,
        vec![
            ("t_u", res.t_u),
            ("q_u", res.q_u),
            ("l_u", res.l_u),
            ("wu2_h", res.wu2_h),
            ("s_uh", res.s_uh),
            ("buo_h", res.buo_h),
            ("l_glac", res.l_glac),
            ("q_prcv", res.q_prcv),
        ],
        &[nlev, ncol],
    )?;
    d.set_item("klab", into_pyarray_dyn(py, res.klab, &[nlev, ncol])?)?;
    d.set_item("cape", into_pyarray1(py, res.cape))?;
    set_arrays(
        py,
        &d,
        vec![
            ("llgo_on", res.llgo_on),
            ("ldcum", res.ldcum),
            ("ldsc", res.ldsc),
        ],
        &[ncol],
    )?;
    set_arrays(
        py,
        &d,
        vec![
            ("kcbot", res.kcbot),
            ("kbotsc", res.kbotsc),
            ("kctop", res.kctop),
            ("kstup", res.kstup),
        ],
        &[ncol],
    )?;
    Ok(d)
}

/// Diagnose OpenIFS CY50R1 `CUDLFSN` convective level of free sinking (LFS).
#[pyfunction]
#[pyo3(signature = (
    t_enh, q_enh, t_en, q_sen, geom, geom_h, p_h, t_u, q_u, mfub, prfl,
    kcbot, kctop, ktype, ldcum,
    *, ldphylin=false, constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_convective_lfs<'py>(
    py: Python<'py>,
    t_enh: &Bound<'py, PyAny>,
    q_enh: &Bound<'py, PyAny>,
    t_en: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    t_u: &Bound<'py, PyAny>,
    q_u: &Bound<'py, PyAny>,
    mfub: &Bound<'py, PyAny>,
    prfl: &Bound<'py, PyAny>,
    kcbot: &Bound<'py, PyAny>,
    kctop: &Bound<'py, PyAny>,
    ktype: &Bound<'py, PyAny>,
    ldcum: &Bound<'py, PyAny>,
    ldphylin: bool,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            t_enh, q_enh, t_en, q_sen, geom, geom_h, p_h, t_u, q_u, mfub, prfl,
        ],
        &[],
    );
    dispatch_f32_f64!(
        use_f32,
        run_conv_lfs_typed,
        (
            py, t_enh, q_enh, t_en, q_sen, geom, geom_h, p_h, t_u, q_u, mfub, prfl, kcbot, kctop,
            ktype, ldcum, ldphylin, tc, cc
        )
    )
}

/// Diagnose OpenIFS CY50R1 `CUDDRAFN` convective downdraft moist descent.
#[pyfunction]
#[pyo3(signature = (
    t_enh, q_enh, geom, geom_h, p_h, t_d, q_d, mfu, mfd, mfd_s, mfd_q, prfl, lddraf,
    *, dmf_dp_in=None, njkt3=None, ldphylin=false, constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_convective_downdraft<'py>(
    py: Python<'py>,
    t_enh: &Bound<'py, PyAny>,
    q_enh: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    t_d: &Bound<'py, PyAny>,
    q_d: &Bound<'py, PyAny>,
    mfu: &Bound<'py, PyAny>,
    mfd: &Bound<'py, PyAny>,
    mfd_s: &Bound<'py, PyAny>,
    mfd_q: &Bound<'py, PyAny>,
    prfl: &Bound<'py, PyAny>,
    lddraf: &Bound<'py, PyAny>,
    dmf_dp_in: Option<&Bound<'py, PyAny>>,
    njkt3: Option<&Bound<'py, PyAny>>,
    ldphylin: bool,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let njkt3_v = parse_opt_idx_arg(njkt3, "njkt3")?;
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            t_enh, q_enh, geom, geom_h, p_h, t_d, q_d, mfu, mfd, mfd_s, mfd_q, prfl,
        ],
        &[dmf_dp_in],
    );
    dispatch_f32_f64!(
        use_f32,
        run_conv_downdraft_typed,
        (
            py, t_enh, q_enh, geom, geom_h, p_h, t_d, q_d, mfu, mfd, mfd_s, mfd_q, prfl, lddraf,
            dmf_dp_in, njkt3_v, ldphylin, tc, cc
        )
    )
}

/// Diagnose OpenIFS CY50R1 `CUPDRA` simplified convective updraft plume.
#[pyfunction]
#[pyo3(signature = (
    q_enh, geom, geom_h, p_h, q_sen, s_enh, t_u, q_u, l_u, wu2_h, s_uh, buo_h, klab, llgo_on,
    *, l_glac_in=None, q_prcv_in=None, ldcum_in=None, ldsc_in=None,
    kcbot_in=None, kbotsc_in=None, kctop_in=None, kstup_in=None,
    kindex=None, k_jkstart=None, njkt2=None, ldrain1d=false, ldmixs=true, ldphylin=false,
    constants=None, conv_constants=None
))]
#[allow(clippy::too_many_arguments)]
fn physics_diagnose_simplified_updraft<'py>(
    py: Python<'py>,
    q_enh: &Bound<'py, PyAny>,
    geom: &Bound<'py, PyAny>,
    geom_h: &Bound<'py, PyAny>,
    p_h: &Bound<'py, PyAny>,
    q_sen: &Bound<'py, PyAny>,
    s_enh: &Bound<'py, PyAny>,
    t_u: &Bound<'py, PyAny>,
    q_u: &Bound<'py, PyAny>,
    l_u: &Bound<'py, PyAny>,
    wu2_h: &Bound<'py, PyAny>,
    s_uh: &Bound<'py, PyAny>,
    buo_h: &Bound<'py, PyAny>,
    klab: &Bound<'py, PyAny>,
    llgo_on: &Bound<'py, PyAny>,
    l_glac_in: Option<&Bound<'py, PyAny>>,
    q_prcv_in: Option<&Bound<'py, PyAny>>,
    ldcum_in: Option<&Bound<'py, PyAny>>,
    ldsc_in: Option<&Bound<'py, PyAny>>,
    kcbot_in: Option<&Bound<'py, PyAny>>,
    kbotsc_in: Option<&Bound<'py, PyAny>>,
    kctop_in: Option<&Bound<'py, PyAny>>,
    kstup_in: Option<&Bound<'py, PyAny>>,
    kindex: Option<&Bound<'py, PyAny>>,
    k_jkstart: Option<&Bound<'py, PyAny>>,
    njkt2: Option<&Bound<'py, PyAny>>,
    ldrain1d: bool,
    ldmixs: bool,
    ldphylin: bool,
    constants: Option<&Bound<'py, PyAny>>,
    conv_constants: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let kindex_v = parse_opt_idx_arg(kindex, "kindex")?;
    let k_jkstart_v = parse_opt_idx_arg(k_jkstart, "k_jkstart")?;
    let njkt2_v = parse_opt_idx_arg(njkt2, "njkt2")?;
    let tc = extract_constants(py, constants)?;
    let cc = extract_conv_constants(py, conv_constants)?;
    let use_f32 = all_f32(
        py,
        &[
            q_enh, geom, geom_h, p_h, q_sen, s_enh, t_u, q_u, l_u, wu2_h, s_uh, buo_h,
        ],
        &[l_glac_in, q_prcv_in],
    );
    dispatch_f32_f64!(
        use_f32,
        run_simplified_updraft_typed,
        (
            py,
            q_enh,
            geom,
            geom_h,
            p_h,
            q_sen,
            s_enh,
            t_u,
            q_u,
            l_u,
            wu2_h,
            s_uh,
            buo_h,
            klab,
            llgo_on,
            l_glac_in,
            q_prcv_in,
            ldcum_in,
            ldsc_in,
            kcbot_in,
            kbotsc_in,
            kctop_in,
            kstup_in,
            kindex_v,
            k_jkstart_v,
            njkt2_v,
            ldrain1d,
            ldmixs,
            ldphylin,
            tc,
            cc
        )
    )
}

pub(super) fn register_convection_downdraft(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(physics_diagnose_convective_lfs, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_convective_downdraft, m)?)?;
    m.add_function(wrap_pyfunction!(physics_diagnose_simplified_updraft, m)?)?;
    Ok(())
}
